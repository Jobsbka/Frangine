//! DEMO-002b: playable native 3D arena demo with an immediate-mode main menu.
//!
//! The example combines the deterministic arena logic from
//! [`threetone::arena_demo`] with the engine's native host, lit 3D renderer,
//! immediate-mode UI (`ui_immediate`), shaped text (`ui_text`) and GL UI batch
//! submission (`Renderer::submit_ui`).
//!
//! # Screens and transitions
//!
//! - `Menu`: translucent main menu (`PLAY`, `CONTROLS`, `QUIT`) over a live
//!   orbit-camera preview of the simulation. `CONTROLS` toggles the controls panel.
//! - `Playing`: HUD (`SCORE`, `TIME`, `LIVES`, boost indicator, hint) over the
//!   third-person 3D scene. `WASD` / arrow keys move, `Space` / `Shift` boosts,
//!   `Escape` pauses.
//! - `Paused`: dimmed `RESUME` / `RESTART` / `MAIN MENU` panel; the world behind
//!   the panel stays rendered and frozen.
//! - `Result(Won | Lost)`: `VICTORY` / `DEFEAT` panel with final score/time and
//!   `PLAY AGAIN` (fresh seed) / `MAIN MENU`.
//!
//! # `QUIT` behaviour
//!
//! [`NativeHost`] has no close API, so the `QUIT` button (and only that button)
//! calls [`quit_process`], which terminates the process with status 0. The
//! operating system reclaims the window, the GL context and all CPU resources;
//! `on_shutdown` is skipped on this path. Normal window closes still run the
//! regular shutdown path and release GPU resources inside `NativeHost`.
//!
//! # Rendering
//!
//! All meshes and textures are generated procedurally at startup in `on_init`
//! (no external assets). Resources are uploaded to the renderer once on the
//! first rendered frame because [`GameApplication::on_init`] does not receive a
//! renderer. Scene draws use the existing lit GL path (per-vertex normals plus
//! textures) with a third-person perspective camera; the star field is drawn
//! first on a full-screen NDC quad at `z = 0.98` with an identity camera, then
//! the 3D camera is bound and the arena is drawn. UI is submitted last via
//! `Renderer::submit_ui`; if the GL UI shader is unavailable, the demo falls
//! back to `ui_render::render_to_texture` drawn as an opaque textured NDC quad
//! (the software fallback covers the 3D scene with the UI surface).
//!
//! # Text cache
//!
//! Every on-screen label owns a fixed text slot with a fixed atlas id. When a
//! slot's string, size or colour changes, the text is re-shaped and the entry
//! in the shared `BTreeMap<u32, TextureAsset>` is replaced; atlases are never
//! accumulated per frame.
//!
//! # Audio
//!
//! [`DemoAudio`] is a self-contained [`AudioProcessor`] synthesised at runtime
//! (no external samples): a quiet ambient pad while a round is playing and
//! short event voices triggered through the lock-free [`SharedAudio`] atomics.
//! The output device is opened before `NativeHost::run`; when no device is
//! available or `start` fails, the demo logs one notice and keeps running
//! silently instead of panicking.

#![warn(clippy::all, clippy::pedantic)]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;

use threetone::arena_demo::{
    ArenaInput, ArenaPhase, ArenaRun, BOOST_MULTIPLIER, HIT_COOLDOWN, PLAYER_SPEED,
};
use threetone::assets::{MeshAsset, TextureAsset, Vertex3};
use threetone::audio::{AudioBuffer, AudioSpec};
use threetone::audio_nodes::{AudioNodeError, AudioProcessor};
use threetone::font::{Font, FontError};
use threetone::ga::{Motor, EPSILON as GA_EPSILON};
use threetone::game::GameApplication;
use threetone::input::InputSnapshot;
use threetone::native::NativeHost;
use threetone::platform::{platform, Platform};
use threetone::render::{identity, Camera, CommandBuffer, DrawCommand, Mat4, Material, Renderer};
use threetone::resource::{ResourceArena, ResourceHandle};
use threetone::ui_core::{
    Color, KeyCode, Modifiers, PointerButton, PointerId, Rect, StateColors, UiDrawList, UiError,
    UiEvent, UiInput, UiShader, UiTheme, Vec2,
};
use threetone::ui_immediate::Ui;
use threetone::ui_render;
use threetone::ui_text::{push_shaped_text, shape_text, ShapedText, TextShapeRequest};

const WINDOW_TITLE: &str = "3Tone Арена — DEMO-002";
const UI_TITLE: &str = "3TONE АРЕНА";
const UI_SUBTITLE: &str = "DEMO-002 — СОБИРАЙ СФЕРЫ, ИЗБЕГАЙ МИН";
const UI_MENU_PLAY: &str = "ИГРАТЬ";
const UI_MENU_CONTROLS: &str = "УПРАВЛЕНИЕ";
const UI_MENU_QUIT: &str = "ВЫХОД";
const UI_CONTROLS_BODY: &str = "WASD / СТРЕЛКИ — ДВИЖЕНИЕ\nПРОБЕЛ / SHIFT — УСКОРЕНИЕ\nESC — ПАУЗА\nTAB / SHIFT+TAB — ФОКУС\nENTER / ПРОБЕЛ — ВЫБОР\nМЫШЬ — НАВЕДЕНИЕ / КЛИК";
const UI_BOOST_ACTIVE: &str = "УСКОРЕНИЕ АКТИВНО";
const UI_BOOST_READY: &str = "УСКОРЕНИЕ ГОТОВО";
const UI_HUD_HINT: &str = "WASD: ДВИЖЕНИЕ  ПРОБЕЛ: УСКОРЕНИЕ  ESC: ПАУЗА";
const UI_PAUSED: &str = "ПАУЗА";
const UI_RESUME: &str = "ПРОДОЛЖИТЬ";
const UI_RESTART: &str = "ЗАНОВО";
const UI_MAIN_MENU: &str = "ГЛАВНОЕ МЕНЮ";
const UI_PAUSE_HINT: &str = "ESC — ПРОДОЛЖИТЬ";
const UI_VICTORY: &str = "ПОБЕДА";
const UI_DEFEAT: &str = "ПОРАЖЕНИЕ";
const UI_PLAY_AGAIN: &str = "ЕЩЁ РАЗ";
const UI_RESULT_HINT: &str = "TAB — ФОКУС   ENTER — ВЫБОР";

fn hud_score_text(score: u32, target: u32) -> String {
    format!("СЧЁТ {score}/{target}")
}

fn hud_time_text(seconds: u32) -> String {
    format!("ВРЕМЯ {}", format_clock(seconds))
}

fn hud_lives_text(lives: u32) -> String {
    format!("ЖИЗНИ {lives}")
}

fn result_detail_text(score: u32, target: u32, elapsed: u32) -> String {
    format!("СЧЁТ {score} / {target}    ВРЕМЯ {}", format_clock(elapsed))
}
const WIDTH: u32 = 1100;
const HEIGHT: u32 = 720;
const WIDTH_PX: usize = 1100;
const HEIGHT_PX: usize = 720;
const VIEWPORT_SIZE: Vec2 = Vec2::new(1100.0, 720.0);
const VIEWPORT_ASPECT: f32 = 1100.0 / 720.0;
const PIXELS_PER_POINT: f32 = 1.0;

const FIXED_STEP: f32 = 1.0 / 60.0;
const MAX_SUBSTEPS: u32 = 8;
const MAX_FRAME_DELTA: f32 = 0.25;
const CAMERA_FOV: f32 = 0.95;
// A near plane of 1.0 keeps every arena fragment's depth below the star-field
// NDC quad at z = 0.98 (depth ~= 0.99); a 0.1 near plane would place the 3D
// scene behind that quad.
const CAMERA_NEAR: f32 = 1.0;
const CAMERA_FAR: f32 = 100.0;

const TEXT_ATLAS_MAX_WIDTH: u32 = 1024;
const STAR_COUNT: usize = 900;
const PYLON_COUNT: usize = 8;
const PYLON_RADIUS: f32 = 8.45;
const FLOOR_RADIUS: f32 = 8.8;
const RING_INNER_RADIUS: f32 = 7.85;
const RING_OUTER_RADIUS: f32 = 8.35;
const RING_Y: f32 = 0.035;
const ORB_SEGMENTS: usize = 20;
const ORB_RINGS: usize = 12;
const DISK_SEGMENTS: usize = 72;
const RING_SEGMENTS: usize = 72;
const INITIAL_SEED: u64 = 0x00A2_E002;

// Platform-neutral key codes produced by the Win32 adapter (GLFW-compatible).
const MOUSE_LEFT: i32 = 0;
const KEY_ESCAPE: i32 = 256;
const KEY_ENTER: i32 = 257;
const KEY_TAB: i32 = 258;
const KEY_SPACE: i32 = 32;
const KEY_RIGHT: i32 = 262;
const KEY_LEFT: i32 = 263;
const KEY_DOWN: i32 = 264;
const KEY_UP: i32 = 265;
const KEY_W: i32 = 87;
const KEY_A: i32 = 65;
const KEY_S: i32 = 83;
const KEY_D: i32 = 68;
const KEY_SHIFT_LEFT: i32 = 340;
const KEY_SHIFT_RIGHT: i32 = 344;

const TEXT_WHITE: [u8; 4] = [236, 246, 255, 255];
const TEXT_BUTTON: [u8; 4] = [206, 224, 240, 245];
const TEXT_MUTED: [u8; 4] = [166, 200, 224, 235];
const TEXT_ACCENT: [u8; 4] = [140, 232, 255, 255];
const TEXT_GOLD: [u8; 4] = [255, 226, 128, 255];
const TEXT_DANGER: [u8; 4] = [255, 122, 122, 255];
const TEXT_SUCCESS: [u8; 4] = [138, 255, 196, 255];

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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RoundOutcome {
    Won,
    Lost,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AppState {
    Menu,
    Playing,
    Paused,
    Result(RoundOutcome),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum UiAction {
    StartRound,
    ToggleControls,
    Resume,
    MainMenu,
    Quit,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum UiMode {
    Auto,
    SoftwareFallback,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TextAlign {
    Center,
    LeftCenter,
}

#[derive(Clone, Copy, Debug)]
struct TextStyle {
    font_size: f32,
    color: [u8; 4],
    align: TextAlign,
}

impl TextStyle {
    const fn centered(font_size: f32, color: [u8; 4]) -> Self {
        Self {
            font_size,
            color,
            align: TextAlign::Center,
        }
    }

    const fn left(font_size: f32, color: [u8; 4]) -> Self {
        Self {
            font_size,
            color,
            align: TextAlign::LeftCenter,
        }
    }
}

/// Fixed text slots; each slot keeps a stable atlas id for the whole run.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TextSlot {
    Title,
    Subtitle,
    MenuPlay,
    MenuControls,
    MenuQuit,
    ControlsHeader,
    ControlsBody,
    HudScore,
    HudTime,
    HudLives,
    HudBoost,
    HudHint,
    PauseTitle,
    PauseResume,
    PauseRestart,
    PauseMenu,
    PauseHint,
    ResultTitle,
    ResultDetail,
    ResultAgain,
    ResultMenu,
    ResultHint,
}

impl TextSlot {
    const COUNT: usize = 22;

    const fn index(self) -> usize {
        match self {
            Self::Title => 0,
            Self::Subtitle => 1,
            Self::MenuPlay => 2,
            Self::MenuControls => 3,
            Self::MenuQuit => 4,
            Self::ControlsHeader => 5,
            Self::ControlsBody => 6,
            Self::HudScore => 7,
            Self::HudTime => 8,
            Self::HudLives => 9,
            Self::HudBoost => 10,
            Self::HudHint => 11,
            Self::PauseTitle => 12,
            Self::PauseResume => 13,
            Self::PauseRestart => 14,
            Self::PauseMenu => 15,
            Self::PauseHint => 16,
            Self::ResultTitle => 17,
            Self::ResultDetail => 18,
            Self::ResultAgain => 19,
            Self::ResultMenu => 20,
            Self::ResultHint => 21,
        }
    }
}

#[derive(Clone, Debug)]
struct PendingText {
    slot: TextSlot,
    text: String,
    rect: Rect,
    style: TextStyle,
}

struct TextSlotState {
    atlas_id: u32,
    text: String,
    font_size: f32,
    color: [u8; 4],
    shaped: Option<ShapedText>,
}

/// Text shaping cache with one fixed atlas id per text slot.
struct TextCache {
    font: Font,
    slots: Vec<TextSlotState>,
    atlases: BTreeMap<u32, TextureAsset>,
}

impl TextCache {
    fn new(font: Font) -> Result<Self, String> {
        let mut slots = Vec::with_capacity(TextSlot::COUNT);
        for index in 0..TextSlot::COUNT {
            let atlas_id = u32::try_from(index.saturating_add(1))
                .map_err(|_| "text slot count exceeds the atlas id space".to_string())?;
            slots.push(TextSlotState {
                atlas_id,
                text: String::new(),
                font_size: 0.0,
                color: [0; 4],
                shaped: None,
            });
        }
        Ok(Self {
            font,
            slots,
            atlases: BTreeMap::new(),
        })
    }

    fn ensure(
        &mut self,
        slot: TextSlot,
        text: &str,
        font_size: f32,
        color: [u8; 4],
    ) -> Result<(), String> {
        let index = slot.index();
        let (atlas_id, unchanged) = {
            let state = self
                .slots
                .get(index)
                .ok_or_else(|| "text slot index is out of range".to_string())?;
            let unchanged = state.shaped.is_some()
                && state.text == text
                && state.font_size.to_bits() == font_size.to_bits()
                && state.color == color;
            (state.atlas_id, unchanged)
        };
        if unchanged {
            return Ok(());
        }
        let request = TextShapeRequest {
            text,
            font_size,
            max_width: None,
            dpi_scale: PIXELS_PER_POINT,
            color,
            atlas_max_width: TEXT_ATLAS_MAX_WIDTH,
        };
        let shaped = shape_text(&self.font, &request)
            .map_err(|error| format!("text slot {slot:?} shaping failed: {error}"))?;
        let texture = TextureAsset::new(
            shaped.atlas.width,
            shaped.atlas.height,
            shaped.atlas.texture.rgba8.clone(),
        )
        .map_err(|error| format!("text slot {slot:?} atlas is invalid: {error}"))?;
        let state = self
            .slots
            .get_mut(index)
            .ok_or_else(|| "text slot index is out of range".to_string())?;
        state.text.clear();
        state.text.push_str(text);
        state.font_size = font_size;
        state.color = color;
        state.shaped = Some(shaped);
        self.atlases.insert(atlas_id, texture);
        Ok(())
    }

    fn draw_pending(
        &mut self,
        list: &mut UiDrawList,
        pending: &[PendingText],
    ) -> Result<(), String> {
        for item in pending {
            self.ensure(
                item.slot,
                &item.text,
                item.style.font_size,
                item.style.color,
            )?;
            let state = self
                .slots
                .get(item.slot.index())
                .ok_or_else(|| "text slot index is out of range".to_string())?;
            let Some(shaped) = state.shaped.as_ref() else {
                continue;
            };
            let center = item.rect.center();
            let origin_x = match item.style.align {
                TextAlign::Center => center.x - shaped.width * 0.5,
                TextAlign::LeftCenter => item.rect.left() + 20.0,
            };
            let origin_y = center.y - shaped.height * 0.5;
            push_shaped_text(
                list,
                shaped,
                state.atlas_id,
                [origin_x, origin_y],
                PIXELS_PER_POINT,
            )
            .map_err(|error| format!("text slot {:?} push failed: {error}", item.slot))?;
        }
        Ok(())
    }
}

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
            Err(FontError::Io(error)) => attempts.push(format!("{path}: {error}")),
            Err(error) => attempts.push(format!("{path}: {error}")),
        }
    }
    Err(format!(
        "не найден системный UI-шрифт с кириллицей (segoeui / arial / DejaVu / Helvetica); проверены: {}",
        attempts.join("; ")
    ))
}

fn build_theme() -> UiTheme {
    let mut theme = UiTheme::dark();
    theme.colors.accent = Color::new(96, 222, 255, 255);
    theme.colors.button = StateColors::new(
        Color::new(22, 42, 78, 205),
        Color::new(34, 86, 148, 235),
        Color::new(14, 30, 60, 245),
        Color::new(30, 34, 44, 160),
    );
    theme
}

// ---------------------------------------------------------------------------
// Procedural textures
// ---------------------------------------------------------------------------

fn channel_u8(value: i32) -> u8 {
    u8::try_from(value.clamp(0, 255)).unwrap_or(0)
}

fn rgba(r: i32, g: i32, b: i32) -> [u8; 4] {
    [channel_u8(r), channel_u8(g), channel_u8(b), 255]
}

fn make_texture(
    width: usize,
    height: usize,
    sample: impl Fn(usize, usize) -> [u8; 4],
) -> Result<TextureAsset, String> {
    let mut rgba8 = Vec::with_capacity(width.saturating_mul(height).saturating_mul(4));
    for y in 0..height {
        for x in 0..width {
            rgba8.extend_from_slice(&sample(x, y));
        }
    }
    let width_u32 = u32::try_from(width).map_err(|_| "texture width exceeds u32".to_string())?;
    let height_u32 = u32::try_from(height).map_err(|_| "texture height exceeds u32".to_string())?;
    TextureAsset::new(width_u32, height_u32, rgba8).map_err(|error| error.to_string())
}

fn lcg_next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state
}

fn add_pixel(pixels: &mut [u8], width: usize, x: usize, y: usize, delta: [i32; 3]) {
    if x >= width {
        return;
    }
    let index = (y.saturating_mul(width).saturating_add(x)).saturating_mul(4);
    if let Some(slice) = pixels.get_mut(index..index.saturating_add(3)) {
        for (component, addition) in slice.iter_mut().zip(delta) {
            *component = channel_u8(i32::from(*component) + addition);
        }
    }
}

fn make_background_texture() -> Result<TextureAsset, String> {
    const BLOBS: [(i32, i32, i32, [i32; 3]); 3] = [
        (260, 520, 440, [24, 18, 62]),
        (820, 250, 380, [8, 36, 66]),
        (640, 620, 300, [44, 16, 48]),
    ];
    let mut pixels = vec![0_u8; WIDTH_PX * HEIGHT_PX * 4];
    for y in 0..HEIGHT_PX {
        let yi = i32::try_from(y).unwrap_or(0);
        let depth = i32::try_from((HEIGHT_PX - y) / 28).unwrap_or(0);
        for x in 0..WIDTH_PX {
            let xi = i32::try_from(x).unwrap_or(0);
            let mut red = 4 + depth;
            let mut green = 6 + depth / 2;
            let mut blue = 14 + depth;
            for (cx, cy, radius, color) in BLOBS {
                let dx = xi - cx;
                let dy = yi - cy;
                let distance_sq = dx.saturating_mul(dx).saturating_add(dy.saturating_mul(dy));
                let radius_sq = radius.saturating_mul(radius);
                if distance_sq < radius_sq {
                    let strength = (radius_sq - distance_sq).saturating_mul(96) / radius_sq;
                    red += color[0] * strength / 96;
                    green += color[1] * strength / 96;
                    blue += color[2] * strength / 96;
                }
            }
            let index = (y * WIDTH_PX + x) * 4;
            pixels[index] = channel_u8(red);
            pixels[index + 1] = channel_u8(green);
            pixels[index + 2] = channel_u8(blue);
            pixels[index + 3] = 255;
        }
    }
    let width_u64 = u64::try_from(WIDTH_PX).unwrap_or(1);
    let height_u64 = u64::try_from(HEIGHT_PX).unwrap_or(1);
    let mut rng = 0x9E37_79B9_7F4A_7C15_u64;
    for index in 0..STAR_COUNT {
        let x = usize::try_from(lcg_next(&mut rng) % width_u64).unwrap_or(0);
        let y = usize::try_from(lcg_next(&mut rng) % height_u64).unwrap_or(0);
        let brightness = 110 + i32::try_from(lcg_next(&mut rng) % 6).unwrap_or(0) * 24;
        let tint = match lcg_next(&mut rng) % 3 {
            0 => [brightness, brightness, brightness],
            1 => [brightness * 3 / 4, brightness * 4 / 5, brightness],
            _ => [brightness, brightness * 4 / 5, brightness * 3 / 5],
        };
        add_pixel(&mut pixels, WIDTH_PX, x, y, tint);
        if index % 23 == 0 {
            let dim = [tint[0] / 3, tint[1] / 3, tint[2] / 3];
            if x > 0 {
                add_pixel(&mut pixels, WIDTH_PX, x - 1, y, dim);
            }
            if x + 1 < WIDTH_PX {
                add_pixel(&mut pixels, WIDTH_PX, x + 1, y, dim);
            }
            if y > 0 {
                add_pixel(&mut pixels, WIDTH_PX, x, y - 1, dim);
            }
            if y + 1 < HEIGHT_PX {
                add_pixel(&mut pixels, WIDTH_PX, x, y + 1, dim);
            }
        }
    }
    TextureAsset::new(WIDTH, HEIGHT, pixels).map_err(|error| error.to_string())
}

fn make_floor_texture() -> Result<TextureAsset, String> {
    make_texture(256, 256, |x, y| {
        let cell_x = x % 16;
        let cell_y = y % 16;
        if cell_x < 2 || cell_y < 2 {
            if cell_x == 0 || cell_y == 0 {
                return [150, 245, 255, 255];
            }
            return [48, 170, 214, 255];
        }
        let checker = i32::from(((x / 16) + (y / 16)) % 2 != 0);
        rgba(10 + checker * 4, 17 + checker * 5, 34 + checker * 9)
    })
}

fn make_ring_texture() -> Result<TextureAsset, String> {
    make_texture(64, 64, |x, y| {
        let lane = (x + y * 2) % 24;
        if lane < 4 {
            [214, 250, 255, 255]
        } else if lane < 10 {
            [70, 205, 240, 255]
        } else {
            [24, 96, 150, 255]
        }
    })
}

fn make_pylon_texture() -> Result<TextureAsset, String> {
    make_texture(64, 64, |x, y| {
        let xi = i32::try_from(x).unwrap_or(0);
        let yi = i32::try_from(y).unwrap_or(0);
        if y % 16 < 2 {
            return [224, 242, 255, 255];
        }
        rgba(220 - xi * 2, 80 + xi * 2 + yi / 2, 200 + yi / 4)
    })
}

fn make_ship_texture() -> Result<TextureAsset, String> {
    make_texture(64, 64, |x, y| {
        if x % 16 == 0 || y % 32 == 0 {
            return [22, 46, 78, 255];
        }
        let shade = i32::try_from((x + y) / 2).unwrap_or(0);
        rgba(70 + shade, 170 + shade, 210 + shade / 2)
    })
}

fn make_orb_texture() -> Result<TextureAsset, String> {
    make_texture(64, 64, |x, y| {
        let swirl = (x + (y / 2) * 3) % 24;
        if swirl < 6 {
            [255, 245, 190, 255]
        } else if (x / 8 + y / 8) % 2 == 0 {
            [246, 196, 56, 255]
        } else {
            [40, 190, 176, 255]
        }
    })
}

fn make_mine_texture() -> Result<TextureAsset, String> {
    make_texture(64, 64, |x, y| {
        if (x + y) % 16 < 3 || x % 16 == 0 {
            return [235, 48, 48, 255];
        }
        if x % 8 == 4 && y % 8 == 4 {
            return [255, 150, 50, 255];
        }
        let noise = i32::try_from((x * 7 + y * 13) % 16).unwrap_or(0);
        let base = 20 + noise;
        rgba(base + 22, base / 3 + 4, base / 2 + 6)
    })
}

// ---------------------------------------------------------------------------
// Procedural meshes
// ---------------------------------------------------------------------------

type Triangle = [[f32; 3]; 3];

fn subtract(first: [f32; 3], second: [f32; 3]) -> [f32; 3] {
    [
        first[0] - second[0],
        first[1] - second[1],
        first[2] - second[2],
    ]
}

fn cross(first: [f32; 3], second: [f32; 3]) -> [f32; 3] {
    [
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    ]
}

fn normalize(vector: [f32; 3]) -> Result<[f32; 3], String> {
    let length = (vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]).sqrt();
    if !length.is_finite() || length <= f32::EPSILON {
        return Err("procedural mesh contains a degenerate triangle".to_string());
    }
    Ok([vector[0] / length, vector[1] / length, vector[2] / length])
}

fn vertex_id(value: usize) -> Result<u32, String> {
    u32::try_from(value).map_err(|_| "mesh vertex count exceeds u32".to_string())
}

fn mesh_asset(vertices: Vec<Vertex3>, indices: Vec<u32>) -> Result<MeshAsset, String> {
    MeshAsset::new(vertices, indices).map_err(|error| error.to_string())
}

fn with_normals(mesh: MeshAsset, normals: Vec<[f32; 3]>) -> Result<MeshAsset, String> {
    mesh.with_normals(normals)
        .map_err(|error| error.to_string())
}

fn flat_mesh(triangles: &[Triangle]) -> Result<MeshAsset, String> {
    let mut vertices = Vec::with_capacity(triangles.len().saturating_mul(3));
    let mut normals = Vec::with_capacity(triangles.len().saturating_mul(3));
    for triangle in triangles {
        let normal = normalize(cross(
            subtract(triangle[1], triangle[0]),
            subtract(triangle[2], triangle[0]),
        ))?;
        for position in triangle {
            let uv = [
                position[0] * 0.45 + position[2] * 0.35 + 0.5,
                position[1] * 0.5 + position[2] * 0.25 + 0.5,
            ];
            vertices.push(Vertex3::new(*position, uv));
            normals.push(normal);
        }
    }
    let count = vertex_id(vertices.len())?;
    let indices: Vec<u32> = (0..count).collect();
    let mesh = mesh_asset(vertices, indices)?;
    with_normals(mesh, normals)
}

fn ndc_quad_mesh(z: f32) -> Result<MeshAsset, String> {
    let vertices = vec![
        Vertex3::new([-1.0, -1.0, z], [0.0, 1.0]),
        Vertex3::new([1.0, -1.0, z], [1.0, 1.0]),
        Vertex3::new([1.0, 1.0, z], [1.0, 0.0]),
        Vertex3::new([-1.0, 1.0, z], [0.0, 0.0]),
    ];
    mesh_asset(vertices, vec![0, 1, 2, 0, 2, 3])
}

fn floor_disk_mesh(radius: f32) -> Result<MeshAsset, String> {
    let step = std::f32::consts::TAU / 72.0;
    let mut vertices = Vec::with_capacity(DISK_SEGMENTS + 1);
    vertices.push(Vertex3::new([0.0, 0.0, 0.0], [0.5, 0.5]));
    let mut angle = 0.0_f32;
    for _ in 0..DISK_SEGMENTS {
        let x = angle.cos() * radius;
        let z = angle.sin() * radius;
        let uv = [x / radius * 0.5 + 0.5, z / radius * 0.5 + 0.5];
        vertices.push(Vertex3::new([x, 0.0, z], uv));
        angle += step;
    }
    let mut indices = Vec::with_capacity(DISK_SEGMENTS * 3);
    for index in 0..DISK_SEGMENTS {
        let current = vertex_id(1 + index)?;
        let next = vertex_id(1 + (index + 1) % DISK_SEGMENTS)?;
        indices.extend_from_slice(&[0, next, current]);
    }
    let normals = vec![[0.0, 1.0, 0.0]; vertices.len()];
    let mesh = mesh_asset(vertices, indices)?;
    with_normals(mesh, normals)
}

fn arena_ring_mesh(inner: f32, outer: f32) -> Result<MeshAsset, String> {
    let step = std::f32::consts::TAU / 72.0;
    let u_step = 8.0 / 72.0;
    let mut vertices = Vec::with_capacity(RING_SEGMENTS * 2);
    let mut angle = 0.0_f32;
    let mut u = 0.0_f32;
    for _ in 0..RING_SEGMENTS {
        let cos_angle = angle.cos();
        let sin_angle = angle.sin();
        vertices.push(Vertex3::new(
            [cos_angle * inner, RING_Y, sin_angle * inner],
            [u, 0.0],
        ));
        vertices.push(Vertex3::new(
            [cos_angle * outer, RING_Y, sin_angle * outer],
            [u, 1.0],
        ));
        angle += step;
        u += u_step;
    }
    let mut indices = Vec::with_capacity(RING_SEGMENTS * 6);
    for index in 0..RING_SEGMENTS {
        let inner_current = vertex_id(index * 2)?;
        let outer_current = vertex_id(index * 2 + 1)?;
        let next_index = (index + 1) % RING_SEGMENTS;
        let inner_next = vertex_id(next_index * 2)?;
        let outer_next = vertex_id(next_index * 2 + 1)?;
        indices.extend_from_slice(&[
            inner_current,
            inner_next,
            outer_current,
            outer_current,
            inner_next,
            outer_next,
        ]);
    }
    let normals = vec![[0.0, 1.0, 0.0]; vertices.len()];
    let mesh = mesh_asset(vertices, indices)?;
    with_normals(mesh, normals)
}

fn sphere_mesh(radius: f32) -> Result<MeshAsset, String> {
    let lon_step = std::f32::consts::TAU / 20.0;
    let lat_step = std::f32::consts::PI / 12.0;
    let stride = ORB_SEGMENTS + 1;
    let mut vertices = Vec::with_capacity((ORB_RINGS + 1) * stride);
    let mut normals = Vec::with_capacity((ORB_RINGS + 1) * stride);
    let mut lat = -std::f32::consts::FRAC_PI_2;
    for _ in 0..=ORB_RINGS {
        let mut lon = 0.0_f32;
        for _ in 0..=ORB_SEGMENTS {
            let cos_lat = lat.cos();
            let normal = [cos_lat * lon.cos(), lat.sin(), cos_lat * lon.sin()];
            let position = [normal[0] * radius, normal[1] * radius, normal[2] * radius];
            let uv = [
                lon / std::f32::consts::TAU,
                (lat + std::f32::consts::FRAC_PI_2) / std::f32::consts::PI,
            ];
            vertices.push(Vertex3::new(position, uv));
            normals.push(normal);
            lon += lon_step;
        }
        lat += lat_step;
    }
    let mut indices = Vec::with_capacity(ORB_RINGS * ORB_SEGMENTS * 6);
    for ring in 0..ORB_RINGS {
        for segment in 0..ORB_SEGMENTS {
            let top = ring * stride + segment;
            let next_top = top + 1;
            let bottom = top + stride;
            let next_bottom = bottom + 1;
            let a = vertex_id(top)?;
            let b = vertex_id(next_top)?;
            let c = vertex_id(bottom)?;
            let d = vertex_id(next_bottom)?;
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    let mesh = mesh_asset(vertices, indices)?;
    with_normals(mesh, normals)
}

fn pylon_mesh() -> Result<MeshAsset, String> {
    const HALF_WIDTH: f32 = 0.22;
    const HEIGHT: f32 = 1.9;
    const HALF_DEPTH: f32 = 0.22;
    let w = HALF_WIDTH;
    let h = HEIGHT;
    let d = HALF_DEPTH;
    let corners = [
        [-w, 0.0, -d],
        [w, 0.0, -d],
        [w, h, -d],
        [-w, h, -d],
        [-w, 0.0, d],
        [w, 0.0, d],
        [w, h, d],
        [-w, h, d],
    ];
    let triangles = [
        [corners[4], corners[5], corners[6]],
        [corners[4], corners[6], corners[7]],
        [corners[1], corners[0], corners[3]],
        [corners[1], corners[3], corners[2]],
        [corners[0], corners[4], corners[7]],
        [corners[0], corners[7], corners[3]],
        [corners[5], corners[1], corners[2]],
        [corners[5], corners[2], corners[6]],
        [corners[3], corners[7], corners[6]],
        [corners[3], corners[6], corners[2]],
        [corners[0], corners[1], corners[5]],
        [corners[0], corners[5], corners[4]],
    ];
    flat_mesh(&triangles)
}

fn ship_mesh() -> Result<MeshAsset, String> {
    let nose = [0.0, 0.04, 0.98];
    let top = [0.0, 0.30, -0.34];
    let bottom = [0.0, -0.24, -0.27];
    let left = [-0.42, 0.0, -0.52];
    let right = [0.42, 0.0, -0.52];
    let wing_left = [-0.98, 0.0, -0.42];
    let wing_right = [0.98, 0.0, -0.42];
    let tail_left = [-0.26, 0.0, -0.74];
    let tail_right = [0.26, 0.0, -0.74];
    let triangles = [
        [nose, top, left],
        [nose, right, top],
        [nose, left, bottom],
        [nose, bottom, right],
        [left, top, right],
        [left, right, bottom],
        [left, tail_left, wing_left],
        [right, wing_right, tail_right],
    ];
    flat_mesh(&triangles)
}

fn mine_mesh() -> Result<MeshAsset, String> {
    let r = 0.74_f32;
    let x_plus = [r, 0.0, 0.0];
    let x_minus = [-r, 0.0, 0.0];
    let y_plus = [0.0, r, 0.0];
    let y_minus = [0.0, -r, 0.0];
    let z_plus = [0.0, 0.0, r];
    let z_minus = [0.0, 0.0, -r];
    let triangles = [
        [x_plus, y_plus, z_plus],
        [z_plus, y_plus, x_minus],
        [x_minus, y_plus, z_minus],
        [z_minus, y_plus, x_plus],
        [x_plus, z_plus, y_minus],
        [z_plus, x_minus, y_minus],
        [x_minus, z_minus, y_minus],
        [z_minus, x_plus, y_minus],
    ];
    flat_mesh(&triangles)
}

// ---------------------------------------------------------------------------
// Scene resources
// ---------------------------------------------------------------------------

struct SceneContent {
    background_mesh: MeshAsset,
    background_texture: TextureAsset,
    floor_mesh: MeshAsset,
    floor_texture: TextureAsset,
    ring_mesh: MeshAsset,
    ring_texture: TextureAsset,
    pylon_mesh: MeshAsset,
    pylon_texture: TextureAsset,
    ship_mesh: MeshAsset,
    ship_texture: TextureAsset,
    orb_mesh: MeshAsset,
    orb_texture: TextureAsset,
    mine_mesh: MeshAsset,
    mine_texture: TextureAsset,
    overlay_mesh: MeshAsset,
    fallback_placeholder: TextureAsset,
}

impl SceneContent {
    fn build() -> Result<Self, String> {
        Ok(Self {
            background_mesh: ndc_quad_mesh(0.98)?,
            background_texture: make_background_texture()?,
            floor_mesh: floor_disk_mesh(FLOOR_RADIUS)?,
            floor_texture: make_floor_texture()?,
            ring_mesh: arena_ring_mesh(RING_INNER_RADIUS, RING_OUTER_RADIUS)?,
            ring_texture: make_ring_texture()?,
            pylon_mesh: pylon_mesh()?,
            pylon_texture: make_pylon_texture()?,
            ship_mesh: ship_mesh()?,
            ship_texture: make_ship_texture()?,
            orb_mesh: sphere_mesh(0.6)?,
            orb_texture: make_orb_texture()?,
            mine_mesh: mine_mesh()?,
            mine_texture: make_mine_texture()?,
            overlay_mesh: ndc_quad_mesh(-1.0)?,
            fallback_placeholder: TextureAsset::new(1, 1, vec![6, 9, 16, 255])
                .map_err(|error| error.to_string())?,
        })
    }
}

struct SceneHandles {
    background_texture: ResourceHandle,
    floor_texture: ResourceHandle,
    ring_texture: ResourceHandle,
    pylon_texture: ResourceHandle,
    ship_texture: ResourceHandle,
    orb_texture: ResourceHandle,
    mine_texture: ResourceHandle,
    fallback_texture: ResourceHandle,
    background_mesh: ResourceHandle,
    floor_mesh: ResourceHandle,
    ring_mesh: ResourceHandle,
    pylon_mesh: ResourceHandle,
    ship_mesh: ResourceHandle,
    orb_mesh: ResourceHandle,
    mine_mesh: ResourceHandle,
    overlay_mesh: ResourceHandle,
    background_material: ResourceHandle,
    floor_material: ResourceHandle,
    ring_material: ResourceHandle,
    pylon_material: ResourceHandle,
    ship_material: ResourceHandle,
    ship_boost_material: ResourceHandle,
    ship_hit_material: ResourceHandle,
    orb_material: ResourceHandle,
    mine_material: ResourceHandle,
    fallback_material: ResourceHandle,
}

struct SceneMaterials {
    background: Material,
    floor: Material,
    ring: Material,
    pylon: Material,
    ship: Material,
    ship_boost: Material,
    ship_hit: Material,
    orb: Material,
    mine: Material,
    fallback: Material,
}

fn material(albedo: [f32; 4], texture: ResourceHandle) -> Result<Material, String> {
    Material::with_texture(albedo, texture)
}

impl SceneMaterials {
    fn build(handles: &SceneHandles) -> Result<Self, String> {
        Ok(Self {
            background: material([1.0, 1.0, 1.0, 1.0], handles.background_texture)?,
            floor: material([1.2, 1.2, 1.2, 1.0], handles.floor_texture)?,
            ring: material([1.8, 1.8, 1.8, 1.0], handles.ring_texture)?,
            pylon: material([1.8, 1.8, 1.9, 1.0], handles.pylon_texture)?,
            ship: material([1.4, 1.5, 1.6, 1.0], handles.ship_texture)?,
            ship_boost: material([1.9, 2.4, 2.8, 1.0], handles.ship_texture)?,
            ship_hit: material([2.0, 0.55, 0.55, 1.0], handles.ship_texture)?,
            orb: material([1.7, 1.6, 1.3, 1.0], handles.orb_texture)?,
            mine: material([1.5, 1.1, 1.1, 1.0], handles.mine_texture)?,
            fallback: material([1.0, 1.0, 1.0, 1.0], handles.fallback_texture)?,
        })
    }
}

fn insert_handle(arena: &mut ResourceArena<()>) -> Result<ResourceHandle, String> {
    arena.insert(()).map_err(|error| error.to_string())
}

impl SceneHandles {
    fn create(arena: &mut ResourceArena<()>) -> Result<Self, String> {
        Ok(Self {
            background_texture: insert_handle(arena)?,
            floor_texture: insert_handle(arena)?,
            ring_texture: insert_handle(arena)?,
            pylon_texture: insert_handle(arena)?,
            ship_texture: insert_handle(arena)?,
            orb_texture: insert_handle(arena)?,
            mine_texture: insert_handle(arena)?,
            fallback_texture: insert_handle(arena)?,
            background_mesh: insert_handle(arena)?,
            floor_mesh: insert_handle(arena)?,
            ring_mesh: insert_handle(arena)?,
            pylon_mesh: insert_handle(arena)?,
            ship_mesh: insert_handle(arena)?,
            orb_mesh: insert_handle(arena)?,
            mine_mesh: insert_handle(arena)?,
            overlay_mesh: insert_handle(arena)?,
            background_material: insert_handle(arena)?,
            floor_material: insert_handle(arena)?,
            ring_material: insert_handle(arena)?,
            pylon_material: insert_handle(arena)?,
            ship_material: insert_handle(arena)?,
            ship_boost_material: insert_handle(arena)?,
            ship_hit_material: insert_handle(arena)?,
            orb_material: insert_handle(arena)?,
            mine_material: insert_handle(arena)?,
            fallback_material: insert_handle(arena)?,
        })
    }
}

struct SceneResources {
    uploaded: bool,
    content: SceneContent,
    handles: SceneHandles,
    materials: SceneMaterials,
}

impl SceneResources {
    fn new() -> Result<Self, String> {
        let content = SceneContent::build()?;
        let mut arena = ResourceArena::new();
        let handles = SceneHandles::create(&mut arena)?;
        let materials = SceneMaterials::build(&handles)?;
        Ok(Self {
            uploaded: false,
            content,
            handles,
            materials,
        })
    }

    fn upload(&mut self, renderer: &mut dyn Renderer) -> Result<(), String> {
        if self.uploaded {
            return Ok(());
        }
        let textures = [
            (
                self.handles.background_texture,
                &self.content.background_texture,
            ),
            (self.handles.floor_texture, &self.content.floor_texture),
            (self.handles.ring_texture, &self.content.ring_texture),
            (self.handles.pylon_texture, &self.content.pylon_texture),
            (self.handles.ship_texture, &self.content.ship_texture),
            (self.handles.orb_texture, &self.content.orb_texture),
            (self.handles.mine_texture, &self.content.mine_texture),
            (
                self.handles.fallback_texture,
                &self.content.fallback_placeholder,
            ),
        ];
        for (handle, texture) in textures {
            renderer.upload_texture(handle, texture)?;
        }
        let meshes = [
            (self.handles.background_mesh, &self.content.background_mesh),
            (self.handles.floor_mesh, &self.content.floor_mesh),
            (self.handles.ring_mesh, &self.content.ring_mesh),
            (self.handles.pylon_mesh, &self.content.pylon_mesh),
            (self.handles.ship_mesh, &self.content.ship_mesh),
            (self.handles.orb_mesh, &self.content.orb_mesh),
            (self.handles.mine_mesh, &self.content.mine_mesh),
            (self.handles.overlay_mesh, &self.content.overlay_mesh),
        ];
        for (handle, mesh) in meshes {
            renderer.upload_mesh(handle, mesh)?;
        }
        let materials = [
            (self.handles.background_material, &self.materials.background),
            (self.handles.floor_material, &self.materials.floor),
            (self.handles.ring_material, &self.materials.ring),
            (self.handles.pylon_material, &self.materials.pylon),
            (self.handles.ship_material, &self.materials.ship),
            (self.handles.ship_boost_material, &self.materials.ship_boost),
            (self.handles.ship_hit_material, &self.materials.ship_hit),
            (self.handles.orb_material, &self.materials.orb),
            (self.handles.mine_material, &self.materials.mine),
            (self.handles.fallback_material, &self.materials.fallback),
        ];
        for (handle, material) in materials {
            renderer.upload_material(handle, material)?;
        }
        self.uploaded = true;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn rect(x: f32, y: f32, width: f32, height: f32) -> Result<Rect, String> {
    Rect::from_pos_size(Vec2::new(x, y), Vec2::new(width, height))
        .map_err(|error: UiError| format!("invalid UI rectangle: {error}"))
}

#[allow(clippy::large_types_passed_by_value)] // DrawCommand is moved into CommandBuffer without cloning.
fn push_command(buffer: &mut CommandBuffer, command: DrawCommand) -> Result<(), String> {
    buffer.push(command).map_err(|error| error.to_string())
}

fn index_count(mesh: &MeshAsset) -> Result<u32, String> {
    u32::try_from(mesh.indices.len()).map_err(|_| "mesh index count exceeds u32".to_string())
}

fn ga_translation(x: f32, y: f32, z: f32) -> Result<Motor, String> {
    Motor::translation(x, y, z).map_err(|error| format!("motor translation failed: {error}"))
}

fn ga_rotation(axis: [f32; 3], angle: f32) -> Result<Motor, String> {
    Motor::rotation(axis, angle).map_err(|error| format!("motor rotation failed: {error}"))
}

fn compose_motor(first: &Motor, second: &Motor) -> Result<Motor, String> {
    first
        .compose(second)
        .map_err(|error| format!("motor composition failed: {error}"))
}

fn motor_matrix(motor: &Motor) -> Result<Mat4, String> {
    motor
        .to_matrix()
        .map_err(|error| format!("motor matrix conversion failed: {error}"))
}

fn extract_position(point: &threetone::ga::Pga3d) -> Result<[f32; 3], String> {
    point
        .extract_point(GA_EPSILON)
        .map_err(|error| format!("cannot extract arena point: {error}"))
}

fn sanitize_dt(delta_seconds: f32) -> f32 {
    if delta_seconds.is_finite() && delta_seconds > 0.0 {
        delta_seconds.min(MAX_FRAME_DELTA)
    } else {
        0.0
    }
}

fn whole_seconds(value: f32) -> u32 {
    if !value.is_finite() || value <= 0.0 {
        return 0;
    }
    let mut remaining = value.ceil();
    let mut seconds = 0_u32;
    while remaining >= 1.0 && seconds < 359_999 {
        remaining -= 1.0;
        seconds = seconds.saturating_add(1);
    }
    seconds
}

fn format_clock(seconds: u32) -> String {
    format!("{:02}:{:02}", seconds / 60, seconds % 60)
}

fn cursor_axis(value: f64, maximum: f32) -> f32 {
    if !value.is_finite() {
        return 0.0;
    }
    let clamped = value.clamp(0.0, f64::from(maximum));
    // Round-trip through the decimal representation to convert without a lossy cast.
    format!("{clamped:.3}").parse::<f32>().unwrap_or(0.0)
}

fn cursor_position(snapshot: &InputSnapshot) -> Vec2 {
    Vec2::new(
        cursor_axis(snapshot.cursor.0, VIEWPORT_SIZE.x),
        cursor_axis(snapshot.cursor.1, VIEWPORT_SIZE.y),
    )
}

fn ui_key_code(code: i32) -> Option<KeyCode> {
    match code {
        KEY_ESCAPE => Some(KeyCode::Escape),
        KEY_ENTER => Some(KeyCode::Enter),
        KEY_TAB => Some(KeyCode::Tab),
        KEY_SPACE => Some(KeyCode::Space),
        KEY_RIGHT => Some(KeyCode::ArrowRight),
        KEY_LEFT => Some(KeyCode::ArrowLeft),
        KEY_DOWN => Some(KeyCode::ArrowDown),
        KEY_UP => Some(KeyCode::ArrowUp),
        _ => None,
    }
}

fn build_ui_input(snapshot: &InputSnapshot, dt: f32) -> Result<UiInput, String> {
    let mut input = UiInput::new(VIEWPORT_SIZE, PIXELS_PER_POINT)
        .map_err(|error| format!("cannot build UI input: {error}"))?;
    input
        .set_dt(dt)
        .map_err(|error| format!("invalid UI frame delta: {error}"))?;
    let cursor = cursor_position(snapshot);
    input
        .push_event(UiEvent::PointerMoved {
            pointer: PointerId::MOUSE,
            position: cursor,
        })
        .map_err(|error| error.to_string())?;
    let focus_event = if snapshot.focused {
        UiEvent::FocusGained
    } else {
        UiEvent::FocusLost
    };
    input
        .push_event(focus_event)
        .map_err(|error| error.to_string())?;

    let shift_held = snapshot
        .keys_down
        .iter()
        .any(|&code| code == KEY_SHIFT_LEFT || code == KEY_SHIFT_RIGHT);
    let modifiers = if shift_held {
        Modifiers::SHIFT
    } else {
        Modifiers::empty()
    };
    for &code in &snapshot.mouse_buttons_pressed {
        if code == MOUSE_LEFT {
            input
                .push_event(UiEvent::PointerDown {
                    pointer: PointerId::MOUSE,
                    position: cursor,
                    button: PointerButton::Primary,
                    modifiers: Modifiers::empty(),
                })
                .map_err(|error| error.to_string())?;
        }
    }
    for &code in &snapshot.mouse_buttons_released {
        if code == MOUSE_LEFT {
            input
                .push_event(UiEvent::PointerUp {
                    pointer: PointerId::MOUSE,
                    position: cursor,
                    button: PointerButton::Primary,
                    modifiers: Modifiers::empty(),
                })
                .map_err(|error| error.to_string())?;
        }
    }
    for &code in &snapshot.keys_pressed {
        if let Some(key) = ui_key_code(code) {
            input
                .push_event(UiEvent::KeyDown { key, modifiers })
                .map_err(|error| error.to_string())?;
        }
    }
    Ok(input)
}

fn arena_input_from_snapshot(snapshot: &InputSnapshot) -> ArenaInput {
    let down = |code: i32| snapshot.keys_down.contains(&code);
    let mut move_x = 0.0_f32;
    if down(KEY_A) || down(KEY_LEFT) {
        move_x -= 1.0;
    }
    if down(KEY_D) || down(KEY_RIGHT) {
        move_x += 1.0;
    }
    let mut move_z = 0.0_f32;
    if down(KEY_W) || down(KEY_UP) {
        move_z -= 1.0;
    }
    if down(KEY_S) || down(KEY_DOWN) {
        move_z += 1.0;
    }
    let boost = down(KEY_SPACE) || down(KEY_SHIFT_LEFT) || down(KEY_SHIFT_RIGHT);
    ArenaInput {
        move_x,
        move_z,
        boost,
    }
}

/// Terminate the demo process for the menu `QUIT` action.
///
/// `NativeHost` exposes no close API; the DEMO-002b contract allows exiting the
/// process from the QUIT handler. The OS reclaims the window and GL context.
fn quit_process() -> ! {
    std::process::exit(0);
}

// ---------------------------------------------------------------------------
// Audio
// ---------------------------------------------------------------------------

/// Output format requested from the platform audio backend.
const AUDIO_SPEC: AudioSpec = AudioSpec {
    sample_rate: 48_000,
    channels: 2,
    block_size: 256,
};

/// Fixed voice pool size; all event tones fit simultaneously with no heap.
const VOICE_COUNT: usize = 16;
/// Master gain applied to the mixed signal before the final `[-1, 1]` clamp.
const MASTER_GAIN: f32 = 0.9;
/// Default user volume for the demo mix.
const AUDIO_DEFAULT_VOLUME: f32 = 0.8;
/// IEEE-754 bits of `1.0_f32` (unity default volume; `to_bits` is not const on 1.70).
const VOLUME_UNITY_BITS: u32 = 0x3F80_0000;

const UI_CLICK: u32 = 1 << 0;
const ROUND_START: u32 = 1 << 1;
const ORB: u32 = 1 << 2;
const HIT: u32 = 1 << 3;
const BOOST: u32 = 1 << 4;
const WIN: u32 = 1 << 5;
const LOSE: u32 = 1 << 6;
const KNOWN_EVENTS: u32 = UI_CLICK | ROUND_START | ORB | HIT | BOOST | WIN | LOSE;
/// Event bits in the deterministic order in which [`DemoAudio::process`] spawns voices.
const EVENT_MASKS: [u32; 7] = [UI_CLICK, ROUND_START, ORB, HIT, BOOST, WIN, LOSE];

/// Ambient pad partials (A2, E3, A3), level and right-channel phase offset.
const AMBIENT_FREQUENCIES: [f32; 3] = [110.0, 164.81, 220.0];
const AMBIENT_AMPLITUDES: [f32; 3] = [0.045, 0.03, 0.035];
const AMBIENT_RIGHT_PHASE: [f32; 3] = [0.0, 1.1, 2.2];
const AMBIENT_LFO_FREQUENCY: f32 = 0.15;
const NOISE_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// Lock-free mailbox shared between the game/UI thread and the audio callback.
///
/// Events are accumulated as a bit mask (`fetch_or`) and consumed atomically by
/// [`DemoAudio::process`] through [`SharedAudio::take_events`]. The volume is
/// stored as `f32` bits in an [`AtomicU32`] clamped to `0..=1`; non-finite input
/// maps to silence. All methods are lock-free and safe to call from any thread.
#[derive(Debug)]
struct SharedAudio {
    events: AtomicU32,
    playing: AtomicBool,
    volume_bits: AtomicU32,
}

impl SharedAudio {
    fn new() -> Self {
        Self {
            events: AtomicU32::new(0),
            playing: AtomicBool::new(false),
            volume_bits: AtomicU32::new(VOLUME_UNITY_BITS),
        }
    }

    /// Raise one or more event bits. Unknown bits are ignored.
    fn trigger(&self, event: u32) {
        let masked = event & KNOWN_EVENTS;
        if masked != 0 {
            self.events.fetch_or(masked, Ordering::AcqRel);
        }
    }

    /// Atomically consume and clear all pending event bits.
    fn take_events(&self) -> u32 {
        self.events.swap(0, Ordering::AcqRel)
    }

    /// Enable/disable the ambient pad (true while a round is playing).
    fn set_playing(&self, playing: bool) {
        self.playing.store(playing, Ordering::Release);
    }

    fn is_playing(&self) -> bool {
        self.playing.load(Ordering::Acquire)
    }

    /// Set master volume in `0..=1`; non-finite values mute the output.
    fn set_volume(&self, volume: f32) {
        let clamped = if volume.is_finite() {
            volume.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.volume_bits.store(clamped.to_bits(), Ordering::Release);
    }

    /// Current master volume; defensively maps corrupted bits to silence.
    fn volume(&self) -> f32 {
        let value = f32::from_bits(self.volume_bits.load(Ordering::Acquire));
        if value.is_finite() {
            value.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

impl Default for SharedAudio {
    fn default() -> Self {
        Self::new()
    }
}

/// Waveforms synthesised by [`Voice`].
#[derive(Clone, Copy, Debug)]
enum Waveform {
    Sine,
    Square,
    Triangle,
    Noise,
}

/// One fixed-size synthesizer voice. No heap allocation, locks or panics are
/// involved in rendering a sample.
#[derive(Clone, Copy, Debug)]
struct Voice {
    active: bool,
    waveform: Waveform,
    phase: f32,
    freq_start: f32,
    freq_end: f32,
    progress: f32,
    progress_step: f32,
    delay: u32,
    remaining: u32,
    attack_remaining: u32,
    attack_step: f32,
    decay_step: f32,
    level: f32,
    gain: f32,
    pan: f32,
    noise_state: u64,
}

impl Voice {
    const INACTIVE: Self = Self {
        active: false,
        waveform: Waveform::Sine,
        phase: 0.0,
        freq_start: 0.0,
        freq_end: 0.0,
        progress: 0.0,
        progress_step: 0.0,
        delay: 0,
        remaining: 0,
        attack_remaining: 0,
        attack_step: 0.0,
        decay_step: 0.0,
        level: 0.0,
        gain: 0.0,
        pan: 0.0,
        noise_state: 1,
    };

    /// Render one stereo frame, advancing phase, envelope and delay counters.
    /// Returns `None` while the voice is inactive or still in its start delay.
    fn next_sample(&mut self, sample_rate: f32) -> Option<(f32, f32)> {
        if !self.active {
            return None;
        }
        if self.delay > 0 {
            self.delay -= 1;
            return None;
        }
        if self.remaining <= 1 {
            self.active = false;
            self.level = 0.0;
            return None;
        }
        let frequency = (self.freq_end - self.freq_start).mul_add(self.progress, self.freq_start);
        let increment = std::f32::consts::TAU * frequency / sample_rate;
        let raw = match self.waveform {
            Waveform::Sine => self.phase.sin(),
            Waveform::Square => {
                if self.phase.sin() >= 0.0 {
                    1.0
                } else {
                    -1.0
                }
            }
            Waveform::Triangle => (2.0 / std::f32::consts::PI) * self.phase.sin().asin(),
            Waveform::Noise => {
                self.noise_state = self
                    .noise_state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let bits = u32::try_from(self.noise_state >> 40).unwrap_or(0);
                u32_to_f32(bits) / 8_388_607.5 - 1.0
            }
        };
        self.phase = (self.phase + increment) % std::f32::consts::TAU;
        if self.attack_remaining > 0 {
            self.attack_remaining -= 1;
            self.level = (self.level + self.attack_step).min(self.gain);
        } else {
            self.level = (self.level - self.decay_step).max(0.0);
        }
        self.progress = (self.progress + self.progress_step).min(1.0);
        self.remaining -= 1;
        if self.remaining == 0 {
            self.active = false;
        }
        let sample = raw * self.level;
        let left_gain = if self.pan > 0.0 { 1.0 - self.pan } else { 1.0 };
        let right_gain = if self.pan < 0.0 { 1.0 + self.pan } else { 1.0 };
        Some((sample * left_gain, sample * right_gain))
    }
}

/// Immutable description of one event tone (durations are in integer milliseconds
/// so frame counts are computed without lossy float casts).
#[derive(Clone, Copy)]
struct Tone {
    waveform: Waveform,
    freq_start: f32,
    freq_end: f32,
    duration_ms: u32,
    delay_ms: u32,
    gain: f32,
    pan: f32,
}

const fn tone(
    waveform: Waveform,
    freq_start: f32,
    freq_end: f32,
    duration_ms: u32,
    delay_ms: u32,
    gain: f32,
    pan: f32,
) -> Tone {
    Tone {
        waveform,
        freq_start,
        freq_end,
        duration_ms,
        delay_ms,
        gain,
        pan,
    }
}

const UI_CLICK_TONES: [Tone; 1] = [tone(Waveform::Sine, 1_568.0, 1_568.0, 50, 0, 0.22, 0.0)];
const ROUND_START_TONES: [Tone; 3] = [
    tone(Waveform::Triangle, 523.25, 523.25, 140, 0, 0.18, -0.3),
    tone(Waveform::Triangle, 659.25, 659.25, 140, 90, 0.18, 0.0),
    tone(Waveform::Triangle, 783.99, 783.99, 140, 180, 0.18, 0.3),
];
const ORB_TONES: [Tone; 1] = [tone(Waveform::Sine, 660.0, 1_320.0, 150, 0, 0.22, 0.0)];
const HIT_TONES: [Tone; 2] = [
    tone(Waveform::Noise, 0.0, 0.0, 220, 0, 0.35, 0.0),
    tone(Waveform::Square, 140.0, 60.0, 180, 0, 0.25, 0.0),
];
const BOOST_TONES: [Tone; 1] = [tone(Waveform::Triangle, 420.0, 1_500.0, 180, 0, 0.2, 0.0)];
const WIN_TONES: [Tone; 4] = [
    tone(Waveform::Triangle, 523.25, 523.25, 150, 0, 0.2, -0.35),
    tone(Waveform::Triangle, 659.25, 659.25, 150, 100, 0.2, -0.1),
    tone(Waveform::Triangle, 783.99, 783.99, 150, 200, 0.2, 0.1),
    tone(Waveform::Triangle, 1_046.5, 1_046.5, 180, 300, 0.2, 0.35),
];
const LOSE_TONES: [Tone; 4] = [
    tone(Waveform::Square, 523.25, 523.25, 160, 0, 0.16, -0.35),
    tone(Waveform::Square, 415.3, 415.3, 160, 120, 0.16, -0.1),
    tone(Waveform::Square, 349.23, 349.23, 160, 240, 0.16, 0.1),
    tone(Waveform::Square, 261.63, 261.63, 200, 360, 0.16, 0.35),
];

/// Convert the high/low 16-bit halves of `value` into `f32` without a lossy
/// `as` cast (avoids `clippy::cast_precision_loss`; pure integer arithmetic).
fn u32_to_f32(value: u32) -> f32 {
    let high = u16::try_from(value >> 16).unwrap_or(u16::MAX);
    let low = u16::try_from(value & 0xFFFF).unwrap_or(0);
    f32::from(high).mul_add(65_536.0, f32::from(low))
}

/// Frame count for a duration in milliseconds, rounded up. Saturates to
/// `u32::MAX` instead of panicking for extreme (valid) sample rates.
fn frames_for_ms(milliseconds: u32, sample_rate: u32) -> u32 {
    let numerator = u64::from(sample_rate).saturating_mul(u64::from(milliseconds));
    let frames = numerator.saturating_add(999) / 1_000;
    u32::try_from(frames).unwrap_or(u32::MAX)
}

/// Clamp a mixed sample to `[-1, 1]`; non-finite values become silence.
fn finalize_sample(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Deterministic, allocation-free demo synthesizer.
///
/// # Voice allocation
///
/// The first inactive slot is used. When all [`VOICE_COUNT`] slots are busy the
/// voice with the smallest effective remaining time (`remaining + delay`, i.e.
/// the one closest to finishing) is replaced; ties keep the lowest index. Event
/// bits are processed in [`EVENT_MASKS`] order and each event's tones in table
/// order, so two processors that receive the same event stream and playing flag
/// produce bit-identical output.
///
/// # Channel layout and output
///
/// Mono (`channels == 1`) receives the average of the left/right mix; layouts
/// with two or more channels put left/right on channels 0/1 and zero-fill the
/// rest. Every sample is clamped to `[-1, 1]` and non-finite values are mapped
/// to `0.0`. `process` performs no allocation, locking, printing or panicking.
struct DemoAudio {
    shared: Arc<SharedAudio>,
    prepared: Option<AudioSpec>,
    voices: [Voice; VOICE_COUNT],
    ambient_phase: [f32; 3],
    ambient_lfo: f32,
    ambient_inc: [f32; 3],
    ambient_lfo_inc: f32,
}

impl DemoAudio {
    fn new(shared: Arc<SharedAudio>) -> Self {
        Self {
            shared,
            prepared: None,
            voices: [Voice::INACTIVE; VOICE_COUNT],
            ambient_phase: [0.0; 3],
            ambient_lfo: 0.0,
            ambient_inc: [0.0; 3],
            ambient_lfo_inc: 0.0,
        }
    }

    /// Reset voices and oscillator phases (used by `prepare` and `reset`).
    fn silence(&mut self) {
        self.voices = [Voice::INACTIVE; VOICE_COUNT];
        self.ambient_phase = [0.0; 3];
        self.ambient_lfo = 0.0;
    }

    /// Deterministic tick of the ambient pad; advances its phases in place.
    fn ambient_frame(&mut self) -> (f32, f32) {
        let lfo = 0.75 + 0.25 * self.ambient_lfo.sin();
        let increments = self.ambient_inc;
        let mut left = 0.0_f32;
        let mut right = 0.0_f32;
        for (((phase, increment), amplitude), offset) in self
            .ambient_phase
            .iter_mut()
            .zip(increments)
            .zip(AMBIENT_AMPLITUDES)
            .zip(AMBIENT_RIGHT_PHASE)
        {
            let current = *phase;
            let level = amplitude * lfo;
            left += current.sin() * level;
            right += (current + offset).sin() * level;
            *phase = (current + increment) % std::f32::consts::TAU;
        }
        self.ambient_lfo = (self.ambient_lfo + self.ambient_lfo_inc) % std::f32::consts::TAU;
        (left, right)
    }

    /// Spawn all voices for one event bit, in deterministic table order.
    fn spawn_event(&mut self, event: u32, spec: AudioSpec) {
        let (event_index, tones): (u32, &'static [Tone]) = match event {
            UI_CLICK => (0, &UI_CLICK_TONES[..]),
            ROUND_START => (1, &ROUND_START_TONES[..]),
            ORB => (2, &ORB_TONES[..]),
            HIT => (3, &HIT_TONES[..]),
            BOOST => (4, &BOOST_TONES[..]),
            WIN => (5, &WIN_TONES[..]),
            LOSE => (6, &LOSE_TONES[..]),
            _ => return,
        };
        for (tone_index, tone) in tones.iter().enumerate() {
            let index = u64::try_from(tone_index).unwrap_or(0);
            let seed = NOISE_SEED ^ (u64::from(event_index) << 32) ^ index;
            self.spawn_voice(spec, tone, seed);
        }
    }

    /// Spawn one voice into the slot chosen by the documented replacement policy.
    fn spawn_voice(&mut self, spec: AudioSpec, tone: &Tone, seed: u64) {
        let total = frames_for_ms(tone.duration_ms, spec.sample_rate);
        if total == 0 || !tone.gain.is_finite() || tone.gain <= 0.0 {
            return;
        }
        let delay = frames_for_ms(tone.delay_ms, spec.sample_rate);
        let attack_frames = (total / 8).clamp(1, total);
        let decay_frames = total.saturating_sub(attack_frames).max(1);
        let progress_step = 1.0 / u32_to_f32(total);
        let pan = if tone.pan.is_finite() {
            tone.pan.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let voice = Voice {
            active: true,
            waveform: tone.waveform,
            phase: 0.0,
            freq_start: tone.freq_start,
            freq_end: tone.freq_end,
            progress: 0.0,
            progress_step,
            delay,
            remaining: total,
            attack_remaining: attack_frames,
            attack_step: tone.gain / u32_to_f32(attack_frames),
            decay_step: tone.gain / u32_to_f32(decay_frames),
            level: 0.0,
            gain: tone.gain.min(1.0),
            pan,
            noise_state: seed | 1,
        };
        let mut chosen = 0_usize;
        let mut best_remaining = u32::MAX;
        for (index, candidate) in self.voices.iter().enumerate() {
            if !candidate.active {
                chosen = index;
                break;
            }
            let effective = candidate.remaining.saturating_add(candidate.delay);
            if index == 0 || effective < best_remaining {
                best_remaining = effective;
                chosen = index;
            }
        }
        if let Some(slot) = self.voices.get_mut(chosen) {
            *slot = voice;
        }
    }
}

impl AudioProcessor for DemoAudio {
    fn prepare(&mut self, spec: AudioSpec) -> Result<(), AudioNodeError> {
        let spec = spec.validate()?;
        let sample_rate = u32_to_f32(spec.sample_rate);
        for (increment, frequency) in self.ambient_inc.iter_mut().zip(AMBIENT_FREQUENCIES) {
            *increment = std::f32::consts::TAU * frequency / sample_rate;
        }
        self.ambient_lfo_inc = std::f32::consts::TAU * AMBIENT_LFO_FREQUENCY / sample_rate;
        self.prepared = Some(spec);
        self.silence();
        Ok(())
    }

    fn process(&mut self, output: &mut AudioBuffer) -> Result<(), AudioNodeError> {
        let spec = self.prepared.ok_or(AudioNodeError::NotPrepared)?;
        if output.spec() != spec {
            return Err(AudioNodeError::SpecMismatch);
        }
        let events = self.shared.take_events();
        if events != 0 {
            for &event in &EVENT_MASKS {
                if events & event != 0 {
                    self.spawn_event(event, spec);
                }
            }
        }
        let playing = self.shared.is_playing();
        let master = MASTER_GAIN * self.shared.volume();
        let sample_rate = u32_to_f32(spec.sample_rate);
        let channels = usize::from(spec.channels);
        let frames = output.frames();
        let samples = output.samples_mut();
        for frame in 0..frames {
            let (mut left, mut right) = if playing {
                self.ambient_frame()
            } else {
                (0.0, 0.0)
            };
            for voice in &mut self.voices {
                if let Some((voice_left, voice_right)) = voice.next_sample(sample_rate) {
                    left += voice_left;
                    right += voice_right;
                }
            }
            let base = frame * channels;
            if let Some(slot) = samples.get_mut(base..base + channels) {
                if channels == 1 {
                    slot[0] = finalize_sample((left + right) * 0.5 * master);
                } else {
                    slot[0] = finalize_sample(left * master);
                    slot[1] = finalize_sample(right * master);
                    for extra in &mut slot[2..] {
                        *extra = 0.0;
                    }
                }
            }
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.silence();
    }
}

// ---------------------------------------------------------------------------
// Application
// ---------------------------------------------------------------------------

struct ArenaDemoApp {
    state: AppState,
    run: ArenaRun,
    audio: Arc<SharedAudio>,
    next_seed: u64,
    accumulator: f32,
    world_time: f32,
    hit_flash: f32,
    show_controls: bool,
    boost_active: bool,
    camera_focus: [f32; 3],
    player_yaw: f32,
    camera: Camera,
    ui: Ui,
    pending: Vec<PendingText>,
    text: TextCache,
    viewport: [u32; 2],
    resources: Option<SceneResources>,
    ui_mode: UiMode,
    commands: CommandBuffer,
}

impl ArenaDemoApp {
    fn new() -> Result<Self, String> {
        let font = load_system_font()?;
        let text = TextCache::new(font)?;
        let ui = Ui::new(build_theme()).map_err(|error| format!("invalid UI theme: {error}"))?;
        let camera = Camera::default();
        let run = ArenaRun::new(INITIAL_SEED);
        let audio = Arc::new(SharedAudio::new());
        audio.set_volume(AUDIO_DEFAULT_VOLUME);
        Ok(Self {
            state: AppState::Menu,
            run,
            audio,
            next_seed: INITIAL_SEED.wrapping_add(1),
            accumulator: 0.0,
            world_time: 0.0,
            hit_flash: 0.0,
            show_controls: false,
            boost_active: false,
            camera_focus: [0.0, 0.6, 0.0],
            player_yaw: 0.0,
            camera,
            ui,
            pending: Vec::new(),
            text,
            viewport: [WIDTH, HEIGHT],
            resources: None,
            ui_mode: UiMode::Auto,
            commands: CommandBuffer::default(),
        })
    }

    fn enter_menu(&mut self) {
        let seed = self.next_seed;
        self.next_seed = self.next_seed.wrapping_add(1);
        self.run = ArenaRun::new(seed);
        self.state = AppState::Menu;
        self.accumulator = 0.0;
        self.hit_flash = 0.0;
        self.boost_active = false;
        self.show_controls = false;
        self.player_yaw = 0.0;
        self.audio.set_playing(false);
    }

    fn start_new_round(&mut self) -> Result<(), String> {
        let seed = self.next_seed;
        self.next_seed = self.next_seed.wrapping_add(1);
        self.run = ArenaRun::new(seed);
        self.state = AppState::Playing;
        self.accumulator = 0.0;
        self.hit_flash = 0.0;
        self.boost_active = false;
        self.player_yaw = 0.0;
        self.camera_focus = extract_position(&self.run.player_position())?;
        self.audio.set_playing(true);
        self.audio.trigger(ROUND_START);
        Ok(())
    }

    fn apply_action(&mut self, action: Option<UiAction>) -> Result<(), String> {
        match action {
            None => {}
            Some(UiAction::StartRound) => self.start_new_round()?,
            Some(UiAction::ToggleControls) => self.show_controls = !self.show_controls,
            Some(UiAction::Resume) => {
                self.state = AppState::Playing;
                self.accumulator = 0.0;
                self.audio.set_playing(true);
            }
            Some(UiAction::MainMenu) => self.enter_menu(),
            Some(UiAction::Quit) => quit_process(),
        }
        Ok(())
    }

    fn handle_escape(&mut self, snapshot: &InputSnapshot) {
        if !snapshot.keys_pressed.contains(&KEY_ESCAPE) {
            return;
        }
        match self.state {
            AppState::Playing => {
                self.state = AppState::Paused;
                self.accumulator = 0.0;
                self.boost_active = false;
                self.audio.set_playing(false);
            }
            AppState::Paused => {
                self.state = AppState::Playing;
                self.accumulator = 0.0;
                self.audio.set_playing(true);
            }
            AppState::Menu | AppState::Result(_) => {}
        }
    }

    fn update_menu(&mut self, dt: f32) -> Result<(), String> {
        self.world_time += dt;
        self.accumulator += dt;
        let mut substeps = 0_u32;
        while self.accumulator >= FIXED_STEP && substeps < MAX_SUBSTEPS {
            self.run
                .step(FIXED_STEP, &ArenaInput::default())
                .map_err(|error| format!("preview simulation failed: {error}"))?;
            self.accumulator -= FIXED_STEP;
            substeps += 1;
            if self.run.phase() != ArenaPhase::Running {
                let seed = self.next_seed;
                self.next_seed = self.next_seed.wrapping_add(1);
                self.run = ArenaRun::new(seed);
                self.accumulator = 0.0;
                break;
            }
        }
        if substeps == MAX_SUBSTEPS && self.accumulator >= FIXED_STEP {
            self.accumulator = 0.0;
        }
        Ok(())
    }

    fn update_playing(&mut self, dt: f32, snapshot: &InputSnapshot) -> Result<(), String> {
        let input = arena_input_from_snapshot(snapshot);
        if input.boost && !self.boost_active {
            self.audio.trigger(BOOST);
        }
        self.boost_active = input.boost;
        self.accumulator += dt;
        let mut substeps = 0_u32;
        while self.accumulator >= FIXED_STEP && substeps < MAX_SUBSTEPS {
            let lives_before = self.run.lives();
            let score_before = self.run.score();
            self.run
                .step(FIXED_STEP, &input)
                .map_err(|error| format!("simulation step failed: {error}"))?;
            if self.run.score() > score_before {
                self.audio.trigger(ORB);
            }
            if self.run.lives() < lives_before {
                self.hit_flash = HIT_COOLDOWN;
                self.audio.trigger(HIT);
            } else {
                self.hit_flash = (self.hit_flash - FIXED_STEP).max(0.0);
            }
            self.accumulator -= FIXED_STEP;
            self.world_time += FIXED_STEP;
            substeps += 1;
            match self.run.phase() {
                ArenaPhase::Running => {}
                ArenaPhase::Won => {
                    self.state = AppState::Result(RoundOutcome::Won);
                    self.accumulator = 0.0;
                    self.boost_active = false;
                    self.audio.set_playing(false);
                    self.audio.trigger(WIN);
                    break;
                }
                ArenaPhase::Lost => {
                    self.state = AppState::Result(RoundOutcome::Lost);
                    self.accumulator = 0.0;
                    self.boost_active = false;
                    self.audio.set_playing(false);
                    self.audio.trigger(LOSE);
                    break;
                }
            }
        }
        if substeps == MAX_SUBSTEPS && self.accumulator >= FIXED_STEP {
            self.accumulator = 0.0;
        }
        let velocity = self.run.player_velocity();
        if velocity[0].hypot(velocity[2]) > 0.05 {
            self.player_yaw = velocity[0].atan2(velocity[2]);
        }
        Ok(())
    }

    fn update_camera(&mut self, dt: f32) -> Result<(), String> {
        match self.state {
            AppState::Menu => {
                let angle = self.world_time * 0.25;
                let eye = [angle.sin() * 13.5, 8.5, angle.cos() * 13.5];
                self.camera
                    .look_at(eye, [0.0, 0.4, 0.0], [0.0, 1.0, 0.0])
                    .map_err(|error| format!("menu camera failed: {error}"))?;
            }
            AppState::Playing => {
                let player = extract_position(&self.run.player_position())?;
                let alpha = (dt * 8.0).clamp(0.0, 1.0);
                for (focus, target) in self.camera_focus.iter_mut().zip(player) {
                    *focus += (target - *focus) * alpha;
                }
                let eye = [
                    self.camera_focus[0],
                    self.camera_focus[1] + 11.0,
                    self.camera_focus[2] + 14.5,
                ];
                let target = [self.camera_focus[0], 0.7, self.camera_focus[2]];
                self.camera
                    .look_at(eye, target, [0.0, 1.0, 0.0])
                    .map_err(|error| format!("follow camera failed: {error}"))?;
            }
            AppState::Paused | AppState::Result(_) => {}
        }
        Ok(())
    }

    fn draw_panel(&mut self, area: Rect, color: Color) -> Result<(), String> {
        self.ui
            .draw_list_mut()
            .rect_logical(area, PIXELS_PER_POINT, color, 0, UiShader::Rect)
            .map_err(|error| error.to_string())
    }

    fn queue_text(&mut self, slot: TextSlot, text: &str, area: Rect, style: TextStyle) {
        self.pending.push(PendingText {
            slot,
            text: text.to_owned(),
            rect: area,
            style,
        });
    }

    fn draw_button(
        &mut self,
        key: &str,
        label: &str,
        slot: TextSlot,
        area: Rect,
        font_size: f32,
    ) -> Result<bool, String> {
        let response = self
            .ui
            .button(key, area, true)
            .map_err(|error| format!("button {key} failed: {error}"))?;
        let color = if response.focused() {
            TEXT_ACCENT
        } else if response.pressed() {
            TEXT_GOLD
        } else if response.hovered() {
            TEXT_WHITE
        } else {
            TEXT_BUTTON
        };
        self.queue_text(slot, label, area, TextStyle::centered(font_size, color));
        let clicked = response.clicked();
        if clicked {
            self.audio.trigger(UI_CLICK);
        }
        Ok(clicked)
    }

    fn layout_screen(&mut self) -> Result<Option<UiAction>, String> {
        match self.state {
            AppState::Menu => self.layout_menu(),
            AppState::Playing => self.layout_hud(),
            AppState::Paused => self.layout_paused(),
            AppState::Result(outcome) => self.layout_result(outcome),
        }
    }

    fn layout_menu(&mut self) -> Result<Option<UiAction>, String> {
        self.draw_panel(rect(230.0, 55.0, 640.0, 610.0)?, Color::new(6, 12, 24, 150))?;
        self.draw_panel(
            rect(230.0, 55.0, 640.0, 4.0)?,
            Color::new(90, 220, 255, 225),
        )?;
        self.queue_text(
            TextSlot::Title,
            UI_TITLE,
            rect(260.0, 82.0, 580.0, 88.0)?,
            TextStyle::centered(66.0, TEXT_ACCENT),
        );
        self.queue_text(
            TextSlot::Subtitle,
            UI_SUBTITLE,
            rect(260.0, 170.0, 580.0, 34.0)?,
            TextStyle::centered(20.0, TEXT_MUTED),
        );

        let buttons = [
            (
                TextSlot::MenuPlay,
                UI_MENU_PLAY,
                "menu.play",
                230.0,
                UiAction::StartRound,
            ),
            (
                TextSlot::MenuControls,
                UI_MENU_CONTROLS,
                "menu.controls",
                304.0,
                UiAction::ToggleControls,
            ),
            (
                TextSlot::MenuQuit,
                UI_MENU_QUIT,
                "menu.quit",
                378.0,
                UiAction::Quit,
            ),
        ];
        let mut action = None;
        for (slot, label, key, y, button_action) in buttons {
            let area = rect(370.0, y, 360.0, 58.0)?;
            if self.draw_button(key, label, slot, area, 28.0)? {
                action = Some(button_action);
            }
        }

        if self.show_controls {
            self.draw_panel(
                rect(360.0, 460.0, 380.0, 180.0)?,
                Color::new(4, 10, 20, 195),
            )?;
            self.queue_text(
                TextSlot::ControlsHeader,
                UI_MENU_CONTROLS,
                rect(360.0, 466.0, 380.0, 28.0)?,
                TextStyle::centered(20.0, TEXT_ACCENT),
            );
            self.queue_text(
                TextSlot::ControlsBody,
                UI_CONTROLS_BODY,
                rect(378.0, 498.0, 344.0, 134.0)?,
                TextStyle::left(15.0, TEXT_WHITE),
            );
        }
        Ok(action)
    }

    fn layout_hud(&mut self) -> Result<Option<UiAction>, String> {
        let panel_color = Color::new(6, 12, 24, 165);
        let score_panel = rect(24.0, 20.0, 240.0, 54.0)?;
        let time_panel = rect(420.0, 20.0, 260.0, 54.0)?;
        let lives_panel = rect(836.0, 20.0, 240.0, 54.0)?;
        self.draw_panel(score_panel, panel_color)?;
        self.draw_panel(time_panel, panel_color)?;
        self.draw_panel(lives_panel, panel_color)?;

        let score = self.run.score();
        let target = self.run.target_score();
        let lives = self.run.lives();
        let seconds = whole_seconds(self.run.time_left());
        self.queue_text(
            TextSlot::HudScore,
            &hud_score_text(score, target),
            score_panel,
            TextStyle::centered(26.0, TEXT_ACCENT),
        );
        self.queue_text(
            TextSlot::HudTime,
            &hud_time_text(seconds),
            time_panel,
            TextStyle::centered(26.0, TEXT_WHITE),
        );
        let lives_color = if lives <= 1 { TEXT_DANGER } else { TEXT_WHITE };
        self.queue_text(
            TextSlot::HudLives,
            &hud_lives_text(lives),
            lives_panel,
            TextStyle::centered(26.0, lives_color),
        );

        let boost_panel = rect(24.0, 648.0, 260.0, 48.0)?;
        let boost_panel_color = if self.boost_active {
            Color::new(10, 52, 74, 195)
        } else {
            panel_color
        };
        self.draw_panel(boost_panel, boost_panel_color)?;
        self.draw_panel(rect(36.0, 678.0, 236.0, 8.0)?, Color::new(20, 34, 52, 220))?;
        let (boost_label, boost_color) = if self.boost_active {
            (UI_BOOST_ACTIVE, TEXT_ACCENT)
        } else {
            (UI_BOOST_READY, TEXT_MUTED)
        };
        if self.boost_active {
            self.draw_panel(
                rect(36.0, 678.0, 236.0, 8.0)?,
                Color::new(90, 230, 255, 255),
            )?;
        }
        self.queue_text(
            TextSlot::HudBoost,
            boost_label,
            rect(24.0, 650.0, 260.0, 28.0)?,
            TextStyle::centered(20.0, boost_color),
        );

        let hint_panel = rect(320.0, 654.0, 460.0, 42.0)?;
        self.draw_panel(hint_panel, panel_color)?;
        self.queue_text(
            TextSlot::HudHint,
            UI_HUD_HINT,
            hint_panel,
            TextStyle::centered(15.0, TEXT_MUTED),
        );
        Ok(None)
    }

    fn layout_paused(&mut self) -> Result<Option<UiAction>, String> {
        self.draw_panel(
            rect(0.0, 0.0, VIEWPORT_SIZE.x, VIEWPORT_SIZE.y)?,
            Color::new(2, 4, 10, 160),
        )?;
        self.draw_panel(
            rect(310.0, 130.0, 480.0, 460.0)?,
            Color::new(6, 12, 24, 215),
        )?;
        self.draw_panel(
            rect(310.0, 130.0, 480.0, 4.0)?,
            Color::new(90, 220, 255, 225),
        )?;
        self.queue_text(
            TextSlot::PauseTitle,
            UI_PAUSED,
            rect(310.0, 158.0, 480.0, 66.0)?,
            TextStyle::centered(48.0, TEXT_ACCENT),
        );
        let buttons = [
            (
                TextSlot::PauseResume,
                UI_RESUME,
                "pause.resume",
                258.0,
                UiAction::Resume,
            ),
            (
                TextSlot::PauseRestart,
                UI_RESTART,
                "pause.restart",
                330.0,
                UiAction::StartRound,
            ),
            (
                TextSlot::PauseMenu,
                UI_MAIN_MENU,
                "pause.menu",
                402.0,
                UiAction::MainMenu,
            ),
        ];
        let mut action = None;
        for (slot, label, key, y, button_action) in buttons {
            let area = rect(390.0, y, 320.0, 56.0)?;
            if self.draw_button(key, label, slot, area, 26.0)? {
                action = Some(button_action);
            }
        }
        self.queue_text(
            TextSlot::PauseHint,
            UI_PAUSE_HINT,
            rect(310.0, 486.0, 480.0, 30.0)?,
            TextStyle::centered(17.0, TEXT_MUTED),
        );
        Ok(action)
    }

    fn layout_result(&mut self, outcome: RoundOutcome) -> Result<Option<UiAction>, String> {
        let (title, title_color, accent) = match outcome {
            RoundOutcome::Won => (UI_VICTORY, TEXT_SUCCESS, Color::new(120, 255, 200, 225)),
            RoundOutcome::Lost => (UI_DEFEAT, TEXT_DANGER, Color::new(255, 110, 110, 225)),
        };
        self.draw_panel(
            rect(0.0, 0.0, VIEWPORT_SIZE.x, VIEWPORT_SIZE.y)?,
            Color::new(2, 4, 10, 140),
        )?;
        self.draw_panel(
            rect(280.0, 110.0, 540.0, 500.0)?,
            Color::new(6, 12, 24, 215),
        )?;
        self.draw_panel(rect(280.0, 110.0, 540.0, 4.0)?, accent)?;
        self.queue_text(
            TextSlot::ResultTitle,
            title,
            rect(280.0, 138.0, 540.0, 80.0)?,
            TextStyle::centered(56.0, title_color),
        );
        let score = self.run.score();
        let target = self.run.target_score();
        let elapsed = whole_seconds(self.run.elapsed());
        self.queue_text(
            TextSlot::ResultDetail,
            &result_detail_text(score, target, elapsed),
            rect(280.0, 250.0, 540.0, 44.0)?,
            TextStyle::centered(24.0, TEXT_WHITE),
        );
        let buttons = [
            (
                TextSlot::ResultAgain,
                UI_PLAY_AGAIN,
                "result.again",
                370.0,
                UiAction::StartRound,
            ),
            (
                TextSlot::ResultMenu,
                UI_MAIN_MENU,
                "result.menu",
                442.0,
                UiAction::MainMenu,
            ),
        ];
        let mut action = None;
        for (slot, label, key, y, button_action) in buttons {
            let area = rect(390.0, y, 320.0, 56.0)?;
            if self.draw_button(key, label, slot, area, 26.0)? {
                action = Some(button_action);
            }
        }
        self.queue_text(
            TextSlot::ResultHint,
            UI_RESULT_HINT,
            rect(280.0, 528.0, 540.0, 30.0)?,
            TextStyle::centered(15.0, TEXT_MUTED),
        );
        Ok(action)
    }

    fn record_background(&mut self) -> Result<(), String> {
        let resources = self
            .resources
            .as_ref()
            .ok_or_else(|| "scene resources are not initialized".to_string())?;
        let content = &resources.content;
        let handles = &resources.handles;
        push_command(
            &mut self.commands,
            DrawCommand::Clear {
                color: [0.004, 0.006, 0.018, 1.0],
                depth: 1.0,
            },
        )?;
        push_command(
            &mut self.commands,
            DrawCommand::SetCamera {
                view: identity(),
                projection: identity(),
            },
        )?;
        push_command(
            &mut self.commands,
            DrawCommand::DrawIndexed {
                mesh: handles.background_mesh,
                material: handles.background_material,
                model: identity(),
                index_count: index_count(&content.background_mesh)?,
            },
        )
    }

    fn record_environment(&mut self) -> Result<(), String> {
        let view = *self.camera.view();
        let projection = *self.camera.projection();
        push_command(
            &mut self.commands,
            DrawCommand::SetCamera { view, projection },
        )?;
        let resources = self
            .resources
            .as_ref()
            .ok_or_else(|| "scene resources are not initialized".to_string())?;
        let content = &resources.content;
        let handles = &resources.handles;
        push_command(
            &mut self.commands,
            DrawCommand::DrawIndexed {
                mesh: handles.floor_mesh,
                material: handles.floor_material,
                model: identity(),
                index_count: index_count(&content.floor_mesh)?,
            },
        )?;
        push_command(
            &mut self.commands,
            DrawCommand::DrawIndexed {
                mesh: handles.ring_mesh,
                material: handles.ring_material,
                model: identity(),
                index_count: index_count(&content.ring_mesh)?,
            },
        )?;
        let pylon_indices = index_count(&content.pylon_mesh)?;
        let step = std::f32::consts::TAU / 8.0;
        let mut angle = 0.0_f32;
        for _ in 0..PYLON_COUNT {
            let x = angle.cos() * PYLON_RADIUS;
            let z = angle.sin() * PYLON_RADIUS;
            let translation = ga_translation(x, 0.0, z)?;
            let orient = ga_rotation([0.0, 1.0, 0.0], -angle)?;
            let pose = compose_motor(&translation, &orient)?;
            let model = motor_matrix(&pose)?;
            push_command(
                &mut self.commands,
                DrawCommand::DrawIndexed {
                    mesh: handles.pylon_mesh,
                    material: handles.pylon_material,
                    model,
                    index_count: pylon_indices,
                },
            )?;
            angle += step;
        }
        Ok(())
    }

    fn record_actors(&mut self) -> Result<(), String> {
        let resources = self
            .resources
            .as_ref()
            .ok_or_else(|| "scene resources are not initialized".to_string())?;
        let content = &resources.content;
        let handles = &resources.handles;

        let player = extract_position(&self.run.player_position())?;
        let bob = (self.world_time * 3.4).sin() * 0.06;
        let velocity = self.run.player_velocity();
        let lateral = velocity[0] * self.player_yaw.cos() - velocity[2] * self.player_yaw.sin();
        let max_speed = PLAYER_SPEED * BOOST_MULTIPLIER;
        let roll = -(lateral / max_speed).clamp(-1.0, 1.0) * 0.38;
        let translation = ga_translation(player[0], player[1] + bob, player[2])?;
        let yaw_motor = ga_rotation([0.0, 1.0, 0.0], self.player_yaw)?;
        let roll_motor = ga_rotation([0.0, 0.0, 1.0], roll)?;
        let pose = compose_motor(&translation, &yaw_motor)?;
        let pose = compose_motor(&pose, &roll_motor)?;
        let player_model = motor_matrix(&pose)?;
        let hit_blink = self.hit_flash > 0.0 && (self.hit_flash * 18.0).sin() >= 0.0;
        let player_material = if hit_blink {
            handles.ship_hit_material
        } else if self.boost_active {
            handles.ship_boost_material
        } else {
            handles.ship_material
        };
        push_command(
            &mut self.commands,
            DrawCommand::DrawIndexed {
                mesh: handles.ship_mesh,
                material: player_material,
                model: player_model,
                index_count: index_count(&content.ship_mesh)?,
            },
        )?;

        let orb_indices = index_count(&content.orb_mesh)?;
        let mut phase = 0.0_f32;
        for orb in self.run.orbs() {
            let position = extract_position(&orb.position)?;
            let hover = 0.16 + (self.world_time * 2.4 + phase).sin() * 0.12;
            let translation = ga_translation(position[0], position[1] + hover, position[2])?;
            let spin_y = ga_rotation([0.0, 1.0, 0.0], self.world_time * 1.6 + phase)?;
            let spin_x = ga_rotation([1.0, 0.0, 0.0], self.world_time * 0.9 + phase * 0.5)?;
            let pose = compose_motor(&translation, &spin_y)?;
            let pose = compose_motor(&pose, &spin_x)?;
            let model = motor_matrix(&pose)?;
            push_command(
                &mut self.commands,
                DrawCommand::DrawIndexed {
                    mesh: handles.orb_mesh,
                    material: handles.orb_material,
                    model,
                    index_count: orb_indices,
                },
            )?;
            phase += 0.9;
        }

        let mine_indices = index_count(&content.mine_mesh)?;
        let mut phase = 0.0_f32;
        for hazard in self.run.hazards() {
            let position = extract_position(&hazard.position)?;
            let translation = ga_translation(position[0], position[1] + 0.16, position[2])?;
            let spin_y = ga_rotation([0.0, 1.0, 0.0], self.world_time * 1.4 + phase)?;
            let spin_x = ga_rotation([1.0, 0.0, 0.0], self.world_time * 0.8 + phase * 0.7)?;
            let pose = compose_motor(&translation, &spin_y)?;
            let pose = compose_motor(&pose, &spin_x)?;
            let model = motor_matrix(&pose)?;
            push_command(
                &mut self.commands,
                DrawCommand::DrawIndexed {
                    mesh: handles.mine_mesh,
                    material: handles.mine_material,
                    model,
                    index_count: mine_indices,
                },
            )?;
            phase += 1.1;
        }
        Ok(())
    }

    fn record_frame(&mut self) -> Result<(), String> {
        self.commands
            .begin()
            .map_err(|error| format!("command buffer begin failed: {error}"))?;
        self.record_background()?;
        self.record_environment()?;
        self.record_actors()?;
        self.commands
            .end()
            .map_err(|error| format!("command buffer end failed: {error}"))?;
        Ok(())
    }

    fn render_ui_fallback(&mut self, renderer: &mut dyn Renderer) -> Result<(), String> {
        let texture = ui_render::render_to_texture(
            self.ui.draw_list(),
            WIDTH,
            HEIGHT,
            &self.text.atlases,
            [6, 9, 16, 255],
        )
        .map_err(|error| format!("software UI fallback failed: {error}"))?;
        let resources = self
            .resources
            .as_mut()
            .ok_or_else(|| "scene resources are not initialized".to_string())?;
        // Re-upload into the existing handle: the fallback material already references it.
        // Releasing first would invalidate the handle and leave the material stale on errors.
        renderer.upload_texture(resources.handles.fallback_texture, &texture)?;
        let index_count = index_count(&resources.content.overlay_mesh)?;
        let mesh = resources.handles.overlay_mesh;
        let material = resources.handles.fallback_material;
        self.commands
            .begin()
            .map_err(|error| format!("fallback command begin failed: {error}"))?;
        push_command(
            &mut self.commands,
            DrawCommand::SetCamera {
                view: identity(),
                projection: identity(),
            },
        )?;
        push_command(
            &mut self.commands,
            DrawCommand::DrawIndexed {
                mesh,
                material,
                model: identity(),
                index_count,
            },
        )?;
        self.commands
            .end()
            .map_err(|error| format!("fallback command end failed: {error}"))?;
        renderer.submit(self.commands.commands())
    }
}

impl GameApplication for ArenaDemoApp {
    fn on_init(&mut self) -> Result<(), String> {
        self.resources = Some(SceneResources::new()?);
        self.ui_mode = UiMode::Auto;
        self.pending.clear();
        self.next_seed = INITIAL_SEED;
        self.world_time = 0.0;
        self.camera
            .set_perspective(CAMERA_FOV, VIEWPORT_ASPECT, CAMERA_NEAR, CAMERA_FAR)
            .map_err(|error| format!("cannot configure camera projection: {error}"))?;
        self.enter_menu();
        Ok(())
    }

    fn on_update(&mut self, delta_seconds: f32, input: &InputSnapshot) -> Result<(), String> {
        let dt = sanitize_dt(delta_seconds);
        let ui_input = build_ui_input(input, dt)?;
        self.pending.clear();
        self.ui
            .begin_frame(&ui_input)
            .map_err(|error| format!("UI frame begin failed: {error}"))?;
        let action = self.layout_screen()?;
        {
            let Self {
                text, ui, pending, ..
            } = self;
            text.draw_pending(ui.draw_list_mut(), pending.as_slice())?;
        }
        self.ui
            .end_frame()
            .map_err(|error| format!("UI frame end failed: {error}"))?;
        self.apply_action(action)?;
        if action.is_none() {
            self.handle_escape(input);
        }
        match self.state {
            AppState::Menu => self.update_menu(dt)?,
            AppState::Playing => self.update_playing(dt, input)?,
            AppState::Paused | AppState::Result(_) => {}
        }
        self.update_camera(dt)
    }

    fn on_render(&mut self, renderer: &mut dyn Renderer) -> Result<(), String> {
        {
            let resources = self
                .resources
                .as_mut()
                .ok_or_else(|| "scene resources are not initialized".to_string())?;
            if !resources.uploaded {
                resources.upload(renderer)?;
            }
        }
        self.record_frame()?;
        renderer.submit(self.commands.commands())?;

        match self.ui_mode {
            UiMode::Auto => {
                let result =
                    renderer.submit_ui(self.ui.draw_list(), &self.text.atlases, self.viewport);
                if let Err(error) = result {
                    eprintln!(
                        "arena_demo: GL UI недоступен ({error}); используется программный fallback UI"
                    );
                    self.ui_mode = UiMode::SoftwareFallback;
                    self.render_ui_fallback(renderer)?;
                }
            }
            UiMode::SoftwareFallback => self.render_ui_fallback(renderer)?,
        }
        Ok(())
    }

    fn on_shutdown(&mut self) -> Result<(), String> {
        self.audio.set_playing(false);
        Ok(())
    }
}

fn run_demo() -> Result<(), String> {
    let mut app = ArenaDemoApp::new()?;
    let native = platform();
    let (window, graphics) = native
        .create_render_target(WINDOW_TITLE, WIDTH, HEIGHT)
        .map_err(|error| error.to_string())?;
    let mut audio = match native
        .create_audio_output(AUDIO_SPEC, Box::new(DemoAudio::new(Arc::clone(&app.audio))))
    {
        Ok(mut output) => match output.start() {
            Ok(()) => Some(output),
            Err(error) => {
                eprintln!("arena_demo: звук не запущен ({error}); продолжаем без звука");
                None
            }
        },
        Err(error) => {
            eprintln!("arena_demo: звук недоступен ({error}); продолжаем без звука");
            None
        }
    };
    let mut host = NativeHost::new(window, graphics).map_err(|error| error.to_string())?;
    let result = host.run(&mut app).map_err(|error| error.to_string());
    if let Some(output) = audio.as_mut() {
        match output.stop() {
            Ok(()) => {
                if let Some(error) = output.last_error() {
                    eprintln!("arena_demo: ошибка звукового устройства: {error}");
                }
            }
            Err(error) => eprintln!("arena_demo: ошибка остановки звука: {error}"),
        }
    }
    result
}

fn main() {
    if let Err(error) = run_demo() {
        eprintln!("ошибка arena_demo: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_SPEC: AudioSpec = AudioSpec {
        sample_rate: 48_000,
        channels: 2,
        block_size: 256,
    };

    const TEST_EVENTS: [(u32, &str); 7] = [
        (UI_CLICK, "UI_CLICK"),
        (ROUND_START, "ROUND_START"),
        (ORB, "ORB"),
        (HIT, "HIT"),
        (BOOST, "BOOST"),
        (WIN, "WIN"),
        (LOSE, "LOSE"),
    ];

    fn assert_send_sync<T: Send + Sync>() {}

    fn make_audio(shared: &Arc<SharedAudio>) -> DemoAudio {
        let mut audio = DemoAudio::new(Arc::clone(shared));
        audio
            .prepare(TEST_SPEC)
            .expect("prepare must accept the default test spec");
        audio
    }

    fn render(audio: &mut DemoAudio, spec: AudioSpec, frames: usize) -> AudioBuffer {
        let mut buffer = AudioBuffer::new(spec, frames).expect("buffer parameters are valid");
        audio.process(&mut buffer).expect("process must succeed");
        buffer
    }

    fn assert_ranged(samples: &[f32]) {
        for &sample in samples {
            assert!(sample.is_finite(), "non-finite sample {sample}");
            assert!(
                (-1.0..=1.0).contains(&sample),
                "sample {sample} outside [-1, 1]"
            );
        }
    }

    fn block_is_silent(samples: &[f32]) -> bool {
        samples.iter().all(|sample| sample.abs() < 1.0e-7)
    }

    #[test]
    fn shared_audio_is_send_sync_and_masks_events() {
        assert_send_sync::<SharedAudio>();
        let shared = SharedAudio::new();
        assert_eq!(shared.take_events(), 0);
        assert!(!shared.is_playing());
        assert!((shared.volume() - 1.0).abs() < 1.0e-7);

        shared.trigger(0);
        shared.trigger(0x8000_0000);
        assert_eq!(shared.take_events(), 0);

        shared.trigger(UI_CLICK | ORB | 0x0001_0000);
        assert_eq!(shared.take_events(), UI_CLICK | ORB);
        assert_eq!(shared.take_events(), 0);

        shared.set_playing(true);
        assert!(shared.is_playing());
        shared.set_playing(false);
        assert!(!shared.is_playing());

        shared.set_volume(0.5);
        assert!((shared.volume() - 0.5).abs() < 1.0e-7);
        shared.set_volume(3.0);
        assert!((shared.volume() - 1.0).abs() < 1.0e-7);
        shared.set_volume(-2.0);
        assert!(shared.volume().abs() < 1.0e-7);
        shared.set_volume(f32::NAN);
        assert!(shared.volume().abs() < 1.0e-7);
        shared.set_volume(f32::INFINITY);
        assert!(shared.volume().abs() < 1.0e-7);
    }

    #[test]
    fn idle_processor_is_silent_and_playing_produces_ambient() {
        let shared = Arc::new(SharedAudio::new());
        let mut audio = make_audio(&shared);
        let frames = usize::from(TEST_SPEC.block_size);
        for _ in 0..4 {
            let buffer = render(&mut audio, TEST_SPEC, frames);
            assert_eq!(buffer.samples().len(), frames * 2);
            assert!(
                block_is_silent(buffer.samples()),
                "processor without events and playing=false must be silent"
            );
        }

        shared.set_playing(true);
        let buffer = render(&mut audio, TEST_SPEC, frames);
        assert!(buffer.samples().iter().any(|sample| sample.abs() > 1.0e-4));
        assert_ranged(buffer.samples());
    }

    #[test]
    fn every_event_sounds_and_decays_to_silence() {
        let frames = usize::from(TEST_SPEC.block_size);
        for (event, name) in TEST_EVENTS {
            let shared = Arc::new(SharedAudio::new());
            let mut audio = make_audio(&shared);
            shared.trigger(event);
            let first = render(&mut audio, TEST_SPEC, frames);
            assert!(
                first.samples().iter().any(|sample| sample.abs() > 1.0e-4),
                "event {name} produced silence"
            );
            assert_ranged(first.samples());
            assert_eq!(shared.take_events(), 0, "event {name} was not consumed");
            assert!(
                audio.voices.iter().any(|voice| voice.active),
                "event {name} did not spawn a voice"
            );

            let mut decayed = false;
            for _ in 0..400 {
                let buffer = render(&mut audio, TEST_SPEC, frames);
                assert_ranged(buffer.samples());
                if block_is_silent(buffer.samples()) {
                    decayed = true;
                    break;
                }
            }
            assert!(decayed, "event {name} did not decay to silence");
        }
    }

    #[test]
    fn multiple_events_share_the_bounded_voice_pool() {
        let shared = Arc::new(SharedAudio::new());
        let mut audio = make_audio(&shared);
        shared.trigger(KNOWN_EVENTS);
        let buffer = render(&mut audio, TEST_SPEC, 64);
        assert_ranged(buffer.samples());
        assert!(buffer.samples().iter().any(|sample| sample.abs() > 1.0e-4));
        let active = audio.voices.iter().filter(|voice| voice.active).count();
        assert!(
            active > 1,
            "all events together used only {active} voice(s)"
        );
        assert!(active <= VOICE_COUNT);

        // Repeated triggers while every slot is busy must replace voices deterministically
        // instead of growing or panicking.
        for _ in 0..20 {
            shared.trigger(KNOWN_EVENTS);
            let buffer = render(&mut audio, TEST_SPEC, 32);
            assert_ranged(buffer.samples());
            let active = audio.voices.iter().filter(|voice| voice.active).count();
            assert!(active <= VOICE_COUNT);
        }
    }

    #[test]
    fn process_requires_prepare_and_matching_spec() {
        let shared = Arc::new(SharedAudio::new());
        let mut audio = DemoAudio::new(Arc::clone(&shared));
        let mut stereo = AudioBuffer::new(TEST_SPEC, 16).expect("valid stereo buffer");
        shared.trigger(ORB);
        assert!(matches!(
            audio.process(&mut stereo),
            Err(AudioNodeError::NotPrepared)
        ));
        assert_eq!(
            shared.take_events(),
            ORB,
            "failed process must not consume pending events"
        );

        let invalid = AudioSpec {
            sample_rate: 0,
            ..TEST_SPEC
        };
        assert!(matches!(
            audio.prepare(invalid),
            Err(AudioNodeError::Audio(_))
        ));
        assert!(matches!(
            audio.process(&mut stereo),
            Err(AudioNodeError::NotPrepared)
        ));

        audio.prepare(TEST_SPEC).expect("prepare stereo");
        let mono = AudioSpec {
            channels: 1,
            ..TEST_SPEC
        };
        let mut mono_buffer = AudioBuffer::new(mono, 8).expect("valid mono buffer");
        assert!(matches!(
            audio.process(&mut mono_buffer),
            Err(AudioNodeError::SpecMismatch)
        ));

        shared.trigger(ORB);
        let buffer = render(&mut audio, TEST_SPEC, 16);
        assert!(buffer.samples().iter().any(|sample| sample.abs() > 1.0e-4));
    }

    #[test]
    fn reset_silences_voices_and_phases() {
        let shared = Arc::new(SharedAudio::new());
        let mut audio = make_audio(&shared);
        shared.trigger(WIN);
        let active = render(&mut audio, TEST_SPEC, 256);
        assert!(active.samples().iter().any(|sample| sample.abs() > 1.0e-4));

        audio.reset();
        assert!(audio.voices.iter().all(|voice| !voice.active));
        let silent = render(&mut audio, TEST_SPEC, 256);
        assert!(block_is_silent(silent.samples()));

        shared.set_playing(true);
        let ambient = render(&mut audio, TEST_SPEC, 256);
        assert!(ambient.samples().iter().any(|sample| sample.abs() > 1.0e-4));
        audio.reset();
        shared.set_playing(false);
        let silent = render(&mut audio, TEST_SPEC, 256);
        assert!(block_is_silent(silent.samples()));
    }

    #[test]
    fn handles_mono_stereo_and_multichannel_buffers() {
        let mono = AudioSpec {
            channels: 1,
            ..TEST_SPEC
        };
        let shared = Arc::new(SharedAudio::new());
        let mut audio = DemoAudio::new(Arc::clone(&shared));
        audio.prepare(mono).expect("prepare mono");
        shared.set_playing(true);
        shared.trigger(ORB | HIT);
        let buffer = render(&mut audio, mono, 64);
        assert_eq!(buffer.samples().len(), 64);
        assert!(buffer.samples().iter().any(|sample| sample.abs() > 1.0e-4));
        assert_ranged(buffer.samples());

        let shared = Arc::new(SharedAudio::new());
        let mut audio = make_audio(&shared);
        shared.trigger(UI_CLICK);
        let buffer = render(&mut audio, TEST_SPEC, 37);
        assert_eq!(buffer.samples().len(), 74);
        assert!(buffer.samples().iter().any(|sample| sample.abs() > 1.0e-4));
        assert_ranged(buffer.samples());

        let quad = AudioSpec {
            channels: 4,
            ..TEST_SPEC
        };
        let shared = Arc::new(SharedAudio::new());
        let mut audio = DemoAudio::new(Arc::clone(&shared));
        audio.prepare(quad).expect("prepare quad");
        shared.set_playing(true);
        shared.trigger(BOOST);
        let buffer = render(&mut audio, quad, 16);
        assert_eq!(buffer.samples().len(), 64);
        assert_ranged(buffer.samples());
        let mut main_energy = 0.0_f32;
        for frame in buffer.samples().chunks_exact(4) {
            main_energy += frame[0].abs() + frame[1].abs();
            assert!(frame[2].abs() < 1.0e-7);
            assert!(frame[3].abs() < 1.0e-7);
        }
        assert!(main_energy > 1.0e-3);
    }

    #[test]
    fn processing_is_deterministic_across_processors() {
        let schedule = [
            ORB,
            HIT | BOOST,
            ROUND_START,
            WIN | LOSE | UI_CLICK,
            ORB,
            HIT,
            BOOST,
            UI_CLICK,
        ];
        let shared_a = Arc::new(SharedAudio::new());
        let shared_b = Arc::new(SharedAudio::new());
        let mut audio_a = make_audio(&shared_a);
        let mut audio_b = make_audio(&shared_b);
        for (index, events) in schedule.iter().enumerate() {
            if index == 3 {
                shared_a.set_playing(true);
                shared_b.set_playing(true);
            }
            shared_a.trigger(*events);
            shared_b.trigger(*events);
            let first = render(&mut audio_a, TEST_SPEC, 128);
            let second = render(&mut audio_b, TEST_SPEC, 128);
            assert!(
                first
                    .samples()
                    .iter()
                    .zip(second.samples())
                    .all(|(left, right)| left.to_bits() == right.to_bits()),
                "block {index} differs between identical processors"
            );
        }
    }

    #[test]
    fn russian_ui_labels_and_formatters_are_localized() {
        assert!(WINDOW_TITLE.contains("Арена"));
        assert_eq!(UI_TITLE, "3TONE АРЕНА");
        assert_eq!(UI_SUBTITLE, "DEMO-002 — СОБИРАЙ СФЕРЫ, ИЗБЕГАЙ МИН");
        assert_eq!(UI_MENU_PLAY, "ИГРАТЬ");
        assert_eq!(UI_MENU_CONTROLS, "УПРАВЛЕНИЕ");
        assert_eq!(UI_MENU_QUIT, "ВЫХОД");
        assert_eq!(UI_BOOST_ACTIVE, "УСКОРЕНИЕ АКТИВНО");
        assert_eq!(UI_BOOST_READY, "УСКОРЕНИЕ ГОТОВО");
        assert_eq!(UI_PAUSED, "ПАУЗА");
        assert_eq!(UI_RESUME, "ПРОДОЛЖИТЬ");
        assert_eq!(UI_RESTART, "ЗАНОВО");
        assert_eq!(UI_MAIN_MENU, "ГЛАВНОЕ МЕНЮ");
        assert_eq!(UI_VICTORY, "ПОБЕДА");
        assert_eq!(UI_DEFEAT, "ПОРАЖЕНИЕ");
        assert_eq!(UI_PLAY_AGAIN, "ЕЩЁ РАЗ");
        assert!(UI_CONTROLS_BODY.contains("ДВИЖЕНИЕ"));
        assert!(UI_CONTROLS_BODY.contains("УСКОРЕНИЕ"));
        assert!(UI_CONTROLS_BODY.contains("ПАУЗА"));
        assert!(UI_HUD_HINT.contains("ПРОБЕЛ"));
        assert!(UI_PAUSE_HINT.contains("ПРОДОЛЖИТЬ"));
        assert!(UI_RESULT_HINT.contains("ФОКУС"));
        assert_eq!(hud_score_text(3, 10), "СЧЁТ 3/10");
        assert_eq!(hud_time_text(62), "ВРЕМЯ 01:02");
        assert_eq!(hud_lives_text(2), "ЖИЗНИ 2");
        assert_eq!(result_detail_text(5, 10, 90), "СЧЁТ 5 / 10    ВРЕМЯ 01:30");
        // Every visible slot title is non-ASCII Russian (except short numbers/keys).
        for label in [
            UI_TITLE,
            UI_SUBTITLE,
            UI_MENU_PLAY,
            UI_MENU_CONTROLS,
            UI_MENU_QUIT,
            UI_CONTROLS_BODY,
            UI_BOOST_ACTIVE,
            UI_BOOST_READY,
            UI_HUD_HINT,
            UI_PAUSED,
            UI_RESUME,
            UI_RESTART,
            UI_MAIN_MENU,
            UI_PAUSE_HINT,
            UI_VICTORY,
            UI_DEFEAT,
            UI_PLAY_AGAIN,
            UI_RESULT_HINT,
        ] {
            assert!(!label.is_empty());
            assert!(
                label
                    .chars()
                    .any(|ch| ('А'..='я').contains(&ch) || ch == 'Ё' || ch == 'ё'),
                "label {label:?} has no Cyrillic"
            );
        }
    }

    #[test]
    fn russian_ui_shapes_and_draws_through_text_cache_when_font_available() {
        let Ok(mut app) = ArenaDemoApp::new() else {
            return;
        };
        let snapshot = InputSnapshot::default();

        // Main menu.
        app.on_update(0.016, &snapshot).unwrap();
        assert!(app.ui.draw_list().validate().is_ok());
        assert!(app
            .ui
            .draw_list()
            .batches
            .iter()
            .any(|batch| !batch.vertices.is_empty()));
        let menu_play = app.text.slots.get(TextSlot::MenuPlay.index()).unwrap();
        assert_eq!(menu_play.text, UI_MENU_PLAY);
        let shaped = menu_play.shaped.as_ref().unwrap();
        assert_eq!(shaped.quads.len(), 6);
        assert!(shaped.width > 0.0 && shaped.height > 0.0);
        assert!(shaped
            .quads
            .iter()
            .all(|quad| quad.glyph.is_some_and(|g| g != 0)));
        let title = app.text.slots.get(TextSlot::Title.index()).unwrap();
        assert_eq!(title.text, UI_TITLE);
        assert!(title.shaped.as_ref().unwrap().quads.len() >= 9);

        // Controls panel.
        app.show_controls = true;
        app.on_update(0.016, &snapshot).unwrap();
        assert_eq!(
            app.text
                .slots
                .get(TextSlot::ControlsHeader.index())
                .unwrap()
                .text,
            UI_MENU_CONTROLS
        );
        assert_eq!(
            app.text
                .slots
                .get(TextSlot::ControlsBody.index())
                .unwrap()
                .text,
            UI_CONTROLS_BODY
        );
        assert!(!app
            .text
            .slots
            .get(TextSlot::ControlsBody.index())
            .unwrap()
            .shaped
            .as_ref()
            .unwrap()
            .quads
            .is_empty());

        // Playing HUD.
        app.state = AppState::Playing;
        app.on_update(0.016, &snapshot).unwrap();
        let hud_score = app.text.slots.get(TextSlot::HudScore.index()).unwrap();
        assert!(hud_score.text.starts_with("СЧЁТ "));
        let hud_time = app.text.slots.get(TextSlot::HudTime.index()).unwrap();
        assert!(hud_time.text.starts_with("ВРЕМЯ "));
        let hud_lives = app.text.slots.get(TextSlot::HudLives.index()).unwrap();
        assert!(hud_lives.text.starts_with("ЖИЗНИ "));
        let hud_boost = app.text.slots.get(TextSlot::HudBoost.index()).unwrap();
        assert!(hud_boost.text == UI_BOOST_ACTIVE || hud_boost.text == UI_BOOST_READY);
        assert_eq!(
            app.text.slots.get(TextSlot::HudHint.index()).unwrap().text,
            UI_HUD_HINT
        );
        for slot in [
            TextSlot::HudScore,
            TextSlot::HudTime,
            TextSlot::HudLives,
            TextSlot::HudBoost,
            TextSlot::HudHint,
        ] {
            let shaped = app
                .text
                .slots
                .get(slot.index())
                .unwrap()
                .shaped
                .as_ref()
                .unwrap();
            assert!(!shaped.quads.is_empty(), "slot {slot:?} produced no quads");
            assert!(shaped.width > 0.0);
        }
        assert!(app.ui.draw_list().validate().is_ok());

        // Pause screen.
        app.state = AppState::Paused;
        app.on_update(0.016, &snapshot).unwrap();
        assert_eq!(
            app.text
                .slots
                .get(TextSlot::PauseTitle.index())
                .unwrap()
                .text,
            UI_PAUSED
        );
        assert_eq!(
            app.text
                .slots
                .get(TextSlot::PauseResume.index())
                .unwrap()
                .text,
            UI_RESUME
        );
        assert_eq!(
            app.text
                .slots
                .get(TextSlot::PauseRestart.index())
                .unwrap()
                .text,
            UI_RESTART
        );
        assert_eq!(
            app.text
                .slots
                .get(TextSlot::PauseMenu.index())
                .unwrap()
                .text,
            UI_MAIN_MENU
        );
        assert_eq!(
            app.text
                .slots
                .get(TextSlot::PauseHint.index())
                .unwrap()
                .text,
            UI_PAUSE_HINT
        );

        // Victory and defeat result screens.
        app.state = AppState::Result(RoundOutcome::Won);
        app.on_update(0.016, &snapshot).unwrap();
        assert_eq!(
            app.text
                .slots
                .get(TextSlot::ResultTitle.index())
                .unwrap()
                .text,
            UI_VICTORY
        );
        let detail = &app
            .text
            .slots
            .get(TextSlot::ResultDetail.index())
            .unwrap()
            .text;
        assert!(detail.contains("СЧЁТ") && detail.contains("ВРЕМЯ"));
        assert_eq!(
            app.text
                .slots
                .get(TextSlot::ResultAgain.index())
                .unwrap()
                .text,
            UI_PLAY_AGAIN
        );
        assert_eq!(
            app.text
                .slots
                .get(TextSlot::ResultMenu.index())
                .unwrap()
                .text,
            UI_MAIN_MENU
        );
        assert_eq!(
            app.text
                .slots
                .get(TextSlot::ResultHint.index())
                .unwrap()
                .text,
            UI_RESULT_HINT
        );
        app.state = AppState::Result(RoundOutcome::Lost);
        app.on_update(0.016, &snapshot).unwrap();
        assert_eq!(
            app.text
                .slots
                .get(TextSlot::ResultTitle.index())
                .unwrap()
                .text,
            UI_DEFEAT
        );
        assert!(app.ui.draw_list().validate().is_ok());
        assert!(!app.text.atlases.is_empty());
    }

    #[test]
    fn stress_output_stays_clamped_finite_and_bounded() {
        assert!(finalize_sample(f32::NAN).abs() < 1.0e-7);
        assert!(finalize_sample(f32::INFINITY).abs() < 1.0e-7);
        assert!(finalize_sample(f32::NEG_INFINITY).abs() < 1.0e-7);
        assert!((finalize_sample(4.0) - 1.0).abs() < 1.0e-7);
        assert!((finalize_sample(-4.0) + 1.0).abs() < 1.0e-7);

        let shared = Arc::new(SharedAudio::new());
        let mut audio = make_audio(&shared);
        shared.set_playing(true);
        for block in 0..96 {
            shared.trigger(KNOWN_EVENTS);
            let frames = if block % 2 == 0 { 256 } else { 17 };
            let buffer = render(&mut audio, TEST_SPEC, frames);
            assert_ranged(buffer.samples());
            let active = audio.voices.iter().filter(|voice| voice.active).count();
            assert!(active <= VOICE_COUNT);
        }

        for sample_rate in [8_000_u32, 192_000] {
            let spec = AudioSpec {
                sample_rate,
                ..TEST_SPEC
            };
            let shared = Arc::new(SharedAudio::new());
            let mut audio = DemoAudio::new(Arc::clone(&shared));
            audio.prepare(spec).expect("prepare extreme sample rate");
            shared.set_playing(true);
            shared.trigger(KNOWN_EVENTS);
            let buffer = render(&mut audio, spec, 256);
            assert_ranged(buffer.samples());
        }
    }
}
