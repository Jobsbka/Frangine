//! Russian UI for DEMO-003: font loading, shaped text cache, menu/HUD/pause/
//! victory screens and `DialogueUi` integration.
//!
//! Every on-screen label owns a fixed text slot and a stable atlas id. When a
//! slot's text, size or colour changes, the label is re-shaped and the matching
//! atlas entry is replaced; atlases never accumulate per frame. Dialogue text
//! is shaped by [`DialogueUi`] under its own atlas id range and merged into the
//! shared atlas map right before submission.

use std::collections::BTreeMap;

use threetone::assets::TextureAsset;
use threetone::dialogue::DialogueSession;
use threetone::font::{Font, FontError};
use threetone::input::InputSnapshot;
use threetone::ui_core::{
    Color, KeyCode, Modifiers, PointerButton, PointerId, Rect, StateColors, UiDrawList, UiError,
    UiEvent, UiInput, UiShader, UiTheme, Vec2,
};
use threetone::ui_dialogue::{DialogueUi, DialogueUiConfig, DialogueUiFrame};
use threetone::ui_immediate::Ui;
use threetone::ui_text::{push_shaped_text, shape_text, ShapedText, TextShapeRequest};

use crate::game::{Game, Phase};

/// Window width in pixels.
pub const VIEWPORT_WIDTH: u32 = 1280;
/// Window height in pixels.
pub const VIEWPORT_HEIGHT: u32 = 800;
/// Logical viewport size.
pub const VIEWPORT_SIZE: Vec2 = Vec2::new(1280.0, 800.0);
/// Physical pixels per logical UI point.
pub const PIXELS_PER_POINT: f32 = 1.0;
/// Maximum atlas width passed to the text shaper.
pub const TEXT_ATLAS_MAX_WIDTH: u32 = 1024;

/// Main menu title.
pub const UI_TITLE: &str = "3TONE: ЛУННЫЙ КРИСТАЛЛ";
/// Main menu subtitle.
pub const UI_SUBTITLE: &str = "DEMO-003 — ИЗОМЕТРИЧЕСКАЯ РПГ";
/// Start a new game button.
pub const UI_MENU_PLAY: &str = "НАЧАТЬ";
/// Save button.
pub const UI_MENU_SAVE: &str = "СОХРАНИТЬ";
/// Load button.
pub const UI_MENU_LOAD: &str = "ЗАГРУЗИТЬ";
/// Controls toggle button.
pub const UI_MENU_CONTROLS: &str = "УПРАВЛЕНИЕ";
/// Quit button.
pub const UI_MENU_QUIT: &str = "ВЫХОД";
/// Feedback shown after a successful save.
pub const MESSAGE_SAVED: &str = "Сохранено";
/// Feedback shown when saving from a fresh menu with no started game.
pub const MESSAGE_NOTHING_TO_SAVE: &str = "Нечего сохранять";
/// Feedback shown when no save file exists.
pub const MESSAGE_SAVE_NOT_FOUND: &str = "Сохранение не найдено";
/// Feedback shown after a successful load.
pub const MESSAGE_LOADED: &str = "Сохранение загружено";
/// Controls panel heading.
pub const UI_CONTROLS_HEADER: &str = "УПРАВЛЕНИЕ";
/// Controls panel body.
pub const UI_CONTROLS_BODY: &str =
    "WASD / стрелки — движение\nE / Enter / Пробел — действие\nEsc — пауза\nВ диалоге: мышь / 1-9 / Вверх-Вниз / Enter / Esc\nTab — выбор кнопки, Enter — подтвердить";
/// HUD quest heading.
pub const UI_HUD_QUEST_TITLE: &str = "ЗАДАНИЕ";
/// HUD journey heading.
pub const UI_HUD_STATS_TITLE: &str = "ПУТЬ";
/// HUD bag heading.
pub const UI_HUD_BAG_TITLE: &str = "СУМКА";
/// Bottom controls hint during gameplay.
pub const UI_HUD_CONTROLS: &str =
    "WASD / стрелки — движение   E / Enter / Пробел — действие   Esc — пауза";
/// Pause heading.
pub const UI_PAUSED: &str = "ПАУЗА";
/// Resume button.
pub const UI_RESUME: &str = "ПРОДОЛЖИТЬ";
/// Save button label in the pause menu.
pub const UI_PAUSE_SAVE: &str = "СОХРАНИТЬ";
/// Load button label in the pause menu.
pub const UI_PAUSE_LOAD: &str = "ЗАГРУЗИТЬ";
/// Restart button.
pub const UI_RESTART: &str = "НАЧАТЬ ЗАНОВО";
/// Main menu button.
pub const UI_MAIN_MENU: &str = "ГЛАВНОЕ МЕНЮ";
/// Pause hint.
pub const UI_PAUSE_HINT: &str = "Esc — продолжить";
/// Victory heading.
pub const UI_VICTORY: &str = "ПОБЕДА";
/// Victory story.
pub const UI_VICTORY_STORY: &str = "Лунный кристалл возвращён старейшине. Роща снова освещена.";
/// Play again button.
pub const UI_PLAY_AGAIN: &str = "ИГРАТЬ СНОВА";
/// Footer hint on the victory screen.
pub const UI_VICTORY_HINT: &str = "Спасибо за игру!";

/// Candidate system fonts with Cyrillic coverage (Windows, Linux, macOS).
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

const TEXT_WHITE: [u8; 4] = [236, 246, 255, 255];
const TEXT_BUTTON: [u8; 4] = [206, 224, 240, 245];
const TEXT_MUTED: [u8; 4] = [166, 200, 224, 235];
const TEXT_ACCENT: [u8; 4] = [140, 232, 255, 255];
const TEXT_GOLD: [u8; 4] = [255, 226, 128, 255];
const TEXT_SUCCESS: [u8; 4] = [138, 255, 196, 255];

const MOUSE_LEFT: i32 = 0;
const KEY_ESCAPE: i32 = 256;
const KEY_ENTER: i32 = 257;
const KEY_TAB: i32 = 258;
const KEY_SPACE: i32 = 32;
const KEY_RIGHT: i32 = 262;
const KEY_LEFT: i32 = 263;
const KEY_DOWN: i32 = 264;
const KEY_UP: i32 = 265;
const KEY_D0: i32 = 48;
const KEY_D1: i32 = 49;
const KEY_D2: i32 = 50;
const KEY_D3: i32 = 51;
const KEY_D4: i32 = 52;
const KEY_D5: i32 = 53;
const KEY_D6: i32 = 54;
const KEY_D7: i32 = 55;
const KEY_D8: i32 = 56;
const KEY_D9: i32 = 57;
const KEY_SHIFT_LEFT: i32 = 340;
const KEY_SHIFT_RIGHT: i32 = 344;

/// High-level UI action returned by a menu/HUD frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UiAction {
    /// Start a new game from the title menu.
    Play,
    /// Save the current game state to disk.
    Save,
    /// Load a saved game from disk.
    Load,
    /// Toggle the controls panel on the title menu.
    ToggleControls,
    /// Quit the process from the title menu.
    Quit,
    /// Resume from pause.
    Resume,
    /// Restart the game (pause/victory screen).
    Restart,
    /// Return to the title menu.
    MainMenu,
    /// Start a new game after victory.
    PlayAgain,
}

/// Physical/software UI submission mode selected at runtime.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UiMode {
    /// Prefer `Renderer::submit_ui`, fall back to software rendering on error.
    Auto,
    /// Always render the UI with `ui_render::render_to_texture`.
    SoftwareFallback,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TextAlign {
    Center,
    LeftTop,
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

    const fn left_top(font_size: f32, color: [u8; 4]) -> Self {
        Self {
            font_size,
            color,
            align: TextAlign::LeftTop,
        }
    }
}

/// Fixed text slots; every slot keeps a stable atlas id for the whole run.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TextSlot {
    Title,
    Subtitle,
    MenuPlay,
    MenuSave,
    MenuLoad,
    MenuControls,
    MenuQuit,
    MenuMessage,
    ControlsHeader,
    ControlsBody,
    HudQuestTitle,
    HudQuest,
    HudStatsTitle,
    HudStats,
    HudBagTitle,
    HudBag,
    HudHint,
    HudMessage,
    HudControls,
    PauseTitle,
    PauseResume,
    PauseSave,
    PauseLoad,
    PauseRestart,
    PauseMenu,
    PauseHint,
    PauseMessage,
    VictoryTitle,
    VictoryStory,
    VictoryStats,
    VictoryAgain,
    VictoryMenu,
    VictoryHint,
}

impl TextSlot {
    const COUNT: usize = 33;

    const fn index(self) -> usize {
        match self {
            Self::Title => 0,
            Self::Subtitle => 1,
            Self::MenuPlay => 2,
            Self::MenuSave => 3,
            Self::MenuLoad => 4,
            Self::MenuControls => 5,
            Self::MenuQuit => 6,
            Self::MenuMessage => 7,
            Self::ControlsHeader => 8,
            Self::ControlsBody => 9,
            Self::HudQuestTitle => 10,
            Self::HudQuest => 11,
            Self::HudStatsTitle => 12,
            Self::HudStats => 13,
            Self::HudBagTitle => 14,
            Self::HudBag => 15,
            Self::HudHint => 16,
            Self::HudMessage => 17,
            Self::HudControls => 18,
            Self::PauseTitle => 19,
            Self::PauseResume => 20,
            Self::PauseSave => 21,
            Self::PauseLoad => 22,
            Self::PauseRestart => 23,
            Self::PauseMenu => 24,
            Self::PauseHint => 25,
            Self::PauseMessage => 26,
            Self::VictoryTitle => 27,
            Self::VictoryStory => 28,
            Self::VictoryStats => 29,
            Self::VictoryAgain => 30,
            Self::VictoryMenu => 31,
            Self::VictoryHint => 32,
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
            let atlas_id = u32::try_from(index.saturating_add(1)).map_err(|_| {
                "количество текстовых слотов превышает пространство идентификаторов атласов"
                    .to_string()
            })?;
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
                .ok_or_else(|| "индекс текстового слота вне диапазона".to_string())?;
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
            .map_err(|error| format!("не удалось сформировать текст слота {slot:?}: {error}"))?;
        let texture = TextureAsset::new(
            shaped.atlas.width,
            shaped.atlas.height,
            shaped.atlas.texture.rgba8.clone(),
        )
        .map_err(|error| format!("некорректный атлас текста слота {slot:?}: {error}"))?;
        let state = self
            .slots
            .get_mut(index)
            .ok_or_else(|| "индекс текстового слота вне диапазона".to_string())?;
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
                .ok_or_else(|| "индекс текстового слота вне диапазона".to_string())?;
            let Some(shaped) = state.shaped.as_ref() else {
                continue;
            };
            let center = item.rect.center();
            let (origin_x, origin_y) = match item.style.align {
                TextAlign::Center => (
                    center.x - shaped.width * 0.5,
                    center.y - shaped.height * 0.5,
                ),
                TextAlign::LeftTop => (item.rect.left() + 16.0, item.rect.top() + 8.0),
            };
            push_shaped_text(
                list,
                shaped,
                state.atlas_id,
                [origin_x, origin_y],
                PIXELS_PER_POINT,
            )
            .map_err(|error| format!("не удалось вывести текст слота {:?}: {error}", item.slot))?;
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
    theme.colors.accent = Color::new(120, 214, 255, 255);
    theme.colors.button = StateColors::new(
        Color::new(16, 30, 62, 210),
        Color::new(30, 74, 132, 240),
        Color::new(10, 22, 48, 248),
        Color::new(28, 32, 44, 160),
    );
    theme
}

fn rect(x: f32, y: f32, width: f32, height: f32) -> Result<Rect, String> {
    Rect::from_pos_size(Vec2::new(x, y), Vec2::new(width, height))
        .map_err(|error: UiError| format!("некорректный прямоугольник UI: {error}"))
}

fn cursor_axis(value: f64, maximum: f32) -> f32 {
    if !value.is_finite() {
        return 0.0;
    }
    let clamped = value.clamp(0.0, f64::from(maximum));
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
        KEY_D0 => Some(KeyCode::Digit0),
        KEY_D1 => Some(KeyCode::Digit1),
        KEY_D2 => Some(KeyCode::Digit2),
        KEY_D3 => Some(KeyCode::Digit3),
        KEY_D4 => Some(KeyCode::Digit4),
        KEY_D5 => Some(KeyCode::Digit5),
        KEY_D6 => Some(KeyCode::Digit6),
        KEY_D7 => Some(KeyCode::Digit7),
        KEY_D8 => Some(KeyCode::Digit8),
        KEY_D9 => Some(KeyCode::Digit9),
        _ => None,
    }
}

/// Build a `UiInput` frame from the native input snapshot.
pub fn build_ui_input(snapshot: &InputSnapshot, dt: f32) -> Result<UiInput, String> {
    let mut input = UiInput::new(VIEWPORT_SIZE, PIXELS_PER_POINT)
        .map_err(|error| format!("не удалось создать ввод UI: {error}"))?;
    input
        .set_dt(dt)
        .map_err(|error| format!("некорректный шаг кадра UI: {error}"))?;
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

fn format_clock(seconds: u32) -> String {
    format!("{:02}:{:02}", seconds / 60, seconds % 60)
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

/// Owns the immediate-mode UI context, text cache and dialogue panel.
pub struct UiSystem {
    text: TextCache,
    ui: Ui,
    dialogue_ui: DialogueUi,
    pending: Vec<PendingText>,
    combined_atlases: BTreeMap<u32, TextureAsset>,
    /// Dialogue atlases retained for the single frame in which the dialogue
    /// UI clears its cache (session finish/cancel) while the draw list built
    /// earlier in that frame still references those atlases.
    last_dialogue_atlases: BTreeMap<u32, TextureAsset>,
    show_controls: bool,
    mode: UiMode,
    status_message: String,
    status_time: f32,
}

impl UiSystem {
    /// Initialize fonts (with Cyrillic glyph verification), theme and dialogue UI.
    pub fn new() -> Result<Self, String> {
        let font = load_system_font()?;
        let text = TextCache::new(font)?;
        let ui =
            Ui::new(build_theme()).map_err(|error| format!("некорректная тема UI: {error}"))?;
        let dialogue_config = DialogueUiConfig::default();
        dialogue_config
            .validate()
            .map_err(|error| format!("некорректная конфигурация диалогового UI: {error}"))?;
        let dialogue_ui = DialogueUi::new(dialogue_config)
            .map_err(|error| format!("не удалось создать диалоговый UI: {error}"))?;
        Ok(Self {
            text,
            ui,
            dialogue_ui,
            pending: Vec::new(),
            combined_atlases: BTreeMap::new(),
            last_dialogue_atlases: BTreeMap::new(),
            show_controls: false,
            mode: UiMode::Auto,
            status_message: String::new(),
            status_time: 0.0,
        })
    }

    /// Set a Russian menu/pause status message (save/load feedback).
    pub fn set_status_message(&mut self, text: &str) {
        self.status_message.clear();
        self.status_message.push_str(text);
        self.status_time = 4.0;
    }

    /// Current status message (empty when timed out).
    #[cfg(test)]
    #[must_use]
    pub fn status_message(&self) -> &str {
        &self.status_message
    }

    /// Clear any pending menu/pause status message.
    pub fn clear_status_message(&mut self) {
        self.status_message.clear();
        self.status_time = 0.0;
    }

    /// Advance the status message timer.
    pub fn tick(&mut self, dt: f32) {
        if dt.is_finite() && dt > 0.0 && self.status_time > 0.0 {
            self.status_time = (self.status_time - dt).max(0.0);
            if self.status_time == 0.0 {
                self.status_message.clear();
            }
        }
    }

    /// Current submission mode.
    #[must_use]
    pub fn mode(&self) -> UiMode {
        self.mode
    }

    /// Switch to the software fallback after a GL UI submission failure.
    pub fn enable_software_fallback(&mut self) {
        self.mode = UiMode::SoftwareFallback;
    }

    /// Toggle the title-menu controls panel.
    pub fn toggle_controls(&mut self) {
        self.show_controls = !self.show_controls;
    }

    /// Begin a UI frame; must be paired with [`Self::finish_frame`].
    pub fn begin_frame(&mut self, input: &UiInput) -> Result<(), String> {
        self.pending.clear();
        self.ui
            .begin_frame(input)
            .map_err(|error| format!("не удалось начать кадр UI: {error}"))
    }

    /// Shape queued labels, append them to the draw list and finish the frame.
    pub fn finish_frame(&mut self) -> Result<(), String> {
        {
            let Self {
                text, ui, pending, ..
            } = self;
            text.draw_pending(ui.draw_list_mut(), pending.as_slice())?;
        }
        self.ui
            .end_frame()
            .map_err(|error| format!("не удалось завершить кадр UI: {error}"))
    }

    /// Lay out the screen for the current game phase.
    ///
    /// For [`Phase::Dialogue`] the HUD is drawn and `None` is returned; the
    /// caller must additionally call [`Self::draw_dialogue`] inside the same
    /// frame. For other phases an optional menu action is returned.
    pub fn layout(&mut self, game: &Game) -> Result<Option<UiAction>, String> {
        if game.phase() != Phase::Dialogue {
            self.last_dialogue_atlases.clear();
        }
        match game.phase() {
            Phase::Menu => self.layout_menu(),
            Phase::Playing => {
                self.layout_hud(game, true)?;
                Ok(None)
            }
            Phase::Paused => {
                self.layout_hud(game, false)?;
                self.layout_pause()
            }
            Phase::Dialogue => {
                self.layout_hud(game, false)?;
                Ok(None)
            }
            Phase::Victory => self.layout_victory(game),
        }
    }

    /// Draw the active dialogue panel into the current UI frame.
    pub fn draw_dialogue(
        &mut self,
        input: &UiInput,
        session: &mut DialogueSession,
    ) -> Result<DialogueUiFrame, String> {
        let viewport = Rect::new(Vec2::new(0.0, 0.0), VIEWPORT_SIZE)
            .map_err(|error| format!("некорректный размер области диалога: {error}"))?;
        let frame = self
            .dialogue_ui
            .draw(&mut self.ui, input, viewport, &self.text.font, session)
            .map_err(|error| format!("не удалось отрисовать диалог: {error}"))?;
        // `DialogueUi::draw` clears its atlas cache on the same frame where a
        // dialogue is cancelled or finishes, but the draw list has already
        // queued text batches referencing those atlases. Keep the last
        // non-empty set so `draw_data` can still supply textures for that
        // retiring frame; `layout` drops it once the game leaves Dialogue.
        if !self.dialogue_ui.atlases().is_empty() {
            self.last_dialogue_atlases.clear();
            for (&id, texture) in self.dialogue_ui.atlases() {
                self.last_dialogue_atlases.insert(id, texture.clone());
            }
        }
        Ok(frame)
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
            .map_err(|error| format!("кнопка {key} недоступна: {error}"))?;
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
        Ok(response.clicked())
    }

    fn layout_menu(&mut self) -> Result<Option<UiAction>, String> {
        // Left panel leaves the right half of the screen free for the 3D cat
        // preview rendered by the scene.
        let panel_color = Color::new(5, 10, 24, 205);
        self.draw_panel(rect(28.0, 40.0, 552.0, 690.0)?, panel_color)?;
        self.draw_panel(
            rect(28.0, 40.0, 552.0, 4.0)?,
            Color::new(120, 214, 255, 235),
        )?;
        self.queue_text(
            TextSlot::Title,
            UI_TITLE,
            rect(40.0, 64.0, 528.0, 58.0)?,
            TextStyle::centered(35.0, TEXT_ACCENT),
        );
        self.queue_text(
            TextSlot::Subtitle,
            UI_SUBTITLE,
            rect(40.0, 128.0, 528.0, 28.0)?,
            TextStyle::centered(16.0, TEXT_MUTED),
        );
        self.queue_text(
            TextSlot::HudMessage,
            "Ночная роща ждёт света Лунного кристалла",
            rect(40.0, 160.0, 528.0, 26.0)?,
            TextStyle::centered(14.0, TEXT_GOLD),
        );

        let mut action = None;
        let buttons = [
            (
                TextSlot::MenuPlay,
                UI_MENU_PLAY,
                "menu.play",
                206.0,
                UiAction::Play,
            ),
            (
                TextSlot::MenuSave,
                UI_MENU_SAVE,
                "menu.save",
                270.0,
                UiAction::Save,
            ),
            (
                TextSlot::MenuLoad,
                UI_MENU_LOAD,
                "menu.load",
                334.0,
                UiAction::Load,
            ),
            (
                TextSlot::MenuControls,
                UI_MENU_CONTROLS,
                "menu.controls",
                398.0,
                UiAction::ToggleControls,
            ),
            (
                TextSlot::MenuQuit,
                UI_MENU_QUIT,
                "menu.quit",
                462.0,
                UiAction::Quit,
            ),
        ];
        for (slot, label, key, y, button_action) in buttons {
            let area = rect(112.0, y, 384.0, 54.0)?;
            if self.draw_button(key, label, slot, area, 24.0)? {
                action = Some(button_action);
            }
        }

        if !self.status_message.is_empty() {
            let status = self.status_message.clone();
            self.draw_panel(rect(56.0, 540.0, 496.0, 42.0)?, Color::new(22, 18, 8, 210))?;
            self.draw_panel(
                rect(56.0, 540.0, 496.0, 2.0)?,
                Color::new(255, 226, 128, 215),
            )?;
            self.queue_text(
                TextSlot::MenuMessage,
                &status,
                rect(64.0, 544.0, 480.0, 34.0)?,
                TextStyle::centered(16.0, TEXT_GOLD),
            );
        }

        if self.show_controls {
            self.draw_panel(rect(44.0, 596.0, 520.0, 122.0)?, Color::new(4, 10, 22, 215))?;
            self.draw_panel(
                rect(44.0, 596.0, 520.0, 2.0)?,
                Color::new(120, 214, 255, 200),
            )?;
            self.queue_text(
                TextSlot::ControlsHeader,
                UI_CONTROLS_HEADER,
                rect(44.0, 600.0, 520.0, 22.0)?,
                TextStyle::centered(16.0, TEXT_ACCENT),
            );
            self.queue_text(
                TextSlot::ControlsBody,
                UI_CONTROLS_BODY,
                rect(56.0, 624.0, 496.0, 90.0)?,
                TextStyle::left_top(12.0, TEXT_WHITE),
            );
        }
        Ok(action)
    }

    fn layout_hud(&mut self, game: &Game, show_prompts: bool) -> Result<(), String> {
        let panel_color = Color::new(6, 12, 26, 170);
        self.draw_panel(rect(20.0, 18.0, 420.0, 78.0)?, panel_color)?;
        self.draw_panel(
            rect(20.0, 18.0, 420.0, 2.0)?,
            Color::new(120, 214, 255, 190),
        )?;
        let quest_title = format!(
            "{} {}/4",
            UI_HUD_QUEST_TITLE,
            game.quest_stage().min(3).saturating_add(1)
        );
        self.queue_text(
            TextSlot::HudQuestTitle,
            &quest_title,
            rect(20.0, 22.0, 420.0, 22.0)?,
            TextStyle::centered(14.0, TEXT_ACCENT),
        );
        let quest_text = game.quest_text();
        self.queue_text(
            TextSlot::HudQuest,
            &quest_text,
            rect(28.0, 46.0, 404.0, 42.0)?,
            TextStyle::centered(16.0, TEXT_WHITE),
        );

        self.draw_panel(rect(452.0, 18.0, 338.0, 78.0)?, panel_color)?;
        self.draw_panel(
            rect(452.0, 18.0, 338.0, 2.0)?,
            Color::new(120, 214, 255, 190),
        )?;
        self.queue_text(
            TextSlot::HudStatsTitle,
            UI_HUD_STATS_TITLE,
            rect(452.0, 22.0, 338.0, 22.0)?,
            TextStyle::centered(14.0, TEXT_ACCENT),
        );
        let stats = format!(
            "Время {}   Шаги {}",
            format_clock(whole_seconds(game.elapsed_time())),
            game.steps_count()
        );
        self.queue_text(
            TextSlot::HudStats,
            &stats,
            rect(452.0, 46.0, 338.0, 42.0)?,
            TextStyle::centered(17.0, TEXT_WHITE),
        );

        self.draw_panel(rect(802.0, 18.0, 458.0, 78.0)?, panel_color)?;
        self.draw_panel(
            rect(802.0, 18.0, 458.0, 2.0)?,
            Color::new(120, 214, 255, 190),
        )?;
        self.queue_text(
            TextSlot::HudBagTitle,
            UI_HUD_BAG_TITLE,
            rect(802.0, 22.0, 458.0, 22.0)?,
            TextStyle::centered(14.0, TEXT_ACCENT),
        );
        let bag = game.bag_text();
        self.queue_text(
            TextSlot::HudBag,
            &bag,
            rect(810.0, 46.0, 442.0, 42.0)?,
            TextStyle::centered(13.0, TEXT_GOLD),
        );

        if game.message_time_left() > 0.0 && !game.message().is_empty() {
            self.draw_panel(rect(330.0, 104.0, 620.0, 40.0)?, Color::new(22, 18, 8, 200))?;
            self.draw_panel(
                rect(330.0, 104.0, 620.0, 2.0)?,
                Color::new(255, 226, 128, 210),
            )?;
            let message = game.message().to_owned();
            self.queue_text(
                TextSlot::HudMessage,
                &message,
                rect(338.0, 108.0, 604.0, 32.0)?,
                TextStyle::centered(16.0, TEXT_GOLD),
            );
        }

        if show_prompts {
            let hint = game.interaction_hint();
            if !hint.is_empty() {
                self.draw_panel(rect(340.0, 648.0, 600.0, 42.0)?, Color::new(8, 24, 34, 205))?;
                self.draw_panel(
                    rect(340.0, 648.0, 600.0, 2.0)?,
                    Color::new(120, 232, 255, 220),
                )?;
                self.queue_text(
                    TextSlot::HudHint,
                    &hint,
                    rect(348.0, 652.0, 584.0, 34.0)?,
                    TextStyle::centered(17.0, TEXT_ACCENT),
                );
            }
            self.draw_panel(rect(20.0, 738.0, 1240.0, 42.0)?, panel_color)?;
            self.queue_text(
                TextSlot::HudControls,
                UI_HUD_CONTROLS,
                rect(28.0, 742.0, 1224.0, 34.0)?,
                TextStyle::centered(14.0, TEXT_MUTED),
            );
        }
        Ok(())
    }

    fn layout_pause(&mut self) -> Result<Option<UiAction>, String> {
        self.draw_panel(
            rect(0.0, 0.0, VIEWPORT_SIZE.x, VIEWPORT_SIZE.y)?,
            Color::new(2, 4, 12, 165),
        )?;
        self.draw_panel(rect(340.0, 76.0, 600.0, 648.0)?, Color::new(6, 12, 26, 222))?;
        self.draw_panel(
            rect(340.0, 76.0, 600.0, 4.0)?,
            Color::new(120, 214, 255, 235),
        )?;
        self.queue_text(
            TextSlot::PauseTitle,
            UI_PAUSED,
            rect(340.0, 96.0, 600.0, 64.0)?,
            TextStyle::centered(46.0, TEXT_ACCENT),
        );
        let mut action = None;
        let buttons = [
            (
                TextSlot::PauseResume,
                UI_RESUME,
                "pause.resume",
                180.0,
                UiAction::Resume,
            ),
            (
                TextSlot::PauseSave,
                UI_PAUSE_SAVE,
                "pause.save",
                242.0,
                UiAction::Save,
            ),
            (
                TextSlot::PauseLoad,
                UI_PAUSE_LOAD,
                "pause.load",
                304.0,
                UiAction::Load,
            ),
            (
                TextSlot::PauseRestart,
                UI_RESTART,
                "pause.restart",
                366.0,
                UiAction::Restart,
            ),
            (
                TextSlot::PauseMenu,
                UI_MAIN_MENU,
                "pause.menu",
                428.0,
                UiAction::MainMenu,
            ),
        ];
        for (slot, label, key, y, button_action) in buttons {
            let area = rect(420.0, y, 440.0, 52.0)?;
            if self.draw_button(key, label, slot, area, 23.0)? {
                action = Some(button_action);
            }
        }
        self.queue_text(
            TextSlot::PauseHint,
            UI_PAUSE_HINT,
            rect(340.0, 500.0, 600.0, 28.0)?,
            TextStyle::centered(17.0, TEXT_MUTED),
        );
        if !self.status_message.is_empty() {
            let status = self.status_message.clone();
            self.draw_panel(rect(380.0, 546.0, 520.0, 42.0)?, Color::new(22, 18, 8, 210))?;
            self.draw_panel(
                rect(380.0, 546.0, 520.0, 2.0)?,
                Color::new(255, 226, 128, 215),
            )?;
            self.queue_text(
                TextSlot::PauseMessage,
                &status,
                rect(388.0, 550.0, 504.0, 34.0)?,
                TextStyle::centered(16.0, TEXT_GOLD),
            );
        }
        Ok(action)
    }

    fn layout_victory(&mut self, game: &Game) -> Result<Option<UiAction>, String> {
        self.draw_panel(
            rect(0.0, 0.0, VIEWPORT_SIZE.x, VIEWPORT_SIZE.y)?,
            Color::new(2, 6, 14, 150),
        )?;
        self.draw_panel(
            rect(310.0, 100.0, 660.0, 580.0)?,
            Color::new(6, 14, 30, 222),
        )?;
        self.draw_panel(
            rect(310.0, 100.0, 660.0, 4.0)?,
            Color::new(138, 255, 196, 235),
        )?;
        self.queue_text(
            TextSlot::VictoryTitle,
            UI_VICTORY,
            rect(310.0, 126.0, 660.0, 82.0)?,
            TextStyle::centered(58.0, TEXT_SUCCESS),
        );
        self.queue_text(
            TextSlot::VictoryStory,
            UI_VICTORY_STORY,
            rect(340.0, 232.0, 600.0, 64.0)?,
            TextStyle::centered(20.0, TEXT_WHITE),
        );
        let stats = format!(
            "Шагов: {}   Время: {}",
            game.steps_count(),
            format_clock(whole_seconds(game.elapsed_time()))
        );
        self.queue_text(
            TextSlot::VictoryStats,
            &stats,
            rect(340.0, 314.0, 600.0, 42.0)?,
            TextStyle::centered(24.0, TEXT_GOLD),
        );
        let mut action = None;
        let buttons = [
            (
                TextSlot::VictoryAgain,
                UI_PLAY_AGAIN,
                "victory.again",
                396.0,
                UiAction::PlayAgain,
            ),
            (
                TextSlot::VictoryMenu,
                UI_MAIN_MENU,
                "victory.menu",
                472.0,
                UiAction::MainMenu,
            ),
        ];
        for (slot, label, key, y, button_action) in buttons {
            let area = rect(450.0, y, 380.0, 58.0)?;
            if self.draw_button(key, label, slot, area, 26.0)? {
                action = Some(button_action);
            }
        }
        self.queue_text(
            TextSlot::VictoryHint,
            UI_VICTORY_HINT,
            rect(310.0, 580.0, 660.0, 32.0)?,
            TextStyle::centered(17.0, TEXT_MUTED),
        );
        Ok(action)
    }

    /// Rebuild and return the draw list plus the merged text/dialogue atlases.
    pub fn draw_data(&mut self) -> (&UiDrawList, &BTreeMap<u32, TextureAsset>) {
        self.combined_atlases.clear();
        for (id, texture) in &self.text.atlases {
            self.combined_atlases.insert(*id, texture.clone());
        }
        for (id, texture) in self.dialogue_ui.atlases() {
            self.combined_atlases.insert(*id, texture.clone());
        }
        for (id, texture) in &self.last_dialogue_atlases {
            self.combined_atlases
                .entry(*id)
                .or_insert_with(|| texture.clone());
        }
        (self.ui.draw_list(), &self.combined_atlases)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn has_cyrillic(text: &str) -> bool {
        text.chars()
            .any(|ch| ch == 'Ё' || ch == 'ё' || ('А'..='я').contains(&ch))
    }

    #[test]
    fn all_ui_strings_are_russian_with_cyrillic() {
        let strings = [
            UI_TITLE,
            UI_SUBTITLE,
            UI_MENU_PLAY,
            UI_MENU_SAVE,
            UI_MENU_LOAD,
            UI_MENU_CONTROLS,
            UI_MENU_QUIT,
            MESSAGE_SAVED,
            MESSAGE_NOTHING_TO_SAVE,
            MESSAGE_SAVE_NOT_FOUND,
            MESSAGE_LOADED,
            UI_CONTROLS_HEADER,
            UI_CONTROLS_BODY,
            UI_HUD_QUEST_TITLE,
            UI_HUD_STATS_TITLE,
            UI_HUD_BAG_TITLE,
            UI_HUD_CONTROLS,
            UI_PAUSED,
            UI_RESUME,
            UI_PAUSE_SAVE,
            UI_PAUSE_LOAD,
            UI_RESTART,
            UI_MAIN_MENU,
            UI_PAUSE_HINT,
            UI_VICTORY,
            UI_VICTORY_STORY,
            UI_PLAY_AGAIN,
            UI_VICTORY_HINT,
        ];
        for text in strings {
            assert!(
                has_cyrillic(text),
                "строка UI должна быть на русском: {text}"
            );
        }
        assert_eq!(UI_TITLE, "3TONE: ЛУННЫЙ КРИСТАЛЛ");
        assert_eq!(UI_MENU_PLAY, "НАЧАТЬ");
        assert_eq!(UI_MENU_SAVE, "СОХРАНИТЬ");
        assert_eq!(UI_MENU_LOAD, "ЗАГРУЗИТЬ");
        assert_eq!(MESSAGE_SAVED, "Сохранено");
        assert_eq!(MESSAGE_NOTHING_TO_SAVE, "Нечего сохранять");
        assert_eq!(MESSAGE_SAVE_NOT_FOUND, "Сохранение не найдено");
        assert!(UI_SUBTITLE.contains("DEMO-003"));
        assert_eq!(
            UI_VICTORY_STORY,
            "Лунный кристалл возвращён старейшине. Роща снова освещена."
        );
        assert!(UI_CONTROLS_BODY.contains("WASD"));
        assert!(UI_CONTROLS_BODY.contains("Esc"));
        assert!(
            UI_CONTROLS_BODY.contains('Ё')
                || UI_CONTROLS_BODY.contains('ё')
                || UI_CONTROLS_BODY.contains('—')
        );
    }

    #[test]
    fn system_font_loads_and_supports_cyrillic_glyphs_including_yo() {
        let font = load_system_font().expect("системный шрифт с кириллицей должен найтись");
        assert!(font_supports_cyrillic(&font));
        for ch in ['А', 'Я', 'а', 'я', 'Ё', 'ё'] {
            assert!(font.glyph_index(ch).is_some(), "нет глифа {ch}");
        }
    }

    #[test]
    fn text_cache_shapes_russian_lines_into_fixed_atlas_slots() {
        let font = load_system_font().expect("font");
        let mut cache = TextCache::new(font).expect("cache");
        assert_eq!(cache.slots.len(), TextSlot::COUNT);
        cache
            .ensure(TextSlot::Title, UI_TITLE, 46.0, TEXT_ACCENT)
            .expect("shape title");
        let atlas_id = cache.slots[TextSlot::Title.index()].atlas_id;
        assert_eq!(atlas_id, 1);
        let atlas = cache.atlases.get(&atlas_id).expect("atlas entry");
        assert!(atlas.width > 0 && atlas.height > 0);
        let shaped = cache.slots[TextSlot::Title.index()]
            .shaped
            .as_ref()
            .expect("shaped");
        assert!(shaped.width > 100.0 && shaped.height > 10.0);
        assert!(!shaped.quads.is_empty());

        // Re-shaping different Russian text reuses the same fixed atlas id.
        cache
            .ensure(TextSlot::Title, UI_PAUSED, 46.0, TEXT_ACCENT)
            .expect("shape pause");
        assert_eq!(cache.slots[TextSlot::Title.index()].atlas_id, atlas_id);
        assert_eq!(cache.atlases.len(), 1);
        assert_eq!(cache.slots[TextSlot::Title.index()].text, UI_PAUSED);
        assert_eq!(
            cache.atlases.get(&atlas_id).expect("atlas").width,
            cache.slots[TextSlot::Title.index()]
                .shaped
                .as_ref()
                .expect("shaped")
                .atlas
                .width
        );

        // Invalid font size is rejected without mutating the slot.
        assert!(cache
            .ensure(TextSlot::Title, "тест", f32::NAN, TEXT_WHITE)
            .is_err());
        assert_eq!(cache.slots[TextSlot::Title.index()].text, UI_PAUSED);

        // Shaping and pushing multiple lines works (controls body has newlines).
        cache
            .ensure(TextSlot::ControlsBody, UI_CONTROLS_BODY, 16.0, TEXT_WHITE)
            .expect("shape controls");
        let scaled = cache.slots[TextSlot::ControlsBody.index()]
            .shaped
            .as_ref()
            .expect("shaped");
        assert!(scaled.height > 40.0, "multi-line text has several lines");
        let mut list = UiDrawList::new();
        let pending = [PendingText {
            slot: TextSlot::ControlsBody,
            text: UI_CONTROLS_BODY.to_owned(),
            rect: rect(408.0, 534.0, 464.0, 176.0).expect("rect"),
            style: TextStyle::left_top(16.0, TEXT_WHITE),
        }];
        cache
            .draw_pending(&mut list, &pending)
            .expect("draw pending");
        assert!(!list.is_empty(), "text batch was emitted");
    }

    #[test]
    fn ui_key_code_maps_menu_and_dialogue_keys() {
        assert_eq!(ui_key_code(KEY_ESCAPE), Some(KeyCode::Escape));
        assert_eq!(ui_key_code(KEY_ENTER), Some(KeyCode::Enter));
        assert_eq!(ui_key_code(KEY_SPACE), Some(KeyCode::Space));
        assert_eq!(ui_key_code(KEY_TAB), Some(KeyCode::Tab));
        assert_eq!(ui_key_code(KEY_UP), Some(KeyCode::ArrowUp));
        assert_eq!(ui_key_code(KEY_DOWN), Some(KeyCode::ArrowDown));
        assert_eq!(ui_key_code(KEY_LEFT), Some(KeyCode::ArrowLeft));
        assert_eq!(ui_key_code(KEY_RIGHT), Some(KeyCode::ArrowRight));
        assert_eq!(ui_key_code(KEY_D0), Some(KeyCode::Digit0));
        assert_eq!(ui_key_code(KEY_D1), Some(KeyCode::Digit1));
        assert_eq!(ui_key_code(KEY_D9), Some(KeyCode::Digit9));
        assert_eq!(ui_key_code(87), None);
        assert_eq!(ui_key_code(-1), None);
    }

    #[test]
    fn ui_input_builder_converts_pointer_focus_mouse_and_keys() {
        let snapshot = InputSnapshot {
            keys_down: vec![KEY_SHIFT_LEFT],
            keys_pressed: vec![KEY_ENTER, 87],
            keys_released: Vec::new(),
            mouse_buttons_down: Vec::new(),
            mouse_buttons_pressed: vec![MOUSE_LEFT],
            mouse_buttons_released: vec![MOUSE_LEFT],
            cursor: (640.0, 400.0),
            scroll_delta: (0.0, 0.0),
            focused: true,
        };
        let input = build_ui_input(&snapshot, 1.0 / 60.0).expect("input");
        assert_eq!(input.viewport(), VIEWPORT_SIZE);
        assert!((input.pixels_per_point() - PIXELS_PER_POINT).abs() < f32::EPSILON);
        // Invalid delta and non-finite cursor are rejected/sanitized cleanly.
        let mut bad_cursor = snapshot.clone();
        bad_cursor.cursor = (f64::NAN, f64::INFINITY);
        bad_cursor.focused = false;
        assert!(build_ui_input(&bad_cursor, 1.0 / 60.0).is_ok());
        assert!(build_ui_input(&snapshot, f32::NAN).is_err());
    }

    #[test]
    fn menu_status_messages_are_shown_and_expire() {
        let mut system = UiSystem::new().expect("ui system");
        assert!(system.status_message().is_empty());
        system.set_status_message(MESSAGE_SAVED);
        assert_eq!(system.status_message(), MESSAGE_SAVED);
        system.tick(1.0);
        assert_eq!(system.status_message(), MESSAGE_SAVED);
        system.tick(10.0);
        assert!(system.status_message().is_empty());
        system.set_status_message(MESSAGE_NOTHING_TO_SAVE);
        system.clear_status_message();
        assert!(system.status_message().is_empty());

        // Menu layout still succeeds while a status message is visible.
        let game = Game::new().expect("game");
        let snapshot = InputSnapshot {
            focused: true,
            ..InputSnapshot::default()
        };
        let input = build_ui_input(&snapshot, 1.0 / 60.0).expect("input");
        system.set_status_message(MESSAGE_SAVE_NOT_FOUND);
        system.begin_frame(&input).expect("begin");
        let action = system.layout(&game).expect("menu layout");
        assert_eq!(action, None);
        system.finish_frame().expect("finish");
        let (list, atlases) = system.draw_data();
        assert!(!list.is_empty());
        assert!(!atlases.is_empty());
    }

    #[test]
    fn dialogue_ui_default_config_is_russian() {
        let config = DialogueUiConfig::default();
        config.validate().expect("valid default config");
        assert_eq!(config.strings, threetone::locale::DialogueStrings::RU);
        assert!(has_cyrillic(config.strings.next_button_label));
        assert!(has_cyrillic(config.strings.advance_hint));
        assert!(has_cyrillic(config.strings.choice_hint));
        let system = UiSystem::new().expect("UI system initializes with Russian font");
        assert_eq!(system.mode(), UiMode::Auto);
        assert!(!system.show_controls);
    }

    #[test]
    fn dialogue_cancel_frame_keeps_atlases_for_draw_data() {
        let mut system = UiSystem::new().expect("ui system");
        let mut game = Game::new().expect("game");
        assert!(game.start_game());
        game.start_dialogue("elder").expect("start elder dialogue");
        assert_eq!(game.phase(), Phase::Dialogue);

        let dt = 1.0 / 60.0;
        let idle_snapshot = InputSnapshot {
            focused: true,
            ..InputSnapshot::default()
        };
        let idle_input = build_ui_input(&idle_snapshot, dt).expect("idle input");
        system.begin_frame(&idle_input).expect("begin open frame");
        assert_eq!(system.layout(&game).expect("layout dialogue"), None);
        let open_frame = system
            .draw_dialogue(
                &idle_input,
                game.dialogue_session_mut().expect("dialogue session"),
            )
            .expect("draw dialogue");
        assert!(open_frame.action.is_none());
        system.finish_frame().expect("finish open frame");
        let (_, open_atlases) = system.draw_data();
        assert!(!open_atlases.is_empty(), "dialogue atlases are present");

        let cancel_snapshot = InputSnapshot {
            focused: true,
            keys_pressed: vec![crate::KEY_ESCAPE],
            ..InputSnapshot::default()
        };
        let cancel_input = build_ui_input(&cancel_snapshot, dt).expect("cancel input");
        system
            .begin_frame(&cancel_input)
            .expect("begin cancel frame");
        assert_eq!(system.layout(&game).expect("layout dialogue"), None);
        let cancel_frame = system
            .draw_dialogue(
                &cancel_input,
                game.dialogue_session_mut().expect("dialogue session"),
            )
            .expect("draw cancelling dialogue");
        assert_eq!(
            cancel_frame.action,
            Some(threetone::ui_dialogue::DialogueUiAction::Cancelled)
        );
        game.after_dialogue_frame(&cancel_frame.events, false)
            .expect("apply dialogue frame");
        game.finish_dialogue().expect("finish dialogue");
        assert_eq!(game.phase(), Phase::Playing);
        system.finish_frame().expect("finish cancel frame");

        // The retiring frame still references dialogue atlases even though
        // `DialogueUi` already cleared its cache; both GL and software UI
        // submission must receive every requested atlas.
        let (list, atlases) = system.draw_data();
        assert!(
            atlases.contains_key(&threetone::ui_dialogue::DIALOGUE_ATLAS_ID_BASE),
            "dialogue atlases survive the cancelling frame"
        );
        for batch in &list.batches {
            if matches!(batch.shader, UiShader::Text | UiShader::Sdf) {
                assert!(
                    atlases.contains_key(&batch.atlas_id),
                    "missing retiring dialogue atlas {}",
                    batch.atlas_id
                );
            }
        }
        threetone::ui_render::render_to_texture(
            list,
            VIEWPORT_WIDTH,
            VIEWPORT_HEIGHT,
            atlases,
            [5, 8, 18, 255],
        )
        .expect("software fallback renders the cancelling dialogue frame");

        // On the next non-dialogue frame the retained cache is dropped.
        system.begin_frame(&idle_input).expect("begin next frame");
        assert_eq!(system.layout(&game).expect("layout gameplay"), None);
        assert!(system.last_dialogue_atlases.is_empty());
        system.finish_frame().expect("finish next frame");
    }

    #[test]
    fn ui_system_builds_menu_and_hud_draw_lists() {
        let mut system = UiSystem::new().expect("ui system");
        let mut game = Game::new().expect("game");
        let dt = 1.0 / 60.0;
        let snapshot = InputSnapshot {
            focused: true,
            cursor: (640.0, 300.0),
            ..InputSnapshot::default()
        };
        let input = build_ui_input(&snapshot, dt).expect("ui input");
        system.begin_frame(&input).expect("begin");
        let action = system.layout(&game).expect("layout menu");
        assert_eq!(action, None);
        system.finish_frame().expect("finish");
        let (list, atlases) = system.draw_data();
        assert!(!list.is_empty(), "menu has panels/text");
        assert!(!atlases.is_empty(), "text atlases are present");

        // Toggle controls shows an additional panel/text without errors.
        system.toggle_controls();
        assert!(system.show_controls);
        system.begin_frame(&input).expect("begin");
        let _ = system.layout(&game).expect("layout menu controls");
        system.finish_frame().expect("finish");
        let (list, _) = system.draw_data();
        assert!(!list.is_empty());

        // Playing HUD works and shows interaction/quest text.
        assert!(game.start_game());
        system.begin_frame(&input).expect("begin");
        let action = system.layout(&game).expect("layout hud");
        assert_eq!(action, None);
        system.finish_frame().expect("finish");
        let (list, atlases) = system.draw_data();
        assert!(!list.is_empty());
        assert!(atlases.contains_key(&1));
    }
}
