//! Reusable dialogue UI panel built on [`crate::ui_core`], [`crate::ui_immediate`],
//! and [`crate::ui_text`].
//!
//! The panel renders a [`DialogueView`] (speaker, portrait initial, wrapped page
//! text, page indicator, choices, and a "Next" button) into a [`UiDrawList`] and
//! translates keyboard/mouse input from a [`crate::ui_core::UiInput`] snapshot into
//! [`DialogueSession`] actions. It never mutates the dialogue session on
//! rendering errors: the layout and shaped text cache are rebuilt into temporary
//! storage and only swapped in after the whole page has been prepared, and
//! session actions are transactional as provided by `dialogue.rs`.
//!
//! # Input contract
//! - Pointer clicks are edge-triggered: a primary button press inside the panel
//!   followed by a release inside the same interactive target activates it.
//!   Releases outside the pressed target do not click. Stray clicks inside the
//!   panel are consumed (`consumed_input == true`) without an action; clicks
//!   outside the panel are not consumed and never fall through to panel input.
//! - `Enter`/`Space` advance pages (or follow a linear `next`) when choices are
//!   not pending, and confirm the highlighted available choice on the last page
//!   with choices. `Space` behaves exactly like `Enter`.
//! - `ArrowUp`/`ArrowDown` move the highlight through available choices only,
//!   skipping disabled entries and wrapping at the ends.
//! - `Digit1`..`Digit9` select the choice displayed with that number (choice
//!   declaration index `digit - 1`) when it is available; unavailable or
//!   out-of-range digits are ignored.
//! - `Escape` returns [`DialogueUiAction::Cancelled`] without mutating the
//!   session. The caller decides whether to hide the panel, end the session, or
//!   reopen it later.
//! - Every key event while the panel is active is marked as consumed. Pointer
//!   events inside the panel are consumed; pointer moves are not.
//!
//! # Text layout contract
//! Page text is wrapped by Unicode scalar values (`char`s), never UTF-8 bytes.
//! Wrapping prefers spaces, splits words longer than the panel width at
//! character boundaries, honors explicit `\n`, and truncates the last visible
//! line with an ellipsis (`…` when the font maps that glyph, otherwise `...`)
//! when the text does not fit into `max_text_lines`. A page body exceeding
//! `max_text_chars` fails with [`DialogueUiError::TextTooLong`].
//!
//! # Text shaping cache and atlases
//! Every shaped text element owns a stable atlas id derived from
//! [`DialogueUiConfig::atlas_id_base`] and its slot index. Shaped glyphs,
//! wrapped lines, layout rectangles, and the atlas pixel data are cached per
//! page/view signature, viewport, font, DPI scale, and config. Repeated frames
//! on the same page reuse the cache without rebuilding layout or cloning pixel
//! data. The draw list receives metadata-only texture requests for the atlas
//! ids it references; the renderer should use [`DialogueUi::atlases`] (or
//! [`DialogueUi::texture_assets`]) for the actual atlas pixel data, following
//! the same pattern as `examples/arena_demo.rs`. The layout, shaping, and draw
//! hot path performs no heap allocation on repeated frames of the same page;
//! the owned `current_node` string in [`DialogueUiFrame`] is the only
//! per-frame allocation required by the result API.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use crate::assets::TextureAsset;
use crate::dialogue::{
    DialogueError, DialogueEvent, DialogueOutcome, DialogueSession, DialogueView,
    MAX_DIALOGUE_CHOICES, MAX_DIALOGUE_TEXT_CHARS,
};
use crate::font::Font;
use crate::locale::{DialogueStrings, Locale};
use crate::ui_core::{
    ClipRect, Color, KeyCode, PointerButton, PointerId, Rect, TextureFormat, UiDrawList, UiError,
    UiQuad, UiShader, UiVertex, Vec2,
};
use crate::ui_immediate::Ui;
use crate::ui_text::{shape_text, ShapedText, TextShapeRequest, UiTextError};

/// Default base atlas id used by the dialogue panel.
///
/// The panel needs one atlas per shaped text slot. The base is placed away from
/// the conventional single-text atlas id `1` to reduce collisions with other
/// `ui_text` users in the same draw list.
pub const DIALOGUE_ATLAS_ID_BASE: u32 = 0x0001_0000;
/// Maximum number of wrapped body lines accepted by [`DialogueUiConfig`].
pub const MAX_DIALOGUE_UI_TEXT_LINES: usize = 16;
/// Maximum number of Unicode scalar values in one wrapped text operation.
pub const MAX_DIALOGUE_UI_TEXT_CHARS: usize = 16_384;
/// Label of the advance/next button (Russian default, see [`DialogueStrings`]).
pub const NEXT_BUTTON_LABEL: &str = DialogueStrings::RU.next_button_label;
/// Footer hint shown while pages are being advanced (Russian default).
pub const ADVANCE_HINT: &str = DialogueStrings::RU.advance_hint;
/// Footer hint shown while choices are awaiting selection (Russian default).
pub const CHOICE_HINT: &str = DialogueStrings::RU.choice_hint;

const SLOT_SPEAKER: usize = 0;
const SLOT_INDICATOR: usize = 1;
const SLOT_HINT: usize = 2;
const SLOT_PORTRAIT: usize = 3;
const SLOT_NEXT: usize = 4;
const SLOT_TEXT_BASE: usize = 5;
const TEXT_ATLAS_MAX_WIDTH: u32 = 1024;
const ELLIPSIS_UNICODE: char = '…';
const ELLIPSIS_ASCII: &str = "...";

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Cloneable wrapper around a [`UiTextError`] kept for error sources.
///
/// `UiTextError` contains non-cloneable font/text payloads, while
/// [`DialogueUiError`] is required to be cloneable and comparable. The wrapper
/// keeps the original error behind an `Arc` so `source()` still exposes the
/// underlying typed error chain.
#[derive(Clone, Debug)]
pub struct DialogueTextError(Arc<UiTextError>);

impl DialogueTextError {
    /// Wrap a `UiTextError`.
    #[must_use]
    pub fn new(error: UiTextError) -> Self {
        Self(Arc::new(error))
    }

    /// Borrow the wrapped `UiTextError`.
    #[must_use]
    pub fn inner(&self) -> &UiTextError {
        &self.0
    }
}

impl fmt::Display for DialogueTextError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ошибка текста диалога: {}", self.0)
    }
}

impl std::error::Error for DialogueTextError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.0.as_ref())
    }
}

impl PartialEq for DialogueTextError {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_string() == other.0.to_string()
    }
}

impl Eq for DialogueTextError {}

impl From<UiTextError> for DialogueTextError {
    fn from(error: UiTextError) -> Self {
        Self::new(error)
    }
}

/// Typed errors produced by the dialogue UI panel.
#[derive(Clone, Debug, PartialEq)]
pub enum DialogueUiError {
    /// A configuration field is valid as a number but outside its allowed range.
    InvalidConfig {
        /// Offending configuration field.
        field: &'static str,
        /// Human-readable reason.
        reason: &'static str,
    },
    /// A configuration field, wrap argument, or the viewport is NaN or infinite.
    NonFinite {
        /// Field or input that was non-finite.
        field: &'static str,
    },
    /// The viewport or the panel's content area has no usable area.
    ZeroViewport,
    /// The active page body exceeds the configured character limit.
    TextTooLong {
        /// Observed Unicode scalar count.
        chars: usize,
        /// Configured limit.
        limit: usize,
    },
    /// A node exposes more choices than the dialogue schema/UI hard limit.
    TooManyChoices {
        /// Observed choice count or configured visible choice count.
        count: usize,
        /// Hard limit ([`MAX_DIALOGUE_CHOICES`]).
        limit: usize,
    },
    /// A [`DialogueSession`] action failed; the session and panel state are unchanged.
    Dialogue(DialogueError),
    /// A draw-list operation failed (limits, geometry, overflow).
    Ui(UiError),
    /// Text shaping or draw-list text placement failed.
    Text(DialogueTextError),
}

impl fmt::Display for DialogueUiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig { field, reason } => write!(
                f,
                "недопустимое значение поля настроек диалогового UI «{field}»: {reason}"
            ),
            Self::NonFinite { field } => {
                write!(
                    f,
                    "значение «{field}» диалогового UI должно быть конечным числом"
                )
            }
            Self::ZeroViewport => {
                f.write_str("область отображения диалогового UI не имеет полезной площади")
            }
            Self::TextTooLong { chars, limit } => write!(
                f,
                "текст страницы диалогового UI содержит {chars} символов при ограничении {limit}"
            ),
            Self::TooManyChoices { count, limit } => write!(
                f,
                "число вариантов ответа диалогового UI ({count}) превышает ограничение {limit}"
            ),
            Self::Dialogue(error) => write!(f, "ошибка диалоговой сессии: {error}"),
            Self::Ui(error) => write!(f, "ошибка отрисовки диалогового UI: {error}"),
            Self::Text(error) => write!(f, "ошибка текста диалогового UI: {error}"),
        }
    }
}

impl std::error::Error for DialogueUiError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Dialogue(error) => Some(error),
            Self::Ui(error) => Some(error),
            Self::Text(error) => Some(error),
            Self::InvalidConfig { .. }
            | Self::NonFinite { .. }
            | Self::ZeroViewport
            | Self::TextTooLong { .. }
            | Self::TooManyChoices { .. } => None,
        }
    }
}

impl From<DialogueError> for DialogueUiError {
    fn from(error: DialogueError) -> Self {
        Self::Dialogue(error)
    }
}

impl From<UiError> for DialogueUiError {
    fn from(error: UiError) -> Self {
        Self::Ui(error)
    }
}

impl From<UiTextError> for DialogueUiError {
    fn from(error: UiTextError) -> Self {
        Self::Text(DialogueTextError::new(error))
    }
}

impl From<DialogueTextError> for DialogueUiError {
    fn from(error: DialogueTextError) -> Self {
        Self::Text(error)
    }
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Vertical placement of the dialogue panel inside the viewport.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum PanelAnchor {
    /// Anchor the panel near the top safe margin.
    Top,
    /// Center the panel vertically.
    Center,
    /// Anchor the panel near the bottom safe margin (default).
    #[default]
    Bottom,
}

/// Visual and layout configuration of [`DialogueUi`].
///
/// All sizes are logical pixels. Use [`DialogueUiConfig::validate`] (or
/// [`DialogueUi::new`]) to check ranges before drawing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DialogueUiConfig {
    /// Vertical anchor of the panel.
    pub panel_anchor: PanelAnchor,
    /// Minimum panel height; the panel grows upward/downward to fit content,
    /// clamped to the viewport.
    pub panel_height: f32,
    /// Fraction of the viewport width used by the panel, in `(0, 1]`.
    pub width_ratio: f32,
    /// Safe margin from the viewport edges.
    pub safe_margin: f32,
    /// Inner panel padding.
    pub padding: f32,
    /// Gap between the speaker row, text block, choices, and footer.
    pub block_gap: f32,
    /// Gap between adjacent choice rows.
    pub choice_gap: f32,
    /// Gap between the portrait square and the content column.
    pub portrait_gap: f32,
    /// Whether the procedural portrait initial is drawn.
    pub show_portrait: bool,
    /// Portrait square size before clamping to the panel.
    pub portrait_size: f32,
    /// Font size of the portrait initial.
    pub portrait_font_size: f32,
    /// Font size of the speaker name.
    pub speaker_font_size: f32,
    /// Font size of the page body text.
    pub text_font_size: f32,
    /// Font size of choice labels and the next button label.
    pub choice_font_size: f32,
    /// Font size of the hint and page indicator.
    pub hint_font_size: f32,
    /// Extra vertical spacing between wrapped body text lines.
    pub line_spacing: f32,
    /// Height of one choice row.
    pub choice_height: f32,
    /// Horizontal text inset of choices and the next button.
    pub choice_padding: f32,
    /// Footer height (hint and next button).
    pub footer_height: f32,
    /// Width of the next button (clamped to the content width).
    pub next_button_width: f32,
    /// Panel border and selection outline thickness (`0` disables outlines).
    pub border_thickness: f32,
    /// Maximum wrapped body lines drawn on the page (`1..=16`).
    pub max_text_lines: usize,
    /// Maximum Unicode scalar values accepted for the page body text.
    pub max_text_chars: usize,
    /// Maximum visible choice rows (`1..=MAX_DIALOGUE_CHOICES`); extra choices
    /// scroll into view around the highlighted choice.
    pub max_visible_choices: usize,
    /// Base atlas id; slot `n` uses `atlas_id_base + n`. Must be non-zero and
    /// leave room for all slots.
    pub atlas_id_base: u32,
    /// Localized user-facing strings (Russian default; see [`DialogueStrings`]).
    pub strings: DialogueStrings,
    /// Panel background color.
    pub background: Color,
    /// Border, portrait border, and generic outline color.
    pub border: Color,
    /// Body text color.
    pub text: Color,
    /// Speaker name color.
    pub speaker: Color,
    /// Page indicator color.
    pub indicator: Color,
    /// Footer hint color.
    pub hint: Color,
    /// Portrait background color.
    pub portrait_bg: Color,
    /// Portrait border color.
    pub portrait_border: Color,
    /// Portrait initial color.
    pub portrait_text: Color,
    /// Normal choice row background.
    pub choice_bg: Color,
    /// Hovered choice row background.
    pub choice_hover_bg: Color,
    /// Disabled choice row background.
    pub choice_disabled_bg: Color,
    /// Highlighted choice row background.
    pub choice_selected_bg: Color,
    /// Highlighted choice row outline color.
    pub choice_selected_border: Color,
    /// Normal choice text color.
    pub choice_text: Color,
    /// Disabled choice text color.
    pub choice_disabled_text: Color,
    /// Highlighted choice text color.
    pub choice_selected_text: Color,
    /// Enabled next button background.
    pub next_bg: Color,
    /// Hovered next button background.
    pub next_hover_bg: Color,
    /// Disabled next button background.
    pub next_disabled_bg: Color,
    /// Enabled next button text color.
    pub next_text: Color,
    /// Disabled next button text color.
    pub next_disabled_text: Color,
    /// Choice scrollbar track color.
    pub scrollbar_track: Color,
    /// Choice scrollbar thumb color.
    pub scrollbar_thumb: Color,
}

impl Default for DialogueUiConfig {
    fn default() -> Self {
        Self {
            panel_anchor: PanelAnchor::Bottom,
            panel_height: 210.0,
            width_ratio: 0.92,
            safe_margin: 16.0,
            padding: 16.0,
            block_gap: 10.0,
            choice_gap: 6.0,
            portrait_gap: 12.0,
            show_portrait: true,
            portrait_size: 96.0,
            portrait_font_size: 32.0,
            speaker_font_size: 20.0,
            text_font_size: 18.0,
            choice_font_size: 16.0,
            hint_font_size: 13.0,
            line_spacing: 2.0,
            choice_height: 30.0,
            choice_padding: 10.0,
            footer_height: 28.0,
            next_button_width: 92.0,
            border_thickness: 2.0,
            max_text_lines: 4,
            max_text_chars: MAX_DIALOGUE_TEXT_CHARS,
            max_visible_choices: 6,
            atlas_id_base: DIALOGUE_ATLAS_ID_BASE,
            strings: DialogueStrings::RU,
            background: Color::new(18, 20, 28, 238),
            border: Color::new(116, 136, 168, 255),
            text: Color::new(238, 241, 248, 255),
            speaker: Color::new(255, 214, 120, 255),
            indicator: Color::new(176, 186, 202, 255),
            hint: Color::new(152, 162, 180, 255),
            portrait_bg: Color::new(38, 44, 60, 255),
            portrait_border: Color::new(126, 146, 176, 255),
            portrait_text: Color::new(246, 232, 186, 255),
            choice_bg: Color::new(32, 36, 48, 242),
            choice_hover_bg: Color::new(48, 58, 78, 255),
            choice_disabled_bg: Color::new(27, 29, 37, 220),
            choice_selected_bg: Color::new(58, 80, 116, 255),
            choice_selected_border: Color::new(142, 192, 255, 255),
            choice_text: Color::new(236, 239, 246, 255),
            choice_disabled_text: Color::new(108, 114, 128, 255),
            choice_selected_text: Color::new(255, 255, 255, 255),
            next_bg: Color::new(48, 88, 140, 255),
            next_hover_bg: Color::new(64, 112, 172, 255),
            next_disabled_bg: Color::new(38, 42, 52, 255),
            next_text: Color::new(245, 248, 255, 255),
            next_disabled_text: Color::new(105, 110, 122, 255),
            scrollbar_track: Color::new(30, 34, 44, 255),
            scrollbar_thumb: Color::new(130, 160, 200, 255),
        }
    }
}

impl DialogueUiConfig {
    /// Default configuration with user-facing strings for `locale`.
    ///
    /// Equivalent to `DialogueUiConfig { strings:
    /// DialogueStrings::for_locale(locale), ..DialogueUiConfig::default() }`.
    #[must_use]
    pub fn for_locale(locale: Locale) -> Self {
        Self {
            strings: DialogueStrings::for_locale(locale),
            ..Self::default()
        }
    }

    /// Validate all fields, returning a typed error without mutating anything.
    ///
    /// Checks finiteness first ([`DialogueUiError::NonFinite`]), then ranges
    /// ([`DialogueUiError::InvalidConfig`]) and the hard choice limit
    /// ([`DialogueUiError::TooManyChoices`]).
    pub fn validate(&self) -> Result<(), DialogueUiError> {
        self.validate_finite()?;
        self.validate_ranges()?;
        self.validate_limits()
    }

    fn validate_finite(&self) -> Result<(), DialogueUiError> {
        let finite = [
            ("panel_height", self.panel_height),
            ("width_ratio", self.width_ratio),
            ("safe_margin", self.safe_margin),
            ("padding", self.padding),
            ("block_gap", self.block_gap),
            ("choice_gap", self.choice_gap),
            ("portrait_gap", self.portrait_gap),
            ("portrait_size", self.portrait_size),
            ("portrait_font_size", self.portrait_font_size),
            ("speaker_font_size", self.speaker_font_size),
            ("text_font_size", self.text_font_size),
            ("choice_font_size", self.choice_font_size),
            ("hint_font_size", self.hint_font_size),
            ("line_spacing", self.line_spacing),
            ("choice_height", self.choice_height),
            ("choice_padding", self.choice_padding),
            ("footer_height", self.footer_height),
            ("next_button_width", self.next_button_width),
            ("border_thickness", self.border_thickness),
        ];
        for (field, value) in finite {
            if !value.is_finite() {
                return Err(DialogueUiError::NonFinite { field });
            }
        }
        if !(self.text_font_size * 1.2 + self.line_spacing).is_finite() {
            return Err(DialogueUiError::NonFinite {
                field: "line_spacing",
            });
        }
        Ok(())
    }

    fn validate_ranges(&self) -> Result<(), DialogueUiError> {
        let positive = [
            ("panel_height", self.panel_height),
            ("portrait_size", self.portrait_size),
            ("portrait_font_size", self.portrait_font_size),
            ("speaker_font_size", self.speaker_font_size),
            ("text_font_size", self.text_font_size),
            ("choice_font_size", self.choice_font_size),
            ("hint_font_size", self.hint_font_size),
            ("choice_height", self.choice_height),
            ("footer_height", self.footer_height),
            ("next_button_width", self.next_button_width),
        ];
        for (field, value) in positive {
            if value <= 0.0 {
                return Err(DialogueUiError::InvalidConfig {
                    field,
                    reason: "должно быть больше нуля",
                });
            }
        }
        let font_sizes = [
            ("portrait_font_size", self.portrait_font_size),
            ("speaker_font_size", self.speaker_font_size),
            ("text_font_size", self.text_font_size),
            ("choice_font_size", self.choice_font_size),
            ("hint_font_size", self.hint_font_size),
        ];
        for (field, value) in font_sizes {
            if value > 1024.0 {
                return Err(DialogueUiError::InvalidConfig {
                    field,
                    reason: "не должно превышать 1024 логических пикселя",
                });
            }
        }
        if self.width_ratio <= 0.0 || self.width_ratio > 1.0 {
            return Err(DialogueUiError::InvalidConfig {
                field: "width_ratio",
                reason: "должно быть в диапазоне (0, 1]",
            });
        }
        let non_negative = [
            ("safe_margin", self.safe_margin),
            ("padding", self.padding),
            ("block_gap", self.block_gap),
            ("choice_gap", self.choice_gap),
            ("portrait_gap", self.portrait_gap),
            ("line_spacing", self.line_spacing),
            ("choice_padding", self.choice_padding),
            ("border_thickness", self.border_thickness),
        ];
        for (field, value) in non_negative {
            if value < 0.0 {
                return Err(DialogueUiError::InvalidConfig {
                    field,
                    reason: "не должно быть отрицательным",
                });
            }
        }
        Ok(())
    }

    fn validate_limits(&self) -> Result<(), DialogueUiError> {
        if self.max_text_lines == 0 || self.max_text_lines > MAX_DIALOGUE_UI_TEXT_LINES {
            return Err(DialogueUiError::InvalidConfig {
                field: "max_text_lines",
                reason: "должно быть в диапазоне 1..=16",
            });
        }
        if self.max_text_chars == 0 || self.max_text_chars > MAX_DIALOGUE_UI_TEXT_CHARS {
            return Err(DialogueUiError::InvalidConfig {
                field: "max_text_chars",
                reason: "должно быть в диапазоне 1..=16384",
            });
        }
        if self.max_visible_choices == 0 {
            return Err(DialogueUiError::InvalidConfig {
                field: "max_visible_choices",
                reason: "должно быть не меньше 1",
            });
        }
        if self.max_visible_choices > MAX_DIALOGUE_CHOICES {
            return Err(DialogueUiError::TooManyChoices {
                count: self.max_visible_choices,
                limit: MAX_DIALOGUE_CHOICES,
            });
        }
        if self.atlas_id_base == 0 {
            return Err(DialogueUiError::InvalidConfig {
                field: "atlas_id_base",
                reason: "должно быть ненулевым (идентификатор атласа 0 зарезервирован за сплошными прямоугольниками)",
            });
        }
        let slot_count = self.slot_count();
        let last_offset = u32::try_from(slot_count.saturating_sub(1)).map_err(|_| {
            DialogueUiError::InvalidConfig {
                field: "atlas_id_base",
                reason: "число слотов превышает адресное пространство идентификаторов атласов u32",
            }
        })?;
        if self.atlas_id_base.checked_add(last_offset).is_none() {
            return Err(DialogueUiError::InvalidConfig {
                field: "atlas_id_base",
                reason: "диапазон идентификаторов атласов переполняет u32",
            });
        }
        Ok(())
    }

    fn slot_count(&self) -> usize {
        SLOT_TEXT_BASE
            .saturating_add(self.max_text_lines)
            .saturating_add(MAX_DIALOGUE_CHOICES)
    }

    fn choice_slot_base(&self) -> usize {
        SLOT_TEXT_BASE.saturating_add(self.max_text_lines)
    }
}

// ---------------------------------------------------------------------------
// Frame results
// ---------------------------------------------------------------------------

/// Session action performed while processing one UI frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DialogueUiAction {
    /// `DialogueSession::advance_page` was called (page turn, linear next, or end).
    Advance,
    /// `DialogueSession::select_choice` was called with this zero-based index.
    Select(usize),
    /// `Escape` closed the panel without mutating the session.
    Cancelled,
}

/// Result of drawing one dialogue panel frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DialogueUiFrame {
    /// Whether the panel consumed any pointer or key input this frame.
    pub consumed_input: bool,
    /// Session action performed by this frame, if any.
    pub action: Option<DialogueUiAction>,
    /// Events emitted by the session action in this frame only (empty otherwise).
    pub events: Vec<DialogueEvent>,
    /// Whether the dialogue session has ended (before or during this frame).
    pub finished: bool,
    /// Current session node id after this frame (`None` after the dialogue ended).
    pub current_node: Option<String>,
}

impl DialogueUiFrame {
    /// Frame returned when the session is already ended and nothing is drawn.
    #[must_use]
    pub fn ended() -> Self {
        Self {
            consumed_input: false,
            action: None,
            events: Vec::new(),
            finished: true,
            current_node: None,
        }
    }

    /// Frame returned after `Escape`; `current_node` is the node still open in
    /// the session.
    #[must_use]
    pub fn cancelled(current_node: Option<String>) -> Self {
        Self {
            consumed_input: true,
            action: Some(DialogueUiAction::Cancelled),
            events: Vec::new(),
            finished: false,
            current_node,
        }
    }

    /// Whether this frame represents an `Escape` cancellation.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.action == Some(DialogueUiAction::Cancelled)
    }
}

// ---------------------------------------------------------------------------
// Pure text wrapping
// ---------------------------------------------------------------------------

/// Result of wrapping one text block.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct WrappedText {
    /// Wrapped lines in display order (empty when the input is empty).
    pub lines: Vec<String>,
    /// Whether content was dropped and the last line ends with an ellipsis.
    pub truncated: bool,
}

/// Validate wrapping arguments and wrap `text` into at most `max_lines` lines.
///
/// Wrapping is deterministic and works on Unicode scalar values. Spaces are
/// preferred break points, long words are split at character boundaries, and
/// explicit `\n` starts a new line. `max_width` is the logical line width.
pub fn wrap_text(
    font: &Font,
    text: &str,
    font_size: f32,
    max_width: f32,
    max_lines: usize,
) -> Result<WrappedText, DialogueUiError> {
    if !font_size.is_finite() {
        return Err(DialogueUiError::NonFinite { field: "font_size" });
    }
    if !max_width.is_finite() {
        return Err(DialogueUiError::NonFinite { field: "max_width" });
    }
    if font_size <= 0.0 || font_size > 1024.0 {
        return Err(DialogueUiError::InvalidConfig {
            field: "font_size",
            reason: "должно быть в диапазоне (0, 1024]",
        });
    }
    if max_width <= 0.0 {
        return Err(DialogueUiError::InvalidConfig {
            field: "max_width",
            reason: "должно быть больше нуля",
        });
    }
    if max_lines == 0 || max_lines > MAX_DIALOGUE_UI_TEXT_LINES {
        return Err(DialogueUiError::InvalidConfig {
            field: "max_lines",
            reason: "должно быть в диапазоне 1..=16",
        });
    }
    let char_count = text.chars().count();
    if char_count > MAX_DIALOGUE_UI_TEXT_CHARS {
        return Err(DialogueUiError::TextTooLong {
            chars: char_count,
            limit: MAX_DIALOGUE_UI_TEXT_CHARS,
        });
    }
    Ok(wrap_text_unchecked(
        font, text, font_size, max_width, max_lines,
    ))
}

fn char_advance(
    font: &Font,
    ch: char,
    font_size: f32,
    scale: f32,
    space_advance: f32,
) -> (Option<u16>, f32) {
    let glyph = font.glyph_index(ch);
    let advance = if ch == ' ' {
        space_advance.max(font_size * 0.25)
    } else {
        glyph.map_or(font_size * 0.5, |id| {
            f32::from(font.advance_width(id)) * scale
        })
    };
    (glyph, advance)
}

fn pair_kern(
    font: &Font,
    previous: Option<u16>,
    glyph: Option<u16>,
    ch: char,
    font_size: f32,
) -> f32 {
    if ch == ' ' {
        0.0
    } else {
        match (previous, glyph) {
            (Some(left), Some(right)) => font.kerning_scaled(left, right, font_size),
            _ => 0.0,
        }
    }
}

fn measure_text_width(font: &Font, text: &str, font_size: f32) -> f32 {
    let scale = font_size / f32::from(font.units_per_em());
    let space_advance = f32::from(font.advance_width(font.glyph_index(' ').unwrap_or(0))) * scale;
    let mut width = 0.0_f32;
    let mut previous: Option<u16> = None;
    for ch in text.chars() {
        if ch == '\r' || ch == '\n' {
            continue;
        }
        let (glyph, advance) = char_advance(font, ch, font_size, scale, space_advance);
        let kern = pair_kern(font, previous, glyph, ch, font_size);
        width += kern + advance;
        previous = if ch == ' ' { None } else { glyph };
    }
    if width.is_finite() {
        width
    } else {
        0.0
    }
}

fn ellipsis_for_font(font: &Font) -> &'static str {
    if font.glyph_index(ELLIPSIS_UNICODE).is_some() {
        "…"
    } else {
        ELLIPSIS_ASCII
    }
}

fn append_ellipsis(font: &Font, line: &mut String, font_size: f32, max_width: f32) {
    let ellipsis = ellipsis_for_font(font);
    while !line.is_empty() {
        let mut candidate = String::with_capacity(line.len() + ellipsis.len());
        candidate.push_str(line);
        candidate.push_str(ellipsis);
        if measure_text_width(font, &candidate, font_size) <= max_width {
            break;
        }
        line.pop();
    }
    line.push_str(ellipsis);
}

struct WrapParams {
    font_size: f32,
    scale: f32,
    space_advance: f32,
    max_width: f32,
    max_lines: usize,
}

fn wrap_paragraph_into(
    font: &Font,
    chars: &[char],
    params: &WrapParams,
    lines: &mut Vec<String>,
) -> bool {
    let mut pos = 0_usize;
    let mut first_line = true;
    while pos < chars.len() {
        if lines.len() >= params.max_lines {
            return true;
        }
        while pos < chars.len() && chars[pos] == ' ' {
            pos += 1;
        }
        if pos >= chars.len() {
            if first_line && lines.len() >= params.max_lines {
                return true;
            }
            if first_line {
                lines.push(String::new());
            }
            break;
        }
        first_line = false;
        let start = pos;
        let mut width = 0.0_f32;
        let mut previous: Option<u16> = None;
        let mut fit_end = start;
        let mut last_space: Option<usize> = None;
        let mut index = start;
        while index < chars.len() {
            let ch = chars[index];
            let (glyph, advance) = char_advance(
                font,
                ch,
                params.font_size,
                params.scale,
                params.space_advance,
            );
            let kern = pair_kern(font, previous, glyph, ch, params.font_size);
            let new_width = width + kern + advance;
            if index > start && new_width > params.max_width {
                break;
            }
            width = new_width;
            fit_end = index + 1;
            if ch == ' ' {
                last_space = Some(index);
            }
            previous = if ch == ' ' { None } else { glyph };
            index += 1;
        }
        let mut end = if index < chars.len() {
            match last_space {
                Some(space_index) if space_index > start => space_index,
                _ => fit_end,
            }
        } else {
            chars.len()
        };
        if end <= start {
            end = (start + 1).min(chars.len());
        }
        while end > start && chars[end - 1] == ' ' {
            end -= 1;
        }
        let mut line = String::with_capacity(end.saturating_sub(start));
        for &ch in &chars[start..end] {
            line.push(ch);
        }
        lines.push(line);
        pos = if index >= chars.len() {
            chars.len()
        } else {
            end
        };
    }
    false
}

fn wrap_text_unchecked(
    font: &Font,
    text: &str,
    font_size: f32,
    max_width: f32,
    max_lines: usize,
) -> WrappedText {
    let scale = font_size / f32::from(font.units_per_em());
    let space_advance = f32::from(font.advance_width(font.glyph_index(' ').unwrap_or(0))) * scale;
    let params = WrapParams {
        font_size,
        scale,
        space_advance,
        max_width,
        max_lines,
    };
    let mut lines: Vec<String> = Vec::new();
    let mut truncated = false;
    let paragraph_count = text.split('\n').count();
    for (paragraph_index, raw_paragraph) in text.split('\n').enumerate() {
        if truncated {
            break;
        }
        let is_last_paragraph = paragraph_index + 1 == paragraph_count;
        let chars: Vec<char> = raw_paragraph.chars().filter(|ch| *ch != '\r').collect();
        if chars.is_empty() {
            if !is_last_paragraph && paragraph_count > 1 {
                if lines.len() >= max_lines {
                    truncated = true;
                    break;
                }
                lines.push(String::new());
            }
            continue;
        }
        if wrap_paragraph_into(font, &chars, &params, &mut lines) {
            truncated = true;
        }
    }
    if truncated {
        if let Some(last) = lines.last_mut() {
            append_ellipsis(font, last, font_size, max_width);
        }
    }
    WrappedText { lines, truncated }
}

// ---------------------------------------------------------------------------
// Cached layout and view signature
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Eq, PartialEq)]
struct ChoiceSignature {
    text: String,
    available: bool,
}

#[derive(Clone, Debug, PartialEq)]
struct ViewSignature {
    node_id: String,
    speaker: String,
    portrait: Option<String>,
    page_index: usize,
    page_count: usize,
    text: String,
    is_last_page: bool,
    choices: Vec<ChoiceSignature>,
}

impl ViewSignature {
    fn from_view(view: &DialogueView) -> Self {
        Self {
            node_id: view.node_id.clone(),
            speaker: view.speaker.clone(),
            portrait: view.portrait.clone(),
            page_index: view.page_index,
            page_count: view.page_count,
            text: view.text.clone(),
            is_last_page: view.is_last_page,
            choices: view
                .choices
                .iter()
                .map(|choice| ChoiceSignature {
                    text: choice.text.clone(),
                    available: choice.available,
                })
                .collect(),
        }
    }

    fn matches(&self, view: &DialogueView) -> bool {
        self.node_id == view.node_id
            && self.speaker == view.speaker
            && self.portrait == view.portrait
            && self.page_index == view.page_index
            && self.page_count == view.page_count
            && self.text == view.text
            && self.is_last_page == view.is_last_page
            && self.choices.len() == view.choices.len()
            && self
                .choices
                .iter()
                .zip(view.choices.iter())
                .all(|(cached, current)| {
                    cached.text == current.text && cached.available == current.available
                })
    }

    fn has_visible_choices(&self) -> bool {
        self.is_last_page && !self.choices.is_empty()
    }

    fn first_available_choice(&self) -> Option<usize> {
        self.choices.iter().position(|choice| choice.available)
    }
}

#[derive(Clone, Debug)]
struct PanelLayout {
    panel: Rect,
    portrait: Option<Rect>,
    speaker_rect: Rect,
    content_x: f32,
    content_right: f32,
    text_top: f32,
    body_line_height: f32,
    choice_rows: Vec<Rect>,
    next_button: Rect,
    next_enabled: bool,
    hint_rect: Rect,
    scrollbar_track: Option<Rect>,
}

#[derive(Clone, Debug)]
struct PageCache {
    signature: ViewSignature,
    viewport_bits: [u32; 4],
    ppp_bits: u32,
    font_addr: usize,
    font_units: u16,
    font_glyphs: u16,
    config: DialogueUiConfig,
    layout: PanelLayout,
    lines: Vec<String>,
    choice_labels: Vec<String>,
    slots: Vec<Option<ShapedText>>,
    visible_choice_count: usize,
    scrollable_choices: bool,
}

impl PageCache {
    fn matches_key(
        &self,
        view: &DialogueView,
        viewport: Rect,
        font: &Font,
        ppp: f32,
        config: &DialogueUiConfig,
    ) -> bool {
        self.signature.matches(view)
            && self.viewport_bits == rect_bits(viewport)
            && self.ppp_bits == ppp.to_bits()
            && self.font_addr == (font as *const Font as usize)
            && self.font_units == font.units_per_em()
            && self.font_glyphs == font.glyph_count()
            && self.config == *config
    }
}

fn rect_bits(rect: Rect) -> [u32; 4] {
    [
        rect.min.x.to_bits(),
        rect.min.y.to_bits(),
        rect.max.x.to_bits(),
        rect.max.y.to_bits(),
    ]
}

// ---------------------------------------------------------------------------
// Panel state
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PressTarget {
    Choice(usize),
    Next,
    Panel,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct PointerPress {
    pointer: PointerId,
    target: PressTarget,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum UiCommand {
    Advance,
    Select(usize),
    Cancel,
}

/// Stateful dialogue panel that caches layout and shaped text.
///
/// The panel is independent of any specific [`DialogueSession`]: it can be
/// reused across sessions, nodes, and viewports. `DialoguePanel` is an alias
/// kept for callers that prefer the historical name.
#[derive(Clone, Debug)]
pub struct DialogueUi {
    config: DialogueUiConfig,
    selected_choice: Option<usize>,
    choice_scroll: usize,
    pointer_press: Option<PointerPress>,
    cache: Option<PageCache>,
    textures: BTreeMap<u32, TextureAsset>,
    layout_rebuilds: u64,
    open: bool,
    current_node: Option<String>,
}

/// Alias for [`DialogueUi`].
pub type DialoguePanel = DialogueUi;

impl DialogueUi {
    /// Validate `config` and create an empty panel.
    pub fn new(config: DialogueUiConfig) -> Result<Self, DialogueUiError> {
        config.validate()?;
        Ok(Self {
            config,
            selected_choice: None,
            choice_scroll: 0,
            pointer_press: None,
            cache: None,
            textures: BTreeMap::new(),
            layout_rebuilds: 0,
            open: false,
            current_node: None,
        })
    }

    /// Alias for [`DialogueUi::new`].
    pub fn with_config(config: DialogueUiConfig) -> Result<Self, DialogueUiError> {
        Self::new(config)
    }

    /// Borrow the active configuration.
    #[must_use]
    pub fn config(&self) -> &DialogueUiConfig {
        &self.config
    }

    /// Replace the configuration after validation.
    ///
    /// On error the previous configuration and cache stay intact. On success
    /// the cached layout and atlas/selection/scroll/pointer state are cleared
    /// (the next draw rebuilds) so public accessors do not expose stale data.
    pub fn set_config(&mut self, config: DialogueUiConfig) -> Result<(), DialogueUiError> {
        config.validate()?;
        if self.config != config {
            self.config = config;
            self.invalidate_cache();
            self.textures.clear();
            self.selected_choice = None;
            self.choice_scroll = 0;
            self.pointer_press = None;
        }
        Ok(())
    }

    /// Highlighted choice index (declaration index in the session view), if any.
    #[must_use]
    pub fn selected_choice(&self) -> Option<usize> {
        self.selected_choice
    }

    /// Whether the panel is currently showing an active (non-ended, non-cancelled)
    /// dialogue view.
    #[must_use]
    pub fn is_open(&self) -> bool {
        self.open
    }

    /// Node id of the last active rendered view, or `None` after reset/end/cancel.
    #[must_use]
    pub fn current_node(&self) -> Option<&str> {
        self.current_node.as_deref()
    }

    /// Number of successful layout/cache rebuilds since creation or [`Self::reset`].
    #[must_use]
    pub fn layout_rebuilds(&self) -> u64 {
        self.layout_rebuilds
    }

    /// Atlas pixel data keyed by the atlas ids requested by the draw list.
    #[must_use]
    pub fn atlases(&self) -> &BTreeMap<u32, TextureAsset> {
        &self.textures
    }

    /// Alias for [`DialogueUi::atlases`].
    #[must_use]
    pub fn texture_assets(&self) -> &BTreeMap<u32, TextureAsset> {
        &self.textures
    }

    /// Wrapped body text lines of the cached page (empty before the first draw).
    #[must_use]
    pub fn cached_lines(&self) -> &[String] {
        match &self.cache {
            Some(cache) => &cache.lines,
            None => &[],
        }
    }

    /// Displayed choice labels (with `"1. "`-style prefixes and ellipsis) of the
    /// cached page, indexed by declaration index.
    #[must_use]
    pub fn cached_choice_labels(&self) -> &[String] {
        match &self.cache {
            Some(cache) => &cache.choice_labels,
            None => &[],
        }
    }

    /// Logical rectangle of the panel from the last successful layout.
    #[must_use]
    pub fn panel_rect(&self) -> Option<Rect> {
        self.cache.as_ref().map(|cache| cache.layout.panel)
    }

    /// Logical rectangle of the next button from the last successful layout.
    #[must_use]
    pub fn next_button_rect(&self) -> Option<Rect> {
        self.cache.as_ref().map(|cache| cache.layout.next_button)
    }

    /// Logical rectangle of a currently visible choice row, indexed by the
    /// session declaration index. Choices scrolled out of view return `None`.
    #[must_use]
    pub fn choice_rect(&self, choice_index: usize) -> Option<Rect> {
        let cache = self.cache.as_ref()?;
        if choice_index < self.choice_scroll {
            return None;
        }
        let row = choice_index - self.choice_scroll;
        cache.layout.choice_rows.get(row).copied()
    }

    /// Number of currently visible choice rows from the last layout.
    #[must_use]
    pub fn visible_choice_count(&self) -> usize {
        self.cache
            .as_ref()
            .map_or(0, |cache| cache.visible_choice_count)
    }

    /// Clear cached layout, atlases, selection, and input state, and reset the
    /// layout rebuild counter. Configuration is preserved.
    pub fn reset(&mut self) {
        self.invalidate_cache();
        self.textures.clear();
        self.selected_choice = None;
        self.choice_scroll = 0;
        self.pointer_press = None;
        self.layout_rebuilds = 0;
        self.open = false;
        self.current_node = None;
    }

    fn invalidate_cache(&mut self) {
        self.cache = None;
        self.textures.clear();
        self.pointer_press = None;
    }

    fn finish_session_state(&mut self) {
        self.invalidate_cache();
        self.selected_choice = None;
        self.choice_scroll = 0;
        self.open = false;
        self.current_node = None;
    }

    /// Draw the dialogue panel into the active `ui` context and process input.
    ///
    /// The draw list of `ui` receives the panel geometry, and `input` supplies
    /// the frame's pointer/keyboard events. Call [`Ui::begin_frame`] before
    /// drawing (as usual for `ui_immediate`) so the draw list starts empty.
    ///
    /// If the session has already ended, nothing is drawn and an ended frame is
    /// returned. All errors are reported before mutating the session; a failed
    /// session action leaves the panel and session unchanged.
    pub fn draw(
        &mut self,
        ui: &mut Ui,
        input: &crate::ui_core::UiInput,
        viewport: Rect,
        font: &Font,
        session: &mut DialogueSession,
    ) -> Result<DialogueUiFrame, DialogueUiError> {
        self.draw_to_draw_list(ui.draw_list_mut(), input, viewport, font, session)
    }

    /// Draw the dialogue panel directly into `list` using `input`.
    ///
    /// Equivalent to [`DialogueUi::draw`] without an immediate-mode [`Ui`]
    /// wrapper. The caller owns clearing/maintaining `list` between frames.
    pub fn draw_to_draw_list(
        &mut self,
        list: &mut UiDrawList,
        input: &crate::ui_core::UiInput,
        viewport: Rect,
        font: &Font,
        session: &mut DialogueSession,
    ) -> Result<DialogueUiFrame, DialogueUiError> {
        if session.view().is_none() {
            self.finish_session_state();
            return Ok(DialogueUiFrame::ended());
        }
        validate_viewport(viewport)?;
        let ppp = input.pixels_per_point();
        if !ppp.is_finite() || ppp <= 0.0 {
            return Err(DialogueUiError::Ui(UiError::InvalidRange {
                context: "pixels_per_point",
                value: ppp,
            }));
        }
        {
            let Some(view) = session.view() else {
                self.finish_session_state();
                return Ok(DialogueUiFrame::ended());
            };
            let needs_rebuild = match &self.cache {
                Some(cache) => !cache.matches_key(view, viewport, font, ppp, &self.config),
                None => true,
            };
            if needs_rebuild {
                self.rebuild_cache(view, viewport, font, ppp)?;
            }
        }
        if let Some(cache) = &self.cache {
            let node_id = cache.signature.node_id.as_str();
            if self.current_node.as_deref() != Some(node_id) {
                self.current_node = Some(cache.signature.node_id.clone());
            }
        }
        self.ensure_selection_visible();

        let (consumed, command) = {
            let Some(cache) = self.cache.as_ref() else {
                return Ok(DialogueUiFrame::ended());
            };
            process_input(
                input,
                &cache.signature,
                &cache.layout,
                &mut self.selected_choice,
                &mut self.choice_scroll,
                &mut self.pointer_press,
            )
        };
        self.ensure_selection_visible();
        if let Some(cache) = &self.cache {
            let pointer_pos = input.pointer(PointerId::MOUSE).map(|state| state.position);
            draw_cached(
                list,
                cache,
                self.selected_choice,
                self.choice_scroll,
                pointer_pos,
                ppp,
            )?;
        }
        self.apply_command(session, command, consumed)
    }

    fn rebuild_cache(
        &mut self,
        view: &DialogueView,
        viewport: Rect,
        font: &Font,
        ppp: f32,
    ) -> Result<(), DialogueUiError> {
        if view.choices.len() > MAX_DIALOGUE_CHOICES {
            return Err(DialogueUiError::TooManyChoices {
                count: view.choices.len(),
                limit: MAX_DIALOGUE_CHOICES,
            });
        }
        let previous_node_page = self
            .cache
            .as_ref()
            .map(|cache| (cache.signature.node_id.clone(), cache.signature.page_index));
        let cache = build_page_cache(&self.config, view, viewport, font, ppp)?;
        let node_or_page_changed = match &previous_node_page {
            Some((node, page)) => *node != view.node_id || *page != view.page_index,
            None => true,
        };
        let textures = collect_textures(&self.config, &cache)?;
        if node_or_page_changed {
            self.selected_choice = cache.signature.first_available_choice();
            self.choice_scroll = 0;
            self.pointer_press = None;
        } else {
            let available = self.selected_choice.is_some_and(|index| {
                cache
                    .signature
                    .choices
                    .get(index)
                    .is_some_and(|choice| choice.available)
            });
            if !available {
                self.selected_choice = cache.signature.first_available_choice();
            }
        }
        self.cache = Some(cache);
        self.textures = textures;
        self.layout_rebuilds = self.layout_rebuilds.saturating_add(1);
        self.current_node = Some(view.node_id.clone());
        Ok(())
    }

    fn ensure_selection_visible(&mut self) {
        let Some(cache) = &self.cache else {
            return;
        };
        ensure_selection_visible(
            self.selected_choice,
            &mut self.choice_scroll,
            cache.signature.choices.len(),
            cache.visible_choice_count,
        );
    }

    fn apply_command(
        &mut self,
        session: &mut DialogueSession,
        command: Option<UiCommand>,
        consumed: bool,
    ) -> Result<DialogueUiFrame, DialogueUiError> {
        match command {
            None => Ok(self.idle_frame(session, consumed)),
            Some(UiCommand::Cancel) => Ok(self.cancelled_frame(session)),
            Some(UiCommand::Advance) => {
                let step = session.advance_page().map_err(DialogueUiError::Dialogue)?;
                Ok(self.finish_action_frame(session, DialogueUiAction::Advance, step, consumed))
            }
            Some(UiCommand::Select(index)) => self.select_command(session, index, consumed),
        }
    }

    fn idle_frame(&mut self, session: &DialogueSession, consumed: bool) -> DialogueUiFrame {
        let finished = session.is_ended();
        if finished {
            self.finish_session_state();
        } else {
            self.open = true;
        }
        DialogueUiFrame {
            consumed_input: consumed,
            action: None,
            events: Vec::new(),
            finished,
            current_node: session.node_id().map(str::to_owned),
        }
    }

    fn cancelled_frame(&mut self, session: &DialogueSession) -> DialogueUiFrame {
        let current_node = session.node_id().map(str::to_owned);
        let finished = session.is_ended();
        self.finish_session_state();
        DialogueUiFrame {
            consumed_input: true,
            action: Some(DialogueUiAction::Cancelled),
            events: Vec::new(),
            finished,
            current_node,
        }
    }

    fn select_command(
        &mut self,
        session: &mut DialogueSession,
        index: usize,
        consumed: bool,
    ) -> Result<DialogueUiFrame, DialogueUiError> {
        let previous_selection = self.selected_choice;
        let previous_scroll = self.choice_scroll;
        self.selected_choice = Some(index);
        self.ensure_selection_visible();
        match session.select_choice(index) {
            Ok(step) => Ok(self.finish_action_frame(
                session,
                DialogueUiAction::Select(index),
                step,
                consumed,
            )),
            Err(error) => {
                self.selected_choice = previous_selection;
                self.choice_scroll = previous_scroll;
                Err(DialogueUiError::Dialogue(error))
            }
        }
    }

    fn finish_action_frame(
        &mut self,
        session: &DialogueSession,
        action: DialogueUiAction,
        step: crate::dialogue::DialogueStep,
        consumed: bool,
    ) -> DialogueUiFrame {
        let ended = matches!(step.outcome, DialogueOutcome::Ended { .. }) || session.is_ended();
        let current_node = session.node_id().map(str::to_owned);
        self.pointer_press = None;
        if ended {
            self.finish_session_state();
        } else {
            self.open = true;
            self.current_node.clone_from(&current_node);
        }
        DialogueUiFrame {
            consumed_input: consumed,
            action: Some(action),
            events: step.events,
            finished: ended,
            current_node,
        }
    }
}

fn collect_textures(
    config: &DialogueUiConfig,
    cache: &PageCache,
) -> Result<BTreeMap<u32, TextureAsset>, DialogueUiError> {
    let mut textures = BTreeMap::new();
    for (slot_index, shaped) in cache.slots.iter().enumerate() {
        if let Some(shaped) = shaped {
            if !shaped.quads.is_empty() {
                let atlas_id = slot_atlas_id(config, slot_index)?;
                textures.insert(atlas_id, shaped.atlas.texture.clone());
            }
        }
    }
    Ok(textures)
}

fn validate_viewport(viewport: Rect) -> Result<(), DialogueUiError> {
    let values = [
        viewport.min.x,
        viewport.min.y,
        viewport.max.x,
        viewport.max.y,
    ];
    if !values.iter().all(|value| value.is_finite()) {
        return Err(DialogueUiError::NonFinite { field: "viewport" });
    }
    if viewport.max.x <= viewport.min.x || viewport.max.y <= viewport.min.y {
        return Err(DialogueUiError::ZeroViewport);
    }
    Ok(())
}

fn slot_atlas_id(config: &DialogueUiConfig, slot: usize) -> Result<u32, DialogueUiError> {
    let slot_count = config.slot_count();
    if slot >= slot_count {
        return Err(DialogueUiError::InvalidConfig {
            field: "atlas_id_base",
            reason: "индекс текстового слота вне допустимого диапазона",
        });
    }
    let offset = u32::try_from(slot).map_err(|_| DialogueUiError::InvalidConfig {
        field: "atlas_id_base",
        reason: "индекс текстового слота превышает адресное пространство идентификаторов u32",
    })?;
    config
        .atlas_id_base
        .checked_add(offset)
        .ok_or(DialogueUiError::InvalidConfig {
            field: "atlas_id_base",
            reason: "диапазон идентификаторов атласов переполняет u32",
        })
}

fn ensure_selection_visible(
    selected: Option<usize>,
    scroll: &mut usize,
    choice_count: usize,
    visible_count: usize,
) {
    if visible_count == 0 || choice_count == 0 {
        *scroll = 0;
        return;
    }
    let max_scroll = choice_count.saturating_sub(visible_count);
    if *scroll > max_scroll {
        *scroll = max_scroll;
    }
    if let Some(selected) = selected {
        if selected < *scroll {
            *scroll = selected;
        } else if selected >= scroll.saturating_add(visible_count) {
            *scroll = selected.saturating_add(1).saturating_sub(visible_count);
        }
        if *scroll > max_scroll {
            *scroll = max_scroll;
        }
    }
}

fn move_selection(selected: &mut Option<usize>, choices: &[ChoiceSignature], forward: bool) {
    let count = choices.len();
    if count == 0 {
        *selected = None;
        return;
    }
    if choices.iter().all(|choice| !choice.available) {
        *selected = None;
        return;
    }
    let current = match *selected {
        Some(index) if index < count => index,
        Some(_) => {
            *selected = choices.iter().position(|choice| choice.available);
            return;
        }
        None => {
            *selected = choices.iter().position(|choice| choice.available);
            return;
        }
    };
    for step in 1..=count {
        let index = if forward {
            (current + step) % count
        } else {
            (current + count - (step % count)) % count
        };
        if choices[index].available {
            *selected = Some(index);
            return;
        }
    }
}

fn hit_choice(layout: &PanelLayout, scroll: usize, position: Vec2) -> Option<usize> {
    for (row, rect) in layout.choice_rows.iter().enumerate() {
        if rect.contains(position) {
            return Some(scroll + row);
        }
    }
    None
}

fn hit_target(layout: &PanelLayout, scroll: usize, position: Vec2) -> PressTarget {
    if let Some(index) = hit_choice(layout, scroll, position) {
        PressTarget::Choice(index)
    } else if layout.next_button.contains(position) {
        PressTarget::Next
    } else {
        PressTarget::Panel
    }
}

fn digit_choice_index(key: KeyCode) -> Option<usize> {
    match key {
        KeyCode::Digit1 => Some(0),
        KeyCode::Digit2 => Some(1),
        KeyCode::Digit3 => Some(2),
        KeyCode::Digit4 => Some(3),
        KeyCode::Digit5 => Some(4),
        KeyCode::Digit6 => Some(5),
        KeyCode::Digit7 => Some(6),
        KeyCode::Digit8 => Some(7),
        KeyCode::Digit9 => Some(8),
        _ => None,
    }
}

fn process_input(
    input: &crate::ui_core::UiInput,
    signature: &ViewSignature,
    layout: &PanelLayout,
    selected: &mut Option<usize>,
    scroll: &mut usize,
    press: &mut Option<PointerPress>,
) -> (bool, Option<UiCommand>) {
    use crate::ui_core::UiEvent;

    let mut consumed = false;
    let mut command: Option<UiCommand> = None;
    for event in input.events() {
        match event {
            UiEvent::KeyDown { key, .. } => {
                consumed = true;
                apply_key_down(*key, signature, layout, selected, scroll, &mut command);
            }
            UiEvent::KeyUp { .. } | UiEvent::Text { .. } => {
                consumed = true;
            }
            UiEvent::PointerDown {
                pointer,
                position,
                button: PointerButton::Primary,
                ..
            } => {
                if handle_primary_down(*pointer, *position, layout, scroll, press) {
                    consumed = true;
                }
            }
            UiEvent::PointerUp {
                pointer,
                position,
                button: PointerButton::Primary,
                ..
            } => {
                let (up_consumed, up_command) = handle_primary_up(
                    *pointer, *position, signature, layout, selected, scroll, press,
                );
                if up_consumed {
                    consumed = true;
                }
                if let Some(action) = up_command {
                    if command.is_none() {
                        command = Some(action);
                    }
                }
            }
            UiEvent::PointerDown { position, .. }
            | UiEvent::PointerUp { position, .. }
            | UiEvent::Wheel { position, .. } => {
                if layout.panel.contains(*position) {
                    consumed = true;
                }
            }
            UiEvent::PointerMoved { .. }
            | UiEvent::Frame { .. }
            | UiEvent::FocusGained
            | UiEvent::FocusLost
            | UiEvent::ViewportResized { .. } => {}
        }
    }
    (consumed, command)
}

fn apply_key_down(
    key: KeyCode,
    signature: &ViewSignature,
    layout: &PanelLayout,
    selected: &mut Option<usize>,
    scroll: &mut usize,
    command: &mut Option<UiCommand>,
) {
    let waiting = signature.has_visible_choices();
    let choice_count = signature.choices.len();
    let visible_count = layout.choice_rows.len();
    match key {
        KeyCode::Escape => {
            if command.is_none() {
                *command = Some(UiCommand::Cancel);
            }
        }
        KeyCode::Enter | KeyCode::Space => {
            if command.is_none() {
                if waiting {
                    if let Some(selected_index) = *selected {
                        if signature
                            .choices
                            .get(selected_index)
                            .is_some_and(|choice| choice.available)
                        {
                            *command = Some(UiCommand::Select(selected_index));
                        }
                    }
                } else {
                    *command = Some(UiCommand::Advance);
                }
            }
        }
        KeyCode::ArrowUp => {
            if waiting {
                move_selection(selected, &signature.choices, false);
                ensure_selection_visible(*selected, scroll, choice_count, visible_count);
            }
        }
        KeyCode::ArrowDown => {
            if waiting {
                move_selection(selected, &signature.choices, true);
                ensure_selection_visible(*selected, scroll, choice_count, visible_count);
            }
        }
        other => {
            if waiting && command.is_none() {
                if let Some(index) = digit_choice_index(other) {
                    if let Some(choice) = signature.choices.get(index) {
                        if choice.available {
                            *selected = Some(index);
                            ensure_selection_visible(
                                *selected,
                                scroll,
                                choice_count,
                                visible_count,
                            );
                            *command = Some(UiCommand::Select(index));
                        }
                    }
                }
            }
        }
    }
}

fn handle_primary_down(
    pointer: PointerId,
    position: Vec2,
    layout: &PanelLayout,
    scroll: &mut usize,
    press: &mut Option<PointerPress>,
) -> bool {
    if layout.panel.contains(position) {
        let target = hit_target(layout, *scroll, position);
        *press = Some(PointerPress { pointer, target });
        true
    } else {
        *press = None;
        false
    }
}

fn handle_primary_up(
    pointer: PointerId,
    position: Vec2,
    signature: &ViewSignature,
    layout: &PanelLayout,
    selected: &mut Option<usize>,
    scroll: &mut usize,
    press: &mut Option<PointerPress>,
) -> (bool, Option<UiCommand>) {
    let Some(active) = *press else {
        return (layout.panel.contains(position), None);
    };
    if active.pointer != pointer {
        return (false, None);
    }
    *press = None;
    let mut command = None;
    if layout.panel.contains(position) {
        let choice_count = signature.choices.len();
        let visible_count = layout.choice_rows.len();
        match active.target {
            PressTarget::Choice(index) => {
                if hit_choice(layout, *scroll, position) == Some(index)
                    && signature
                        .choices
                        .get(index)
                        .is_some_and(|choice| choice.available)
                {
                    *selected = Some(index);
                    ensure_selection_visible(*selected, scroll, choice_count, visible_count);
                    command = Some(UiCommand::Select(index));
                }
            }
            PressTarget::Next => {
                if layout.next_button.contains(position) && layout.next_enabled {
                    command = Some(UiCommand::Advance);
                }
            }
            PressTarget::Panel => {}
        }
    }
    (true, command)
}

// ---------------------------------------------------------------------------
// Cache building
// ---------------------------------------------------------------------------

fn make_rect(x: f32, y: f32, width: f32, height: f32) -> Result<Rect, DialogueUiError> {
    if ![x, y, width, height].iter().all(|value| value.is_finite()) {
        return Err(DialogueUiError::NonFinite {
            field: "layout rectangle",
        });
    }
    Rect::from_pos_size(Vec2::new(x, y), Vec2::new(width.max(0.0), height.max(0.0)))
        .map_err(DialogueUiError::Ui)
}

fn shape_line(
    font: &Font,
    text: &str,
    font_size: f32,
    ppp: f32,
) -> Result<Option<ShapedText>, DialogueUiError> {
    if text.is_empty() {
        return Ok(None);
    }
    let request = TextShapeRequest {
        text,
        font_size,
        max_width: None,
        dpi_scale: ppp,
        color: [255, 255, 255, 255],
        atlas_max_width: TEXT_ATLAS_MAX_WIDTH,
    };
    match shape_text(font, &request) {
        Ok(shaped) => Ok(Some(shaped)),
        Err(error) => Err(DialogueUiError::from(error)),
    }
}

fn shape_into_slot(
    slot: &mut Option<ShapedText>,
    font: &Font,
    text: &str,
    font_size: f32,
    ppp: f32,
) -> Result<(), DialogueUiError> {
    *slot = shape_line(font, text, font_size, ppp)?;
    Ok(())
}

struct PanelMetrics {
    panel_width: f32,
    max_panel_height: f32,
    pad_x: f32,
    pad_y: f32,
    panel_left: f32,
    portrait_width: f32,
    content_x: f32,
    content_right: f32,
    content_width: f32,
    my: f32,
}

fn compute_panel_metrics(
    config: &DialogueUiConfig,
    viewport: Rect,
) -> Result<PanelMetrics, DialogueUiError> {
    let mx = (config.safe_margin.min(viewport.width() * 0.25)).max(0.0);
    let my = (config.safe_margin.min(viewport.height() * 0.25)).max(0.0);
    let available_width = viewport.width() - 2.0 * mx;
    let panel_width = (viewport.width() * config.width_ratio).min(available_width);
    let max_panel_height = viewport.height() - 2.0 * my;
    if !panel_width.is_finite()
        || !max_panel_height.is_finite()
        || panel_width <= 0.0
        || max_panel_height <= 0.0
    {
        return Err(DialogueUiError::ZeroViewport);
    }
    let pad_x = config.padding.min(panel_width * 0.25).max(0.0);
    let pad_y = config.padding.min(max_panel_height * 0.2).max(0.0);
    let full_content_width = panel_width - 2.0 * pad_x;
    if !full_content_width.is_finite() || full_content_width <= 0.0 {
        return Err(DialogueUiError::ZeroViewport);
    }
    let (portrait_width, portrait_gap) = if config.show_portrait {
        let gap = config.portrait_gap.min(full_content_width * 0.1);
        let max_portrait =
            (full_content_width * 0.4).min((full_content_width - gap - 1.0).max(0.0));
        let width = config.portrait_size.min(max_portrait);
        if width > 0.0 {
            (width, gap)
        } else {
            (0.0, 0.0)
        }
    } else {
        (0.0, 0.0)
    };
    let content_width = full_content_width - portrait_width - portrait_gap;
    if !content_width.is_finite() || content_width <= 0.0 {
        return Err(DialogueUiError::ZeroViewport);
    }
    let panel_left = viewport.min.x + (viewport.width() - panel_width) * 0.5;
    let panel_right = panel_left + panel_width;
    Ok(PanelMetrics {
        panel_width,
        max_panel_height,
        pad_x,
        pad_y,
        panel_left,
        portrait_width,
        content_x: panel_left + pad_x + portrait_width + portrait_gap,
        content_right: panel_right - pad_x,
        content_width,
        my,
    })
}

struct PanelVertical {
    panel: Rect,
    portrait: Option<Rect>,
    speaker_rect: Rect,
    text_top: f32,
    body_line_height: f32,
    visible_choice_count: usize,
    choices_top: f32,
    choice_block_height: f32,
    next_enabled: bool,
}

fn visible_choice_rows(
    config: &DialogueUiConfig,
    view: &DialogueView,
    max_panel_height: f32,
    base_height: f32,
) -> usize {
    let choices_on_page = view.is_last_page && !view.choices.is_empty();
    let choice_count = view.choices.len();
    if !choices_on_page || choice_count == 0 {
        return 0;
    }
    let choices_available = max_panel_height - base_height - config.block_gap;
    let max_rows = config.max_visible_choices.min(choice_count);
    if choices_available < config.choice_height {
        return 0;
    }
    let step = ((choices_available - config.choice_height)
        / (config.choice_height + config.choice_gap))
        .floor();
    let fit_rows = if step.is_finite() && step >= 0.0 {
        (step as usize).saturating_add(1)
    } else {
        1
    };
    fit_rows.min(max_rows)
}

fn compute_panel_vertical(
    config: &DialogueUiConfig,
    view: &DialogueView,
    viewport: Rect,
    metrics: &PanelMetrics,
    line_count: usize,
) -> Result<PanelVertical, DialogueUiError> {
    let body_line_height = config.text_font_size * 1.2 + config.line_spacing;
    let text_height = line_count as f32 * body_line_height;
    let speaker_height = (config.speaker_font_size * 1.2)
        .min((metrics.max_panel_height * 0.5).max(1.0))
        .max(1.0);
    let footer_height = config
        .footer_height
        .max(config.hint_font_size * 1.2)
        .max(config.choice_font_size * 1.2)
        .min(metrics.max_panel_height)
        .max(0.0);
    let text_section_height = if line_count == 0 {
        0.0
    } else {
        config.block_gap + text_height
    };
    let base_height = 2.0 * metrics.pad_y
        + speaker_height
        + text_section_height
        + config.block_gap
        + footer_height;
    let visible_choice_count =
        visible_choice_rows(config, view, metrics.max_panel_height, base_height);
    let choice_block_height = if visible_choice_count > 0 {
        visible_choice_count as f32 * config.choice_height
            + (visible_choice_count.saturating_sub(1)) as f32 * config.choice_gap
    } else {
        0.0
    };
    let needed_height = base_height
        + if visible_choice_count > 0 {
            config.block_gap + choice_block_height
        } else {
            0.0
        };
    let minimum_panel_height = config.panel_height.min(metrics.max_panel_height);
    let panel_height = needed_height
        .max(minimum_panel_height)
        .min(metrics.max_panel_height)
        .max(0.0);
    let panel_top = match config.panel_anchor {
        PanelAnchor::Top => viewport.min.y + metrics.my,
        PanelAnchor::Center => {
            viewport.min.y + metrics.my + (metrics.max_panel_height - panel_height) * 0.5
        }
        PanelAnchor::Bottom => viewport.max.y - metrics.my - panel_height,
    };
    let panel = make_rect(
        metrics.panel_left,
        panel_top,
        metrics.panel_width,
        panel_height,
    )?;
    let portrait_side = metrics
        .portrait_width
        .min((panel_height - 2.0 * metrics.pad_y).max(0.0));
    let portrait = if portrait_side > 0.0 {
        Some(make_rect(
            metrics.panel_left + metrics.pad_x,
            panel_top + metrics.pad_y,
            portrait_side,
            portrait_side,
        )?)
    } else {
        None
    };
    let speaker_rect = make_rect(
        metrics.content_x,
        panel_top + metrics.pad_y,
        metrics.content_width,
        speaker_height,
    )?;
    let mut cursor_y = speaker_rect.bottom();
    let text_top = if line_count == 0 {
        cursor_y
    } else {
        cursor_y += config.block_gap;
        let top = cursor_y;
        cursor_y += text_height;
        top
    };
    let choices_top = if visible_choice_count > 0 {
        cursor_y + config.block_gap
    } else {
        cursor_y
    };
    Ok(PanelVertical {
        panel,
        portrait,
        speaker_rect,
        text_top,
        body_line_height,
        visible_choice_count,
        choices_top,
        choice_block_height,
        next_enabled: !view.is_last_page || view.choices.is_empty(),
    })
}

fn compute_choice_rows(
    config: &DialogueUiConfig,
    metrics: &PanelMetrics,
    vertical: &PanelVertical,
    choice_count: usize,
) -> Result<(Vec<Rect>, Option<Rect>), DialogueUiError> {
    let visible = vertical.visible_choice_count;
    let scrollable = choice_count > visible;
    let mut rows = Vec::with_capacity(visible);
    let mut choices_rect = None;
    if visible > 0 {
        for row in 0..visible {
            let y = vertical.choices_top + row as f32 * (config.choice_height + config.choice_gap);
            rows.push(make_rect(
                metrics.content_x,
                y,
                metrics.content_width,
                config.choice_height,
            )?);
        }
        choices_rect = Some(make_rect(
            metrics.content_x,
            vertical.choices_top,
            metrics.content_width,
            vertical.choice_block_height,
        )?);
    }
    let scrollbar_width = (metrics.content_width * 0.04).clamp(2.0, 6.0);
    let track = match choices_rect {
        Some(rect) if scrollable && visible > 0 => Some(make_rect(
            rect.right() - scrollbar_width,
            rect.top(),
            scrollbar_width,
            rect.height(),
        )?),
        _ => None,
    };
    Ok((rows, track))
}

fn compute_footer(
    config: &DialogueUiConfig,
    metrics: &PanelMetrics,
    panel: Rect,
) -> Result<(Rect, Rect), DialogueUiError> {
    let footer_height = config
        .footer_height
        .max(config.hint_font_size * 1.2)
        .max(config.choice_font_size * 1.2)
        .min(metrics.max_panel_height)
        .max(0.0);
    let footer_top = panel.bottom() - metrics.pad_y - footer_height;
    let next_width = config
        .next_button_width
        .min((metrics.content_width * 0.4).max(1.0))
        .max(1.0);
    let next_button = make_rect(
        metrics.content_right - next_width,
        footer_top,
        next_width,
        footer_height,
    )?;
    let hint_width = (next_button.left() - config.block_gap - metrics.content_x).max(0.0);
    let hint_rect = make_rect(metrics.content_x, footer_top, hint_width, footer_height)?;
    Ok((next_button, hint_rect))
}

fn wrap_single_line(
    font: &Font,
    text: &str,
    font_size: f32,
    max_width: f32,
) -> Result<String, DialogueUiError> {
    Ok(wrap_text(font, text, font_size, max_width.max(1.0), 1)?
        .lines
        .into_iter()
        .next()
        .unwrap_or_default())
}

struct TextContent {
    lines: Vec<String>,
    speaker_line: String,
    indicator_line: String,
    hint_line: String,
    next_label: String,
    portrait_text: String,
    choice_labels: Vec<String>,
}

fn build_speaker_lines(
    config: &DialogueUiConfig,
    view: &DialogueView,
    metrics: &PanelMetrics,
    font: &Font,
) -> Result<(String, String), DialogueUiError> {
    let indicator_text = format!(
        "{}/{}",
        view.page_index.saturating_add(1),
        view.page_count.max(1)
    );
    let indicator_max_width = (metrics.content_width * 0.4).max(1.0);
    let indicator_line = wrap_single_line(
        font,
        &indicator_text,
        config.hint_font_size,
        indicator_max_width,
    )?;
    let indicator_reserve = if indicator_line.is_empty() {
        0.0
    } else {
        measure_text_width(font, &indicator_line, config.hint_font_size).min(indicator_max_width)
            + config.block_gap
    };
    let speaker_max_width = (metrics.content_width - indicator_reserve).max(1.0);
    let speaker_line = wrap_single_line(
        font,
        &view.speaker,
        config.speaker_font_size,
        speaker_max_width,
    )?;
    Ok((speaker_line, indicator_line))
}

fn build_portrait_text(view: &DialogueView) -> String {
    let source = view
        .portrait
        .as_deref()
        .filter(|value| !value.is_empty())
        .unwrap_or(view.speaker.as_str());
    let initial = match source.chars().next() {
        Some(ch) => ch.to_uppercase().next().unwrap_or(ch),
        None => '?',
    };
    let mut text = String::with_capacity(initial.len_utf8());
    text.push(initial);
    text
}

fn build_choice_labels(
    config: &DialogueUiConfig,
    view: &DialogueView,
    metrics: &PanelMetrics,
    visible_choice_count: usize,
    font: &Font,
) -> Result<Vec<String>, DialogueUiError> {
    let scrollable = view.choices.len() > visible_choice_count;
    let scrollbar_width = (metrics.content_width * 0.04).clamp(2.0, 6.0);
    let scrollbar_reserve = if scrollable {
        scrollbar_width + 4.0
    } else {
        0.0
    };
    let choice_text_width =
        (metrics.content_width - 2.0 * config.choice_padding - scrollbar_reserve).max(1.0);
    let mut labels = Vec::with_capacity(view.choices.len());
    for (index, choice) in view.choices.iter().enumerate() {
        let full_label = format!("{}. {}", index + 1, choice.text);
        labels.push(wrap_single_line(
            font,
            &full_label,
            config.choice_font_size,
            choice_text_width,
        )?);
    }
    Ok(labels)
}

fn build_text_content(
    config: &DialogueUiConfig,
    view: &DialogueView,
    metrics: &PanelMetrics,
    vertical: &PanelVertical,
    footer: (Rect, Rect),
    lines: Vec<String>,
    font: &Font,
) -> Result<TextContent, DialogueUiError> {
    let (next_button, hint_rect) = footer;
    let (speaker_line, indicator_line) = build_speaker_lines(config, view, metrics, font)?;
    let hint_text = if view.is_last_page && !view.choices.is_empty() {
        config.strings.choice_hint
    } else {
        config.strings.advance_hint
    };
    let hint_line = if hint_rect.width() > 0.0 {
        wrap_single_line(font, hint_text, config.hint_font_size, hint_rect.width())?
    } else {
        String::new()
    };
    let next_label_width = (next_button.width() - 2.0 * config.choice_padding).max(1.0);
    let next_label = wrap_single_line(
        font,
        config.strings.next_button_label,
        config.choice_font_size,
        next_label_width,
    )?;
    let portrait_text = build_portrait_text(view);
    let choice_labels =
        build_choice_labels(config, view, metrics, vertical.visible_choice_count, font)?;
    Ok(TextContent {
        lines,
        speaker_line,
        indicator_line,
        hint_line,
        next_label,
        portrait_text,
        choice_labels,
    })
}

fn shape_all_slots(
    config: &DialogueUiConfig,
    font: &Font,
    ppp: f32,
    content: &TextContent,
    show_portrait: bool,
) -> Result<Vec<Option<ShapedText>>, DialogueUiError> {
    let slot_count = config.slot_count();
    let mut slots: Vec<Option<ShapedText>> = Vec::with_capacity(slot_count);
    slots.resize_with(slot_count, || None);
    shape_into_slot(
        &mut slots[SLOT_SPEAKER],
        font,
        &content.speaker_line,
        config.speaker_font_size,
        ppp,
    )?;
    shape_into_slot(
        &mut slots[SLOT_INDICATOR],
        font,
        &content.indicator_line,
        config.hint_font_size,
        ppp,
    )?;
    shape_into_slot(
        &mut slots[SLOT_HINT],
        font,
        &content.hint_line,
        config.hint_font_size,
        ppp,
    )?;
    if show_portrait {
        shape_into_slot(
            &mut slots[SLOT_PORTRAIT],
            font,
            &content.portrait_text,
            config.portrait_font_size,
            ppp,
        )?;
    }
    shape_into_slot(
        &mut slots[SLOT_NEXT],
        font,
        &content.next_label,
        config.choice_font_size,
        ppp,
    )?;
    for (line_index, line) in content.lines.iter().enumerate() {
        let slot_index = SLOT_TEXT_BASE + line_index;
        if slot_index < slot_count {
            shape_into_slot(
                &mut slots[slot_index],
                font,
                line,
                config.text_font_size,
                ppp,
            )?;
        }
    }
    let choice_slot_base = config.choice_slot_base();
    for (choice_index, label) in content.choice_labels.iter().enumerate() {
        let slot_index = choice_slot_base + choice_index;
        if slot_index < slot_count {
            shape_into_slot(
                &mut slots[slot_index],
                font,
                label,
                config.choice_font_size,
                ppp,
            )?;
        }
    }
    Ok(slots)
}

fn build_page_cache(
    config: &DialogueUiConfig,
    view: &DialogueView,
    viewport: Rect,
    font: &Font,
    ppp: f32,
) -> Result<PageCache, DialogueUiError> {
    let signature = ViewSignature::from_view(view);
    let page_char_count = view.text.chars().count();
    if page_char_count > config.max_text_chars {
        return Err(DialogueUiError::TextTooLong {
            chars: page_char_count,
            limit: config.max_text_chars,
        });
    }
    let metrics = compute_panel_metrics(config, viewport)?;
    let wrapped = wrap_text(
        font,
        &view.text,
        config.text_font_size,
        metrics.content_width,
        config.max_text_lines,
    )?;
    let lines = wrapped.lines;
    let vertical = compute_panel_vertical(config, view, viewport, &metrics, lines.len())?;
    let choice_count = view.choices.len();
    let (choice_rows, scrollbar_track) =
        compute_choice_rows(config, &metrics, &vertical, choice_count)?;
    let footer = compute_footer(config, &metrics, vertical.panel)?;
    let content = build_text_content(config, view, &metrics, &vertical, footer, lines, font)?;
    let slots = shape_all_slots(config, font, ppp, &content, vertical.portrait.is_some())?;
    let layout = PanelLayout {
        panel: vertical.panel,
        portrait: vertical.portrait,
        speaker_rect: vertical.speaker_rect,
        content_x: metrics.content_x,
        content_right: metrics.content_right,
        text_top: vertical.text_top,
        body_line_height: vertical.body_line_height,
        choice_rows,
        next_button: footer.0,
        next_enabled: vertical.next_enabled,
        hint_rect: footer.1,
        scrollbar_track,
    };
    Ok(PageCache {
        signature,
        viewport_bits: rect_bits(viewport),
        ppp_bits: ppp.to_bits(),
        font_addr: font as *const Font as usize,
        font_units: font.units_per_em(),
        font_glyphs: font.glyph_count(),
        config: *config,
        layout,
        lines: content.lines,
        choice_labels: content.choice_labels,
        slots,
        visible_choice_count: vertical.visible_choice_count,
        scrollable_choices: choice_count > vertical.visible_choice_count,
    })
}

// ---------------------------------------------------------------------------
// Drawing
// ---------------------------------------------------------------------------

fn draw_rect_logical(
    list: &mut UiDrawList,
    rect: Rect,
    color: Color,
    ppp: f32,
) -> Result<(), DialogueUiError> {
    list.rect_logical(rect, ppp, color, 0, UiShader::Rect)
        .map_err(DialogueUiError::Ui)
}

fn draw_outline_logical(
    list: &mut UiDrawList,
    rect: Rect,
    thickness: f32,
    color: Color,
    ppp: f32,
) -> Result<(), DialogueUiError> {
    if thickness <= 0.0 {
        return Ok(());
    }
    let physical = rect.to_physical(ppp).map_err(DialogueUiError::Ui)?;
    list.rect_outline(physical, thickness, color, 0, UiShader::Rect)
        .map_err(DialogueUiError::Ui)
}

fn draw_shaped_slot(
    list: &mut UiDrawList,
    cache: &PageCache,
    slot_index: usize,
    origin: Vec2,
    color: Color,
    ppp: f32,
) -> Result<(), DialogueUiError> {
    let Some(Some(shaped)) = cache.slots.get(slot_index) else {
        return Ok(());
    };
    if shaped.quads.is_empty() {
        return Ok(());
    }
    let atlas_id = slot_atlas_id(&cache.config, slot_index)?;
    match list.textures.get(atlas_id) {
        Some(existing) => {
            let data_matches = existing.data.is_empty()
                || existing.data.as_slice() == shaped.atlas.texture.rgba8.as_slice();
            if existing.format != TextureFormat::Rgba8
                || existing.width != shaped.atlas.width
                || existing.height != shaped.atlas.height
                || !data_matches
            {
                return Err(DialogueUiError::from(UiTextError::AtlasConflict {
                    atlas_id,
                }));
            }
        }
        None => {
            list.textures_mut()
                .request(
                    atlas_id,
                    shaped.atlas.width,
                    shaped.atlas.height,
                    TextureFormat::Rgba8,
                )
                .map_err(DialogueUiError::Ui)?;
        }
    }
    let atlas_width = shaped.atlas.width as f32;
    let atlas_height = shaped.atlas.height as f32;
    if atlas_width <= 0.0 || atlas_height <= 0.0 {
        return Err(DialogueUiError::from(UiTextError::InvalidGeometry));
    }
    for quad in &shaped.quads {
        let left = origin.x + quad.rect[0];
        let top = origin.y + quad.rect[1];
        let right = left + quad.rect[2];
        let bottom = top + quad.rect[3];
        let x0 = left * ppp;
        let y0 = top * ppp;
        let x1 = right * ppp;
        let y1 = bottom * ppp;
        if ![x0, y0, x1, y1].iter().all(|value| value.is_finite()) {
            return Err(DialogueUiError::from(UiTextError::InvalidGeometry));
        }
        let vertices = [
            UiVertex::new(
                Vec2::new(x0, y0),
                Vec2::new(quad.uv[0], quad.uv[1]),
                color,
                0,
            ),
            UiVertex::new(
                Vec2::new(x1, y0),
                Vec2::new(quad.uv[2], quad.uv[1]),
                color,
                0,
            ),
            UiVertex::new(
                Vec2::new(x1, y1),
                Vec2::new(quad.uv[2], quad.uv[3]),
                color,
                0,
            ),
            UiVertex::new(
                Vec2::new(x0, y1),
                Vec2::new(quad.uv[0], quad.uv[3]),
                color,
                0,
            ),
        ];
        list.push_quad(UiQuad::new(
            atlas_id,
            UiShader::Text,
            vertices,
            [0, 1, 2, 0, 2, 3],
        ))
        .map_err(DialogueUiError::Ui)?;
    }
    Ok(())
}

fn draw_centered_slot(
    list: &mut UiDrawList,
    cache: &PageCache,
    slot_index: usize,
    rect: Rect,
    color: Color,
    ppp: f32,
) -> Result<(), DialogueUiError> {
    let Some(Some(shaped)) = cache.slots.get(slot_index) else {
        return Ok(());
    };
    let origin = Vec2::new(
        rect.center().x - shaped.width * 0.5,
        rect.center().y - shaped.height * 0.5,
    );
    draw_shaped_slot(list, cache, slot_index, origin, color, ppp)
}

fn draw_cached(
    list: &mut UiDrawList,
    cache: &PageCache,
    selected: Option<usize>,
    scroll: usize,
    pointer_pos: Option<Vec2>,
    ppp: f32,
) -> Result<(), DialogueUiError> {
    let clip = ClipRect::from_logical(cache.layout.panel, ppp).map_err(DialogueUiError::Ui)?;
    list.push_clip(clip).map_err(DialogueUiError::Ui)?;
    let result = draw_cached_contents(list, cache, selected, scroll, pointer_pos, ppp);
    let _ = list.pop_clip();
    list.compact();
    result
}

fn draw_panel_chrome(
    list: &mut UiDrawList,
    cache: &PageCache,
    ppp: f32,
) -> Result<(), DialogueUiError> {
    let config = &cache.config;
    let layout = &cache.layout;
    draw_rect_logical(list, layout.panel, config.background, ppp)?;
    draw_outline_logical(
        list,
        layout.panel,
        config.border_thickness,
        config.border,
        ppp,
    )?;
    if let Some(portrait) = layout.portrait {
        draw_rect_logical(list, portrait, config.portrait_bg, ppp)?;
        draw_outline_logical(
            list,
            portrait,
            config.border_thickness,
            config.portrait_border,
            ppp,
        )?;
        draw_centered_slot(
            list,
            cache,
            SLOT_PORTRAIT,
            portrait,
            config.portrait_text,
            ppp,
        )?;
    }
    Ok(())
}

fn draw_speaker_and_body(
    list: &mut UiDrawList,
    cache: &PageCache,
    ppp: f32,
) -> Result<(), DialogueUiError> {
    let config = &cache.config;
    let layout = &cache.layout;
    if let Some(Some(shaped)) = cache.slots.get(SLOT_SPEAKER) {
        let origin = Vec2::new(
            layout.speaker_rect.left(),
            layout.speaker_rect.center().y - shaped.height * 0.5,
        );
        draw_shaped_slot(list, cache, SLOT_SPEAKER, origin, config.speaker, ppp)?;
    }
    if let Some(Some(shaped)) = cache.slots.get(SLOT_INDICATOR) {
        let origin = Vec2::new(
            layout.content_right - shaped.width,
            layout.speaker_rect.center().y - shaped.height * 0.5,
        );
        draw_shaped_slot(list, cache, SLOT_INDICATOR, origin, config.indicator, ppp)?;
    }
    for (line_index, _line) in cache.lines.iter().enumerate() {
        let slot_index = SLOT_TEXT_BASE + line_index;
        let origin = Vec2::new(
            layout.content_x,
            layout.text_top + line_index as f32 * layout.body_line_height,
        );
        draw_shaped_slot(list, cache, slot_index, origin, config.text, ppp)?;
    }
    Ok(())
}

fn draw_choice_row(
    list: &mut UiDrawList,
    cache: &PageCache,
    index: usize,
    rect: Rect,
    selected: Option<usize>,
    pointer_pos: Option<Vec2>,
    ppp: f32,
) -> Result<(), DialogueUiError> {
    let config = &cache.config;
    let Some(choice) = cache.signature.choices.get(index) else {
        return Ok(());
    };
    let available = choice.available;
    let is_selected = selected == Some(index);
    let hovered = available && pointer_pos.is_some_and(|point| rect.contains(point));
    let background = if is_selected {
        config.choice_selected_bg
    } else if hovered {
        config.choice_hover_bg
    } else if available {
        config.choice_bg
    } else {
        config.choice_disabled_bg
    };
    draw_rect_logical(list, rect, background, ppp)?;
    if is_selected {
        draw_outline_logical(
            list,
            rect,
            config.border_thickness,
            config.choice_selected_border,
            ppp,
        )?;
    }
    let slot_index = config.choice_slot_base() + index;
    if let Some(Some(shaped)) = cache.slots.get(slot_index) {
        let origin = Vec2::new(
            rect.left() + config.choice_padding,
            rect.center().y - shaped.height * 0.5,
        );
        let text_color = if !available {
            config.choice_disabled_text
        } else if is_selected {
            config.choice_selected_text
        } else {
            config.choice_text
        };
        draw_shaped_slot(list, cache, slot_index, origin, text_color, ppp)?;
    }
    Ok(())
}

fn draw_choice_rows(
    list: &mut UiDrawList,
    cache: &PageCache,
    selected: Option<usize>,
    scroll: usize,
    pointer_pos: Option<Vec2>,
    ppp: f32,
) -> Result<(), DialogueUiError> {
    for (row, rect) in cache.layout.choice_rows.iter().enumerate() {
        draw_choice_row(list, cache, scroll + row, *rect, selected, pointer_pos, ppp)?;
    }
    Ok(())
}

fn draw_choice_scrollbar(
    list: &mut UiDrawList,
    cache: &PageCache,
    scroll: usize,
    ppp: f32,
) -> Result<(), DialogueUiError> {
    let visible_rows = cache.layout.choice_rows.len();
    if !cache.scrollable_choices || visible_rows == 0 {
        return Ok(());
    }
    let Some(track) = cache.layout.scrollbar_track else {
        return Ok(());
    };
    let config = &cache.config;
    draw_rect_logical(list, track, config.scrollbar_track, ppp)?;
    let total = cache.signature.choices.len();
    if total <= visible_rows {
        return Ok(());
    }
    let thumb_height = (track.height() * visible_rows as f32 / total as f32)
        .max((track.height() * 0.2).min(track.height()))
        .max(1.0)
        .min(track.height());
    let max_scroll = total - visible_rows;
    let ratio = if max_scroll == 0 {
        0.0
    } else {
        (scroll.min(max_scroll) as f32) / (max_scroll as f32)
    };
    let thumb_y = track.top() + (track.height() - thumb_height) * ratio;
    let thumb = make_rect(track.left(), thumb_y, track.width(), thumb_height)?;
    draw_rect_logical(list, thumb, config.scrollbar_thumb, ppp)
}

fn draw_footer(
    list: &mut UiDrawList,
    cache: &PageCache,
    pointer_pos: Option<Vec2>,
    ppp: f32,
) -> Result<(), DialogueUiError> {
    let config = &cache.config;
    let layout = &cache.layout;
    let next_hovered = pointer_pos.is_some_and(|point| layout.next_button.contains(point));
    let next_bg = if !layout.next_enabled {
        config.next_disabled_bg
    } else if next_hovered {
        config.next_hover_bg
    } else {
        config.next_bg
    };
    draw_rect_logical(list, layout.next_button, next_bg, ppp)?;
    draw_outline_logical(
        list,
        layout.next_button,
        config.border_thickness,
        config.border,
        ppp,
    )?;
    let next_text_color = if layout.next_enabled {
        config.next_text
    } else {
        config.next_disabled_text
    };
    draw_centered_slot(
        list,
        cache,
        SLOT_NEXT,
        layout.next_button,
        next_text_color,
        ppp,
    )?;
    if let Some(Some(shaped)) = cache.slots.get(SLOT_HINT) {
        let origin = Vec2::new(
            layout.hint_rect.left(),
            layout.hint_rect.center().y - shaped.height * 0.5,
        );
        draw_shaped_slot(list, cache, SLOT_HINT, origin, config.hint, ppp)?;
    }
    Ok(())
}

fn draw_cached_contents(
    list: &mut UiDrawList,
    cache: &PageCache,
    selected: Option<usize>,
    scroll: usize,
    pointer_pos: Option<Vec2>,
    ppp: f32,
) -> Result<(), DialogueUiError> {
    draw_panel_chrome(list, cache, ppp)?;
    draw_speaker_and_body(list, cache, ppp)?;
    draw_choice_rows(list, cache, selected, scroll, pointer_pos, ppp)?;
    draw_choice_scrollbar(list, cache, scroll, ppp)?;
    draw_footer(list, cache, pointer_pos, ppp)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dialogue::{DialogueGraph, DialogueState};
    use crate::font::test_support;
    use crate::ui_core::{Modifiers, PointerButton, UiInput};
    use std::error::Error;

    const VIEWPORT_SIZE: Vec2 = Vec2 { x: 800.0, y: 600.0 };
    const CHOICE_NODES: &str = r#"
        {"id":"start","speaker":"AVA","portrait":"guardian","lines":["A V A"],"next":null,
         "choices":[
           {"text":"A","next":"after","condition":null,
            "effects":[
              {"type":"set_flag","name":"picked_first","value":true},
              {"type":"add_var","name":"counter","delta":1},
              {"type":"emit_event","name":"chosen.first"}
            ]},
           {"text":"V","next":null,
            "condition":{"type":"flag","name":"missing","value":true},
            "effects":[{"type":"emit_event","name":"chosen.disabled"}]},
           {"text":"A V","next":null,"condition":null,
            "effects":[
              {"type":"set_flag","name":"picked_last","value":true},
              {"type":"emit_event","name":"chosen.last"}
            ]}
         ],
         "on_enter":[
           {"type":"set_flag","name":"met","value":true},
           {"type":"emit_event","name":"start.enter"}
         ]},
        {"id":"after","speaker":"AVA","portrait":null,"lines":["A"],"next":null,
         "choices":[],"on_enter":[{"type":"emit_event","name":"after.enter"}]}
    "#;

    fn test_font() -> Font {
        Font::parse(test_support::build_font_with_kern(None)).unwrap()
    }

    fn second_font() -> Font {
        let kern = test_support::build_kern_format0(&[(1, 2, -100)]);
        Font::parse(test_support::build_font_with_kern(Some(&kern))).unwrap()
    }

    fn vp() -> Rect {
        Rect::new(Vec2::ZERO, VIEWPORT_SIZE).unwrap()
    }

    fn graph_from_nodes(nodes: &str) -> DialogueGraph {
        let json = format!(r#"{{"version":1,"start":"start","nodes":[{nodes}]}}"#);
        DialogueGraph::from_json(&json).unwrap()
    }

    fn session_from_nodes(nodes: &str) -> DialogueSession {
        let (session, _events) =
            DialogueSession::new(graph_from_nodes(nodes), DialogueState::new()).unwrap();
        session
    }

    fn choice_session() -> DialogueSession {
        session_from_nodes(CHOICE_NODES)
    }

    fn linear_nodes() -> &'static str {
        r#"
        {"id":"start","speaker":"AVA","portrait":null,"lines":["A V A","V A V"],
         "next":null,"choices":[],"on_enter":[{"type":"emit_event","name":"start.enter"}]},
        {"id":"after","speaker":"AVA","portrait":null,"lines":["A A"],
         "next":null,"choices":[],"on_enter":[]}
        "#
    }

    fn input_for(viewport: Vec2) -> UiInput {
        UiInput::new(viewport, 1.0).unwrap()
    }

    fn input() -> UiInput {
        input_for(VIEWPORT_SIZE)
    }

    fn key_input(key: KeyCode) -> UiInput {
        input().key_down(key, Modifiers::empty()).unwrap()
    }

    fn click_input(pos: Vec2) -> UiInput {
        input()
            .pointer_down(
                PointerId::MOUSE,
                pos,
                PointerButton::Primary,
                Modifiers::empty(),
            )
            .unwrap()
            .pointer_up(
                PointerId::MOUSE,
                pos,
                PointerButton::Primary,
                Modifiers::empty(),
            )
            .unwrap()
    }

    fn down_input(pos: Vec2) -> UiInput {
        input()
            .pointer_down(
                PointerId::MOUSE,
                pos,
                PointerButton::Primary,
                Modifiers::empty(),
            )
            .unwrap()
    }

    fn up_input(pos: Vec2) -> UiInput {
        input()
            .pointer_up(
                PointerId::MOUSE,
                pos,
                PointerButton::Primary,
                Modifiers::empty(),
            )
            .unwrap()
    }

    fn run_frame(
        panel: &mut DialogueUi,
        ui: &mut Ui,
        input: &UiInput,
        viewport: Rect,
        font: &Font,
        session: &mut DialogueSession,
    ) -> Result<DialogueUiFrame, DialogueUiError> {
        ui.begin_frame(input).unwrap();
        let result = panel.draw(ui, input, viewport, font, session);
        ui.end_frame().unwrap();
        result
    }

    fn list_has_color(list: &UiDrawList, color: Color) -> bool {
        list.batches
            .iter()
            .any(|batch| batch.vertices.iter().any(|vertex| vertex.color == color))
    }

    fn text_vertices(list: &UiDrawList) -> usize {
        list.batches
            .iter()
            .filter(|batch| batch.shader == UiShader::Text)
            .map(|batch| batch.vertices.len())
            .sum()
    }

    #[test]
    fn config_validation_finite_and_ranges() {
        let config = DialogueUiConfig::default();
        assert_eq!(config.validate(), Ok(()));
        assert!(DialogueUi::new(config).is_ok());
        assert!(DialogueUi::with_config(config).is_ok());

        let mut bad = config;
        bad.panel_height = f32::NAN;
        assert_eq!(
            bad.validate(),
            Err(DialogueUiError::NonFinite {
                field: "panel_height"
            })
        );
        bad = config;
        bad.width_ratio = f32::INFINITY;
        assert_eq!(
            bad.validate(),
            Err(DialogueUiError::NonFinite {
                field: "width_ratio"
            })
        );
        bad = config;
        bad.panel_height = 0.0;
        assert!(matches!(
            bad.validate(),
            Err(DialogueUiError::InvalidConfig {
                field: "panel_height",
                ..
            })
        ));
        bad = config;
        bad.width_ratio = 1.5;
        assert!(matches!(
            bad.validate(),
            Err(DialogueUiError::InvalidConfig {
                field: "width_ratio",
                ..
            })
        ));
        bad = config;
        bad.safe_margin = -1.0;
        assert!(matches!(
            bad.validate(),
            Err(DialogueUiError::InvalidConfig {
                field: "safe_margin",
                ..
            })
        ));
    }

    #[test]
    fn config_validation_limits_and_error_traits() {
        let config = DialogueUiConfig::default();
        let mut bad = config;
        bad.max_visible_choices = 0;
        assert!(matches!(
            bad.validate(),
            Err(DialogueUiError::InvalidConfig {
                field: "max_visible_choices",
                ..
            })
        ));
        bad = config;
        bad.max_visible_choices = MAX_DIALOGUE_CHOICES + 1;
        assert_eq!(
            bad.validate(),
            Err(DialogueUiError::TooManyChoices {
                count: MAX_DIALOGUE_CHOICES + 1,
                limit: MAX_DIALOGUE_CHOICES
            })
        );
        bad = config;
        bad.max_text_lines = 0;
        assert!(matches!(
            bad.validate(),
            Err(DialogueUiError::InvalidConfig {
                field: "max_text_lines",
                ..
            })
        ));
        bad = config;
        bad.max_text_chars = 0;
        assert!(matches!(
            bad.validate(),
            Err(DialogueUiError::InvalidConfig {
                field: "max_text_chars",
                ..
            })
        ));
        bad = config;
        bad.atlas_id_base = 0;
        assert!(matches!(
            bad.validate(),
            Err(DialogueUiError::InvalidConfig {
                field: "atlas_id_base",
                ..
            })
        ));
        bad = config;
        bad.atlas_id_base = u32::MAX;
        assert!(matches!(
            bad.validate(),
            Err(DialogueUiError::InvalidConfig {
                field: "atlas_id_base",
                ..
            })
        ));

        let invalid = DialogueUiError::InvalidConfig {
            field: "panel_height",
            reason: "должно быть больше нуля",
        };
        assert!(invalid.to_string().contains("panel_height"));
        assert!(invalid.to_string().contains("недопустимое"));
        assert!(invalid.to_string().contains("должно быть больше нуля"));
        assert!(invalid.source().is_none());

        let dialogue_error = DialogueUiError::Dialogue(DialogueError::DialogueEnded);
        assert!(dialogue_error
            .to_string()
            .contains("ошибка диалоговой сессии"));
        assert!(dialogue_error.source().is_some());
        assert_eq!(dialogue_error.clone(), dialogue_error);

        let ui_error = DialogueUiError::from(UiError::IdStackEmpty);
        assert!(ui_error.to_string().contains("ошибка отрисовки"));
        assert!(ui_error.source().is_some());
        assert_eq!(ui_error.clone(), ui_error);

        let text_error = DialogueUiError::from(UiTextError::Ui(UiError::IdStackEmpty));
        assert!(text_error
            .to_string()
            .contains("ошибка текста диалогового UI"));
        assert_eq!(text_error.clone(), text_error);
        let source = text_error.source().unwrap();
        assert!(source.source().is_some());
        let wrapped_text_error = DialogueTextError::from(UiTextError::InvalidSize);
        assert!(wrapped_text_error
            .to_string()
            .contains("ошибка текста диалога"));
        assert!(DialogueUiError::from(wrapped_text_error).source().is_some());
        let plain = DialogueUiError::TextTooLong {
            chars: 10,
            limit: 5,
        };
        assert!(plain.source().is_none());
        assert!(plain.to_string().contains("10"));
        assert!(plain.to_string().contains("символов"));
    }

    fn contains_cyrillic(text: &str) -> bool {
        text.chars()
            .any(|ch| matches!(ch, 'А'..='Я' | 'а'..='я' | 'Ё' | 'ё'))
    }

    #[test]
    fn russian_error_messages_cover_all_variants() {
        let cases: Vec<(DialogueUiError, &str)> = vec![
            (
                DialogueUiError::InvalidConfig {
                    field: "width_ratio",
                    reason: "должно быть в диапазоне (0, 1]",
                },
                "недопустимое",
            ),
            (DialogueUiError::NonFinite { field: "viewport" }, "конечным"),
            (DialogueUiError::ZeroViewport, "площади"),
            (
                DialogueUiError::TextTooLong { chars: 7, limit: 5 },
                "символов",
            ),
            (
                DialogueUiError::TooManyChoices {
                    count: 99,
                    limit: 9,
                },
                "вариантов",
            ),
            (
                DialogueUiError::Dialogue(DialogueError::DialogueEnded),
                "диалоговой сессии",
            ),
            (DialogueUiError::Ui(UiError::IdStackEmpty), "отрисовки"),
            (
                DialogueUiError::Text(DialogueTextError::from(UiTextError::InvalidSize)),
                "текста диалогового UI",
            ),
        ];
        for (error, needle) in cases {
            let message = error.to_string();
            assert!(message.contains(needle), "{message:?} missing {needle:?}");
            assert!(contains_cyrillic(&message), "{message:?} has no Cyrillic");
        }
    }

    fn build_content_for(
        view: &DialogueView,
        config: &DialogueUiConfig,
        font: &Font,
    ) -> TextContent {
        let viewport = Rect::new(Vec2::ZERO, Vec2::new(4000.0, 600.0)).unwrap();
        let metrics = compute_panel_metrics(config, viewport).unwrap();
        let wrapped = wrap_text(
            font,
            &view.text,
            config.text_font_size,
            metrics.content_width,
            config.max_text_lines,
        )
        .unwrap();
        let vertical =
            compute_panel_vertical(config, view, viewport, &metrics, wrapped.lines.len()).unwrap();
        let footer = compute_footer(config, &metrics, vertical.panel).unwrap();
        build_text_content(
            config,
            view,
            &metrics,
            &vertical,
            footer,
            wrapped.lines,
            font,
        )
        .unwrap()
    }

    #[test]
    fn default_ui_strings_are_russian_and_switched_by_locale() {
        let font = test_font();
        let default_config = DialogueUiConfig::default();
        assert_eq!(default_config.strings, DialogueStrings::RU);
        assert_eq!(default_config.strings, DialogueStrings::default());
        assert_eq!(default_config.strings.next_button_label, NEXT_BUTTON_LABEL);
        assert_eq!(default_config.strings.advance_hint, ADVANCE_HINT);
        assert_eq!(default_config.strings.choice_hint, CHOICE_HINT);
        assert!(contains_cyrillic(NEXT_BUTTON_LABEL));
        assert!(contains_cyrillic(ADVANCE_HINT));
        assert!(contains_cyrillic(CHOICE_HINT));

        let linear = session_from_nodes(linear_nodes());
        let linear_view = linear.view().unwrap();
        let ru_advance = build_content_for(linear_view, &default_config, &font);
        assert_eq!(ru_advance.next_label, NEXT_BUTTON_LABEL);
        assert_eq!(ru_advance.hint_line, ADVANCE_HINT);
        assert!(contains_cyrillic(&ru_advance.next_label));
        assert!(contains_cyrillic(&ru_advance.hint_line));

        let choices = choice_session();
        let choice_view = choices.view().unwrap();
        let ru_choice = build_content_for(choice_view, &default_config, &font);
        assert_eq!(ru_choice.next_label, NEXT_BUTTON_LABEL);
        assert_eq!(ru_choice.hint_line, CHOICE_HINT);
        assert!(contains_cyrillic(&ru_choice.hint_line));

        let en_config = DialogueUiConfig::for_locale(Locale::En);
        assert_eq!(en_config.strings, DialogueStrings::EN);
        let en_advance = build_content_for(linear_view, &en_config, &font);
        assert_eq!(en_advance.next_label, "Next");
        assert_eq!(en_advance.hint_line, DialogueStrings::EN.advance_hint);
        assert!(!contains_cyrillic(&en_advance.next_label));
        let en_choice = build_content_for(choice_view, &en_config, &font);
        assert_eq!(en_choice.next_label, "Next");
        assert_eq!(en_choice.hint_line, DialogueStrings::EN.choice_hint);
        assert!(!contains_cyrillic(&en_choice.hint_line));

        // for_locale changes only the strings; validation and other defaults hold.
        assert_eq!(en_config.validate(), Ok(()));
        assert_eq!(
            en_config.next_button_width,
            default_config.next_button_width
        );
    }

    #[test]
    fn switching_locale_rebuilds_cached_layout_and_preserves_state() {
        let font = test_font();
        let mut panel = DialogueUi::new(DialogueUiConfig::default()).unwrap();
        let mut ui = Ui::with_default_theme();
        let mut session = session_from_nodes(linear_nodes());
        run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        assert_eq!(panel.layout_rebuilds(), 1);
        let ru_list = ui.draw_list().clone();
        assert_eq!(panel.config().strings, DialogueStrings::RU);

        let en_config = DialogueUiConfig::for_locale(Locale::En);
        panel.set_config(en_config).unwrap();
        assert_eq!(panel.layout_rebuilds(), 1);
        assert_eq!(panel.config().strings, DialogueStrings::EN);

        run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        assert_eq!(panel.layout_rebuilds(), 2);

        // Setting the same locale again does not invalidate the cache.
        panel.set_config(en_config).unwrap();
        run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        assert_eq!(panel.layout_rebuilds(), 2);

        // Switching back to Russian rebuilds as well.
        panel
            .set_config(DialogueUiConfig::for_locale(Locale::Ru))
            .unwrap();
        run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        assert_eq!(panel.layout_rebuilds(), 3);
        assert_eq!(panel.config().strings, DialogueStrings::RU);
        assert_eq!(*ui.draw_list(), ru_list);
    }

    #[test]
    fn wrap_text_handles_words_long_words_unicode_empty_and_ellipsis() {
        let font = test_font();
        let empty = wrap_text(&font, "", 20.0, 100.0, 3).unwrap();
        assert!(empty.lines.is_empty());
        assert!(!empty.truncated);

        let words = wrap_text(&font, "AA VV", 100.0, 150.0, 4).unwrap();
        assert_eq!(words.lines, vec!["AA", "VV"]);
        assert!(!words.truncated);

        let long_word = wrap_text(&font, "AAAAAA", 100.0, 130.0, 4).unwrap();
        assert_eq!(long_word.lines, vec!["AA", "AA", "AA"]);

        let truncated = wrap_text(&font, "AAAAAA", 100.0, 130.0, 2).unwrap();
        assert_eq!(truncated.lines.len(), 2);
        assert!(truncated.truncated);
        assert!(truncated.lines[1].ends_with("...") || truncated.lines[1].ends_with('…'));

        let newline = wrap_text(&font, "AA\nVV", 100.0, 500.0, 4).unwrap();
        assert_eq!(newline.lines, vec!["AA", "VV"]);

        let unicode = wrap_text(&font, "Приветмир", 100.0, 160.0, 6).unwrap();
        assert_eq!(unicode.lines, vec!["При", "вет", "мир"]);
        assert!(unicode.lines.iter().all(|line| !line.is_empty()));

        let single_char = wrap_text(&font, "A", 100.0, 1.0, 1).unwrap();
        assert_eq!(single_char.lines, vec!["A"]);
    }

    #[test]
    fn wrap_text_rejects_invalid_arguments_and_too_long_text() {
        let font = test_font();
        assert_eq!(
            wrap_text(&font, "A", f32::NAN, 100.0, 1),
            Err(DialogueUiError::NonFinite { field: "font_size" })
        );
        assert_eq!(
            wrap_text(&font, "A", 20.0, f32::INFINITY, 1),
            Err(DialogueUiError::NonFinite { field: "max_width" })
        );
        assert!(matches!(
            wrap_text(&font, "A", 0.0, 100.0, 1),
            Err(DialogueUiError::InvalidConfig {
                field: "font_size",
                ..
            })
        ));
        assert!(matches!(
            wrap_text(&font, "A", 20.0, 0.0, 1),
            Err(DialogueUiError::InvalidConfig {
                field: "max_width",
                ..
            })
        ));
        assert!(matches!(
            wrap_text(&font, "A", 20.0, 100.0, 0),
            Err(DialogueUiError::InvalidConfig {
                field: "max_lines",
                ..
            })
        ));
        let too_long = "A".repeat(MAX_DIALOGUE_UI_TEXT_CHARS + 1);
        assert_eq!(
            wrap_text(&font, &too_long, 20.0, 100.0, 1),
            Err(DialogueUiError::TextTooLong {
                chars: MAX_DIALOGUE_UI_TEXT_CHARS + 1,
                limit: MAX_DIALOGUE_UI_TEXT_CHARS
            })
        );
    }

    #[test]
    fn linear_dialogue_advances_with_key_click_and_finishes() {
        let font = test_font();
        let mut panel = DialogueUi::new(DialogueUiConfig::default()).unwrap();
        let mut ui = Ui::with_default_theme();
        let mut session = session_from_nodes(linear_nodes());
        assert!(!session.state().flag("met"));

        let first = run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        assert!(!first.consumed_input);
        assert_eq!(first.action, None);
        assert!(first.events.is_empty());
        assert!(!first.finished);
        assert_eq!(first.current_node.as_deref(), Some("start"));
        assert_eq!(panel.layout_rebuilds(), 1);
        assert!(panel.is_open());
        assert_eq!(panel.current_node(), Some("start"));
        assert_eq!(panel.cached_lines(), &["A V A".to_owned()]);
        assert!(!ui.draw_list().is_empty());
        assert!(text_vertices(ui.draw_list()) > 0);
        ui.draw_list().validate().unwrap();

        let second = run_frame(
            &mut panel,
            &mut ui,
            &key_input(KeyCode::Enter),
            vp(),
            &font,
            &mut session,
        )
        .unwrap();
        assert!(second.consumed_input);
        assert_eq!(second.action, Some(DialogueUiAction::Advance));
        assert!(second.events.is_empty());
        assert!(!second.finished);
        assert_eq!(second.current_node.as_deref(), Some("start"));
        assert_eq!(session.view().unwrap().page_index, 1);

        let idle = run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        assert_eq!(idle.action, None);
        assert!(idle.events.is_empty());
        assert_eq!(panel.layout_rebuilds(), 2);
        assert_eq!(panel.cached_lines(), &["V A V".to_owned()]);

        let next_rect = panel.next_button_rect().unwrap();
        let clicked = run_frame(
            &mut panel,
            &mut ui,
            &click_input(next_rect.center()),
            vp(),
            &font,
            &mut session,
        )
        .unwrap();
        assert!(clicked.consumed_input);
        assert_eq!(clicked.action, Some(DialogueUiAction::Advance));
        assert!(clicked.finished);
        assert_eq!(clicked.current_node, None);
        assert!(session.is_ended());
        assert!(!panel.is_open());
        assert_eq!(panel.current_node(), None);

        let ended = run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        assert!(ended.finished);
        assert!(!ended.consumed_input);
        assert_eq!(ended.action, None);
        assert!(ended.current_node.is_none());
        assert!(ui.draw_list().is_empty());
        assert!(panel.panel_rect().is_none());
    }

    #[test]
    fn outside_clicks_are_not_consumed_and_background_clicks_are_consumed() {
        let font = test_font();
        let mut panel = DialogueUi::new(DialogueUiConfig::default()).unwrap();
        let mut ui = Ui::with_default_theme();
        let mut session = session_from_nodes(linear_nodes());
        run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        let panel_rect = panel.panel_rect().unwrap();

        let outside = run_frame(
            &mut panel,
            &mut ui,
            &click_input(Vec2::new(0.0, 0.0)),
            vp(),
            &font,
            &mut session,
        )
        .unwrap();
        assert!(!outside.consumed_input);
        assert_eq!(outside.action, None);
        assert_eq!(session.view().unwrap().page_index, 0);

        let background_point = Vec2::new(panel_rect.left() + 2.0, panel_rect.top() + 2.0);
        let background = run_frame(
            &mut panel,
            &mut ui,
            &click_input(background_point),
            vp(),
            &font,
            &mut session,
        )
        .unwrap();
        assert!(background.consumed_input);
        assert_eq!(background.action, None);
        assert_eq!(session.view().unwrap().page_index, 0);
    }

    #[test]
    fn choices_click_applies_effects_and_emits_events_once() {
        let font = test_font();
        let mut panel = DialogueUi::new(DialogueUiConfig::default()).unwrap();
        let mut ui = Ui::with_default_theme();
        let mut session = choice_session();
        assert!(session.state().flag("met"));

        let first = run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        assert!(!first.consumed_input);
        assert!(first.events.is_empty());
        assert_eq!(panel.selected_choice(), Some(0));
        assert_eq!(
            panel.cached_choice_labels(),
            &["1. A".to_owned(), "2. V".to_owned(), "3. A V".to_owned()]
        );
        let rect = panel.choice_rect(0).unwrap();
        assert!(panel.panel_rect().unwrap().contains(rect.center()));
        assert!(panel.next_button_rect().is_some());

        let selected = run_frame(
            &mut panel,
            &mut ui,
            &click_input(rect.center()),
            vp(),
            &font,
            &mut session,
        )
        .unwrap();
        assert!(selected.consumed_input);
        assert_eq!(selected.action, Some(DialogueUiAction::Select(0)));
        assert_eq!(
            selected.events,
            vec![
                DialogueEvent {
                    name: "chosen.first".to_owned()
                },
                DialogueEvent {
                    name: "after.enter".to_owned()
                }
            ]
        );
        assert!(!selected.finished);
        assert_eq!(selected.current_node.as_deref(), Some("after"));
        assert!(session.state().flag("picked_first"));
        assert_eq!(session.state().var("counter"), 1);
        assert_eq!(session.node_id(), Some("after"));

        let idle = run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        assert_eq!(idle.action, None);
        assert!(idle.events.is_empty());
        assert_eq!(session.state().var("counter"), 1);
        assert_eq!(panel.selected_choice(), None);
        assert_eq!(panel.layout_rebuilds(), 2);
        assert_eq!(panel.cached_lines(), &["A".to_owned()]);

        let finish = run_frame(
            &mut panel,
            &mut ui,
            &key_input(KeyCode::Space),
            vp(),
            &font,
            &mut session,
        )
        .unwrap();
        assert_eq!(finish.action, Some(DialogueUiAction::Advance));
        assert!(finish.finished);
        assert!(finish.events.is_empty());
        assert_eq!(finish.current_node, None);
    }

    #[test]
    fn unavailable_choices_ignore_click_and_digit_without_mutation() {
        let font = test_font();
        let mut panel = DialogueUi::new(DialogueUiConfig::default()).unwrap();
        let mut ui = Ui::with_default_theme();
        let mut session = choice_session();
        run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        let before = session.state().clone();
        let disabled_rect = panel.choice_rect(1).unwrap();

        let click = run_frame(
            &mut panel,
            &mut ui,
            &click_input(disabled_rect.center()),
            vp(),
            &font,
            &mut session,
        )
        .unwrap();
        assert!(click.consumed_input);
        assert_eq!(click.action, None);
        assert!(click.events.is_empty());
        assert_eq!(session.state(), &before);
        assert_eq!(session.node_id(), Some("start"));
        assert_eq!(panel.selected_choice(), Some(0));

        let digit = run_frame(
            &mut panel,
            &mut ui,
            &key_input(KeyCode::Digit2),
            vp(),
            &font,
            &mut session,
        )
        .unwrap();
        assert!(digit.consumed_input);
        assert_eq!(digit.action, None);
        assert!(digit.events.is_empty());
        assert_eq!(session.state(), &before);
        assert_eq!(panel.selected_choice(), Some(0));

        let missing_digit = run_frame(
            &mut panel,
            &mut ui,
            &key_input(KeyCode::Digit9),
            vp(),
            &font,
            &mut session,
        )
        .unwrap();
        assert!(missing_digit.consumed_input);
        assert_eq!(missing_digit.action, None);
        assert_eq!(session.state(), &before);

        let digit_one = run_frame(
            &mut panel,
            &mut ui,
            &key_input(KeyCode::Digit1),
            vp(),
            &font,
            &mut session,
        )
        .unwrap();
        assert_eq!(digit_one.action, Some(DialogueUiAction::Select(0)));
        assert_eq!(
            digit_one.events,
            vec![
                DialogueEvent {
                    name: "chosen.first".to_owned()
                },
                DialogueEvent {
                    name: "after.enter".to_owned()
                }
            ]
        );
        assert!(session.state().flag("picked_first"));
    }

    #[test]
    fn arrows_skip_disabled_choices_wrap_and_confirm_with_enter_or_digit() {
        let font = test_font();
        let mut panel = DialogueUi::new(DialogueUiConfig::default()).unwrap();
        let mut ui = Ui::with_default_theme();
        let mut session = choice_session();
        run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        assert_eq!(panel.selected_choice(), Some(0));

        let down = run_frame(
            &mut panel,
            &mut ui,
            &key_input(KeyCode::ArrowDown),
            vp(),
            &font,
            &mut session,
        )
        .unwrap();
        assert!(down.consumed_input);
        assert_eq!(down.action, None);
        assert_eq!(panel.selected_choice(), Some(2));

        let down_wrap = run_frame(
            &mut panel,
            &mut ui,
            &key_input(KeyCode::ArrowDown),
            vp(),
            &font,
            &mut session,
        )
        .unwrap();
        assert_eq!(down_wrap.action, None);
        assert_eq!(panel.selected_choice(), Some(0));

        let up_wrap = run_frame(
            &mut panel,
            &mut ui,
            &key_input(KeyCode::ArrowUp),
            vp(),
            &font,
            &mut session,
        )
        .unwrap();
        assert_eq!(up_wrap.action, None);
        assert_eq!(panel.selected_choice(), Some(2));

        let confirm = run_frame(
            &mut panel,
            &mut ui,
            &key_input(KeyCode::Enter),
            vp(),
            &font,
            &mut session,
        )
        .unwrap();
        assert_eq!(confirm.action, Some(DialogueUiAction::Select(2)));
        assert_eq!(
            confirm.events,
            vec![DialogueEvent {
                name: "chosen.last".to_owned()
            }]
        );
        assert!(confirm.finished);
        assert!(session.state().flag("picked_last"));

        // ArrowDown followed by Enter in the same frame selects the moved entry.
        let mut panel = DialogueUi::new(DialogueUiConfig::default()).unwrap();
        let mut session = choice_session();
        run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        let combined = input()
            .key_down(KeyCode::ArrowDown, Modifiers::empty())
            .unwrap()
            .key_down(KeyCode::Enter, Modifiers::empty())
            .unwrap();
        let frame = run_frame(&mut panel, &mut ui, &combined, vp(), &font, &mut session).unwrap();
        assert_eq!(frame.action, Some(DialogueUiAction::Select(2)));
        assert!(frame.finished);

        // Digit 3 picks the third declared choice directly.
        let mut panel = DialogueUi::new(DialogueUiConfig::default()).unwrap();
        let mut session = choice_session();
        run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        let digit = run_frame(
            &mut panel,
            &mut ui,
            &key_input(KeyCode::Digit3),
            vp(),
            &font,
            &mut session,
        )
        .unwrap();
        assert_eq!(digit.action, Some(DialogueUiAction::Select(2)));
        assert!(session.state().flag("picked_last"));
    }

    #[test]
    fn escape_cancels_without_mutating_session() {
        let font = test_font();
        let mut panel = DialogueUi::new(DialogueUiConfig::default()).unwrap();
        let mut ui = Ui::with_default_theme();
        let mut session = choice_session();
        run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        let state_before = session.state().clone();
        let node_before = session.node_id().map(str::to_owned);
        let view_before = session.view().cloned();
        let rebuilds_before = panel.layout_rebuilds();

        let cancelled = run_frame(
            &mut panel,
            &mut ui,
            &key_input(KeyCode::Escape),
            vp(),
            &font,
            &mut session,
        )
        .unwrap();
        assert!(cancelled.is_cancelled());
        assert_eq!(cancelled.action, Some(DialogueUiAction::Cancelled));
        assert!(cancelled.consumed_input);
        assert!(cancelled.events.is_empty());
        assert!(!cancelled.finished);
        assert_eq!(cancelled.current_node, node_before);
        assert_eq!(session.state(), &state_before);
        assert_eq!(session.node_id().map(str::to_owned), node_before);
        assert_eq!(session.view(), view_before.as_ref());
        assert!(!panel.is_open());
        assert_eq!(panel.current_node(), None);

        let reopened = run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        assert!(!reopened.consumed_input);
        assert!(reopened.events.is_empty());
        assert!(panel.is_open());
        assert_eq!(panel.current_node(), Some("start"));
        // Cancel resets the UI cache, so reopening rebuilds layout once.
        assert_eq!(panel.layout_rebuilds(), rebuilds_before + 1);
    }

    #[test]
    fn repeated_draw_is_cached_and_deterministic() {
        let font = test_font();
        let mut panel = DialogueUi::new(DialogueUiConfig::default()).unwrap();
        let mut ui = Ui::with_default_theme();
        let mut session = choice_session();

        let first = run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        let first_list = ui.draw_list().clone();
        let second = run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        assert_eq!(first, second);
        assert_eq!(first_list, *ui.draw_list());
        assert_eq!(panel.layout_rebuilds(), 1);
        assert!(panel.atlases().len() >= 2);

        // Action once, then idle frames must not repeat events or effects.
        let rect = panel.choice_rect(0).unwrap();
        let selected = run_frame(
            &mut panel,
            &mut ui,
            &click_input(rect.center()),
            vp(),
            &font,
            &mut session,
        )
        .unwrap();
        assert_eq!(selected.events.len(), 2);
        assert_eq!(session.state().var("counter"), 1);
        let idle_a = run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        let idle_b = run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        assert!(idle_a.events.is_empty());
        assert!(idle_b.events.is_empty());
        assert_eq!(session.state().var("counter"), 1);
        assert_eq!(panel.layout_rebuilds(), 2);
    }

    #[test]
    fn layout_rebuilds_only_on_page_viewport_font_or_config_change() {
        let font = test_font();
        let font2 = second_font();
        let mut panel = DialogueUi::new(DialogueUiConfig::default()).unwrap();
        let mut ui = Ui::with_default_theme();
        let mut session = session_from_nodes(linear_nodes());
        let vp1 = vp();
        let vp2 = Rect::new(Vec2::ZERO, Vec2::new(1280.0, 720.0)).unwrap();
        let input1 = input();
        let input2 = input_for(Vec2::new(1280.0, 720.0));

        run_frame(&mut panel, &mut ui, &input1, vp1, &font, &mut session).unwrap();
        assert_eq!(panel.layout_rebuilds(), 1);
        run_frame(&mut panel, &mut ui, &input1, vp1, &font, &mut session).unwrap();
        assert_eq!(panel.layout_rebuilds(), 1);
        run_frame(&mut panel, &mut ui, &input2, vp2, &font, &mut session).unwrap();
        assert_eq!(panel.layout_rebuilds(), 2);
        run_frame(&mut panel, &mut ui, &input1, vp1, &font, &mut session).unwrap();
        assert_eq!(panel.layout_rebuilds(), 3);

        let config = DialogueUiConfig {
            panel_height: 260.0,
            ..DialogueUiConfig::default()
        };
        panel.set_config(config).unwrap();
        let invalid_before = *panel.config();
        assert!(panel
            .set_config(DialogueUiConfig {
                panel_height: f32::NAN,
                ..config
            })
            .is_err());
        assert_eq!(*panel.config(), invalid_before);
        run_frame(&mut panel, &mut ui, &input1, vp1, &font, &mut session).unwrap();
        assert_eq!(panel.layout_rebuilds(), 4);
        run_frame(&mut panel, &mut ui, &input1, vp1, &font, &mut session).unwrap();
        assert_eq!(panel.layout_rebuilds(), 4);

        let advanced = run_frame(
            &mut panel,
            &mut ui,
            &key_input(KeyCode::Enter),
            vp1,
            &font,
            &mut session,
        )
        .unwrap();
        assert_eq!(advanced.action, Some(DialogueUiAction::Advance));
        run_frame(&mut panel, &mut ui, &input1, vp1, &font, &mut session).unwrap();
        assert_eq!(panel.layout_rebuilds(), 5);

        run_frame(&mut panel, &mut ui, &input1, vp1, &font2, &mut session).unwrap();
        assert_eq!(panel.layout_rebuilds(), 6);
        run_frame(&mut panel, &mut ui, &input1, vp1, &font2, &mut session).unwrap();
        assert_eq!(panel.layout_rebuilds(), 6);
    }

    #[test]
    fn draw_list_contains_panel_geometry_text_atlases_and_styles() {
        let font = test_font();
        let config = DialogueUiConfig::default();
        let mut panel = DialogueUi::new(config).unwrap();
        let mut ui = Ui::with_default_theme();
        let mut session = choice_session();
        run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        let list = ui.draw_list();
        list.validate().unwrap();

        let panel_rect = panel.panel_rect().unwrap();
        assert!(panel_rect.min.x >= 0.0 && panel_rect.max.x <= VIEWPORT_SIZE.x);
        assert!(panel_rect.min.y >= 0.0 && panel_rect.max.y <= VIEWPORT_SIZE.y);
        assert!(list
            .batches
            .iter()
            .flat_map(|batch| batch.vertices.iter())
            .any(|vertex| vertex.pos == panel_rect.min));
        assert!(list_has_color(list, config.background));
        assert!(list_has_color(list, config.border));
        assert!(list_has_color(list, config.choice_selected_bg));
        assert!(list_has_color(list, config.choice_selected_border));
        assert!(list_has_color(list, config.choice_disabled_bg));
        assert!(list_has_color(list, config.next_disabled_bg));
        assert!(list_has_color(list, config.portrait_bg));

        let speaker_atlas = DIALOGUE_ATLAS_ID_BASE;
        let body_atlas = DIALOGUE_ATLAS_ID_BASE + SLOT_TEXT_BASE as u32;
        assert!(list.textures.contains(speaker_atlas));
        assert!(list.textures.contains(body_atlas));
        assert!(panel.atlases().contains_key(&speaker_atlas));
        assert!(panel.atlases().contains_key(&body_atlas));
        let speaker_request = list.textures.get(speaker_atlas).unwrap();
        assert_eq!(speaker_request.format, TextureFormat::Rgba8);
        assert!(speaker_request.width > 0 && speaker_request.height > 0);
        assert!(text_vertices(list) > 0);
        assert_eq!(list.total_indices() % 6, 0);

        for row in 0..panel.visible_choice_count() {
            let rect = panel.choice_rect(row).unwrap();
            assert!(panel_rect.contains_rect(rect));
            assert!(rect.width() > 0.0 && rect.height() > 0.0);
        }
        let next_rect = panel.next_button_rect().unwrap();
        assert!(panel_rect.contains_rect(next_rect));
    }

    #[test]
    fn viewport_sizes_and_invalid_viewports_are_handled() {
        let font = test_font();
        let sizes = [
            Vec2::new(1280.0, 720.0),
            Vec2::new(800.0, 600.0),
            Vec2::new(320.0, 240.0),
            Vec2::new(100.0, 80.0),
        ];
        for size in sizes {
            let viewport = Rect::new(Vec2::ZERO, size).unwrap();
            let mut panel = DialogueUi::new(DialogueUiConfig::default()).unwrap();
            let mut ui = Ui::with_default_theme();
            let mut session = choice_session();
            let frame = run_frame(
                &mut panel,
                &mut ui,
                &input_for(size),
                viewport,
                &font,
                &mut session,
            )
            .unwrap();
            assert!(!frame.consumed_input);
            let panel_rect = panel.panel_rect().unwrap();
            assert!(panel_rect.min.x >= viewport.min.x - 0.001);
            assert!(panel_rect.max.x <= viewport.max.x + 0.001);
            assert!(panel_rect.min.y >= viewport.min.y - 0.001);
            assert!(panel_rect.max.y <= viewport.max.y + 0.001);
            ui.draw_list().validate().unwrap();
        }

        let mut panel = DialogueUi::new(DialogueUiConfig::default()).unwrap();
        let mut ui = Ui::with_default_theme();
        let mut session = session_from_nodes(linear_nodes());
        let zero = Rect {
            min: Vec2::ZERO,
            max: Vec2::new(0.0, 600.0),
        };
        assert_eq!(
            run_frame(&mut panel, &mut ui, &input(), zero, &font, &mut session),
            Err(DialogueUiError::ZeroViewport)
        );
        let nan = Rect {
            min: Vec2::new(f32::NAN, 0.0),
            max: Vec2::new(100.0, 100.0),
        };
        assert_eq!(
            run_frame(&mut panel, &mut ui, &input(), nan, &font, &mut session),
            Err(DialogueUiError::NonFinite { field: "viewport" })
        );
        assert_eq!(panel.layout_rebuilds(), 0);
        assert!(session.view().is_some());
    }

    #[test]
    fn many_choices_scroll_and_keep_selection_visible() {
        let mut choices = Vec::new();
        for index in 0..10 {
            choices.push(format!(
                r#"{{"text":"A V","next":"after","condition":null,"effects":[{{"type":"emit_event","name":"pick.{index}"}}]}}"#
            ));
        }
        let nodes = format!(
            r#"
            {{"id":"start","speaker":"AVA","portrait":null,"lines":["A"],"next":null,
              "choices":[{}],"on_enter":[]}},
            {{"id":"after","speaker":"AVA","portrait":null,"lines":["A"],
              "next":null,"choices":[],"on_enter":[{{"type":"emit_event","name":"after.enter"}}]}}
            "#,
            choices.join(",")
        );
        let font = test_font();
        let config = DialogueUiConfig {
            max_visible_choices: 3,
            ..DialogueUiConfig::default()
        };
        let mut panel = DialogueUi::new(config).unwrap();
        let mut ui = Ui::with_default_theme();
        let mut session = session_from_nodes(&nodes);
        run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        assert_eq!(panel.visible_choice_count(), 3);
        assert!(panel.choice_rect(0).is_some());
        assert!(panel.choice_rect(2).is_some());
        assert!(panel.choice_rect(3).is_none());
        let first_list = ui.draw_list().clone();
        assert!(list_has_color(ui.draw_list(), config.scrollbar_track));
        assert!(list_has_color(ui.draw_list(), config.scrollbar_thumb));

        for _ in 0..3 {
            let moved = run_frame(
                &mut panel,
                &mut ui,
                &key_input(KeyCode::ArrowDown),
                vp(),
                &font,
                &mut session,
            )
            .unwrap();
            assert_eq!(moved.action, None);
            assert!(moved.consumed_input);
        }
        assert_eq!(panel.selected_choice(), Some(3));
        assert!(panel.choice_rect(0).is_none());
        assert!(panel.choice_rect(1).is_some());
        assert!(panel.choice_rect(3).is_some());
        assert_ne!(*ui.draw_list(), first_list);
        assert_eq!(panel.layout_rebuilds(), 1);

        let chosen = run_frame(
            &mut panel,
            &mut ui,
            &key_input(KeyCode::Digit9),
            vp(),
            &font,
            &mut session,
        )
        .unwrap();
        assert_eq!(chosen.action, Some(DialogueUiAction::Select(8)));
        assert_eq!(
            chosen.events,
            vec![
                DialogueEvent {
                    name: "pick.8".to_owned()
                },
                DialogueEvent {
                    name: "after.enter".to_owned()
                }
            ]
        );
        assert!(!chosen.finished);
        assert_eq!(panel.selected_choice(), Some(8));
        assert!(panel.choice_rect(8).is_some());
        assert!(panel.choice_rect(0).is_none());
    }

    #[test]
    fn text_too_long_is_reported_without_mutating_session_or_cache() {
        let font = test_font();
        let nodes = r#"
            {"id":"start","speaker":"AVA","lines":["A V A V A V"],"next":null,"choices":[],"on_enter":[]}
        "#;
        let config = DialogueUiConfig {
            max_text_chars: 5,
            ..DialogueUiConfig::default()
        };
        let mut panel = DialogueUi::new(config).unwrap();
        let mut ui = Ui::with_default_theme();
        let mut session = session_from_nodes(nodes);
        let view_before = session.view().cloned();
        let error = run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session)
            .expect_err("text must exceed the configured limit");
        assert_eq!(
            error,
            DialogueUiError::TextTooLong {
                chars: 11,
                limit: 5
            }
        );
        assert_eq!(panel.layout_rebuilds(), 0);
        assert!(panel.panel_rect().is_none());
        assert!(panel.atlases().is_empty());
        assert!(!panel.is_open());
        assert_eq!(session.view(), view_before.as_ref());

        panel.set_config(DialogueUiConfig::default()).unwrap();
        let ok = run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        assert!(!ok.finished);
        assert_eq!(panel.layout_rebuilds(), 1);
    }

    #[test]
    fn long_page_text_truncates_with_ellipsis_and_missing_glyphs_do_not_panic() {
        let font = test_font();
        let long_line = "A V ".repeat(150);
        let nodes = format!(
            r#"
            {{"id":"start","speaker":"AVA","lines":["{}"],"next":null,"choices":[],"on_enter":[]}},
            {{"id":"cyr","speaker":"Страж","lines":["Привет мир"],"next":null,"choices":[],"on_enter":[]}}
            "#,
            long_line.trim()
        );
        let config = DialogueUiConfig {
            max_text_lines: 2,
            ..DialogueUiConfig::default()
        };
        let mut panel = DialogueUi::new(config).unwrap();
        let mut ui = Ui::with_default_theme();
        let mut session = session_from_nodes(&nodes);
        run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        let lines = panel.cached_lines();
        assert_eq!(lines.len(), 2);
        assert!(lines[1].ends_with("...") || lines[1].ends_with('…'));
        ui.draw_list().validate().unwrap();

        // Cyrillic text rendered with the synthetic ASCII-only font has no glyphs,
        // but layout still works and no panic occurs.
        let mut cyr_session = session_from_nodes(
            r#"{"id":"start","speaker":"Страж","lines":["Привет мир"],"next":null,"choices":[],"on_enter":[]}"#,
        );
        let mut cyr_panel = DialogueUi::new(DialogueUiConfig::default()).unwrap();
        let frame = run_frame(
            &mut cyr_panel,
            &mut ui,
            &input(),
            vp(),
            &font,
            &mut cyr_session,
        )
        .unwrap();
        assert!(!frame.finished);
        assert!(!cyr_panel.cached_lines().is_empty());
        ui.draw_list().validate().unwrap();
    }

    #[test]
    fn pointer_press_release_and_hover_semantics() {
        let font = test_font();
        let config = DialogueUiConfig::default();
        let mut panel = DialogueUi::new(config).unwrap();
        let mut ui = Ui::with_default_theme();
        let mut session = choice_session();
        run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        let rect = panel.choice_rect(0).unwrap();
        let third = panel.choice_rect(2).unwrap();

        let hover = input()
            .pointer_moved(PointerId::MOUSE, third.center())
            .unwrap();
        run_frame(&mut panel, &mut ui, &hover, vp(), &font, &mut session).unwrap();
        assert!(list_has_color(ui.draw_list(), config.choice_hover_bg));

        let pressed = run_frame(
            &mut panel,
            &mut ui,
            &down_input(rect.center()),
            vp(),
            &font,
            &mut session,
        )
        .unwrap();
        assert!(pressed.consumed_input);
        assert_eq!(pressed.action, None);
        assert_eq!(session.node_id(), Some("start"));
        let released = run_frame(
            &mut panel,
            &mut ui,
            &up_input(rect.center()),
            vp(),
            &font,
            &mut session,
        )
        .unwrap();
        assert!(released.consumed_input);
        assert_eq!(released.action, Some(DialogueUiAction::Select(0)));
        assert_eq!(session.node_id(), Some("after"));

        // Release outside the target cancels the click.
        let mut panel = DialogueUi::new(config).unwrap();
        let mut session = choice_session();
        run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        let rect = panel.choice_rect(0).unwrap();
        let pressed = run_frame(
            &mut panel,
            &mut ui,
            &down_input(rect.center()),
            vp(),
            &font,
            &mut session,
        )
        .unwrap();
        assert!(pressed.consumed_input);
        let released = run_frame(
            &mut panel,
            &mut ui,
            &up_input(Vec2::new(1.0, 1.0)),
            vp(),
            &font,
            &mut session,
        )
        .unwrap();
        assert!(released.consumed_input);
        assert_eq!(released.action, None);
        assert_eq!(session.node_id(), Some("start"));

        // A stray release inside the panel is consumed but does not click.
        let stray = run_frame(
            &mut panel,
            &mut ui,
            &up_input(rect.center()),
            vp(),
            &font,
            &mut session,
        )
        .unwrap();
        assert!(stray.consumed_input);
        assert_eq!(stray.action, None);
        assert_eq!(session.node_id(), Some("start"));

        // A stray release outside the panel is not consumed.
        let stray_out = run_frame(
            &mut panel,
            &mut ui,
            &up_input(Vec2::new(1.0, 1.0)),
            vp(),
            &font,
            &mut session,
        )
        .unwrap();
        assert!(!stray_out.consumed_input);
        assert_eq!(stray_out.action, None);
    }

    #[test]
    fn key_events_are_consumed_while_panel_active() {
        let font = test_font();
        let mut panel = DialogueUi::new(DialogueUiConfig::default()).unwrap();
        let mut ui = Ui::with_default_theme();
        let mut session = session_from_nodes(linear_nodes());
        run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        let other_key = input()
            .key_down(KeyCode::KeyW, Modifiers::empty())
            .unwrap()
            .key_up(KeyCode::KeyW, Modifiers::empty())
            .unwrap();
        let frame = run_frame(&mut panel, &mut ui, &other_key, vp(), &font, &mut session).unwrap();
        assert!(frame.consumed_input);
        assert_eq!(frame.action, None);
        assert!(frame.events.is_empty());
        assert_eq!(session.view().unwrap().page_index, 0);
    }

    #[test]
    fn direct_draw_list_reuse_reset_and_new_session() {
        let font = test_font();
        let mut panel = DialogueUi::new(DialogueUiConfig::default()).unwrap();
        let mut session1 = session_from_nodes(linear_nodes());
        let mut list = UiDrawList::new();
        let frame = panel
            .draw_to_draw_list(&mut list, &input(), vp(), &font, &mut session1)
            .unwrap();
        assert_eq!(frame.current_node.as_deref(), Some("start"));
        list.validate().unwrap();
        assert!(!list.is_empty());

        let _ = session1.advance_page().unwrap();
        let _ = session1.advance_page().unwrap();
        assert!(session1.is_ended());
        let ended_input = input();
        let mut ended_list = UiDrawList::new();
        let ended = panel
            .draw_to_draw_list(&mut ended_list, &ended_input, vp(), &font, &mut session1)
            .unwrap();
        assert!(ended.finished);
        assert!(ended_list.is_empty());
        assert!(panel.panel_rect().is_none());

        let mut session2 = choice_session();
        let mut list2 = UiDrawList::new();
        let frame2 = panel
            .draw_to_draw_list(&mut list2, &input(), vp(), &font, &mut session2)
            .unwrap();
        assert_eq!(frame2.current_node.as_deref(), Some("start"));
        assert_eq!(panel.selected_choice(), Some(0));
        assert_eq!(panel.layout_rebuilds(), 2);
        assert!(panel.is_open());

        panel.reset();
        assert_eq!(panel.layout_rebuilds(), 0);
        assert!(panel.panel_rect().is_none());
        assert!(panel.cached_lines().is_empty());
        assert!(panel.atlases().is_empty());
        assert_eq!(panel.selected_choice(), None);
        assert!(!panel.is_open());
        assert_eq!(panel.current_node(), None);
        let mut list3 = UiDrawList::new();
        panel
            .draw_to_draw_list(&mut list3, &input(), vp(), &font, &mut session2)
            .unwrap();
        assert_eq!(panel.layout_rebuilds(), 1);
        list3.validate().unwrap();
    }

    #[test]
    fn determinism_across_hundred_iterations() {
        let font = test_font();
        let mut baseline: Option<(Vec<DialogueUiFrame>, UiDrawList, Option<usize>, u64)> = None;
        for _ in 0..100 {
            let mut panel = DialogueUi::new(DialogueUiConfig::default()).unwrap();
            let mut ui = Ui::with_default_theme();
            let mut session = choice_session();
            let f1 = run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
            let f2 = run_frame(
                &mut panel,
                &mut ui,
                &key_input(KeyCode::ArrowDown),
                vp(),
                &font,
                &mut session,
            )
            .unwrap();
            let f3 = run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
            let snapshot = (
                vec![f1, f2, f3],
                ui.draw_list().clone(),
                panel.selected_choice(),
                panel.layout_rebuilds(),
            );
            match &baseline {
                Some(expected) => assert_eq!(&snapshot, expected),
                None => baseline = Some(snapshot),
            }
        }
        let (frames, list, selected, rebuilds) = baseline.unwrap();
        assert_eq!(selected, Some(2));
        assert_eq!(rebuilds, 1);
        assert!(frames[1].consumed_input);
        assert_eq!(frames[2].action, None);
        list.validate().unwrap();
        assert!(text_vertices(&list) > 0);
    }

    #[test]
    fn real_font_cyrillic_wrap_and_render_graceful_skip() {
        let Some(font) = load_system_font() else {
            return;
        };
        let text = "Привет, странник! Это довольно длинная строка для проверки переноса.";
        let wrapped = wrap_text(&font, text, 18.0, 180.0, 4).unwrap();
        assert!(!wrapped.lines.is_empty());
        assert!(wrapped.lines.len() <= 4);
        for line in &wrapped.lines {
            assert!(measure_text_width(&font, line, 18.0) <= 180.0 + 0.01);
        }

        let nodes = r#"
            {"id":"start","speaker":"Страж","portrait":"guard","lines":["Привет, путник!","Как твои дела?"],
             "next":null,
             "choices":[
               {"text":"Хорошо","next":null,"condition":null,"effects":[{"type":"emit_event","name":"ok"}]},
               {"text":"Плохо","next":null,"condition":null,"effects":[{"type":"emit_event","name":"bad"}]}
             ],"on_enter":[]}
        "#;
        let mut panel = DialogueUi::new(DialogueUiConfig::default()).unwrap();
        let mut ui = Ui::with_default_theme();
        let mut session = session_from_nodes(nodes);
        let frame = run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        assert_eq!(frame.current_node.as_deref(), Some("start"));
        assert!(!panel.cached_lines().is_empty());
        assert!(text_vertices(ui.draw_list()) > 0);
        assert!(panel.atlases().len() >= 2);
        // Russian default hints and next-button label are shaped with real glyphs.
        assert!(panel
            .atlases()
            .contains_key(&(DIALOGUE_ATLAS_ID_BASE + SLOT_HINT as u32)));
        assert!(panel
            .atlases()
            .contains_key(&(DIALOGUE_ATLAS_ID_BASE + SLOT_NEXT as u32)));
        ui.draw_list().validate().unwrap();

        let next = run_frame(
            &mut panel,
            &mut ui,
            &key_input(KeyCode::Enter),
            vp(),
            &font,
            &mut session,
        )
        .unwrap();
        assert_eq!(next.action, Some(DialogueUiAction::Advance));
        assert_eq!(session.view().unwrap().page_index, 1);
        run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        let rect = panel.choice_rect(0).unwrap();
        let selected = run_frame(
            &mut panel,
            &mut ui,
            &click_input(rect.center()),
            vp(),
            &font,
            &mut session,
        )
        .unwrap();
        assert_eq!(selected.action, Some(DialogueUiAction::Select(0)));
        assert!(selected.finished);
    }

    #[test]
    fn real_font_russian_and_english_strings_render_differently_graceful_skip() {
        let Some(font) = load_system_font() else {
            return;
        };
        let nodes = r#"
            {"id":"start","speaker":"Страж","lines":["Привет"],"next":null,"choices":[],"on_enter":[]}
        "#;
        let mut ui = Ui::with_default_theme();

        let mut ru_panel = DialogueUi::new(DialogueUiConfig::default()).unwrap();
        let mut ru_session = session_from_nodes(nodes);
        run_frame(
            &mut ru_panel,
            &mut ui,
            &input(),
            vp(),
            &font,
            &mut ru_session,
        )
        .unwrap();
        let ru_list = ui.draw_list().clone();
        assert!(ru_panel
            .atlases()
            .contains_key(&(DIALOGUE_ATLAS_ID_BASE + SLOT_HINT as u32)));
        assert!(ru_panel
            .atlases()
            .contains_key(&(DIALOGUE_ATLAS_ID_BASE + SLOT_NEXT as u32)));

        let mut en_panel = DialogueUi::new(DialogueUiConfig::for_locale(Locale::En)).unwrap();
        let mut en_session = session_from_nodes(nodes);
        run_frame(
            &mut en_panel,
            &mut ui,
            &input(),
            vp(),
            &font,
            &mut en_session,
        )
        .unwrap();
        let en_list = ui.draw_list().clone();
        assert!(en_panel
            .atlases()
            .contains_key(&(DIALOGUE_ATLAS_ID_BASE + SLOT_HINT as u32)));
        assert!(en_panel
            .atlases()
            .contains_key(&(DIALOGUE_ATLAS_ID_BASE + SLOT_NEXT as u32)));
        assert_ne!(ru_list, en_list);
        ru_list.validate().unwrap();
        en_list.validate().unwrap();
    }

    #[test]
    fn cancel_resets_cached_ui_accessors() {
        let font = test_font();
        let mut ui = Ui::default();
        let mut session = session_from_nodes(CHOICE_NODES);
        let mut panel = DialogueUi::new(DialogueUiConfig::default()).unwrap();
        let first = run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        assert!(!first.finished);
        assert!(panel.is_open());
        assert!(panel.current_node().is_some());
        assert!(panel.panel_rect().is_some());
        assert!(!panel.cached_lines().is_empty());
        assert!(!panel.atlases().is_empty());
        assert!(panel.selected_choice().is_some());

        let cancelled = run_frame(
            &mut panel,
            &mut ui,
            &key_input(KeyCode::Escape),
            vp(),
            &font,
            &mut session,
        )
        .unwrap();
        assert!(cancelled.consumed_input);
        assert_eq!(cancelled.action, Some(DialogueUiAction::Cancelled));
        assert!(!cancelled.finished);
        assert_eq!(cancelled.current_node.as_deref(), Some("start"));
        assert!(!panel.is_open());
        assert_eq!(panel.current_node(), None);
        assert_eq!(panel.selected_choice(), None);
        assert!(panel.cached_lines().is_empty());
        assert!(panel.cached_choice_labels().is_empty());
        assert!(panel.atlases().is_empty());
        assert!(panel.texture_assets().is_empty());
        assert_eq!(panel.panel_rect(), None);
        assert_eq!(panel.next_button_rect(), None);
        assert_eq!(panel.visible_choice_count(), 0);
        // Session itself is unchanged by UI cancel.
        assert!(session.view().is_some());
        assert_eq!(session.node_id(), Some("start"));
    }

    #[test]
    fn set_config_clears_stale_cached_accessors() {
        let font = test_font();
        let mut ui = Ui::default();
        let mut session = session_from_nodes(CHOICE_NODES);
        let mut panel = DialogueUi::new(DialogueUiConfig::default()).unwrap();
        run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        assert!(panel.panel_rect().is_some());
        assert!(!panel.cached_lines().is_empty());
        assert!(!panel.atlases().is_empty());
        assert!(panel.selected_choice().is_some());
        let rebuilds = panel.layout_rebuilds();
        assert!(rebuilds > 0);

        panel
            .set_config(DialogueUiConfig::for_locale(Locale::En))
            .unwrap();
        assert_eq!(panel.config().strings, DialogueStrings::EN);
        assert_eq!(panel.selected_choice(), None);
        assert!(panel.cached_lines().is_empty());
        assert!(panel.cached_choice_labels().is_empty());
        assert!(panel.atlases().is_empty());
        assert_eq!(panel.panel_rect(), None);
        assert_eq!(panel.next_button_rect(), None);
        assert_eq!(panel.visible_choice_count(), 0);
        assert_eq!(panel.layout_rebuilds(), rebuilds);

        // Next draw rebuilds from the new config without stale data.
        run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
        assert!(panel.panel_rect().is_some());
        assert!(!panel.cached_lines().is_empty());
        assert_eq!(panel.layout_rebuilds(), rebuilds + 1);
        assert!(panel.selected_choice().is_some());
    }

    #[test]
    fn dialogue_ui_benchmark_smoke_hash_fold() {
        let font = test_font();
        let mut expected: Option<u64> = None;
        let mut fold: u64 = 0;
        for _ in 0..64 {
            let mut panel = DialogueUi::new(DialogueUiConfig::default()).unwrap();
            let mut ui = Ui::with_default_theme();
            let mut session = choice_session();
            let first =
                run_frame(&mut panel, &mut ui, &input(), vp(), &font, &mut session).unwrap();
            let second = run_frame(
                &mut panel,
                &mut ui,
                &key_input(KeyCode::ArrowDown),
                vp(),
                &font,
                &mut session,
            )
            .unwrap();
            let list = ui.draw_list().clone();
            list.validate().unwrap();
            assert!(text_vertices(&list) > 0);

            let mut acc: u64 = 0xcbf2_9ce4_8422_2325;
            acc ^= u64::from(first.consumed_input);
            acc = acc.wrapping_mul(1_099_511_628_211);
            acc ^= u64::from(second.consumed_input);
            acc = acc.wrapping_mul(1_099_511_628_211);
            acc ^= panel.layout_rebuilds();
            acc = acc.wrapping_mul(1_099_511_628_211);
            for batch in &list.batches {
                acc ^= batch.vertices.len() as u64;
                acc = acc.wrapping_mul(1_099_511_628_211);
                acc ^= batch.indices.len() as u64;
                acc = acc.wrapping_mul(1_099_511_628_211);
                for vertex in &batch.vertices {
                    acc ^= u64::from(vertex.pos.x.to_bits());
                    acc = acc.wrapping_mul(1_099_511_628_211);
                    acc ^= u64::from(vertex.pos.y.to_bits());
                    acc = acc.wrapping_mul(1_099_511_628_211);
                }
            }

            let wrapped = wrap_text(&font, "AAAA VVVV AAAA VVVV", 18.0, 120.0, 4).unwrap();
            for line in &wrapped.lines {
                acc ^= line.len() as u64;
                acc = acc.wrapping_mul(1_099_511_628_211);
            }
            acc ^= u64::from(wrapped.truncated);
            acc = acc.wrapping_mul(1_099_511_628_211);

            match expected {
                Some(previous) => assert_eq!(previous, acc),
                None => expected = Some(acc),
            }
            fold = fold.wrapping_add(acc).rotate_left(7) ^ acc;
        }
        assert!(expected.is_some());
        assert_ne!(fold, 0);
    }

    fn load_system_font() -> Option<Font> {
        for path in [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ] {
            if let Ok(font) = Font::from_file(path) {
                return Some(font);
            }
        }
        None
    }
}
