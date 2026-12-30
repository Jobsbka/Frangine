//! Immediate-mode UI widgets on top of [`crate::ui_core`].
//!
//! The module provides a single-frame immediate API: callers begin a frame with a
//! normalized [`UiInput`], submit widgets in paint order, and finish the frame. State that
//! has to survive across frames (hover, press, focus, pointer capture, drag and the previous
//! focus order) lives in [`UiMemory`] and in the small per-frame context owned by [`Ui`].
//! There are no singletons, global caches, or string-keyed generic state maps.
//!
//! # Coordinate and DPI contract
//! - Widget rectangles, pointer positions, viewport sizes and theme tokens are in **logical
//!   pixels**. Hit testing compares logical pointer positions with logical widget rectangles.
//! - All draw output goes through [`UiDrawList::rect_logical`] with
//!   `pixels_per_point` from the current [`UiInput`], so [`UiDrawList`] stores physical pixels.
//! - Every rectangle is emitted as [`UiShader::Rect`] with atlas id `0`, in widget call order.
//!   Background, indicators/track/handle and focus outline quads are appended deterministically.
//! - A widget rectangle must be finite, ordered (`max >= min`) and non-empty (positive width
//!   and height). Non-finite values and overflowed sizes return [`UiError`] variants instead
//!   of panicking.
//!
//! # Identity and key hashing
//! - [`Ui::push_id`] / [`Ui::pop_id`] / [`Ui::current_id`] expose the hierarchical
//!   [`IdStack`]. The stack resets to [`UiId::ROOT`] at every `begin_frame`.
//! - Widgets derive their id as `UiId::derive(current_scope, fnv1a64(key))`, where
//!   `fnv1a64` is the stable 64-bit FNV-1a hash of the UTF-8 key bytes. No `RandomState`,
//!   addresses or time are involved. Equal keys in different id scopes produce different ids.
//! - Using the same key (hence the same id) twice in one frame is an error:
//!   [`UiError::DuplicateWidget`]. The duplicate check happens before any widget state or
//!   draw output is mutated.
//! - At most `UiLimits::DEFAULT.max_widgets` widgets and [`MAX_ID_STACK_DEPTH`] nested id
//!   scopes are allowed per frame; exceeding either returns [`UiError::LimitExceeded`].
//!
//! # Frame lifecycle
//! ```ignore
//! ui.begin_frame(&input)?;
//! let response = ui.button("menu.play", rect, true)?;
//! ui.end_frame()?;
//! ```
//! - `begin_frame` while a frame is already active returns [`UiError::InvalidFrameState`] and
//!   leaves the active frame untouched.
//! - `end_frame` without an active frame returns [`UiError::InvalidFrameState`] and is a
//!   no-op. Widgets, `push_id` and `pop_id` outside an active frame return the same error.
//! - `begin_frame` advances [`UiMemory`], clears the draw list while retaining buffer
//!   capacity, resets the id stack and per-frame event lists, and stores the current input
//!   snapshot. `end_frame` prunes memory, saves the frame's focus order for the next frame,
//!   clears per-frame lists and deactivates the frame.
//!
//! # Focus, keyboard and pointer conventions
//! - Only the primary mouse pointer ([`PointerId::MOUSE`], [`PointerButton::Primary`]) is
//!   handled. Pointer positions are cached across frames; a frame with no pointer events
//!   keeps the last known logical position.
//! - A primary `PointerDown` inside an enabled widget focuses it (all built-in widgets are
//!   focusable), starts the press and captures the primary pointer. A primary `PointerUp`
//!   while that widget is pressed releases it; it is a click only when the release position
//!   is inside the same widget rectangle. Releasing outside clears the press without a click.
//!   A release without a preceding press on that widget never clicks.
//! - `Tab` and `Shift+Tab` (`KeyDown`) step through `previous_focus_order` from the previous
//!   frame, wrapping cyclically. An empty previous order leaves focus unchanged. Disabled
//!   widgets are not added to the focus order, and disabling a focused widget clears focus.
//! - `Enter` and `Space` (`KeyDown`) on the focused enabled widget produce `clicked = true`.
//!   Every `KeyDown` event counts as an activation edge; the core input model has no
//!   separate key-repeat flag, so repeated `KeyDown` events activate repeatedly. Pointer
//!   activation marks `pressed` while the pointer is held; keyboard activation sets
//!   `clicked` for that frame without a synthetic pressed state.
//! - For sliders, `pressed` reports an active drag. `ArrowLeft` / `ArrowRight` move by
//!   `(max - min) / 100` per `KeyDown`, `Home` selects `min` and `End` selects `max` while
//!   focused and enabled. A slider press instantly maps the pointer x coordinate to the
//!   track value and keeps updating the value while the pointer is captured, even outside the
//!   rectangle, until the primary `PointerUp`. Only one slider drag is active at a time; a
//!   captured pointer blocks hover/press/click on other widgets.
//! - Disabled widgets have `hovered`, `pressed`, `clicked` and `changed` equal to `false`,
//!   ignore pointer and keyboard input, reject focus, and draw with disabled theme tokens.
//! - When the window is unfocused (`UiInput::focused() == false`, including `FocusLost`),
//!   hover, pointer capture, pressed state and active drags are cleared, and all pointer and
//!   keyboard input in the frame is ignored. Logical keyboard focus is retained across window
//!   focus loss, so `Response::focused()` can remain true while input is ignored; on the next
//!   focused frame the user must press or tab again to activate. Stale captures/drags after a
//!   release event are also cleaned in `end_frame`.
//!
//! # Validation and widget policies
//! - Rectangles are validated before any state mutation. Slider inputs additionally require
//!   finite `min`, `max`, `value`, `max > min` and a finite range span; otherwise typed
//!   [`UiError`] values are returned.
//! - Slider values are clamped immediately to `min..=max` in every call, even when the slider
//!   is disabled. `changed` is true when the final value differs from the value observed on
//!   entry (so an out-of-range input reports `changed = true` on the clamping frame).
//! - `checkbox` toggles its `bool` once per click/activation and reports
//!   `Response::changed() = true` only on that frame. `button` never reports a change.
//! - Slider `Response::clicked()` is always `false`; use `Response::pressed()` (dragging),
//!   `Response::changed()` and `Response::hovered()` / `Response::focused()` for slider state.

use std::collections::BTreeSet;
use std::ops::{BitOr, BitOrAssign};

use crate::ui_core::{
    Capture, Color, IdStack, KeyCode, Modifiers, PointerButton, PointerId, Rect, UiDrawList,
    UiError, UiEvent, UiId, UiInput, UiLimitKind, UiLimits, UiMemory, UiShader, UiTheme,
    UiVisualState, Vec2,
};

/// Maximum supported nesting depth of the immediate-mode id stack, including the root.
pub const MAX_ID_STACK_DEPTH: usize = 1024;

const FNV_OFFSET_BASIS: u64 = 0xCBF2_9CE4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;
const FOCUS_OUTLINE_THICKNESS: f32 = 1.0;
const SLIDER_KEYBOARD_STEPS: f32 = 100.0;
const CHECKBOX_INSET_FRACTION: f32 = 0.25;
const SLIDER_HANDLE_FRACTION: f32 = 0.5;

/// A compact bit set of interaction flags reported by a [`Response`].
///
/// Flags are stored as bits and queried through named constants or the convenience methods on
/// [`Response`], so callers cannot construct inconsistent combinations of loose booleans.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct ResponseFlags(u8);

impl ResponseFlags {
    /// No flags set.
    pub const NONE: Self = Self(0);
    /// Pointer is over the widget.
    pub const HOVERED: Self = Self(1 << 0);
    /// Pointer is held on the widget (for sliders: a drag is active).
    pub const PRESSED: Self = Self(1 << 1);
    /// The widget was clicked or activated this frame.
    pub const CLICKED: Self = Self(1 << 2);
    /// The widget has logical keyboard focus.
    pub const FOCUSED: Self = Self(1 << 3);
    /// The caller passed `enabled = false`.
    pub const DISABLED: Self = Self(1 << 4);
    /// The widget value changed this frame.
    pub const CHANGED: Self = Self(1 << 5);

    /// Wrap raw flag bits.
    #[must_use]
    pub const fn new(bits: u8) -> Self {
        Self(bits)
    }

    /// Return raw flag bits.
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Whether all flags in `other` are present.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// Return a copy with `other` inserted.
    #[must_use]
    pub fn insert(mut self, other: Self) -> Self {
        self.0 |= other.0;
        self
    }

    /// Return a copy with `other` removed.
    #[must_use]
    pub fn remove(mut self, other: Self) -> Self {
        self.0 &= !other.0;
        self
    }

    /// Union of two flag sets.
    #[must_use]
    pub fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Intersection of two flag sets.
    #[must_use]
    pub fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Whether no flag is present.
    #[must_use]
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl BitOr for ResponseFlags {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        self.union(rhs)
    }
}

impl BitOrAssign for ResponseFlags {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

/// Result of a widget call for one frame.
///
/// All flags describe the widget state after processing this frame's input and are queried
/// through methods ([`Response::hovered`], [`Response::pressed`], [`Response::clicked`],
/// [`Response::focused`], [`Response::disabled`], [`Response::changed`]) or [`Response::flags`].
/// See the module documentation for pointer, focus, keyboard and disabled conventions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Response {
    /// Stable widget id derived from the current id scope and the widget key.
    pub id: UiId,
    /// Widget rectangle in logical pixels, copied from the call.
    pub rect: Rect,
    flags: ResponseFlags,
}

impl Response {
    fn from_interaction(
        id: UiId,
        rect: Rect,
        interaction: Interaction,
        enabled: bool,
        changed: bool,
    ) -> Self {
        let mut flags = interaction.flags();
        if !enabled {
            flags = flags.insert(ResponseFlags::DISABLED);
        }
        if changed {
            flags = flags.insert(ResponseFlags::CHANGED);
        }
        Self { id, rect, flags }
    }

    /// Return the compact set of flags reported for this widget.
    #[must_use]
    pub fn flags(&self) -> ResponseFlags {
        self.flags
    }

    /// Whether the pointer is inside the widget, the widget is enabled, the window is focused,
    /// and no other widget captures the pointer.
    #[must_use]
    pub fn hovered(&self) -> bool {
        self.flags.contains(ResponseFlags::HOVERED)
    }

    /// Whether the pointer is held down on this widget (for sliders: drag is active).
    #[must_use]
    pub fn pressed(&self) -> bool {
        self.flags.contains(ResponseFlags::PRESSED)
    }

    /// Whether this frame produced a click or keyboard activation for the widget.
    #[must_use]
    pub fn clicked(&self) -> bool {
        self.flags.contains(ResponseFlags::CLICKED)
    }

    /// Whether logical keyboard focus is on this widget (retained across window focus loss).
    #[must_use]
    pub fn focused(&self) -> bool {
        self.flags.contains(ResponseFlags::FOCUSED)
    }

    /// Whether the caller passed `enabled = false`.
    #[must_use]
    pub fn disabled(&self) -> bool {
        self.flags.contains(ResponseFlags::DISABLED)
    }

    /// Whether the widget value changed this frame (checkbox toggle or slider update/clamp).
    #[must_use]
    pub fn changed(&self) -> bool {
        self.flags.contains(ResponseFlags::CHANGED)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum PrimaryPointerEvent {
    Down(Vec2),
    Up(Vec2),
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct ActiveDrag {
    widget: UiId,
    pointer: PointerId,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Interaction {
    flags: ResponseFlags,
}

impl Interaction {
    fn new() -> Self {
        Self {
            flags: ResponseFlags::NONE,
        }
    }

    fn set(&mut self, flag: ResponseFlags, value: bool) {
        self.flags = if value {
            self.flags.insert(flag)
        } else {
            self.flags.remove(flag)
        };
    }

    fn set_hovered(&mut self, value: bool) {
        self.set(ResponseFlags::HOVERED, value);
    }

    fn set_pressed(&mut self, value: bool) {
        self.set(ResponseFlags::PRESSED, value);
    }

    fn set_clicked(&mut self, value: bool) {
        self.set(ResponseFlags::CLICKED, value);
    }

    fn set_focused(&mut self, value: bool) {
        self.set(ResponseFlags::FOCUSED, value);
    }

    fn hovered(self) -> bool {
        self.flags.contains(ResponseFlags::HOVERED)
    }

    fn pressed(self) -> bool {
        self.flags.contains(ResponseFlags::PRESSED)
    }

    fn clicked(self) -> bool {
        self.flags.contains(ResponseFlags::CLICKED)
    }

    fn focused(self) -> bool {
        self.flags.contains(ResponseFlags::FOCUSED)
    }

    fn flags(self) -> ResponseFlags {
        self.flags
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct SliderSpec {
    min: f32,
    max: f32,
    span: f32,
}

impl SliderSpec {
    fn validate(value: f32, min: f32, max: f32) -> Result<Self, UiError> {
        if !min.is_finite() {
            return Err(UiError::NonFiniteValue {
                context: "slider min",
            });
        }
        if !max.is_finite() {
            return Err(UiError::NonFiniteValue {
                context: "slider max",
            });
        }
        if !value.is_finite() {
            return Err(UiError::NonFiniteValue {
                context: "slider value",
            });
        }
        if max <= min {
            return Err(UiError::InvalidRange {
                context: "slider range",
                value: max,
            });
        }
        let span = max - min;
        if !span.is_finite() || span <= 0.0 {
            return Err(UiError::ArithmeticOverflow("slider range span"));
        }
        Ok(Self { min, max, span })
    }

    fn value_at(self, rect: Rect, pointer_x: f32) -> f32 {
        let raw = (pointer_x - rect.min.x) / rect.width();
        let normalized = if raw.is_nan() {
            0.0
        } else {
            raw.clamp(0.0, 1.0)
        };
        (self.min + self.span * normalized).clamp(self.min, self.max)
    }

    fn normalized(self, value: f32) -> f32 {
        ((value - self.min) / self.span).clamp(0.0, 1.0)
    }
}

/// Immediate-mode UI context backed by [`UiMemory`] and [`UiDrawList`].
#[derive(Clone, Debug)]
pub struct Ui {
    memory: UiMemory,
    theme: UiTheme,
    draw_list: UiDrawList,
    id_stack: IdStack,
    frame_active: bool,
    pixels_per_point: f32,
    viewport: Vec2,
    window_focused: bool,
    pointer_pos: Vec2,
    pointer_available: bool,
    primary_events: Vec<PrimaryPointerEvent>,
    key_downs: Vec<(KeyCode, Modifiers)>,
    focus_order: Vec<UiId>,
    previous_focus_order: Vec<UiId>,
    seen_widgets: BTreeSet<UiId>,
    active_drag: Option<ActiveDrag>,
}

impl Ui {
    /// Create a UI context with a validated theme.
    pub fn new(theme: UiTheme) -> Result<Self, UiError> {
        theme.validate()?;
        Ok(Self::from_validated_theme(theme))
    }

    /// Create a UI context with the default dark theme.
    #[must_use]
    pub fn with_default_theme() -> Self {
        Self::from_validated_theme(UiTheme::dark())
    }

    fn from_validated_theme(theme: UiTheme) -> Self {
        Self {
            memory: UiMemory::new(),
            theme,
            draw_list: UiDrawList::new(),
            id_stack: IdStack::root(),
            frame_active: false,
            pixels_per_point: 1.0,
            viewport: Vec2::ZERO,
            window_focused: true,
            pointer_pos: Vec2::ZERO,
            pointer_available: false,
            primary_events: Vec::new(),
            key_downs: Vec::new(),
            focus_order: Vec::new(),
            previous_focus_order: Vec::new(),
            seen_widgets: BTreeSet::new(),
            active_drag: None,
        }
    }

    /// Borrow the active theme.
    #[must_use]
    pub fn theme(&self) -> &UiTheme {
        &self.theme
    }

    /// Replace the theme after validation. Invalid themes leave the previous theme intact.
    pub fn set_theme(&mut self, theme: UiTheme) -> Result<(), UiError> {
        theme.validate()?;
        self.theme = theme;
        Ok(())
    }

    /// Borrow retained widget memory.
    #[must_use]
    pub fn memory(&self) -> &UiMemory {
        &self.memory
    }

    /// Mutably borrow retained widget memory.
    #[must_use]
    pub fn memory_mut(&mut self) -> &mut UiMemory {
        &mut self.memory
    }

    /// Borrow the current draw list.
    #[must_use]
    pub fn draw_list(&self) -> &UiDrawList {
        &self.draw_list
    }

    /// Mutably borrow the current draw list, for example to append text or icons.
    #[must_use]
    pub fn draw_list_mut(&mut self) -> &mut UiDrawList {
        &mut self.draw_list
    }

    /// Whether a frame is currently active between `begin_frame` and `end_frame`.
    #[must_use]
    pub fn frame_active(&self) -> bool {
        self.frame_active
    }

    /// Begin a new immediate frame from a normalized input snapshot.
    ///
    /// Clears the previous draw list while retaining its main batch capacity, resets the id
    /// stack to [`UiId::ROOT`], stores pointer/key state and applies `Tab` / `Shift+Tab`
    /// focus traversal over the previous frame's focus order.
    pub fn begin_frame(&mut self, input: &UiInput) -> Result<(), UiError> {
        if self.frame_active {
            return Err(UiError::InvalidFrameState {
                expected: "end_frame before begin_frame",
                actual: "frame already active",
            });
        }
        let pixels_per_point = input.pixels_per_point();
        if !pixels_per_point.is_finite() || pixels_per_point <= 0.0 {
            return Err(UiError::InvalidRange {
                context: "pixels_per_point",
                value: pixels_per_point,
            });
        }
        self.memory.begin_frame(input)?;
        self.frame_active = true;
        self.id_stack.reset();
        self.reset_draw_list();
        self.seen_widgets.clear();
        self.focus_order.clear();
        self.primary_events.clear();
        self.key_downs.clear();
        self.pixels_per_point = pixels_per_point;
        self.viewport = input.viewport();
        self.window_focused = input.focused();
        self.memory.set_hovered(None);

        if let Some(state) = input.pointer(PointerId::MOUSE) {
            self.pointer_pos = state.position;
            self.pointer_available = true;
        }
        for event in input.events() {
            match event {
                UiEvent::PointerMoved { pointer, position } if *pointer == PointerId::MOUSE => {
                    self.pointer_pos = *position;
                    self.pointer_available = true;
                }
                UiEvent::PointerDown {
                    pointer,
                    position,
                    button,
                    ..
                } if *pointer == PointerId::MOUSE && *button == PointerButton::Primary => {
                    self.pointer_pos = *position;
                    self.pointer_available = true;
                    self.primary_events
                        .push(PrimaryPointerEvent::Down(*position));
                }
                UiEvent::PointerUp {
                    pointer,
                    position,
                    button,
                    ..
                } if *pointer == PointerId::MOUSE && *button == PointerButton::Primary => {
                    self.pointer_pos = *position;
                    self.pointer_available = true;
                    self.primary_events.push(PrimaryPointerEvent::Up(*position));
                }
                UiEvent::KeyDown { key, modifiers } => {
                    self.key_downs.push((*key, *modifiers));
                }
                _ => {}
            }
        }

        if self.window_focused {
            let tab_directions: Vec<bool> = self
                .key_downs
                .iter()
                .filter(|(key, _)| *key == KeyCode::Tab)
                .map(|(_, modifiers)| !modifiers.contains(Modifiers::SHIFT))
                .collect();
            for forward in tab_directions {
                if !self.previous_focus_order.is_empty() {
                    let _ = self.memory.step_focus(&self.previous_focus_order, forward);
                }
            }
        } else {
            self.clear_pointer_interaction();
        }
        Ok(())
    }

    /// Finish the active frame.
    ///
    /// Prunes memory, saves the current focus order for the next frame and clears per-frame
    /// input state. Calling this without an active frame returns
    /// [`UiError::InvalidFrameState`] and changes nothing.
    pub fn end_frame(&mut self) -> Result<(), UiError> {
        if !self.frame_active {
            return Err(UiError::InvalidFrameState {
                expected: "active frame",
                actual: "no active frame",
            });
        }
        let had_primary_up = self
            .primary_events
            .iter()
            .any(|event| matches!(event, PrimaryPointerEvent::Up(_)));
        if had_primary_up {
            self.active_drag = None;
            if let Some(drag) = self.memory.drag() {
                let _ = self.memory.end_drag(drag.pointer);
            }
            let captures: Vec<(PointerId, UiId)> = self
                .memory
                .captures()
                .map(|(pointer, capture)| (pointer, capture.widget))
                .collect();
            for (pointer, widget) in captures {
                let _ = self.memory.remove_capture(pointer);
                self.memory.mark_captured(widget, false);
            }
            if self.memory.pressed().is_some() {
                self.memory.set_pressed(None);
            }
        }
        self.memory.end_frame()?;
        std::mem::swap(&mut self.previous_focus_order, &mut self.focus_order);
        self.focus_order.clear();
        self.primary_events.clear();
        self.key_downs.clear();
        self.seen_widgets.clear();
        self.frame_active = false;
        Ok(())
    }

    /// Push a derived child id onto the current frame's id stack.
    pub fn push_id(&mut self, seed: u64) -> Result<(), UiError> {
        self.ensure_frame_active()?;
        let limit = MAX_ID_STACK_DEPTH;
        if self.id_stack.len() >= limit {
            return Err(UiError::LimitExceeded {
                kind: UiLimitKind::Widgets,
                requested: self.id_stack.len().saturating_add(1),
                limit,
            });
        }
        let _ = self.id_stack.push(seed);
        Ok(())
    }

    /// Pop the current id scope. Popping the root returns [`UiError::IdStackUnderflow`].
    pub fn pop_id(&mut self) -> Result<(), UiError> {
        self.ensure_frame_active()?;
        let _ = self.id_stack.pop()?;
        Ok(())
    }

    /// Return the current id scope (the root outside active scopes and at frame start).
    pub fn current_id(&self) -> Result<UiId, UiError> {
        self.id_stack.current()
    }

    /// Submit a button widget.
    ///
    /// Draws a state-colored rectangle using `theme.colors.button` and a focus outline in
    /// `theme.colors.accent` when focused. `enabled = false` disables input and uses the
    /// disabled token.
    pub fn button(&mut self, key: &str, rect: Rect, enabled: bool) -> Result<Response, UiError> {
        let id = self.begin_widget(key, rect, enabled)?;
        let interaction = self.standard_interaction(id, rect, enabled);
        let visual = UiVisualState::new(interaction.hovered(), interaction.pressed(), !enabled);
        let color = self.theme.colors.button.get(visual);
        self.draw_rect_logical(rect, color)?;
        if interaction.focused() {
            let focus_color = self.theme.colors.accent;
            self.draw_outline_logical(rect, focus_color)?;
        }
        Ok(Response::from_interaction(
            id,
            rect,
            interaction,
            enabled,
            false,
        ))
    }

    /// Submit a checkbox widget.
    ///
    /// Clicking or activating (`Enter` / `Space` while focused) toggles `*value` once and makes
    /// [`Response::changed`] true for that frame. Draws a box in `theme.colors.checkbox` state
    /// colors and an inset indicator in `theme.colors.accent` (or `text_disabled` when disabled)
    /// when checked.
    pub fn checkbox(
        &mut self,
        key: &str,
        rect: Rect,
        value: &mut bool,
        enabled: bool,
    ) -> Result<Response, UiError> {
        let id = self.begin_widget(key, rect, enabled)?;
        let interaction = self.standard_interaction(id, rect, enabled);
        let mut changed = false;
        if interaction.clicked() {
            *value = !*value;
            changed = true;
        }
        let visual = UiVisualState::new(interaction.hovered(), interaction.pressed(), !enabled);
        let box_color = self.theme.colors.checkbox.get(visual);
        self.draw_rect_logical(rect, box_color)?;
        if *value {
            let inset = rect.width().min(rect.height()) * CHECKBOX_INSET_FRACTION;
            let inner = Rect::new(
                Vec2::new(rect.min.x + inset, rect.min.y + inset),
                Vec2::new(rect.max.x - inset, rect.max.y - inset),
            )?;
            let indicator_color = if enabled {
                self.theme.colors.accent
            } else {
                self.theme.colors.text_disabled
            };
            self.draw_rect_logical(inner, indicator_color)?;
        }
        if interaction.focused() {
            let focus_color = self.theme.colors.accent;
            self.draw_outline_logical(rect, focus_color)?;
        }
        Ok(Response::from_interaction(
            id,
            rect,
            interaction,
            enabled,
            changed,
        ))
    }

    /// Submit a horizontal slider widget.
    ///
    /// `rect` is the logical track rectangle; `value` is clamped into `min..=max` immediately.
    /// Dragging maps the logical pointer x coordinate linearly from `rect.min.x` (`min`) to
    /// `rect.max.x` (`max`) with pointer capture, including positions outside the rectangle.
    /// See the module documentation for keyboard steps (`/100` of the span, `Home`, `End`) and
    /// error policies.
    pub fn slider(
        &mut self,
        key: &str,
        rect: Rect,
        value: &mut f32,
        min: f32,
        max: f32,
        enabled: bool,
    ) -> Result<Response, UiError> {
        self.ensure_frame_active()?;
        Self::validate_widget_rect(rect)?;
        let spec = SliderSpec::validate(*value, min, max)?;
        let id = self.begin_widget(key, rect, enabled)?;
        let original = *value;
        let mut current = original.clamp(spec.min, spec.max);

        let hovered = enabled && self.pointer_hovered(id, rect);
        if hovered {
            self.memory.set_hovered(Some(id));
        }
        let dragging_initial = self.active_drag.is_some_and(|drag| drag.widget == id);
        let (updated, dragging) =
            self.slider_pointer_update(id, rect, spec, enabled, current, dragging_initial);
        current = updated;

        let focused = self.memory.is_focused(id);
        if self.window_focused && enabled && focused {
            current = self.slider_keyboard_update(current, spec);
        }

        *value = current;
        let changed = current != original;
        let visual = UiVisualState::new(hovered, dragging, !enabled);
        self.draw_slider(rect, spec, current, visual, focused, enabled)?;

        let mut flags = ResponseFlags::NONE;
        if hovered {
            flags = flags.insert(ResponseFlags::HOVERED);
        }
        if dragging {
            flags = flags.insert(ResponseFlags::PRESSED);
        }
        if focused {
            flags = flags.insert(ResponseFlags::FOCUSED);
        }
        if !enabled {
            flags = flags.insert(ResponseFlags::DISABLED);
        }
        if changed {
            flags = flags.insert(ResponseFlags::CHANGED);
        }
        Ok(Response { id, rect, flags })
    }

    fn slider_pointer_update(
        &mut self,
        id: UiId,
        rect: Rect,
        spec: SliderSpec,
        enabled: bool,
        mut current: f32,
        mut dragging: bool,
    ) -> (f32, bool) {
        if !self.window_focused || !enabled {
            return (current, false);
        }
        let event_count = self.primary_events.len();
        for index in 0..event_count {
            let Some(event) = self.primary_events.get(index).copied() else {
                continue;
            };
            match event {
                PrimaryPointerEvent::Down(position) => {
                    if rect.contains(position) && self.pointer_available_for(id) {
                        self.active_drag = Some(ActiveDrag {
                            widget: id,
                            pointer: PointerId::MOUSE,
                        });
                        self.memory.set_pressed(Some(id));
                        self.memory.mark_captured(id, true);
                        self.memory.set_capture(Capture::new(
                            PointerId::MOUSE,
                            id,
                            PointerButton::Primary,
                            position,
                        ));
                        self.memory.set_focused(Some(id));
                        current = spec.value_at(rect, position.x);
                        dragging = true;
                    }
                }
                PrimaryPointerEvent::Up(position) => {
                    if self.active_drag.is_some_and(|drag| drag.widget == id) {
                        current = spec.value_at(rect, position.x);
                        self.finish_active_drag(id);
                        dragging = false;
                    }
                }
            }
        }
        if dragging && self.active_drag.is_some_and(|drag| drag.widget == id) {
            current = spec.value_at(rect, self.pointer_pos.x);
        }
        (current, dragging)
    }

    fn slider_keyboard_update(&self, mut current: f32, spec: SliderSpec) -> f32 {
        let step = spec.span / SLIDER_KEYBOARD_STEPS;
        let key_count = self.key_downs.len();
        for index in 0..key_count {
            let Some((key, _modifiers)) = self.key_downs.get(index).copied() else {
                continue;
            };
            match key {
                KeyCode::ArrowLeft => current = (current - step).clamp(spec.min, spec.max),
                KeyCode::ArrowRight => current = (current + step).clamp(spec.min, spec.max),
                KeyCode::Home => current = spec.min,
                KeyCode::End => current = spec.max,
                _ => {}
            }
        }
        current
    }

    fn draw_slider(
        &mut self,
        rect: Rect,
        spec: SliderSpec,
        current: f32,
        visual: UiVisualState,
        focused: bool,
        enabled: bool,
    ) -> Result<(), UiError> {
        let track_color = self.theme.colors.slider.track.get(visual);
        self.draw_rect_logical(rect, track_color)?;
        let normalized = spec.normalized(current);
        let fill_width = rect.width() * normalized;
        if fill_width > 0.0 {
            let fill_rect = Rect::new(rect.min, Vec2::new(rect.min.x + fill_width, rect.max.y))?;
            let fill_color = if enabled {
                self.theme.colors.slider.fill
            } else {
                self.theme.colors.slider.thumb.disabled
            };
            self.draw_rect_logical(fill_rect, fill_color)?;
        }
        let min_side = rect.width().min(rect.height());
        let handle_raw = min_side * SLIDER_HANDLE_FRACTION;
        let handle_width = if handle_raw.is_finite() && handle_raw > 0.0 {
            handle_raw.min(rect.width())
        } else {
            rect.width()
        };
        let travel = (rect.width() - handle_width).max(0.0);
        let max_handle_x = (rect.max.x - handle_width).max(rect.min.x);
        let handle_x = (rect.min.x + travel * normalized).min(max_handle_x);
        let handle_rect = Rect::new(
            Vec2::new(handle_x, rect.min.y),
            Vec2::new(handle_x + handle_width, rect.max.y),
        )?;
        let thumb_color = self.theme.colors.slider.thumb.get(visual);
        self.draw_rect_logical(handle_rect, thumb_color)?;
        if focused {
            let focus_color = self.theme.colors.accent;
            self.draw_outline_logical(rect, focus_color)?;
        }
        Ok(())
    }

    fn ensure_frame_active(&self) -> Result<(), UiError> {
        if self.frame_active {
            Ok(())
        } else {
            Err(UiError::InvalidFrameState {
                expected: "active frame",
                actual: "no active frame",
            })
        }
    }

    fn validate_widget_rect(rect: Rect) -> Result<(), UiError> {
        rect.validate()?;
        let size = rect.size();
        if !size.is_finite() {
            return Err(UiError::InvalidGeometry {
                context: "widget rect size overflow",
            });
        }
        if rect.is_empty() {
            return Err(UiError::InvalidGeometry {
                context: "widget rect must have positive area",
            });
        }
        Ok(())
    }

    fn reset_draw_list(&mut self) {
        self.draw_list.clear_retaining_capacity();
        if self.draw_list.batches.len() > 1 {
            let mut best_index = 0_usize;
            let mut best_capacity = 0_usize;
            for (index, batch) in self.draw_list.batches.iter().enumerate() {
                let capacity = batch.capacity();
                if capacity > best_capacity {
                    best_capacity = capacity;
                    best_index = index;
                }
            }
            if best_index != 0 {
                self.draw_list.batches.swap(0, best_index);
            }
            self.draw_list.batches.truncate(1);
        }
        if let Some(batch) = self.draw_list.batches.first_mut() {
            batch.atlas_id = 0;
            batch.shader = UiShader::Rect;
            batch.scissor = None;
        }
    }

    fn clear_pointer_interaction(&mut self) {
        self.active_drag = None;
        if let Some(drag) = self.memory.drag() {
            let _ = self.memory.end_drag(drag.pointer);
        }
        let captures: Vec<(PointerId, UiId)> = self
            .memory
            .captures()
            .map(|(pointer, capture)| (pointer, capture.widget))
            .collect();
        for (pointer, widget) in captures {
            let _ = self.memory.remove_capture(pointer);
            self.memory.mark_captured(widget, false);
        }
        self.memory.set_pressed(None);
        self.memory.set_hovered(None);
    }

    fn begin_widget(&mut self, key: &str, rect: Rect, enabled: bool) -> Result<UiId, UiError> {
        self.ensure_frame_active()?;
        Self::validate_widget_rect(rect)?;
        let parent = self.current_id()?;
        let id = UiId::derive(parent, hash_key(key));
        if self.seen_widgets.contains(&id) {
            return Err(UiError::DuplicateWidget(id));
        }
        let limit = UiLimits::DEFAULT.max_widgets;
        if self.seen_widgets.len() >= limit {
            return Err(UiError::LimitExceeded {
                kind: UiLimitKind::Widgets,
                requested: self.seen_widgets.len().saturating_add(1),
                limit,
            });
        }
        self.seen_widgets.insert(id);
        self.memory.mark_seen(id);
        self.memory.set_enabled(id, enabled);
        if enabled {
            self.focus_order.push(id);
        } else {
            self.cleanup_widget(id);
            if self.memory.is_focused(id) {
                self.memory.set_focused(None);
            }
        }
        Ok(id)
    }

    fn cleanup_widget(&mut self, id: UiId) {
        if self.memory.is_pressed(id) {
            self.memory.set_pressed(None);
        }
        if let Some(capture) = self.memory.capture(PointerId::MOUSE) {
            if capture.widget == id {
                let _ = self.memory.remove_capture(PointerId::MOUSE);
                self.memory.mark_captured(id, false);
            }
        }
        if self.active_drag.is_some_and(|drag| drag.widget == id) {
            self.active_drag = None;
        }
        if let Some(drag) = self.memory.drag() {
            if drag.widget == id {
                let _ = self.memory.end_drag(drag.pointer);
            }
        }
    }

    fn finish_active_drag(&mut self, id: UiId) {
        if self.active_drag.is_some_and(|drag| drag.widget == id) {
            self.active_drag = None;
        }
        if let Some(capture) = self.memory.capture(PointerId::MOUSE) {
            if capture.widget == id {
                let _ = self.memory.remove_capture(PointerId::MOUSE);
                self.memory.mark_captured(id, false);
            }
        }
        if self.memory.is_pressed(id) {
            self.memory.set_pressed(None);
        }
        if let Some(drag) = self.memory.drag() {
            if drag.widget == id {
                let _ = self.memory.end_drag(drag.pointer);
            }
        }
    }

    fn pointer_hovered(&self, id: UiId, rect: Rect) -> bool {
        if !self.window_focused || !self.pointer_available || !rect.contains(self.pointer_pos) {
            return false;
        }
        if let Some(capture) = self.memory.capture(PointerId::MOUSE) {
            if capture.widget != id {
                return false;
            }
        }
        if let Some(drag) = self.active_drag {
            if drag.widget != id {
                return false;
            }
        }
        true
    }

    fn pointer_available_for(&self, id: UiId) -> bool {
        if let Some(capture) = self.memory.capture(PointerId::MOUSE) {
            if capture.widget != id {
                return false;
            }
        }
        if let Some(pressed) = self.memory.pressed() {
            if pressed != id {
                return false;
            }
        }
        if let Some(drag) = self.active_drag {
            if drag.widget != id {
                return false;
            }
        }
        true
    }

    fn release_standard_press(&mut self, id: UiId) {
        if self.memory.is_pressed(id) {
            self.memory.set_pressed(None);
        }
        if let Some(capture) = self.memory.capture(PointerId::MOUSE) {
            if capture.widget == id {
                let _ = self.memory.remove_capture(PointerId::MOUSE);
                self.memory.mark_captured(id, false);
            }
        }
    }

    // Activation uses KeyDown edges from UiInput. UiInput currently has no repeat flag,
    // so every Enter/Space KeyDown activates the focused widget; modifier keys do not
    // suppress activation (single-primary-pointer keyboard policy, deterministic).
    fn key_activated(&self) -> bool {
        self.key_downs
            .iter()
            .any(|(key, _)| matches!(key, KeyCode::Enter | KeyCode::Space))
    }

    fn standard_interaction(&mut self, id: UiId, rect: Rect, enabled: bool) -> Interaction {
        let mut interaction = Interaction::new();
        let hovered = enabled && self.pointer_hovered(id, rect);
        interaction.set_hovered(hovered);
        if hovered {
            self.memory.set_hovered(Some(id));
        }
        if self.window_focused && enabled {
            let event_count = self.primary_events.len();
            for index in 0..event_count {
                let Some(event) = self.primary_events.get(index).copied() else {
                    continue;
                };
                match event {
                    PrimaryPointerEvent::Down(position) => {
                        if rect.contains(position) && self.pointer_available_for(id) {
                            self.memory.set_pressed(Some(id));
                            self.memory.mark_captured(id, true);
                            self.memory.set_capture(Capture::new(
                                PointerId::MOUSE,
                                id,
                                PointerButton::Primary,
                                position,
                            ));
                            self.memory.set_focused(Some(id));
                        }
                    }
                    PrimaryPointerEvent::Up(position) => {
                        if self.memory.is_pressed(id) {
                            if rect.contains(position) {
                                interaction.set_clicked(true);
                            }
                            self.release_standard_press(id);
                        } else if self
                            .memory
                            .capture(PointerId::MOUSE)
                            .is_some_and(|capture| capture.widget == id)
                        {
                            self.release_standard_press(id);
                        }
                    }
                }
            }
        }
        let focused = self.memory.is_focused(id);
        interaction.set_focused(focused);
        if self.window_focused && enabled && focused && self.key_activated() {
            interaction.set_clicked(true);
        }
        let pressed = enabled && self.window_focused && self.memory.is_pressed(id);
        interaction.set_pressed(pressed);
        interaction
    }

    fn draw_rect_logical(&mut self, rect: Rect, color: Color) -> Result<(), UiError> {
        self.draw_list
            .rect_logical(rect, self.pixels_per_point, color, 0, UiShader::Rect)
    }

    fn draw_outline_logical(&mut self, rect: Rect, color: Color) -> Result<(), UiError> {
        let thickness = FOCUS_OUTLINE_THICKNESS
            .min(rect.width() * 0.5)
            .min(rect.height() * 0.5);
        if !thickness.is_finite() || thickness <= 0.0 {
            return Ok(());
        }
        let top = Rect::new(rect.min, Vec2::new(rect.max.x, rect.min.y + thickness))?;
        let bottom = Rect::new(Vec2::new(rect.min.x, rect.max.y - thickness), rect.max)?;
        let left = Rect::new(rect.min, Vec2::new(rect.min.x + thickness, rect.max.y))?;
        let right = Rect::new(Vec2::new(rect.max.x - thickness, rect.min.y), rect.max)?;
        self.draw_rect_logical(top, color)?;
        self.draw_rect_logical(bottom, color)?;
        self.draw_rect_logical(left, color)?;
        self.draw_rect_logical(right, color)
    }
}

impl Default for Ui {
    fn default() -> Self {
        Self::with_default_theme()
    }
}

fn hash_key(key: &str) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    for byte in key.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui_core::StateColors;

    const VIEWPORT: Vec2 = Vec2 { x: 800.0, y: 600.0 };

    fn rect(x: f32, y: f32, w: f32, h: f32) -> Rect {
        Rect::from_pos_size(Vec2::new(x, y), Vec2::new(w, h)).unwrap()
    }

    fn base_input() -> UiInput {
        UiInput::new(VIEWPORT, 1.0).unwrap()
    }

    fn empty_input() -> UiInput {
        base_input()
    }

    fn move_input(pos: Vec2) -> UiInput {
        base_input().pointer_moved(PointerId::MOUSE, pos).unwrap()
    }

    fn down_input(pos: Vec2) -> UiInput {
        base_input()
            .pointer_down(
                PointerId::MOUSE,
                pos,
                PointerButton::Primary,
                Modifiers::empty(),
            )
            .unwrap()
    }

    fn up_input(pos: Vec2) -> UiInput {
        base_input()
            .pointer_up(
                PointerId::MOUSE,
                pos,
                PointerButton::Primary,
                Modifiers::empty(),
            )
            .unwrap()
    }

    fn key_input(key: KeyCode, modifiers: Modifiers) -> UiInput {
        base_input().key_down(key, modifiers).unwrap()
    }

    fn assert_valid(ui: &Ui) {
        ui.draw_list().validate().unwrap();
        for batch in &ui.draw_list().batches {
            for vertex in &batch.vertices {
                assert!(vertex.pos.is_finite());
                assert!(vertex.uv.is_finite());
            }
        }
    }

    fn total_vertices(ui: &Ui) -> usize {
        ui.draw_list().total_vertices()
    }

    #[test]
    fn button_progression_normal_hover_press_click() {
        let theme = UiTheme::dark();
        let mut ui = Ui::new(theme.clone()).unwrap();
        let button_rect = rect(10.0, 10.0, 100.0, 30.0);

        ui.begin_frame(&move_input(Vec2::new(0.0, 0.0))).unwrap();
        let normal = ui.button("play", button_rect, true).unwrap();
        assert!(!normal.hovered() && !normal.pressed() && !normal.clicked() && !normal.focused());
        assert!(!normal.disabled() && !normal.changed());
        assert_eq!(normal.flags(), ResponseFlags::NONE);
        let combined = ResponseFlags::HOVERED | ResponseFlags::PRESSED;
        assert!(combined.contains(ResponseFlags::HOVERED));
        assert!(!combined.contains(ResponseFlags::CLICKED));
        assert_eq!(
            combined.intersection(ResponseFlags::PRESSED),
            ResponseFlags::PRESSED
        );
        assert_eq!(
            combined.remove(ResponseFlags::HOVERED),
            ResponseFlags::PRESSED
        );
        assert_eq!(ResponseFlags::new(combined.bits()), combined);
        assert!(!combined.is_empty());
        assert_eq!(
            ui.draw_list().batches[0].vertices[0].color,
            theme.colors.button.normal
        );
        assert_valid(&ui);
        ui.end_frame().unwrap();

        ui.begin_frame(&move_input(Vec2::new(20.0, 20.0))).unwrap();
        let hovered = ui.button("play", button_rect, true).unwrap();
        assert!(hovered.hovered() && !hovered.pressed() && !hovered.clicked());
        assert_eq!(hovered.flags(), ResponseFlags::HOVERED);
        assert_eq!(
            ui.draw_list().batches[0].vertices[0].color,
            theme.colors.button.hover
        );
        assert_valid(&ui);
        ui.end_frame().unwrap();

        ui.begin_frame(&down_input(Vec2::new(20.0, 20.0))).unwrap();
        let pressed = ui.button("play", button_rect, true).unwrap();
        assert!(pressed.hovered() && pressed.pressed() && !pressed.clicked() && pressed.focused());
        assert_eq!(
            pressed.flags(),
            ResponseFlags::HOVERED | ResponseFlags::PRESSED | ResponseFlags::FOCUSED
        );
        assert_eq!(ui.memory().pressed(), Some(pressed.id));
        assert_eq!(
            ui.draw_list().batches[0].vertices[0].color,
            theme.colors.button.active
        );
        assert_valid(&ui);
        ui.end_frame().unwrap();

        ui.begin_frame(&up_input(Vec2::new(20.0, 20.0))).unwrap();
        let clicked = ui.button("play", button_rect, true).unwrap();
        assert!(clicked.hovered() && !clicked.pressed() && clicked.clicked() && clicked.focused());
        assert_eq!(
            clicked.flags(),
            ResponseFlags::HOVERED | ResponseFlags::CLICKED | ResponseFlags::FOCUSED
        );
        assert_eq!(clicked.id, pressed.id);
        assert_eq!(ui.memory().pressed(), None);
        assert_eq!(
            ui.draw_list().batches[0].vertices[0].color,
            theme.colors.button.hover
        );
        assert_valid(&ui);
        ui.end_frame().unwrap();

        ui.begin_frame(&move_input(Vec2::new(20.0, 20.0))).unwrap();
        let after = ui.button("play", button_rect, true).unwrap();
        assert!(after.hovered() && !after.clicked() && !after.pressed() && after.focused());
        assert_eq!(
            after.flags(),
            ResponseFlags::HOVERED | ResponseFlags::FOCUSED
        );
        assert_eq!(after.id, clicked.id);
        assert_valid(&ui);
        ui.end_frame().unwrap();
    }

    #[test]
    fn button_release_outside_and_up_without_press_do_not_click() {
        let mut ui = Ui::with_default_theme();
        let button_rect = rect(10.0, 10.0, 100.0, 30.0);

        ui.begin_frame(&up_input(Vec2::new(20.0, 20.0))).unwrap();
        let stray = ui.button("b", button_rect, true).unwrap();
        assert!(!stray.clicked() && !stray.pressed() && !stray.focused());
        ui.end_frame().unwrap();

        ui.begin_frame(&down_input(Vec2::new(20.0, 20.0))).unwrap();
        let down = ui.button("b", button_rect, true).unwrap();
        assert!(down.pressed() && !down.clicked() && down.focused());
        ui.end_frame().unwrap();

        ui.begin_frame(&up_input(Vec2::new(200.0, 200.0))).unwrap();
        let out = ui.button("b", button_rect, true).unwrap();
        assert!(!out.clicked() && !out.pressed() && !out.hovered() && out.focused());
        assert_eq!(ui.memory().pressed(), None);
        assert!(ui.memory().capture(PointerId::MOUSE).is_none());
        assert_valid(&ui);
        ui.end_frame().unwrap();

        let both = down_input(Vec2::new(20.0, 20.0))
            .pointer_up(
                PointerId::MOUSE,
                Vec2::new(20.0, 20.0),
                PointerButton::Primary,
                Modifiers::empty(),
            )
            .unwrap();
        ui.begin_frame(&both).unwrap();
        let same_frame = ui.button("b", button_rect, true).unwrap();
        assert!(same_frame.clicked() && !same_frame.pressed());
        assert_valid(&ui);
        ui.end_frame().unwrap();
    }

    #[test]
    fn button_disabled_ignores_input_and_uses_disabled_color() {
        let theme = UiTheme::dark();
        let mut ui = Ui::new(theme.clone()).unwrap();
        let button_rect = rect(10.0, 10.0, 100.0, 30.0);

        ui.begin_frame(&down_input(Vec2::new(20.0, 20.0))).unwrap();
        let down = ui.button("off", button_rect, false).unwrap();
        assert!(down.disabled() && !down.hovered() && !down.pressed() && !down.clicked());
        assert!(!down.focused() && !down.changed());
        assert_eq!(down.flags(), ResponseFlags::DISABLED);
        assert_eq!(ui.memory().pressed(), None);
        assert_eq!(ui.memory().focused(), None);
        assert_eq!(
            ui.draw_list().batches[0].vertices[0].color,
            theme.colors.button.disabled
        );
        assert_eq!(total_vertices(&ui), 4);
        assert_valid(&ui);
        ui.end_frame().unwrap();

        ui.begin_frame(&up_input(Vec2::new(20.0, 20.0))).unwrap();
        let up = ui.button("off", button_rect, false).unwrap();
        assert!(!up.clicked() && !up.pressed() && up.disabled());
        ui.end_frame().unwrap();

        ui.begin_frame(&key_input(KeyCode::Enter, Modifiers::empty()))
            .unwrap();
        let key = ui.button("off", button_rect, false).unwrap();
        assert!(!key.clicked() && !key.focused());
        ui.end_frame().unwrap();
    }

    #[test]
    fn theme_applies_custom_colors_and_validates_updates() {
        let mut custom = UiTheme::dark();
        custom.colors.button = StateColors::new(Color::RED, Color::GREEN, Color::BLUE, Color::GRAY);
        let mut ui = Ui::new(custom.clone()).unwrap();
        let button_rect = rect(0.0, 0.0, 50.0, 20.0);

        ui.begin_frame(&move_input(Vec2::new(100.0, 100.0)))
            .unwrap();
        let _ = ui.button("a", button_rect, true).unwrap();
        assert_eq!(ui.draw_list().batches[0].vertices[0].color, Color::RED);
        ui.end_frame().unwrap();

        ui.begin_frame(&move_input(Vec2::new(10.0, 10.0))).unwrap();
        let _ = ui.button("a", button_rect, true).unwrap();
        assert_eq!(ui.draw_list().batches[0].vertices[0].color, Color::GREEN);
        ui.end_frame().unwrap();

        ui.begin_frame(&down_input(Vec2::new(10.0, 10.0))).unwrap();
        let _ = ui.button("a", button_rect, true).unwrap();
        assert_eq!(ui.draw_list().batches[0].vertices[0].color, Color::BLUE);
        ui.end_frame().unwrap();

        let light = UiTheme::light();
        ui.set_theme(light.clone()).unwrap();
        let mut invalid = UiTheme::dark();
        invalid.scale = f32::NAN;
        assert!(matches!(
            ui.set_theme(invalid.clone()),
            Err(UiError::InvalidRange { .. })
        ));
        assert_eq!(ui.theme(), &light);
        assert!(matches!(
            Ui::new(invalid),
            Err(UiError::InvalidRange { .. })
        ));

        ui.begin_frame(&move_input(Vec2::new(100.0, 100.0)))
            .unwrap();
        let _ = ui.button("a", button_rect, false).unwrap();
        assert_eq!(
            ui.draw_list().batches[0].vertices[0].color,
            light.colors.button.disabled
        );
        assert_valid(&ui);
        ui.end_frame().unwrap();
    }

    #[test]
    fn dpi_scales_logical_rects_to_physical_pixels() {
        let mut ui = Ui::with_default_theme();
        let button_rect = rect(10.0, 20.0, 100.0, 40.0);
        let input = UiInput::new(VIEWPORT, 2.0)
            .unwrap()
            .pointer_moved(PointerId::MOUSE, Vec2::new(1.0, 1.0))
            .unwrap();
        ui.begin_frame(&input).unwrap();
        let response = ui.button("dpi", button_rect, true).unwrap();
        assert_eq!(response.rect, button_rect);
        let vertices = &ui.draw_list().batches[0].vertices;
        assert_eq!(vertices.len(), 4);
        assert_eq!(vertices[0].pos, Vec2::new(20.0, 40.0));
        assert_eq!(vertices[1].pos, Vec2::new(220.0, 40.0));
        assert_eq!(vertices[2].pos, Vec2::new(220.0, 120.0));
        assert_eq!(vertices[3].pos, Vec2::new(20.0, 120.0));
        assert_valid(&ui);
        ui.end_frame().unwrap();
    }

    #[test]
    fn draw_order_preserves_widget_call_order() {
        let mut ui = Ui::with_default_theme();
        let first = rect(10.0, 10.0, 40.0, 20.0);
        let second = rect(100.0, 50.0, 30.0, 30.0);
        let mut checked = false;
        ui.begin_frame(&move_input(Vec2::new(0.0, 0.0))).unwrap();
        let a = ui.button("first", first, true).unwrap();
        let b = ui.checkbox("second", second, &mut checked, true).unwrap();
        assert_eq!(total_vertices(&ui), 8);
        let vertices = &ui.draw_list().batches[0].vertices;
        assert_eq!(vertices[0].pos, Vec2::new(10.0, 10.0));
        assert_eq!(vertices[4].pos, Vec2::new(100.0, 50.0));
        assert_ne!(a.id, b.id);
        assert!(!b.changed());
        assert_valid(&ui);
        ui.end_frame().unwrap();
    }

    #[test]
    fn focus_tab_cycles_forward_and_backward_over_previous_order() {
        let mut ui = Ui::with_default_theme();
        let rects = [
            rect(0.0, 0.0, 50.0, 20.0),
            rect(0.0, 30.0, 50.0, 20.0),
            rect(0.0, 60.0, 50.0, 20.0),
        ];
        ui.begin_frame(&empty_input()).unwrap();
        let ids: Vec<UiId> = ["a", "b", "c"]
            .iter()
            .enumerate()
            .map(|(index, key)| ui.button(key, rects[index], true).unwrap().id)
            .collect();
        assert_eq!(ui.memory().focused(), None);
        ui.end_frame().unwrap();

        ui.begin_frame(&key_input(KeyCode::Tab, Modifiers::empty()))
            .unwrap();
        let a = ui.button("a", rects[0], true).unwrap();
        let b = ui.button("b", rects[1], true).unwrap();
        let c = ui.button("c", rects[2], true).unwrap();
        assert!(a.focused() && !b.focused() && !c.focused());
        assert_eq!(ui.memory().focused(), Some(ids[0]));
        ui.end_frame().unwrap();

        ui.begin_frame(&key_input(KeyCode::Tab, Modifiers::empty()))
            .unwrap();
        assert!(!ui.button("a", rects[0], true).unwrap().focused());
        assert!(ui.button("b", rects[1], true).unwrap().focused());
        assert!(!ui.button("c", rects[2], true).unwrap().focused());
        ui.end_frame().unwrap();

        ui.begin_frame(&key_input(KeyCode::Tab, Modifiers::empty()))
            .unwrap();
        assert!(!ui.button("a", rects[0], true).unwrap().focused());
        assert!(!ui.button("b", rects[1], true).unwrap().focused());
        assert!(ui.button("c", rects[2], true).unwrap().focused());
        ui.end_frame().unwrap();

        ui.begin_frame(&key_input(KeyCode::Tab, Modifiers::empty()))
            .unwrap();
        assert!(ui.button("a", rects[0], true).unwrap().focused());
        let _ = ui.button("b", rects[1], true).unwrap();
        let _ = ui.button("c", rects[2], true).unwrap();
        ui.end_frame().unwrap();

        ui.begin_frame(&key_input(KeyCode::Tab, Modifiers::SHIFT))
            .unwrap();
        let a = ui.button("a", rects[0], true).unwrap();
        let b = ui.button("b", rects[1], true).unwrap();
        let c = ui.button("c", rects[2], true).unwrap();
        assert!(!a.focused() && !b.focused() && c.focused());
        assert_eq!(ui.memory().focused(), Some(ids[2]));
        assert_valid(&ui);
        ui.end_frame().unwrap();
    }

    #[test]
    fn focus_enter_space_activate_once_and_click_sets_focus() {
        let mut ui = Ui::with_default_theme();
        let button_rect = rect(0.0, 0.0, 60.0, 24.0);

        ui.begin_frame(&empty_input()).unwrap();
        let _ = ui.button("menu", button_rect, true).unwrap();
        ui.end_frame().unwrap();

        ui.begin_frame(&down_input(Vec2::new(10.0, 10.0))).unwrap();
        let pressed = ui.button("menu", button_rect, true).unwrap();
        assert!(pressed.focused() && pressed.pressed());
        ui.end_frame().unwrap();
        ui.begin_frame(&up_input(Vec2::new(10.0, 10.0))).unwrap();
        assert!(ui.button("menu", button_rect, true).unwrap().clicked());
        ui.end_frame().unwrap();

        ui.begin_frame(&key_input(KeyCode::Enter, Modifiers::empty()))
            .unwrap();
        let enter = ui.button("menu", button_rect, true).unwrap();
        assert!(enter.focused() && enter.clicked() && !enter.pressed());
        assert_valid(&ui);
        ui.end_frame().unwrap();

        ui.begin_frame(&empty_input()).unwrap();
        let idle = ui.button("menu", button_rect, true).unwrap();
        assert!(idle.focused() && !idle.clicked());
        ui.end_frame().unwrap();

        ui.begin_frame(&key_input(KeyCode::Space, Modifiers::empty()))
            .unwrap();
        let space = ui.button("menu", button_rect, true).unwrap();
        assert!(space.clicked() && space.focused());
        assert_valid(&ui);
        ui.end_frame().unwrap();
    }

    #[test]
    fn tab_skips_disabled_and_empty_order_keeps_focus() {
        let mut ui = Ui::with_default_theme();
        let first = rect(0.0, 0.0, 40.0, 20.0);
        let second = rect(0.0, 30.0, 40.0, 20.0);

        ui.begin_frame(&empty_input()).unwrap();
        let _ = ui.button("on", first, true).unwrap();
        let _ = ui.button("off", second, false).unwrap();
        ui.end_frame().unwrap();

        ui.begin_frame(&key_input(KeyCode::Tab, Modifiers::empty()))
            .unwrap();
        let on = ui.button("on", first, true).unwrap();
        let off = ui.button("off", second, false).unwrap();
        assert!(on.focused() && !off.focused());
        assert_eq!(ui.memory().focused(), Some(on.id));
        ui.end_frame().unwrap();

        ui.begin_frame(&key_input(KeyCode::Tab, Modifiers::empty()))
            .unwrap();
        let on = ui.button("on", first, true).unwrap();
        let _ = ui.button("off", second, false).unwrap();
        assert!(on.focused());
        ui.end_frame().unwrap();

        let mut empty = Ui::with_default_theme();
        empty
            .begin_frame(&key_input(KeyCode::Tab, Modifiers::empty()))
            .unwrap();
        empty.end_frame().unwrap();
        empty.begin_frame(&empty_input()).unwrap();
        let lone = empty.button("only", first, true).unwrap();
        assert!(!lone.focused());
        empty.end_frame().unwrap();
    }

    #[test]
    fn checkbox_toggles_on_click_and_reports_changed_once() {
        let mut ui = Ui::with_default_theme();
        let box_rect = rect(10.0, 10.0, 20.0, 20.0);
        let mut value = false;

        ui.begin_frame(&up_input(Vec2::new(15.0, 15.0))).unwrap();
        let stray = ui.checkbox("cb", box_rect, &mut value, true).unwrap();
        assert!(!stray.clicked() && !value && !stray.changed());
        ui.end_frame().unwrap();

        ui.begin_frame(&down_input(Vec2::new(15.0, 15.0))).unwrap();
        let down = ui.checkbox("cb", box_rect, &mut value, true).unwrap();
        assert!(down.pressed() && down.hovered() && down.focused());
        assert!(!value && !down.changed());
        ui.end_frame().unwrap();

        ui.begin_frame(&up_input(Vec2::new(15.0, 15.0))).unwrap();
        let click = ui.checkbox("cb", box_rect, &mut value, true).unwrap();
        assert!(click.clicked() && click.changed() && value);
        assert!(!click.pressed());
        assert_eq!(
            click.flags(),
            ResponseFlags::HOVERED
                | ResponseFlags::CLICKED
                | ResponseFlags::FOCUSED
                | ResponseFlags::CHANGED
        );
        assert_valid(&ui);
        ui.end_frame().unwrap();

        ui.begin_frame(&empty_input()).unwrap();
        let idle = ui.checkbox("cb", box_rect, &mut value, true).unwrap();
        assert!(!idle.clicked() && !idle.changed() && value);
        ui.end_frame().unwrap();

        ui.begin_frame(&key_input(KeyCode::Enter, Modifiers::empty()))
            .unwrap();
        let enter = ui.checkbox("cb", box_rect, &mut value, true).unwrap();
        assert!(enter.clicked() && enter.changed() && !value && enter.focused());
        ui.end_frame().unwrap();

        ui.begin_frame(&key_input(KeyCode::Space, Modifiers::empty()))
            .unwrap();
        let space = ui.checkbox("cb", box_rect, &mut value, true).unwrap();
        assert!(space.clicked() && space.changed() && value);
        assert_valid(&ui);
        ui.end_frame().unwrap();
    }

    #[test]
    fn checkbox_release_outside_and_disabled_do_not_change_value() {
        let mut ui = Ui::with_default_theme();
        let box_rect = rect(10.0, 10.0, 20.0, 20.0);
        let mut value = false;

        ui.begin_frame(&down_input(Vec2::new(15.0, 15.0))).unwrap();
        let down = ui.checkbox("cb", box_rect, &mut value, true).unwrap();
        assert!(down.pressed());
        ui.end_frame().unwrap();
        ui.begin_frame(&up_input(Vec2::new(200.0, 200.0))).unwrap();
        let out = ui.checkbox("cb", box_rect, &mut value, true).unwrap();
        assert!(!out.clicked() && !out.changed() && !value);
        ui.end_frame().unwrap();

        let mut disabled = false;
        ui.begin_frame(&down_input(Vec2::new(15.0, 15.0))).unwrap();
        let dis_down = ui.checkbox("cb", box_rect, &mut disabled, false).unwrap();
        assert!(dis_down.disabled() && !dis_down.hovered() && !dis_down.pressed());
        ui.end_frame().unwrap();
        ui.begin_frame(&up_input(Vec2::new(15.0, 15.0))).unwrap();
        let dis_up = ui.checkbox("cb", box_rect, &mut disabled, false).unwrap();
        assert!(!dis_up.clicked() && !dis_up.changed() && !disabled);
        ui.end_frame().unwrap();
    }

    #[test]
    fn checkbox_draws_distinct_indicator_when_checked() {
        let theme = UiTheme::dark();
        let mut ui = Ui::new(theme.clone()).unwrap();
        let box_rect = rect(10.0, 10.0, 20.0, 20.0);

        let mut unchecked = false;
        ui.begin_frame(&move_input(Vec2::new(0.0, 0.0))).unwrap();
        let _ = ui.checkbox("cb", box_rect, &mut unchecked, true).unwrap();
        assert_eq!(total_vertices(&ui), 4);
        let box_color = ui.draw_list().batches[0].vertices[0].color;
        assert_eq!(box_color, theme.colors.checkbox.normal);
        ui.end_frame().unwrap();

        let mut checked = true;
        ui.begin_frame(&move_input(Vec2::new(0.0, 0.0))).unwrap();
        let _ = ui.checkbox("cb", box_rect, &mut checked, true).unwrap();
        assert_eq!(total_vertices(&ui), 8);
        let vertices = &ui.draw_list().batches[0].vertices;
        assert_eq!(vertices[0].color, box_color);
        assert_eq!(vertices[4].color, theme.colors.accent);
        assert!(vertices[4].pos.x > vertices[0].pos.x);
        assert!(vertices[4].pos.y > vertices[0].pos.y);
        assert_eq!(vertices[4].pos.y, vertices[5].pos.y);
        assert_valid(&ui);
        ui.end_frame().unwrap();
    }

    #[test]
    fn slider_rejects_invalid_inputs_and_clamps_out_of_range_values() {
        let mut ui = Ui::with_default_theme();
        let slider_rect = rect(10.0, 10.0, 100.0, 20.0);
        ui.begin_frame(&empty_input()).unwrap();

        let mut nan_value = f32::NAN;
        assert!(matches!(
            ui.slider("v", slider_rect, &mut nan_value, 0.0, 1.0, true),
            Err(UiError::NonFiniteValue {
                context: "slider value"
            })
        ));
        assert!(nan_value.is_nan());
        let mut value = 0.5;
        assert!(matches!(
            ui.slider("min", slider_rect, &mut value, f32::NAN, 1.0, true),
            Err(UiError::NonFiniteValue {
                context: "slider min"
            })
        ));
        assert!(matches!(
            ui.slider("max", slider_rect, &mut value, 0.0, f32::INFINITY, true),
            Err(UiError::NonFiniteValue {
                context: "slider max"
            })
        ));
        assert!(matches!(
            ui.slider("range", slider_rect, &mut value, 1.0, 1.0, true),
            Err(UiError::InvalidRange {
                context: "slider range",
                ..
            })
        ));
        assert!(matches!(
            ui.slider("reverse", slider_rect, &mut value, 2.0, 1.0, true),
            Err(UiError::InvalidRange {
                context: "slider range",
                ..
            })
        ));
        let nan_rect = Rect {
            min: Vec2::new(f32::NAN, 0.0),
            max: Vec2::new(10.0, 10.0),
        };
        assert!(matches!(
            ui.slider("rect", nan_rect, &mut value, 0.0, 1.0, true),
            Err(UiError::NonFiniteValue { .. })
        ));
        let inverted = Rect {
            min: Vec2::new(10.0, 10.0),
            max: Vec2::new(5.0, 10.0),
        };
        assert!(matches!(
            ui.slider("inv", inverted, &mut value, 0.0, 1.0, true),
            Err(UiError::InvalidGeometry { .. })
        ));
        let empty = Rect {
            min: Vec2::new(10.0, 10.0),
            max: Vec2::new(10.0, 20.0),
        };
        assert!(matches!(
            ui.slider("empty", empty, &mut value, 0.0, 1.0, true),
            Err(UiError::InvalidGeometry { .. })
        ));
        assert_eq!(total_vertices(&ui), 0);
        ui.end_frame().unwrap();

        let mut high = 150.0;
        ui.begin_frame(&move_input(Vec2::new(0.0, 0.0))).unwrap();
        let clamped = ui
            .slider("high", slider_rect, &mut high, 0.0, 100.0, true)
            .unwrap();
        assert!(clamped.changed());
        assert_eq!(high, 100.0);
        assert_valid(&ui);
        ui.end_frame().unwrap();

        ui.begin_frame(&move_input(Vec2::new(0.0, 0.0))).unwrap();
        let stable = ui
            .slider("high", slider_rect, &mut high, 0.0, 100.0, true)
            .unwrap();
        assert!(!stable.changed());
        assert_eq!(high, 100.0);
        ui.end_frame().unwrap();

        let mut low = -5.0;
        ui.begin_frame(&move_input(Vec2::new(0.0, 0.0))).unwrap();
        let clamped_low = ui
            .slider("low", slider_rect, &mut low, 0.0, 10.0, true)
            .unwrap();
        assert!(clamped_low.changed());
        assert_eq!(low, 0.0);
        ui.end_frame().unwrap();
    }

    #[test]
    fn widgets_reject_invalid_rectangles() {
        let mut ui = Ui::with_default_theme();
        ui.begin_frame(&empty_input()).unwrap();
        let nan_rect = Rect {
            min: Vec2::new(f32::NAN, 0.0),
            max: Vec2::new(10.0, 10.0),
        };
        assert!(matches!(
            ui.button("nan", nan_rect, true),
            Err(UiError::NonFiniteValue { .. })
        ));
        let infinite_rect = Rect {
            min: Vec2::new(0.0, 0.0),
            max: Vec2::new(f32::INFINITY, 10.0),
        };
        assert!(matches!(
            ui.button("inf", infinite_rect, true),
            Err(UiError::NonFiniteValue { .. })
        ));
        let inverted = Rect {
            min: Vec2::new(10.0, 10.0),
            max: Vec2::new(5.0, 10.0),
        };
        assert!(matches!(
            ui.button("inv", inverted, true),
            Err(UiError::InvalidGeometry { .. })
        ));
        let mut value = false;
        assert!(matches!(
            ui.checkbox(
                "empty",
                Rect {
                    min: Vec2::ZERO,
                    max: Vec2::ZERO
                },
                &mut value,
                true
            ),
            Err(UiError::InvalidGeometry { .. })
        ));
        let mut slider_value = 0.5;
        assert!(matches!(
            ui.slider(
                "empty",
                Rect {
                    min: Vec2::ZERO,
                    max: Vec2::ZERO
                },
                &mut slider_value,
                0.0,
                1.0,
                true
            ),
            Err(UiError::InvalidGeometry { .. })
        ));
        assert_eq!(total_vertices(&ui), 0);
        assert_valid(&ui);
        ui.end_frame().unwrap();
    }

    #[test]
    fn slider_drag_uses_capture_and_clamps() {
        let mut ui = Ui::with_default_theme();
        let slider_rect = rect(100.0, 100.0, 200.0, 20.0);
        let mut value = 50.0;

        ui.begin_frame(&down_input(Vec2::new(100.0, 110.0)))
            .unwrap();
        let down = ui
            .slider("s", slider_rect, &mut value, 0.0, 100.0, true)
            .unwrap();
        assert!(down.pressed() && down.hovered() && down.focused() && down.changed());
        assert_eq!(value, 0.0);
        let capture = ui.memory().capture(PointerId::MOUSE).unwrap();
        assert_eq!(capture.widget, down.id);
        assert_valid(&ui);
        ui.end_frame().unwrap();

        ui.begin_frame(&move_input(Vec2::new(200.0, 110.0)))
            .unwrap();
        let middle = ui
            .slider("s", slider_rect, &mut value, 0.0, 100.0, true)
            .unwrap();
        assert!(middle.pressed() && middle.hovered() && middle.changed());
        assert_eq!(value, 50.0);
        ui.end_frame().unwrap();

        ui.begin_frame(&move_input(Vec2::new(500.0, 110.0)))
            .unwrap();
        let right = ui
            .slider("s", slider_rect, &mut value, 0.0, 100.0, true)
            .unwrap();
        assert!(right.pressed() && !right.hovered() && right.changed());
        assert_eq!(value, 100.0);
        ui.end_frame().unwrap();

        ui.begin_frame(&move_input(Vec2::new(0.0, 110.0))).unwrap();
        let left = ui
            .slider("s", slider_rect, &mut value, 0.0, 100.0, true)
            .unwrap();
        assert!(left.pressed() && !left.hovered() && left.changed());
        assert_eq!(value, 0.0);
        ui.end_frame().unwrap();

        ui.begin_frame(&up_input(Vec2::new(250.0, 110.0))).unwrap();
        let up = ui
            .slider("s", slider_rect, &mut value, 0.0, 100.0, true)
            .unwrap();
        assert!(!up.pressed() && up.focused() && up.changed() && !up.clicked());
        assert!((value - 75.0).abs() < 1.0e-4);
        assert!(ui.memory().capture(PointerId::MOUSE).is_none());
        assert_valid(&ui);
        ui.end_frame().unwrap();

        ui.begin_frame(&move_input(Vec2::new(250.0, 110.0)))
            .unwrap();
        let idle = ui
            .slider("s", slider_rect, &mut value, 0.0, 100.0, true)
            .unwrap();
        assert!(!idle.pressed() && !idle.changed());
        assert!((value - 75.0).abs() < 1.0e-4);
        ui.end_frame().unwrap();

        ui.begin_frame(&down_input(Vec2::new(50.0, 50.0))).unwrap();
        let outside = ui
            .slider("s", slider_rect, &mut value, 0.0, 100.0, true)
            .unwrap();
        assert!(!outside.pressed() && !outside.changed() && !outside.hovered());
        assert!((value - 75.0).abs() < 1.0e-4);
        assert!(ui.memory().capture(PointerId::MOUSE).is_none());
        ui.end_frame().unwrap();
    }

    #[test]
    fn slider_draws_track_fill_and_handle_states() {
        let theme = UiTheme::dark();
        let mut ui = Ui::new(theme.clone()).unwrap();
        let slider_rect = rect(10.0, 10.0, 200.0, 20.0);
        let mut value = 50.0;

        ui.begin_frame(&move_input(Vec2::new(0.0, 0.0))).unwrap();
        let normal = ui
            .slider("s", slider_rect, &mut value, 0.0, 100.0, true)
            .unwrap();
        assert!(!normal.hovered() && !normal.focused() && !normal.pressed());
        assert_eq!(total_vertices(&ui), 12);
        let vertices = &ui.draw_list().batches[0].vertices;
        assert_eq!(vertices[0].color, theme.colors.slider.track.normal);
        assert_eq!(vertices[4].color, theme.colors.slider.fill);
        assert_eq!(vertices[8].color, theme.colors.slider.thumb.normal);
        assert_eq!(vertices[4].pos, Vec2::new(10.0, 10.0));
        assert_eq!(vertices[6].pos.x, 110.0);
        assert_eq!(vertices[8].pos.x, 105.0);
        assert_eq!(vertices[10].pos.x, 115.0);
        assert_valid(&ui);
        ui.end_frame().unwrap();

        ui.begin_frame(&move_input(Vec2::new(50.0, 20.0))).unwrap();
        let hovered = ui
            .slider("s", slider_rect, &mut value, 0.0, 100.0, true)
            .unwrap();
        assert!(hovered.hovered() && !hovered.pressed() && !hovered.changed());
        let vertices = &ui.draw_list().batches[0].vertices;
        assert_eq!(vertices[0].color, theme.colors.slider.track.hover);
        assert_eq!(vertices[8].color, theme.colors.slider.thumb.hover);
        ui.end_frame().unwrap();

        ui.begin_frame(&down_input(Vec2::new(50.0, 20.0))).unwrap();
        let active = ui
            .slider("s", slider_rect, &mut value, 0.0, 100.0, true)
            .unwrap();
        assert!(active.pressed() && active.focused() && active.changed());
        assert_eq!(value, 20.0);
        assert_eq!(total_vertices(&ui), 28);
        let vertices = &ui.draw_list().batches[0].vertices;
        assert_eq!(vertices[0].color, theme.colors.slider.track.active);
        assert_eq!(vertices[8].color, theme.colors.slider.thumb.active);
        assert_valid(&ui);
        ui.end_frame().unwrap();

        ui.begin_frame(&up_input(Vec2::new(50.0, 20.0))).unwrap();
        let released = ui
            .slider("s", slider_rect, &mut value, 0.0, 100.0, true)
            .unwrap();
        assert!(!released.pressed() && released.focused());
        assert_eq!(value, 20.0);
        ui.end_frame().unwrap();
    }

    #[test]
    fn slider_keyboard_steps_and_disabled_policy() {
        let mut ui = Ui::with_default_theme();
        let slider_rect = rect(10.0, 10.0, 200.0, 20.0);
        let mut value = 50.0;

        ui.begin_frame(&empty_input()).unwrap();
        let _ = ui
            .slider("s", slider_rect, &mut value, 0.0, 100.0, true)
            .unwrap();
        ui.end_frame().unwrap();

        ui.begin_frame(&key_input(KeyCode::Tab, Modifiers::empty()))
            .unwrap();
        let focused = ui
            .slider("s", slider_rect, &mut value, 0.0, 100.0, true)
            .unwrap();
        assert!(focused.focused() && !focused.changed());
        assert_eq!(value, 50.0);
        ui.end_frame().unwrap();

        let mut expect = |key: KeyCode, expected: f32, changed: bool| {
            ui.begin_frame(&key_input(key, Modifiers::empty())).unwrap();
            let response = ui
                .slider("s", slider_rect, &mut value, 0.0, 100.0, true)
                .unwrap();
            assert!(response.focused() && !response.pressed());
            assert_eq!(response.changed(), changed);
            assert_eq!(value, expected);
            assert_valid(&ui);
            ui.end_frame().unwrap();
        };
        expect(KeyCode::ArrowRight, 51.0, true);
        expect(KeyCode::ArrowLeft, 50.0, true);
        expect(KeyCode::Home, 0.0, true);
        expect(KeyCode::End, 100.0, true);
        expect(KeyCode::ArrowRight, 100.0, false);
        expect(KeyCode::ArrowLeft, 99.0, true);

        let theme = UiTheme::dark();
        let mut disabled_ui = Ui::new(theme.clone()).unwrap();
        let mut disabled_value = 50.0;
        disabled_ui
            .begin_frame(&move_input(Vec2::new(50.0, 20.0)))
            .unwrap();
        let disabled = disabled_ui
            .slider("s", slider_rect, &mut disabled_value, 0.0, 100.0, false)
            .unwrap();
        assert!(disabled.disabled() && !disabled.hovered() && !disabled.focused());
        assert!(!disabled.pressed() && !disabled.changed());
        assert_eq!(disabled_value, 50.0);
        assert_eq!(total_vertices(&disabled_ui), 12);
        let vertices = &disabled_ui.draw_list().batches[0].vertices;
        assert_eq!(vertices[0].color, theme.colors.slider.track.disabled);
        assert_eq!(vertices[4].color, theme.colors.slider.thumb.disabled);
        assert_eq!(vertices[8].color, theme.colors.slider.thumb.disabled);
        assert_valid(&disabled_ui);
        disabled_ui.end_frame().unwrap();

        disabled_ui
            .begin_frame(&down_input(Vec2::new(50.0, 20.0)))
            .unwrap();
        let down = disabled_ui
            .slider("s", slider_rect, &mut disabled_value, 0.0, 100.0, false)
            .unwrap();
        assert!(!down.pressed() && !down.changed() && !down.focused());
        assert_eq!(disabled_value, 50.0);
        assert!(disabled_ui.memory().capture(PointerId::MOUSE).is_none());
        disabled_ui.end_frame().unwrap();

        disabled_ui
            .begin_frame(&key_input(KeyCode::Tab, Modifiers::empty()))
            .unwrap();
        let _ = disabled_ui
            .slider("s", slider_rect, &mut disabled_value, 0.0, 100.0, false)
            .unwrap();
        disabled_ui.end_frame().unwrap();
        disabled_ui
            .begin_frame(&key_input(KeyCode::ArrowRight, Modifiers::empty()))
            .unwrap();
        let keyed = disabled_ui
            .slider("s", slider_rect, &mut disabled_value, 0.0, 100.0, false)
            .unwrap();
        assert!(!keyed.focused() && !keyed.changed());
        assert_eq!(disabled_value, 50.0);
        disabled_ui.end_frame().unwrap();
    }

    #[test]
    fn slider_capture_blocks_other_widgets_and_recovers() {
        let mut ui = Ui::with_default_theme();
        let slider_rect = rect(10.0, 10.0, 200.0, 20.0);
        let button_rect = rect(300.0, 10.0, 100.0, 30.0);
        let check_rect = rect(300.0, 60.0, 20.0, 20.0);
        let mut value = 50.0;
        let mut checked = false;

        ui.begin_frame(&empty_input()).unwrap();
        let _ = ui
            .slider("s", slider_rect, &mut value, 0.0, 100.0, true)
            .unwrap();
        let _ = ui.button("b", button_rect, true).unwrap();
        let _ = ui.checkbox("c", check_rect, &mut checked, true).unwrap();
        ui.end_frame().unwrap();

        ui.begin_frame(&down_input(Vec2::new(60.0, 20.0))).unwrap();
        let drag = ui
            .slider("s", slider_rect, &mut value, 0.0, 100.0, true)
            .unwrap();
        assert!(drag.pressed());
        assert!((value - 25.0).abs() < 1.0e-4);
        ui.end_frame().unwrap();

        let over_button = base_input()
            .pointer_moved(PointerId::MOUSE, Vec2::new(350.0, 20.0))
            .unwrap()
            .pointer_down(
                PointerId::MOUSE,
                Vec2::new(350.0, 20.0),
                PointerButton::Primary,
                Modifiers::empty(),
            )
            .unwrap();
        ui.begin_frame(&over_button).unwrap();
        let slider = ui
            .slider("s", slider_rect, &mut value, 0.0, 100.0, true)
            .unwrap();
        let button = ui.button("b", button_rect, true).unwrap();
        assert!(slider.pressed() && slider.changed());
        assert_eq!(value, 100.0);
        assert!(!button.hovered() && !button.pressed() && !button.clicked());
        assert_valid(&ui);
        ui.end_frame().unwrap();

        ui.begin_frame(&up_input(Vec2::new(350.0, 20.0))).unwrap();
        let slider = ui
            .slider("s", slider_rect, &mut value, 0.0, 100.0, true)
            .unwrap();
        let button = ui.button("b", button_rect, true).unwrap();
        let checkbox = ui.checkbox("c", check_rect, &mut checked, true).unwrap();
        assert!(!slider.pressed());
        assert!(!button.clicked() && !button.pressed());
        assert!(!checkbox.clicked() && !checked);
        assert!(ui.memory().capture(PointerId::MOUSE).is_none());
        ui.end_frame().unwrap();

        let both = down_input(Vec2::new(310.0, 70.0))
            .pointer_up(
                PointerId::MOUSE,
                Vec2::new(310.0, 70.0),
                PointerButton::Primary,
                Modifiers::empty(),
            )
            .unwrap();
        ui.begin_frame(&both).unwrap();
        let _ = ui
            .slider("s", slider_rect, &mut value, 0.0, 100.0, true)
            .unwrap();
        let _ = ui.button("b", button_rect, true).unwrap();
        let checkbox = ui.checkbox("c", check_rect, &mut checked, true).unwrap();
        assert!(checkbox.clicked() && checkbox.changed() && checked);
        assert_valid(&ui);
        ui.end_frame().unwrap();
    }

    #[test]
    fn focus_loss_resets_pressed_and_drag_state() {
        let mut ui = Ui::with_default_theme();
        let button_rect = rect(10.0, 10.0, 100.0, 30.0);
        let slider_rect = rect(10.0, 50.0, 200.0, 20.0);
        let check_rect = rect(200.0, 10.0, 20.0, 20.0);
        let mut value = 50.0;
        let mut checked = false;

        ui.begin_frame(&down_input(Vec2::new(20.0, 20.0))).unwrap();
        let button = ui.button("b", button_rect, true).unwrap();
        assert!(button.pressed() && button.focused());
        ui.end_frame().unwrap();

        let lost = base_input()
            .pointer_moved(PointerId::MOUSE, Vec2::new(20.0, 20.0))
            .unwrap()
            .focus_lost();
        ui.begin_frame(&lost).unwrap();
        let button = ui.button("b", button_rect, true).unwrap();
        let _ = ui
            .slider("s", slider_rect, &mut value, 0.0, 100.0, true)
            .unwrap();
        let _ = ui.checkbox("c", check_rect, &mut checked, true).unwrap();
        assert!(!button.hovered() && !button.pressed() && !button.clicked());
        assert!(button.focused());
        assert_eq!(ui.memory().pressed(), None);
        assert!(ui.memory().capture(PointerId::MOUSE).is_none());
        assert_valid(&ui);
        ui.end_frame().unwrap();

        ui.begin_frame(&up_input(Vec2::new(20.0, 20.0))).unwrap();
        let after = ui.button("b", button_rect, true).unwrap();
        let slider = ui
            .slider("s", slider_rect, &mut value, 0.0, 100.0, true)
            .unwrap();
        assert!(after.hovered() && !after.clicked() && !after.pressed());
        assert!(!slider.pressed() && !slider.changed());
        assert_eq!(value, 50.0);
        ui.end_frame().unwrap();

        ui.begin_frame(&down_input(Vec2::new(60.0, 60.0))).unwrap();
        let drag = ui
            .slider("s", slider_rect, &mut value, 0.0, 100.0, true)
            .unwrap();
        assert!(drag.pressed() && drag.changed());
        assert!((value - 25.0).abs() < 1.0e-4);
        ui.end_frame().unwrap();

        let lost_drag = base_input()
            .pointer_moved(PointerId::MOUSE, Vec2::new(500.0, 60.0))
            .unwrap()
            .focus_lost();
        ui.begin_frame(&lost_drag).unwrap();
        let slider = ui
            .slider("s", slider_rect, &mut value, 0.0, 100.0, true)
            .unwrap();
        assert!(!slider.hovered() && !slider.pressed() && !slider.changed());
        assert_eq!(value, 25.0);
        assert!(ui.memory().capture(PointerId::MOUSE).is_none());
        assert_eq!(ui.memory().pressed(), None);
        ui.end_frame().unwrap();

        ui.begin_frame(&move_input(Vec2::new(110.0, 60.0))).unwrap();
        let recovered = ui
            .slider("s", slider_rect, &mut value, 0.0, 100.0, true)
            .unwrap();
        assert!(recovered.hovered() && !recovered.pressed() && !recovered.changed());
        assert_eq!(value, 25.0);
        assert_valid(&ui);
        ui.end_frame().unwrap();
    }

    #[test]
    fn id_stack_scopes_keys_detects_duplicates_and_rejects_underflow() {
        let mut ui = Ui::with_default_theme();
        let button_rect = rect(0.0, 0.0, 40.0, 20.0);
        assert!(matches!(
            ui.push_id(1),
            Err(UiError::InvalidFrameState { .. })
        ));
        assert!(matches!(
            ui.pop_id(),
            Err(UiError::InvalidFrameState { .. })
        ));

        ui.begin_frame(&empty_input()).unwrap();
        assert_eq!(ui.current_id().unwrap(), UiId::ROOT);
        let root_button = ui.button("same", button_rect, true).unwrap();
        ui.push_id(10).unwrap();
        assert_ne!(ui.current_id().unwrap(), UiId::ROOT);
        let scoped_a = ui.button("same", button_rect, true).unwrap();
        ui.push_id(20).unwrap();
        let scoped_b = ui.button("same", button_rect, true).unwrap();
        ui.pop_id().unwrap();
        ui.pop_id().unwrap();
        assert_eq!(ui.current_id().unwrap(), UiId::ROOT);
        assert!(matches!(ui.pop_id(), Err(UiError::IdStackUnderflow)));
        assert_ne!(root_button.id, scoped_a.id);
        assert_ne!(root_button.id, scoped_b.id);
        assert_ne!(scoped_a.id, scoped_b.id);
        let duplicate = ui.button("same", button_rect, true);
        assert!(matches!(
            duplicate,
            Err(UiError::DuplicateWidget(id)) if id == root_button.id
        ));
        assert_eq!(total_vertices(&ui), 12);
        assert_valid(&ui);
        ui.end_frame().unwrap();

        ui.begin_frame(&empty_input()).unwrap();
        let again = ui.button("same", button_rect, true).unwrap();
        assert_eq!(again.id, root_button.id);
        ui.push_id(10).unwrap();
        let again_scoped = ui.button("same", button_rect, true).unwrap();
        assert_eq!(again_scoped.id, scoped_a.id);
        ui.pop_id().unwrap();
        ui.end_frame().unwrap();
    }

    #[test]
    fn id_hashing_is_deterministic_and_depth_is_limited() {
        let button_rect = rect(5.0, 5.0, 30.0, 10.0);
        let mut first = Ui::with_default_theme();
        let mut second = Ui::with_default_theme();
        let mut first_ids = Vec::new();
        let mut second_ids = Vec::new();
        for _ in 0..2 {
            first.begin_frame(&move_input(Vec2::new(0.0, 0.0))).unwrap();
            let a = first.button("alpha", button_rect, true).unwrap();
            first.push_id(7).unwrap();
            let b = first.button("alpha", button_rect, true).unwrap();
            first.push_id(9).unwrap();
            let c = first.button("beta", button_rect, true).unwrap();
            first.pop_id().unwrap();
            first.pop_id().unwrap();
            let d = first.button("beta", button_rect, true).unwrap();
            first_ids.push((a.id, b.id, c.id, d.id));
            assert_valid(&first);
            first.end_frame().unwrap();

            second
                .begin_frame(&move_input(Vec2::new(0.0, 0.0)))
                .unwrap();
            let a = second.button("alpha", button_rect, true).unwrap();
            second.push_id(7).unwrap();
            let b = second.button("alpha", button_rect, true).unwrap();
            second.push_id(9).unwrap();
            let c = second.button("beta", button_rect, true).unwrap();
            second.pop_id().unwrap();
            second.pop_id().unwrap();
            let d = second.button("beta", button_rect, true).unwrap();
            second_ids.push((a.id, b.id, c.id, d.id));
            assert_valid(&second);
            second.end_frame().unwrap();
        }
        assert_eq!(first_ids, second_ids);
        assert_eq!(first_ids[0], first_ids[1]);
        assert_ne!(first_ids[0].0, first_ids[0].1);
        assert_ne!(first_ids[0].2, first_ids[0].3);

        let mut limited = Ui::with_default_theme();
        limited.begin_frame(&empty_input()).unwrap();
        for _ in 0..(MAX_ID_STACK_DEPTH - 1) {
            limited.push_id(1).unwrap();
        }
        assert!(matches!(
            limited.push_id(1),
            Err(UiError::LimitExceeded {
                kind: UiLimitKind::Widgets,
                ..
            })
        ));
        limited.end_frame().unwrap();
    }

    #[test]
    fn frame_lifecycle_capacity_and_rollback() {
        let mut ui = Ui::with_default_theme();
        let button_rect = rect(0.0, 0.0, 40.0, 20.0);
        assert!(matches!(
            ui.end_frame(),
            Err(UiError::InvalidFrameState { .. })
        ));
        assert!(matches!(
            ui.button("x", button_rect, true),
            Err(UiError::InvalidFrameState { .. })
        ));

        ui.begin_frame(&empty_input()).unwrap();
        assert!(ui.frame_active());
        let _ = ui.button("x", button_rect, true).unwrap();
        assert!(matches!(
            ui.begin_frame(&empty_input()),
            Err(UiError::InvalidFrameState { .. })
        ));
        assert!(ui.frame_active());
        assert_eq!(total_vertices(&ui), 4);
        assert_eq!(ui.current_id().unwrap(), UiId::ROOT);
        ui.end_frame().unwrap();
        assert!(!ui.frame_active());
        assert!(matches!(
            ui.end_frame(),
            Err(UiError::InvalidFrameState { .. })
        ));
        assert!(ui.draw_list().capacity() > 0);

        ui.begin_frame(&empty_input()).unwrap();
        assert!(ui.draw_list().is_empty());
        assert!(ui.draw_list().capacity() > 0);
        ui.end_frame().unwrap();

        ui.begin_frame(&empty_input()).unwrap();
        let _ = ui.button("r", button_rect, true).unwrap();
        ui.end_frame().unwrap();
        ui.memory_mut().rollback().unwrap();
        ui.begin_frame(&empty_input()).unwrap();
        let _ = ui.button("r", button_rect, true).unwrap();
        assert_valid(&ui);
        ui.end_frame().unwrap();

        let mut active = Ui::with_default_theme();
        active.begin_frame(&empty_input()).unwrap();
        let _ = active.button("a", button_rect, true).unwrap();
        active.memory_mut().rollback().unwrap();
        active.end_frame().unwrap();
        active.begin_frame(&empty_input()).unwrap();
        let _ = active.button("a", button_rect, true).unwrap();
        assert_valid(&active);
        active.end_frame().unwrap();
    }

    #[test]
    fn disappeared_focused_widget_does_not_keep_stale_focus_on_tab() {
        let mut ui = Ui::with_default_theme();
        let rect_a = Rect::new(Vec2::new(10.0, 10.0), Vec2::new(90.0, 40.0)).unwrap();
        let rect_b = Rect::new(Vec2::new(10.0, 60.0), Vec2::new(90.0, 90.0)).unwrap();

        ui.begin_frame(&empty_input()).unwrap();
        let _ = ui.button("a", rect_a, true).unwrap();
        let _ = ui.button("b", rect_b, true).unwrap();
        ui.end_frame().unwrap();

        ui.begin_frame(&key_input(KeyCode::Tab, Modifiers::empty()))
            .unwrap();
        let a2 = ui.button("a", rect_a, true).unwrap();
        let b2 = ui.button("b", rect_b, true).unwrap();
        assert!(a2.focused());
        assert!(!b2.focused());
        ui.end_frame().unwrap();

        // Frame without the focused widget: focus must not remain stale.
        ui.begin_frame(&empty_input()).unwrap();
        let _ = ui.button("b", rect_b, true).unwrap();
        ui.end_frame().unwrap();
        assert_eq!(ui.memory().focused(), None);

        // Tab should move through the actual current order, not revive stale id.
        ui.begin_frame(&key_input(KeyCode::Tab, Modifiers::empty()))
            .unwrap();
        let b3 = ui.button("b", rect_b, true).unwrap();
        assert!(b3.focused());
        assert_eq!(ui.memory().focused(), Some(b3.id));
        ui.end_frame().unwrap();
    }

    #[test]
    fn key_activation_uses_keydown_and_does_not_require_pointer() {
        let mut ui = Ui::with_default_theme();
        let rect = Rect::new(Vec2::new(10.0, 10.0), Vec2::new(90.0, 40.0)).unwrap();
        ui.begin_frame(&empty_input()).unwrap();
        let _ = ui.button("a", rect, true).unwrap();
        ui.end_frame().unwrap();

        ui.begin_frame(&key_input(KeyCode::Tab, Modifiers::empty()))
            .unwrap();
        let focused = ui.button("a", rect, true).unwrap();
        assert!(focused.focused());
        ui.end_frame().unwrap();

        // Enter activates focused widget; no pointer events.
        ui.begin_frame(&key_input(KeyCode::Enter, Modifiers::empty()))
            .unwrap();
        let activated = ui.button("a", rect, true).unwrap();
        assert!(activated.clicked());
        assert!(activated.focused());
        ui.end_frame().unwrap();

        // Space also activates focused widget.
        ui.begin_frame(&key_input(KeyCode::Space, Modifiers::empty()))
            .unwrap();
        let activated_space = ui.button("a", rect, true).unwrap();
        assert!(activated_space.clicked());
        ui.end_frame().unwrap();

        // Modifiers are currently not part of activation filtering (UiInput has no repeat flag).
        ui.begin_frame(&key_input(KeyCode::Enter, Modifiers::CTRL))
            .unwrap();
        let activated_ctrl = ui.button("a", rect, true).unwrap();
        assert!(activated_ctrl.clicked());
        ui.end_frame().unwrap();
    }
}
