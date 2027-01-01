//! Platform-neutral input state. Native adapters translate API events into this model.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;

/// Maximum number of input events processed per `update()` call.
pub const MAX_INPUT_EVENTS: usize = 65_536;
/// Maximum number of distinct key codes tracked simultaneously.
pub const MAX_TRACKED_KEYS: usize = 4_096;
/// Maximum number of distinct mouse button codes tracked simultaneously.
pub const MAX_TRACKED_MOUSE_BUTTONS: usize = 256;
/// Absolute bound for finite cursor/scroll coordinates accepted into state.
pub const MAX_COORDINATE_ABS: f64 = 1_000_000_000.0;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
/// State of a button in an input event.
pub enum ButtonState {
    /// Button was released.
    Released,
    /// Button was pressed.
    Pressed,
}

/// Normalized platform input event.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum InputEvent {
    /// Keyboard key state change.
    Key {
        /// Platform key code.
        code: i32,
        /// New button state.
        state: ButtonState,
    },
    /// Mouse button state change.
    MouseButton {
        /// Platform mouse button code.
        code: i32,
        /// New button state.
        state: ButtonState,
    },
    /// Cursor moved to window coordinates.
    Cursor {
        /// Horizontal position.
        x: f64,
        /// Vertical position.
        y: f64,
    },
    /// Scroll wheel delta.
    Scroll {
        /// Horizontal scroll delta.
        x: f64,
        /// Vertical scroll delta.
        y: f64,
    },
    /// Window focus state changed.
    Focused(bool),
}

/// Typed input validation/configuration error.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InputError {
    /// The event batch exceeds the configured per-frame limit.
    TooManyEvents {
        /// Number of events provided by the caller/backend.
        count: usize,
        /// Maximum accepted number of events.
        limit: usize,
    },
    /// The tracked key set would exceed the configured limit.
    TooManyTrackedKeys {
        /// Number of tracked keys after the rejected transition.
        count: usize,
        /// Maximum accepted number of tracked keys.
        limit: usize,
    },
    /// The tracked mouse-button set would exceed the configured limit.
    TooManyTrackedMouseButtons {
        /// Number of tracked mouse buttons after the rejected transition.
        count: usize,
        /// Maximum accepted number of tracked mouse buttons.
        limit: usize,
    },
    /// Backend event polling failed.
    Backend(String),
}

impl fmt::Display for InputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooManyEvents { count, limit } => write!(
                f,
                "слишком много событий ввода за кадр: {count} (лимит {limit})"
            ),
            Self::TooManyTrackedKeys { count, limit } => write!(
                f,
                "слишком много отслеживаемых клавиш: {count} (лимит {limit})"
            ),
            Self::TooManyTrackedMouseButtons { count, limit } => write!(
                f,
                "слишком много отслеживаемых кнопок мыши: {count} (лимит {limit})"
            ),
            Self::Backend(message) => write!(f, "ошибка источника ввода: {message}"),
        }
    }
}

impl Error for InputError {}

/// Platform API adapter for event queues (GLFW, SDL, or a native host loop).
pub trait InputBackend {
    /// Poll the backend event queue for the current frame.
    fn poll_events(&mut self) -> Result<Vec<InputEvent>, String>;
}

#[derive(Clone, Debug, PartialEq)]
/// Per-frame input snapshot with deterministic sorted key and button lists.
pub struct InputSnapshot {
    /// Key codes currently held down.
    pub keys_down: Vec<i32>,
    /// Key codes pressed this frame.
    pub keys_pressed: Vec<i32>,
    /// Key codes released this frame.
    pub keys_released: Vec<i32>,
    /// Mouse button codes currently held down.
    pub mouse_buttons_down: Vec<i32>,
    /// Mouse button codes pressed this frame.
    pub mouse_buttons_pressed: Vec<i32>,
    /// Mouse button codes released this frame.
    pub mouse_buttons_released: Vec<i32>,
    /// Cursor position in window logical coordinates.
    pub cursor: (f64, f64),
    /// Accumulated scroll delta for this frame.
    pub scroll_delta: (f64, f64),
    /// Whether the window currently has focus.
    pub focused: bool,
}

impl Default for InputSnapshot {
    fn default() -> Self {
        Self {
            keys_down: Vec::new(),
            keys_pressed: Vec::new(),
            keys_released: Vec::new(),
            mouse_buttons_down: Vec::new(),
            mouse_buttons_pressed: Vec::new(),
            mouse_buttons_released: Vec::new(),
            cursor: (0.0, 0.0),
            scroll_delta: (0.0, 0.0),
            focused: true,
        }
    }
}

impl InputSnapshot {
    #[must_use]
    /// Returns `true` when the key code is present in `keys_down`.
    pub fn is_key_down(&self, code: i32) -> bool {
        self.keys_down.binary_search(&code).is_ok()
    }

    #[must_use]
    /// Returns `true` when the key code was pressed during this frame.
    pub fn was_key_pressed(&self, code: i32) -> bool {
        self.keys_pressed.contains(&code)
    }

    #[must_use]
    /// Returns `true` when the key code was released during this frame.
    pub fn was_key_released(&self, code: i32) -> bool {
        self.keys_released.contains(&code)
    }

    #[must_use]
    /// Returns `true` when the mouse button is present in `mouse_buttons_down`.
    pub fn is_mouse_button_down(&self, code: i32) -> bool {
        self.mouse_buttons_down.binary_search(&code).is_ok()
    }

    #[must_use]
    /// Returns `true` when the mouse button was pressed during this frame.
    pub fn was_mouse_button_pressed(&self, code: i32) -> bool {
        self.mouse_buttons_pressed.contains(&code)
    }

    #[must_use]
    /// Returns `true` when the mouse button was released during this frame.
    pub fn was_mouse_button_released(&self, code: i32) -> bool {
        self.mouse_buttons_released.contains(&code)
    }
}

/// Consumes events once per frame and provides stable, sorted snapshots.
#[derive(Clone, Debug, PartialEq)]
pub struct InputState {
    keys: BTreeMap<i32, bool>,
    mouse_buttons: BTreeMap<i32, bool>,
    cursor: (f64, f64),
    focused: bool,
}

impl Default for InputState {
    fn default() -> Self {
        Self {
            keys: BTreeMap::new(),
            mouse_buttons: BTreeMap::new(),
            cursor: (0.0, 0.0),
            focused: true,
        }
    }
}

impl InputState {
    #[must_use]
    /// Create an input state with no held buttons and focus enabled.
    pub fn new() -> Self {
        Self::default()
    }

    /// Poll a backend and update state for this frame.
    pub fn poll<B: InputBackend>(&mut self, backend: &mut B) -> Result<InputSnapshot, String> {
        let events = backend.poll_events()?;
        self.update_checked(events).map_err(|err| err.to_string())
    }

    /// Poll a backend and update state for this frame, returning typed errors.
    pub fn poll_checked<B: InputBackend>(
        &mut self,
        backend: &mut B,
    ) -> Result<InputSnapshot, InputError> {
        let events = backend.poll_events().map_err(InputError::Backend)?;
        self.update_checked(events)
    }

    /// Apply event batch and return transitions for this frame.
    ///
    /// Invalid numeric event data is ignored (non-finite or out-of-bounds cursor/scroll),
    /// preventing NaN/Inf state from leaking into game logic. Excess events are capped to
    /// `MAX_INPUT_EVENTS` and excess new tracked codes are ignored deterministically.
    pub fn update<I>(&mut self, events: I) -> InputSnapshot
    where
        I: IntoIterator<Item = InputEvent>,
    {
        match self.update_checked(events) {
            Ok(snapshot) => snapshot,
            Err(_err) => {
                // `update_checked` currently only fails on hard batch-size validation.
                // Keep the legacy infallible API stable by returning a deterministic
                // snapshot of the unchanged state when validation rejects the batch.
                self.snapshot(Vec::new(), Vec::new(), Vec::new(), Vec::new(), (0.0, 0.0))
            }
        }
    }

    /// Apply event batch with typed validation.
    ///
    /// The batch is rejected before mutation when it exceeds `MAX_INPUT_EVENTS`.
    /// Invalid coordinates (non-finite or outside `MAX_COORDINATE_ABS`) are ignored.
    /// New key/button codes beyond tracking limits are ignored deterministically.
    pub fn update_checked<I>(&mut self, events: I) -> Result<InputSnapshot, InputError>
    where
        I: IntoIterator<Item = InputEvent>,
    {
        let events: Vec<InputEvent> = events.into_iter().collect();
        if events.len() > MAX_INPUT_EVENTS {
            return Err(InputError::TooManyEvents {
                count: events.len(),
                limit: MAX_INPUT_EVENTS,
            });
        }

        let mut keys_pressed = Vec::new();
        let mut keys_released = Vec::new();
        let mut mouse_pressed = Vec::new();
        let mut mouse_released = Vec::new();
        let mut scroll = (0.0, 0.0);

        for event in events {
            match event {
                InputEvent::Key { code, state } => transition(
                    &mut self.keys,
                    code,
                    state,
                    &mut keys_pressed,
                    &mut keys_released,
                    MAX_TRACKED_KEYS,
                ),
                InputEvent::MouseButton { code, state } => transition(
                    &mut self.mouse_buttons,
                    code,
                    state,
                    &mut mouse_pressed,
                    &mut mouse_released,
                    MAX_TRACKED_MOUSE_BUTTONS,
                ),
                InputEvent::Cursor { x, y } if is_valid_coordinate(x) && is_valid_coordinate(y) => {
                    self.cursor = (x, y);
                }
                InputEvent::Scroll { x, y } if is_valid_coordinate(x) && is_valid_coordinate(y) => {
                    scroll.0 = saturating_add_f64(scroll.0, x);
                    scroll.1 = saturating_add_f64(scroll.1, y);
                }
                InputEvent::Focused(focused) => {
                    self.focused = focused;
                    if !focused {
                        release_all(&mut self.keys, &mut keys_released);
                        release_all(&mut self.mouse_buttons, &mut mouse_released);
                    }
                }
                InputEvent::Cursor { .. } | InputEvent::Scroll { .. } => {}
            }
        }

        Ok(self.snapshot(
            keys_pressed,
            keys_released,
            mouse_pressed,
            mouse_released,
            scroll,
        ))
    }

    #[must_use]
    /// Whether a key code is currently held down.
    pub fn is_key_down(&self, code: i32) -> bool {
        self.keys.get(&code).copied().unwrap_or(false)
    }

    #[must_use]
    /// Whether a mouse button code is currently held down.
    pub fn is_mouse_button_down(&self, code: i32) -> bool {
        self.mouse_buttons.get(&code).copied().unwrap_or(false)
    }

    #[must_use]
    /// Current cursor position in window logical coordinates.
    pub fn cursor(&self) -> (f64, f64) {
        self.cursor
    }

    #[must_use]
    /// Whether the input state currently has focus.
    pub fn is_focused(&self) -> bool {
        self.focused
    }

    #[must_use]
    /// Number of currently tracked key entries.
    pub fn tracked_key_count(&self) -> usize {
        self.keys.len()
    }

    #[must_use]
    /// Number of currently tracked mouse-button entries.
    pub fn tracked_mouse_button_count(&self) -> usize {
        self.mouse_buttons.len()
    }

    /// Reset all transient state to defaults.
    pub fn clear(&mut self) {
        self.keys.clear();
        self.mouse_buttons.clear();
        self.cursor = (0.0, 0.0);
        self.focused = true;
    }

    fn snapshot(
        &self,
        keys_pressed: Vec<i32>,
        keys_released: Vec<i32>,
        mouse_buttons_pressed: Vec<i32>,
        mouse_buttons_released: Vec<i32>,
        scroll_delta: (f64, f64),
    ) -> InputSnapshot {
        InputSnapshot {
            keys_down: down_codes(&self.keys),
            keys_pressed,
            keys_released,
            mouse_buttons_down: down_codes(&self.mouse_buttons),
            mouse_buttons_pressed,
            mouse_buttons_released,
            cursor: self.cursor,
            scroll_delta,
            focused: self.focused,
        }
    }
}

fn is_valid_coordinate(value: f64) -> bool {
    value.is_finite() && value.abs() <= MAX_COORDINATE_ABS
}

fn saturating_add_f64(a: f64, b: f64) -> f64 {
    let sum = a + b;
    if sum.is_finite() {
        // Both bounds are finite constants, so `clamp` matches the explicit
        // range checks used for the non-finite fallbacks below.
        sum.clamp(-MAX_COORDINATE_ABS, MAX_COORDINATE_ABS)
    } else if sum.is_sign_negative() {
        -MAX_COORDINATE_ABS
    } else {
        MAX_COORDINATE_ABS
    }
}

fn transition(
    states: &mut BTreeMap<i32, bool>,
    code: i32,
    state: ButtonState,
    pressed: &mut Vec<i32>,
    released: &mut Vec<i32>,
    max_tracked: usize,
) {
    let was_down = states.get(&code).copied().unwrap_or(false);
    let is_down = state == ButtonState::Pressed;
    if was_down == is_down {
        return;
    }

    if is_down {
        if !was_down && !states.contains_key(&code) && states.len() >= max_tracked {
            // Deterministically ignore new tracked codes beyond the limit.
            return;
        }
        states.insert(code, true);
        pressed.push(code);
    } else {
        // Remove released entries to prevent unbounded growth from transient codes.
        states.remove(&code);
        released.push(code);
    }
}

fn release_all(states: &mut BTreeMap<i32, bool>, released: &mut Vec<i32>) {
    let codes: Vec<i32> = states
        .iter()
        .filter_map(|(code, down)| (*down).then_some(*code))
        .collect();
    for code in codes {
        states.remove(&code);
        released.push(code);
    }
}

fn down_codes(states: &BTreeMap<i32, bool>) -> Vec<i32> {
    states
        .iter()
        .filter_map(|(code, down)| (*down).then_some(*code))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct TestBackend {
        events: Vec<InputEvent>,
        fail: Option<String>,
    }

    impl InputBackend for TestBackend {
        fn poll_events(&mut self) -> Result<Vec<InputEvent>, String> {
            if let Some(message) = &self.fail {
                return Err(message.clone());
            }
            Ok(std::mem::take(&mut self.events))
        }
    }

    #[test]
    fn event_edges_and_focus_loss_are_consistent() {
        let mut input = InputState::new();
        let first = input.update([
            InputEvent::Key {
                code: 65,
                state: ButtonState::Pressed,
            },
            InputEvent::Cursor { x: 20.0, y: 10.0 },
        ]);
        assert_eq!(first.keys_pressed, vec![65]);
        assert_eq!(first.cursor, (20.0, 10.0));
        let second = input.update([InputEvent::Focused(false)]);
        assert_eq!(second.keys_released, vec![65]);
        assert_eq!(second.keys_down, Vec::<i32>::new());
        assert!(!input.is_key_down(65));
    }

    #[test]
    fn ignores_non_finite_pointer_events() {
        let mut input = InputState::new();
        let snapshot = input.update([
            InputEvent::Cursor {
                x: f64::NAN,
                y: f64::INFINITY,
            },
            InputEvent::Scroll {
                x: f64::NAN,
                y: 1.0,
            },
        ]);
        assert_eq!(snapshot.cursor, (0.0, 0.0));
        assert_eq!(snapshot.scroll_delta, (0.0, 0.0));
    }

    #[test]
    fn rejects_too_many_events_with_typed_error() {
        let mut input = InputState::new();
        let events = vec![InputEvent::Scroll { x: 1.0, y: 0.0 }; MAX_INPUT_EVENTS + 1];
        let err = input.update_checked(events).unwrap_err();
        assert_eq!(
            err,
            InputError::TooManyEvents {
                count: MAX_INPUT_EVENTS + 1,
                limit: MAX_INPUT_EVENTS,
            }
        );
        assert!(err.to_string().contains("слишком много событий ввода"));
    }

    #[test]
    fn poll_checked_maps_backend_error() {
        let mut input = InputState::new();
        let mut backend = TestBackend {
            events: Vec::new(),
            fail: Some("backend down".to_owned()),
        };
        let err = input.poll_checked(&mut backend).unwrap_err();
        assert_eq!(err, InputError::Backend("backend down".to_owned()));
        let err = input.poll(&mut backend).unwrap_err();
        assert!(err.contains("backend down"));
    }

    #[test]
    fn ignores_out_of_bounds_coordinates_and_keeps_state() {
        let mut input = InputState::new();
        let _ = input.update([InputEvent::Cursor { x: 5.0, y: -6.0 }]);
        let snapshot = input.update([
            InputEvent::Cursor {
                x: MAX_COORDINATE_ABS + 1.0,
                y: 0.0,
            },
            InputEvent::Scroll {
                x: 0.0,
                y: -MAX_COORDINATE_ABS - 1.0,
            },
        ]);
        assert_eq!(snapshot.cursor, (5.0, -6.0));
        assert_eq!(snapshot.scroll_delta, (0.0, 0.0));
    }

    #[test]
    fn scroll_accumulation_saturates_deterministically() {
        let mut input = InputState::new();
        let snapshot = input.update([
            InputEvent::Scroll {
                x: MAX_COORDINATE_ABS,
                y: -MAX_COORDINATE_ABS,
            },
            InputEvent::Scroll {
                x: MAX_COORDINATE_ABS,
                y: -MAX_COORDINATE_ABS,
            },
        ]);
        assert_eq!(
            snapshot.scroll_delta,
            (MAX_COORDINATE_ABS, -MAX_COORDINATE_ABS)
        );
    }

    #[test]
    fn tracked_key_limit_ignores_new_keys_but_keeps_existing() {
        let mut input = InputState::new();
        let events: Vec<InputEvent> = (0..MAX_TRACKED_KEYS)
            .map(|index| InputEvent::Key {
                code: index as i32,
                state: ButtonState::Pressed,
            })
            .collect();
        let snapshot = input.update_checked(events).unwrap();
        assert_eq!(snapshot.keys_pressed.len(), MAX_TRACKED_KEYS);
        assert_eq!(input.tracked_key_count(), MAX_TRACKED_KEYS);

        let snapshot = input
            .update_checked([
                InputEvent::Key {
                    code: 999_999,
                    state: ButtonState::Pressed,
                },
                InputEvent::Key {
                    code: 0,
                    state: ButtonState::Released,
                },
            ])
            .unwrap();
        assert!(snapshot.keys_pressed.is_empty());
        assert_eq!(snapshot.keys_released, vec![0]);
        assert!(!input.is_key_down(999_999));
        assert!(!input.is_key_down(0));
        assert_eq!(input.tracked_key_count(), MAX_TRACKED_KEYS - 1);
    }

    #[test]
    fn tracked_mouse_button_limit_ignores_new_buttons() {
        let mut input = InputState::new();
        let events: Vec<InputEvent> = (0..MAX_TRACKED_MOUSE_BUTTONS)
            .map(|index| InputEvent::MouseButton {
                code: index as i32,
                state: ButtonState::Pressed,
            })
            .collect();
        let _ = input.update_checked(events).unwrap();
        let snapshot = input
            .update_checked([InputEvent::MouseButton {
                code: 10_000,
                state: ButtonState::Pressed,
            }])
            .unwrap();
        assert!(snapshot.mouse_buttons_pressed.is_empty());
        assert!(!input.is_mouse_button_down(10_000));
        assert_eq!(
            input.tracked_mouse_button_count(),
            MAX_TRACKED_MOUSE_BUTTONS
        );
    }

    #[test]
    fn release_removes_entries_and_prevents_map_growth() {
        let mut input = InputState::new();
        for code in 0..256 {
            let _ = input.update([
                InputEvent::Key {
                    code,
                    state: ButtonState::Pressed,
                },
                InputEvent::Key {
                    code,
                    state: ButtonState::Released,
                },
            ]);
        }
        assert_eq!(input.tracked_key_count(), 0);
        assert!(!input.is_key_down(42));
    }

    #[test]
    fn duplicate_transitions_do_not_create_edges() {
        let mut input = InputState::new();
        let first = input.update([
            InputEvent::Key {
                code: 10,
                state: ButtonState::Pressed,
            },
            InputEvent::Key {
                code: 10,
                state: ButtonState::Pressed,
            },
        ]);
        assert_eq!(first.keys_pressed, vec![10]);
        let second = input.update([InputEvent::Key {
            code: 10,
            state: ButtonState::Pressed,
        }]);
        assert!(second.keys_pressed.is_empty());
        let third = input.update([
            InputEvent::Key {
                code: 10,
                state: ButtonState::Released,
            },
            InputEvent::Key {
                code: 10,
                state: ButtonState::Released,
            },
        ]);
        assert_eq!(third.keys_released, vec![10]);
        assert!(input
            .update([InputEvent::Key {
                code: 10,
                state: ButtonState::Released,
            }])
            .keys_released
            .is_empty());
    }

    #[test]
    fn mouse_button_edges_and_snapshot_helpers_work() {
        let mut input = InputState::new();
        let snapshot = input.update([
            InputEvent::MouseButton {
                code: 1,
                state: ButtonState::Pressed,
            },
            InputEvent::MouseButton {
                code: 2,
                state: ButtonState::Pressed,
            },
        ]);
        assert_eq!(snapshot.mouse_buttons_down, vec![1, 2]);
        assert!(snapshot.is_mouse_button_down(1));
        assert!(snapshot.was_mouse_button_pressed(2));
        assert!(!snapshot.was_mouse_button_released(2));
        let snapshot = input.update([InputEvent::MouseButton {
            code: 1,
            state: ButtonState::Released,
        }]);
        assert!(snapshot.was_mouse_button_released(1));
        assert!(!snapshot.is_mouse_button_down(1));
        assert!(input.is_mouse_button_down(2));
    }

    #[test]
    fn snapshot_key_helpers_are_consistent() {
        let mut input = InputState::new();
        let snapshot = input.update([InputEvent::Key {
            code: -5,
            state: ButtonState::Pressed,
        }]);
        assert!(snapshot.is_key_down(-5));
        assert!(snapshot.was_key_pressed(-5));
        assert!(!snapshot.was_key_released(-5));
        assert!(!snapshot.is_key_down(99));
    }

    #[test]
    fn clear_resets_state_deterministically() {
        let mut input = InputState::new();
        let _ = input.update([
            InputEvent::Key {
                code: 1,
                state: ButtonState::Pressed,
            },
            InputEvent::Cursor { x: 9.0, y: 8.0 },
            InputEvent::Focused(false),
        ]);
        input.clear();
        let snapshot = input.update(std::iter::empty());
        assert_eq!(snapshot, InputSnapshot::default());
        assert_eq!(input.cursor(), (0.0, 0.0));
        assert!(input.is_focused());
        assert_eq!(input.tracked_key_count(), 0);
        assert_eq!(input.tracked_mouse_button_count(), 0);
    }

    #[test]
    fn deterministic_sequences_produce_identical_snapshots() {
        let sequence = vec![
            InputEvent::Key {
                code: 3,
                state: ButtonState::Pressed,
            },
            InputEvent::MouseButton {
                code: 0,
                state: ButtonState::Pressed,
            },
            InputEvent::Cursor { x: 10.0, y: 20.0 },
            InputEvent::Scroll { x: 1.0, y: -2.0 },
            InputEvent::Key {
                code: 3,
                state: ButtonState::Released,
            },
        ];
        let mut a = InputState::new();
        let mut b = InputState::new();
        let snap_a = a.update_checked(sequence.clone()).unwrap();
        let snap_b = b.update_checked(sequence).unwrap();
        assert_eq!(snap_a, snap_b);
        assert_eq!(a, b);
    }

    #[test]
    fn focus_loss_releases_keys_and_mouse_buttons() {
        let mut input = InputState::new();
        let _ = input.update([
            InputEvent::Key {
                code: 7,
                state: ButtonState::Pressed,
            },
            InputEvent::MouseButton {
                code: 0,
                state: ButtonState::Pressed,
            },
        ]);
        let snapshot = input.update([InputEvent::Focused(false)]);
        assert_eq!(snapshot.keys_released, vec![7]);
        assert_eq!(snapshot.mouse_buttons_released, vec![0]);
        assert!(!snapshot.focused);
        assert!(snapshot.keys_down.is_empty());
        assert!(snapshot.mouse_buttons_down.is_empty());
        assert_eq!(input.tracked_key_count(), 0);
        assert_eq!(input.tracked_mouse_button_count(), 0);
    }

    #[test]
    fn update_legacy_api_rejects_oversized_batch_without_mutation() {
        let mut input = InputState::new();
        let _ = input.update([InputEvent::Key {
            code: 1,
            state: ButtonState::Pressed,
        }]);
        let events = vec![
            InputEvent::Key {
                code: 2,
                state: ButtonState::Pressed,
            };
            MAX_INPUT_EVENTS + 1
        ];
        let snapshot = input.update(events);
        assert_eq!(snapshot.keys_down, vec![1]);
        assert!(snapshot.keys_pressed.is_empty());
        assert!(input.is_key_down(1));
        assert!(!input.is_key_down(2));
    }

    #[test]
    fn benchmark_smoke_input_update_is_deterministic() {
        fn run() -> (u64, usize, usize) {
            let mut input = InputState::new();
            let mut checksum: u64 = 0xcbf2_9ce4_8422_2325;
            for frame in 0..2_000_u64 {
                let code = (frame % 64) as i32;
                let snapshot = input.update([
                    InputEvent::Cursor {
                        x: frame as f64,
                        y: (frame * 2) as f64,
                    },
                    InputEvent::Scroll { x: 0.1, y: -0.1 },
                    InputEvent::Key {
                        code,
                        state: ButtonState::Pressed,
                    },
                    InputEvent::MouseButton {
                        code: (frame % 8) as i32,
                        state: ButtonState::Pressed,
                    },
                    InputEvent::MouseButton {
                        code: (frame % 8) as i32,
                        state: ButtonState::Released,
                    },
                    InputEvent::Key {
                        code,
                        state: ButtonState::Released,
                    },
                ]);
                checksum = checksum
                    .wrapping_mul(131)
                    .wrapping_add(snapshot.keys_down.len() as u64);
                checksum = checksum
                    .wrapping_mul(131)
                    .wrapping_add(snapshot.mouse_buttons_down.len() as u64);
                checksum = checksum.wrapping_mul(131).wrapping_add(
                    snapshot.scroll_delta.0.to_bits() ^ snapshot.scroll_delta.1.to_bits(),
                );
                checksum = checksum
                    .wrapping_mul(131)
                    .wrapping_add(snapshot.cursor.0.to_bits());
                checksum = checksum
                    .wrapping_mul(131)
                    .wrapping_add(snapshot.cursor.1.to_bits());
            }
            (
                checksum,
                input.tracked_key_count(),
                input.tracked_mouse_button_count(),
            )
        }

        let first = run();
        let second = run();
        assert_eq!(first, second);
        assert_eq!(first.1, 0);
        assert_eq!(first.2, 0);
        assert_ne!(first.0, 0);
    }
}
