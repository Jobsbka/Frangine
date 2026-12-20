//! Platform-neutral input state. Native adapters translate API events into this model.

use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ButtonState {
    Released,
    Pressed,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum InputEvent {
    Key { code: i32, state: ButtonState },
    MouseButton { code: i32, state: ButtonState },
    Cursor { x: f64, y: f64 },
    Scroll { x: f64, y: f64 },
    Focused(bool),
}

/// Platform API adapter for event queues (GLFW, SDL, or a native host loop).
pub trait InputBackend {
    fn poll_events(&mut self) -> Result<Vec<InputEvent>, String>;
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct InputSnapshot {
    pub keys_down: Vec<i32>,
    pub keys_pressed: Vec<i32>,
    pub keys_released: Vec<i32>,
    pub mouse_buttons_down: Vec<i32>,
    pub mouse_buttons_pressed: Vec<i32>,
    pub mouse_buttons_released: Vec<i32>,
    pub cursor: (f64, f64),
    pub scroll_delta: (f64, f64),
    pub focused: bool,
}

/// Consumes events once per frame and provides stable, sorted snapshots.
#[derive(Clone, Debug)]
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
    pub fn new() -> Self {
        Self::default()
    }

    pub fn poll<B: InputBackend>(&mut self, backend: &mut B) -> Result<InputSnapshot, String> {
        let events = backend.poll_events()?;
        Ok(self.update(events))
    }

    /// Apply event batch and return transitions for this frame. Invalid numeric event
    /// data is ignored, preventing NaN cursor/scroll state leaking into game logic.
    pub fn update<I>(&mut self, events: I) -> InputSnapshot
    where
        I: IntoIterator<Item = InputEvent>,
    {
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
                ),
                InputEvent::MouseButton { code, state } => transition(
                    &mut self.mouse_buttons,
                    code,
                    state,
                    &mut mouse_pressed,
                    &mut mouse_released,
                ),
                InputEvent::Cursor { x, y } if x.is_finite() && y.is_finite() => {
                    self.cursor = (x, y);
                }
                InputEvent::Scroll { x, y } if x.is_finite() && y.is_finite() => {
                    scroll.0 += x;
                    scroll.1 += y;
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
        InputSnapshot {
            keys_down: down_codes(&self.keys),
            keys_pressed,
            keys_released,
            mouse_buttons_down: down_codes(&self.mouse_buttons),
            mouse_buttons_pressed: mouse_pressed,
            mouse_buttons_released: mouse_released,
            cursor: self.cursor,
            scroll_delta: scroll,
            focused: self.focused,
        }
    }

    #[must_use]
    pub fn is_key_down(&self, code: i32) -> bool {
        self.keys.get(&code).copied().unwrap_or(false)
    }
    #[must_use]
    pub fn is_mouse_button_down(&self, code: i32) -> bool {
        self.mouse_buttons.get(&code).copied().unwrap_or(false)
    }
}

fn transition(
    states: &mut BTreeMap<i32, bool>,
    code: i32,
    state: ButtonState,
    pressed: &mut Vec<i32>,
    released: &mut Vec<i32>,
) {
    let was_down = states.get(&code).copied().unwrap_or(false);
    let is_down = state == ButtonState::Pressed;
    if was_down != is_down {
        states.insert(code, is_down);
        if is_down {
            pressed.push(code);
        } else {
            released.push(code);
        }
    }
}

fn release_all(states: &mut BTreeMap<i32, bool>, released: &mut Vec<i32>) {
    for (code, down) in states.iter_mut() {
        if *down {
            *down = false;
            released.push(*code);
        }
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
}
