//! Backend-independent UI layout and interaction primitives.

use std::fmt;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}
impl Rect {
    #[must_use]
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
pub enum UiError {
    InvalidGeometry,
    InvalidRange,
}
impl fmt::Display for UiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "UI error: {self:?}")
    }
}
impl std::error::Error for UiError {}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ButtonEvent {
    None,
    Pressed,
    Released,
    Clicked,
}

#[derive(Clone, Debug)]
pub struct Button {
    bounds: Rect,
    was_down: bool,
}
impl Button {
    pub fn new(bounds: Rect) -> Result<Self, UiError> {
        validate_rect(bounds)?;
        Ok(Self {
            bounds,
            was_down: false,
        })
    }
    #[must_use]
    pub fn bounds(&self) -> Rect {
        self.bounds
    }
    pub fn set_bounds(&mut self, bounds: Rect) -> Result<(), UiError> {
        validate_rect(bounds)?;
        self.bounds = bounds;
        Ok(())
    }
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
pub struct Slider {
    bounds: Rect,
    minimum: f32,
    maximum: f32,
    value: f32,
    dragging: bool,
}
impl Slider {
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
    pub fn value(&self) -> f32 {
        self.value
    }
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
pub enum LayoutDirection {
    Horizontal,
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
            LayoutDirection::Horizontal => cursor[0] += size[0] + spacing,
            LayoutDirection::Vertical => cursor[1] += size[1] + spacing,
        }
    }
    Ok(positions)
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
}
