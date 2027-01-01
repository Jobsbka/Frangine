//! Backend-independent UI core shared by the editor, HUD, and node-graph frontends.
//!
//! The module is deliberately free of platform and renderer dependencies. It owns the
//! normalized input model, deterministic widget identity, retained frame memory, hit
//! routing, draw-list construction, and theme tokens. Frontends translate native events
//! into [`UiInput`] and submit the resulting [`UiDrawList`] to their own renderer.
//!
//! Everything here is safe, allocation-conscious, and checked: geometry rejects
//! non-finite values, draw buffers enforce configurable limits, and fallible operations
//! return typed [`UiError`] values instead of panicking.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::{Add, AddAssign, BitAnd, BitOr, BitOrAssign, Div, Mul, Neg, Sub, SubAssign};

use crate::json::{self, Value as JsonValue};

// ---------------------------------------------------------------------------
// Errors and limits
// ---------------------------------------------------------------------------

/// Identifies which draw-list budget was exceeded.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum UiLimitKind {
    /// Batch count limit.
    Batches,
    /// Vertices per batch limit.
    VerticesPerBatch,
    /// Indices per batch limit.
    IndicesPerBatch,
    /// Total vertex limit.
    TotalVertices,
    /// Total index limit.
    TotalIndices,
    /// Texture count limit.
    Textures,
    /// Widget count limit.
    Widgets,
    /// Layer count limit.
    Layers,
}

/// Typed errors produced by the UI core.
#[derive(Clone, Debug, PartialEq)]
pub enum UiError {
    /// A floating-point value was NaN or infinite where a finite value is required.
    NonFiniteValue {
        /// Name of the operation or field that received the value.
        context: &'static str,
    },
    /// A rectangle, quad, or other geometric value failed validation.
    InvalidGeometry {
        /// Name of the invalid geometry operation.
        context: &'static str,
    },
    /// A numeric range was empty, negative, or otherwise unusable.
    InvalidRange {
        /// Name of the range operation or field.
        context: &'static str,
        /// Invalid range value.
        value: f32,
    },
    /// Checked integer arithmetic overflowed.
    ArithmeticOverflow(&'static str),
    /// A draw-list or routing budget was exceeded.
    LimitExceeded {
        /// Kind of limit that was exceeded.
        kind: UiLimitKind,
        /// Requested count.
        requested: usize,
        /// Configured maximum count.
        limit: usize,
    },
    /// [`IdStack::pop`](crate::ui_core::IdStack::pop) was called on the stack root.
    IdStackUnderflow,
    /// [`IdStack::current`](crate::ui_core::IdStack::current) was called on an empty stack.
    IdStackEmpty,
    /// A widget was registered in a layer that was never defined.
    UnknownLayer(LayerId),
    /// The same widget id was registered twice in one frame.
    DuplicateWidget(UiId),
    /// A layer id was defined twice.
    DuplicateLayer(LayerId),
    /// A frame operation was attempted outside the `begin`/`end` frame lifecycle.
    InvalidFrameState {
        /// Expected frame lifecycle state.
        expected: &'static str,
        /// Actual frame lifecycle state.
        actual: &'static str,
    },
    /// Theme serialization or deserialization failed.
    Serialization(String),
}

impl fmt::Display for UiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteValue { context } => {
                write!(f, "неконечное значение в {context}")
            }
            Self::InvalidGeometry { context } => write!(f, "недопустимая геометрия в {context}"),
            Self::InvalidRange { context, value } => {
                write!(f, "недопустимый диапазон в {context}: {value}")
            }
            Self::ArithmeticOverflow(context) => {
                write!(f, "арифметическое переполнение в {context}")
            }
            Self::LimitExceeded {
                kind,
                requested,
                limit,
            } => write!(
                f,
                "превышен лимит {kind:?}: запрошено {requested}, лимит {limit}"
            ),
            Self::IdStackUnderflow => f.write_str("опустошение стека идентификаторов UI"),
            Self::IdStackEmpty => f.write_str("стек идентификаторов UI пуст"),
            Self::UnknownLayer(id) => write!(f, "неизвестный слой UI {}", id.get()),
            Self::DuplicateWidget(id) => write!(f, "повторяющийся ID виджета {}", id.get()),
            Self::DuplicateLayer(id) => write!(f, "повторяющийся слой UI {}", id.get()),
            Self::InvalidFrameState { expected, actual } => {
                write!(
                    f,
                    "недопустимое состояние кадра UI: ожидалось {expected}, получено {actual}"
                )
            }
            Self::Serialization(message) => write!(f, "ошибка сериализации UI: {message}"),
        }
    }
}

impl std::error::Error for UiError {}

impl From<json::JsonError> for UiError {
    fn from(error: json::JsonError) -> Self {
        Self::Serialization(error.to_string())
    }
}

fn ensure_finite(values: &[f32], context: &'static str) -> Result<(), UiError> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(UiError::NonFiniteValue { context })
    }
}

// ---------------------------------------------------------------------------
// Widget identity
// ---------------------------------------------------------------------------

/// Stable, deterministic widget identity.
///
/// Ids are derived from a parent id and a caller-supplied seed with a stable mixing
/// function, so a widget keeps the same id across frames and platforms as long as its
/// position in the widget hierarchy is unchanged. Use [`UiId::named`] for explicit
/// string keys and [`UiId::new`] only for externally managed ids.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct UiId(u64);

impl UiId {
    /// Root id. Zero is reserved for the hierarchy root and is never produced by `derive`.
    pub const ROOT: Self = Self(0);

    /// Wrap a raw id. Prefer [`UiId::derive`] or [`UiId::named`] in widget code.
    #[must_use]
    pub const fn new(raw: u64) -> Self {
        Self(raw)
    }

    /// Return the raw id.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// Derive a child id from `parent` and `seed`.
    ///
    /// The derivation is deterministic and order-independent: sibling order changes do
    /// not change the derived ids, while changing the parent or seed does.
    #[must_use]
    pub fn derive(parent: UiId, seed: u64) -> Self {
        let mixed = splitmix64(parent.0 ^ splitmix64(seed ^ 0x9E37_79B9_7F4A_7C15));
        Self(mixed | 1)
    }

    /// Derive an id from an explicit, human-readable key such as `"editor.file_button"`.
    #[must_use]
    pub fn named(key: &str) -> Self {
        Self(hash_bytes(key.as_bytes()) | 1)
    }

    /// Alias for [`UiId::derive`] with the argument order used by layout helpers.
    #[must_use]
    pub fn from_parts(parent: UiId, seed: u64) -> Self {
        Self::derive(parent, seed)
    }
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut hash = 0xCBF2_9CE4_8422_2325u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    splitmix64(hash)
}

/// Hierarchical id scope used while building a widget tree.
///
/// The stack always contains at least the root until [`IdStack::clear`] is called.
/// [`IdStack::push`] derives the new id from the current top, which keeps ids stable
/// when sibling order changes and distinct when the hierarchy changes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct IdStack {
    ids: Vec<UiId>,
}

impl IdStack {
    /// Create a stack whose only entry is `root`.
    #[must_use]
    pub fn new(root: UiId) -> Self {
        Self { ids: vec![root] }
    }

    /// Create a stack rooted at [`UiId::ROOT`].
    #[must_use]
    pub fn root() -> Self {
        Self::new(UiId::ROOT)
    }

    /// Derive a child id from the current top and push it. Returns the new id.
    #[must_use]
    pub fn push(&mut self, seed: u64) -> UiId {
        let parent = *self.ids.last().unwrap_or(&UiId::ROOT);
        let id = UiId::derive(parent, seed);
        self.ids.push(id);
        id
    }

    /// Push an explicit id. Useful for widgets owned by a stable external key.
    #[must_use]
    pub fn push_explicit(&mut self, id: UiId) -> UiId {
        self.ids.push(id);
        id
    }

    /// Pop the top id. The root cannot be popped.
    pub fn pop(&mut self) -> Result<UiId, UiError> {
        if self.ids.len() <= 1 {
            return Err(UiError::IdStackUnderflow);
        }
        Ok(self.ids.pop().unwrap_or(UiId::ROOT))
    }

    /// Pop `count` ids, never removing the root.
    pub fn pop_n(&mut self, count: usize) -> Result<(), UiError> {
        let available = self.ids.len().saturating_sub(1);
        if count > available {
            return Err(UiError::IdStackUnderflow);
        }
        let remaining = self.ids.len() - count;
        self.ids.truncate(remaining);
        Ok(())
    }

    /// Return the current top id.
    pub fn current(&self) -> Result<UiId, UiError> {
        self.ids.last().copied().ok_or(UiError::IdStackEmpty)
    }

    /// Alias for [`IdStack::current`].
    pub fn top(&self) -> Result<UiId, UiError> {
        self.current()
    }

    /// Number of ids currently on the stack.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Whether the stack has no entries at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// The current id chain, root first.
    #[must_use]
    pub fn chain(&self) -> &[UiId] {
        &self.ids
    }

    /// Derive a child id from the current top without pushing it.
    pub fn child(&self, seed: u64) -> Result<UiId, UiError> {
        Ok(UiId::derive(self.current()?, seed))
    }

    /// Remove every id, including the root.
    pub fn clear(&mut self) {
        self.ids.clear();
    }

    /// Reset the stack to a single [`UiId::ROOT`] entry.
    pub fn reset(&mut self) {
        self.ids.clear();
        self.ids.push(UiId::ROOT);
    }
}

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

/// A 2D point or size in logical (pre-scale) pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec2 {
    /// Horizontal component.
    pub x: f32,
    /// Vertical component.
    pub y: f32,
}

impl Vec2 {
    /// The zero vector.
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    /// Create a vector without validation. Use [`Vec2::try_new`] for untrusted values.
    #[must_use]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    /// Create a vector, rejecting NaN and infinity.
    pub fn try_new(x: f32, y: f32) -> Result<Self, UiError> {
        ensure_finite(&[x, y], "vec2")?;
        Ok(Self { x, y })
    }

    /// Whether both components are finite.
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }

    /// Squared length.
    #[must_use]
    pub fn length_squared(self) -> f32 {
        self.x * self.x + self.y * self.y
    }

    /// Euclidean length.
    #[must_use]
    pub fn length(self) -> f32 {
        self.length_squared().sqrt()
    }

    /// Return a unit-length copy, or an error for a degenerate vector.
    pub fn normalized(self) -> Result<Self, UiError> {
        let length = self.length();
        if !length.is_finite() || length <= f32::EPSILON {
            return Err(UiError::InvalidGeometry {
                context: "vector normalization",
            });
        }
        Ok(self * (1.0 / length))
    }

    /// Component-wise minimum.
    #[must_use]
    pub fn min(self, other: Self) -> Self {
        Self::new(self.x.min(other.x), self.y.min(other.y))
    }

    /// Component-wise maximum.
    #[must_use]
    pub fn max(self, other: Self) -> Self {
        Self::new(self.x.max(other.x), self.y.max(other.y))
    }

    /// Clamp each component into `min..=max`.
    #[must_use]
    pub fn clamp(self, min: Self, max: Self) -> Self {
        Self::new(self.x.max(min.x).min(max.x), self.y.max(min.y).min(max.y))
    }

    /// Dot product.
    #[must_use]
    pub fn dot(self, other: Self) -> f32 {
        self.x * other.x + self.y * other.y
    }

    /// Linear interpolation towards `target`.
    #[must_use]
    pub fn lerp(self, target: Self, t: f32) -> Self {
        self + (target - self) * t
    }

    /// Convert logical units to physical pixels.
    pub fn to_physical(self, pixels_per_point: f32) -> Result<Self, UiError> {
        scale_pixels_per_point(self, pixels_per_point)
    }

    /// Convert physical pixels to logical units.
    pub fn to_logical(self, pixels_per_point: f32) -> Result<Self, UiError> {
        divide_pixels_per_point(self, pixels_per_point)
    }
}

impl Add for Vec2 {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y)
    }
}

impl AddAssign for Vec2 {
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
    }
}

impl Sub for Vec2 {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y)
    }
}

impl SubAssign for Vec2 {
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
    }
}

impl Mul for Vec2 {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        Self::new(self.x * rhs.x, self.y * rhs.y)
    }
}

impl Mul<f32> for Vec2 {
    type Output = Self;

    fn mul(self, rhs: f32) -> Self {
        Self::new(self.x * rhs, self.y * rhs)
    }
}

impl Mul<Vec2> for f32 {
    type Output = Vec2;

    fn mul(self, rhs: Vec2) -> Vec2 {
        rhs * self
    }
}

impl Div<f32> for Vec2 {
    type Output = Self;

    fn div(self, rhs: f32) -> Self {
        Self::new(self.x / rhs, self.y / rhs)
    }
}

impl Neg for Vec2 {
    type Output = Self;

    fn neg(self) -> Self {
        Self::new(-self.x, -self.y)
    }
}

/// An axis-aligned rectangle in logical pixels, represented by its corners.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rect {
    /// Top-left corner.
    pub min: Vec2,
    /// Bottom-right corner.
    pub max: Vec2,
}

impl Rect {
    /// Create a rectangle from corners, validating finiteness and ordering.
    pub fn new(min: Vec2, max: Vec2) -> Result<Self, UiError> {
        let rect = Self { min, max };
        rect.validate()?;
        Ok(rect)
    }

    /// Create a rectangle from a position and a non-negative size.
    pub fn from_pos_size(position: Vec2, size: Vec2) -> Result<Self, UiError> {
        ensure_finite(
            &[position.x, position.y, size.x, size.y],
            "rect position/size",
        )?;
        if size.x < 0.0 || size.y < 0.0 {
            return Err(UiError::InvalidGeometry {
                context: "rect size",
            });
        }
        Self::new(position, position + size)
    }

    /// Create a rectangle centered on `center`.
    pub fn from_center_size(center: Vec2, size: Vec2) -> Result<Self, UiError> {
        let half = size * 0.5;
        Self::new(center - half, center + half)
    }

    /// Validate that all components are finite and `max >= min`.
    pub fn validate(&self) -> Result<(), UiError> {
        ensure_finite(&[self.min.x, self.min.y, self.max.x, self.max.y], "rect")?;
        if self.max.x < self.min.x || self.max.y < self.min.y {
            return Err(UiError::InvalidGeometry {
                context: "rect bounds",
            });
        }
        Ok(())
    }

    /// Top-left corner.
    #[must_use]
    pub fn min(self) -> Vec2 {
        self.min
    }

    /// Bottom-right corner.
    #[must_use]
    pub fn max(self) -> Vec2 {
        self.max
    }

    /// Top-left corner.
    #[must_use]
    pub fn position(self) -> Vec2 {
        self.min
    }

    /// Width and height. May be negative for an invalid rectangle.
    #[must_use]
    pub fn size(self) -> Vec2 {
        Vec2::new(self.max.x - self.min.x, self.max.y - self.min.y)
    }

    /// Width.
    #[must_use]
    pub fn width(self) -> f32 {
        self.max.x - self.min.x
    }

    /// Height.
    #[must_use]
    pub fn height(self) -> f32 {
        self.max.y - self.min.y
    }

    /// Left edge.
    #[must_use]
    pub fn left(self) -> f32 {
        self.min.x
    }

    /// Top edge.
    #[must_use]
    pub fn top(self) -> f32 {
        self.min.y
    }

    /// Right edge.
    #[must_use]
    pub fn right(self) -> f32 {
        self.max.x
    }

    /// Bottom edge.
    #[must_use]
    pub fn bottom(self) -> f32 {
        self.max.y
    }

    /// Rectangle center.
    #[must_use]
    pub fn center(self) -> Vec2 {
        (self.min + self.max) * 0.5
    }

    /// Whether the rectangle has no area.
    #[must_use]
    pub fn is_empty(self) -> bool {
        self.width() <= 0.0 || self.height() <= 0.0
    }

    /// Whether `point` lies inside the rectangle, edges included.
    #[must_use]
    pub fn contains(self, point: Vec2) -> bool {
        point.x >= self.min.x
            && point.x <= self.max.x
            && point.y >= self.min.y
            && point.y <= self.max.y
    }

    /// Whether `other` is fully contained.
    #[must_use]
    pub fn contains_rect(self, other: Rect) -> bool {
        other.min.x >= self.min.x
            && other.min.y >= self.min.y
            && other.max.x <= self.max.x
            && other.max.y <= self.max.y
    }

    /// Whether two rectangles overlap.
    #[must_use]
    pub fn intersects(self, other: Rect) -> bool {
        self.intersection(other).is_some()
    }

    /// Intersection of two rectangles, or `None` when they are disjoint.
    #[must_use]
    pub fn intersection(self, other: Rect) -> Option<Rect> {
        let min = self.min.max(other.min);
        let max = self.max.min(other.max);
        if max.x >= min.x && max.y >= min.y {
            Rect::new(min, max).ok()
        } else {
            None
        }
    }

    /// Smallest rectangle containing both inputs. Inputs must be valid.
    #[must_use]
    pub fn union(self, other: Rect) -> Rect {
        Rect {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    /// Move the rectangle by `offset`.
    pub fn translate(self, offset: Vec2) -> Result<Rect, UiError> {
        Self::new(self.min + offset, self.max + offset)
    }

    /// Grow every edge by `amount`.
    pub fn expand(self, amount: f32) -> Result<Rect, UiError> {
        if !amount.is_finite() || amount < 0.0 {
            return Err(UiError::InvalidRange {
                context: "rect expand",
                value: amount,
            });
        }
        let offset = Vec2::new(amount, amount);
        Self::new(self.min - offset, self.max + offset)
    }

    /// Shrink every edge by `amount`.
    pub fn shrink(self, amount: f32) -> Result<Rect, UiError> {
        if !amount.is_finite() || amount < 0.0 {
            return Err(UiError::InvalidRange {
                context: "rect shrink",
                value: amount,
            });
        }
        let offset = Vec2::new(amount, amount);
        Self::new(self.min + offset, self.max - offset)
    }

    /// Clamp a point into the rectangle.
    #[must_use]
    pub fn clamp_point(self, point: Vec2) -> Vec2 {
        point.clamp(self.min, self.max)
    }

    /// Scale the rectangle around `center` by `factor`.
    pub fn scale_around(self, center: Vec2, factor: f32) -> Result<Rect, UiError> {
        if !factor.is_finite() || factor <= 0.0 {
            return Err(UiError::InvalidRange {
                context: "rect scale",
                value: factor,
            });
        }
        let min = center + (self.min - center) * factor;
        let max = center + (self.max - center) * factor;
        Self::new(min, max)
    }

    /// Convert logical units to physical pixels.
    pub fn to_physical(self, pixels_per_point: f32) -> Result<Rect, UiError> {
        Ok(Self {
            min: self.min.to_physical(pixels_per_point)?,
            max: self.max.to_physical(pixels_per_point)?,
        })
    }

    /// Convert physical pixels to logical units.
    pub fn to_logical(self, pixels_per_point: f32) -> Result<Rect, UiError> {
        Ok(Self {
            min: self.min.to_logical(pixels_per_point)?,
            max: self.max.to_logical(pixels_per_point)?,
        })
    }

    /// Apply a 2D transform, normalizing the result.
    pub fn transform(self, transform: Transform2D) -> Result<Rect, UiError> {
        transform.apply_rect(self)
    }
}

/// Layout constraints for a single widget.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Constraints {
    /// Minimum allowed size.
    pub min: Vec2,
    /// Maximum allowed size.
    pub max: Vec2,
}

impl Constraints {
    /// Create constraints, validating finiteness and ordering.
    pub fn new(min: Vec2, max: Vec2) -> Result<Self, UiError> {
        ensure_finite(&[min.x, min.y, max.x, max.y], "constraints")?;
        if max.x < min.x || max.y < min.y {
            return Err(UiError::InvalidGeometry {
                context: "constraints bounds",
            });
        }
        Ok(Self { min, max })
    }

    /// Constraints that force exactly `size`.
    pub fn tight(size: Vec2) -> Result<Self, UiError> {
        ensure_finite(&[size.x, size.y], "constraints")?;
        if size.x < 0.0 || size.y < 0.0 {
            return Err(UiError::InvalidGeometry {
                context: "tight size must be non-negative",
            });
        }
        Ok(Self {
            min: size,
            max: size,
        })
    }

    /// Constraints with a zero minimum and the given maximum.
    pub fn loose(max: Vec2) -> Result<Self, UiError> {
        Self::new(Vec2::ZERO, max)
    }

    /// Unbounded constraints, limited only by `f32` range.
    #[must_use]
    pub fn expand() -> Self {
        Self {
            min: Vec2::ZERO,
            max: Vec2::new(f32::MAX, f32::MAX),
        }
    }

    /// Clamp `size` into the constraint range.
    #[must_use]
    pub fn constrain(self, size: Vec2) -> Vec2 {
        size.clamp(self.min, self.max)
    }

    /// Clamp a size and build a rectangle at `position`.
    pub fn constrain_rect(self, position: Vec2, size: Vec2) -> Result<Rect, UiError> {
        Rect::from_pos_size(position, self.constrain(size))
    }
}

/// A translation-plus-scale transform in logical units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform2D {
    /// Translation applied after scaling.
    pub translation: Vec2,
    /// Per-axis scale.
    pub scale: Vec2,
}

impl Transform2D {
    /// The identity transform.
    pub const IDENTITY: Self = Self {
        translation: Vec2::ZERO,
        scale: Vec2::new(1.0, 1.0),
    };

    /// Create a transform, rejecting zero scale and non-finite components.
    pub fn new(translation: Vec2, scale: Vec2) -> Result<Self, UiError> {
        ensure_finite(
            &[translation.x, translation.y, scale.x, scale.y],
            "transform",
        )?;
        if scale.x == 0.0 || scale.y == 0.0 {
            return Err(UiError::InvalidRange {
                context: "transform scale",
                value: 0.0,
            });
        }
        Ok(Self { translation, scale })
    }

    /// Apply the transform to a point.
    #[must_use]
    pub fn apply(self, point: Vec2) -> Vec2 {
        point * self.scale + self.translation
    }

    /// Apply the transform to a rectangle, normalizing the corners.
    pub fn apply_rect(self, rect: Rect) -> Result<Rect, UiError> {
        let a = self.apply(rect.min);
        let b = self.apply(rect.max);
        Rect::new(a.min(b), a.max(b))
    }

    /// Return the inverse transform.
    pub fn inverse(self) -> Result<Self, UiError> {
        if self.scale.x == 0.0 || self.scale.y == 0.0 {
            return Err(UiError::InvalidRange {
                context: "transform inverse",
                value: 0.0,
            });
        }
        let scale = Vec2::new(1.0 / self.scale.x, 1.0 / self.scale.y);
        let translation = Vec2::new(
            -self.translation.x / self.scale.x,
            -self.translation.y / self.scale.y,
        );
        Self::new(translation, scale)
    }

    /// Compose two transforms: `self` is applied after `other`.
    #[must_use]
    pub fn then(self, other: Transform2D) -> Self {
        Self {
            translation: other.translation * self.scale + self.translation,
            scale: self.scale * other.scale,
        }
    }
}

/// A scissor rectangle in physical pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipRect {
    rect: Rect,
}

impl ClipRect {
    /// Create a clip rectangle from a validated physical rectangle.
    pub fn new(rect: Rect) -> Result<Self, UiError> {
        rect.validate()?;
        Ok(Self { rect })
    }

    /// Create a clip rectangle from logical units.
    pub fn from_logical(rect: Rect, pixels_per_point: f32) -> Result<Self, UiError> {
        Ok(Self {
            rect: rect.to_physical(pixels_per_point)?,
        })
    }

    /// The underlying physical rectangle.
    #[must_use]
    pub fn rect(self) -> Rect {
        self.rect
    }

    /// Convert to logical units.
    pub fn to_logical(self, pixels_per_point: f32) -> Result<Rect, UiError> {
        self.rect.to_logical(pixels_per_point)
    }

    /// Validate the underlying rectangle.
    pub fn validate(&self) -> Result<(), UiError> {
        self.rect.validate()
    }

    /// Whether `point` lies inside the clip rectangle.
    #[must_use]
    pub fn contains(self, point: Vec2) -> bool {
        self.rect.contains(point)
    }

    /// Whether two clip rectangles overlap.
    #[must_use]
    pub fn intersects(self, other: ClipRect) -> bool {
        self.rect.intersects(other.rect)
    }

    /// Intersect two clip rectangles. Disjoint inputs produce an empty clip.
    #[must_use]
    pub fn intersection(self, other: ClipRect) -> ClipRect {
        match self.rect.intersection(other.rect) {
            Some(rect) => Self { rect },
            None => Self {
                rect: Rect::new(Vec2::ZERO, Vec2::ZERO).unwrap_or_default(),
            },
        }
    }

    /// Whether the clip rectangle has no area.
    #[must_use]
    pub fn is_empty(self) -> bool {
        self.rect.is_empty()
    }

    /// Convert physical pixels to logical units and back is not needed; kept for symmetry.
    pub fn to_physical(self, pixels_per_point: f32) -> Result<ClipRect, UiError> {
        Ok(Self {
            rect: self.rect.to_physical(pixels_per_point)?,
        })
    }
}

fn scale_pixels_per_point(value: Vec2, pixels_per_point: f32) -> Result<Vec2, UiError> {
    if !pixels_per_point.is_finite() || pixels_per_point <= 0.0 {
        return Err(UiError::InvalidRange {
            context: "pixels_per_point",
            value: pixels_per_point,
        });
    }
    let scaled = value * pixels_per_point;
    ensure_finite(&[scaled.x, scaled.y], "pixels_per_point scaling")?;
    Ok(scaled)
}

fn divide_pixels_per_point(value: Vec2, pixels_per_point: f32) -> Result<Vec2, UiError> {
    if !pixels_per_point.is_finite() || pixels_per_point <= 0.0 {
        return Err(UiError::InvalidRange {
            context: "pixels_per_point",
            value: pixels_per_point,
        });
    }
    let scaled = value / pixels_per_point;
    ensure_finite(&[scaled.x, scaled.y], "pixels_per_point scaling")?;
    Ok(scaled)
}

// ---------------------------------------------------------------------------
// Color
// ---------------------------------------------------------------------------

/// An RGBA8 color.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Color {
    /// Red channel.
    pub r: u8,
    /// Green channel.
    pub g: u8,
    /// Blue channel.
    pub b: u8,
    /// Alpha channel.
    pub a: u8,
}

impl Color {
    /// Create a color from 8-bit channels.
    #[must_use]
    pub const fn new(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    /// Create an opaque color from 8-bit channels.
    #[must_use]
    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self::new(r, g, b, 255)
    }

    /// Fully transparent black.
    pub const TRANSPARENT: Self = Self::new(0, 0, 0, 0);
    /// Opaque black.
    pub const BLACK: Self = Self::new(0, 0, 0, 255);
    /// Opaque white.
    pub const WHITE: Self = Self::new(255, 255, 255, 255);
    /// Opaque red.
    pub const RED: Self = Self::new(255, 0, 0, 255);
    /// Opaque green.
    pub const GREEN: Self = Self::new(0, 255, 0, 255);
    /// Opaque blue.
    pub const BLUE: Self = Self::new(0, 0, 255, 255);
    /// Opaque yellow.
    pub const YELLOW: Self = Self::new(255, 255, 0, 255);
    /// Opaque cyan.
    pub const CYAN: Self = Self::new(0, 255, 255, 255);
    /// Opaque magenta.
    pub const MAGENTA: Self = Self::new(255, 0, 255, 255);
    /// Opaque gray.
    pub const GRAY: Self = Self::new(128, 128, 128, 255);

    /// Pack `0xRRGGBBAA` into a color.
    #[must_use]
    pub const fn from_u32(value: u32) -> Self {
        Self::new(
            ((value >> 24) & 0xFF) as u8,
            ((value >> 16) & 0xFF) as u8,
            ((value >> 8) & 0xFF) as u8,
            (value & 0xFF) as u8,
        )
    }

    /// Pack the color into `0xRRGGBBAA`.
    #[must_use]
    pub const fn to_u32(self) -> u32 {
        ((self.r as u32) << 24) | ((self.g as u32) << 16) | ((self.b as u32) << 8) | (self.a as u32)
    }

    /// Return a copy with a different alpha.
    #[must_use]
    pub const fn with_alpha(self, a: u8) -> Self {
        Self::new(self.r, self.g, self.b, a)
    }

    /// Serialize as `#RRGGBBAA`.
    #[must_use]
    pub fn to_hex(self) -> String {
        format!("#{:02X}{:02X}{:02X}{:02X}", self.r, self.g, self.b, self.a)
    }

    /// Parse `#RGB`, `#RGBA`, `#RRGGBB`, or `#RRGGBBAA`.
    pub fn from_hex(text: &str) -> Result<Self, UiError> {
        let digits = text
            .strip_prefix('#')
            .ok_or_else(|| UiError::Serialization("color must start with '#'".to_string()))?;
        let bytes = digits.as_bytes();
        let invalid = || UiError::Serialization(format!("invalid color {text}"));
        let nibble = |byte: u8| -> Result<u8, UiError> {
            match byte {
                b'0'..=b'9' => Ok(byte - b'0'),
                b'a'..=b'f' => Ok(byte - b'a' + 10),
                b'A'..=b'F' => Ok(byte - b'A' + 10),
                _ => Err(invalid()),
            }
        };
        let pair =
            |high: u8, low: u8| -> Result<u8, UiError> { Ok(nibble(high)? * 16 + nibble(low)?) };
        match bytes.len() {
            3 => Ok(Self::new(
                nibble(bytes[0])? * 17,
                nibble(bytes[1])? * 17,
                nibble(bytes[2])? * 17,
                255,
            )),
            4 => Ok(Self::new(
                nibble(bytes[0])? * 17,
                nibble(bytes[1])? * 17,
                nibble(bytes[2])? * 17,
                nibble(bytes[3])? * 17,
            )),
            6 => Ok(Self::new(
                pair(bytes[0], bytes[1])?,
                pair(bytes[2], bytes[3])?,
                pair(bytes[4], bytes[5])?,
                255,
            )),
            8 => Ok(Self::new(
                pair(bytes[0], bytes[1])?,
                pair(bytes[2], bytes[3])?,
                pair(bytes[4], bytes[5])?,
                pair(bytes[6], bytes[7])?,
            )),
            _ => Err(invalid()),
        }
    }

    /// Linear interpolation in premultiplied-free RGBA space.
    #[must_use]
    pub fn lerp(self, target: Color, t: f32) -> Color {
        let t = t.clamp(0.0, 1.0);
        let mix = |from: u8, to: u8| -> u8 {
            (f32::from(from) + (f32::from(to) - f32::from(from)) * t)
                .round()
                .clamp(0.0, 255.0) as u8
        };
        Self::new(
            mix(self.r, target.r),
            mix(self.g, target.g),
            mix(self.b, target.b),
            mix(self.a, target.a),
        )
    }
}

impl Default for Color {
    fn default() -> Self {
        Self::WHITE
    }
}

// ---------------------------------------------------------------------------
// Normalized input
// ---------------------------------------------------------------------------

/// Identifier for a pointer such as a mouse or a touch contact.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct PointerId(u64);

impl PointerId {
    /// The primary mouse pointer.
    pub const MOUSE: Self = Self(0);

    /// Wrap a raw pointer id.
    #[must_use]
    pub const fn new(id: u64) -> Self {
        Self(id)
    }

    /// Return the raw pointer id.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl Default for PointerId {
    fn default() -> Self {
        Self::MOUSE
    }
}

/// A pointer button.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum PointerButton {
    /// Primary (left) button.
    Primary,
    /// Secondary (right) button.
    Secondary,
    /// Middle button.
    Middle,
    /// Additional button, indexed from zero.
    Extra(u8),
}

impl PointerButton {
    /// Bit used inside [`PointerButtons`].
    #[must_use]
    pub fn bit(self) -> u8 {
        match self {
            Self::Primary => 1 << 0,
            Self::Secondary => 1 << 1,
            Self::Middle => 1 << 2,
            Self::Extra(index) => 1u8.wrapping_shl(3 + u32::from(index) % 5),
        }
    }
}

/// Set of currently pressed pointer buttons.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PointerButtons(u8);

impl PointerButtons {
    /// Empty button set.
    pub const EMPTY: Self = Self(0);

    /// Wrap raw bits. Prefer `insert`/`remove`.
    #[must_use]
    pub const fn new(bits: u8) -> Self {
        Self(bits)
    }

    /// Insert a button. Returns `true` when the set changed.
    #[must_use]
    pub fn insert(&mut self, button: PointerButton) -> bool {
        let bit = button.bit();
        let changed = self.0 & bit == 0;
        self.0 |= bit;
        changed
    }

    /// Remove a button. Returns `true` when the set changed.
    #[must_use]
    pub fn remove(&mut self, button: PointerButton) -> bool {
        let bit = button.bit();
        let changed = self.0 & bit != 0;
        self.0 &= !bit;
        changed
    }

    /// Whether the button is present.
    #[must_use]
    pub fn contains(self, button: PointerButton) -> bool {
        self.0 & button.bit() != 0
    }

    /// Whether no button is present.
    #[must_use]
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Raw bit set.
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }
}

/// Per-pointer state accumulated from a frame's events.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PointerState {
    /// Latest pointer position in logical pixels.
    pub position: Vec2,
    /// Currently pressed buttons.
    pub buttons: PointerButtons,
    /// Whether at least one button is pressed.
    pub down: bool,
}

impl PointerState {
    /// Create a state at `position` with no buttons pressed.
    #[must_use]
    pub fn new(position: Vec2) -> Self {
        Self {
            position,
            buttons: PointerButtons::EMPTY,
            down: false,
        }
    }
}

/// Keyboard modifier set.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Modifiers(u8);

impl Modifiers {
    /// Shift.
    pub const SHIFT: Self = Self(1 << 0);
    /// Control.
    pub const CTRL: Self = Self(1 << 1);
    /// Alt / Option.
    pub const ALT: Self = Self(1 << 2);
    /// Meta / Command / Windows.
    pub const META: Self = Self(1 << 3);

    /// Empty modifier set.
    #[must_use]
    pub const fn empty() -> Self {
        Self(0)
    }

    /// Wrap raw bits.
    #[must_use]
    pub const fn new(bits: u8) -> Self {
        Self(bits)
    }

    /// Insert modifiers. Returns `true` when the set changed.
    #[must_use]
    pub fn insert(&mut self, other: Self) -> bool {
        let changed = self.0 & other.0 != other.0;
        self.0 |= other.0;
        changed
    }

    /// Remove modifiers. Returns `true` when the set changed.
    #[must_use]
    pub fn remove(&mut self, other: Self) -> bool {
        let changed = self.0 & other.0 != 0;
        self.0 &= !other.0;
        changed
    }

    /// Whether all modifiers in `other` are present.
    #[must_use]
    pub fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// Union of two modifier sets.
    #[must_use]
    pub fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Intersection of two modifier sets.
    #[must_use]
    pub fn intersection(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    /// Whether no modifier is present.
    #[must_use]
    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Raw bit set.
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }
}

impl Default for Modifiers {
    fn default() -> Self {
        Self::empty()
    }
}

impl BitOr for Modifiers {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        self.union(rhs)
    }
}

impl BitOrAssign for Modifiers {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for Modifiers {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self {
        self.intersection(rhs)
    }
}

/// A platform-neutral key code.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum KeyCode {
    /// Letter keys.
    KeyA,
    /// Letter B key.
    KeyB,
    /// Letter C key.
    KeyC,
    /// Letter D key.
    KeyD,
    /// Letter E key.
    KeyE,
    /// Letter F key.
    KeyF,
    /// Letter G key.
    KeyG,
    /// Letter H key.
    KeyH,
    /// Letter I key.
    KeyI,
    /// Letter J key.
    KeyJ,
    /// Letter K key.
    KeyK,
    /// Letter L key.
    KeyL,
    /// Letter M key.
    KeyM,
    /// Letter N key.
    KeyN,
    /// Letter O key.
    KeyO,
    /// Letter P key.
    KeyP,
    /// Letter Q key.
    KeyQ,
    /// Letter R key.
    KeyR,
    /// Letter S key.
    KeyS,
    /// Letter T key.
    KeyT,
    /// Letter U key.
    KeyU,
    /// Letter V key.
    KeyV,
    /// Letter W key.
    KeyW,
    /// Letter X key.
    KeyX,
    /// Letter Y key.
    KeyY,
    /// Letter Z key.
    KeyZ,
    /// Digit keys.
    /// Digit 0 key.
    Digit0,
    /// Digit 1 key.
    Digit1,
    /// Digit 2 key.
    Digit2,
    /// Digit 3 key.
    Digit3,
    /// Digit 4 key.
    Digit4,
    /// Digit 5 key.
    Digit5,
    /// Digit 6 key.
    Digit6,
    /// Digit 7 key.
    Digit7,
    /// Digit 8 key.
    Digit8,
    /// Digit 9 key.
    Digit9,
    /// Navigation.
    /// Up arrow key.
    ArrowUp,
    /// Down arrow key.
    ArrowDown,
    /// Left arrow key.
    ArrowLeft,
    /// Right arrow key.
    ArrowRight,
    /// Tab key.
    Tab,
    /// Enter key.
    Enter,
    /// Escape key.
    Escape,
    /// Space bar key.
    Space,
    /// Backspace key.
    Backspace,
    /// Delete key.
    Delete,
    /// Insert key.
    Insert,
    /// Home key.
    Home,
    /// End key.
    End,
    /// Page up key.
    PageUp,
    /// Page down key.
    PageDown,
    /// Function keys.
    /// Function key F1.
    F1,
    /// Function key F2.
    F2,
    /// Function key F3.
    F3,
    /// Function key F4.
    F4,
    /// Function key F5.
    F5,
    /// Function key F6.
    F6,
    /// Function key F7.
    F7,
    /// Function key F8.
    F8,
    /// Function key F9.
    F9,
    /// Function key F10.
    F10,
    /// Function key F11.
    F11,
    /// Function key F12.
    F12,
    /// Punctuation.
    /// Comma key.
    Comma,
    /// Period key.
    Period,
    /// Slash key.
    Slash,
    /// Backslash key.
    Backslash,
    /// Semicolon key.
    Semicolon,
    /// Quote key.
    Quote,
    /// Left bracket key.
    BracketLeft,
    /// Right bracket key.
    BracketRight,
    /// Minus key.
    Minus,
    /// Equal sign key.
    Equal,
    /// Grave accent key.
    Grave,
    /// Modifier keys.
    /// Caps Lock key.
    CapsLock,
    /// Left Shift key.
    ShiftLeft,
    /// Right Shift key.
    ShiftRight,
    /// Left Control key.
    CtrlLeft,
    /// Right Control key.
    CtrlRight,
    /// Left Alt key.
    AltLeft,
    /// Right Alt key.
    AltRight,
    /// Left Meta/Super key.
    MetaLeft,
    /// Right Meta/Super key.
    MetaRight,
    /// Context menu key.
    ContextMenu,
    /// Backend-specific key code.
    Other(u32),
}

/// A normalized UI event. Native backends translate their events into this model.
#[derive(Clone, Debug, PartialEq)]
pub enum UiEvent {
    /// Pointer moved to `position` in logical pixels.
    PointerMoved {
        /// Pointer that moved.
        pointer: PointerId,
        /// New position.
        position: Vec2,
    },
    /// Pointer button pressed.
    PointerDown {
        /// Pointer that pressed.
        pointer: PointerId,
        /// Position at press time.
        position: Vec2,
        /// Button that transitioned.
        button: PointerButton,
        /// Modifiers held at press time.
        modifiers: Modifiers,
    },
    /// Pointer button released.
    PointerUp {
        /// Pointer that released.
        pointer: PointerId,
        /// Position at release time.
        position: Vec2,
        /// Button that transitioned.
        button: PointerButton,
        /// Modifiers held at release time.
        modifiers: Modifiers,
    },
    /// Scroll wheel or touchpad delta in logical units.
    Wheel {
        /// Pointer that scrolled.
        pointer: PointerId,
        /// Pointer position.
        position: Vec2,
        /// Scroll delta; positive `y` scrolls content forward.
        delta: Vec2,
        /// Modifiers held at scroll time.
        modifiers: Modifiers,
    },
    /// Key pressed.
    KeyDown {
        /// Key that transitioned.
        key: KeyCode,
        /// Modifiers held at press time.
        modifiers: Modifiers,
    },
    /// Key released.
    KeyUp {
        /// Key that transitioned.
        key: KeyCode,
        /// Modifiers held at release time.
        modifiers: Modifiers,
    },
    /// Text input, already dead-key composed by the platform.
    Text {
        /// Text fragment to append to the focused input widget.
        text: String,
    },
    /// The window gained keyboard focus.
    FocusGained,
    /// The window lost keyboard focus.
    FocusLost,
    /// The viewport changed size.
    ViewportResized {
        /// New logical viewport size.
        size: Vec2,
        /// Physical pixels per logical point.
        pixels_per_point: f32,
    },
    /// A frame boundary with a clamped delta time in seconds.
    Frame {
        /// Frame delta in seconds.
        dt: f32,
    },
}

impl UiEvent {
    /// Validate all floating-point payloads.
    pub fn validate(&self) -> Result<(), UiError> {
        match self {
            Self::PointerMoved { position, .. } => {
                ensure_finite(&[position.x, position.y], "pointer position")
            }
            Self::PointerDown {
                position,
                modifiers,
                ..
            }
            | Self::PointerUp {
                position,
                modifiers,
                ..
            } => {
                ensure_finite(&[position.x, position.y], "pointer position")?;
                let _ = modifiers;
                Ok(())
            }
            Self::Wheel {
                position,
                delta,
                modifiers,
                ..
            } => {
                ensure_finite(&[position.x, position.y, delta.x, delta.y], "wheel payload")?;
                let _ = modifiers;
                Ok(())
            }
            Self::ViewportResized {
                size,
                pixels_per_point,
            } => {
                ensure_finite(&[size.x, size.y], "viewport size")?;
                if size.x < 0.0 || size.y < 0.0 {
                    return Err(UiError::InvalidGeometry {
                        context: "viewport size",
                    });
                }
                if !pixels_per_point.is_finite() || *pixels_per_point <= 0.0 {
                    return Err(UiError::InvalidRange {
                        context: "pixels_per_point",
                        value: *pixels_per_point,
                    });
                }
                Ok(())
            }
            Self::Frame { dt } => {
                if !dt.is_finite() || *dt < 0.0 {
                    return Err(UiError::InvalidRange {
                        context: "frame dt",
                        value: *dt,
                    });
                }
                Ok(())
            }
            Self::KeyDown { .. }
            | Self::KeyUp { .. }
            | Self::Text { .. }
            | Self::FocusGained
            | Self::FocusLost => Ok(()),
        }
    }
}

/// A frame's normalized input snapshot.
///
/// `UiInput` is both the event queue and the derived state after applying those events.
/// Construct one synthetically for headless tests, or feed it from a native backend.
#[derive(Clone, Debug, PartialEq)]
pub struct UiInput {
    viewport: Vec2,
    pixels_per_point: f32,
    dt: f32,
    events: Vec<UiEvent>,
    pointers: BTreeMap<PointerId, PointerState>,
    keys_down: BTreeSet<KeyCode>,
    modifiers: Modifiers,
    focused: bool,
    wheel_delta: Vec2,
    text: String,
}

impl UiInput {
    /// Create an empty input for a viewport.
    ///
    /// `viewport` must be finite and non-negative; `pixels_per_point` must be finite and
    /// greater than zero.
    pub fn new(viewport: Vec2, pixels_per_point: f32) -> Result<Self, UiError> {
        ensure_finite(&[viewport.x, viewport.y], "viewport")?;
        if viewport.x < 0.0 || viewport.y < 0.0 {
            return Err(UiError::InvalidGeometry {
                context: "viewport size",
            });
        }
        if !pixels_per_point.is_finite() || pixels_per_point <= 0.0 {
            return Err(UiError::InvalidRange {
                context: "pixels_per_point",
                value: pixels_per_point,
            });
        }
        Ok(Self {
            viewport,
            pixels_per_point,
            dt: 0.0,
            events: Vec::new(),
            pointers: BTreeMap::new(),
            keys_down: BTreeSet::new(),
            modifiers: Modifiers::empty(),
            focused: true,
            wheel_delta: Vec2::ZERO,
            text: String::new(),
        })
    }

    /// Set the frame delta.
    pub fn set_dt(&mut self, dt: f32) -> Result<(), UiError> {
        if !dt.is_finite() || dt < 0.0 {
            return Err(UiError::InvalidRange {
                context: "frame dt",
                value: dt,
            });
        }
        self.dt = dt;
        Ok(())
    }

    /// Set the viewport size.
    pub fn set_viewport(&mut self, viewport: Vec2) -> Result<(), UiError> {
        ensure_finite(&[viewport.x, viewport.y], "viewport")?;
        if viewport.x < 0.0 || viewport.y < 0.0 {
            return Err(UiError::InvalidGeometry {
                context: "viewport size",
            });
        }
        self.viewport = viewport;
        Ok(())
    }

    /// Set the physical pixels per logical point.
    pub fn set_pixels_per_point(&mut self, pixels_per_point: f32) -> Result<(), UiError> {
        if !pixels_per_point.is_finite() || pixels_per_point <= 0.0 {
            return Err(UiError::InvalidRange {
                context: "pixels_per_point",
                value: pixels_per_point,
            });
        }
        self.pixels_per_point = pixels_per_point;
        Ok(())
    }

    /// Apply an event, updating derived state and appending it to the queue.
    pub fn push_event(&mut self, event: UiEvent) -> Result<(), UiError> {
        event.validate()?;
        match &event {
            UiEvent::PointerMoved { pointer, position } => {
                self.pointers.entry(*pointer).or_default().position = *position;
            }
            UiEvent::PointerDown {
                pointer,
                position,
                button,
                modifiers,
            } => {
                let state = self.pointers.entry(*pointer).or_default();
                state.position = *position;
                let _ = state.buttons.insert(*button);
                state.down = true;
                self.modifiers = *modifiers;
            }
            UiEvent::PointerUp {
                pointer,
                position,
                button,
                modifiers,
            } => {
                let state = self.pointers.entry(*pointer).or_default();
                state.position = *position;
                let _ = state.buttons.remove(*button);
                state.down = !state.buttons.is_empty();
                self.modifiers = *modifiers;
            }
            UiEvent::Wheel {
                pointer,
                position,
                delta,
                modifiers,
            } => {
                let new_x = self.wheel_delta.x + delta.x;
                let new_y = self.wheel_delta.y + delta.y;
                ensure_finite(&[new_x, new_y], "wheel delta")?;
                self.pointers.entry(*pointer).or_default().position = *position;
                self.wheel_delta = Vec2::new(new_x, new_y);
                self.modifiers = *modifiers;
            }
            UiEvent::KeyDown { key, modifiers } => {
                self.keys_down.insert(*key);
                self.modifiers = *modifiers;
            }
            UiEvent::KeyUp { key, modifiers } => {
                self.keys_down.remove(key);
                self.modifiers = *modifiers;
            }
            UiEvent::Text { text } => {
                self.text.push_str(text);
            }
            UiEvent::FocusGained => self.focused = true,
            UiEvent::FocusLost => self.focused = false,
            UiEvent::ViewportResized {
                size,
                pixels_per_point,
            } => {
                self.viewport = *size;
                self.pixels_per_point = *pixels_per_point;
            }
            UiEvent::Frame { dt } => self.dt = *dt,
        }
        self.events.push(event);
        Ok(())
    }

    /// Append an event, consuming the input for builder-style construction.
    pub fn with_event(mut self, event: UiEvent) -> Result<Self, UiError> {
        self.push_event(event)?;
        Ok(self)
    }

    /// Builder-style pointer move.
    pub fn pointer_moved(self, pointer: PointerId, position: Vec2) -> Result<Self, UiError> {
        self.with_event(UiEvent::PointerMoved { pointer, position })
    }

    /// Builder-style pointer press.
    pub fn pointer_down(
        self,
        pointer: PointerId,
        position: Vec2,
        button: PointerButton,
        modifiers: Modifiers,
    ) -> Result<Self, UiError> {
        self.with_event(UiEvent::PointerDown {
            pointer,
            position,
            button,
            modifiers,
        })
    }

    /// Builder-style pointer release.
    pub fn pointer_up(
        self,
        pointer: PointerId,
        position: Vec2,
        button: PointerButton,
        modifiers: Modifiers,
    ) -> Result<Self, UiError> {
        self.with_event(UiEvent::PointerUp {
            pointer,
            position,
            button,
            modifiers,
        })
    }

    /// Builder-style wheel event.
    pub fn wheel(
        self,
        pointer: PointerId,
        position: Vec2,
        delta: Vec2,
        modifiers: Modifiers,
    ) -> Result<Self, UiError> {
        self.with_event(UiEvent::Wheel {
            pointer,
            position,
            delta,
            modifiers,
        })
    }

    /// Builder-style key press.
    pub fn key_down(self, key: KeyCode, modifiers: Modifiers) -> Result<Self, UiError> {
        self.with_event(UiEvent::KeyDown { key, modifiers })
    }

    /// Builder-style key release.
    pub fn key_up(self, key: KeyCode, modifiers: Modifiers) -> Result<Self, UiError> {
        self.with_event(UiEvent::KeyUp { key, modifiers })
    }

    /// Builder-style text input.
    pub fn text_input(self, text: impl Into<String>) -> Result<Self, UiError> {
        self.with_event(UiEvent::Text { text: text.into() })
    }

    /// Builder-style focus gain.
    #[must_use]
    pub fn focus_gained(mut self) -> Self {
        // FocusGained carries no payload, so validation cannot fail.
        let _ = self.push_event(UiEvent::FocusGained);
        self
    }

    /// Builder-style focus loss.
    #[must_use]
    pub fn focus_lost(mut self) -> Self {
        let _ = self.push_event(UiEvent::FocusLost);
        self
    }

    /// Builder-style viewport resize.
    pub fn viewport_resized(self, size: Vec2, pixels_per_point: f32) -> Result<Self, UiError> {
        self.with_event(UiEvent::ViewportResized {
            size,
            pixels_per_point,
        })
    }

    /// Builder-style frame boundary.
    pub fn frame(self, dt: f32) -> Result<Self, UiError> {
        self.with_event(UiEvent::Frame { dt })
    }

    /// Logical viewport size.
    #[must_use]
    pub fn viewport(&self) -> Vec2 {
        self.viewport
    }

    /// Physical pixels per logical point.
    #[must_use]
    pub fn pixels_per_point(&self) -> f32 {
        self.pixels_per_point
    }

    /// Frame delta in seconds.
    #[must_use]
    pub fn dt(&self) -> f32 {
        self.dt
    }

    /// The queued events.
    #[must_use]
    pub fn events(&self) -> &[UiEvent] {
        &self.events
    }

    /// Number of queued events.
    #[must_use]
    pub fn event_count(&self) -> usize {
        self.events.len()
    }

    /// State for a pointer, if it appeared in this frame's events.
    #[must_use]
    pub fn pointer(&self, pointer: PointerId) -> Option<PointerState> {
        self.pointers.get(&pointer).copied()
    }

    /// Latest position for a pointer.
    #[must_use]
    pub fn pointer_position(&self, pointer: PointerId) -> Option<Vec2> {
        self.pointers.get(&pointer).map(|state| state.position)
    }

    /// Currently pressed buttons for a pointer.
    #[must_use]
    pub fn pointer_buttons(&self, pointer: PointerId) -> PointerButtons {
        self.pointers
            .get(&pointer)
            .map_or(PointerButtons::EMPTY, |state| state.buttons)
    }

    /// Whether a pointer has at least one button pressed.
    #[must_use]
    pub fn is_pointer_down(&self, pointer: PointerId) -> bool {
        self.pointers.get(&pointer).is_some_and(|state| state.down)
    }

    /// Whether a key is currently down.
    #[must_use]
    pub fn is_key_down(&self, key: KeyCode) -> bool {
        self.keys_down.contains(&key)
    }

    /// Current modifier set.
    #[must_use]
    pub fn modifiers(&self) -> Modifiers {
        self.modifiers
    }

    /// Whether the window has keyboard focus.
    #[must_use]
    pub fn focused(&self) -> bool {
        self.focused
    }

    /// Accumulated wheel delta for this frame.
    #[must_use]
    pub fn wheel_delta(&self) -> Vec2 {
        self.wheel_delta
    }

    /// Concatenated text input for this frame.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }
}

impl Default for UiInput {
    fn default() -> Self {
        Self {
            viewport: Vec2::new(800.0, 600.0),
            pixels_per_point: 1.0,
            dt: 0.0,
            events: Vec::new(),
            pointers: BTreeMap::new(),
            keys_down: BTreeSet::new(),
            modifiers: Modifiers::empty(),
            focused: true,
            wheel_delta: Vec2::ZERO,
            text: String::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// Theme tokens
// ---------------------------------------------------------------------------

/// Visual state used to select a color from a [`StateColors`] set.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub enum UiVisualState {
    /// No pointer interaction.
    #[default]
    Normal,
    /// Pointer is hovering the widget.
    Hover,
    /// The widget is pressed or otherwise active.
    Active,
    /// The widget is disabled.
    Disabled,
}

impl UiVisualState {
    /// Pick a visual state from interaction flags.
    #[must_use]
    pub fn new(hovered: bool, active: bool, disabled: bool) -> Self {
        if disabled {
            Self::Disabled
        } else if active {
            Self::Active
        } else if hovered {
            Self::Hover
        } else {
            Self::Normal
        }
    }
}

/// Colors for the four interaction states.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StateColors {
    /// Normal state.
    pub normal: Color,
    /// Hover state.
    pub hover: Color,
    /// Active/pressed state.
    pub active: Color,
    /// Disabled state.
    pub disabled: Color,
}

impl StateColors {
    /// Create a color set.
    #[must_use]
    pub const fn new(normal: Color, hover: Color, active: Color, disabled: Color) -> Self {
        Self {
            normal,
            hover,
            active,
            disabled,
        }
    }

    /// Look up the color for a visual state.
    #[must_use]
    pub fn get(self, state: UiVisualState) -> Color {
        match state {
            UiVisualState::Normal => self.normal,
            UiVisualState::Hover => self.hover,
            UiVisualState::Active => self.active,
            UiVisualState::Disabled => self.disabled,
        }
    }

    /// Serialize to a JSON object.
    pub fn to_json(&self) -> Result<JsonValue, UiError> {
        let mut object = JsonValue::object();
        insert_color(&mut object, "normal", self.normal)?;
        insert_color(&mut object, "hover", self.hover)?;
        insert_color(&mut object, "active", self.active)?;
        insert_color(&mut object, "disabled", self.disabled)?;
        Ok(object)
    }

    /// Deserialize from a JSON object.
    pub fn from_json(value: Option<&JsonValue>, field: &str) -> Result<Self, UiError> {
        let object = json_object(value, field)?;
        Ok(Self {
            normal: json_color(object.get("normal"), "normal")?,
            hover: json_color(object.get("hover"), "hover")?,
            active: json_color(object.get("active"), "active")?,
            disabled: json_color(object.get("disabled"), "disabled")?,
        })
    }
}

/// Colors for a slider widget.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SliderColors {
    /// Track colors.
    pub track: StateColors,
    /// Thumb colors.
    pub thumb: StateColors,
    /// Fill color.
    pub fill: Color,
}

impl SliderColors {
    /// Create slider colors.
    #[must_use]
    pub const fn new(track: StateColors, thumb: StateColors, fill: Color) -> Self {
        Self { track, thumb, fill }
    }

    /// Serialize to a JSON object.
    pub fn to_json(&self) -> Result<JsonValue, UiError> {
        let mut object = JsonValue::object();
        object.insert("track", self.track.to_json()?)?;
        object.insert("thumb", self.thumb.to_json()?)?;
        insert_color(&mut object, "fill", self.fill)?;
        Ok(object)
    }

    /// Deserialize from a JSON object.
    pub fn from_json(value: Option<&JsonValue>, field: &str) -> Result<Self, UiError> {
        let object = json_object(value, field)?;
        Ok(Self {
            track: StateColors::from_json(object.get("track"), "track")?,
            thumb: StateColors::from_json(object.get("thumb"), "thumb")?,
            fill: json_color(object.get("fill"), "fill")?,
        })
    }
}

/// Rectangular insets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Insets {
    /// Left inset.
    pub left: f32,
    /// Top inset.
    pub top: f32,
    /// Right inset.
    pub right: f32,
    /// Bottom inset.
    pub bottom: f32,
}

impl Insets {
    /// Uniform insets.
    #[must_use]
    pub fn new(all: f32) -> Self {
        Self {
            left: all,
            top: all,
            right: all,
            bottom: all,
        }
    }

    /// Symmetric insets.
    #[must_use]
    pub fn symmetric(vertical: f32, horizontal: f32) -> Self {
        Self {
            left: horizontal,
            top: vertical,
            right: horizontal,
            bottom: vertical,
        }
    }

    /// Total horizontal inset.
    #[must_use]
    pub fn width(self) -> f32 {
        self.left + self.right
    }

    /// Total vertical inset.
    #[must_use]
    pub fn height(self) -> f32 {
        self.top + self.bottom
    }

    /// Validate finiteness and non-negativity.
    pub fn validate(&self) -> Result<(), UiError> {
        ensure_finite(&[self.left, self.top, self.right, self.bottom], "insets")?;
        if self.left < 0.0 || self.top < 0.0 || self.right < 0.0 || self.bottom < 0.0 {
            return Err(UiError::InvalidGeometry {
                context: "insets must be non-negative",
            });
        }
        Ok(())
    }

    /// Scale every inset by `factor`.
    pub fn scaled(&self, factor: f32) -> Result<Self, UiError> {
        let scale = |value: f32| -> Result<f32, UiError> {
            let scaled = value * factor;
            if scaled.is_finite() {
                Ok(scaled)
            } else {
                Err(UiError::ArithmeticOverflow("insets scale"))
            }
        };
        let result = Self {
            left: scale(self.left)?,
            top: scale(self.top)?,
            right: scale(self.right)?,
            bottom: scale(self.bottom)?,
        };
        result.validate()?;
        Ok(result)
    }

    /// Serialize to a JSON object.
    pub fn to_json(&self) -> Result<JsonValue, UiError> {
        let mut object = JsonValue::object();
        insert_f32(&mut object, "left", self.left)?;
        insert_f32(&mut object, "top", self.top)?;
        insert_f32(&mut object, "right", self.right)?;
        insert_f32(&mut object, "bottom", self.bottom)?;
        Ok(object)
    }

    /// Deserialize from a JSON object.
    pub fn from_json(value: Option<&JsonValue>, field: &str) -> Result<Self, UiError> {
        let object = json_object(value, field)?;
        Ok(Self {
            left: json_f32(object.get("left"), "left")?,
            top: json_f32(object.get("top"), "top")?,
            right: json_f32(object.get("right"), "right")?,
            bottom: json_f32(object.get("bottom"), "bottom")?,
        })
    }
}

/// Spacing and inset tokens.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UiSpacing {
    /// Extra-small spacing.
    pub xs: f32,
    /// Small spacing.
    pub sm: f32,
    /// Medium spacing.
    pub md: f32,
    /// Large spacing.
    pub lg: f32,
    /// Extra-large spacing.
    pub xl: f32,
    /// Default widget padding.
    pub padding: Insets,
    /// Default widget margin.
    pub margin: Insets,
}

impl UiSpacing {
    /// Create spacing tokens, validating all values.
    pub fn new(
        xs: f32,
        sm: f32,
        md: f32,
        lg: f32,
        xl: f32,
        padding: Insets,
        margin: Insets,
    ) -> Result<Self, UiError> {
        let spacing = Self {
            xs,
            sm,
            md,
            lg,
            xl,
            padding,
            margin,
        };
        spacing.validate()?;
        Ok(spacing)
    }

    /// Validate finiteness and non-negativity.
    pub fn validate(&self) -> Result<(), UiError> {
        ensure_finite(&[self.xs, self.sm, self.md, self.lg, self.xl], "spacing")?;
        if self.xs < 0.0 || self.sm < 0.0 || self.md < 0.0 || self.lg < 0.0 || self.xl < 0.0 {
            return Err(UiError::InvalidGeometry {
                context: "spacing must be non-negative",
            });
        }
        self.padding.validate()?;
        self.margin.validate()?;
        Ok(())
    }

    /// Scale every spacing token by `factor`.
    pub fn scaled(&self, factor: f32) -> Result<Self, UiError> {
        let scale = |value: f32| -> Result<f32, UiError> {
            let scaled = value * factor;
            if scaled.is_finite() {
                Ok(scaled)
            } else {
                Err(UiError::ArithmeticOverflow("spacing scale"))
            }
        };
        let result = Self {
            xs: scale(self.xs)?,
            sm: scale(self.sm)?,
            md: scale(self.md)?,
            lg: scale(self.lg)?,
            xl: scale(self.xl)?,
            padding: self.padding.scaled(factor)?,
            margin: self.margin.scaled(factor)?,
        };
        result.validate()?;
        Ok(result)
    }

    /// Serialize to a JSON object.
    pub fn to_json(&self) -> Result<JsonValue, UiError> {
        let mut object = JsonValue::object();
        insert_f32(&mut object, "xs", self.xs)?;
        insert_f32(&mut object, "sm", self.sm)?;
        insert_f32(&mut object, "md", self.md)?;
        insert_f32(&mut object, "lg", self.lg)?;
        insert_f32(&mut object, "xl", self.xl)?;
        object.insert("padding", self.padding.to_json()?)?;
        object.insert("margin", self.margin.to_json()?)?;
        Ok(object)
    }

    /// Deserialize from a JSON object.
    pub fn from_json(value: Option<&JsonValue>, field: &str) -> Result<Self, UiError> {
        let object = json_object(value, field)?;
        Ok(Self {
            xs: json_f32(object.get("xs"), "xs")?,
            sm: json_f32(object.get("sm"), "sm")?,
            md: json_f32(object.get("md"), "md")?,
            lg: json_f32(object.get("lg"), "lg")?,
            xl: json_f32(object.get("xl"), "xl")?,
            padding: Insets::from_json(object.get("padding"), "padding")?,
            margin: Insets::from_json(object.get("margin"), "margin")?,
        })
    }
}

/// Corner radius tokens.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UiRadii {
    /// No rounding.
    pub none: f32,
    /// Small rounding.
    pub sm: f32,
    /// Medium rounding.
    pub md: f32,
    /// Large rounding.
    pub lg: f32,
    /// Fully rounded (pill) endpoints.
    pub pill: f32,
}

impl UiRadii {
    /// Create radius tokens, validating all values.
    pub fn new(none: f32, sm: f32, md: f32, lg: f32, pill: f32) -> Result<Self, UiError> {
        let radii = Self {
            none,
            sm,
            md,
            lg,
            pill,
        };
        radii.validate()?;
        Ok(radii)
    }

    /// Validate finiteness and non-negativity.
    pub fn validate(&self) -> Result<(), UiError> {
        ensure_finite(&[self.none, self.sm, self.md, self.lg, self.pill], "radii")?;
        if self.none < 0.0 || self.sm < 0.0 || self.md < 0.0 || self.lg < 0.0 || self.pill < 0.0 {
            return Err(UiError::InvalidGeometry {
                context: "radii must be non-negative",
            });
        }
        Ok(())
    }

    /// Scale every radius by `factor`.
    pub fn scaled(&self, factor: f32) -> Result<Self, UiError> {
        let scale = |value: f32| -> Result<f32, UiError> {
            let scaled = value * factor;
            if scaled.is_finite() {
                Ok(scaled)
            } else {
                Err(UiError::ArithmeticOverflow("radii scale"))
            }
        };
        let result = Self {
            none: scale(self.none)?,
            sm: scale(self.sm)?,
            md: scale(self.md)?,
            lg: scale(self.lg)?,
            pill: scale(self.pill)?,
        };
        result.validate()?;
        Ok(result)
    }

    /// Serialize to a JSON object.
    pub fn to_json(&self) -> Result<JsonValue, UiError> {
        let mut object = JsonValue::object();
        insert_f32(&mut object, "none", self.none)?;
        insert_f32(&mut object, "sm", self.sm)?;
        insert_f32(&mut object, "md", self.md)?;
        insert_f32(&mut object, "lg", self.lg)?;
        insert_f32(&mut object, "pill", self.pill)?;
        Ok(object)
    }

    /// Deserialize from a JSON object.
    pub fn from_json(value: Option<&JsonValue>, field: &str) -> Result<Self, UiError> {
        let object = json_object(value, field)?;
        Ok(Self {
            none: json_f32(object.get("none"), "none")?,
            sm: json_f32(object.get("sm"), "sm")?,
            md: json_f32(object.get("md"), "md")?,
            lg: json_f32(object.get("lg"), "lg")?,
            pill: json_f32(object.get("pill"), "pill")?,
        })
    }
}

/// Text size tokens.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UiTextSizes {
    /// Small text.
    pub sm: f32,
    /// Medium text.
    pub md: f32,
    /// Large text.
    pub lg: f32,
    /// Extra-large text.
    pub xl: f32,
    /// Display text.
    pub display: f32,
}

impl UiTextSizes {
    /// Create text size tokens, validating all values.
    pub fn new(sm: f32, md: f32, lg: f32, xl: f32, display: f32) -> Result<Self, UiError> {
        let sizes = Self {
            sm,
            md,
            lg,
            xl,
            display,
        };
        sizes.validate()?;
        Ok(sizes)
    }

    /// Validate finiteness and positivity.
    pub fn validate(&self) -> Result<(), UiError> {
        ensure_finite(
            &[self.sm, self.md, self.lg, self.xl, self.display],
            "text sizes",
        )?;
        if self.sm <= 0.0
            || self.md <= 0.0
            || self.lg <= 0.0
            || self.xl <= 0.0
            || self.display <= 0.0
        {
            return Err(UiError::InvalidGeometry {
                context: "text sizes must be positive",
            });
        }
        Ok(())
    }

    /// Scale every size by `factor`.
    pub fn scaled(&self, factor: f32) -> Result<Self, UiError> {
        let scale = |value: f32| -> Result<f32, UiError> {
            let scaled = value * factor;
            if scaled.is_finite() {
                Ok(scaled)
            } else {
                Err(UiError::ArithmeticOverflow("text size scale"))
            }
        };
        let result = Self {
            sm: scale(self.sm)?,
            md: scale(self.md)?,
            lg: scale(self.lg)?,
            xl: scale(self.xl)?,
            display: scale(self.display)?,
        };
        result.validate()?;
        Ok(result)
    }

    /// Serialize to a JSON object.
    pub fn to_json(&self) -> Result<JsonValue, UiError> {
        let mut object = JsonValue::object();
        insert_f32(&mut object, "sm", self.sm)?;
        insert_f32(&mut object, "md", self.md)?;
        insert_f32(&mut object, "lg", self.lg)?;
        insert_f32(&mut object, "xl", self.xl)?;
        insert_f32(&mut object, "display", self.display)?;
        Ok(object)
    }

    /// Deserialize from a JSON object.
    pub fn from_json(value: Option<&JsonValue>, field: &str) -> Result<Self, UiError> {
        let object = json_object(value, field)?;
        Ok(Self {
            sm: json_f32(object.get("sm"), "sm")?,
            md: json_f32(object.get("md"), "md")?,
            lg: json_f32(object.get("lg"), "lg")?,
            xl: json_f32(object.get("xl"), "xl")?,
            display: json_f32(object.get("display"), "display")?,
        })
    }
}

/// Text rendering tokens.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UiTextTheme {
    /// Size tokens.
    pub sizes: UiTextSizes,
    /// Line height multiplier.
    pub line_height: f32,
    /// Extra letter spacing in logical pixels.
    pub letter_spacing: f32,
}

impl UiTextTheme {
    /// Create a text theme, validating all values.
    pub fn new(sizes: UiTextSizes, line_height: f32, letter_spacing: f32) -> Result<Self, UiError> {
        let theme = Self {
            sizes,
            line_height,
            letter_spacing,
        };
        theme.validate()?;
        Ok(theme)
    }

    /// Validate finiteness and ranges.
    pub fn validate(&self) -> Result<(), UiError> {
        self.sizes.validate()?;
        ensure_finite(&[self.line_height, self.letter_spacing], "text theme")?;
        if self.line_height <= 0.0 {
            return Err(UiError::InvalidGeometry {
                context: "line height must be positive",
            });
        }
        if self.letter_spacing < 0.0 {
            return Err(UiError::InvalidGeometry {
                context: "letter spacing must be non-negative",
            });
        }
        Ok(())
    }

    /// Scale sizes and spacing by `factor`.
    pub fn scaled(&self, factor: f32) -> Result<Self, UiError> {
        let result = Self {
            sizes: self.sizes.scaled(factor)?,
            line_height: self.line_height * factor,
            letter_spacing: self.letter_spacing * factor,
        };
        if !result.line_height.is_finite() || !result.letter_spacing.is_finite() {
            return Err(UiError::ArithmeticOverflow("text theme scale"));
        }
        result.validate()?;
        Ok(result)
    }

    /// Serialize to a JSON object.
    pub fn to_json(&self) -> Result<JsonValue, UiError> {
        let mut object = JsonValue::object();
        object.insert("sizes", self.sizes.to_json()?)?;
        insert_f32(&mut object, "line_height", self.line_height)?;
        insert_f32(&mut object, "letter_spacing", self.letter_spacing)?;
        Ok(object)
    }

    /// Deserialize from a JSON object.
    pub fn from_json(value: Option<&JsonValue>, field: &str) -> Result<Self, UiError> {
        let object = json_object(value, field)?;
        Ok(Self {
            sizes: UiTextSizes::from_json(object.get("sizes"), "sizes")?,
            line_height: json_f32(object.get("line_height"), "line_height")?,
            letter_spacing: json_f32(object.get("letter_spacing"), "letter_spacing")?,
        })
    }
}

/// All color tokens used by the default widget set.
#[derive(Clone, Debug, PartialEq)]
pub struct UiColors {
    /// Window background.
    pub background: Color,
    /// Default surface.
    pub surface: Color,
    /// Alternate surface.
    pub surface_alt: Color,
    /// Border.
    pub border: Color,
    /// Primary text.
    pub text: Color,
    /// Muted text.
    pub text_muted: Color,
    /// Disabled text.
    pub text_disabled: Color,
    /// Accent.
    pub accent: Color,
    /// Text on accent.
    pub accent_text: Color,
    /// Success.
    pub success: Color,
    /// Warning.
    pub warning: Color,
    /// Danger.
    pub danger: Color,
    /// Scrollbar.
    pub scrollbar: Color,
    /// Selection.
    pub selection: Color,
    /// Shadow.
    pub shadow: Color,
    /// Button colors.
    pub button: StateColors,
    /// Panel colors.
    pub panel: StateColors,
    /// Text input colors.
    pub input: StateColors,
    /// Tab colors.
    pub tab: StateColors,
    /// Tooltip colors.
    pub tooltip: StateColors,
    /// Checkbox colors.
    pub checkbox: StateColors,
    /// Slider colors.
    pub slider: SliderColors,
}

impl UiColors {
    /// A dark color set.
    #[must_use]
    pub fn dark() -> Self {
        Self {
            background: Color::from_u32(0x1013_18FF),
            surface: Color::from_u32(0x1A1F_26FF),
            surface_alt: Color::from_u32(0x2228_31FF),
            border: Color::from_u32(0x323A_45FF),
            text: Color::from_u32(0xE6ED_F3FF),
            text_muted: Color::from_u32(0x9AA7_B4FF),
            text_disabled: Color::from_u32(0x5D68_73FF),
            accent: Color::from_u32(0x4C8D_FFFF),
            accent_text: Color::from_u32(0x0B12_20FF),
            success: Color::from_u32(0x3FB9_50FF),
            warning: Color::from_u32(0xD299_22FF),
            danger: Color::from_u32(0xF851_49FF),
            scrollbar: Color::from_u32(0x3A42_4DFF),
            selection: Color::from_u32(0x2D5D_A8FF),
            shadow: Color::from_u32(0x0000_0080),
            button: StateColors::new(
                Color::from_u32(0x2430_40FF),
                Color::from_u32(0x2D3B_4EFF),
                Color::from_u32(0x1B25_32FF),
                Color::from_u32(0x2026_2EFF),
            ),
            panel: StateColors::new(
                Color::from_u32(0x1A1F_26FF),
                Color::from_u32(0x2228_31FF),
                Color::from_u32(0x161B_22FF),
                Color::from_u32(0x171C_23FF),
            ),
            input: StateColors::new(
                Color::from_u32(0x0F13_19FF),
                Color::from_u32(0x1217_20FF),
                Color::from_u32(0x0B0F_14FF),
                Color::from_u32(0x1419_20FF),
            ),
            tab: StateColors::new(
                Color::from_u32(0x1E24_2EFF),
                Color::from_u32(0x2830_3CFF),
                Color::from_u32(0x161C_25FF),
                Color::from_u32(0x1A1F_27FF),
            ),
            tooltip: StateColors::new(
                Color::from_u32(0x2A31_3CFF),
                Color::from_u32(0x323A_47FF),
                Color::from_u32(0x232A_34FF),
                Color::from_u32(0x242A_33FF),
            ),
            checkbox: StateColors::new(
                Color::from_u32(0x2A32_3EFF),
                Color::from_u32(0x3440_50FF),
                Color::from_u32(0x222B_37FF),
                Color::from_u32(0x232A_32FF),
            ),
            slider: SliderColors::new(
                StateColors::new(
                    Color::from_u32(0x2A32_3EFF),
                    Color::from_u32(0x3440_50FF),
                    Color::from_u32(0x222B_37FF),
                    Color::from_u32(0x232A_32FF),
                ),
                StateColors::new(
                    Color::from_u32(0x4C8D_FFFF),
                    Color::from_u32(0x6AA5_FFFF),
                    Color::from_u32(0x3A73_D9FF),
                    Color::from_u32(0x3541_52FF),
                ),
                Color::from_u32(0x4C8D_FFFF),
            ),
        }
    }

    /// A light color set.
    #[must_use]
    pub fn light() -> Self {
        Self {
            background: Color::from_u32(0xF4F6_F8FF),
            surface: Color::from_u32(0xFFFF_FFFF),
            surface_alt: Color::from_u32(0xECEF_F3FF),
            border: Color::from_u32(0xC8D0_DAFF),
            text: Color::from_u32(0x1B24_30FF),
            text_muted: Color::from_u32(0x5A66_73FF),
            text_disabled: Color::from_u32(0x9AA5_B1FF),
            accent: Color::from_u32(0x2D6F_D9FF),
            accent_text: Color::from_u32(0xFFFF_FFFF),
            success: Color::from_u32(0x1F88_3DFF),
            warning: Color::from_u32(0xB26A_00FF),
            danger: Color::from_u32(0xD124_2FFF),
            scrollbar: Color::from_u32(0xB9C2_CEFF),
            selection: Color::from_u32(0xB8D4_F5FF),
            shadow: Color::from_u32(0x0000_0040),
            button: StateColors::new(
                Color::from_u32(0xE4E9_F0FF),
                Color::from_u32(0xD6DE_E8FF),
                Color::from_u32(0xC6D0_DDFF),
                Color::from_u32(0xECEE_F2FF),
            ),
            panel: StateColors::new(
                Color::from_u32(0xFFFF_FFFF),
                Color::from_u32(0xF4F6_F8FF),
                Color::from_u32(0xE9ED_F2FF),
                Color::from_u32(0xF0F2_F5FF),
            ),
            input: StateColors::new(
                Color::from_u32(0xFFFF_FFFF),
                Color::from_u32(0xF7F9_FBFF),
                Color::from_u32(0xF0F3_F7FF),
                Color::from_u32(0xF1F3_F6FF),
            ),
            tab: StateColors::new(
                Color::from_u32(0xE9ED_F2FF),
                Color::from_u32(0xDFE5_ECFF),
                Color::from_u32(0xD3DB_E4FF),
                Color::from_u32(0xEEF1_F4FF),
            ),
            tooltip: StateColors::new(
                Color::from_u32(0x2A31_3CFF),
                Color::from_u32(0x343D_49FF),
                Color::from_u32(0x222A_34FF),
                Color::from_u32(0x2A31_3BFF),
            ),
            checkbox: StateColors::new(
                Color::from_u32(0xE4E9_F0FF),
                Color::from_u32(0xD6DE_E8FF),
                Color::from_u32(0xC6D0_DDFF),
                Color::from_u32(0xECEE_F2FF),
            ),
            slider: SliderColors::new(
                StateColors::new(
                    Color::from_u32(0xD6DE_E8FF),
                    Color::from_u32(0xC6D0_DDFF),
                    Color::from_u32(0xB8C2_CEFF),
                    Color::from_u32(0xE4E9_F0FF),
                ),
                StateColors::new(
                    Color::from_u32(0x2D6F_D9FF),
                    Color::from_u32(0x3D7F_E3FF),
                    Color::from_u32(0x245E_BAFF),
                    Color::from_u32(0xB9C2_CEFF),
                ),
                Color::from_u32(0x2D6F_D9FF),
            ),
        }
    }

    /// Serialize to a JSON object.
    pub fn to_json(&self) -> Result<JsonValue, UiError> {
        let mut object = JsonValue::object();
        insert_color(&mut object, "background", self.background)?;
        insert_color(&mut object, "surface", self.surface)?;
        insert_color(&mut object, "surface_alt", self.surface_alt)?;
        insert_color(&mut object, "border", self.border)?;
        insert_color(&mut object, "text", self.text)?;
        insert_color(&mut object, "text_muted", self.text_muted)?;
        insert_color(&mut object, "text_disabled", self.text_disabled)?;
        insert_color(&mut object, "accent", self.accent)?;
        insert_color(&mut object, "accent_text", self.accent_text)?;
        insert_color(&mut object, "success", self.success)?;
        insert_color(&mut object, "warning", self.warning)?;
        insert_color(&mut object, "danger", self.danger)?;
        insert_color(&mut object, "scrollbar", self.scrollbar)?;
        insert_color(&mut object, "selection", self.selection)?;
        insert_color(&mut object, "shadow", self.shadow)?;
        object.insert("button", self.button.to_json()?)?;
        object.insert("panel", self.panel.to_json()?)?;
        object.insert("input", self.input.to_json()?)?;
        object.insert("tab", self.tab.to_json()?)?;
        object.insert("tooltip", self.tooltip.to_json()?)?;
        object.insert("checkbox", self.checkbox.to_json()?)?;
        object.insert("slider", self.slider.to_json()?)?;
        Ok(object)
    }

    /// Deserialize from a JSON object.
    pub fn from_json(value: Option<&JsonValue>) -> Result<Self, UiError> {
        let object = json_object(value, "colors")?;
        Ok(Self {
            background: json_color(object.get("background"), "background")?,
            surface: json_color(object.get("surface"), "surface")?,
            surface_alt: json_color(object.get("surface_alt"), "surface_alt")?,
            border: json_color(object.get("border"), "border")?,
            text: json_color(object.get("text"), "text")?,
            text_muted: json_color(object.get("text_muted"), "text_muted")?,
            text_disabled: json_color(object.get("text_disabled"), "text_disabled")?,
            accent: json_color(object.get("accent"), "accent")?,
            accent_text: json_color(object.get("accent_text"), "accent_text")?,
            success: json_color(object.get("success"), "success")?,
            warning: json_color(object.get("warning"), "warning")?,
            danger: json_color(object.get("danger"), "danger")?,
            scrollbar: json_color(object.get("scrollbar"), "scrollbar")?,
            selection: json_color(object.get("selection"), "selection")?,
            shadow: json_color(object.get("shadow"), "shadow")?,
            button: StateColors::from_json(object.get("button"), "button")?,
            panel: StateColors::from_json(object.get("panel"), "panel")?,
            input: StateColors::from_json(object.get("input"), "input")?,
            tab: StateColors::from_json(object.get("tab"), "tab")?,
            tooltip: StateColors::from_json(object.get("tooltip"), "tooltip")?,
            checkbox: StateColors::from_json(object.get("checkbox"), "checkbox")?,
            slider: SliderColors::from_json(object.get("slider"), "slider")?,
        })
    }
}

/// Complete UI theme: colors, spacing, radii, text tokens, and a global scale.
#[derive(Clone, Debug, PartialEq)]
pub struct UiTheme {
    /// Global UI scale multiplier.
    pub scale: f32,
    /// Color tokens.
    pub colors: UiColors,
    /// Spacing tokens.
    pub spacing: UiSpacing,
    /// Corner radius tokens.
    pub radii: UiRadii,
    /// Text tokens.
    pub text: UiTextTheme,
}

impl UiTheme {
    /// Create a theme, validating all tokens.
    pub fn new(
        scale: f32,
        colors: UiColors,
        spacing: UiSpacing,
        radii: UiRadii,
        text: UiTextTheme,
    ) -> Result<Self, UiError> {
        let theme = Self {
            scale,
            colors,
            spacing,
            radii,
            text,
        };
        theme.validate()?;
        Ok(theme)
    }

    /// The default dark theme.
    #[must_use]
    pub fn dark() -> Self {
        Self {
            scale: 1.0,
            colors: UiColors::dark(),
            spacing: UiSpacing::new(
                2.0,
                4.0,
                8.0,
                16.0,
                32.0,
                Insets::new(8.0),
                Insets::new(4.0),
            )
            .unwrap_or(
                UiSpacing::new(
                    2.0,
                    4.0,
                    8.0,
                    16.0,
                    32.0,
                    Insets::new(8.0),
                    Insets::new(4.0),
                )
                .unwrap_or(UiSpacing {
                    xs: 2.0,
                    sm: 4.0,
                    md: 8.0,
                    lg: 16.0,
                    xl: 32.0,
                    padding: Insets::new(8.0),
                    margin: Insets::new(4.0),
                }),
            ),
            radii: UiRadii::new(0.0, 2.0, 4.0, 8.0, 999.0).unwrap_or(UiRadii {
                none: 0.0,
                sm: 2.0,
                md: 4.0,
                lg: 8.0,
                pill: 999.0,
            }),
            text: UiTextTheme::new(
                UiTextSizes::new(11.0, 13.0, 16.0, 20.0, 28.0).unwrap_or(UiTextSizes {
                    sm: 11.0,
                    md: 13.0,
                    lg: 16.0,
                    xl: 20.0,
                    display: 28.0,
                }),
                1.35,
                0.0,
            )
            .unwrap_or(UiTextTheme {
                sizes: UiTextSizes {
                    sm: 11.0,
                    md: 13.0,
                    lg: 16.0,
                    xl: 20.0,
                    display: 28.0,
                },
                line_height: 1.35,
                letter_spacing: 0.0,
            }),
        }
    }

    /// A light theme.
    #[must_use]
    pub fn light() -> Self {
        Self {
            scale: 1.0,
            colors: UiColors::light(),
            spacing: UiSpacing::new(
                2.0,
                4.0,
                8.0,
                16.0,
                32.0,
                Insets::new(8.0),
                Insets::new(4.0),
            )
            .unwrap_or(UiSpacing {
                xs: 2.0,
                sm: 4.0,
                md: 8.0,
                lg: 16.0,
                xl: 32.0,
                padding: Insets::new(8.0),
                margin: Insets::new(4.0),
            }),
            radii: UiRadii::new(0.0, 2.0, 4.0, 8.0, 999.0).unwrap_or(UiRadii {
                none: 0.0,
                sm: 2.0,
                md: 4.0,
                lg: 8.0,
                pill: 999.0,
            }),
            text: UiTextTheme::new(
                UiTextSizes::new(11.0, 13.0, 16.0, 20.0, 28.0).unwrap_or(UiTextSizes {
                    sm: 11.0,
                    md: 13.0,
                    lg: 16.0,
                    xl: 20.0,
                    display: 28.0,
                }),
                1.35,
                0.0,
            )
            .unwrap_or(UiTextTheme {
                sizes: UiTextSizes {
                    sm: 11.0,
                    md: 13.0,
                    lg: 16.0,
                    xl: 20.0,
                    display: 28.0,
                },
                line_height: 1.35,
                letter_spacing: 0.0,
            }),
        }
    }

    /// Validate the scale and all token groups.
    pub fn validate(&self) -> Result<(), UiError> {
        if !self.scale.is_finite() || self.scale <= 0.0 {
            return Err(UiError::InvalidRange {
                context: "theme scale",
                value: self.scale,
            });
        }
        self.spacing.validate()?;
        self.radii.validate()?;
        self.text.validate()?;
        Ok(())
    }

    /// Return a copy scaled by `factor`.
    pub fn scaled(&self, factor: f32) -> Result<Self, UiError> {
        if !factor.is_finite() || factor <= 0.0 {
            return Err(UiError::InvalidRange {
                context: "theme scale factor",
                value: factor,
            });
        }
        let scale = self.scale * factor;
        if !scale.is_finite() {
            return Err(UiError::ArithmeticOverflow("theme scale"));
        }
        let result = Self {
            scale,
            colors: self.colors.clone(),
            spacing: self.spacing.scaled(factor)?,
            radii: self.radii.scaled(factor)?,
            text: self.text.scaled(factor)?,
        };
        result.validate()?;
        Ok(result)
    }

    /// Override the global scale.
    pub fn with_scale(mut self, scale: f32) -> Result<Self, UiError> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(UiError::InvalidRange {
                context: "theme scale",
                value: scale,
            });
        }
        self.scale = scale;
        self.validate()?;
        Ok(self)
    }

    /// Serialize to the engine's JSON value model.
    pub fn to_json(&self) -> Result<JsonValue, UiError> {
        let mut object = JsonValue::object();
        object.insert("schema_version", JsonValue::number(1.0)?)?;
        insert_f32(&mut object, "scale", self.scale)?;
        object.insert("colors", self.colors.to_json()?)?;
        object.insert("spacing", self.spacing.to_json()?)?;
        object.insert("radii", self.radii.to_json()?)?;
        object.insert("text", self.text.to_json()?)?;
        Ok(object)
    }

    /// Deserialize from the engine's JSON value model.
    pub fn from_json(value: &JsonValue) -> Result<Self, UiError> {
        let version = value
            .get("schema_version")
            .and_then(JsonValue::as_u64)
            .ok_or_else(|| UiError::Serialization("missing theme schema_version".to_string()))?;
        if version != 1 {
            return Err(UiError::Serialization(format!(
                "unsupported theme schema version {version}"
            )));
        }
        let theme = Self {
            scale: json_f32(value.get("scale"), "scale")?,
            colors: UiColors::from_json(value.get("colors"))?,
            spacing: UiSpacing::from_json(value.get("spacing"), "spacing")?,
            radii: UiRadii::from_json(value.get("radii"), "radii")?,
            text: UiTextTheme::from_json(value.get("text"), "text")?,
        };
        theme.validate()?;
        Ok(theme)
    }

    /// Serialize to a pretty JSON string.
    pub fn to_json_string(&self) -> Result<String, UiError> {
        Ok(json::to_string_pretty(&self.to_json()?)?)
    }

    /// Deserialize from a JSON string.
    pub fn from_json_str(text: &str) -> Result<Self, UiError> {
        Self::from_json(&json::parse(text)?)
    }
}

impl Default for UiTheme {
    fn default() -> Self {
        Self::dark()
    }
}

// ---------------------------------------------------------------------------
// JSON helpers
// ---------------------------------------------------------------------------

fn json_object<'a>(value: Option<&'a JsonValue>, field: &str) -> Result<&'a JsonValue, UiError> {
    value.ok_or_else(|| UiError::Serialization(format!("missing field {field}")))
}

fn json_f64(value: Option<&JsonValue>, field: &str) -> Result<f64, UiError> {
    let value = json_object(value, field)?;
    match value {
        JsonValue::Number(number) if number.is_finite() => Ok(*number),
        _ => Err(UiError::Serialization(format!(
            "invalid numeric field {field}"
        ))),
    }
}

fn json_f32(value: Option<&JsonValue>, field: &str) -> Result<f32, UiError> {
    let number = json_f64(value, field)?;
    if number < f64::from(f32::MIN) || number > f64::from(f32::MAX) {
        return Err(UiError::Serialization(format!(
            "field {field} exceeds f32 range"
        )));
    }
    Ok(number as f32)
}

fn json_string(value: Option<&JsonValue>, field: &str) -> Result<String, UiError> {
    let value = json_object(value, field)?;
    value
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| UiError::Serialization(format!("invalid string field {field}")))
}

fn json_color(value: Option<&JsonValue>, field: &str) -> Result<Color, UiError> {
    Color::from_hex(&json_string(value, field)?)
}

fn insert_f32(object: &mut JsonValue, key: &str, value: f32) -> Result<(), UiError> {
    object.insert(key, JsonValue::number(f64::from(value))?)?;
    Ok(())
}

fn insert_color(object: &mut JsonValue, key: &str, color: Color) -> Result<(), UiError> {
    object.insert(key, JsonValue::string(color.to_hex()))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Retained memory
// ---------------------------------------------------------------------------

/// Interaction flags retained for a widget.
///
/// Flags are stored as a compact bit set and accessed through named methods so callers
/// cannot place the state in an inconsistent combination of loose booleans.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InteractionState(u8);

impl InteractionState {
    /// Pointer is over the widget.
    pub const HOVERED: Self = Self(1 << 0);
    /// Pointer button is held on the widget.
    pub const PRESSED: Self = Self(1 << 1);
    /// Pointer is captured by the widget.
    pub const CAPTURED: Self = Self(1 << 2);
    /// Widget has keyboard focus.
    pub const FOCUSED: Self = Self(1 << 3);
    /// Widget is active (pressed or toggled).
    pub const ACTIVE: Self = Self(1 << 4);
    /// Widget accepts interaction.
    pub const ENABLED: Self = Self(1 << 5);

    /// Create a state with no transient flags and interaction enabled.
    #[must_use]
    pub const fn new() -> Self {
        Self(Self::ENABLED.0)
    }

    /// Wrap raw flag bits.
    #[must_use]
    pub const fn from_bits(bits: u8) -> Self {
        Self(bits)
    }

    /// Raw flag bits.
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Whether all flags in `other` are set.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// Insert flags. Returns `true` when the state changed.
    #[must_use]
    pub fn insert(&mut self, other: Self) -> bool {
        let changed = self.0 & other.0 != other.0;
        self.0 |= other.0;
        changed
    }

    /// Remove flags. Returns `true` when the state changed.
    #[must_use]
    pub fn remove(&mut self, other: Self) -> bool {
        let changed = self.0 & other.0 != 0;
        self.0 &= !other.0;
        changed
    }

    /// Whether the pointer is over the widget.
    #[must_use]
    pub const fn hovered(self) -> bool {
        self.contains(Self::HOVERED)
    }

    /// Whether a pointer button is held on the widget.
    #[must_use]
    pub const fn pressed(self) -> bool {
        self.contains(Self::PRESSED)
    }

    /// Whether the pointer is captured by the widget.
    #[must_use]
    pub const fn captured(self) -> bool {
        self.contains(Self::CAPTURED)
    }

    /// Whether the widget has keyboard focus.
    #[must_use]
    pub const fn focused(self) -> bool {
        self.contains(Self::FOCUSED)
    }

    /// Whether the widget is active.
    #[must_use]
    pub const fn active(self) -> bool {
        self.contains(Self::ACTIVE)
    }

    /// Whether the widget accepts interaction.
    #[must_use]
    pub const fn enabled(self) -> bool {
        self.contains(Self::ENABLED)
    }

    /// Update the hover flag.
    pub fn set_hovered(&mut self, value: bool) {
        self.set(Self::HOVERED, value);
    }

    /// Update the pressed flag.
    pub fn set_pressed(&mut self, value: bool) {
        self.set(Self::PRESSED, value);
    }

    /// Update the captured flag.
    pub fn set_captured(&mut self, value: bool) {
        self.set(Self::CAPTURED, value);
    }

    /// Update the focused flag.
    pub fn set_focused(&mut self, value: bool) {
        self.set(Self::FOCUSED, value);
    }

    /// Update the active flag.
    pub fn set_active(&mut self, value: bool) {
        self.set(Self::ACTIVE, value);
    }

    /// Update the enabled flag.
    pub fn set_enabled(&mut self, value: bool) {
        self.set(Self::ENABLED, value);
    }

    /// Derive the visual state used to look up theme colors.
    #[must_use]
    pub fn visual(self) -> UiVisualState {
        UiVisualState::new(
            self.hovered(),
            self.active() || self.pressed(),
            !self.enabled(),
        )
    }

    fn set(&mut self, flag: Self, value: bool) {
        if value {
            self.0 |= flag.0;
        } else {
            self.0 &= !flag.0;
        }
    }
}

impl Default for InteractionState {
    fn default() -> Self {
        Self::new()
    }
}

/// Per-pointer drag progress for a widget.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DragState {
    /// Widget being dragged.
    pub widget: UiId,
    /// Pointer performing the drag.
    pub pointer: PointerId,
    /// Button that started the drag.
    pub button: PointerButton,
    /// Position where the press started.
    pub start_position: Vec2,
    /// Latest pointer position.
    pub last_position: Vec2,
    /// Offset from the start position.
    pub offset: Vec2,
    /// Distance from the start position.
    pub distance: f32,
    /// Whether the drag threshold has been exceeded.
    pub started: bool,
}

/// Pointer capture record stored in [`UiMemory`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Capture {
    /// Capturing pointer.
    pub pointer: PointerId,
    /// Widget receiving the pointer.
    pub widget: UiId,
    /// Button that started the capture.
    pub button: PointerButton,
    /// Position where the press started.
    pub start_position: Vec2,
    /// Latest pointer position.
    pub last_position: Vec2,
}

impl Capture {
    /// Create a capture record.
    #[must_use]
    pub fn new(
        pointer: PointerId,
        widget: UiId,
        button: PointerButton,
        start_position: Vec2,
    ) -> Self {
        Self {
            pointer,
            widget,
            button,
            start_position,
            last_position: start_position,
        }
    }
}

/// Retained state for a single widget id.
#[derive(Clone, Debug, PartialEq)]
pub struct WidgetState {
    /// Interaction flags.
    pub interaction: InteractionState,
    /// Current scroll offset in logical pixels.
    pub scroll_offset: Vec2,
    /// Maximum scroll offset (content size minus viewport size).
    pub scroll_extent: Vec2,
    /// Active drag state, if this widget is being dragged.
    pub drag: Option<DragState>,
    /// Accumulated text input for text widgets.
    pub text: String,
    /// Last frame in which the widget was registered.
    pub last_seen_frame: u64,
    /// Frame in which the widget first appeared.
    pub born_frame: u64,
}

impl WidgetState {
    /// Create state for a widget appearing at `frame`.
    #[must_use]
    pub fn new(frame: u64) -> Self {
        Self {
            interaction: InteractionState::new(),
            scroll_offset: Vec2::ZERO,
            scroll_extent: Vec2::ZERO,
            drag: None,
            text: String::new(),
            last_seen_frame: frame,
            born_frame: frame,
        }
    }

    /// Number of frames since the widget first appeared.
    #[must_use]
    pub fn age(&self, frame: u64) -> u64 {
        frame.saturating_sub(self.born_frame)
    }

    /// Whether the widget was seen within `grace` frames of `frame`.
    #[must_use]
    pub fn is_fresh(&self, frame: u64, grace: u32) -> bool {
        frame.saturating_sub(self.last_seen_frame) <= u64::from(grace)
    }
}

/// Easing functions for widget animations.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub enum Easing {
    /// Constant speed.
    #[default]
    Linear,
    /// Quadratic ease-in.
    EaseInQuad,
    /// Quadratic ease-out.
    EaseOutQuad,
    /// Quadratic ease-in-out.
    EaseInOutQuad,
    /// Cubic ease-in.
    EaseInCubic,
    /// Cubic ease-out.
    EaseOutCubic,
    /// Cubic ease-in-out.
    EaseInOutCubic,
}

impl Easing {
    /// Evaluate the easing at `t` (clamped to `0..=1`).
    #[must_use]
    pub fn apply(self, t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        match self {
            Self::Linear => t,
            Self::EaseInQuad => t * t,
            Self::EaseOutQuad => t * (2.0 - t),
            Self::EaseInOutQuad => {
                if t < 0.5 {
                    2.0 * t * t
                } else {
                    -1.0 + (4.0 - 2.0 * t) * t
                }
            }
            Self::EaseInCubic => t * t * t,
            Self::EaseOutCubic => {
                let inverse = t - 1.0;
                inverse * inverse * inverse + 1.0
            }
            Self::EaseInOutCubic => {
                if t < 0.5 {
                    4.0 * t * t * t
                } else {
                    let inverse = 2.0 * t - 2.0;
                    inverse * inverse * inverse * 0.5 + 1.0
                }
            }
        }
    }
}

/// A single scalar animation bound to a widget id.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Animation {
    /// Start value.
    pub from: f32,
    /// End value.
    pub to: f32,
    /// Elapsed seconds.
    pub elapsed: f32,
    /// Total duration in seconds.
    pub duration: f32,
    /// Easing function.
    pub easing: Easing,
    /// Current value.
    pub value: f32,
    /// Whether the animation reached its target.
    pub finished: bool,
}

impl Animation {
    /// Create an animation, validating the payload.
    pub fn new(from: f32, to: f32, duration: f32, easing: Easing) -> Result<Self, UiError> {
        ensure_finite(&[from, to, duration], "animation")?;
        if duration <= 0.0 {
            return Err(UiError::InvalidRange {
                context: "animation duration",
                value: duration,
            });
        }
        Ok(Self {
            from,
            to,
            elapsed: 0.0,
            duration,
            easing,
            value: from,
            finished: false,
        })
    }

    /// Progress in `0..=1`.
    #[must_use]
    pub fn progress(&self) -> f32 {
        if self.duration <= 0.0 {
            1.0
        } else {
            (self.elapsed / self.duration).clamp(0.0, 1.0)
        }
    }
}

/// Snapshot taken at `begin_frame` so a frame can be rolled back.
#[derive(Clone, Debug, PartialEq)]
struct MemoryCheckpoint {
    frame: u64,
    viewport: Vec2,
    dt: f32,
    hovered: Option<UiId>,
    pressed: Option<UiId>,
    focused: Option<UiId>,
    drag: Option<DragState>,
    captures: BTreeMap<PointerId, Capture>,
    widgets: BTreeMap<UiId, WidgetState>,
    animations: BTreeMap<UiId, Animation>,
    window_focused: bool,
}

/// Retained UI state that survives across frames.
///
/// The memory is the single source of truth for hover, press, focus, pointer capture,
/// drag, scroll offsets, per-widget text, and animations. Widgets mark themselves as
/// seen during routing; states that disappear are pruned after `purge_grace` frames.
#[derive(Clone, Debug, PartialEq)]
pub struct UiMemory {
    frame: u64,
    viewport: Vec2,
    dt: f32,
    hovered: Option<UiId>,
    pressed: Option<UiId>,
    focused: Option<UiId>,
    drag: Option<DragState>,
    captures: BTreeMap<PointerId, Capture>,
    widgets: BTreeMap<UiId, WidgetState>,
    animations: BTreeMap<UiId, Animation>,
    purge_grace: u32,
    window_focused: bool,
    checkpoint: Option<Box<MemoryCheckpoint>>,
}

impl UiMemory {
    /// Create empty memory with a one-frame prune grace.
    #[must_use]
    pub fn new() -> Self {
        Self {
            frame: 0,
            viewport: Vec2::ZERO,
            dt: 0.0,
            hovered: None,
            pressed: None,
            focused: None,
            drag: None,
            captures: BTreeMap::new(),
            widgets: BTreeMap::new(),
            animations: BTreeMap::new(),
            purge_grace: 1,
            window_focused: true,
            checkpoint: None,
        }
    }

    /// Set how many frames a widget may be absent before its state is pruned.
    pub fn set_purge_grace(&mut self, grace: u32) {
        self.purge_grace = grace;
    }

    /// Current prune grace.
    #[must_use]
    pub fn purge_grace(&self) -> u32 {
        self.purge_grace
    }

    /// Begin a frame: advance the frame counter, tick animations, and checkpoint state.
    pub fn begin_frame(&mut self, input: &UiInput) -> Result<(), UiError> {
        let frame = self
            .frame
            .checked_add(1)
            .ok_or(UiError::ArithmeticOverflow("frame counter"))?;
        self.frame = frame;
        self.viewport = input.viewport();
        self.dt = input.dt();
        self.window_focused = input.focused();
        self.tick_animations(self.dt)?;
        self.checkpoint = Some(Box::new(MemoryCheckpoint {
            frame: self.frame,
            viewport: self.viewport,
            dt: self.dt,
            hovered: self.hovered,
            pressed: self.pressed,
            focused: self.focused,
            drag: self.drag,
            captures: self.captures.clone(),
            widgets: self.widgets.clone(),
            animations: self.animations.clone(),
            window_focused: self.window_focused,
        }));
        Ok(())
    }

    /// End a frame: prune states for widgets that disappeared.
    pub fn end_frame(&mut self) -> Result<(), UiError> {
        let cutoff = self.frame.saturating_sub(u64::from(self.purge_grace));
        self.widgets
            .retain(|_, state| state.last_seen_frame >= cutoff);
        if let Some(hovered) = self.hovered {
            let stale = self
                .widgets
                .get(&hovered)
                .map_or(true, |state| state.last_seen_frame != self.frame);
            if stale {
                self.hovered = None;
            }
        }
        if let Some(pressed) = self.pressed {
            let stale = self
                .widgets
                .get(&pressed)
                .map_or(true, |state| state.last_seen_frame != self.frame);
            if stale {
                self.pressed = None;
            }
        }
        if let Some(focused) = self.focused {
            let stale = self
                .widgets
                .get(&focused)
                .map_or(true, |state| state.last_seen_frame != self.frame);
            if stale {
                self.focused = None;
            }
        }
        if let Some(drag) = self.drag {
            let stale = self
                .widgets
                .get(&drag.widget)
                .map_or(true, |state| state.last_seen_frame != self.frame);
            if stale {
                self.drag = None;
            }
        }
        self.captures.retain(|_, capture| {
            self.widgets
                .get(&capture.widget)
                .is_some_and(|state| state.last_seen_frame == self.frame)
        });
        Ok(())
    }

    /// Restore the checkpoint taken by [`UiMemory::begin_frame`].
    pub fn rollback(&mut self) -> Result<(), UiError> {
        let checkpoint = self.checkpoint.take().ok_or(UiError::InvalidFrameState {
            expected: "frame checkpoint",
            actual: "none",
        })?;
        self.frame = checkpoint.frame;
        self.viewport = checkpoint.viewport;
        self.dt = checkpoint.dt;
        self.hovered = checkpoint.hovered;
        self.pressed = checkpoint.pressed;
        self.focused = checkpoint.focused;
        self.drag = checkpoint.drag;
        self.captures = checkpoint.captures;
        self.widgets = checkpoint.widgets;
        self.animations = checkpoint.animations;
        self.window_focused = checkpoint.window_focused;
        Ok(())
    }

    /// Reset all retained state, keeping the configured purge grace.
    pub fn clear(&mut self) {
        self.frame = 0;
        self.viewport = Vec2::ZERO;
        self.dt = 0.0;
        self.hovered = None;
        self.pressed = None;
        self.focused = None;
        self.drag = None;
        self.captures.clear();
        self.widgets.clear();
        self.animations.clear();
        self.window_focused = true;
        self.checkpoint = None;
    }

    /// Current frame counter.
    #[must_use]
    pub fn frame(&self) -> u64 {
        self.frame
    }

    /// Current viewport size.
    #[must_use]
    pub fn viewport(&self) -> Vec2 {
        self.viewport
    }

    /// Current frame delta.
    #[must_use]
    pub fn dt(&self) -> f32 {
        self.dt
    }

    /// Update the viewport size.
    pub fn set_viewport(&mut self, viewport: Vec2) -> Result<(), UiError> {
        ensure_finite(&[viewport.x, viewport.y], "viewport")?;
        if viewport.x < 0.0 || viewport.y < 0.0 {
            return Err(UiError::InvalidGeometry {
                context: "viewport size",
            });
        }
        self.viewport = viewport;
        Ok(())
    }

    /// Whether the window has keyboard focus.
    #[must_use]
    pub fn window_focused(&self) -> bool {
        self.window_focused
    }

    /// Update window focus.
    pub fn set_window_focused(&mut self, focused: bool) {
        self.window_focused = focused;
    }

    /// Mark a widget as seen in the current frame.
    pub fn mark_seen(&mut self, id: UiId) {
        let frame = self.frame;
        let state = self
            .widgets
            .entry(id)
            .or_insert_with(|| WidgetState::new(frame));
        state.last_seen_frame = frame;
    }

    /// Widget state lookup.
    #[must_use]
    pub fn widget(&self, id: UiId) -> Option<&WidgetState> {
        self.widgets.get(&id)
    }

    /// Mutable widget state lookup.
    #[must_use]
    pub fn widget_mut(&mut self, id: UiId) -> Option<&mut WidgetState> {
        self.widgets.get_mut(&id)
    }

    /// Iterate all retained widget states.
    pub fn widgets(&self) -> impl Iterator<Item = (UiId, &WidgetState)> {
        self.widgets.iter().map(|(id, state)| (*id, state))
    }

    /// Number of retained widget states.
    #[must_use]
    pub fn widget_count(&self) -> usize {
        self.widgets.len()
    }

    /// Iterate all animations.
    pub fn animations(&self) -> impl Iterator<Item = (UiId, &Animation)> {
        self.animations
            .iter()
            .map(|(id, animation)| (*id, animation))
    }

    /// Number of animations.
    #[must_use]
    pub fn animation_count(&self) -> usize {
        self.animations.len()
    }

    /// Current hover id.
    #[must_use]
    pub fn hovered(&self) -> Option<UiId> {
        self.hovered
    }

    /// Current pressed id.
    #[must_use]
    pub fn pressed(&self) -> Option<UiId> {
        self.pressed
    }

    /// Current focus id.
    #[must_use]
    pub fn focused(&self) -> Option<UiId> {
        self.focused
    }

    /// Current drag state.
    #[must_use]
    pub fn drag(&self) -> Option<DragState> {
        self.drag
    }

    /// Whether a widget is hovered.
    #[must_use]
    pub fn is_hovered(&self, id: UiId) -> bool {
        self.hovered == Some(id)
    }

    /// Whether a widget is pressed.
    #[must_use]
    pub fn is_pressed(&self, id: UiId) -> bool {
        self.pressed == Some(id)
    }

    /// Whether a widget is focused.
    #[must_use]
    pub fn is_focused(&self, id: UiId) -> bool {
        self.focused == Some(id)
    }

    /// Whether a widget is captured by any pointer.
    #[must_use]
    pub fn is_captured(&self, id: UiId) -> bool {
        self.captures.values().any(|capture| capture.widget == id)
    }

    /// Set the hover id, updating widget flags.
    pub fn set_hovered(&mut self, id: Option<UiId>) {
        if self.hovered == id {
            return;
        }
        if let Some(previous) = self.hovered {
            if let Some(state) = self.widgets.get_mut(&previous) {
                state.interaction.set_hovered(false);
            }
        }
        self.hovered = id;
        if let Some(id) = id {
            if let Some(state) = self.widgets.get_mut(&id) {
                state.interaction.set_hovered(true);
            }
        }
    }

    /// Set the pressed id, updating widget flags.
    pub fn set_pressed(&mut self, id: Option<UiId>) {
        if self.pressed == id {
            return;
        }
        if let Some(previous) = self.pressed {
            if let Some(state) = self.widgets.get_mut(&previous) {
                state.interaction.set_pressed(false);
                state.interaction.set_active(false);
            }
        }
        self.pressed = id;
        if let Some(id) = id {
            if let Some(state) = self.widgets.get_mut(&id) {
                state.interaction.set_pressed(true);
                state.interaction.set_active(true);
            }
        }
    }

    /// Set the focus id, updating widget flags.
    pub fn set_focused(&mut self, id: Option<UiId>) {
        if self.focused == id {
            return;
        }
        if let Some(previous) = self.focused {
            if let Some(state) = self.widgets.get_mut(&previous) {
                state.interaction.set_focused(false);
            }
        }
        self.focused = id;
        if let Some(id) = id {
            if let Some(state) = self.widgets.get_mut(&id) {
                state.interaction.set_focused(true);
            }
        }
    }

    /// Set a widget's enabled flag.
    pub fn set_enabled(&mut self, id: UiId, enabled: bool) {
        if let Some(state) = self.widgets.get_mut(&id) {
            state.interaction.set_enabled(enabled);
        }
    }

    /// Set or clear a widget's captured flag.
    pub fn mark_captured(&mut self, id: UiId, captured: bool) {
        if let Some(state) = self.widgets.get_mut(&id) {
            state.interaction.set_captured(captured);
        }
    }

    /// Advance focus through `order`.
    ///
    /// `order` is expected to be the frame's focus order (layer order, then registration
    /// order). With no current focus, Tab selects the first entry and Shift+Tab the last.
    pub fn step_focus(&mut self, order: &[UiId], forward: bool) -> Option<UiId> {
        let focusable: Vec<UiId> = order
            .iter()
            .copied()
            .filter(|id| {
                self.widgets
                    .get(id)
                    .is_some_and(|state| state.interaction.enabled())
            })
            .collect();
        if focusable.is_empty() {
            self.set_focused(None);
            return None;
        }
        let next = match self
            .focused
            .and_then(|current| focusable.iter().position(|id| *id == current))
        {
            Some(index) => {
                let len = focusable.len();
                let step = if forward { 1 } else { len - 1 };
                Some(focusable[(index + step) % len])
            }
            None => {
                if forward {
                    focusable.first().copied()
                } else {
                    focusable.last().copied()
                }
            }
        };
        let next = next?;
        self.set_focused(Some(next));
        Some(next)
    }

    /// Current scroll offset for a widget.
    #[must_use]
    pub fn scroll_offset(&self, id: UiId) -> Vec2 {
        self.widgets
            .get(&id)
            .map_or(Vec2::ZERO, |state| state.scroll_offset)
    }

    /// Current scroll extent for a widget.
    #[must_use]
    pub fn scroll_extent(&self, id: UiId) -> Vec2 {
        self.widgets
            .get(&id)
            .map_or(Vec2::ZERO, |state| state.scroll_extent)
    }

    /// Set the scroll extent for a widget.
    pub fn set_scroll_extent(&mut self, id: UiId, extent: Vec2) -> Result<(), UiError> {
        ensure_finite(&[extent.x, extent.y], "scroll extent")?;
        if extent.x < 0.0 || extent.y < 0.0 {
            return Err(UiError::InvalidGeometry {
                context: "scroll extent must be non-negative",
            });
        }
        self.mark_seen(id);
        if let Some(state) = self.widgets.get_mut(&id) {
            state.scroll_extent = extent;
            state.scroll_offset = state.scroll_offset.clamp(Vec2::ZERO, extent);
        }
        Ok(())
    }

    /// Set the scroll offset, clamped to the widget's extent.
    pub fn set_scroll_offset(&mut self, id: UiId, offset: Vec2) -> Result<(), UiError> {
        ensure_finite(&[offset.x, offset.y], "scroll offset")?;
        let extent = self.scroll_extent(id);
        let clamped = offset.clamp(Vec2::ZERO, extent);
        if let Some(state) = self.widgets.get_mut(&id) {
            state.scroll_offset = clamped;
        }
        Ok(())
    }

    /// Scroll by `delta`, clamped to the widget's extent. Returns the new offset.
    pub fn scroll_by(&mut self, id: UiId, delta: Vec2) -> Result<Vec2, UiError> {
        ensure_finite(&[delta.x, delta.y], "scroll delta")?;
        let current = self.scroll_offset(id);
        let extent = self.scroll_extent(id);
        let next = (current + delta).clamp(Vec2::ZERO, extent);
        if let Some(state) = self.widgets.get_mut(&id) {
            state.scroll_offset = next;
        }
        Ok(next)
    }

    /// Start an animation from `from` to `to`.
    pub fn animate(
        &mut self,
        id: UiId,
        from: f32,
        to: f32,
        duration: f32,
        easing: Easing,
    ) -> Result<(), UiError> {
        self.animations
            .insert(id, Animation::new(from, to, duration, easing)?);
        Ok(())
    }

    /// Start an animation from the widget's current animation value to `to`.
    pub fn animate_to(
        &mut self,
        id: UiId,
        to: f32,
        duration: f32,
        easing: Easing,
    ) -> Result<(), UiError> {
        let from = self
            .animations
            .get(&id)
            .map_or(0.0, |animation| animation.value);
        self.animate(id, from, to, duration, easing)
    }

    /// Animation lookup.
    #[must_use]
    pub fn animation(&self, id: UiId) -> Option<&Animation> {
        self.animations.get(&id)
    }

    /// Mutable animation lookup.
    #[must_use]
    pub fn animation_mut(&mut self, id: UiId) -> Option<&mut Animation> {
        self.animations.get_mut(&id)
    }

    /// Current animation value.
    #[must_use]
    pub fn animation_value(&self, id: UiId) -> Option<f32> {
        self.animations.get(&id).map(|animation| animation.value)
    }

    /// Advance all animations by `dt` seconds.
    pub fn tick_animations(&mut self, dt: f32) -> Result<(), UiError> {
        if !dt.is_finite() || dt < 0.0 {
            return Err(UiError::InvalidRange {
                context: "animation dt",
                value: dt,
            });
        }
        for animation in self.animations.values_mut() {
            if animation.finished {
                continue;
            }
            animation.elapsed += dt;
            let t = animation.progress();
            animation.value =
                animation.from + (animation.to - animation.from) * animation.easing.apply(t);
            if animation.elapsed >= animation.duration {
                animation.value = animation.to;
                animation.finished = true;
            }
            if !animation.value.is_finite() {
                return Err(UiError::ArithmeticOverflow("animation value"));
            }
        }
        Ok(())
    }

    /// Remove animations that reached their target.
    pub fn prune_finished_animations(&mut self) -> usize {
        let before = self.animations.len();
        self.animations.retain(|_, animation| !animation.finished);
        before - self.animations.len()
    }

    /// Start a drag for `widget`.
    pub fn begin_drag(
        &mut self,
        widget: UiId,
        pointer: PointerId,
        button: PointerButton,
        start_position: Vec2,
    ) -> Result<(), UiError> {
        ensure_finite(&[start_position.x, start_position.y], "drag start position")?;
        let drag = DragState {
            widget,
            pointer,
            button,
            start_position,
            last_position: start_position,
            offset: Vec2::ZERO,
            distance: 0.0,
            started: false,
        };
        self.drag = Some(drag);
        if let Some(state) = self.widgets.get_mut(&widget) {
            state.drag = Some(drag);
        }
        Ok(())
    }

    /// Update the active drag. Returns whether the drag threshold was just exceeded.
    pub fn update_drag(
        &mut self,
        pointer: PointerId,
        position: Vec2,
        threshold: f32,
    ) -> Result<bool, UiError> {
        ensure_finite(&[position.x, position.y], "drag position")?;
        if !threshold.is_finite() || threshold < 0.0 {
            return Err(UiError::InvalidRange {
                context: "drag threshold",
                value: threshold,
            });
        }
        let Some(drag) = self.drag else {
            return Ok(false);
        };
        if drag.pointer != pointer {
            return Ok(false);
        }
        let mut updated = drag;
        updated.last_position = position;
        updated.offset = position - drag.start_position;
        updated.distance = updated.offset.length();
        let mut just_started = false;
        if !updated.started && updated.distance >= threshold {
            updated.started = true;
            just_started = true;
        }
        self.drag = Some(updated);
        if let Some(state) = self.widgets.get_mut(&drag.widget) {
            state.drag = Some(updated);
        }
        Ok(just_started)
    }

    /// End the drag for `pointer`, if it owns the active drag.
    #[must_use]
    pub fn end_drag(&mut self, pointer: PointerId) -> Option<DragState> {
        let drag = self.drag?;
        if drag.pointer != pointer {
            return None;
        }
        self.drag = None;
        if let Some(state) = self.widgets.get_mut(&drag.widget) {
            state.drag = None;
        }
        Some(drag)
    }

    /// Store a pointer capture.
    pub fn set_capture(&mut self, capture: Capture) {
        self.captures.insert(capture.pointer, capture);
    }

    /// Capture for a pointer.
    #[must_use]
    pub fn capture(&self, pointer: PointerId) -> Option<Capture> {
        self.captures.get(&pointer).copied()
    }

    /// Remove a pointer capture.
    #[must_use]
    pub fn remove_capture(&mut self, pointer: PointerId) -> Option<Capture> {
        self.captures.remove(&pointer)
    }

    /// Update the stored position for a capture.
    pub fn update_capture_position(&mut self, pointer: PointerId, position: Vec2) {
        if let Some(capture) = self.captures.get_mut(&pointer) {
            capture.last_position = position;
        }
    }

    /// Iterate captures.
    pub fn captures(&self) -> impl Iterator<Item = (PointerId, Capture)> + '_ {
        self.captures
            .iter()
            .map(|(pointer, capture)| (*pointer, *capture))
    }

    /// Append text to a widget's input buffer.
    pub fn append_text(&mut self, id: UiId, text: &str) {
        if let Some(state) = self.widgets.get_mut(&id) {
            state.text.push_str(text);
        }
    }

    /// Replace a widget's input buffer.
    pub fn set_text(&mut self, id: UiId, text: &str) {
        if let Some(state) = self.widgets.get_mut(&id) {
            state.text.clear();
            state.text.push_str(text);
        }
    }

    /// Current input buffer for a widget.
    #[must_use]
    pub fn text(&self, id: UiId) -> Option<&str> {
        self.widgets.get(&id).map(|state| state.text.as_str())
    }

    /// Clear a widget's input buffer.
    pub fn clear_text(&mut self, id: UiId) {
        if let Some(state) = self.widgets.get_mut(&id) {
            state.text.clear();
        }
    }
}

impl Default for UiMemory {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Draw list
// ---------------------------------------------------------------------------

/// Shader variant required by a batch.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum UiShader {
    /// Solid colored rectangles.
    Rect,
    /// Glyph atlas text.
    Text,
    /// Signed-distance-field rounded shapes.
    Sdf,
}

/// Configuration for [`UiLimits`].
///
/// Every field has a production default through [`UiLimitsConfig::default`], so callers
/// can override only the budgets they need with struct update syntax.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UiLimitsConfig {
    /// Maximum number of batches.
    pub max_batches: usize,
    /// Maximum vertices in one batch.
    pub max_vertices_per_batch: usize,
    /// Maximum indices in one batch.
    pub max_indices_per_batch: usize,
    /// Maximum total vertices across all batches.
    pub max_total_vertices: usize,
    /// Maximum total indices across all batches.
    pub max_total_indices: usize,
    /// Maximum texture requests per frame.
    pub max_textures: usize,
    /// Maximum registered widgets per frame.
    pub max_widgets: usize,
    /// Maximum defined layers.
    pub max_layers: usize,
}

impl UiLimitsConfig {
    /// Default production configuration.
    pub const DEFAULT: Self = Self {
        max_batches: 256,
        max_vertices_per_batch: 65_536,
        max_indices_per_batch: 65_536,
        max_total_vertices: 1_048_576,
        max_total_indices: 1_048_576,
        max_textures: 256,
        max_widgets: 4096,
        max_layers: 64,
    };
}

impl Default for UiLimitsConfig {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Budgets for draw-list construction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UiLimits {
    /// Maximum number of batches.
    pub max_batches: usize,
    /// Maximum vertices in one batch.
    pub max_vertices_per_batch: usize,
    /// Maximum indices in one batch.
    pub max_indices_per_batch: usize,
    /// Maximum total vertices across all batches.
    pub max_total_vertices: usize,
    /// Maximum total indices across all batches.
    pub max_total_indices: usize,
    /// Maximum texture requests per frame.
    pub max_textures: usize,
    /// Maximum registered widgets per frame.
    pub max_widgets: usize,
    /// Maximum defined layers.
    pub max_layers: usize,
}

impl UiLimits {
    /// Default production budgets.
    pub const DEFAULT: Self = Self::new(UiLimitsConfig::DEFAULT);

    /// Create a limit set from an explicit configuration.
    ///
    /// Every budget is taken from `config`; call [`UiLimits::validate`] before using
    /// custom budgets to reject zero limits.
    #[must_use]
    pub const fn new(config: UiLimitsConfig) -> Self {
        Self {
            max_batches: config.max_batches,
            max_vertices_per_batch: config.max_vertices_per_batch,
            max_indices_per_batch: config.max_indices_per_batch,
            max_total_vertices: config.max_total_vertices,
            max_total_indices: config.max_total_indices,
            max_textures: config.max_textures,
            max_widgets: config.max_widgets,
            max_layers: config.max_layers,
        }
    }

    /// Validate that every budget is non-zero.
    pub fn validate(&self) -> Result<(), UiError> {
        if self.max_batches == 0
            || self.max_vertices_per_batch == 0
            || self.max_indices_per_batch == 0
            || self.max_total_vertices == 0
            || self.max_total_indices == 0
            || self.max_textures == 0
            || self.max_widgets == 0
            || self.max_layers == 0
        {
            return Err(UiError::InvalidGeometry {
                context: "ui limits must be non-zero",
            });
        }
        Ok(())
    }

    /// Check a batch count.
    pub fn check_batches(&self, requested: usize) -> Result<(), UiError> {
        check_budget(UiLimitKind::Batches, requested, self.max_batches)
    }

    /// Check a per-batch vertex count.
    pub fn check_vertices_per_batch(&self, requested: usize) -> Result<(), UiError> {
        check_budget(
            UiLimitKind::VerticesPerBatch,
            requested,
            self.max_vertices_per_batch,
        )
    }

    /// Check a per-batch index count.
    pub fn check_indices_per_batch(&self, requested: usize) -> Result<(), UiError> {
        check_budget(
            UiLimitKind::IndicesPerBatch,
            requested,
            self.max_indices_per_batch,
        )
    }

    /// Check the total vertex count.
    pub fn check_total_vertices(&self, requested: usize) -> Result<(), UiError> {
        check_budget(
            UiLimitKind::TotalVertices,
            requested,
            self.max_total_vertices,
        )
    }

    /// Check the total index count.
    pub fn check_total_indices(&self, requested: usize) -> Result<(), UiError> {
        check_budget(UiLimitKind::TotalIndices, requested, self.max_total_indices)
    }

    /// Check the texture request count.
    pub fn check_textures(&self, requested: usize) -> Result<(), UiError> {
        check_budget(UiLimitKind::Textures, requested, self.max_textures)
    }

    /// Check the registered widget count.
    pub fn check_widgets(&self, requested: usize) -> Result<(), UiError> {
        check_budget(UiLimitKind::Widgets, requested, self.max_widgets)
    }

    /// Check the defined layer count.
    pub fn check_layers(&self, requested: usize) -> Result<(), UiError> {
        check_budget(UiLimitKind::Layers, requested, self.max_layers)
    }
}

fn check_budget(kind: UiLimitKind, requested: usize, limit: usize) -> Result<(), UiError> {
    if requested > limit {
        Err(UiError::LimitExceeded {
            kind,
            requested,
            limit,
        })
    } else {
        Ok(())
    }
}

/// A single draw vertex.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UiVertex {
    /// Position in physical pixels.
    pub pos: Vec2,
    /// Texture coordinates.
    pub uv: Vec2,
    /// Vertex color.
    pub color: Color,
    /// Backend-specific flags.
    pub flags: u32,
}

impl UiVertex {
    /// Create a vertex.
    #[must_use]
    pub const fn new(pos: Vec2, uv: Vec2, color: Color, flags: u32) -> Self {
        Self {
            pos,
            uv,
            color,
            flags,
        }
    }

    /// Validate position and UV finiteness.
    pub fn validate(&self) -> Result<(), UiError> {
        ensure_finite(&[self.pos.x, self.pos.y, self.uv.x, self.uv.y], "vertex")
    }
}

impl Default for UiVertex {
    fn default() -> Self {
        Self::new(Vec2::ZERO, Vec2::ZERO, Color::WHITE, 0)
    }
}

/// A geometry batch submitted to the renderer.
#[derive(Clone, Debug, PartialEq)]
pub struct UiBatch {
    /// Atlas or texture id.
    pub atlas_id: u32,
    /// Physical-pixel scissor rectangle.
    pub scissor: Option<ClipRect>,
    /// Shader required by this batch.
    pub shader: UiShader,
    /// Batch-local vertices.
    pub vertices: Vec<UiVertex>,
    /// Batch-local indices.
    pub indices: Vec<u32>,
}

impl UiBatch {
    /// Create an empty batch.
    #[must_use]
    pub const fn new(atlas_id: u32, shader: UiShader, scissor: Option<ClipRect>) -> Self {
        Self {
            atlas_id,
            scissor,
            shader,
            vertices: Vec::new(),
            indices: Vec::new(),
        }
    }

    /// Clear contents and reset metadata, releasing allocations.
    pub fn clear(&mut self) {
        self.atlas_id = 0;
        self.scissor = None;
        self.shader = UiShader::Rect;
        self.vertices = Vec::new();
        self.indices = Vec::new();
    }

    /// Clear contents while keeping the allocated vertex/index buffers.
    pub fn clear_retaining_capacity(&mut self) {
        self.vertices.clear();
        self.indices.clear();
    }

    /// Total allocated capacity in vertices plus indices.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.vertices.capacity() + self.indices.capacity()
    }

    /// Number of vertices.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    /// Number of indices.
    #[must_use]
    pub fn index_count(&self) -> usize {
        self.indices.len()
    }

    /// Whether the batch has no vertices.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty()
    }

    /// Tight bounds over vertex positions, if any.
    #[must_use]
    pub fn bounds(&self) -> Option<Rect> {
        let first = self.vertices.first()?;
        let mut min = first.pos;
        let mut max = first.pos;
        for vertex in self.vertices.iter().skip(1) {
            min = min.min(vertex.pos);
            max = max.max(vertex.pos);
        }
        Rect::new(min, max).ok()
    }

    /// Validate scissor, vertex payloads, and index ranges.
    pub fn validate(&self) -> Result<(), UiError> {
        if let Some(clip) = self.scissor {
            clip.validate()?;
        }
        for vertex in &self.vertices {
            vertex.validate()?;
        }
        let vertex_count = u32::try_from(self.vertices.len())
            .map_err(|_| UiError::ArithmeticOverflow("vertex count"))?;
        for &index in &self.indices {
            if index >= vertex_count {
                return Err(UiError::InvalidGeometry {
                    context: "batch index out of range",
                });
            }
        }
        UiLimits::DEFAULT.check_vertices_per_batch(self.vertices.len())?;
        UiLimits::DEFAULT.check_indices_per_batch(self.indices.len())?;
        Ok(())
    }

    /// Append a vertex, enforcing per-batch limits.
    pub fn push_vertex(&mut self, vertex: UiVertex) -> Result<(), UiError> {
        vertex.validate()?;
        UiLimits::DEFAULT.check_vertices_per_batch(self.vertices.len().saturating_add(1))?;
        self.vertices.push(vertex);
        Ok(())
    }

    /// Append an index, enforcing per-batch limits and range checks.
    pub fn push_index(&mut self, index: u32) -> Result<(), UiError> {
        UiLimits::DEFAULT.check_indices_per_batch(self.indices.len().saturating_add(1))?;
        let vertex_count = u32::try_from(self.vertices.len())
            .map_err(|_| UiError::ArithmeticOverflow("vertex count"))?;
        if index >= vertex_count {
            return Err(UiError::InvalidGeometry {
                context: "batch index out of range",
            });
        }
        self.indices.push(index);
        Ok(())
    }
}

/// A four-vertex quad with local indices `0..4`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UiQuad {
    /// Atlas or texture id.
    pub atlas_id: u32,
    /// Shader required by the quad.
    pub shader: UiShader,
    /// Four vertices in triangle order.
    pub vertices: [UiVertex; 4],
    /// Six local indices.
    pub indices: [u32; 6],
}

impl UiQuad {
    /// Create a quad.
    #[must_use]
    pub const fn new(
        atlas_id: u32,
        shader: UiShader,
        vertices: [UiVertex; 4],
        indices: [u32; 6],
    ) -> Self {
        Self {
            atlas_id,
            shader,
            vertices,
            indices,
        }
    }

    /// Validate vertices and local indices.
    pub fn validate(&self) -> Result<(), UiError> {
        for vertex in &self.vertices {
            vertex.validate()?;
        }
        for &index in &self.indices {
            if index > 3 {
                return Err(UiError::InvalidGeometry {
                    context: "quad index must be in 0..4",
                });
            }
        }
        Ok(())
    }
}

/// Pixel format for a texture request.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum TextureFormat {
    /// 8-bit RGBA.
    Rgba8,
    /// 8-bit BGRA.
    Bgra8,
    /// 8-bit alpha mask.
    Alpha8,
}

impl TextureFormat {
    /// Bytes per pixel.
    #[must_use]
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Rgba8 | Self::Bgra8 => 4,
            Self::Alpha8 => 1,
        }
    }
}

/// A texture the frame needs, optionally with its pixel data.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TextureRequest {
    /// Atlas or texture id.
    pub atlas_id: u32,
    /// Width in physical pixels.
    pub width: u32,
    /// Height in physical pixels.
    pub height: u32,
    /// Pixel format.
    pub format: TextureFormat,
    /// Pixel data, or empty for a metadata-only request.
    pub data: Vec<u8>,
}

impl TextureRequest {
    /// Create a texture request with pixel data.
    pub fn new(
        atlas_id: u32,
        width: u32,
        height: u32,
        format: TextureFormat,
        data: Vec<u8>,
    ) -> Result<Self, UiError> {
        let request = Self {
            atlas_id,
            width,
            height,
            format,
            data,
        };
        request.validate()?;
        Ok(request)
    }

    /// Create a metadata-only texture request.
    pub fn meta(
        atlas_id: u32,
        width: u32,
        height: u32,
        format: TextureFormat,
    ) -> Result<Self, UiError> {
        let request = Self {
            atlas_id,
            width,
            height,
            format,
            data: Vec::new(),
        };
        request.validate_dimensions()?;
        Ok(request)
    }

    /// Expected pixel-data length.
    pub fn expected_len(&self) -> Result<usize, UiError> {
        let width = usize::try_from(self.width)
            .map_err(|_| UiError::ArithmeticOverflow("texture width"))?;
        let height = usize::try_from(self.height)
            .map_err(|_| UiError::ArithmeticOverflow("texture height"))?;
        width
            .checked_mul(height)
            .and_then(|pixels| pixels.checked_mul(self.format.bytes_per_pixel()))
            .ok_or(UiError::ArithmeticOverflow("texture size"))
    }

    fn validate_dimensions(&self) -> Result<(), UiError> {
        if self.width == 0 || self.height == 0 {
            return Err(UiError::InvalidGeometry {
                context: "texture dimensions must be non-zero",
            });
        }
        let _ = self.expected_len()?;
        Ok(())
    }

    /// Validate dimensions and pixel-data length.
    pub fn validate(&self) -> Result<(), UiError> {
        self.validate_dimensions()?;
        if self.data.len() != self.expected_len()? {
            return Err(UiError::InvalidGeometry {
                context: "texture data length mismatch",
            });
        }
        Ok(())
    }
}

/// Texture requests accumulated during a frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TextureRequests {
    requests: Vec<TextureRequest>,
}

impl TextureRequests {
    /// Create an empty request list.
    #[must_use]
    pub fn new() -> Self {
        Self {
            requests: Vec::new(),
        }
    }

    /// Push a validated request, enforcing the texture budget.
    ///
    /// Both full requests and metadata-only requests are accepted; use
    /// [`TextureRequest::validate`] to check pixel-data length as well.
    pub fn push(&mut self, request: TextureRequest) -> Result<(), UiError> {
        request.validate_dimensions()?;
        UiLimits::DEFAULT.check_textures(self.requests.len().saturating_add(1))?;
        self.requests.push(request);
        Ok(())
    }

    /// Push a metadata-only request.
    pub fn request(
        &mut self,
        atlas_id: u32,
        width: u32,
        height: u32,
        format: TextureFormat,
    ) -> Result<(), UiError> {
        self.push(TextureRequest::meta(atlas_id, width, height, format)?)
    }

    /// Push a request with pixel data.
    pub fn texture(
        &mut self,
        atlas_id: u32,
        width: u32,
        height: u32,
        format: TextureFormat,
        data: Vec<u8>,
    ) -> Result<(), UiError> {
        self.push(TextureRequest::new(atlas_id, width, height, format, data)?)
    }

    /// Number of requests.
    #[must_use]
    pub fn len(&self) -> usize {
        self.requests.len()
    }

    /// Whether there are no requests.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.requests.is_empty()
    }

    /// Iterate requests.
    pub fn iter(&self) -> impl Iterator<Item = &TextureRequest> {
        self.requests.iter()
    }

    /// Look up a request by atlas id.
    #[must_use]
    pub fn get(&self, atlas_id: u32) -> Option<&TextureRequest> {
        self.requests
            .iter()
            .find(|request| request.atlas_id == atlas_id)
    }

    /// Whether a request exists for an atlas id.
    #[must_use]
    pub fn contains(&self, atlas_id: u32) -> bool {
        self.get(atlas_id).is_some()
    }

    /// Clear requests while keeping the allocated vector capacity.
    pub fn clear_retaining_capacity(&mut self) {
        self.requests.clear();
    }

    /// Clear requests and release capacity.
    pub fn clear(&mut self) {
        self.requests = Vec::new();
    }

    /// Allocated request capacity.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.requests.capacity()
    }

    /// Validate all request dimensions and the texture budget.
    pub fn validate(&self) -> Result<(), UiError> {
        UiLimits::DEFAULT.check_textures(self.requests.len())?;
        for request in &self.requests {
            request.validate_dimensions()?;
        }
        Ok(())
    }
}

/// Cursor icon requested by the UI.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub enum CursorIcon {
    /// Default arrow cursor.
    #[default]
    Arrow,
    /// Hand pointer.
    Pointer,
    /// Text caret.
    Text,
    /// Crosshair.
    Crosshair,
    /// Move.
    Move,
    /// Horizontal resize.
    ResizeHorizontal,
    /// Vertical resize.
    ResizeVertical,
    /// Diagonal resize, top-left to bottom-right.
    ResizeNwSe,
    /// Diagonal resize, top-right to bottom-left.
    ResizeNeSw,
    /// Grab.
    Grab,
    /// Grabbing.
    Grabbing,
    /// Action not allowed.
    NotAllowed,
    /// Wait.
    Wait,
    /// Background progress.
    Progress,
    /// Hidden cursor.
    Hidden,
}

/// A clipboard operation requested by the UI.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ClipboardEffect {
    /// Copy text.
    Copy(String),
    /// Cut text.
    Cut(String),
    /// Request a paste.
    Paste,
}

/// IME action requested by the UI.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ImeAction {
    /// Show the IME.
    Show,
    /// Hide the IME.
    Hide,
    /// Replace the composed text.
    SetText,
    /// Move the composition cursor.
    SetCursor,
}

/// An IME request with its associated text and anchor position.
#[derive(Clone, Debug, PartialEq)]
pub struct ImeEffect {
    /// Requested action.
    pub action: ImeAction,
    /// Text associated with the action.
    pub text: String,
    /// Anchor position in logical pixels.
    pub position: Vec2,
}

impl ImeEffect {
    /// Create an IME effect.
    #[must_use]
    pub fn new(action: ImeAction, text: impl Into<String>, position: Vec2) -> Self {
        Self {
            action,
            text: text.into(),
            position,
        }
    }

    /// Show the IME at `position`.
    #[must_use]
    pub fn show(position: Vec2) -> Self {
        Self::new(ImeAction::Show, String::new(), position)
    }

    /// Hide the IME.
    #[must_use]
    pub fn hide() -> Self {
        Self::new(ImeAction::Hide, String::new(), Vec2::ZERO)
    }

    /// Replace the composed text.
    #[must_use]
    pub fn set_text(text: impl Into<String>) -> Self {
        Self::new(ImeAction::SetText, text, Vec2::ZERO)
    }

    /// Move the composition cursor.
    #[must_use]
    pub fn set_cursor(position: Vec2) -> Self {
        Self::new(ImeAction::SetCursor, String::new(), position)
    }
}

/// Platform side effects produced while building a frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SideEffects {
    /// Cursor icon to apply.
    pub cursor: Option<CursorIcon>,
    /// Clipboard operation to perform.
    pub clipboard: Option<ClipboardEffect>,
    /// IME request.
    pub ime: Option<ImeEffect>,
    /// Widget that should receive keyboard focus.
    pub focus_request: Option<UiId>,
    /// Whether the frontend should request a redraw.
    pub redraw_requested: bool,
}

impl SideEffects {
    /// Create an empty side-effect set.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Clear all effects.
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    /// Whether no effect is pending.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cursor.is_none()
            && self.clipboard.is_none()
            && self.ime.is_none()
            && self.focus_request.is_none()
            && !self.redraw_requested
    }

    /// Request a cursor icon.
    pub fn set_cursor(&mut self, cursor: CursorIcon) {
        self.cursor = Some(cursor);
    }

    /// Request a copy operation.
    pub fn copy_to_clipboard(&mut self, text: impl Into<String>) {
        self.clipboard = Some(ClipboardEffect::Copy(text.into()));
    }

    /// Request a cut operation.
    pub fn cut_to_clipboard(&mut self, text: impl Into<String>) {
        self.clipboard = Some(ClipboardEffect::Cut(text.into()));
    }

    /// Request a paste operation.
    pub fn paste_from_clipboard(&mut self) {
        self.clipboard = Some(ClipboardEffect::Paste);
    }

    /// Request an IME action.
    pub fn set_ime(&mut self, effect: ImeEffect) {
        self.ime = Some(effect);
    }

    /// Request keyboard focus for a widget.
    pub fn request_focus(&mut self, id: UiId) {
        self.focus_request = Some(id);
    }

    /// Take the pending focus request.
    #[must_use]
    pub fn take_focus_request(&mut self) -> Option<UiId> {
        self.focus_request.take()
    }

    /// Mark the frame as needing a redraw.
    pub fn request_redraw(&mut self) {
        self.redraw_requested = true;
    }
}

/// A frame's draw output: batches, texture requests, and platform side effects.
#[derive(Clone, Debug, PartialEq)]
pub struct UiDrawList {
    /// Draw batches in submission order.
    pub batches: Vec<UiBatch>,
    /// Textures required by the frame.
    pub textures: TextureRequests,
    /// Platform side effects.
    pub side_effects: SideEffects,
    clip_stack: Vec<ClipRect>,
}

impl UiDrawList {
    /// Create an empty draw list.
    #[must_use]
    pub fn new() -> Self {
        Self {
            batches: Vec::new(),
            textures: TextureRequests::new(),
            side_effects: SideEffects::new(),
            clip_stack: Vec::new(),
        }
    }

    /// Push a validated quad, batching only with the immediately preceding batch.
    ///
    /// Merging is limited to adjacent batches with the same atlas, shader, and scissor so
    /// draw order is preserved: quads A, B, A always produce three batches in that order.
    pub fn push_quad(&mut self, quad: UiQuad) -> Result<(), UiError> {
        quad.validate()?;
        let limits = UiLimits::DEFAULT;
        limits.check_total_vertices(self.total_vertices().saturating_add(4))?;
        limits.check_total_indices(self.total_indices().saturating_add(6))?;
        let scissor = self.current_clip();
        if let Some(batch) = self.batches.last_mut() {
            if batch.atlas_id == quad.atlas_id
                && batch.shader == quad.shader
                && batch.scissor == scissor
            {
                return append_quad_to_batch(batch, &quad, limits);
            }
        }
        limits.check_batches(self.batches.len().saturating_add(1))?;
        let mut batch = UiBatch::new(quad.atlas_id, quad.shader, scissor);
        append_quad_to_batch(&mut batch, &quad, limits)?;
        self.batches.push(batch);
        Ok(())
    }

    /// Push a quad from four vertices and six local indices.
    pub fn quad(
        &mut self,
        atlas_id: u32,
        shader: UiShader,
        vertices: [UiVertex; 4],
        indices: [u32; 6],
    ) -> Result<(), UiError> {
        self.push_quad(UiQuad::new(atlas_id, shader, vertices, indices))
    }

    /// Push a filled rectangle in physical pixels.
    pub fn rect(
        &mut self,
        rect: Rect,
        color: Color,
        atlas_id: u32,
        shader: UiShader,
    ) -> Result<(), UiError> {
        rect.validate()?;
        let vertices = [
            UiVertex::new(rect.min, Vec2::ZERO, color, 0),
            UiVertex::new(
                Vec2::new(rect.max.x, rect.min.y),
                Vec2::new(1.0, 0.0),
                color,
                0,
            ),
            UiVertex::new(rect.max, Vec2::new(1.0, 1.0), color, 0),
            UiVertex::new(
                Vec2::new(rect.min.x, rect.max.y),
                Vec2::new(0.0, 1.0),
                color,
                0,
            ),
        ];
        self.push_quad(UiQuad::new(atlas_id, shader, vertices, [0, 1, 2, 0, 2, 3]))
    }

    /// Push a filled rectangle in logical pixels, scaled by `pixels_per_point`.
    pub fn rect_logical(
        &mut self,
        rect: Rect,
        pixels_per_point: f32,
        color: Color,
        atlas_id: u32,
        shader: UiShader,
    ) -> Result<(), UiError> {
        let physical = rect.to_physical(pixels_per_point)?;
        self.rect(physical, color, atlas_id, shader)
    }

    /// Push a rectangle outline in physical pixels.
    pub fn rect_outline(
        &mut self,
        rect: Rect,
        thickness: f32,
        color: Color,
        atlas_id: u32,
        shader: UiShader,
    ) -> Result<(), UiError> {
        rect.validate()?;
        if !thickness.is_finite() || thickness < 0.0 {
            return Err(UiError::InvalidRange {
                context: "outline thickness",
                value: thickness,
            });
        }
        if thickness == 0.0 {
            return Ok(());
        }
        let half_width = (rect.width() * 0.5).min(thickness);
        let half_height = (rect.height() * 0.5).min(thickness);
        let top = Rect::new(rect.min, Vec2::new(rect.max.x, rect.min.y + half_height))?;
        let bottom = Rect::new(Vec2::new(rect.min.x, rect.max.y - half_height), rect.max)?;
        let left = Rect::new(
            Vec2::new(rect.min.x, rect.min.y + half_height),
            Vec2::new(rect.min.x + half_width, rect.max.y - half_height),
        )?;
        let right = Rect::new(
            Vec2::new(rect.max.x - half_width, rect.min.y + half_height),
            Vec2::new(rect.max.x, rect.max.y - half_height),
        )?;
        self.rect(top, color, atlas_id, shader)?;
        self.rect(bottom, color, atlas_id, shader)?;
        self.rect(left, color, atlas_id, shader)?;
        self.rect(right, color, atlas_id, shader)
    }

    /// Intersect with the active clip and push a scissor rectangle for subsequent commands.
    ///
    /// Nested clips accumulate by intersection; [`UiDrawList::pop_clip`] restores the
    /// previous effective clip.
    pub fn push_clip(&mut self, clip: ClipRect) -> Result<(), UiError> {
        const MAX_CLIP_DEPTH: usize = 256;
        clip.validate()?;
        let next_depth = self.clip_stack.len().saturating_add(1);
        if next_depth > MAX_CLIP_DEPTH {
            return Err(UiError::InvalidGeometry {
                context: "clip stack depth limit exceeded",
            });
        }
        let effective = match self.clip_stack.last().copied() {
            Some(current) => current.intersection(clip),
            None => clip,
        };
        self.clip_stack.push(effective);
        Ok(())
    }

    /// Pop the innermost scissor rectangle, restoring the previous clip.
    ///
    /// Returns the effective scissor that was removed, or `None` when no clip is active.
    #[must_use]
    pub fn pop_clip(&mut self) -> Option<ClipRect> {
        self.clip_stack.pop()
    }

    /// Run `f` with a nested scissor rectangle, restoring the previous clip afterwards.
    ///
    /// The clip depth from before the call is restored even when `f` fails or pushes
    /// additional clips of its own.
    pub fn with_clip<F, T>(&mut self, clip: ClipRect, f: F) -> Result<T, UiError>
    where
        F: FnOnce(&mut Self) -> Result<T, UiError>,
    {
        let depth = self.clip_stack.len();
        self.push_clip(clip)?;
        let result = f(self);
        self.clip_stack.truncate(depth);
        result
    }

    /// Current effective scissor rectangle.
    #[must_use]
    pub fn current_clip(&self) -> Option<ClipRect> {
        self.clip_stack.last().copied()
    }

    /// Clear all batches, textures, side effects, and the clip stack, releasing allocations.
    pub fn clear(&mut self) {
        self.batches = Vec::new();
        self.textures.clear();
        self.side_effects.clear();
        self.clip_stack = Vec::new();
    }

    /// Clear contents while retaining vertex, index, request, and clip capacities.
    pub fn clear_retaining_capacity(&mut self) {
        for batch in &mut self.batches {
            batch.clear_retaining_capacity();
        }
        self.textures.clear_retaining_capacity();
        self.side_effects.clear();
        self.clip_stack.clear();
    }

    /// Drop empty batches, keeping non-empty batch buffers.
    pub fn compact(&mut self) {
        self.batches.retain(|batch| !batch.vertices.is_empty());
    }

    /// Total allocated vertex plus index capacity.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.batches.iter().map(UiBatch::capacity).sum()
    }

    /// Total vertices across all batches.
    #[must_use]
    pub fn total_vertices(&self) -> usize {
        self.batches.iter().map(|batch| batch.vertices.len()).sum()
    }

    /// Total indices across all batches.
    #[must_use]
    pub fn total_indices(&self) -> usize {
        self.batches.iter().map(|batch| batch.indices.len()).sum()
    }

    /// Whether the list has no vertices.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.total_vertices() == 0
    }

    /// Shrink batch buffers to their contents.
    pub fn shrink_to_fit(&mut self) {
        for batch in &mut self.batches {
            batch.vertices.shrink_to_fit();
            batch.indices.shrink_to_fit();
        }
        self.batches.shrink_to_fit();
        self.textures.requests.shrink_to_fit();
    }

    /// Mutable texture requests.
    #[must_use]
    pub fn textures_mut(&mut self) -> &mut TextureRequests {
        &mut self.textures
    }

    /// Mutable side effects.
    #[must_use]
    pub fn side_effects_mut(&mut self) -> &mut SideEffects {
        &mut self.side_effects
    }

    /// Validate batches, limits, textures, indices, and the clip stack.
    pub fn validate(&self) -> Result<(), UiError> {
        UiLimits::DEFAULT.check_batches(self.batches.len())?;
        UiLimits::DEFAULT.check_total_vertices(self.total_vertices())?;
        UiLimits::DEFAULT.check_total_indices(self.total_indices())?;
        for batch in &self.batches {
            batch.validate()?;
        }
        for clip in &self.clip_stack {
            clip.validate()?;
        }
        self.textures.validate()?;
        Ok(())
    }
}

fn append_quad_to_batch(
    batch: &mut UiBatch,
    quad: &UiQuad,
    limits: UiLimits,
) -> Result<(), UiError> {
    limits.check_vertices_per_batch(batch.vertices.len().saturating_add(4))?;
    limits.check_indices_per_batch(batch.indices.len().saturating_add(6))?;
    let base = u32::try_from(batch.vertices.len())
        .map_err(|_| UiError::ArithmeticOverflow("batch vertex offset"))?;
    if base.checked_add(3).is_none() {
        return Err(UiError::ArithmeticOverflow("quad index base"));
    }
    let mut indices = [0_u32; 6];
    for (slot, index) in indices.iter_mut().zip(quad.indices) {
        *slot = index
            .checked_add(base)
            .ok_or(UiError::ArithmeticOverflow("quad index offset"))?;
    }
    batch.vertices.extend_from_slice(&quad.vertices);
    batch.indices.extend_from_slice(&indices);
    Ok(())
}

impl Default for UiDrawList {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Input routing
// ---------------------------------------------------------------------------

/// Identifier for an input layer.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct LayerId(u16);

impl LayerId {
    /// Background layer.
    pub const BACKGROUND: Self = Self(0);
    /// Regular content layer.
    pub const CONTENT: Self = Self(10);
    /// Docked panel layer.
    pub const PANEL: Self = Self(20);
    /// Popup layer.
    pub const POPUP: Self = Self(30);
    /// Tooltip layer.
    pub const TOOLTIP: Self = Self(40);
    /// Topmost overlay layer.
    pub const OVERLAY: Self = Self(50);

    /// Wrap a raw layer id.
    #[must_use]
    pub const fn new(id: u16) -> Self {
        Self(id)
    }

    /// Return the raw layer id.
    #[must_use]
    pub const fn get(self) -> u16 {
        self.0
    }
}

/// An input layer with a z-order and optional modality.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Layer {
    /// Layer id.
    pub id: LayerId,
    /// Z-order; higher values are hit-tested first.
    pub order: u16,
    /// Whether the layer blocks input to layers below it.
    pub modal: bool,
}

impl Layer {
    /// Create a non-modal layer.
    #[must_use]
    pub const fn new(id: LayerId, order: u16) -> Self {
        Self {
            id,
            order,
            modal: false,
        }
    }

    /// Mark the layer as modal.
    #[must_use]
    pub fn modal(mut self) -> Self {
        self.modal = true;
        self
    }

    /// Override the z-order.
    #[must_use]
    pub fn with_order(mut self, order: u16) -> Self {
        self.order = order;
        self
    }
}

impl Default for Layer {
    fn default() -> Self {
        Self::new(LayerId::BACKGROUND, 0)
    }
}

/// Capability flags for a registered widget.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WidgetFlags(u8);

impl WidgetFlags {
    /// No capabilities.
    pub const NONE: Self = Self(0);
    /// Widget can be hovered.
    pub const HOVERABLE: Self = Self(1 << 0);
    /// Widget can be clicked.
    pub const CLICKABLE: Self = Self(1 << 1);
    /// Widget can receive keyboard focus.
    pub const FOCUSABLE: Self = Self(1 << 2);
    /// Widget can consume scroll input.
    pub const SCROLLABLE: Self = Self(1 << 3);
    /// Widget can be dragged.
    pub const DRAGGABLE: Self = Self(1 << 4);
    /// Widget accepts text input.
    pub const TEXT_INPUT: Self = Self(1 << 5);
    /// Widget is disabled for interaction.
    pub const DISABLED: Self = Self(1 << 6);

    /// Wrap raw bits.
    #[must_use]
    pub const fn new(bits: u8) -> Self {
        Self(bits)
    }

    /// Whether all flags in `other` are present.
    #[must_use]
    pub fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// Insert flags.
    #[must_use]
    pub fn insert(mut self, other: Self) -> Self {
        self.0 |= other.0;
        self
    }

    /// Remove flags.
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

    /// Raw bits.
    #[must_use]
    pub const fn bits(self) -> u8 {
        self.0
    }
}

impl BitOr for WidgetFlags {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        self.union(rhs)
    }
}

impl BitOrAssign for WidgetFlags {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

#[derive(Clone, Copy, Debug)]
struct HitWidget {
    id: UiId,
    rect: Rect,
    layer: Layer,
    flags: WidgetFlags,
    sequence: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum HitResult {
    Hit(UiId),
    Empty,
    Blocked,
}

/// Disposition of a single routed event.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum EventDisposition {
    /// A widget consumed the event.
    Consumed,
    /// No widget handled the event; lower layers or the frontend may use it.
    Propagated,
    /// A modal layer blocked the event.
    Blocked,
}

impl EventDisposition {
    /// Whether the event was consumed.
    #[must_use]
    pub fn is_consumed(self) -> bool {
        matches!(self, Self::Consumed)
    }
}

/// Aggregated routing results for one frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DispatchSummary {
    /// Number of events routed.
    pub events: usize,
    /// Events consumed by a widget.
    pub consumed: usize,
    /// Events not handled by any widget.
    pub propagated: usize,
    /// Events blocked by a modal layer.
    pub blocked: usize,
    /// Widget under the pointer after routing.
    pub hovered: Option<UiId>,
    /// Widget with a pressed pointer after routing.
    pub pressed: Option<UiId>,
    /// Last widget clicked this frame.
    pub clicked: Option<UiId>,
    /// Widget with keyboard focus after routing.
    pub focused: Option<UiId>,
    /// Widget currently being dragged.
    pub drag: Option<UiId>,
    /// Widget that consumed scroll this frame.
    pub scrolled: Option<UiId>,
    /// Every widget clicked this frame, in order.
    pub clicks: Vec<UiId>,
}

/// Routes pointer, wheel, keyboard, and text events to registered widgets.
#[derive(Clone, Debug)]
pub struct UiRouter {
    layers: BTreeMap<LayerId, Layer>,
    widgets: Vec<HitWidget>,
    sequence: u64,
    pointer_positions: BTreeMap<PointerId, Vec2>,
    pointer_buttons: BTreeMap<PointerId, PointerButtons>,
    keys_down: BTreeSet<KeyCode>,
    modifiers: Modifiers,
    drag_threshold: f32,
    summary: DispatchSummary,
}

impl UiRouter {
    /// Create a router with the default layer set.
    #[must_use]
    pub fn new() -> Self {
        let mut layers = BTreeMap::new();
        layers.insert(LayerId::BACKGROUND, Layer::new(LayerId::BACKGROUND, 0));
        layers.insert(LayerId::CONTENT, Layer::new(LayerId::CONTENT, 10));
        layers.insert(LayerId::PANEL, Layer::new(LayerId::PANEL, 20));
        layers.insert(LayerId::POPUP, Layer::new(LayerId::POPUP, 30));
        layers.insert(LayerId::TOOLTIP, Layer::new(LayerId::TOOLTIP, 40));
        layers.insert(LayerId::OVERLAY, Layer::new(LayerId::OVERLAY, 50));
        Self {
            layers,
            widgets: Vec::new(),
            sequence: 0,
            pointer_positions: BTreeMap::new(),
            pointer_buttons: BTreeMap::new(),
            keys_down: BTreeSet::new(),
            modifiers: Modifiers::empty(),
            drag_threshold: 4.0,
            summary: DispatchSummary::default(),
        }
    }

    /// Set the pixel distance a press must travel before a drag starts.
    pub fn set_drag_threshold(&mut self, threshold: f32) -> Result<(), UiError> {
        if !threshold.is_finite() || threshold < 0.0 {
            return Err(UiError::InvalidRange {
                context: "drag threshold",
                value: threshold,
            });
        }
        self.drag_threshold = threshold;
        Ok(())
    }

    /// Current drag threshold.
    #[must_use]
    pub fn drag_threshold(&self) -> f32 {
        self.drag_threshold
    }

    /// Define a layer. Layer ids must be unique.
    pub fn define_layer(&mut self, id: LayerId, order: u16, modal: bool) -> Result<(), UiError> {
        if self.layers.contains_key(&id) {
            return Err(UiError::DuplicateLayer(id));
        }
        UiLimits::DEFAULT.check_layers(self.layers.len().saturating_add(1))?;
        let layer = Layer { id, order, modal };
        self.layers.insert(id, layer);
        Ok(())
    }

    /// Look up a layer.
    #[must_use]
    pub fn layer(&self, id: LayerId) -> Option<Layer> {
        self.layers.get(&id).copied()
    }

    /// Number of defined layers.
    #[must_use]
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Number of widgets registered in the current frame.
    #[must_use]
    pub fn widget_count(&self) -> usize {
        self.widgets.len()
    }

    /// Prepare routing for a frame.
    pub fn begin_frame(&mut self, memory: &mut UiMemory, input: &UiInput) -> Result<(), UiError> {
        self.widgets.clear();
        self.sequence = 0;
        self.summary = DispatchSummary::default();
        self.pointer_positions.clear();
        self.pointer_buttons.clear();
        self.keys_down.clear();
        for (&pointer, state) in &input.pointers {
            self.pointer_positions.insert(pointer, state.position);
            self.pointer_buttons.insert(pointer, state.buttons);
        }
        for key in &input.keys_down {
            self.keys_down.insert(*key);
        }
        self.modifiers = input.modifiers;
        let stale: Vec<PointerId> = memory
            .captures()
            .map(|(pointer, _)| pointer)
            .filter(|pointer| input.pointer(*pointer).is_none())
            .collect();
        for pointer in stale {
            if let Some(capture) = memory.remove_capture(pointer) {
                memory.mark_captured(capture.widget, false);
                if memory.pressed() == Some(capture.widget) {
                    memory.set_pressed(None);
                }
                let _ = memory.end_drag(pointer);
            }
        }
        self.summary.hovered = memory.hovered();
        self.summary.pressed = memory.pressed();
        self.summary.focused = memory.focused();
        self.summary.drag = memory.drag().map(|drag| drag.widget);
        Ok(())
    }

    /// Register a widget for hit testing and interaction.
    pub fn register(
        &mut self,
        memory: &mut UiMemory,
        id: UiId,
        rect: Rect,
        layer_id: LayerId,
        flags: WidgetFlags,
    ) -> Result<(), UiError> {
        rect.validate()?;
        UiLimits::DEFAULT.check_widgets(self.widgets.len().saturating_add(1))?;
        let layer = self
            .layers
            .get(&layer_id)
            .copied()
            .ok_or(UiError::UnknownLayer(layer_id))?;
        if self.widgets.iter().any(|widget| widget.id == id) {
            return Err(UiError::DuplicateWidget(id));
        }
        memory.mark_seen(id);
        memory.set_enabled(id, !flags.contains(WidgetFlags::DISABLED));
        let sequence = self
            .sequence
            .checked_add(1)
            .ok_or(UiError::ArithmeticOverflow("widget sequence"))?;
        self.sequence = sequence;
        self.widgets.push(HitWidget {
            id,
            rect,
            layer,
            flags,
            sequence,
        });
        Ok(())
    }

    /// Route all queued events, updating memory and returning the summary.
    pub fn dispatch(
        &mut self,
        memory: &mut UiMemory,
        input: &UiInput,
    ) -> Result<DispatchSummary, UiError> {
        for event in input.events() {
            let disposition = self.route_event(memory, event)?;
            self.summary.events = self.summary.events.saturating_add(1);
            match disposition {
                EventDisposition::Consumed => {
                    self.summary.consumed = self.summary.consumed.saturating_add(1);
                }
                EventDisposition::Propagated => {
                    self.summary.propagated = self.summary.propagated.saturating_add(1);
                }
                EventDisposition::Blocked => {
                    self.summary.blocked = self.summary.blocked.saturating_add(1);
                }
            }
        }
        self.summary.hovered = memory.hovered();
        self.summary.pressed = memory.pressed();
        self.summary.focused = memory.focused();
        self.summary.drag = memory.drag().map(|drag| drag.widget);
        Ok(self.summary.clone())
    }

    /// Summary computed by the last [`UiRouter::dispatch`].
    #[must_use]
    pub fn summary(&self) -> &DispatchSummary {
        &self.summary
    }

    /// Clear per-frame registrations while keeping captures in memory.
    pub fn end_frame(&mut self) {
        self.widgets.clear();
        self.sequence = 0;
    }

    fn route_event(
        &mut self,
        memory: &mut UiMemory,
        event: &UiEvent,
    ) -> Result<EventDisposition, UiError> {
        match event {
            UiEvent::PointerMoved { pointer, position } => {
                self.route_pointer_moved(memory, *pointer, *position)
            }
            UiEvent::PointerDown {
                pointer,
                position,
                button,
                modifiers,
            } => self.route_pointer_down(memory, *pointer, *position, *button, *modifiers),
            UiEvent::PointerUp {
                pointer,
                position,
                button,
                modifiers,
            } => self.route_pointer_up(memory, *pointer, *position, *button, *modifiers),
            UiEvent::Wheel {
                pointer,
                position,
                delta,
                modifiers,
            } => self.route_wheel(memory, *pointer, *position, *delta, *modifiers),
            UiEvent::KeyDown { key, modifiers } => self.route_key_down(memory, *key, *modifiers),
            UiEvent::KeyUp { key, modifiers } => self.route_key_up(*key, *modifiers),
            UiEvent::Text { text } => self.route_text(memory, text),
            UiEvent::FocusGained => {
                memory.set_window_focused(true);
                Ok(EventDisposition::Consumed)
            }
            UiEvent::FocusLost => {
                memory.set_window_focused(false);
                Ok(EventDisposition::Consumed)
            }
            UiEvent::ViewportResized {
                size,
                pixels_per_point,
            } => UiRouter::route_viewport_resized(memory, *size, *pixels_per_point),
            UiEvent::Frame { .. } => Ok(EventDisposition::Propagated),
        }
    }

    fn route_pointer_moved(
        &mut self,
        memory: &mut UiMemory,
        pointer: PointerId,
        position: Vec2,
    ) -> Result<EventDisposition, UiError> {
        ensure_finite(&[position.x, position.y], "pointer position")?;
        self.pointer_positions.insert(pointer, position);
        if let Some(capture) = memory.capture(pointer) {
            let widget = capture.widget;
            memory.update_capture_position(pointer, position);
            if self.widget_has_flag(widget, WidgetFlags::DRAGGABLE) {
                memory.update_drag(pointer, position, self.drag_threshold)?;
            }
            memory.set_hovered(Some(widget));
            self.summary.hovered = memory.hovered();
            Ok(EventDisposition::Consumed)
        } else {
            self.hover_at(memory, position)
        }
    }

    fn hover_at(
        &mut self,
        memory: &mut UiMemory,
        position: Vec2,
    ) -> Result<EventDisposition, UiError> {
        match self.hit_test(position) {
            HitResult::Hit(id) => {
                memory.set_hovered(Some(id));
                self.summary.hovered = Some(id);
                Ok(EventDisposition::Consumed)
            }
            HitResult::Empty => {
                memory.set_hovered(None);
                self.summary.hovered = None;
                Ok(EventDisposition::Propagated)
            }
            HitResult::Blocked => Ok(EventDisposition::Blocked),
        }
    }

    fn route_pointer_down(
        &mut self,
        memory: &mut UiMemory,
        pointer: PointerId,
        position: Vec2,
        button: PointerButton,
        modifiers: Modifiers,
    ) -> Result<EventDisposition, UiError> {
        ensure_finite(&[position.x, position.y], "pointer position")?;
        self.pointer_positions.insert(pointer, position);
        let _ = self
            .pointer_buttons
            .entry(pointer)
            .or_default()
            .insert(button);
        self.modifiers = modifiers;
        match self.hit_test(position) {
            HitResult::Hit(id) => {
                if let Some(previous) = memory.remove_capture(pointer) {
                    memory.mark_captured(previous.widget, false);
                    if memory.pressed() == Some(previous.widget) {
                        memory.set_pressed(None);
                    }
                    let _ = memory.end_drag(pointer);
                }
                let focusable = self.widget_has_flag(id, WidgetFlags::FOCUSABLE);
                let draggable = self.widget_has_flag(id, WidgetFlags::DRAGGABLE);
                memory.set_hovered(Some(id));
                memory.set_pressed(Some(id));
                memory.mark_captured(id, true);
                memory.set_capture(Capture::new(pointer, id, button, position));
                if focusable {
                    memory.set_focused(Some(id));
                }
                if draggable {
                    memory.begin_drag(id, pointer, button, position)?;
                }
                self.summary.hovered = Some(id);
                self.summary.pressed = Some(id);
                self.summary.focused = memory.focused();
                Ok(EventDisposition::Consumed)
            }
            HitResult::Empty => {
                memory.set_hovered(None);
                memory.set_focused(None);
                self.summary.hovered = None;
                self.summary.focused = None;
                Ok(EventDisposition::Propagated)
            }
            HitResult::Blocked => Ok(EventDisposition::Blocked),
        }
    }

    fn route_pointer_up(
        &mut self,
        memory: &mut UiMemory,
        pointer: PointerId,
        position: Vec2,
        button: PointerButton,
        modifiers: Modifiers,
    ) -> Result<EventDisposition, UiError> {
        ensure_finite(&[position.x, position.y], "pointer position")?;
        self.pointer_positions.insert(pointer, position);
        let _ = self
            .pointer_buttons
            .entry(pointer)
            .or_default()
            .remove(button);
        self.modifiers = modifiers;
        if let Some(capture) = memory.capture(pointer) {
            if capture.button == button {
                let capture = memory.remove_capture(pointer).unwrap_or(capture);
                let widget = capture.widget;
                memory.set_pressed(None);
                memory.mark_captured(widget, false);
                let _ = memory.end_drag(pointer);
                if self
                    .widget_rect(widget)
                    .is_some_and(|rect| rect.contains(position))
                {
                    self.summary.clicked = Some(widget);
                    self.summary.clicks.push(widget);
                }
            } else {
                // Different button released: keep capture/drag owned by original button.
                return self.hover_at(memory, position);
            }
        }
        self.hover_at(memory, position)
    }

    fn route_wheel(
        &mut self,
        memory: &mut UiMemory,
        pointer: PointerId,
        position: Vec2,
        delta: Vec2,
        modifiers: Modifiers,
    ) -> Result<EventDisposition, UiError> {
        ensure_finite(&[position.x, position.y, delta.x, delta.y], "wheel payload")?;
        self.pointer_positions.insert(pointer, position);
        self.modifiers = modifiers;
        match self.topmost_scrollable_at(position) {
            HitResult::Hit(id) => {
                memory.scroll_by(id, delta)?;
                self.summary.scrolled = Some(id);
                Ok(EventDisposition::Consumed)
            }
            HitResult::Empty => Ok(EventDisposition::Propagated),
            HitResult::Blocked => Ok(EventDisposition::Blocked),
        }
    }

    fn route_key_down(
        &mut self,
        memory: &mut UiMemory,
        key: KeyCode,
        modifiers: Modifiers,
    ) -> Result<EventDisposition, UiError> {
        self.modifiers = modifiers;
        self.keys_down.insert(key);
        match key {
            KeyCode::Tab => {
                let forward = !modifiers.contains(Modifiers::SHIFT);
                let order = self.focus_order();
                memory.step_focus(&order, forward);
                self.summary.focused = memory.focused();
                Ok(EventDisposition::Consumed)
            }
            KeyCode::Enter | KeyCode::Space => {
                if let Some(focused) = memory.focused() {
                    if self.widget_has_flag(focused, WidgetFlags::FOCUSABLE) {
                        self.summary.clicked = Some(focused);
                        self.summary.clicks.push(focused);
                        return Ok(EventDisposition::Consumed);
                    }
                }
                Ok(EventDisposition::Propagated)
            }
            KeyCode::Escape => {
                memory.set_focused(None);
                self.summary.focused = None;
                Ok(EventDisposition::Consumed)
            }
            KeyCode::ArrowUp | KeyCode::ArrowDown | KeyCode::ArrowLeft | KeyCode::ArrowRight => {
                if memory.focused().is_some() {
                    Ok(EventDisposition::Consumed)
                } else {
                    Ok(EventDisposition::Propagated)
                }
            }
            _ => Ok(EventDisposition::Propagated),
        }
    }

    fn route_key_up(
        &mut self,
        key: KeyCode,
        modifiers: Modifiers,
    ) -> Result<EventDisposition, UiError> {
        self.modifiers = modifiers;
        self.keys_down.remove(&key);
        Ok(EventDisposition::Propagated)
    }

    fn route_text(
        &mut self,
        memory: &mut UiMemory,
        text: &str,
    ) -> Result<EventDisposition, UiError> {
        if let Some(focused) = memory.focused() {
            if self.widget_has_flag(focused, WidgetFlags::TEXT_INPUT) {
                memory.append_text(focused, text);
                return Ok(EventDisposition::Consumed);
            }
        }
        Ok(EventDisposition::Propagated)
    }

    fn route_viewport_resized(
        memory: &mut UiMemory,
        size: Vec2,
        pixels_per_point: f32,
    ) -> Result<EventDisposition, UiError> {
        ensure_finite(&[size.x, size.y], "viewport size")?;
        if size.x < 0.0 || size.y < 0.0 {
            return Err(UiError::InvalidGeometry {
                context: "viewport size",
            });
        }
        if !pixels_per_point.is_finite() || pixels_per_point <= 0.0 {
            return Err(UiError::InvalidRange {
                context: "pixels_per_point",
                value: pixels_per_point,
            });
        }
        memory.set_viewport(size)?;
        Ok(EventDisposition::Consumed)
    }

    fn modal_order(&self) -> Option<u16> {
        self.layers
            .values()
            .filter(|layer| layer.modal)
            .map(|layer| layer.order)
            .max()
    }

    fn hit_test(&self, point: Vec2) -> HitResult {
        if !point.is_finite() {
            return HitResult::Empty;
        }
        let modal = self.modal_order();
        let mut best: Option<&HitWidget> = None;
        for widget in &self.widgets {
            if !widget.flags.contains(WidgetFlags::HOVERABLE)
                || widget.flags.contains(WidgetFlags::DISABLED)
            {
                continue;
            }
            if let Some(modal_order) = modal {
                if widget.layer.order != modal_order {
                    continue;
                }
            }
            if !widget.rect.contains(point) {
                continue;
            }
            let replace = match best {
                Some(current) => {
                    (widget.layer.order, widget.sequence) > (current.layer.order, current.sequence)
                }
                None => true,
            };
            if replace {
                best = Some(widget);
            }
        }
        match best {
            Some(widget) => HitResult::Hit(widget.id),
            None if modal.is_some() => HitResult::Blocked,
            None => HitResult::Empty,
        }
    }

    fn topmost_scrollable_at(&self, point: Vec2) -> HitResult {
        if !point.is_finite() {
            return HitResult::Empty;
        }
        let modal = self.modal_order();
        let mut best: Option<&HitWidget> = None;
        for widget in &self.widgets {
            if !widget.flags.contains(WidgetFlags::SCROLLABLE)
                || widget.flags.contains(WidgetFlags::DISABLED)
            {
                continue;
            }
            if let Some(modal_order) = modal {
                if widget.layer.order != modal_order {
                    continue;
                }
            }
            if !widget.rect.contains(point) {
                continue;
            }
            let replace = match best {
                Some(current) => {
                    (widget.layer.order, widget.sequence) > (current.layer.order, current.sequence)
                }
                None => true,
            };
            if replace {
                best = Some(widget);
            }
        }
        match best {
            Some(widget) => HitResult::Hit(widget.id),
            None if modal.is_some() => HitResult::Blocked,
            None => HitResult::Empty,
        }
    }

    fn focus_order(&self) -> Vec<UiId> {
        let mut entries: Vec<(u16, u64, UiId)> = self
            .widgets
            .iter()
            .filter(|widget| {
                widget.flags.contains(WidgetFlags::FOCUSABLE)
                    && !widget.flags.contains(WidgetFlags::DISABLED)
            })
            .map(|widget| (widget.layer.order, widget.sequence, widget.id))
            .collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        entries.into_iter().map(|(_, _, id)| id).collect()
    }

    fn widget_flags(&self, id: UiId) -> Option<WidgetFlags> {
        self.widgets
            .iter()
            .find(|widget| widget.id == id)
            .map(|widget| widget.flags)
    }

    fn widget_has_flag(&self, id: UiId, flag: WidgetFlags) -> bool {
        self.widget_flags(id)
            .is_some_and(|flags| flags.contains(flag))
    }

    fn widget_rect(&self, id: UiId) -> Option<Rect> {
        self.widgets
            .iter()
            .find(|widget| widget.id == id)
            .map(|widget| widget.rect)
    }
}

impl Default for UiRouter {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Frame context
// ---------------------------------------------------------------------------

/// Owns memory, routing, theme, and draw output for one UI context.
///
/// Typical frame:
///
/// ```ignore
/// let mut core = UiCore::new();
/// core.begin(&input)?;
/// core.register(button_id, rect, LayerId::CONTENT, WidgetFlags::CLICKABLE | WidgetFlags::HOVERABLE)?;
/// let summary = core.dispatch()?;
/// core.draw_mut().rect_logical(rect, input.pixels_per_point(), color, 0, UiShader::Rect)?;
/// core.end()?;
/// ```
#[derive(Clone, Debug)]
pub struct UiCore {
    memory: UiMemory,
    router: UiRouter,
    theme: UiTheme,
    draw: UiDrawList,
    limits: UiLimits,
    input: Option<UiInput>,
    frame: u64,
    last_summary: DispatchSummary,
}

impl UiCore {
    /// Create a core with the default dark theme and default limits.
    #[must_use]
    pub fn new() -> Self {
        Self {
            memory: UiMemory::new(),
            router: UiRouter::new(),
            theme: UiTheme::dark(),
            draw: UiDrawList::new(),
            limits: UiLimits::DEFAULT,
            input: None,
            frame: 0,
            last_summary: DispatchSummary::default(),
        }
    }

    /// Create a core with a specific theme.
    pub fn with_theme(theme: UiTheme) -> Result<Self, UiError> {
        theme.validate()?;
        let mut core = Self::new();
        core.theme = theme;
        Ok(core)
    }

    /// Override the draw/routing budgets.
    pub fn with_limits(mut self, limits: UiLimits) -> Result<Self, UiError> {
        limits.validate()?;
        self.limits = limits;
        Ok(self)
    }

    /// Begin a frame from a normalized input snapshot.
    pub fn begin(&mut self, input: &UiInput) -> Result<(), UiError> {
        self.limits.validate()?;
        self.memory.begin_frame(input)?;
        self.router.begin_frame(&mut self.memory, input)?;
        self.draw.clear_retaining_capacity();
        self.input = Some(input.clone());
        self.frame = self.memory.frame();
        Ok(())
    }

    /// Define a layer.
    pub fn define_layer(&mut self, id: LayerId, order: u16, modal: bool) -> Result<(), UiError> {
        self.limits
            .check_layers(self.router.layer_count().saturating_add(1))?;
        self.router.define_layer(id, order, modal)
    }

    /// Look up a layer.
    #[must_use]
    pub fn layer(&self, id: LayerId) -> Option<Layer> {
        self.router.layer(id)
    }

    /// Register a widget for this frame.
    pub fn register(
        &mut self,
        id: UiId,
        rect: Rect,
        layer: LayerId,
        flags: WidgetFlags,
    ) -> Result<(), UiError> {
        self.limits
            .check_widgets(self.router.widget_count().saturating_add(1))?;
        self.router
            .register(&mut self.memory, id, rect, layer, flags)
    }

    /// Route the frame's events.
    pub fn dispatch(&mut self) -> Result<DispatchSummary, UiError> {
        let input = self.input.clone().ok_or(UiError::InvalidFrameState {
            expected: "begun frame",
            actual: "no input",
        })?;
        let summary = self.router.dispatch(&mut self.memory, &input)?;
        self.last_summary = summary.clone();
        Ok(summary)
    }

    /// Finish the frame, pruning stale state and compacting the draw list.
    pub fn end(&mut self) -> Result<DispatchSummary, UiError> {
        let summary = self.router.summary().clone();
        self.router.end_frame();
        self.memory.end_frame()?;
        self.draw.compact();
        self.input = None;
        self.last_summary = summary.clone();
        Ok(summary)
    }

    /// Retained memory.
    #[must_use]
    pub fn memory(&self) -> &UiMemory {
        &self.memory
    }

    /// Mutable retained memory.
    #[must_use]
    pub fn memory_mut(&mut self) -> &mut UiMemory {
        &mut self.memory
    }

    /// Current theme.
    #[must_use]
    pub fn theme(&self) -> &UiTheme {
        &self.theme
    }

    /// Replace the theme after validation.
    pub fn set_theme(&mut self, theme: UiTheme) -> Result<(), UiError> {
        theme.validate()?;
        self.theme = theme;
        Ok(())
    }

    /// Current budgets.
    #[must_use]
    pub fn limits(&self) -> UiLimits {
        self.limits
    }

    /// Current frame counter.
    #[must_use]
    pub fn frame(&self) -> u64 {
        self.frame
    }

    /// The draw list for the current frame.
    #[must_use]
    pub fn draw(&self) -> &UiDrawList {
        &self.draw
    }

    /// Mutable draw list for the current frame.
    #[must_use]
    pub fn draw_mut(&mut self) -> &mut UiDrawList {
        &mut self.draw
    }

    /// Take the current frame's draw list, replacing it with an empty one.
    #[must_use]
    pub fn take_draw_list(&mut self) -> UiDrawList {
        std::mem::take(&mut self.draw)
    }

    /// Summary from the last dispatch.
    #[must_use]
    pub fn last_summary(&self) -> &DispatchSummary {
        &self.last_summary
    }

    /// Reset all per-frame and retained state, keeping theme and limits.
    pub fn clear(&mut self) {
        self.memory.clear();
        self.router.end_frame();
        self.draw.clear();
        self.input = None;
        self.frame = 0;
        self.last_summary = DispatchSummary::default();
    }
}

impl Default for UiCore {
    fn default() -> Self {
        Self::new()
    }
}

/// Result of a headless frame run.
#[derive(Clone, Debug)]
pub struct UiFrameOutput {
    /// Draw list produced by the frame.
    pub draw_list: UiDrawList,
    /// Routing summary.
    pub summary: DispatchSummary,
    /// Retained memory after `end_frame`.
    pub memory: UiMemory,
}

impl UiFrameOutput {
    /// Draw list produced by the frame.
    #[must_use]
    pub fn draw_list(&self) -> &UiDrawList {
        &self.draw_list
    }

    /// Routing summary.
    #[must_use]
    pub fn summary(&self) -> &DispatchSummary {
        &self.summary
    }

    /// Retained memory after `end_frame`.
    #[must_use]
    pub fn memory(&self) -> &UiMemory {
        &self.memory
    }
}

/// Run one headless frame from synthetic input.
///
/// `build` registers widgets and appends draw commands. The frame is dispatched and
/// ended before the output is returned.
pub fn run_headless<F>(input: &UiInput, build: F) -> Result<UiFrameOutput, UiError>
where
    F: FnOnce(&mut UiCore) -> Result<(), UiError>,
{
    let mut core = UiCore::new();
    core.begin(input)?;
    build(&mut core)?;
    let summary = core.dispatch()?;
    core.end()?;
    let draw_list = core.take_draw_list();
    let memory = core.memory().clone();
    Ok(UiFrameOutput {
        draw_list,
        summary,
        memory,
    })
}

/// Run one headless frame with a specific theme.
pub fn run_headless_with_theme<F>(
    input: &UiInput,
    theme: UiTheme,
    build: F,
) -> Result<UiFrameOutput, UiError>
where
    F: FnOnce(&mut UiCore) -> Result<(), UiError>,
{
    let mut core = UiCore::with_theme(theme)?;
    core.begin(input)?;
    build(&mut core)?;
    let summary = core.dispatch()?;
    core.end()?;
    let draw_list = core.take_draw_list();
    let memory = core.memory().clone();
    Ok(UiFrameOutput {
        draw_list,
        summary,
        memory,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::{self, Value as JsonValue};

    fn rect(x: f32, y: f32, width: f32, height: f32) -> Rect {
        Rect::from_pos_size(Vec2::new(x, y), Vec2::new(width, height)).unwrap()
    }

    fn input() -> UiInput {
        UiInput::new(Vec2::new(800.0, 600.0), 1.0).unwrap()
    }

    fn button_flags() -> WidgetFlags {
        WidgetFlags::HOVERABLE | WidgetFlags::CLICKABLE
    }

    fn key_input(key: KeyCode, modifiers: Modifiers) -> UiInput {
        let mut input = input();
        input
            .push_event(UiEvent::KeyDown { key, modifiers })
            .unwrap();
        input
    }

    fn run<F: FnOnce(&mut UiCore) -> Result<(), UiError>>(
        input: &UiInput,
        build: F,
    ) -> UiFrameOutput {
        run_headless(input, build).unwrap()
    }

    #[test]
    fn geometry_validates_and_transforms() {
        assert!(Vec2::try_new(f32::NAN, 0.0).is_err());
        assert!(Vec2::try_new(0.0, f32::INFINITY).is_err());
        let a = rect(0.0, 0.0, 10.0, 10.0);
        let b = rect(5.0, 5.0, 10.0, 10.0);
        assert!(a.intersects(b));
        assert_eq!(a.intersection(b), Some(rect(5.0, 5.0, 5.0, 5.0)));
        assert!(a.contains(Vec2::new(0.0, 0.0)));
        assert!(a.contains(Vec2::new(10.0, 10.0)));
        assert!(!a.contains(Vec2::new(10.1, 0.0)));
        assert!(a.contains_rect(rect(1.0, 1.0, 2.0, 2.0)));
        assert!(!a.contains_rect(rect(-1.0, 0.0, 2.0, 2.0)));
        assert_eq!(a.union(b), rect(0.0, 0.0, 15.0, 15.0));
        assert_eq!(a.expand(2.0).unwrap(), rect(-2.0, -2.0, 14.0, 14.0));
        assert_eq!(a.shrink(2.0).unwrap(), rect(2.0, 2.0, 6.0, 6.0));
        assert!(a.expand(-1.0).is_err());

        let transform = Transform2D::new(Vec2::new(10.0, 0.0), Vec2::new(2.0, 2.0)).unwrap();
        assert_eq!(transform.apply(Vec2::new(1.0, 1.0)), Vec2::new(12.0, 2.0));
        let round_trip = transform
            .inverse()
            .unwrap()
            .apply(transform.apply(Vec2::new(3.0, 4.0)));
        assert!((round_trip.x - 3.0).abs() < 1e-6 && (round_trip.y - 4.0).abs() < 1e-6);
        assert!(Transform2D::new(Vec2::ZERO, Vec2::new(0.0, 1.0)).is_err());

        let constraints = Constraints::new(Vec2::new(1.0, 1.0), Vec2::new(5.0, 5.0)).unwrap();
        assert_eq!(
            constraints.constrain(Vec2::new(9.0, 0.0)),
            Vec2::new(5.0, 1.0)
        );
        assert_eq!(
            Constraints::tight(Vec2::new(4.0, 4.0))
                .unwrap()
                .constrain(Vec2::new(9.0, 0.0)),
            Vec2::new(4.0, 4.0)
        );
        assert!(Constraints::new(Vec2::new(5.0, 0.0), Vec2::new(1.0, 0.0)).is_err());

        let clip = ClipRect::from_logical(rect(0.0, 0.0, 10.0, 10.0), 2.0).unwrap();
        assert_eq!(clip.rect(), rect(0.0, 0.0, 20.0, 20.0));
        assert_eq!(clip.to_logical(2.0).unwrap(), rect(0.0, 0.0, 10.0, 10.0));
        assert!(ClipRect::new(Rect {
            min: Vec2::ZERO,
            max: Vec2::new(f32::NAN, 1.0)
        })
        .is_err());

        assert_eq!(
            Color::from_hex("#FF8000FF").unwrap(),
            Color::new(255, 128, 0, 255)
        );
        assert_eq!(
            Color::from_hex("#F80F").unwrap(),
            Color::new(255, 136, 0, 255)
        );
        assert_eq!(
            Color::from_u32(0x1122_3344),
            Color::new(0x11, 0x22, 0x33, 0x44)
        );
        assert_eq!(Color::from_u32(0x1122_3344).to_u32(), 0x1122_3344);
        assert!(Color::from_hex("FF8000").is_err());
        assert_eq!(
            Color::RED.lerp(Color::BLUE, 0.5),
            Color::new(128, 0, 128, 255)
        );
    }

    #[test]
    fn ids_are_deterministic_and_hierarchical() {
        let parent = UiId::ROOT;
        let first = UiId::derive(parent, 1);
        let second = UiId::derive(parent, 2);
        assert_eq!(first, UiId::derive(parent, 1));
        assert_eq!(UiId::from_parts(parent, 1), first);
        assert_ne!(first, second);
        let child = UiId::derive(first, 7);
        assert_eq!(child, UiId::derive(UiId::derive(parent, 1), 7));
        assert_ne!(child, UiId::derive(second, 7));
        assert_ne!(child, UiId::derive(parent, 7));
        assert_eq!(
            UiId::named("editor.file_button"),
            UiId::named("editor.file_button")
        );
        assert_ne!(
            UiId::named("editor.file_button"),
            UiId::named("editor.other_button")
        );
        assert_ne!(UiId::derive(parent, 1), UiId::named("editor.file_button"));

        let mut stack = IdStack::root();
        assert_eq!(stack.len(), 1);
        assert_eq!(stack.current().unwrap(), UiId::ROOT);
        let pushed = stack.push(1);
        assert_eq!(stack.current().unwrap(), pushed);
        let _ = stack.push(2);
        assert_eq!(stack.len(), 3);
        assert_eq!(stack.chain().len(), 3);
        let current = stack.current().unwrap();
        assert_eq!(stack.child(3).unwrap(), UiId::derive(current, 3));
        assert_eq!(stack.pop().unwrap(), UiId::derive(pushed, 2));
        assert_eq!(stack.current().unwrap(), pushed);
        assert!(stack.pop_n(5).is_err());
        stack.pop().unwrap();
        assert!(stack.pop().is_err());
    }

    #[test]
    fn synthetic_input_accumulates_state_and_rejects_bad_values() {
        let mut input = UiInput::new(Vec2::new(100.0, 100.0), 2.0).unwrap();
        input
            .push_event(UiEvent::PointerMoved {
                pointer: PointerId::MOUSE,
                position: Vec2::new(10.0, 20.0),
            })
            .unwrap();
        input
            .push_event(UiEvent::PointerDown {
                pointer: PointerId::MOUSE,
                position: Vec2::new(10.0, 20.0),
                button: PointerButton::Primary,
                modifiers: Modifiers::SHIFT,
            })
            .unwrap();
        assert_eq!(
            input.pointer_position(PointerId::MOUSE),
            Some(Vec2::new(10.0, 20.0))
        );
        assert!(input.is_pointer_down(PointerId::MOUSE));
        assert_eq!(input.modifiers(), Modifiers::SHIFT);
        assert_eq!(input.pixels_per_point(), 2.0);

        input
            .push_event(UiEvent::KeyDown {
                key: KeyCode::KeyA,
                modifiers: Modifiers::SHIFT,
            })
            .unwrap();
        assert!(input.is_key_down(KeyCode::KeyA));
        input
            .push_event(UiEvent::KeyUp {
                key: KeyCode::KeyA,
                modifiers: Modifiers::empty(),
            })
            .unwrap();
        assert!(!input.is_key_down(KeyCode::KeyA));

        input
            .push_event(UiEvent::Text {
                text: "hello".to_string(),
            })
            .unwrap();
        assert_eq!(input.text(), "hello");
        input
            .push_event(UiEvent::Wheel {
                pointer: PointerId::MOUSE,
                position: Vec2::new(1.0, 1.0),
                delta: Vec2::new(0.0, 5.0),
                modifiers: Modifiers::empty(),
            })
            .unwrap();
        assert_eq!(input.wheel_delta(), Vec2::new(0.0, 5.0));
        input
            .push_event(UiEvent::ViewportResized {
                size: Vec2::new(120.0, 80.0),
                pixels_per_point: 3.0,
            })
            .unwrap();
        assert_eq!(input.viewport(), Vec2::new(120.0, 80.0));
        assert_eq!(input.pixels_per_point(), 3.0);

        assert!(UiInput::new(Vec2::new(-1.0, 10.0), 1.0).is_err());
        assert!(UiInput::new(Vec2::new(10.0, 10.0), 0.0).is_err());
        assert!(input.push_event(UiEvent::Frame { dt: f32::NAN }).is_err());
        assert!(input
            .push_event(UiEvent::PointerMoved {
                pointer: PointerId::MOUSE,
                position: Vec2::new(f32::INFINITY, 0.0),
            })
            .is_err());
        assert_eq!(input.event_count(), 7);

        let built = UiInput::new(Vec2::new(10.0, 10.0), 1.0)
            .unwrap()
            .pointer_moved(PointerId::MOUSE, Vec2::new(1.0, 2.0))
            .unwrap()
            .key_down(KeyCode::Tab, Modifiers::empty())
            .unwrap()
            .text_input("x")
            .unwrap()
            .focus_lost()
            .frame(0.016)
            .unwrap();
        assert_eq!(
            built.pointer_position(PointerId::MOUSE),
            Some(Vec2::new(1.0, 2.0))
        );
        assert!(built.is_key_down(KeyCode::Tab));
        assert_eq!(built.text(), "x");
        assert!(!built.focused());
        assert!((built.dt() - 0.016).abs() < 1e-6);
    }

    #[test]
    fn pointer_button_bits_and_modifiers() {
        let mut buttons = PointerButtons::EMPTY;
        assert!(buttons.insert(PointerButton::Primary));
        assert!(buttons.contains(PointerButton::Primary));
        assert!(!buttons.insert(PointerButton::Primary));
        assert!(buttons.remove(PointerButton::Primary));
        assert!(buttons.is_empty());

        let modifiers = Modifiers::SHIFT.union(Modifiers::CTRL);
        assert!(modifiers.contains(Modifiers::SHIFT));
        assert!(modifiers.contains(Modifiers::CTRL));
        assert!(!modifiers.contains(Modifiers::ALT));
        assert_eq!(
            modifiers.intersection(Modifiers::CTRL | Modifiers::ALT),
            Modifiers::CTRL
        );
    }

    #[test]
    fn hover_picks_topmost_and_modal_blocks_background() {
        let background = UiId::derive(UiId::ROOT, 1);
        let popup = UiId::derive(UiId::ROOT, 2);
        let modal = LayerId::new(900);
        let mut input = UiInput::new(Vec2::new(100.0, 100.0), 1.0).unwrap();
        input
            .push_event(UiEvent::PointerMoved {
                pointer: PointerId::MOUSE,
                position: Vec2::new(15.0, 15.0),
            })
            .unwrap();

        let out = run(&input, |ui| {
            ui.register(
                background,
                rect(0.0, 0.0, 20.0, 20.0),
                LayerId::CONTENT,
                button_flags(),
            )?;
            ui.register(
                popup,
                rect(10.0, 10.0, 20.0, 20.0),
                LayerId::CONTENT,
                button_flags(),
            )?;
            Ok(())
        });
        assert_eq!(out.memory.hovered(), Some(popup));
        assert_eq!(out.summary.consumed, 1);
        assert_eq!(out.summary.propagated, 0);

        let out = run(&input, |ui| {
            ui.register(
                background,
                rect(0.0, 0.0, 20.0, 20.0),
                LayerId::CONTENT,
                button_flags(),
            )?;
            ui.define_layer(modal, 30, true)?;
            ui.register(popup, rect(10.0, 10.0, 20.0, 20.0), modal, button_flags())?;
            Ok(())
        });
        assert_eq!(out.memory.hovered(), Some(popup));

        let mut outside = UiInput::new(Vec2::new(100.0, 100.0), 1.0).unwrap();
        outside
            .push_event(UiEvent::PointerMoved {
                pointer: PointerId::MOUSE,
                position: Vec2::new(90.0, 90.0),
            })
            .unwrap();
        let out = run(&outside, |ui| {
            ui.register(
                background,
                rect(0.0, 0.0, 20.0, 20.0),
                LayerId::CONTENT,
                button_flags(),
            )?;
            ui.define_layer(modal, 30, true)?;
            ui.register(popup, rect(10.0, 10.0, 20.0, 20.0), modal, button_flags())?;
            Ok(())
        });
        assert_eq!(out.memory.hovered(), None);
        assert_eq!(out.summary.blocked, 1);
    }

    #[test]
    fn press_click_capture_and_release_outside() {
        let button = UiId::derive(UiId::ROOT, 3);
        let mut core = UiCore::new();

        let mut down = UiInput::new(Vec2::new(100.0, 100.0), 1.0).unwrap();
        down.push_event(UiEvent::PointerMoved {
            pointer: PointerId::MOUSE,
            position: Vec2::new(5.0, 5.0),
        })
        .unwrap();
        down.push_event(UiEvent::PointerDown {
            pointer: PointerId::MOUSE,
            position: Vec2::new(5.0, 5.0),
            button: PointerButton::Primary,
            modifiers: Modifiers::empty(),
        })
        .unwrap();
        core.begin(&down).unwrap();
        core.register(
            button,
            rect(0.0, 0.0, 20.0, 20.0),
            LayerId::CONTENT,
            button_flags(),
        )
        .unwrap();
        let summary = core.dispatch().unwrap();
        core.end().unwrap();
        assert_eq!(summary.pressed, Some(button));
        assert!(core.memory().is_captured(button));

        let mut outside = UiInput::new(Vec2::new(100.0, 100.0), 1.0).unwrap();
        outside
            .push_event(UiEvent::PointerMoved {
                pointer: PointerId::MOUSE,
                position: Vec2::new(50.0, 50.0),
            })
            .unwrap();
        outside
            .push_event(UiEvent::PointerUp {
                pointer: PointerId::MOUSE,
                position: Vec2::new(50.0, 50.0),
                button: PointerButton::Primary,
                modifiers: Modifiers::empty(),
            })
            .unwrap();
        core.begin(&outside).unwrap();
        core.register(
            button,
            rect(0.0, 0.0, 20.0, 20.0),
            LayerId::CONTENT,
            button_flags(),
        )
        .unwrap();
        let summary = core.dispatch().unwrap();
        core.end().unwrap();
        assert_eq!(summary.clicked, None);
        assert_eq!(core.memory().pressed(), None);
        assert!(!core.memory().is_captured(button));

        let mut click = UiInput::new(Vec2::new(100.0, 100.0), 1.0).unwrap();
        click
            .push_event(UiEvent::PointerMoved {
                pointer: PointerId::MOUSE,
                position: Vec2::new(5.0, 5.0),
            })
            .unwrap();
        click
            .push_event(UiEvent::PointerDown {
                pointer: PointerId::MOUSE,
                position: Vec2::new(5.0, 5.0),
                button: PointerButton::Primary,
                modifiers: Modifiers::empty(),
            })
            .unwrap();
        click
            .push_event(UiEvent::PointerUp {
                pointer: PointerId::MOUSE,
                position: Vec2::new(6.0, 6.0),
                button: PointerButton::Primary,
                modifiers: Modifiers::empty(),
            })
            .unwrap();
        let out = run(&click, |ui| {
            ui.register(
                button,
                rect(0.0, 0.0, 20.0, 20.0),
                LayerId::CONTENT,
                button_flags(),
            )?;
            Ok(())
        });
        assert_eq!(out.summary.clicked, Some(button));
        assert_eq!(out.summary.clicks, vec![button]);
    }

    #[test]
    fn drag_starts_after_threshold_and_ends_on_release() {
        let drag_id = UiId::derive(UiId::ROOT, 4);
        let flags = WidgetFlags::HOVERABLE | WidgetFlags::DRAGGABLE;
        let mut core = UiCore::new();

        let mut press = UiInput::new(Vec2::new(100.0, 100.0), 1.0).unwrap();
        press
            .push_event(UiEvent::PointerMoved {
                pointer: PointerId::MOUSE,
                position: Vec2::new(10.0, 10.0),
            })
            .unwrap();
        press
            .push_event(UiEvent::PointerDown {
                pointer: PointerId::MOUSE,
                position: Vec2::new(10.0, 10.0),
                button: PointerButton::Primary,
                modifiers: Modifiers::empty(),
            })
            .unwrap();
        core.begin(&press).unwrap();
        core.register(drag_id, rect(0.0, 0.0, 20.0, 20.0), LayerId::CONTENT, flags)
            .unwrap();
        core.dispatch().unwrap();
        core.end().unwrap();
        assert!(!core.memory().drag().unwrap().started);

        let mut small = UiInput::new(Vec2::new(100.0, 100.0), 1.0).unwrap();
        small
            .push_event(UiEvent::PointerMoved {
                pointer: PointerId::MOUSE,
                position: Vec2::new(12.0, 10.0),
            })
            .unwrap();
        core.begin(&small).unwrap();
        core.register(drag_id, rect(0.0, 0.0, 20.0, 20.0), LayerId::CONTENT, flags)
            .unwrap();
        core.dispatch().unwrap();
        core.end().unwrap();
        assert!(!core.memory().drag().unwrap().started);

        let mut big = UiInput::new(Vec2::new(100.0, 100.0), 1.0).unwrap();
        big.push_event(UiEvent::PointerMoved {
            pointer: PointerId::MOUSE,
            position: Vec2::new(20.0, 10.0),
        })
        .unwrap();
        core.begin(&big).unwrap();
        core.register(drag_id, rect(0.0, 0.0, 20.0, 20.0), LayerId::CONTENT, flags)
            .unwrap();
        let summary = core.dispatch().unwrap();
        core.end().unwrap();
        let drag = core.memory().drag().unwrap();
        assert!(drag.started);
        assert_eq!(drag.offset, Vec2::new(10.0, 0.0));
        assert_eq!(summary.drag, Some(drag_id));

        let mut release = UiInput::new(Vec2::new(100.0, 100.0), 1.0).unwrap();
        release
            .push_event(UiEvent::PointerUp {
                pointer: PointerId::MOUSE,
                position: Vec2::new(20.0, 10.0),
                button: PointerButton::Primary,
                modifiers: Modifiers::empty(),
            })
            .unwrap();
        core.begin(&release).unwrap();
        core.register(drag_id, rect(0.0, 0.0, 20.0, 20.0), LayerId::CONTENT, flags)
            .unwrap();
        core.dispatch().unwrap();
        core.end().unwrap();
        assert!(core.memory().drag().is_none());
    }

    #[test]
    fn tab_focus_order_wraps_and_enter_activates() {
        fn register_focusables(
            ui: &mut UiCore,
            ids: [UiId; 3],
            flags: WidgetFlags,
        ) -> Result<(), UiError> {
            ui.register(ids[0], rect(0.0, 0.0, 10.0, 10.0), LayerId::CONTENT, flags)?;
            ui.register(ids[1], rect(20.0, 0.0, 10.0, 10.0), LayerId::CONTENT, flags)?;
            ui.register(ids[2], rect(40.0, 0.0, 10.0, 10.0), LayerId::CONTENT, flags)?;
            Ok(())
        }

        let first = UiId::derive(UiId::ROOT, 5);
        let second = UiId::derive(UiId::ROOT, 6);
        let third = UiId::derive(UiId::ROOT, 7);
        let flags = WidgetFlags::FOCUSABLE | WidgetFlags::CLICKABLE;
        let mut core = UiCore::new();

        for expected in [first, second, third, first] {
            let input = key_input(KeyCode::Tab, Modifiers::empty());
            core.begin(&input).unwrap();
            register_focusables(&mut core, [first, second, third], flags).unwrap();
            core.dispatch().unwrap();
            core.end().unwrap();
            assert_eq!(core.memory().focused(), Some(expected));
        }

        let input = key_input(KeyCode::Tab, Modifiers::SHIFT);
        core.begin(&input).unwrap();
        register_focusables(&mut core, [first, second, third], flags).unwrap();
        core.dispatch().unwrap();
        core.end().unwrap();
        assert_eq!(core.memory().focused(), Some(third));

        let input = key_input(KeyCode::Enter, Modifiers::empty());
        core.begin(&input).unwrap();
        register_focusables(&mut core, [first, second, third], flags).unwrap();
        let summary = core.dispatch().unwrap();
        core.end().unwrap();
        assert_eq!(summary.clicked, Some(third));

        let input = key_input(KeyCode::Escape, Modifiers::empty());
        core.begin(&input).unwrap();
        register_focusables(&mut core, [first, second, third], flags).unwrap();
        core.dispatch().unwrap();
        core.end().unwrap();
        assert_eq!(core.memory().focused(), None);
    }

    #[test]
    fn scroll_is_consumed_by_topmost_scrollable_and_clamped() {
        let scroller = UiId::derive(UiId::ROOT, 8);
        let overlay = UiId::derive(UiId::ROOT, 9);
        let mut core = UiCore::new();

        let mut input = UiInput::new(Vec2::new(100.0, 100.0), 1.0).unwrap();
        input
            .push_event(UiEvent::Wheel {
                pointer: PointerId::MOUSE,
                position: Vec2::new(5.0, 5.0),
                delta: Vec2::new(0.0, 10.0),
                modifiers: Modifiers::empty(),
            })
            .unwrap();
        core.begin(&input).unwrap();
        core.register(
            scroller,
            rect(0.0, 0.0, 20.0, 20.0),
            LayerId::CONTENT,
            WidgetFlags::SCROLLABLE,
        )
        .unwrap();
        core.register(
            overlay,
            rect(0.0, 0.0, 20.0, 20.0),
            LayerId::CONTENT,
            WidgetFlags::HOVERABLE,
        )
        .unwrap();
        core.memory_mut()
            .set_scroll_extent(scroller, Vec2::new(0.0, 15.0))
            .unwrap();
        let summary = core.dispatch().unwrap();
        core.end().unwrap();
        assert_eq!(summary.scrolled, Some(scroller));
        assert_eq!(core.memory().scroll_offset(scroller), Vec2::new(0.0, 10.0));

        let mut more = UiInput::new(Vec2::new(100.0, 100.0), 1.0).unwrap();
        more.push_event(UiEvent::Wheel {
            pointer: PointerId::MOUSE,
            position: Vec2::new(5.0, 5.0),
            delta: Vec2::new(0.0, 100.0),
            modifiers: Modifiers::empty(),
        })
        .unwrap();
        core.begin(&more).unwrap();
        core.register(
            scroller,
            rect(0.0, 0.0, 20.0, 20.0),
            LayerId::CONTENT,
            WidgetFlags::SCROLLABLE,
        )
        .unwrap();
        core.register(
            overlay,
            rect(0.0, 0.0, 20.0, 20.0),
            LayerId::CONTENT,
            WidgetFlags::HOVERABLE,
        )
        .unwrap();
        core.dispatch().unwrap();
        core.end().unwrap();
        assert_eq!(core.memory().scroll_offset(scroller), Vec2::new(0.0, 15.0));

        let mut none = UiInput::new(Vec2::new(100.0, 100.0), 1.0).unwrap();
        none.push_event(UiEvent::Wheel {
            pointer: PointerId::MOUSE,
            position: Vec2::new(5.0, 5.0),
            delta: Vec2::new(0.0, 10.0),
            modifiers: Modifiers::empty(),
        })
        .unwrap();
        core.begin(&none).unwrap();
        core.register(
            overlay,
            rect(0.0, 0.0, 20.0, 20.0),
            LayerId::CONTENT,
            WidgetFlags::HOVERABLE,
        )
        .unwrap();
        let summary = core.dispatch().unwrap();
        core.end().unwrap();
        assert_eq!(summary.scrolled, None);
        assert_eq!(summary.propagated, 1);
    }

    #[test]
    fn text_input_routes_to_focused_widget() {
        let text_id = UiId::derive(UiId::ROOT, 10);
        let mut input = UiInput::new(Vec2::new(100.0, 100.0), 1.0).unwrap();
        input
            .push_event(UiEvent::PointerMoved {
                pointer: PointerId::MOUSE,
                position: Vec2::new(5.0, 5.0),
            })
            .unwrap();
        input
            .push_event(UiEvent::PointerDown {
                pointer: PointerId::MOUSE,
                position: Vec2::new(5.0, 5.0),
                button: PointerButton::Primary,
                modifiers: Modifiers::empty(),
            })
            .unwrap();
        input
            .push_event(UiEvent::Text {
                text: "hello".to_string(),
            })
            .unwrap();
        let out = run(&input, |ui| {
            ui.register(
                text_id,
                rect(0.0, 0.0, 20.0, 20.0),
                LayerId::CONTENT,
                WidgetFlags::HOVERABLE
                    | WidgetFlags::FOCUSABLE
                    | WidgetFlags::TEXT_INPUT
                    | WidgetFlags::CLICKABLE,
            )?;
            Ok(())
        });
        assert_eq!(out.memory.text(text_id), Some("hello"));
        assert_eq!(out.summary.consumed, 3);
    }

    #[test]
    fn memory_prunes_disappeared_widgets_and_rolls_back() {
        let widget = UiId::derive(UiId::ROOT, 11);
        let input = UiInput::new(Vec2::new(100.0, 100.0), 1.0).unwrap();
        let mut core = UiCore::new();
        core.begin(&input).unwrap();
        core.register(
            widget,
            rect(0.0, 0.0, 10.0, 10.0),
            LayerId::CONTENT,
            button_flags(),
        )
        .unwrap();
        core.dispatch().unwrap();
        core.end().unwrap();
        assert!(core.memory().widget(widget).is_some());

        core.begin(&input).unwrap();
        core.dispatch().unwrap();
        core.end().unwrap();
        assert!(core.memory().widget(widget).is_some());

        core.begin(&input).unwrap();
        core.dispatch().unwrap();
        core.end().unwrap();
        assert!(core.memory().widget(widget).is_none());

        let mut memory = UiMemory::new();
        memory.begin_frame(&input).unwrap();
        memory.mark_seen(widget);
        memory.set_hovered(Some(widget));
        memory.rollback().unwrap();
        assert!(memory.widget(widget).is_none());
        assert_eq!(memory.hovered(), None);
        assert_eq!(memory.frame(), 1);
        assert!(memory.rollback().is_err());
    }

    #[test]
    fn animations_tick_and_finish() {
        let target = UiId::derive(UiId::ROOT, 12);
        let mut memory = UiMemory::new();
        let start = UiInput::new(Vec2::new(100.0, 100.0), 1.0).unwrap();
        memory.begin_frame(&start).unwrap();
        memory
            .animate(target, 0.0, 1.0, 1.0, Easing::Linear)
            .unwrap();
        assert_eq!(memory.animation_value(target), Some(0.0));

        let half = UiInput::new(Vec2::new(100.0, 100.0), 1.0)
            .unwrap()
            .frame(0.5)
            .unwrap();
        memory.begin_frame(&half).unwrap();
        assert!((memory.animation_value(target).unwrap() - 0.5).abs() < 1e-6);

        let done = UiInput::new(Vec2::new(100.0, 100.0), 1.0)
            .unwrap()
            .frame(1.0)
            .unwrap();
        memory.begin_frame(&done).unwrap();
        let animation = memory.animation(target).unwrap();
        assert!(animation.finished);
        assert_eq!(animation.value, 1.0);
        assert_eq!(memory.prune_finished_animations(), 1);
        assert!(memory.animation(target).is_none());

        assert!(Animation::new(0.0, 1.0, 0.0, Easing::Linear).is_err());
        assert!(Animation::new(0.0, 1.0, -1.0, Easing::Linear).is_err());
    }

    #[test]
    fn draw_batches_clip_and_indices() {
        let mut draw = UiDrawList::new();
        draw.rect_logical(
            rect(0.0, 0.0, 10.0, 10.0),
            1.0,
            Color::WHITE,
            1,
            UiShader::Rect,
        )
        .unwrap();
        draw.rect_logical(
            rect(20.0, 0.0, 10.0, 10.0),
            1.0,
            Color::WHITE,
            1,
            UiShader::Rect,
        )
        .unwrap();
        assert_eq!(draw.batches.len(), 1);
        assert_eq!(draw.total_vertices(), 8);
        assert_eq!(draw.total_indices(), 12);
        assert!(draw.validate().is_ok());

        draw.rect_logical(
            rect(40.0, 0.0, 10.0, 10.0),
            1.0,
            Color::WHITE,
            1,
            UiShader::Text,
        )
        .unwrap();
        assert_eq!(draw.batches.len(), 2);
        assert_eq!(draw.batches[1].shader, UiShader::Text);

        draw.push_clip(ClipRect::from_logical(rect(0.0, 0.0, 50.0, 50.0), 1.0).unwrap())
            .unwrap();
        draw.rect_logical(
            rect(60.0, 0.0, 10.0, 10.0),
            1.0,
            Color::WHITE,
            1,
            UiShader::Rect,
        )
        .unwrap();
        assert_eq!(draw.batches.len(), 3);
        assert!(draw.batches[2].scissor.is_some());
        let clip = draw.batches[2].scissor.unwrap();
        assert!(clip.contains(Vec2::new(10.0, 10.0)));
        assert!(!clip.contains(Vec2::new(60.0, 0.0)));

        let _ = draw.pop_clip();
        draw.rect_logical(
            rect(80.0, 0.0, 10.0, 10.0),
            1.0,
            Color::WHITE,
            1,
            UiShader::Rect,
        )
        .unwrap();
        assert_eq!(draw.batches.len(), 4);
        assert_eq!(draw.batches[3].scissor, None);
        assert_eq!(draw.total_vertices(), 20);

        for batch in &draw.batches {
            let vertex_count = batch.vertices.len() as u32;
            for &index in &batch.indices {
                assert!(index < vertex_count);
            }
            assert!(batch.bounds().is_some());
        }
        assert_eq!(draw.batches[0].atlas_id, 1);
        assert_eq!(draw.batches[0].vertices[0].color, Color::WHITE);
        assert_eq!(draw.batches[0].vertices[0].uv, Vec2::ZERO);
        assert_eq!(draw.batches[0].vertices[2].uv, Vec2::new(1.0, 1.0));
    }

    #[test]
    fn draw_batch_order_preserves_interleaved_quads_and_merges_adjacent() {
        let mut draw = UiDrawList::new();
        let red = Color::RED;
        let blue = Color::BLUE;
        draw.rect_logical(rect(0.0, 0.0, 10.0, 10.0), 1.0, red, 1, UiShader::Rect)
            .unwrap();
        draw.rect_logical(rect(10.0, 0.0, 10.0, 10.0), 1.0, blue, 2, UiShader::Rect)
            .unwrap();
        draw.rect_logical(rect(20.0, 0.0, 10.0, 10.0), 1.0, red, 1, UiShader::Rect)
            .unwrap();
        assert_eq!(draw.batches.len(), 3);
        assert_eq!(draw.batches[0].atlas_id, 1);
        assert_eq!(draw.batches[1].atlas_id, 2);
        assert_eq!(draw.batches[2].atlas_id, 1);
        assert_eq!(draw.batches[0].vertices[0].color, red);
        assert_eq!(draw.batches[1].vertices[0].color, blue);
        assert_eq!(draw.batches[2].vertices[0].color, red);
        assert_eq!(draw.batches[0].vertices[0].pos, Vec2::new(0.0, 0.0));
        assert_eq!(draw.batches[1].vertices[0].pos, Vec2::new(10.0, 0.0));
        assert_eq!(draw.batches[2].vertices[0].pos, Vec2::new(20.0, 0.0));
        for batch in &draw.batches {
            assert_eq!(batch.vertices.len(), 4);
            assert_eq!(batch.indices, vec![0, 1, 2, 0, 2, 3]);
        }
        assert!(draw.validate().is_ok());

        let mut merged = UiDrawList::new();
        merged
            .rect_logical(rect(0.0, 0.0, 10.0, 10.0), 1.0, red, 1, UiShader::Rect)
            .unwrap();
        merged
            .rect_logical(rect(20.0, 0.0, 10.0, 10.0), 1.0, red, 1, UiShader::Rect)
            .unwrap();
        assert_eq!(merged.batches.len(), 1);
        assert_eq!(merged.batches[0].vertices.len(), 8);
        assert_eq!(
            merged.batches[0].indices,
            vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]
        );

        merged
            .rect_logical(rect(40.0, 0.0, 10.0, 10.0), 1.0, red, 1, UiShader::Text)
            .unwrap();
        assert_eq!(merged.batches.len(), 2);
        let clip = ClipRect::from_logical(rect(0.0, 0.0, 50.0, 50.0), 1.0).unwrap();
        merged.push_clip(clip).unwrap();
        merged
            .rect_logical(rect(0.0, 0.0, 10.0, 10.0), 1.0, red, 1, UiShader::Rect)
            .unwrap();
        merged
            .rect_logical(rect(10.0, 0.0, 10.0, 10.0), 1.0, red, 1, UiShader::Rect)
            .unwrap();
        assert_eq!(merged.batches.len(), 3);
        assert_eq!(merged.batches[2].scissor, Some(clip));
        assert_eq!(merged.batches[2].vertices.len(), 8);

        // After popping the clip, equal adjacent quads merge into a new unclipped batch.
        assert_eq!(merged.pop_clip(), Some(clip));
        merged
            .rect_logical(rect(0.0, 0.0, 10.0, 10.0), 1.0, red, 1, UiShader::Rect)
            .unwrap();
        merged
            .rect_logical(rect(10.0, 0.0, 10.0, 10.0), 1.0, red, 1, UiShader::Rect)
            .unwrap();
        assert_eq!(merged.batches.len(), 4);
        assert_eq!(merged.batches[3].scissor, None);
        assert_eq!(merged.batches[3].vertices.len(), 8);
        assert!(merged.validate().is_ok());
    }

    #[test]
    fn clip_stack_nests_intersects_and_restores() {
        let mut draw = UiDrawList::new();
        let outer = ClipRect::from_logical(rect(0.0, 0.0, 100.0, 100.0), 1.0).unwrap();
        let middle = ClipRect::from_logical(rect(50.0, 20.0, 100.0, 100.0), 1.0).unwrap();
        let inner = ClipRect::from_logical(rect(60.0, 0.0, 20.0, 30.0), 1.0).unwrap();
        draw.push_clip(outer).unwrap();
        assert_eq!(draw.current_clip(), Some(outer));
        draw.push_clip(middle).unwrap();
        let expected_middle = outer.intersection(middle);
        assert_eq!(draw.current_clip(), Some(expected_middle));
        assert_eq!(expected_middle.rect(), rect(50.0, 20.0, 50.0, 80.0));
        draw.push_clip(inner).unwrap();
        let expected_inner = expected_middle.intersection(inner);
        assert_eq!(draw.current_clip(), Some(expected_inner));
        assert_eq!(expected_inner.rect(), rect(60.0, 20.0, 20.0, 10.0));
        let snapshot = draw.clone();
        assert_eq!(snapshot, draw);
        assert_eq!(draw.pop_clip(), Some(expected_inner));
        assert_eq!(draw.current_clip(), Some(expected_middle));
        assert_eq!(draw.pop_clip(), Some(expected_middle));
        assert_eq!(draw.current_clip(), Some(outer));
        assert_eq!(draw.pop_clip(), Some(outer));
        assert_eq!(draw.current_clip(), None);
        assert_eq!(draw.pop_clip(), None);
        assert_eq!(draw.current_clip(), None);

        let outer_small = ClipRect::from_logical(rect(0.0, 0.0, 10.0, 10.0), 1.0).unwrap();
        let far = ClipRect::from_logical(rect(20.0, 20.0, 10.0, 10.0), 1.0).unwrap();
        draw.push_clip(outer_small).unwrap();
        draw.push_clip(far).unwrap();
        let disjoint = draw.current_clip().unwrap();
        assert!(disjoint.is_empty());
        assert_eq!(draw.pop_clip(), Some(disjoint));
        assert_eq!(draw.current_clip(), Some(outer_small));

        draw.clear_retaining_capacity();
        assert_eq!(draw.current_clip(), None);
        assert_eq!(draw.pop_clip(), None);
        draw.push_clip(outer).unwrap();
        draw.clear();
        assert_eq!(draw.current_clip(), None);
        assert_eq!(draw.pop_clip(), None);
    }

    #[test]
    fn with_clip_restores_clip_stack_on_error_and_nested_pushes() {
        let mut draw = UiDrawList::new();
        let outer = ClipRect::from_logical(rect(0.0, 0.0, 100.0, 100.0), 1.0).unwrap();
        let inner = ClipRect::from_logical(rect(10.0, 10.0, 20.0, 20.0), 1.0).unwrap();
        let extra = ClipRect::from_logical(rect(0.0, 0.0, 15.0, 15.0), 1.0).unwrap();
        draw.push_clip(outer).unwrap();
        let error: Result<(), UiError> = draw.with_clip(inner, |list| {
            assert_eq!(list.current_clip(), Some(outer.intersection(inner)));
            list.push_clip(extra)?;
            assert_eq!(
                list.current_clip(),
                Some(outer.intersection(inner).intersection(extra))
            );
            Err(UiError::InvalidGeometry {
                context: "test failure",
            })
        });
        assert!(matches!(error, Err(UiError::InvalidGeometry { .. })));
        assert_eq!(draw.current_clip(), Some(outer));
        assert_eq!(draw.pop_clip(), Some(outer));
        assert_eq!(draw.current_clip(), None);
        assert_eq!(draw.pop_clip(), None);

        let value = draw
            .with_clip(outer, |list| Ok(list.current_clip()))
            .unwrap();
        assert_eq!(value, Some(outer));
        assert_eq!(draw.current_clip(), None);
    }

    #[test]
    fn nested_clip_is_restored_after_with_clip() {
        let mut draw = UiDrawList::new();
        draw.push_clip(ClipRect::from_logical(rect(0.0, 0.0, 100.0, 100.0), 1.0).unwrap())
            .unwrap();
        let value = draw
            .with_clip(
                ClipRect::from_logical(rect(10.0, 10.0, 20.0, 20.0), 1.0).unwrap(),
                |list| {
                    list.rect_logical(
                        rect(0.0, 0.0, 50.0, 50.0),
                        1.0,
                        Color::WHITE,
                        1,
                        UiShader::Rect,
                    )?;
                    Ok(list.current_clip())
                },
            )
            .unwrap();
        assert!(value.is_some());
        assert_eq!(
            draw.current_clip().unwrap().rect(),
            rect(0.0, 0.0, 100.0, 100.0)
        );
        let _ = draw.pop_clip();
        assert!(draw.current_clip().is_none());
    }

    #[test]
    fn draw_buffer_reuse_and_clear() {
        let mut draw = UiDrawList::new();
        draw.rect_logical(
            rect(0.0, 0.0, 10.0, 10.0),
            1.0,
            Color::WHITE,
            1,
            UiShader::Rect,
        )
        .unwrap();
        let capacity = draw.capacity();
        assert!(capacity >= 8);
        draw.clear_retaining_capacity();
        assert_eq!(draw.total_vertices(), 0);
        assert!(draw.capacity() >= capacity);
        draw.rect_logical(
            rect(0.0, 0.0, 10.0, 10.0),
            1.0,
            Color::WHITE,
            1,
            UiShader::Rect,
        )
        .unwrap();
        assert_eq!(draw.batches.len(), 1);
        draw.clear();
        assert_eq!(draw.capacity(), 0);
        assert!(draw.is_empty());
    }

    #[test]
    fn draw_limits_and_invalid_geometry() {
        let mut draw = UiDrawList::new();
        for index in 0..UiLimits::DEFAULT.max_batches {
            let atlas = u32::try_from(index).unwrap();
            draw.rect_logical(
                rect(index as f32 * 20.0, 0.0, 10.0, 10.0),
                1.0,
                Color::WHITE,
                atlas,
                UiShader::Rect,
            )
            .unwrap();
        }
        assert_eq!(draw.batches.len(), UiLimits::DEFAULT.max_batches);
        let result = draw.rect_logical(
            rect(10_000.0, 0.0, 10.0, 10.0),
            1.0,
            Color::WHITE,
            9999,
            UiShader::Rect,
        );
        assert!(matches!(
            result,
            Err(UiError::LimitExceeded {
                kind: UiLimitKind::Batches,
                ..
            })
        ));

        let invalid = Rect {
            min: Vec2::ZERO,
            max: Vec2::new(f32::NAN, 1.0),
        };
        assert!(draw.rect(invalid, Color::WHITE, 0, UiShader::Rect).is_err());
        let bad_quad = UiQuad::new(
            0,
            UiShader::Rect,
            [UiVertex::default(); 4],
            [0, 1, 2, 0, 2, 4],
        );
        assert!(draw.push_quad(bad_quad).is_err());

        let mut batch = UiBatch::new(0, UiShader::Rect, None);
        assert!(batch.push_index(0).is_err());
        batch.push_vertex(UiVertex::default()).unwrap();
        batch.push_index(0).unwrap();
        assert!(batch.push_index(1).is_err());
        assert!(UiBatch::new(0, UiShader::Rect, None).validate().is_ok());

        let mut requests = TextureRequests::new();
        for index in 0..UiLimits::DEFAULT.max_textures {
            requests
                .request(u32::try_from(index).unwrap(), 1, 1, TextureFormat::Rgba8)
                .unwrap();
        }
        assert_eq!(requests.len(), UiLimits::DEFAULT.max_textures);
        let result = requests.push(TextureRequest::meta(9999, 1, 1, TextureFormat::Rgba8).unwrap());
        assert!(matches!(
            result,
            Err(UiError::LimitExceeded {
                kind: UiLimitKind::Textures,
                ..
            })
        ));
        assert!(TextureRequest::new(0, 0, 1, TextureFormat::Rgba8, Vec::new()).is_err());
        assert!(TextureRequest::new(0, 1, 1, TextureFormat::Rgba8, vec![0_u8; 3]).is_err());
        assert!(TextureRequest::new(0, 1, 1, TextureFormat::Rgba8, vec![0_u8; 4]).is_ok());

        let mut textured = UiDrawList::new();
        textured
            .textures
            .request(1, 2, 2, TextureFormat::Alpha8)
            .unwrap();
        assert!(textured.textures.contains(1));
        assert!(textured.textures.validate().is_ok());
        assert!(textured.validate().is_ok());
    }

    #[test]
    fn theme_json_round_trip_and_validation() {
        let dark = UiTheme::dark();
        let light = UiTheme::light();
        for theme in [dark.clone(), light.clone()] {
            let value = theme.to_json().unwrap();
            let text = json::to_string_pretty(&value).unwrap();
            let parsed = json::parse(&text).unwrap();
            let restored = UiTheme::from_json(&parsed).unwrap();
            assert_eq!(restored, theme);
            let restored_from_str = UiTheme::from_json_str(&text).unwrap();
            assert_eq!(restored_from_str, theme);
        }

        let scaled = dark.scaled(2.0).unwrap();
        assert_eq!(scaled.scale, 2.0);
        assert_eq!(scaled.spacing.md, dark.spacing.md * 2.0);
        assert_eq!(scaled.radii.md, dark.radii.md * 2.0);
        assert_eq!(scaled.text.sizes.md, dark.text.sizes.md * 2.0);
        assert!(dark.scaled(0.0).is_err());
        assert!(dark.scaled(f32::NAN).is_err());

        let bad = json::parse(
            r#"{"schema_version":1,"scale":0,"colors":{},"spacing":{},"radii":{},"text":{}}"#,
        )
        .unwrap();
        assert!(UiTheme::from_json(&bad).is_err());
        let unsupported = json::parse(
            r#"{"schema_version":2,"scale":1,"colors":{},"spacing":{},"radii":{},"text":{}}"#,
        )
        .unwrap();
        assert!(UiTheme::from_json(&unsupported).is_err());
        let missing = json::parse(r#"{"schema_version":1}"#).unwrap();
        assert!(UiTheme::from_json(&missing).is_err());
        assert!(UiTheme::from_json_str("not json").is_err());

        let state = StateColors::new(Color::BLACK, Color::RED, Color::GREEN, Color::GRAY);
        assert_eq!(state.get(UiVisualState::Hover), Color::RED);
        assert_eq!(state.get(UiVisualState::Active), Color::GREEN);
        let state_json = state.to_json().unwrap();
        let state_restored = StateColors::from_json(Some(&state_json), "state").unwrap();
        assert_eq!(state_restored, state);
    }

    #[test]
    fn headless_frame_routes_and_draws() {
        let button = UiId::derive(UiId::ROOT, 13);
        let mut input = UiInput::new(Vec2::new(200.0, 200.0), 2.0).unwrap();
        input
            .push_event(UiEvent::PointerMoved {
                pointer: PointerId::MOUSE,
                position: Vec2::new(10.0, 10.0),
            })
            .unwrap();
        input
            .push_event(UiEvent::PointerDown {
                pointer: PointerId::MOUSE,
                position: Vec2::new(10.0, 10.0),
                button: PointerButton::Primary,
                modifiers: Modifiers::empty(),
            })
            .unwrap();
        input
            .push_event(UiEvent::PointerUp {
                pointer: PointerId::MOUSE,
                position: Vec2::new(10.0, 10.0),
                button: PointerButton::Primary,
                modifiers: Modifiers::empty(),
            })
            .unwrap();
        let out = run_headless_with_theme(&input, UiTheme::light(), |ui| {
            ui.register(
                button,
                rect(0.0, 0.0, 50.0, 50.0),
                LayerId::CONTENT,
                button_flags(),
            )?;
            ui.draw_mut().rect_logical(
                rect(0.0, 0.0, 50.0, 50.0),
                2.0,
                Color::from_u32(0xFF00_00FF),
                0,
                UiShader::Rect,
            )?;
            ui.draw_mut()
                .side_effects_mut()
                .set_cursor(CursorIcon::Pointer);
            ui.draw_mut().side_effects_mut().copy_to_clipboard("label");
            ui.draw_mut()
                .side_effects_mut()
                .set_ime(ImeEffect::show(Vec2::new(1.0, 2.0)));
            Ok(())
        })
        .unwrap();
        assert_eq!(out.summary.clicked, Some(button));
        assert_eq!(out.draw_list.total_vertices(), 4);
        assert_eq!(out.draw_list.side_effects.cursor, Some(CursorIcon::Pointer));
        assert!(matches!(
            out.draw_list.side_effects.clipboard,
            Some(ClipboardEffect::Copy(_))
        ));
        assert_eq!(
            out.draw_list
                .side_effects
                .ime
                .as_ref()
                .map(|ime| ime.action),
            Some(ImeAction::Show)
        );
        assert_eq!(out.memory.hovered(), Some(button));
        assert!(out.draw_list.validate().is_ok());
    }

    #[test]
    fn registration_and_layer_errors() {
        let id = UiId::derive(UiId::ROOT, 14);
        let missing_layer = run_headless(&input(), |ui| {
            ui.register(
                id,
                rect(0.0, 0.0, 10.0, 10.0),
                LayerId::new(1234),
                button_flags(),
            )
        });
        assert!(matches!(missing_layer, Err(UiError::UnknownLayer(_))));

        let duplicate = run_headless(&input(), |ui| {
            ui.register(
                id,
                rect(0.0, 0.0, 10.0, 10.0),
                LayerId::CONTENT,
                button_flags(),
            )?;
            ui.register(
                id,
                rect(0.0, 0.0, 10.0, 10.0),
                LayerId::CONTENT,
                button_flags(),
            )
        });
        assert!(matches!(duplicate, Err(UiError::DuplicateWidget(_))));

        let duplicate_layer =
            run_headless(&input(), |ui| ui.define_layer(LayerId::CONTENT, 5, false));
        assert!(matches!(duplicate_layer, Err(UiError::DuplicateLayer(_))));

        let invalid_rect = Rect {
            min: Vec2::ZERO,
            max: Vec2::new(-1.0, 1.0),
        };
        let bad_rect = run_headless(&input(), |ui| {
            ui.register(id, invalid_rect, LayerId::CONTENT, button_flags())
        });
        assert!(matches!(bad_rect, Err(UiError::InvalidGeometry { .. })));

        let mut core = UiCore::new();
        assert!(matches!(
            core.dispatch(),
            Err(UiError::InvalidFrameState { .. })
        ));
    }

    #[test]
    fn side_effects_carry_cursor_clipboard_ime_and_focus() {
        let focus_id = UiId::derive(UiId::ROOT, 15);
        let mut effects = SideEffects::new();
        assert!(effects.is_empty());
        effects.set_cursor(CursorIcon::Grabbing);
        effects.cut_to_clipboard("value");
        effects.paste_from_clipboard();
        effects.set_ime(ImeEffect::set_text("abc"));
        effects.request_focus(focus_id);
        effects.request_redraw();
        assert!(!effects.is_empty());
        assert_eq!(effects.cursor, Some(CursorIcon::Grabbing));
        assert!(matches!(effects.clipboard, Some(ClipboardEffect::Paste)));
        assert_eq!(
            effects.ime.as_ref().map(|ime| ime.text.as_str()),
            Some("abc")
        );
        assert_eq!(effects.focus_request, Some(focus_id));
        assert_eq!(effects.take_focus_request(), Some(focus_id));
        assert!(effects.take_focus_request().is_none());
        effects.clear();
        assert!(effects.is_empty());
    }

    #[test]
    fn memory_scroll_and_capture_helpers() {
        let id = UiId::derive(UiId::ROOT, 16);
        let mut memory = UiMemory::new();
        memory.mark_seen(id);
        memory
            .set_scroll_extent(id, Vec2::new(100.0, 50.0))
            .unwrap();
        assert_eq!(memory.scroll_offset(id), Vec2::ZERO);
        assert_eq!(
            memory.scroll_by(id, Vec2::new(200.0, -5.0)).unwrap(),
            Vec2::new(100.0, 0.0)
        );
        memory.set_scroll_offset(id, Vec2::new(1.0, 1.0)).unwrap();
        assert_eq!(memory.scroll_offset(id), Vec2::new(1.0, 1.0));
        assert!(memory
            .set_scroll_offset(id, Vec2::new(f32::NAN, 0.0))
            .is_err());

        let pointer = PointerId::new(9);
        let capture = Capture::new(pointer, id, PointerButton::Primary, Vec2::new(1.0, 2.0));
        memory.set_capture(capture);
        assert_eq!(memory.capture(pointer), Some(capture));
        assert!(memory.is_captured(id));
        memory.update_capture_position(pointer, Vec2::new(3.0, 4.0));
        assert_eq!(
            memory.capture(pointer).unwrap().last_position,
            Vec2::new(3.0, 4.0)
        );
        let removed = memory.remove_capture(pointer).unwrap();
        assert_eq!(removed.pointer, pointer);
        assert_eq!(removed.widget, id);
        assert_eq!(removed.last_position, Vec2::new(3.0, 4.0));
        assert!(memory.capture(pointer).is_none());
    }

    #[test]
    fn interaction_visual_state_selection() {
        let mut state = InteractionState::new();
        assert!(state.enabled());
        assert!(!state.hovered());
        assert!(!state.pressed());
        assert!(!state.captured());
        assert!(!state.focused());
        assert!(!state.active());
        assert_eq!(state.visual(), UiVisualState::Normal);
        state.set_hovered(true);
        assert!(state.hovered());
        assert_eq!(state.visual(), UiVisualState::Hover);
        state.set_pressed(true);
        state.set_active(true);
        assert!(state.pressed());
        assert!(state.active());
        assert_eq!(state.visual(), UiVisualState::Active);
        state.set_enabled(false);
        assert!(!state.enabled());
        assert_eq!(state.visual(), UiVisualState::Disabled);

        state.set_captured(true);
        state.set_focused(true);
        assert!(state.captured());
        assert!(state.focused());
        assert!(state.contains(InteractionState::CAPTURED));
        assert!(state.contains(InteractionState::FOCUSED));
        state.set_hovered(false);
        assert!(state.remove(InteractionState::CAPTURED));
        assert!(!state.captured());
        assert!(!state.remove(InteractionState::CAPTURED));
        assert!(state.insert(InteractionState::HOVERED));
        assert!(state.hovered());
        let raw = InteractionState::from_bits(state.bits());
        assert_eq!(raw, state);
        assert_eq!(InteractionState::default(), InteractionState::new());
        assert_eq!(
            UiVisualState::new(false, false, false),
            UiVisualState::Normal
        );
    }

    #[test]
    fn core_theme_and_limit_configuration() {
        let theme = UiTheme::light();
        let core = UiCore::with_theme(theme.clone()).unwrap();
        assert_eq!(core.theme(), &theme);
        assert_eq!(UiLimits::new(UiLimitsConfig::default()), UiLimits::DEFAULT);
        let limits = UiLimits::new(UiLimitsConfig {
            max_batches: 1,
            max_vertices_per_batch: 10,
            max_indices_per_batch: 10,
            max_total_vertices: 100,
            max_total_indices: 100,
            max_textures: 4,
            max_widgets: 2,
            max_layers: 8,
        });
        assert!(limits.validate().is_ok());
        let core = UiCore::new().with_limits(limits).unwrap();
        assert_eq!(core.limits(), limits);
        assert!(UiCore::new()
            .with_limits(UiLimits::new(UiLimitsConfig {
                max_batches: 0,
                ..UiLimitsConfig::default()
            }))
            .is_err());
        assert!(limits.check_batches(2).is_err());
        assert!(limits.check_batches(1).is_ok());
        let mut core = UiCore::new();
        assert!(core.set_theme(UiTheme::dark()).is_ok());
        assert!(UiTheme::dark().with_scale(0.0).is_err());
    }

    #[test]
    fn typed_errors_display() {
        let error = UiError::LimitExceeded {
            kind: UiLimitKind::Batches,
            requested: 3,
            limit: 2,
        };
        let limit_message = error.to_string();
        assert!(limit_message.contains("Batches"));
        assert!(limit_message.contains("превышен лимит"));

        let underflow = UiError::IdStackUnderflow.to_string();
        assert!(underflow.contains("стека идентификаторов"));
        assert!(underflow
            .chars()
            .any(|ch| ('\u{0410}'..='\u{044f}').contains(&ch) || ch == 'ё' || ch == 'Ё'));

        assert!(UiError::UnknownLayer(LayerId::new(7))
            .to_string()
            .contains("слой UI"));
    }

    #[test]
    fn json_round_trip_preserves_theme_tokens() {
        let theme = UiTheme::dark();
        let value = theme.to_json().unwrap();
        let colors = value.get("colors").unwrap();
        assert_eq!(
            colors.get("accent").and_then(JsonValue::as_str),
            Some(theme.colors.accent.to_hex().as_str())
        );
        let spacing = value.get("spacing").unwrap();
        assert!(spacing
            .get("padding")
            .and_then(|padding| padding.get("left"))
            .is_some());
        let restored = UiTheme::from_json(&value).unwrap();
        assert_eq!(restored.colors.accent, theme.colors.accent);
        assert_eq!(restored.spacing.padding.left, theme.spacing.padding.left);
        assert_eq!(restored.radii.pill, theme.radii.pill);
        assert_eq!(restored.text.line_height, theme.text.line_height);
    }

    #[test]
    fn clip_stack_nests_intersects_and_limits_depth() {
        let mut list = UiDrawList::new();
        let outer = ClipRect::new(Rect::new(Vec2::new(0.0, 0.0), Vec2::new(100.0, 100.0)).unwrap())
            .unwrap();
        let inner = ClipRect::new(Rect::new(Vec2::new(20.0, 30.0), Vec2::new(80.0, 90.0)).unwrap())
            .unwrap();
        list.push_clip(outer).unwrap();
        list.push_clip(inner).unwrap();
        assert_eq!(
            list.current_clip().unwrap().rect().min,
            Vec2::new(20.0, 30.0)
        );
        assert_eq!(
            list.current_clip().unwrap().rect().max,
            Vec2::new(80.0, 90.0)
        );
        let popped = list.pop_clip().unwrap();
        assert_eq!(popped.rect().min, Vec2::new(20.0, 30.0));
        assert_eq!(list.current_clip().unwrap().rect().min, Vec2::new(0.0, 0.0));

        list.clear();
        for _ in 0..256 {
            list.push_clip(outer).unwrap();
        }
        let err = list.push_clip(outer).unwrap_err();
        assert!(
            matches!(err, UiError::InvalidGeometry { context } if context.contains("clip stack depth"))
        );
    }

    #[test]
    fn input_routing_is_deterministic_for_hover_capture_drag_scroll_and_focus() {
        let mut memory = UiMemory::new();
        let mut router = UiRouter::new();
        let a = UiId::named("a");
        let b = UiId::named("b");
        let scroll = UiId::named("scroll");
        let rect = Rect::new(Vec2::new(0.0, 0.0), Vec2::new(50.0, 50.0)).unwrap();
        let scroll_rect = Rect::new(Vec2::new(100.0, 0.0), Vec2::new(200.0, 100.0)).unwrap();

        let input = UiInput::new(Vec2::new(400.0, 300.0), 1.0).unwrap();
        router.begin_frame(&mut memory, &input).unwrap();
        router
            .register(
                &mut memory,
                a,
                rect,
                LayerId::CONTENT,
                WidgetFlags::HOVERABLE
                    | WidgetFlags::CLICKABLE
                    | WidgetFlags::FOCUSABLE
                    | WidgetFlags::DRAGGABLE,
            )
            .unwrap();
        router
            .register(
                &mut memory,
                b,
                Rect::new(Vec2::new(0.0, 0.0), Vec2::new(10.0, 10.0)).unwrap(),
                LayerId::PANEL,
                WidgetFlags::HOVERABLE | WidgetFlags::CLICKABLE | WidgetFlags::FOCUSABLE,
            )
            .unwrap();
        router
            .register(
                &mut memory,
                scroll,
                scroll_rect,
                LayerId::CONTENT,
                WidgetFlags::HOVERABLE | WidgetFlags::SCROLLABLE,
            )
            .unwrap();
        memory
            .set_scroll_extent(scroll, Vec2::new(0.0, 100.0))
            .unwrap();

        let mut input = UiInput::new(Vec2::new(400.0, 300.0), 1.0).unwrap();
        input
            .push_event(UiEvent::PointerMoved {
                pointer: PointerId::MOUSE,
                position: Vec2::new(5.0, 5.0),
            })
            .unwrap();
        let s = router.dispatch(&mut memory, &input).unwrap();
        assert_eq!(s.hovered, Some(b));

        let mut input = UiInput::new(Vec2::new(400.0, 300.0), 1.0).unwrap();
        input
            .push_event(UiEvent::PointerDown {
                pointer: PointerId::MOUSE,
                position: Vec2::new(5.0, 5.0),
                button: PointerButton::Primary,
                modifiers: Modifiers::empty(),
            })
            .unwrap();
        input
            .push_event(UiEvent::PointerMoved {
                pointer: PointerId::MOUSE,
                position: Vec2::new(30.0, 5.0),
            })
            .unwrap();
        input
            .push_event(UiEvent::PointerUp {
                pointer: PointerId::MOUSE,
                position: Vec2::new(30.0, 5.0),
                button: PointerButton::Primary,
                modifiers: Modifiers::empty(),
            })
            .unwrap();
        let s = router.dispatch(&mut memory, &input).unwrap();
        assert_eq!(s.focused, Some(b));
        assert_eq!(s.clicked, None); // moved outside b before release
        assert!(memory.drag().is_none());
        assert_eq!(memory.hovered(), Some(a));

        let mut input = UiInput::new(Vec2::new(400.0, 300.0), 1.0).unwrap();
        input
            .push_event(UiEvent::Wheel {
                pointer: PointerId::MOUSE,
                position: Vec2::new(150.0, 10.0),
                delta: Vec2::new(0.0, 20.0),
                modifiers: Modifiers::empty(),
            })
            .unwrap();
        let s = router.dispatch(&mut memory, &input).unwrap();
        assert_eq!(s.scrolled, Some(scroll));
        assert_eq!(memory.scroll_offset(scroll), Vec2::new(0.0, 20.0));
    }

    #[test]
    fn rejects_invalid_routing_inputs_and_enforces_widget_limit() {
        let mut input = UiInput::new(Vec2::new(100.0, 100.0), 1.0).unwrap();
        let err = input
            .push_event(UiEvent::PointerMoved {
                pointer: PointerId::MOUSE,
                position: Vec2::new(f32::NAN, 0.0),
            })
            .unwrap_err();
        assert!(matches!(err, UiError::NonFiniteValue { .. }));

        let mut memory = UiMemory::new();
        let mut router = UiRouter::new();
        let input = UiInput::new(Vec2::new(100.0, 100.0), 1.0).unwrap();
        router.begin_frame(&mut memory, &input).unwrap();
        let err = router
            .register(
                &mut memory,
                UiId::named("bad"),
                Rect {
                    min: Vec2::new(0.0, 0.0),
                    max: Vec2::new(-1.0, 1.0),
                },
                LayerId::CONTENT,
                WidgetFlags::HOVERABLE,
            )
            .unwrap_err();
        assert!(matches!(err, UiError::InvalidGeometry { .. }));

        let mut router = UiRouter::new();
        let mut memory = UiMemory::new();
        let input = UiInput::new(Vec2::new(100.0, 100.0), 1.0).unwrap();
        router.begin_frame(&mut memory, &input).unwrap();
        for i in 0..UiLimits::DEFAULT.max_widgets {
            let id = UiId::derive(UiId::ROOT, i as u64 + 1);
            router
                .register(
                    &mut memory,
                    id,
                    Rect::new(Vec2::new(0.0, 0.0), Vec2::new(1.0, 1.0)).unwrap(),
                    LayerId::CONTENT,
                    WidgetFlags::HOVERABLE,
                )
                .unwrap();
        }
        let err = router
            .register(
                &mut memory,
                UiId::named("overflow"),
                Rect::new(Vec2::new(0.0, 0.0), Vec2::new(1.0, 1.0)).unwrap(),
                LayerId::CONTENT,
                WidgetFlags::HOVERABLE,
            )
            .unwrap_err();
        assert!(matches!(
            err,
            UiError::LimitExceeded {
                kind: UiLimitKind::Widgets,
                ..
            }
        ));
    }

    #[test]
    fn routing_benchmark_smoke() {
        let mut memory = UiMemory::new();
        let mut router = UiRouter::new();
        let input = UiInput::new(Vec2::new(400.0, 300.0), 1.0).unwrap();
        router.begin_frame(&mut memory, &input).unwrap();
        for i in 0..256u64 {
            let id = UiId::derive(UiId::ROOT, i + 1);
            let x = (i % 16) as f32 * 20.0;
            let y = (i / 16) as f32 * 20.0;
            router
                .register(
                    &mut memory,
                    id,
                    Rect::new(Vec2::new(x, y), Vec2::new(x + 19.0, y + 19.0)).unwrap(),
                    LayerId::CONTENT,
                    WidgetFlags::HOVERABLE
                        | WidgetFlags::CLICKABLE
                        | WidgetFlags::FOCUSABLE
                        | WidgetFlags::SCROLLABLE,
                )
                .unwrap();
            memory.set_scroll_extent(id, Vec2::new(0.0, 10.0)).unwrap();
        }
        let mut input = UiInput::new(Vec2::new(400.0, 300.0), 1.0).unwrap();
        for i in 0..100u32 {
            let p = Vec2::new((i % 320) as f32, ((i * 3) % 160) as f32);
            input
                .push_event(UiEvent::PointerMoved {
                    pointer: PointerId::MOUSE,
                    position: p,
                })
                .unwrap();
            input
                .push_event(UiEvent::Wheel {
                    pointer: PointerId::MOUSE,
                    position: p,
                    delta: Vec2::new(0.0, 1.0),
                    modifiers: Modifiers::empty(),
                })
                .unwrap();
        }
        let summary = router.dispatch(&mut memory, &input).unwrap();
        assert_eq!(summary.events, 200);
    }
}
