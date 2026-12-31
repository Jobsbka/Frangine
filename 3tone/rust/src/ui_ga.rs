//! GA adapter for internal 2D UI geometry built on `PGA3D` and [`Motor`].
//!
//! The UI talks in logical pixels with the origin at the top-left corner of the
//! window/panel and the `y` axis pointing down. Internally every point is lifted
//! to the plane `z = 0` of `PGA3D` via [`crate::ga::Pga3d::point`], rigid transforms are
//! applied with a [`Motor`] sandwich, and only the logical-pixel boundary
//! (corners/quads/hit-test results) is exposed to `UiDrawList`/renderers.
//!
//! # Coordinate and rotation conventions
//!
//! - Points are `(x, y)` in logical pixels, lifted to `(x, y, 0)` in `PGA3D`.
//! - Rigid rotation is [`Motor::rotation`] around the `+Z` axis:
//!   `R = Motor::rotation([0, 0, 1], angle)` is right-handed, so a positive
//!   `+PI/2` rotation maps `(1, 0)` to `(0, 1)` and `(0, 1)` to `(-1, 0)`.
//!   Because UI `y` grows downward, a positive angle looks clockwise on screen.
//! - Translation is [`Motor::translation`]`(tx, ty, 0)` composed after the
//!   rotation: `T * R`.
//! - Any finite rotation angle is accepted by the constructors; the value is
//!   not clamped or wrapped on construction. Derived transforms produced by
//!   [`GaUiTransform::compose`] and [`GaUiTransform::inverse`] use the principal
//!   value in `-PI..=PI` from `atan2`.
//!
//! # `T * R * S` model and dilation
//!
//! [`GaUiTransform`] represents the affine map
//!
//! ```text
//! p' = T + R(rotation) * S(scale, p)
//! ```
//!
//! where `S(scale, p) = (p.x * scale.x, p.y * scale.y)` is an axis-aligned
//! dilation. A [`Motor`] is rigid and cannot express non-uniform scaling, so
//! the dilation is applied as a documented linear GA operator on the point
//! coordinates *before* the rigid `Motor` (`T * R`). The order is therefore
//! `T * R * S`: axial scale first, then rotation around the origin, then
//! translation. `apply_vector` applies `S` then `R` without `T`.
//!
//! `scale` components must be finite and within `1e-4..=1e4`; this keeps the
//! inverse and derived transforms well conditioned. All other numeric inputs
//! must be finite.
//!
//! # Closure of `compose` and `inverse`
//!
//! The family `T * R * S` is not closed under arbitrary composition or
//! inversion when a non-uniform scale is mixed with a non-axis-aligned
//! rotation: the linear part of the result may have non-orthogonal columns and
//! cannot be written as `R * S` with positive diagonal `S`.
//! [`GaUiTransform::compose`] performs the scalar composition and detects this
//! case, returning [`UiGaError::InvalidTransform`] when the result is not
//! representable. Likewise [`GaUiTransform::inverse`] returns a transform only
//! when the inverse is representable; the exact inverse action on a point is
//! always available through [`GaUiTransform::inverse_apply_point`], which
//! undoes translation/rotation with a [`Motor`] and then divides by `scale`.
//!
//! # Rectangles and clipping
//!
//! [`GaUiRect`] is an axis-aligned local rectangle with positive `width` and
//! `height`. [`GaUiRect::corners`] returns `TL`, `TR`, `BR`, `BL` in that
//! order using the UI `y`-down convention. [`GaUiRect::contains_local`] is
//! inclusive on all four edges. [`GaUiRect::intersect`] returns a rectangle
//! only for a strictly positive-area overlap; touching edges return `None`
//! because zero-sized rectangles are not valid.
//!
//! [`GaUiClip::contains_point`] inverse-transforms a world point into the clip's
//! local space and tests it against `rect`. The boundary is inclusive; a small
//! tolerance of `1e-4` logical pixels is applied on the local bounds to absorb
//! `f32` inverse-transform round-off. [`GaUiClip::intersect_with`] is
//! intentionally simple: it intersects the conservative world-space
//! axis-aligned bounding boxes of the two clip rectangles. It is not a general
//! polygon clip.
//!
//! # Errors, overflow, and determinism
//!
//! Non-finite inputs (`NaN`, infinities) return [`UiGaError::NonFinite`].
//! Results that do not fit in `f32` return [`UiGaError::NumericOverflow`];
//! `GaError::NonFinite` from GA operations is mapped to the same variant and
//! other GA errors are preserved in [`UiGaError::Ga`]. All operations are
//! deterministic, perform no heap allocation, and use no global state.

use crate::ga::{GaError, Motor};
use std::fmt;

/// Minimum permitted absolute value of a transform scale component.
pub const MIN_SCALE: f32 = 1e-4;

/// Maximum permitted absolute value of a transform scale component.
pub const MAX_SCALE: f32 = 1e4;

/// Tolerance in logical pixels applied to local clip bounds to absorb `f32`
/// round-off from the inverse rotation/translation.
const CLIP_TOLERANCE: f32 = 1e-4;

/// Relative tolerance for checking that linear-part columns are orthogonal.
const ORTHOGONALITY_TOLERANCE: f64 = 1e-5;

/// Typed errors returned by the UI GA adapter.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum UiGaError {
    /// An input or intermediate value is `NaN` or infinite.
    NonFinite,
    /// A rectangle has non-positive width or height.
    InvalidSize,
    /// A scale component is non-positive or outside [`MIN_SCALE`]`..=`[`MAX_SCALE`].
    InvalidScale,
    /// A composed or inverted transform is not representable as `T * R * S`.
    InvalidTransform,
    /// A numeric result does not fit in `f32`.
    NumericOverflow,
    /// Underlying Geometric Algebra error.
    Ga(GaError),
}

impl fmt::Display for UiGaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite => f.write_str("UI GA value must be finite"),
            Self::InvalidSize => f.write_str("UI rectangle width and height must be positive"),
            Self::InvalidScale => {
                write!(f, "UI transform scale must be in {MIN_SCALE}..={MAX_SCALE}")
            }
            Self::InvalidTransform => f.write_str("UI transform is not representable as T * R * S"),
            Self::NumericOverflow => f.write_str("numeric overflow in UI GA geometry"),
            Self::Ga(source) => write!(f, "geometric algebra error: {source}"),
        }
    }
}

impl std::error::Error for UiGaError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Ga(source) => Some(source),
            _ => None,
        }
    }
}

impl From<GaError> for UiGaError {
    fn from(error: GaError) -> Self {
        Self::Ga(error)
    }
}

/// Map a GA error from an internal operation: non-finite results are overflow,
/// other errors are preserved as the source.
fn map_ga_error(error: GaError) -> UiGaError {
    match error {
        GaError::NonFinite => UiGaError::NumericOverflow,
        other => UiGaError::Ga(other),
    }
}

/// Convert an `f64` intermediate into `f32`, rejecting non-finite values and
/// values outside the finite `f32` range.
fn checked_f32(value: f64) -> Result<f32, UiGaError> {
    if !value.is_finite() || value.abs() > f64::from(f32::MAX) {
        return Err(UiGaError::NumericOverflow);
    }
    Ok(value as f32)
}

/// Validate that every component of a point is finite.
fn validate_point(point: GaUiPoint) -> Result<(), UiGaError> {
    if !point.x.is_finite() || !point.y.is_finite() {
        return Err(UiGaError::NonFinite);
    }
    Ok(())
}

/// Validate that every component of a 2D vector is finite.
fn validate_vector(vector: [f32; 2]) -> Result<(), UiGaError> {
    if !vector[0].is_finite() || !vector[1].is_finite() {
        return Err(UiGaError::NonFinite);
    }
    Ok(())
}

/// Validate scale components: finite first, then positive and within limits.
fn validate_scale(scale: [f32; 2]) -> Result<(), UiGaError> {
    if !scale[0].is_finite() || !scale[1].is_finite() {
        return Err(UiGaError::NonFinite);
    }
    for component in scale {
        if !(MIN_SCALE..=MAX_SCALE).contains(&component) {
            return Err(UiGaError::InvalidScale);
        }
    }
    Ok(())
}

/// A 2D point in logical UI pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaUiPoint {
    /// Horizontal coordinate in logical pixels.
    pub x: f32,
    /// Vertical coordinate in logical pixels (`y` grows downward).
    pub y: f32,
}

impl GaUiPoint {
    /// Create a validated finite point.
    pub fn new(x: f32, y: f32) -> Result<Self, UiGaError> {
        let point = Self { x, y };
        validate_point(point)?;
        Ok(point)
    }

    /// Return `[x, y]`.
    #[must_use]
    pub const fn to_array(self) -> [f32; 2] {
        [self.x, self.y]
    }

    /// Apply a transform to this point (same as [`GaUiTransform::apply_point`]).
    pub fn apply_transform(&self, transform: &GaUiTransform) -> Result<Self, UiGaError> {
        transform.apply_point(*self)
    }
}

/// An axis-aligned rectangle in local logical UI pixels.
///
/// `width` and `height` are strictly positive. Prefer [`Self::new`] to
/// validate struct literals.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaUiRect {
    /// Left edge `x` coordinate.
    pub x: f32,
    /// Top edge `y` coordinate.
    pub y: f32,
    /// Positive width.
    pub width: f32,
    /// Positive height.
    pub height: f32,
}

impl GaUiRect {
    /// Create a validated rectangle with finite coordinates and positive size.
    ///
    /// `width`/`height` that are `NaN` or infinite return
    /// [`UiGaError::NonFinite`]; zero or negative sizes return
    /// [`UiGaError::InvalidSize`]; a right/bottom edge that overflows `f32`
    /// returns [`UiGaError::NumericOverflow`].
    pub fn new(x: f32, y: f32, width: f32, height: f32) -> Result<Self, UiGaError> {
        let rect = Self {
            x,
            y,
            width,
            height,
        };
        rect.validate()?;
        Ok(rect)
    }

    /// Validate the rectangle invariants.
    fn validate(&self) -> Result<(), UiGaError> {
        if !self.x.is_finite()
            || !self.y.is_finite()
            || !self.width.is_finite()
            || !self.height.is_finite()
        {
            return Err(UiGaError::NonFinite);
        }
        if self.width <= 0.0 || self.height <= 0.0 {
            return Err(UiGaError::InvalidSize);
        }
        let max = f64::from(f32::MAX);
        if f64::from(self.width) > max - f64::from(self.x)
            || f64::from(self.height) > max - f64::from(self.y)
        {
            return Err(UiGaError::NumericOverflow);
        }
        Ok(())
    }

    /// Whether the rectangle fields and finite bounds are valid.
    fn has_valid_geometry(&self) -> bool {
        self.validate().is_ok()
    }

    /// Left edge in `f64`.
    fn left_f64(&self) -> f64 {
        f64::from(self.x)
    }

    /// Right edge in `f64`.
    fn right_f64(&self) -> f64 {
        f64::from(self.x) + f64::from(self.width)
    }

    /// Top edge in `f64`.
    fn top_f64(&self) -> f64 {
        f64::from(self.y)
    }

    /// Bottom edge in `f64`.
    fn bottom_f64(&self) -> f64 {
        f64::from(self.y) + f64::from(self.height)
    }

    /// Inclusive local containment test with an optional tolerance expansion.
    ///
    /// Non-finite points and invalid rectangles return `false`. A zero
    /// tolerance gives the exact inclusive boundary test.
    fn contains_with_tolerance(&self, point: GaUiPoint, tolerance: f32) -> bool {
        if !self.has_valid_geometry()
            || !point.x.is_finite()
            || !point.y.is_finite()
            || !tolerance.is_finite()
            || tolerance < 0.0
        {
            return false;
        }
        let tolerance = f64::from(tolerance);
        let px = f64::from(point.x);
        let py = f64::from(point.y);
        px >= self.left_f64() - tolerance
            && px <= self.right_f64() + tolerance
            && py >= self.top_f64() - tolerance
            && py <= self.bottom_f64() + tolerance
    }

    /// Whether `point` lies inside or on the boundary of this local rectangle.
    ///
    /// The test is inclusive on all four edges. A non-finite point or an
    /// invalid rectangle returns `false`.
    #[must_use]
    pub fn contains_local(&self, point: GaUiPoint) -> bool {
        self.contains_with_tolerance(point, 0.0)
    }

    /// Return the corners in `TL`, `TR`, `BR`, `BL` order.
    ///
    /// Coordinates are computed in `f64` and rounded back to `f32`; for a
    /// rectangle built with [`Self::new`] all corners are finite.
    #[must_use]
    pub fn corners(&self) -> [GaUiPoint; 4] {
        let left = self.left_f64() as f32;
        let right = self.right_f64() as f32;
        let top = self.top_f64() as f32;
        let bottom = self.bottom_f64() as f32;
        [
            GaUiPoint { x: left, y: top },
            GaUiPoint { x: right, y: top },
            GaUiPoint {
                x: right,
                y: bottom,
            },
            GaUiPoint { x: left, y: bottom },
        ]
    }

    /// Axis-aligned intersection with `other`.
    ///
    /// Returns `Some` only for a strictly positive-area overlap. Touching edges
    /// (zero width or height) and disjoint rectangles return `None`; invalid
    /// operands also return `None`.
    #[must_use]
    pub fn intersect(&self, other: &Self) -> Option<Self> {
        if !self.has_valid_geometry() || !other.has_valid_geometry() {
            return None;
        }
        let left = self.left_f64().max(other.left_f64());
        let right = self.right_f64().min(other.right_f64());
        let top = self.top_f64().max(other.top_f64());
        let bottom = self.bottom_f64().min(other.bottom_f64());
        if right <= left || bottom <= top {
            return None;
        }
        let width = right - left;
        let height = bottom - top;
        let x = checked_f32(left).ok()?;
        let y = checked_f32(top).ok()?;
        let width = checked_f32(width).ok()?;
        let height = checked_f32(height).ok()?;
        Self::new(x, y, width, height).ok()
    }
}

/// A validated affine UI transform of the form `T * R * S`.
///
/// `p' = translation + R(rotation) * S(scale, p)` in logical pixels. See the
/// module documentation for rotation sign, dilation semantics, and closure
/// limits of [`Self::compose`]/[`Self::inverse`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaUiTransform {
    translation: [f32; 2],
    rotation: f32,
    scale: [f32; 2],
}

impl GaUiTransform {
    /// Create a transform from translation, rotation in radians around `+Z`,
    /// and positive axial scale.
    ///
    /// Non-finite translation, rotation, or scale returns
    /// [`UiGaError::NonFinite`]. Scale outside
    /// [`MIN_SCALE`]`..=`[`MAX_SCALE`] or non-positive returns
    /// [`UiGaError::InvalidScale`].
    pub fn new(translation: [f32; 2], rotation: f32, scale: [f32; 2]) -> Result<Self, UiGaError> {
        validate_vector(translation)?;
        if !rotation.is_finite() {
            return Err(UiGaError::NonFinite);
        }
        validate_scale(scale)?;
        Ok(Self {
            translation,
            rotation,
            scale,
        })
    }

    /// Identity transform: zero translation, zero rotation, unit scale.
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            translation: [0.0, 0.0],
            rotation: 0.0,
            scale: [1.0, 1.0],
        }
    }

    /// Pure translation by `(tx, ty)` logical pixels.
    pub fn translation(tx: f32, ty: f32) -> Result<Self, UiGaError> {
        Self::new([tx, ty], 0.0, [1.0, 1.0])
    }

    /// Pure rotation by `angle` radians around `+Z` through the origin.
    ///
    /// A positive `PI/2` maps `(1, 0)` to `(0, 1)`.
    pub fn rotation(angle: f32) -> Result<Self, UiGaError> {
        Self::new([0.0, 0.0], angle, [1.0, 1.0])
    }

    /// Pure positive axial scale by `(sx, sy)`.
    pub fn scale(sx: f32, sy: f32) -> Result<Self, UiGaError> {
        Self::new([0.0, 0.0], 0.0, [sx, sy])
    }

    /// Translation component `[tx, ty]`.
    #[must_use]
    pub const fn translation_xy(&self) -> [f32; 2] {
        self.translation
    }

    /// Rotation angle in radians (unwrapped as supplied or derived).
    #[must_use]
    pub const fn rotation_angle(&self) -> f32 {
        self.rotation
    }

    /// Axial scale component `[sx, sy]`.
    #[must_use]
    pub const fn scale_xy(&self) -> [f32; 2] {
        self.scale
    }

    /// Build the rigid `T * R` motor used for point/vector action.
    fn rigid_motor(&self) -> Result<Motor, UiGaError> {
        let rotation = Motor::rotation([0.0, 0.0, 1.0], self.rotation).map_err(map_ga_error)?;
        let translation = Motor::translation(self.translation[0], self.translation[1], 0.0)
            .map_err(map_ga_error)?;
        translation.compose(&rotation).map_err(map_ga_error)
    }

    /// Apply the transform to a point: axial dilation, then `Motor` `T * R`.
    ///
    /// The dilation `S(scale, p)` is applied as a linear GA operator before the
    /// rigid motor because a [`Motor`] cannot encode non-uniform scaling. The
    /// result is checked to be finite and representable in `f32`.
    pub fn apply_point(&self, point: GaUiPoint) -> Result<GaUiPoint, UiGaError> {
        validate_point(point)?;
        let scaled_x = checked_f32(f64::from(point.x) * f64::from(self.scale[0]))?;
        let scaled_y = checked_f32(f64::from(point.y) * f64::from(self.scale[1]))?;
        let motor = self.rigid_motor()?;
        let result = motor
            .apply_point([scaled_x, scaled_y, 0.0])
            .map_err(map_ga_error)?;
        if !result[0].is_finite() || !result[1].is_finite() {
            return Err(UiGaError::NumericOverflow);
        }
        Ok(GaUiPoint {
            x: result[0],
            y: result[1],
        })
    }

    /// Apply the inverse transform to a world point.
    ///
    /// Undoes translation and rotation with a [`Motor`] sandwich and then
    /// divides by `scale` component-wise. Unlike [`Self::inverse`], this works
    /// for every valid `T * R * S` transform, including non-uniform scale
    /// combined with a non-axis-aligned rotation.
    pub fn inverse_apply_point(&self, world_point: GaUiPoint) -> Result<GaUiPoint, UiGaError> {
        validate_point(world_point)?;
        let inverse_rotation =
            Motor::rotation([0.0, 0.0, 1.0], -self.rotation).map_err(map_ga_error)?;
        let inverse_translation =
            Motor::translation(-self.translation[0], -self.translation[1], 0.0)
                .map_err(map_ga_error)?;
        // `rotation_inverse * translation_inverse` applies `p - T` first, then
        // rotates by `-angle`: `R^-1 * T^-1`.
        let undo_rigid = inverse_rotation
            .compose(&inverse_translation)
            .map_err(map_ga_error)?;
        let rotated = undo_rigid
            .apply_point([world_point.x, world_point.y, 0.0])
            .map_err(map_ga_error)?;
        let local_x = checked_f32(f64::from(rotated[0]) / f64::from(self.scale[0]))?;
        let local_y = checked_f32(f64::from(rotated[1]) / f64::from(self.scale[1]))?;
        Ok(GaUiPoint {
            x: local_x,
            y: local_y,
        })
    }

    /// Apply the linear part (dilation then rotation, no translation) to a
    /// direction vector.
    ///
    /// Rotation is performed by [`Motor::transform_direction`], so translation
    /// never affects the result. Inputs and the result must be finite.
    pub fn apply_vector(&self, v: [f32; 2]) -> Result<[f32; 2], UiGaError> {
        validate_vector(v)?;
        let scaled_x = checked_f32(f64::from(v[0]) * f64::from(self.scale[0]))?;
        let scaled_y = checked_f32(f64::from(v[1]) * f64::from(self.scale[1]))?;
        let rotation = Motor::rotation([0.0, 0.0, 1.0], self.rotation).map_err(map_ga_error)?;
        let result = rotation
            .transform_direction([scaled_x, scaled_y, 0.0])
            .map_err(map_ga_error)?;
        if !result[0].is_finite() || !result[1].is_finite() {
            return Err(UiGaError::NumericOverflow);
        }
        Ok([result[0], result[1]])
    }

    /// Transform the four corners of `rect` into `TL`, `TR`, `BR`, `BL` order.
    pub fn apply_rect_corners(&self, rect: &GaUiRect) -> Result<[GaUiPoint; 4], UiGaError> {
        rect.validate()?;
        let corners = rect.corners();
        let mut out = [
            GaUiPoint { x: 0.0, y: 0.0 },
            GaUiPoint { x: 0.0, y: 0.0 },
            GaUiPoint { x: 0.0, y: 0.0 },
            GaUiPoint { x: 0.0, y: 0.0 },
        ];
        let mut index = 0;
        while index < 4 {
            out[index] = self.apply_point(corners[index])?;
            index += 1;
        }
        Ok(out)
    }

    /// Compose transforms: returns `self` after `rhs`, so
    /// `a.compose(b).apply_point(p) == a.apply_point(b.apply_point(p))` for
    /// every representable result.
    ///
    /// The scalar linear parts `R_a * S_a * R_b * S_b` are combined in `f64`
    /// and decomposed back into `R * S` when the resulting columns are
    /// orthogonal with positive determinant. If `id` is not representable as
    /// `T * R * S` (for example non-uniform scale composed with an arbitrary
    /// rotation), [`UiGaError::InvalidTransform`] is returned. A scale outside
    /// [`MIN_SCALE`]`..=`[`MAX_SCALE`] returns [`UiGaError::InvalidScale`];
    /// non-finite translation results return [`UiGaError::NumericOverflow`].
    pub fn compose(&self, rhs: &Self) -> Result<Self, UiGaError> {
        let linear_self = linear_2x2(self.rotation, self.scale);
        let linear_rhs = linear_2x2(rhs.rotation, rhs.scale);
        let linear = mul_2x2(linear_self, linear_rhs);
        let tx = f64::from(self.translation[0])
            + linear_self[0][0] * f64::from(rhs.translation[0])
            + linear_self[0][1] * f64::from(rhs.translation[1]);
        let ty = f64::from(self.translation[1])
            + linear_self[1][0] * f64::from(rhs.translation[0])
            + linear_self[1][1] * f64::from(rhs.translation[1]);
        decompose_affine(linear, [tx, ty])
    }

    /// Return the inverse transform when it is representable as `T * R * S`.
    ///
    /// For identity, translations, rotations, uniform scales, pure non-uniform
    /// scales, and axis-aligned (multiple of 90 degrees) rotations mixed with
    /// non-uniform scale the inverse is representable and satisfies
    /// `inverse.apply_point(apply_point(p)) ~= p`. For a general non-uniform
    /// scale combined with a non-axis-aligned rotation the inverse linear part
    /// has non-orthogonal columns and [`UiGaError::InvalidTransform`] is
    /// returned; use [`Self::inverse_apply_point`] there instead.
    pub fn inverse(&self) -> Result<Self, UiGaError> {
        let (sin, cos) = (f64::from(self.rotation)).sin_cos();
        let sx = f64::from(self.scale[0]);
        let sy = f64::from(self.scale[1]);
        // A = R * S, so A^-1 = S^-1 * R^-1.
        let inverse_linear = [[cos / sx, sin / sx], [-sin / sy, cos / sy]];
        let origin = self.inverse_apply_point(GaUiPoint { x: 0.0, y: 0.0 })?;
        decompose_affine(inverse_linear, [f64::from(origin.x), f64::from(origin.y)])
    }
}

/// Linear matrix `R(rotation) * S(scale)` in `f64`, row-major `[[m00, m01], [m10, m11]]`.
fn linear_2x2(rotation: f32, scale: [f32; 2]) -> [[f64; 2]; 2] {
    let (sin, cos) = f64::from(rotation).sin_cos();
    let sx = f64::from(scale[0]);
    let sy = f64::from(scale[1]);
    [[cos * sx, -sin * sy], [sin * sx, cos * sy]]
}

/// Multiply two 2x2 row-major matrices.
fn mul_2x2(a: [[f64; 2]; 2], b: [[f64; 2]; 2]) -> [[f64; 2]; 2] {
    [
        [
            a[0][0] * b[0][0] + a[0][1] * b[1][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1],
        ],
        [
            a[1][0] * b[0][0] + a[1][1] * b[1][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1],
        ],
    ]
}

/// Decompose an affine matrix into `T * R * S`, rejecting non-representable
/// linear parts and out-of-range components.
fn decompose_affine(
    linear: [[f64; 2]; 2],
    translation: [f64; 2],
) -> Result<GaUiTransform, UiGaError> {
    let c0 = [linear[0][0], linear[1][0]];
    let c1 = [linear[0][1], linear[1][1]];
    let n0 = c0[0].hypot(c0[1]);
    let n1 = c1[0].hypot(c1[1]);
    if !n0.is_finite() || !n1.is_finite() {
        return Err(UiGaError::NumericOverflow);
    }
    if n0 <= 0.0 || n1 <= 0.0 {
        return Err(UiGaError::InvalidTransform);
    }
    let dot = c0[0] * c1[0] + c0[1] * c1[1];
    let det = c0[0] * c1[1] - c0[1] * c1[0];
    if !dot.is_finite() || !det.is_finite() {
        return Err(UiGaError::NumericOverflow);
    }
    if dot.abs() > ORTHOGONALITY_TOLERANCE * n0 * n1 || det <= 0.0 {
        return Err(UiGaError::InvalidTransform);
    }
    let sx = checked_f32(n0)?;
    let sy = checked_f32(n1)?;
    let tx = checked_f32(translation[0])?;
    let ty = checked_f32(translation[1])?;
    let angle = checked_f32(c0[1].atan2(c0[0]))?;
    GaUiTransform::new([tx, ty], angle, [sx, sy])
}

/// A clipping rectangle with an associated local-to-world transform.
///
/// The clip contains points of `rect` (in local coordinates) mapped to world
/// space by `transform`. Point containment uses the inverse transform and an
/// inclusive boundary with `CLIP_TOLERANCE`; see [`Self::contains_point`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaUiClip {
    rect: GaUiRect,
    transform: GaUiTransform,
}

impl GaUiClip {
    /// Create a validated clip from a local rectangle and a transform.
    ///
    /// The rectangle is validated (finite bounds, positive size); the
    /// transform is already validated by construction.
    pub fn new(rect: GaUiRect, transform: GaUiTransform) -> Result<Self, UiGaError> {
        rect.validate()?;
        Ok(Self { rect, transform })
    }

    /// Local clip rectangle.
    #[must_use]
    pub fn rect(&self) -> &GaUiRect {
        &self.rect
    }

    /// Local-to-world transform of the clip.
    #[must_use]
    pub fn transform(&self) -> &GaUiTransform {
        &self.transform
    }

    /// Whether `world_point` lies inside or on the boundary of the clip.
    ///
    /// The point is mapped to local coordinates with
    /// [`GaUiTransform::inverse_apply_point`] and tested against `rect`. The
    /// boundary is inclusive; a tolerance of `1e-4` logical pixels is applied
    /// to the local bounds to absorb `f32` inverse-transform round-off.
    pub fn contains_point(&self, world_point: GaUiPoint) -> Result<bool, UiGaError> {
        let local = self.transform.inverse_apply_point(world_point)?;
        Ok(self.rect.contains_with_tolerance(local, CLIP_TOLERANCE))
    }

    /// Conservative world-space axis-aligned bounding box of this clip.
    fn world_aabb(&self) -> Result<GaUiRect, UiGaError> {
        let corners = self.transform.apply_rect_corners(&self.rect)?;
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut index = 0;
        while index < 4 {
            let x = f64::from(corners[index].x);
            let y = f64::from(corners[index].y);
            if x < min_x {
                min_x = x;
            }
            if x > max_x {
                max_x = x;
            }
            if y < min_y {
                min_y = y;
            }
            if y > max_y {
                max_y = y;
            }
            index += 1;
        }
        let x = checked_f32(min_x)?;
        let y = checked_f32(min_y)?;
        let width = checked_f32(max_x - min_x)?;
        let height = checked_f32(max_y - min_y)?;
        GaUiRect::new(x, y, width, height)
    }

    /// Intersect the conservative world-space AABBs of two clips.
    ///
    /// This returns the axis-aligned intersection of the bounding boxes of the
    /// transformed clip rectangles; it is not an exact polygon clip of rotated
    /// rectangles. Touching edges and disjoint bounding boxes return `None`.
    pub fn intersect_with(&self, other: &Self) -> Result<Option<GaUiRect>, UiGaError> {
        let first = self.world_aabb()?;
        let second = other.world_aabb()?;
        Ok(first.intersect(&second))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};

    const TOL: f32 = 1e-4;

    fn assert_close(actual: f32, expected: f32, tolerance: f32) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected}, got {actual} (tolerance {tolerance})"
        );
    }

    fn assert_point_close(actual: GaUiPoint, expected: GaUiPoint, tolerance: f32) {
        assert_close(actual.x, expected.x, tolerance);
        assert_close(actual.y, expected.y, tolerance);
    }

    fn point(x: f32, y: f32) -> GaUiPoint {
        GaUiPoint::new(x, y).expect("valid test point")
    }

    fn rect(x: f32, y: f32, width: f32, height: f32) -> GaUiRect {
        GaUiRect::new(x, y, width, height).expect("valid test rect")
    }

    #[test]
    fn point_basics_and_identity() {
        let p = point(1.5, -2.25);
        assert_eq!(p.to_array(), [1.5, -2.25]);
        assert_eq!(GaUiPoint::new(f32::NAN, 0.0), Err(UiGaError::NonFinite));
        assert_eq!(
            GaUiPoint::new(0.0, f32::INFINITY),
            Err(UiGaError::NonFinite)
        );

        let identity = GaUiTransform::identity();
        assert_eq!(identity.translation_xy(), [0.0, 0.0]);
        assert_eq!(identity.rotation_angle(), 0.0);
        assert_eq!(identity.scale_xy(), [1.0, 1.0]);
        let moved = identity.apply_point(p).expect("apply identity");
        assert_point_close(moved, p, TOL);
        assert_point_close(p.apply_transform(&identity).expect("point apply"), p, TOL);
    }

    #[test]
    fn translation_and_rotation_conventions() {
        let translated = GaUiTransform::translation(2.0, 3.0).expect("translation");
        assert_point_close(
            translated.apply_point(point(1.0, 1.0)).expect("apply"),
            point(3.0, 4.0),
            TOL,
        );

        let rotate = GaUiTransform::rotation(FRAC_PI_2).expect("rotation");
        // Right-handed rotation about +Z: (1, 0) -> (0, 1).
        assert_point_close(
            rotate.apply_point(point(1.0, 0.0)).expect("apply"),
            point(0.0, 1.0),
            TOL,
        );
        assert_point_close(
            rotate.apply_point(point(0.0, 1.0)).expect("apply"),
            point(-1.0, 0.0),
            TOL,
        );
        let quarter_turn = GaUiTransform::rotation(PI).expect("rotation");
        assert_point_close(
            quarter_turn.apply_point(point(1.0, 2.0)).expect("apply"),
            point(-1.0, -2.0),
            TOL,
        );
    }

    #[test]
    fn scale_and_t_r_s_order() {
        let scaled = GaUiTransform::scale(2.0, 3.0).expect("scale");
        assert_point_close(
            scaled.apply_point(point(1.0, 1.0)).expect("apply"),
            point(2.0, 3.0),
            TOL,
        );

        // T(10, 20) * R(90 deg) * S(2, 3) applied to (1, 1):
        // S -> (2, 3), R90 -> (-3, 2), T -> (7, 22).
        let combined = GaUiTransform::new([10.0, 20.0], FRAC_PI_2, [2.0, 3.0]).expect("new");
        let expected = point(7.0, 22.0);
        assert_point_close(
            combined.apply_point(point(1.0, 1.0)).expect("apply"),
            expected,
            TOL,
        );

        // apply_vector skips translation: S(1,1)->(2,3), R90->(-3,2).
        assert_eq!(
            combined.apply_vector([1.0, 1.0]).expect("vector"),
            [-3.0, 2.0]
        );
        let translated = GaUiTransform::new([10.0, 20.0], 0.0, [2.0, 3.0]).expect("new");
        assert_eq!(
            translated.apply_vector([1.0, 1.0]).expect("vector"),
            [2.0, 3.0]
        );
    }

    #[test]
    fn apply_rect_corners_order() {
        let local = rect(0.0, 0.0, 2.0, 3.0);
        let identity = GaUiTransform::identity();
        let corners = identity.apply_rect_corners(&local).expect("corners");
        assert_point_close(corners[0], point(0.0, 0.0), TOL);
        assert_point_close(corners[1], point(2.0, 0.0), TOL);
        assert_point_close(corners[2], point(2.0, 3.0), TOL);
        assert_point_close(corners[3], point(0.0, 3.0), TOL);

        let translated = GaUiTransform::translation(5.0, 5.0).expect("translation");
        let corners = translated.apply_rect_corners(&local).expect("corners");
        assert_point_close(corners[0], point(5.0, 5.0), TOL);
        assert_point_close(corners[1], point(7.0, 5.0), TOL);
        assert_point_close(corners[2], point(7.0, 8.0), TOL);
        assert_point_close(corners[3], point(5.0, 8.0), TOL);

        let rotated = GaUiTransform::rotation(FRAC_PI_2).expect("rotation");
        let corners = rotated.apply_rect_corners(&local).expect("corners");
        assert_point_close(corners[0], point(0.0, 0.0), TOL);
        assert_point_close(corners[1], point(0.0, 2.0), TOL);
        assert_point_close(corners[2], point(-3.0, 2.0), TOL);
        assert_point_close(corners[3], point(-3.0, 0.0), TOL);
    }

    #[test]
    fn compose_matches_sequential_application() {
        let a = GaUiTransform::new([10.0, -4.0], FRAC_PI_2, [1.0, 1.0]).expect("a");
        let b = GaUiTransform::translation(1.0, 2.0).expect("b");
        let ab = a.compose(&b).expect("compose rigid");
        for (x, y) in [(0.0, 0.0), (1.0, 1.0), (-3.0, 5.5), (12.0, -7.0)] {
            let p = point(x, y);
            let sequential = a.apply_point(b.apply_point(p).expect("b")).expect("a");
            let composed = ab.apply_point(p).expect("ab");
            assert_point_close(composed, sequential, TOL);
        }

        // Uniform scale commutes with rotations, so composition stays T*R*S.
        let c = GaUiTransform::new([3.0, 4.0], 0.5, [2.0, 2.0]).expect("c");
        let d = GaUiTransform::new([-1.0, 2.0], 0.3, [0.5, 0.5]).expect("d");
        let cd = c.compose(&d).expect("compose uniform");
        for (x, y) in [(0.0, 0.0), (2.0, -1.0), (7.0, 3.0)] {
            let p = point(x, y);
            let sequential = c.apply_point(d.apply_point(p).expect("d")).expect("c");
            assert_point_close(cd.apply_point(p).expect("cd"), sequential, TOL);
        }

        // Pure axial scales with no rotation compose multiplicatively.
        let s1 = GaUiTransform::new([1.0, 2.0], 0.0, [2.0, 3.0]).expect("s1");
        let s2 = GaUiTransform::new([5.0, 6.0], 0.0, [4.0, 5.0]).expect("s2");
        let s12 = s1.compose(&s2).expect("compose scales");
        assert_eq!(s12.scale_xy(), [8.0, 15.0]);
        assert_eq!(s12.translation_xy(), [11.0, 20.0]);
        assert_point_close(
            s12.apply_point(point(1.0, 1.0)).expect("apply"),
            point(19.0, 35.0),
            TOL,
        );

        // Rotation over axial scale is representable.
        let rot = GaUiTransform::rotation(0.6).expect("rot");
        let scaled = GaUiTransform::scale(2.0, 3.0).expect("scaled");
        let composed = rot.compose(&scaled).expect("rot after scale");
        let expected = rot
            .apply_point(scaled.apply_point(point(1.5, -0.5)).expect("b"))
            .expect("a");
        assert_point_close(
            composed.apply_point(point(1.5, -0.5)).expect("ab"),
            expected,
            TOL,
        );
    }

    #[test]
    fn compose_rejects_non_representable_and_invalid() {
        let scaled = GaUiTransform::scale(2.0, 3.0).expect("scale");
        let rotated = GaUiTransform::rotation(0.7).expect("rotation");
        // R * S (scale first, then rotation) is the canonical form and works;
        // S * R with non-uniform S and arbitrary R has non-orthogonal columns.
        assert!(rotated.compose(&scaled).is_ok());
        assert_eq!(scaled.compose(&rotated), Err(UiGaError::InvalidTransform));

        let huge = GaUiTransform::scale(MAX_SCALE, 1.0).expect("huge");
        assert_eq!(huge.compose(&huge), Err(UiGaError::InvalidScale));

        let big_t = GaUiTransform::new([f32::MAX, 0.0], 0.0, [1.0, 1.0]).expect("big");
        let shift = GaUiTransform::translation(f32::MAX, 0.0).expect("shift");
        assert_eq!(big_t.compose(&shift), Err(UiGaError::NumericOverflow));
    }

    #[test]
    fn inverse_round_trip_representable() {
        let cases = [
            GaUiTransform::identity(),
            GaUiTransform::translation(3.0, -4.0).expect("translation"),
            GaUiTransform::rotation(0.7).expect("rotation"),
            GaUiTransform::scale(2.0, 3.0).expect("scale"),
            GaUiTransform::new([1.0, 2.0], 0.4, [1.5, 1.5]).expect("uniform"),
            GaUiTransform::new([2.0, 3.0], FRAC_PI_2, [2.0, 3.0]).expect("quarter"),
            GaUiTransform::new([-5.0, 7.0], PI, [0.25, 4.0]).expect("half turn"),
        ];
        for transform in cases {
            let inverse = transform.inverse().expect("representable inverse");
            for (x, y) in [(0.0, 0.0), (1.0, 1.0), (-2.5, 3.25), (10.0, -7.0)] {
                let p = point(x, y);
                let forward = transform.apply_point(p).expect("forward");
                let back = inverse.apply_point(forward).expect("back");
                assert_point_close(back, p, TOL);
                let back2 = transform
                    .inverse_apply_point(forward)
                    .expect("inverse apply");
                assert_point_close(back2, p, TOL);
            }
        }
    }

    #[test]
    fn inverse_apply_point_handles_nonuniform_rotation() {
        let transform =
            GaUiTransform::new([1.0, 2.0], 0.3, [2.0, 3.0]).expect("nonuniform rotation");
        let p = point(1.25, -0.75);
        let forward = transform.apply_point(p).expect("forward");
        let back = transform
            .inverse_apply_point(forward)
            .expect("inverse apply point");
        assert_point_close(back, p, TOL);
        // The full inverse transform is not representable as T*R*S.
        assert_eq!(transform.inverse(), Err(UiGaError::InvalidTransform));
    }

    #[test]
    fn rect_validation_contains_corners_and_intersect() {
        assert_eq!(
            GaUiRect::new(f32::NAN, 0.0, 1.0, 1.0),
            Err(UiGaError::NonFinite)
        );
        assert_eq!(
            GaUiRect::new(0.0, 0.0, f32::INFINITY, 1.0),
            Err(UiGaError::NonFinite)
        );
        assert_eq!(
            GaUiRect::new(0.0, 0.0, 0.0, 1.0),
            Err(UiGaError::InvalidSize)
        );
        assert_eq!(
            GaUiRect::new(0.0, 0.0, 1.0, -2.0),
            Err(UiGaError::InvalidSize)
        );
        assert_eq!(
            GaUiRect::new(f32::MAX, 0.0, 10.0, 10.0),
            Err(UiGaError::NumericOverflow)
        );

        let r = rect(0.0, 0.0, 10.0, 10.0);
        assert!(r.contains_local(point(5.0, 5.0)));
        assert!(r.contains_local(point(0.0, 0.0)));
        assert!(r.contains_local(point(10.0, 10.0)));
        assert!(r.contains_local(point(10.0, 5.0)));
        assert!(!r.contains_local(point(-0.001, 5.0)));
        assert!(!r.contains_local(point(10.001, 5.0)));
        assert!(!r.contains_local(GaUiPoint {
            x: f32::NAN,
            y: 5.0,
        }));

        let corners = r.corners();
        assert_eq!(corners[0], point(0.0, 0.0));
        assert_eq!(corners[1], point(10.0, 0.0));
        assert_eq!(corners[2], point(10.0, 10.0));
        assert_eq!(corners[3], point(0.0, 10.0));

        let other = rect(5.0, 5.0, 10.0, 10.0);
        assert_eq!(r.intersect(&other), Some(rect(5.0, 5.0, 5.0, 5.0)));
        let inner = rect(2.0, 3.0, 4.0, 5.0);
        assert_eq!(r.intersect(&inner), Some(inner));
        assert_eq!(r.intersect(&rect(10.0, 0.0, 5.0, 5.0)), None);
        assert_eq!(r.intersect(&rect(11.0, 0.0, 5.0, 5.0)), None);
        assert_eq!(r.intersect(&rect(-5.0, -5.0, 5.0, 5.0)), None);
    }

    #[test]
    fn transform_validation_errors() {
        assert_eq!(
            GaUiTransform::translation(f32::NAN, 0.0),
            Err(UiGaError::NonFinite)
        );
        assert_eq!(
            GaUiTransform::translation(0.0, f32::INFINITY),
            Err(UiGaError::NonFinite)
        );
        assert_eq!(GaUiTransform::rotation(f32::NAN), Err(UiGaError::NonFinite));
        assert_eq!(
            GaUiTransform::rotation(f32::INFINITY),
            Err(UiGaError::NonFinite)
        );
        assert_eq!(
            GaUiTransform::scale(f32::NAN, 1.0),
            Err(UiGaError::NonFinite)
        );
        assert_eq!(
            GaUiTransform::scale(1.0, f32::INFINITY),
            Err(UiGaError::NonFinite)
        );
        assert_eq!(GaUiTransform::scale(0.0, 1.0), Err(UiGaError::InvalidScale));
        assert_eq!(
            GaUiTransform::scale(1.0, -1.0),
            Err(UiGaError::InvalidScale)
        );
        assert_eq!(
            GaUiTransform::scale(1e-5, 1.0),
            Err(UiGaError::InvalidScale)
        );
        assert_eq!(GaUiTransform::scale(1.0, 1e5), Err(UiGaError::InvalidScale));
        assert_eq!(
            GaUiTransform::new([0.0, f32::NAN], 0.0, [1.0, 1.0]),
            Err(UiGaError::NonFinite)
        );
        assert_eq!(
            GaUiTransform::new([0.0, 0.0], 0.0, [0.0, 1.0]),
            Err(UiGaError::InvalidScale)
        );
        // Boundary values are accepted.
        assert!(GaUiTransform::scale(MIN_SCALE, MAX_SCALE).is_ok());

        let identity = GaUiTransform::identity();
        assert_eq!(
            identity.apply_point(GaUiPoint {
                x: f32::NAN,
                y: 0.0,
            }),
            Err(UiGaError::NonFinite)
        );
        assert_eq!(
            identity.inverse_apply_point(GaUiPoint {
                x: 0.0,
                y: f32::INFINITY,
            }),
            Err(UiGaError::NonFinite)
        );
        assert_eq!(
            identity.apply_vector([f32::NAN, 0.0]),
            Err(UiGaError::NonFinite)
        );

        let big_scale = GaUiTransform::scale(MAX_SCALE, MAX_SCALE).expect("scale");
        assert_eq!(
            big_scale.apply_point(point(1e36, 0.0)),
            Err(UiGaError::NumericOverflow)
        );
        assert_eq!(
            big_scale.apply_vector([0.0, 1e36]),
            Err(UiGaError::NumericOverflow)
        );
        let huge_t = GaUiTransform::translation(f32::MAX, f32::MAX).expect("huge");
        assert_eq!(
            huge_t.apply_point(point(f32::MAX, f32::MAX)),
            Err(UiGaError::NumericOverflow)
        );
    }

    #[test]
    fn clip_contains_point_and_boundary() {
        let r = rect(0.0, 0.0, 10.0, 10.0);
        let identity = GaUiTransform::identity();

        let clip = GaUiClip::new(r, identity).expect("clip");
        assert_eq!(clip.rect(), &r);
        assert_eq!(clip.transform(), &identity);
        assert!(clip.contains_point(point(5.0, 5.0)).expect("inside"));
        assert!(!clip.contains_point(point(15.0, 5.0)).expect("outside"));
        assert!(clip.contains_point(point(0.0, 0.0)).expect("boundary TL"));
        assert!(clip.contains_point(point(10.0, 10.0)).expect("boundary BR"));
        assert!(!clip
            .contains_point(point(-0.01, 5.0))
            .expect("near outside"));

        let translated = GaUiTransform::translation(100.0, 50.0).expect("translation");
        let clip = GaUiClip::new(rect(0.0, 0.0, 10.0, 10.0), translated).expect("clip");
        assert!(clip.contains_point(point(105.0, 55.0)).expect("inside"));
        assert!(clip.contains_point(point(100.0, 50.0)).expect("boundary"));
        assert!(!clip.contains_point(point(95.0, 55.0)).expect("outside"));

        let scaled = GaUiTransform::new([10.0, 20.0], FRAC_PI_2, [2.0, 2.0]).expect("transform");
        let clip = GaUiClip::new(rect(0.0, 0.0, 5.0, 5.0), scaled).expect("clip");
        // local (2.5, 2.5) -> world (5, 25).
        assert!(clip.contains_point(point(5.0, 25.0)).expect("inside"));
        // local (0, 0) -> world (10, 20).
        assert!(clip.contains_point(point(10.0, 20.0)).expect("corner"));
        // local (6, 0) -> world (10, 32), outside local rect.
        assert!(!clip.contains_point(point(10.0, 32.0)).expect("outside"));

        assert_eq!(
            clip.contains_point(GaUiPoint {
                x: f32::NAN,
                y: 0.0,
            }),
            Err(UiGaError::NonFinite)
        );
    }

    #[test]
    fn clip_rotated_45_hit_test() {
        let rotated = GaUiTransform::rotation(FRAC_PI_4).expect("rotation");
        let clip = GaUiClip::new(rect(0.0, 0.0, 10.0, 10.0), rotated).expect("clip");
        // (6, 1) is inside the world AABB but outside the rotated rectangle.
        assert!(!clip.contains_point(point(6.0, 1.0)).expect("aabb only"));
        // (2, 5) maps to local ~ (4.95, 2.12): inside.
        assert!(clip.contains_point(point(2.0, 5.0)).expect("inside"));
        // (5, 5) maps to local ~ (7.07, 0): on the boundary edge, inclusive.
        assert!(clip.contains_point(point(5.0, 5.0)).expect("boundary"));
        assert!(!clip.contains_point(point(20.0, 20.0)).expect("outside"));
        // Forward-transformed corner must be accepted inclusively despite
        // f32 round-off from the inverse transform.
        let corner = rotated.apply_point(point(0.0, 0.0)).expect("corner");
        assert!(clip.contains_point(corner).expect("corner"));
        let other_corner = rotated.apply_point(point(10.0, 10.0)).expect("corner");
        assert!(clip.contains_point(other_corner).expect("corner"));
    }

    #[test]
    fn clip_validation_and_intersection() {
        let invalid_rect = GaUiRect {
            x: 0.0,
            y: 0.0,
            width: 0.0,
            height: 10.0,
        };
        assert_eq!(
            GaUiClip::new(invalid_rect, GaUiTransform::identity()),
            Err(UiGaError::InvalidSize)
        );
        let invalid_rect = GaUiRect {
            x: f32::NAN,
            y: 0.0,
            width: 10.0,
            height: 10.0,
        };
        assert_eq!(
            GaUiClip::new(invalid_rect, GaUiTransform::identity()),
            Err(UiGaError::NonFinite)
        );

        let a =
            GaUiClip::new(rect(0.0, 0.0, 10.0, 10.0), GaUiTransform::identity()).expect("clip a");
        let b = GaUiClip::new(
            rect(0.0, 0.0, 10.0, 10.0),
            GaUiTransform::translation(8.0, 0.0).expect("translation"),
        )
        .expect("clip b");
        assert_eq!(
            a.intersect_with(&b).expect("intersect"),
            Some(rect(8.0, 0.0, 2.0, 10.0))
        );
        let disjoint = GaUiClip::new(
            rect(0.0, 0.0, 10.0, 10.0),
            GaUiTransform::translation(20.0, 0.0).expect("translation"),
        )
        .expect("disjoint");
        assert_eq!(a.intersect_with(&disjoint).expect("intersect"), None);
        let touching = GaUiClip::new(
            rect(0.0, 0.0, 10.0, 10.0),
            GaUiTransform::translation(10.0, 0.0).expect("translation"),
        )
        .expect("touching");
        assert_eq!(a.intersect_with(&touching).expect("intersect"), None);

        // Conservative AABB of a 45-degree rotated rect translated by (15, 0).
        let rotated = GaUiClip::new(
            rect(0.0, 0.0, 10.0, 10.0),
            GaUiTransform::new([15.0, 0.0], FRAC_PI_4, [1.0, 1.0]).expect("transform"),
        )
        .expect("rotated");
        let overlap = a
            .intersect_with(&rotated)
            .expect("intersect")
            .expect("some overlap");
        let half_diagonal = 10.0 * FRAC_PI_4.cos();
        assert_close(overlap.x, 15.0 - half_diagonal, TOL);
        assert_close(overlap.y, 0.0, TOL);
        assert_close(overlap.width, 10.0 - (15.0 - half_diagonal), TOL);
        assert_close(overlap.height, 10.0, TOL);
    }

    #[test]
    fn errors_display_source_and_from() {
        let errors = [
            UiGaError::NonFinite,
            UiGaError::InvalidSize,
            UiGaError::InvalidScale,
            UiGaError::InvalidTransform,
            UiGaError::NumericOverflow,
            UiGaError::Ga(GaError::DegenerateAxis),
        ];
        for error in errors {
            let text = error.to_string();
            assert!(!text.is_empty());
            if let UiGaError::Ga(source) = &error {
                assert!(error.source().is_some());
                assert!(text.contains(&source.to_string()));
            } else {
                assert!(error.source().is_none());
            }
            let dynamic: &dyn Error = &error;
            assert_eq!(dynamic.to_string(), text);
        }
        let converted: UiGaError = GaError::NonFinite.into();
        assert_eq!(converted, UiGaError::Ga(GaError::NonFinite));
        assert!(converted.source().is_some());
        // Internal GA mapping turns NonFinite into NumericOverflow.
        assert_eq!(map_ga_error(GaError::NonFinite), UiGaError::NumericOverflow);
        assert_eq!(
            map_ga_error(GaError::DegeneratePoint),
            UiGaError::Ga(GaError::DegeneratePoint)
        );
    }

    #[test]
    fn deterministic_repeated_operations() {
        let transform = GaUiTransform::new([3.25, -7.5], 0.73, [1.5, 2.25]).expect("transform");
        let other = GaUiTransform::new([-1.0, 4.0], 0.4, [2.0, 2.0]).expect("other");
        let p = point(1.75, -2.125);
        let clip_rect = rect(0.0, 0.0, 5.0, 4.0);
        let clip = GaUiClip::new(clip_rect, transform).expect("clip");
        let world = transform.apply_point(p).expect("world");
        let reference_point = transform.apply_point(p).expect("point").to_array();
        let reference_vector = transform.apply_vector([1.25, -0.5]).expect("vector");
        let reference_compose = other
            .compose(&GaUiTransform::new([1.0, 2.0], 0.2, [2.0, 2.0]).expect("uniform"))
            .expect("compose");
        let reference_inside = clip.contains_point(world).expect("contains");
        let mut iteration = 0;
        while iteration < 100 {
            let now_point = transform.apply_point(p).expect("point").to_array();
            assert_eq!(now_point[0].to_bits(), reference_point[0].to_bits());
            assert_eq!(now_point[1].to_bits(), reference_point[1].to_bits());
            assert_eq!(
                transform.apply_vector([1.25, -0.5]).expect("vector"),
                reference_vector
            );
            let now_compose = other
                .compose(&GaUiTransform::new([1.0, 2.0], 0.2, [2.0, 2.0]).expect("uniform"))
                .expect("compose");
            assert_eq!(
                now_compose.translation_xy()[0].to_bits(),
                reference_compose.translation_xy()[0].to_bits()
            );
            assert_eq!(
                now_compose.rotation_angle().to_bits(),
                reference_compose.rotation_angle().to_bits()
            );
            assert_eq!(
                clip.contains_point(world).expect("contains"),
                reference_inside
            );
            iteration += 1;
        }
    }
}
