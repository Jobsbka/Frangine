use crate::ga::{GaError, Motor};
use std::collections::BTreeMap;
use std::fmt;

/// Small geometric epsilon for containment/normalization decisions.
pub const COLLISION_EPSILON: f32 = 1e-5;
/// Epsilon for ray direction/parameter comparisons.
pub const RAY_EPSILON: f32 = 1e-6;
/// Upper bound for colliders in a world to keep queries bounded/deterministic.
pub const MAX_COLLIDERS: usize = 65_536;

/// Typed errors returned by collision3d operations.
#[derive(Clone, Debug, PartialEq)]
pub enum CollisionError {
    /// Input contains NaN/inf or otherwise non-finite values.
    NonFinite(&'static str),
    /// Radius is negative or invalid.
    InvalidRadius {
        /// Invalid radius value.
        radius: f32,
    },
    /// Half-extents are negative/invalid.
    InvalidHalfExtents {
        /// Invalid half extents.
        half_extents: [f32; 3],
    },
    /// AABB min/max ordering is invalid.
    InvalidAabb {
        /// Minimum corner.
        min: [f32; 3],
        /// Maximum corner.
        max: [f32; 3],
    },
    /// Direction is zero/degenerate.
    DegenerateDirection,
    /// Axes are zero/degenerate/non-orthogonal basis not representable.
    DegenerateAxes,
    /// Max distance is invalid (non-positive/non-finite).
    InvalidMaxDistance {
        /// Invalid maximum distance value.
        max_distance: f32,
    },
    /// Ray/shape parameter is invalid.
    InvalidParameter(&'static str),
    /// Numeric overflow during computation.
    NumericOverflow,
    /// Collider id already exists.
    DuplicateCollider(ColliderId),
    /// Collider id was not found.
    UnknownCollider(ColliderId),
    /// World collider limit exceeded.
    TooManyColliders {
        /// Configured maximum collider count.
        limit: usize,
    },
    /// Underlying GA operation failed.
    Ga(GaError),
}

impl fmt::Display for CollisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite(ctx) => write!(f, "нефинитное значение в коллизии: {ctx}"),
            Self::InvalidRadius { radius } => {
                write!(f, "некорректный радиус коллизии: {radius}")
            }
            Self::InvalidHalfExtents { half_extents } => write!(
                f,
                "некорректные полуоси OBB/AABB: [{}, {}, {}]",
                half_extents[0], half_extents[1], half_extents[2]
            ),
            Self::InvalidAabb { min, max } => write!(
                f,
                "некорректный AABB: min=[{}, {}, {}] max=[{}, {}, {}]",
                min[0], min[1], min[2], max[0], max[1], max[2]
            ),
            Self::DegenerateDirection => f.write_str("вырожденное направление луча/сдвига"),
            Self::DegenerateAxes => f.write_str("вырожденные оси OBB"),
            Self::InvalidMaxDistance { max_distance } => {
                write!(f, "некорректная максимальная дистанция: {max_distance}")
            }
            Self::InvalidParameter(ctx) => write!(f, "некорректный параметр коллизии: {ctx}"),
            Self::NumericOverflow => f.write_str("числовое переполнение в коллизии"),
            Self::DuplicateCollider(id) => {
                write!(f, "дублирующийся идентификатор коллайдера: {}", id.0)
            }
            Self::UnknownCollider(id) => {
                write!(f, "неизвестный идентификатор коллайдера: {}", id.0)
            }
            Self::TooManyColliders { limit } => {
                write!(f, "превышен лимит коллайдеров: {limit}")
            }
            Self::Ga(err) => write!(f, "ошибка GA в коллизии: {err}"),
        }
    }
}

impl std::error::Error for CollisionError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Ga(err) => Some(err),
            _ => None,
        }
    }
}

impl From<GaError> for CollisionError {
    fn from(value: GaError) -> Self {
        Self::Ga(value)
    }
}

fn ensure_finite(value: f32, ctx: &'static str) -> Result<f32, CollisionError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(CollisionError::NonFinite(ctx))
    }
}

fn ensure_finite3(v: [f32; 3], ctx: &'static str) -> Result<[f32; 3], CollisionError> {
    ensure_finite(v[0], ctx)?;
    ensure_finite(v[1], ctx)?;
    ensure_finite(v[2], ctx)?;
    Ok(v)
}

fn vec_add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn vec_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn vec_scale(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn vec_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn vec_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn vec_len_sq(a: [f32; 3]) -> f32 {
    vec_dot(a, a)
}
fn vec_len(a: [f32; 3]) -> f32 {
    vec_len_sq(a).sqrt()
}
fn vec_norm(a: [f32; 3]) -> Option<[f32; 3]> {
    let n = vec_len(a);
    if !n.is_finite() || n <= COLLISION_EPSILON {
        None
    } else {
        Some(vec_scale(a, 1.0 / n))
    }
}
fn vec_min(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])]
}
fn vec_max(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])]
}
fn clamp(v: f32, lo: f32, hi: f32) -> f32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

// Internal f64 geometry helpers. Public data stays f32 (matching the crate-wide
// math types), while narrowphase computations use f64 to avoid cancellation and
// intermediate overflow on finite f32 inputs.

type V3 = [f64; 3];

fn v3_zero() -> V3 {
    [0.0, 0.0, 0.0]
}

fn v3_from(v: [f32; 3]) -> V3 {
    [f64::from(v[0]), f64::from(v[1]), f64::from(v[2])]
}

fn f32_checked(value: f64) -> Result<f32, CollisionError> {
    if !value.is_finite() || value.abs() > f64::from(f32::MAX) {
        return Err(CollisionError::NumericOverflow);
    }
    let out = value as f32;
    if out.is_finite() {
        Ok(out)
    } else {
        Err(CollisionError::NumericOverflow)
    }
}

fn v3_to_f32(v: V3) -> Result<[f32; 3], CollisionError> {
    let mut out = [0.0f32; 3];
    let max = f64::from(f32::MAX);
    for i in 0..3 {
        if !v[i].is_finite() || v[i].abs() > max {
            return Err(CollisionError::NumericOverflow);
        }
        out[i] = v[i] as f32;
        if !out[i].is_finite() {
            return Err(CollisionError::NumericOverflow);
        }
    }
    Ok(out)
}

fn v3_add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn v3_sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn v3_scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn v3_neg(a: V3) -> V3 {
    [-a[0], -a[1], -a[2]]
}

fn v3_dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn v3_cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn v3_len_sq(a: V3) -> f64 {
    v3_dot(a, a)
}

fn v3_len(a: V3) -> f64 {
    v3_len_sq(a).sqrt()
}

fn v3_norm(a: V3) -> Option<V3> {
    let n = v3_len(a);
    if !n.is_finite() || n <= 1.0e-15 {
        None
    } else {
        Some(v3_scale(a, 1.0 / n))
    }
}

fn v3_is_finite(v: V3) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

/// Normalize a finite, non-degenerate direction without squaring overflow.
fn normalize_direction(direction: [f32; 3], ctx: &'static str) -> Result<[f32; 3], CollisionError> {
    let direction = ensure_finite3(direction, ctx)?;
    let d = v3_from(direction);
    let len = v3_len(d);
    if !len.is_finite() {
        return Err(CollisionError::NumericOverflow);
    }
    if len <= f64::from(COLLISION_EPSILON) {
        return Err(CollisionError::DegenerateDirection);
    }
    v3_to_f32(v3_scale(d, 1.0 / len))
}

fn validate_max_distance(max_distance: f32, ctx: &'static str) -> Result<f32, CollisionError> {
    let max_distance = ensure_finite(max_distance, ctx)?;
    if max_distance <= 0.0 {
        return Err(CollisionError::InvalidMaxDistance { max_distance });
    }
    Ok(max_distance)
}

/// Scale a unit direction by a positive finite distance, checking f32 overflow.
fn checked_scaled_direction(
    direction: [f32; 3],
    distance: f32,
) -> Result<[f32; 3], CollisionError> {
    let d = v3_from(direction);
    let scaled = v3_scale(d, f64::from(distance));
    v3_to_f32(scaled)
}

fn checked_translate_shape(shape: &Shape, delta: [f32; 3]) -> Result<Shape, CollisionError> {
    let delta = ensure_finite3(delta, "translate.delta")?;
    let d = v3_from(delta);
    Ok(match *shape {
        Shape::Sphere(s) => Shape::Sphere(Sphere {
            center: v3_to_f32(v3_add(v3_from(s.center), d))?,
            radius: s.radius,
        }),
        Shape::Capsule(c) => Shape::Capsule(Capsule {
            a: v3_to_f32(v3_add(v3_from(c.a), d))?,
            b: v3_to_f32(v3_add(v3_from(c.b), d))?,
            radius: c.radius,
        }),
        Shape::Aabb(b) => Shape::Aabb(Aabb {
            min: v3_to_f32(v3_add(v3_from(b.min), d))?,
            max: v3_to_f32(v3_add(v3_from(b.max), d))?,
        }),
        Shape::Obb(o) => Shape::Obb(Obb {
            center: v3_to_f32(v3_add(v3_from(o.center), d))?,
            half_extents: o.half_extents,
            axes: o.axes,
        }),
    })
}

fn checked_bounding_aabb(shape: &Shape) -> Result<Aabb, CollisionError> {
    match shape {
        Shape::Sphere(s) => {
            let c = v3_from(s.center);
            let r = f64::from(s.radius);
            let rr = [r, r, r];
            Ok(Aabb {
                min: v3_to_f32(v3_sub(c, rr))?,
                max: v3_to_f32(v3_add(c, rr))?,
            })
        }
        Shape::Capsule(c) => {
            let a = v3_from(c.a);
            let b = v3_from(c.b);
            let r = f64::from(c.radius);
            let min = [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])];
            let max = [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])];
            let rr = [r, r, r];
            Ok(Aabb {
                min: v3_to_f32(v3_sub(min, rr))?,
                max: v3_to_f32(v3_add(max, rr))?,
            })
        }
        Shape::Aabb(aabb) => aabb.validate().map(|()| *aabb),
        Shape::Obb(o) => {
            o.validate()?;
            let axes = [v3_from(o.axes[0]), v3_from(o.axes[1]), v3_from(o.axes[2])];
            let half = v3_from(o.half_extents);
            let mut extent = [0.0f64; 3];
            for i in 0..3 {
                extent[0] += axes[i][0].abs() * half[i];
                extent[1] += axes[i][1].abs() * half[i];
                extent[2] += axes[i][2].abs() * half[i];
            }
            let center = v3_from(o.center);
            Ok(Aabb {
                min: v3_to_f32(v3_sub(center, extent))?,
                max: v3_to_f32(v3_add(center, extent))?,
            })
        }
    }
}

fn v3_saturate(v: V3) -> [f32; 3] {
    let max = f64::from(f32::MAX);
    let mut out = [0.0f32; 3];
    for i in 0..3 {
        if v[i].is_nan() {
            out[i] = 0.0;
        } else if v[i] > max {
            out[i] = f32::MAX;
        } else if v[i] < -max {
            out[i] = -f32::MAX;
        } else {
            out[i] = v[i] as f32;
        }
    }
    out
}

/// Collision category bitmask (GDD §38.6 isolation categories).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CollisionLayer(pub u32);

impl CollisionLayer {
    /// Visual-only shape: never participates in physical/query collision.
    pub const VISUAL: Self = Self(1 << 0);
    /// Physical solids / character body / world.
    pub const PHYSICS: Self = Self(1 << 1);
    /// Combat hitboxes / hurtboxes.
    pub const HITBOX: Self = Self(1 << 2);
    /// Interaction volumes (use/talk/trigger).
    pub const INTERACTION: Self = Self(1 << 3);
    /// Climbable surfaces/volumes.
    pub const CLIMB: Self = Self(1 << 4);
    /// Grab/ledge volumes.
    pub const GRAB: Self = Self(1 << 5);

    #[must_use]
    /// Return the raw layer bitmask.
    pub const fn bits(self) -> u32 {
        self.0
    }

    #[must_use]
    /// Whether this layer contains all bits of the other layer (empty mask never matches).
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0 && other.0 != 0
    }

    #[must_use]
    /// Whether the two layer masks share at least one bit.
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    #[must_use]
    /// Return the union of both layer masks.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[must_use]
    /// Whether the mask has no bits set.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

/// Filter: `layer` is what this collider is; `mask` is what it can collide with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CollisionFilter {
    /// Layer that this collider belongs to.
    pub layer: CollisionLayer,
    /// Layer mask that this collider can collide with.
    pub mask: CollisionLayer,
}

impl CollisionFilter {
    #[must_use]
    /// Create a collision filter from layer and mask.
    pub const fn new(layer: CollisionLayer, mask: CollisionLayer) -> Self {
        Self { layer, mask }
    }

    /// Symmetric collision rule. VISUAL never collides.
    #[must_use]
    pub const fn should_collide(self, other: Self) -> bool {
        let self_visual = (self.layer.0 & CollisionLayer::VISUAL.0) != 0;
        let other_visual = (other.layer.0 & CollisionLayer::VISUAL.0) != 0;
        if self_visual || other_visual {
            return false;
        }
        (self.layer.0 & other.mask.0) != 0 && (other.layer.0 & self.mask.0) != 0
    }

    #[must_use]
    /// Filter for physical physics-world colliders.
    pub const fn physics_world() -> Self {
        Self {
            layer: CollisionLayer::PHYSICS,
            mask: CollisionLayer::PHYSICS,
        }
    }
}

impl Default for CollisionFilter {
    fn default() -> Self {
        Self::physics_world()
    }
}

/// Stable collider identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ColliderId(pub u32);

/// Sphere shape.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sphere {
    /// Sphere center in metres.
    pub center: [f32; 3],
    /// Sphere radius in metres (non-negative).
    pub radius: f32,
}

impl Sphere {
    /// Validate finite center and non-negative radius.
    pub fn new(center: [f32; 3], radius: f32) -> Result<Self, CollisionError> {
        let center = ensure_finite3(center, "sphere.center")?;
        let radius = ensure_finite(radius, "sphere.radius")?;
        if radius < 0.0 {
            return Err(CollisionError::InvalidRadius { radius });
        }
        Ok(Self { center, radius })
    }

    /// Re-validate the sphere parameters.
    pub fn validate(&self) -> Result<(), CollisionError> {
        Self::new(self.center, self.radius).map(|_| ())
    }
}

/// Capsule as a segment `[a, b]` swept by radius. Supports arbitrary orientation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Capsule {
    /// First capsule segment endpoint in metres.
    pub a: [f32; 3],
    /// Second capsule segment endpoint in metres.
    pub b: [f32; 3],
    /// Capsule radius in metres (non-negative).
    pub radius: f32,
}

impl Capsule {
    /// Validate finite endpoints and non-negative radius.
    pub fn new(a: [f32; 3], b: [f32; 3], radius: f32) -> Result<Self, CollisionError> {
        let a = ensure_finite3(a, "capsule.a")?;
        let b = ensure_finite3(b, "capsule.b")?;
        let radius = ensure_finite(radius, "capsule.radius")?;
        if radius < 0.0 {
            return Err(CollisionError::InvalidRadius { radius });
        }
        Ok(Self { a, b, radius })
    }

    /// Vertical capsule helper: center axis along Y.
    /// `half_height` is the half-length of the inner segment (>=0), so total extent is `half_height + radius`.
    pub fn vertical(
        center: [f32; 3],
        half_height: f32,
        radius: f32,
    ) -> Result<Self, CollisionError> {
        let center = ensure_finite3(center, "capsule.center")?;
        let half_height = ensure_finite(half_height, "capsule.half_height")?;
        if half_height < 0.0 {
            return Err(CollisionError::InvalidParameter("capsule.half_height"));
        }
        let cy = f64::from(center[1]);
        let hh = f64::from(half_height);
        let a_y = v3_to_f32([f64::from(center[0]), cy - hh, f64::from(center[2])])?;
        let b_y = v3_to_f32([f64::from(center[0]), cy + hh, f64::from(center[2])])?;
        Self::new(a_y, b_y, radius)
    }

    /// Re-validate the capsule parameters.
    pub fn validate(&self) -> Result<(), CollisionError> {
        Self::new(self.a, self.b, self.radius).map(|_| ())
    }

    #[must_use]
    /// Return the axis vector from `a` to `b`.
    pub fn axis(&self) -> [f32; 3] {
        vec_sub(self.b, self.a)
    }

    #[must_use]
    /// Return the squared length of the capsule axis.
    pub fn axis_len_sq(&self) -> f32 {
        vec_len_sq(self.axis())
    }
}

/// Axis-aligned bounding box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    /// Minimum corner of the AABB in metres.
    pub min: [f32; 3],
    /// Maximum corner of the AABB in metres.
    pub max: [f32; 3],
}

impl Aabb {
    /// Validate finite bounds with `min <= max` on every axis.
    pub fn new(min: [f32; 3], max: [f32; 3]) -> Result<Self, CollisionError> {
        let min = ensure_finite3(min, "aabb.min")?;
        let max = ensure_finite3(max, "aabb.max")?;
        if min[0] > max[0] || min[1] > max[1] || min[2] > max[2] {
            return Err(CollisionError::InvalidAabb { min, max });
        }
        Ok(Self { min, max })
    }

    /// Re-validate the AABB bounds.
    pub fn validate(&self) -> Result<(), CollisionError> {
        Self::new(self.min, self.max).map(|_| ())
    }

    #[must_use]
    /// Return the center of the AABB.
    pub fn center(&self) -> [f32; 3] {
        vec_scale(vec_add(self.min, self.max), 0.5)
    }

    #[must_use]
    /// Return the full size along each axis.
    pub fn extents(&self) -> [f32; 3] {
        vec_sub(self.max, self.min)
    }

    #[must_use]
    /// Whether a point lies inside or on the boundary of the AABB.
    pub fn contains_point(&self, point: [f32; 3]) -> bool {
        point[0] >= self.min[0]
            && point[0] <= self.max[0]
            && point[1] >= self.min[1]
            && point[1] <= self.max[1]
            && point[2] >= self.min[2]
            && point[2] <= self.max[2]
    }

    #[must_use]
    /// Whether two AABBs overlap or touch.
    pub fn intersects(&self, other: &Self) -> bool {
        self.min[0] <= other.max[0]
            && self.max[0] >= other.min[0]
            && self.min[1] <= other.max[1]
            && self.max[1] >= other.min[1]
            && self.min[2] <= other.max[2]
            && self.max[2] >= other.min[2]
    }

    /// Return a copy expanded by a non-negative margin on every axis.
    pub fn expanded(&self, margin: f32) -> Result<Self, CollisionError> {
        let margin = ensure_finite(margin, "aabb.margin")?;
        if margin < 0.0 {
            return Err(CollisionError::InvalidParameter("aabb.margin"));
        }
        let m = f64::from(margin);
        let min = v3_to_f32([
            f64::from(self.min[0]) - m,
            f64::from(self.min[1]) - m,
            f64::from(self.min[2]) - m,
        ])?;
        let max = v3_to_f32([
            f64::from(self.max[0]) + m,
            f64::from(self.max[1]) + m,
            f64::from(self.max[2]) + m,
        ])?;
        Self::new(min, max)
    }

    #[must_use]
    /// Compute the tight AABB enclosing a slice of points.
    ///
    /// Returns `None` for an empty slice or when any coordinate is non-finite.
    pub fn from_points(points: &[[f32; 3]]) -> Option<Self> {
        let mut it = points.iter().copied();
        let first = it.next()?;
        if !first.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut min = first;
        let mut max = first;
        for p in it {
            if !p.iter().all(|v| v.is_finite()) {
                return None;
            }
            min = vec_min(min, p);
            max = vec_max(max, p);
        }
        Some(Self { min, max })
    }
}

/// Oriented bounding box. Axes are orthonormal world-space directions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Obb {
    /// Obb center in metres.
    pub center: [f32; 3],
    /// Half-sizes along each axis (non-negative).
    pub half_extents: [f32; 3],
    /// Orthonormal axes (columns) in world space.
    pub axes: [[f32; 3]; 3],
}

impl Obb {
    /// Validate and normalize orthonormal axes with non-negative half extents.
    pub fn from_axes(
        center: [f32; 3],
        half_extents: [f32; 3],
        axes: [[f32; 3]; 3],
    ) -> Result<Self, CollisionError> {
        let center = ensure_finite3(center, "obb.center")?;
        let half_extents = ensure_finite3(half_extents, "obb.half_extents")?;
        if half_extents[0] < 0.0 || half_extents[1] < 0.0 || half_extents[2] < 0.0 {
            return Err(CollisionError::InvalidHalfExtents { half_extents });
        }
        let mut out_axes = [[0.0f32; 3]; 3];
        for (i, axis) in axes.iter().copied().enumerate() {
            let axis = ensure_finite3(axis, "obb.axis")?;
            let f = v3_from(axis);
            let n = v3_len(f);
            if !n.is_finite() {
                return Err(CollisionError::NumericOverflow);
            }
            if n <= f64::from(COLLISION_EPSILON) {
                return Err(CollisionError::DegenerateAxes);
            }
            // Keep provided direction but normalize to avoid drift.
            out_axes[i] = v3_to_f32(v3_scale(f, 1.0 / n))?;
        }
        // Reject sheared/scaled bases: the OBB contract requires an orthonormal basis.
        for i in 0..3 {
            for j in (i + 1)..3 {
                let d = vec_dot(out_axes[i], out_axes[j]);
                if !d.is_finite() || d.abs() > 1.0e-3 {
                    return Err(CollisionError::DegenerateAxes);
                }
            }
        }
        Ok(Self {
            center,
            half_extents,
            axes: out_axes,
        })
    }

    /// Build an OBB from a rigid motor orientation. Motor must be a valid rigid transform.
    pub fn from_motor(
        center: [f32; 3],
        half_extents: [f32; 3],
        orientation: &Motor,
    ) -> Result<Self, CollisionError> {
        let center = ensure_finite3(center, "obb.center")?;
        let half_extents = ensure_finite3(half_extents, "obb.half_extents")?;
        if half_extents[0] < 0.0 || half_extents[1] < 0.0 || half_extents[2] < 0.0 {
            return Err(CollisionError::InvalidHalfExtents { half_extents });
        }
        let ax = orientation.transform_direction([1.0, 0.0, 0.0])?;
        let ay = orientation.transform_direction([0.0, 1.0, 0.0])?;
        let az = orientation.transform_direction([0.0, 0.0, 1.0])?;
        Self::from_axes(center, half_extents, [ax, ay, az])
    }

    /// Re-validate the OBB parameters.
    pub fn validate(&self) -> Result<(), CollisionError> {
        Self::from_axes(self.center, self.half_extents, self.axes).map(|_| ())
    }

    #[must_use]
    /// Return the world-space AABB enclosing the OBB.
    ///
    /// Values outside the representable f32 range are saturated so the returned
    /// box stays finite; fallible queries use a checked conversion internally.
    pub fn to_aabb(&self) -> Aabb {
        let mut extent = [0.0f64; 3];
        for i in 0..3 {
            let h = f64::from(self.half_extents[i]);
            extent[0] += f64::from(self.axes[i][0]).abs() * h;
            extent[1] += f64::from(self.axes[i][1]).abs() * h;
            extent[2] += f64::from(self.axes[i][2]).abs() * h;
        }
        let center = v3_from(self.center);
        Aabb {
            min: v3_saturate(v3_sub(center, extent)),
            max: v3_saturate(v3_add(center, extent)),
        }
    }
}
/// Collision shape.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    /// Sphere shape.
    Sphere(Sphere),
    /// Capsule shape.
    Capsule(Capsule),
    /// Axis-aligned box shape.
    Aabb(Aabb),
    /// Oriented box shape.
    Obb(Obb),
}

impl Shape {
    /// Validate the underlying shape parameters.
    pub fn validate(&self) -> Result<(), CollisionError> {
        match self {
            Self::Sphere(s) => s.validate(),
            Self::Capsule(s) => s.validate(),
            Self::Aabb(s) => s.validate(),
            Self::Obb(s) => s.validate(),
        }
    }

    #[must_use]
    /// Return an axis-aligned bounding box enclosing the shape.
    ///
    /// For extreme finite inputs whose bounds exceed f32 the result saturates to
    /// finite limits; fallible world queries validate bounds and return
    /// [`CollisionError::NumericOverflow`] instead.
    pub fn bounding_aabb(&self) -> Aabb {
        match self {
            Self::Sphere(s) => {
                let c = v3_from(s.center);
                let r = f64::from(s.radius);
                let rr = [r, r, r];
                Aabb {
                    min: v3_saturate(v3_sub(c, rr)),
                    max: v3_saturate(v3_add(c, rr)),
                }
            }
            Self::Capsule(s) => {
                let a = v3_from(s.a);
                let b = v3_from(s.b);
                let r = f64::from(s.radius);
                let min = [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])];
                let max = [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])];
                let rr = [r, r, r];
                Aabb {
                    min: v3_saturate(v3_sub(min, rr)),
                    max: v3_saturate(v3_add(max, rr)),
                }
            }
            Self::Aabb(a) => *a,
            Self::Obb(o) => o.to_aabb(),
        }
    }
}

/// Internal f64 snapshot of a validated convex shape.
#[derive(Clone, Copy)]
enum ShapeF {
    Sphere { center: V3, radius: f64 },
    Capsule { a: V3, b: V3, radius: f64 },
    Aabb { min: V3, max: V3 },
    Obb { center: V3, half: V3, axes: [V3; 3] },
}

impl ShapeF {
    fn from_shape(shape: &Shape) -> Self {
        match *shape {
            Shape::Sphere(s) => Self::Sphere {
                center: v3_from(s.center),
                radius: f64::from(s.radius),
            },
            Shape::Capsule(c) => Self::Capsule {
                a: v3_from(c.a),
                b: v3_from(c.b),
                radius: f64::from(c.radius),
            },
            Shape::Aabb(a) => Self::Aabb {
                min: v3_from(a.min),
                max: v3_from(a.max),
            },
            Shape::Obb(o) => Self::Obb {
                center: v3_from(o.center),
                half: v3_from(o.half_extents),
                axes: [v3_from(o.axes[0]), v3_from(o.axes[1]), v3_from(o.axes[2])],
            },
        }
    }

    fn center(&self) -> V3 {
        match *self {
            Self::Sphere { center, .. } | Self::Obb { center, .. } => center,
            Self::Capsule { a, b, .. } => v3_scale(v3_add(a, b), 0.5),
            Self::Aabb { min, max } => v3_scale(v3_add(min, max), 0.5),
        }
    }

    fn support(&self, dir: V3) -> V3 {
        match *self {
            Self::Sphere { center, radius } => {
                let n = v3_norm(dir).unwrap_or([1.0, 0.0, 0.0]);
                v3_add(center, v3_scale(n, radius))
            }
            Self::Capsule { a, b, radius } => {
                let axis = v3_sub(b, a);
                let base = if v3_dot(axis, dir) >= 0.0 { b } else { a };
                let n = v3_norm(dir).unwrap_or([1.0, 0.0, 0.0]);
                v3_add(base, v3_scale(n, radius))
            }
            Self::Aabb { min, max } => [
                if dir[0] >= 0.0 { max[0] } else { min[0] },
                if dir[1] >= 0.0 { max[1] } else { min[1] },
                if dir[2] >= 0.0 { max[2] } else { min[2] },
            ],
            Self::Obb { center, half, axes } => {
                let mut out = center;
                for i in 0..3 {
                    let sign = if v3_dot(axes[i], dir) >= 0.0 {
                        1.0
                    } else {
                        -1.0
                    };
                    out = v3_add(out, v3_scale(axes[i], sign * half[i]));
                }
                out
            }
        }
    }
}

#[derive(Clone, Copy)]
struct SupportPoint {
    w: V3,
    a: V3,
    b: V3,
}

fn support_pair(a: &ShapeF, b: &ShapeF, offset: V3, dir: V3) -> SupportPoint {
    let sa = v3_add(a.support(dir), offset);
    let sb = b.support(v3_neg(dir));
    SupportPoint {
        w: v3_sub(sa, sb),
        a: sa,
        b: sb,
    }
}

struct SimplexClosest {
    point: V3,
    weights: [f64; 4],
    contains_origin: bool,
}

fn closest_on_segment_to_origin(a: V3, b: V3) -> (V3, [f64; 2]) {
    let ab = v3_sub(b, a);
    let denom = v3_len_sq(ab);
    if denom <= 1.0e-30 {
        return (a, [1.0, 0.0]);
    }
    let t = (-v3_dot(a, ab) / denom).clamp(0.0, 1.0);
    (v3_add(a, v3_scale(ab, t)), [1.0 - t, t])
}

fn closest_on_triangle_degenerate(a: V3, b: V3, c: V3) -> (V3, [f64; 3]) {
    let mut best = (a, [1.0, 0.0, 0.0]);
    let mut best_d2 = v3_len_sq(a);
    let mut consider = |p: V3, w: [f64; 3]| {
        let d2 = v3_len_sq(p);
        if d2 < best_d2 {
            best_d2 = d2;
            best = (p, w);
        }
    };
    consider(b, [0.0, 1.0, 0.0]);
    consider(c, [0.0, 0.0, 1.0]);
    let (p, w) = closest_on_segment_to_origin(a, b);
    consider(p, [w[0], w[1], 0.0]);
    let (p, w) = closest_on_segment_to_origin(b, c);
    consider(p, [0.0, w[0], w[1]]);
    let (p, w) = closest_on_segment_to_origin(c, a);
    consider(p, [w[1], 0.0, w[0]]);
    best
}

fn closest_on_triangle_to_origin(a: V3, b: V3, c: V3) -> (V3, [f64; 3]) {
    let ab = v3_sub(b, a);
    let ac = v3_sub(c, a);
    let ap = v3_neg(a);
    let d1 = v3_dot(ab, ap);
    let d2 = v3_dot(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let bp = v3_neg(b);
    let d3 = v3_dot(ab, bp);
    let d4 = v3_dot(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let denom = d1 - d3;
        let v = if denom.abs() > 1.0e-30 {
            (d1 / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        return (v3_add(a, v3_scale(ab, v)), [1.0 - v, v, 0.0]);
    }
    let cp = v3_neg(c);
    let d5 = v3_dot(ab, cp);
    let d6 = v3_dot(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let denom = d2 - d6;
        let w = if denom.abs() > 1.0e-30 {
            (d2 / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        return (v3_add(a, v3_scale(ac, w)), [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let denom = (d4 - d3) + (d5 - d6);
        let w = if denom.abs() > 1.0e-30 {
            ((d4 - d3) / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        return (v3_add(b, v3_scale(v3_sub(c, b), w)), [0.0, 1.0 - w, w]);
    }
    let denom = va + vb + vc;
    if denom.abs() <= 1.0e-30 || !denom.is_finite() {
        return closest_on_triangle_degenerate(a, b, c);
    }
    let inv = 1.0 / denom;
    let v = vb * inv;
    let w = vc * inv;
    let u = 1.0 - v - w;
    let point = v3_add(a, v3_add(v3_scale(ab, v), v3_scale(ac, w)));
    if !v3_is_finite(point) || !u.is_finite() || !v.is_finite() || !w.is_finite() {
        return closest_on_triangle_degenerate(a, b, c);
    }
    (point, [u, v, w])
}

fn closest_on_simplex(simplex: &[SupportPoint]) -> SimplexClosest {
    let len = simplex.len();
    let mut weights = [0.0f64; 4];
    if len == 0 {
        return SimplexClosest {
            point: v3_zero(),
            weights,
            contains_origin: false,
        };
    }
    if len == 1 {
        weights[0] = 1.0;
        return SimplexClosest {
            point: simplex[0].w,
            weights,
            contains_origin: false,
        };
    }
    if len == 2 {
        let (point, w) = closest_on_segment_to_origin(simplex[0].w, simplex[1].w);
        weights[0] = w[0];
        weights[1] = w[1];
        return SimplexClosest {
            point,
            weights,
            contains_origin: false,
        };
    }
    if len == 3 {
        let (point, w) = closest_on_triangle_to_origin(simplex[0].w, simplex[1].w, simplex[2].w);
        weights[0] = w[0];
        weights[1] = w[1];
        weights[2] = w[2];
        return SimplexClosest {
            point,
            weights,
            contains_origin: false,
        };
    }
    // Tetrahedron: inside test first, otherwise closest point on one of the faces.
    let p0 = simplex[0].w;
    let p1 = simplex[1].w;
    let p2 = simplex[2].w;
    let p3 = simplex[3].w;
    let e1 = v3_sub(p1, p0);
    let e2 = v3_sub(p2, p0);
    let e3 = v3_sub(p3, p0);
    let vol = v3_dot(e1, v3_cross(e2, e3));
    let scale = (v3_len_sq(e1) * v3_len_sq(e2) * v3_len_sq(e3)).sqrt();
    if vol.abs() > 1.0e-12 * scale && scale > 0.0 && vol.is_finite() {
        let negp0 = v3_neg(p0);
        let u = v3_dot(negp0, v3_cross(e2, e3)) / vol;
        let v = v3_dot(e1, v3_cross(negp0, e3)) / vol;
        let w = v3_dot(e1, v3_cross(e2, negp0)) / vol;
        let s = 1.0 - u - v - w;
        let eps = 1.0e-12;
        if u >= -eps && v >= -eps && w >= -eps && s >= -eps {
            let mut ww = [s, u, v, w];
            for value in &mut ww {
                if *value < 0.0 {
                    *value = 0.0;
                }
            }
            return SimplexClosest {
                point: v3_zero(),
                weights: ww,
                contains_origin: true,
            };
        }
    }
    let faces: [[usize; 3]; 4] = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]];
    let mut best_point = simplex[0].w;
    let mut best_weights = [1.0, 0.0, 0.0, 0.0];
    let mut best_d2 = v3_len_sq(best_point);
    for face in faces {
        let (point, w) = closest_on_triangle_to_origin(
            simplex[face[0]].w,
            simplex[face[1]].w,
            simplex[face[2]].w,
        );
        let d2 = v3_len_sq(point);
        if d2 < best_d2 {
            best_d2 = d2;
            best_point = point;
            let mut fw = [0.0f64; 4];
            fw[face[0]] = w[0];
            fw[face[1]] = w[1];
            fw[face[2]] = w[2];
            best_weights = fw;
        }
    }
    SimplexClosest {
        point: best_point,
        weights: best_weights,
        contains_origin: false,
    }
}

struct GjkResult {
    distance: f64,
    point_a: V3,
    point_b: V3,
    /// Unit direction from shape A toward shape B; zero when intersecting.
    normal_a_to_b: V3,
    intersects: bool,
    iterations: u32,
}

const GJK_MAX_ITERATIONS: usize = 64;
const GJK_ZERO_DISTANCE: f64 = 1.0e-10;

fn gjk_result_from_simplex(
    simplex: &[SupportPoint],
    weights: &[f64; 4],
    contains_origin: bool,
) -> GjkResult {
    let mut sum_w = 0.0;
    let mut pa = v3_zero();
    let mut pb = v3_zero();
    for i in 0..simplex.len() {
        let w = weights[i].max(0.0);
        sum_w += w;
        pa = v3_add(pa, v3_scale(simplex[i].a, w));
        pb = v3_add(pb, v3_scale(simplex[i].b, w));
    }
    if sum_w <= 0.0 {
        pa = simplex[0].a;
        pb = simplex[0].b;
        sum_w = 1.0;
    }
    pa = v3_scale(pa, 1.0 / sum_w);
    pb = v3_scale(pb, 1.0 / sum_w);
    let diff = v3_sub(pa, pb);
    let distance = v3_len(diff);
    let intersects = contains_origin || distance <= GJK_ZERO_DISTANCE;
    let normal_a_to_b = if distance > GJK_ZERO_DISTANCE {
        v3_scale(diff, -1.0 / distance)
    } else {
        v3_zero()
    };
    GjkResult {
        distance,
        point_a: pa,
        point_b: pb,
        normal_a_to_b,
        intersects,
        iterations: 0,
    }
}

fn gjk_distance(
    shape_a: &ShapeF,
    shape_b: &ShapeF,
    offset_a: V3,
) -> Result<GjkResult, CollisionError> {
    if !v3_is_finite(offset_a) {
        return Err(CollisionError::NumericOverflow);
    }
    let mut initial = v3_sub(shape_b.center(), shape_a.center());
    if v3_len_sq(initial) <= 1.0e-24 {
        initial = [1.0, 0.0, 0.0];
    }
    let mut simplex = [SupportPoint {
        w: v3_zero(),
        a: v3_zero(),
        b: v3_zero(),
    }; 4];
    simplex[0] = support_pair(shape_a, shape_b, offset_a, initial);
    let mut len = 1usize;
    let mut last = gjk_result_from_simplex(&simplex[..len], &[1.0, 0.0, 0.0, 0.0], false);
    for iter in 0..GJK_MAX_ITERATIONS {
        let closest = closest_on_simplex(&simplex[..len]);
        let w = closest.point;
        let dist2 = v3_len_sq(w);
        if closest.contains_origin || dist2 <= GJK_ZERO_DISTANCE * GJK_ZERO_DISTANCE {
            let mut result = gjk_result_from_simplex(&simplex[..len], &closest.weights, true);
            result.iterations = (iter + 1) as u32;
            return Ok(result);
        }
        let d = v3_neg(w);
        let new_point = support_pair(shape_a, shape_b, offset_a, d);
        if !v3_is_finite(new_point.w) || !v3_is_finite(new_point.a) || !v3_is_finite(new_point.b) {
            return Err(CollisionError::NumericOverflow);
        }
        let progress = v3_dot(new_point.w, d) - v3_dot(w, d);
        if !progress.is_finite() {
            return Err(CollisionError::NumericOverflow);
        }
        let tolerance = 1.0e-15 * dist2.max(1.0);
        last = gjk_result_from_simplex(&simplex[..len], &closest.weights, false);
        last.iterations = iter as u32;
        if progress <= tolerance {
            last.iterations = (iter + 1) as u32;
            return Ok(last);
        }
        let mut reduced = [SupportPoint {
            w: v3_zero(),
            a: v3_zero(),
            b: v3_zero(),
        }; 4];
        let mut reduced_len = 0usize;
        for i in 0..len {
            if closest.weights[i] > 1.0e-12 {
                reduced[reduced_len] = simplex[i];
                reduced_len += 1;
            }
        }
        if reduced_len == 0 {
            reduced[0] = simplex[0];
            reduced_len = 1;
        }
        if reduced_len >= 4 {
            // A non-containing tetrahedron always has at most three active vertices,
            // but keep the newest support point if rounding left four weights.
            reduced_len = 3;
        }
        simplex = reduced;
        simplex[reduced_len] = new_point;
        len = reduced_len + 1;
    }
    Ok(last)
}

/// Ray query input.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    /// Ray origin in metres.
    pub origin: [f32; 3],
    /// Normalized direction expected by query APIs.
    pub direction: [f32; 3],
}

impl Ray {
    /// Validate and normalize a ray direction.
    pub fn new(origin: [f32; 3], direction: [f32; 3]) -> Result<Self, CollisionError> {
        let origin = ensure_finite3(origin, "ray.origin")?;
        // Accept near-unit directions but normalize for stable `t = distance` semantics.
        let dir = normalize_direction(direction, "ray.direction")?;
        Ok(Self {
            origin,
            direction: dir,
        })
    }

    #[must_use]
    /// Return the point at parametric distance `t` along the ray.
    pub fn point_at(&self, t: f32) -> [f32; 3] {
        vec_add(self.origin, vec_scale(self.direction, t))
    }
}

/// Contact/hit result for raycasts and sweeps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QueryHit {
    /// Parametric distance along ray/sweep direction. For normalized ray this equals distance.
    pub t: f32,
    /// Same as `t` (kept explicit for API clarity).
    pub distance: f32,
    /// World-space contact point.
    pub point: [f32; 3],
    /// Outward/ separating normal when available; for raycasts points against ray direction when possible.
    pub normal: [f32; 3],
    /// Identifier of the hit collider, when known.
    pub collider_id: Option<ColliderId>,
    /// Layer of the hit collider.
    pub layer: CollisionLayer,
}

/// Sweep result.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SweepHit {
    /// Time of impact / safe fraction in [0, 1].
    pub toi: f32,
    /// World-space contact point.
    pub point: [f32; 3],
    /// Contact normal on the static shape, pointing away from the static shape.
    pub normal: [f32; 3],
    /// Identifier of the hit collider, when known.
    pub collider_id: Option<ColliderId>,
    /// Layer of the hit collider.
    pub layer: CollisionLayer,
}

#[derive(Clone, Copy, Debug, PartialEq)]
/// Validated shape-cast query parameters.
pub struct ShapeCast {
    /// Shape to sweep.
    pub shape: Shape,
    /// Unit direction of the sweep.
    pub direction: [f32; 3],
    /// Maximum sweep distance in metres (positive).
    pub max_distance: f32,
}

impl ShapeCast {
    /// Validate the shape, direction, and maximum distance.
    pub fn new(
        shape: Shape,
        direction: [f32; 3],
        max_distance: f32,
    ) -> Result<Self, CollisionError> {
        shape.validate()?;
        let direction = normalize_direction(direction, "shape_cast.direction")?;
        let max_distance = validate_max_distance(max_distance, "shape_cast.max_distance")?;
        Ok(Self {
            shape,
            direction,
            max_distance,
        })
    }
}
fn validate_raycast_args(
    origin: [f32; 3],
    direction: [f32; 3],
    max_distance: f32,
) -> Result<Ray, CollisionError> {
    let _ = ensure_finite(max_distance, "ray.max_distance")?;
    if max_distance <= 0.0 {
        return Err(CollisionError::InvalidMaxDistance { max_distance });
    }
    Ray::new(origin, direction)
}

fn make_hit(
    t: f32,
    point: [f32; 3],
    normal: [f32; 3],
    collider_id: Option<ColliderId>,
    layer: CollisionLayer,
) -> QueryHit {
    QueryHit {
        t,
        distance: t,
        point,
        normal,
        collider_id,
        layer,
    }
}

fn ray_sphere(
    ray: Ray,
    sphere: Sphere,
    max_distance: f32,
    collider_id: Option<ColliderId>,
    layer: CollisionLayer,
) -> Result<Option<QueryHit>, CollisionError> {
    sphere.validate()?;
    let origin_f = v3_from(ray.origin);
    let center_f = v3_from(sphere.center);
    let m_f = v3_sub(origin_f, center_f);
    let radius_f = f64::from(sphere.radius);
    let c_f = v3_len_sq(m_f) - radius_f * radius_f;
    if c_f <= 0.0 {
        // Origin inside or on the boundary: report immediate entry at t = 0.
        return Ok(Some(make_hit(
            0.0,
            ray.origin,
            vec_scale(ray.direction, -1.0),
            collider_id,
            layer,
        )));
    }
    let m = vec_sub(ray.origin, sphere.center);
    let b = vec_dot(m, ray.direction);
    let c = vec_dot(m, m) - sphere.radius * sphere.radius;
    // Exit early if origin outside and pointing away.
    if c > 0.0 && b > 0.0 {
        return Ok(None);
    }
    let discr = b * b - c;
    if !discr.is_finite() {
        return Err(CollisionError::NumericOverflow);
    }
    if discr < 0.0 {
        return Ok(None);
    }
    let sqrt_discr = discr.sqrt();
    let mut t = -b - sqrt_discr;
    if t < -RAY_EPSILON {
        t = -b + sqrt_discr;
    }
    if t < -RAY_EPSILON || t > max_distance + RAY_EPSILON {
        return Ok(None);
    }
    let t = clamp(t, 0.0, max_distance);
    let point = ray.point_at(t);
    let normal = if sphere.radius <= COLLISION_EPSILON {
        // Degenerate sphere: use direction away from ray.
        vec_scale(ray.direction, -1.0)
    } else {
        let n = vec_sub(point, sphere.center);
        vec_norm(n).unwrap_or_else(|| vec_scale(ray.direction, -1.0))
    };
    Ok(Some(make_hit(t, point, normal, collider_id, layer)))
}

fn ray_aabb(
    ray: Ray,
    aabb: Aabb,
    max_distance: f32,
    collider_id: Option<ColliderId>,
    layer: CollisionLayer,
) -> Result<Option<QueryHit>, CollisionError> {
    aabb.validate()?;
    if aabb.contains_point(ray.origin) {
        return Ok(Some(make_hit(
            0.0,
            ray.origin,
            vec_scale(ray.direction, -1.0),
            collider_id,
            layer,
        )));
    }
    let mut tmin = 0.0f32;
    let mut tmax = max_distance;
    let mut hit_normal = [0.0f32; 3];
    let mut has_normal = false;

    for axis in 0..3 {
        let origin = ray.origin[axis];
        let dir = ray.direction[axis];
        let min_b = aabb.min[axis];
        let max_b = aabb.max[axis];
        if dir.abs() <= RAY_EPSILON {
            if origin < min_b || origin > max_b {
                return Ok(None);
            }
            continue;
        }
        let inv = 1.0 / dir;
        let mut t1 = (min_b - origin) * inv;
        let mut t2 = (max_b - origin) * inv;
        let mut n1 = [0.0f32; 3];
        let mut n2 = [0.0f32; 3];
        n1[axis] = -1.0;
        n2[axis] = 1.0;
        let mut near_normal = n1;
        if t1 > t2 {
            core::mem::swap(&mut t1, &mut t2);
            near_normal = n2;
        }
        if t1 > tmin {
            tmin = t1;
            hit_normal = near_normal;
            has_normal = true;
        }
        if t2 < tmax {
            tmax = t2;
        }
        if tmin > tmax {
            return Ok(None);
        }
    }

    if tmin < -RAY_EPSILON || tmin > max_distance + RAY_EPSILON {
        return Ok(None);
    }
    let t = clamp(tmin, 0.0, max_distance);
    let point = ray.point_at(t);
    let normal = if has_normal {
        hit_normal
    } else {
        vec_scale(ray.direction, -1.0)
    };
    Ok(Some(make_hit(t, point, normal, collider_id, layer)))
}
fn ray_capsule_cylinder(
    ray: Ray,
    a: [f32; 3],
    ab: [f32; 3],
    c: f32,
    ao: [f32; 3],
    r: f32,
    max_distance: f32,
) -> Option<(f32, [f32; 3])> {
    let d = ray.direction;
    let b_dot = vec_dot(ab, d);
    let e = vec_dot(ab, ao);
    let denom = c - b_dot * b_dot;
    if denom.abs() <= COLLISION_EPSILON {
        return None;
    }
    let inv_c = 1.0 / c;
    let p = vec_sub(ao, vec_scale(ab, e * inv_c));
    let q = vec_sub(d, vec_scale(ab, b_dot * inv_c));
    let qa = vec_dot(q, q);
    if qa.abs() <= COLLISION_EPSILON {
        return None;
    }
    let qb = 2.0 * vec_dot(p, q);
    let qc = vec_dot(p, p) - r * r;
    let discr = qb * qb - 4.0 * qa * qc;
    if !discr.is_finite() || discr < 0.0 {
        return None;
    }
    let sqrt_discr = discr.sqrt();
    let inv_2qa = 0.5 / qa;
    let mut best: Option<(f32, [f32; 3])> = None;
    for &t in &[(-qb - sqrt_discr) * inv_2qa, (-qb + sqrt_discr) * inv_2qa] {
        if !t.is_finite() || t < -RAY_EPSILON || t > max_distance + RAY_EPSILON {
            continue;
        }
        let s = (e + t * b_dot) * inv_c;
        if !(-COLLISION_EPSILON..=1.0 + COLLISION_EPSILON).contains(&s) {
            continue;
        }
        let t_clamped = clamp(t, 0.0, max_distance);
        let point = ray.point_at(t_clamped);
        let axis_point = vec_add(a, vec_scale(ab, clamp(s, 0.0, 1.0)));
        let n = vec_sub(point, axis_point);
        let normal = vec_norm(n).unwrap_or_else(|| {
            let proj = vec_scale(ab, vec_dot(n, ab) * inv_c);
            vec_norm(vec_sub(n, proj)).unwrap_or_else(|| vec_scale(d, -1.0))
        });
        let is_better = match best {
            None => true,
            Some((bt, _)) => t_clamped < bt,
        };
        if is_better {
            best = Some((t_clamped, normal));
        }
    }
    best
}

fn ray_capsule_cap(
    ray: Ray,
    center: [f32; 3],
    r: f32,
    axis_dir: [f32; 3],
    is_a: bool,
    max_distance: f32,
) -> Option<(f32, [f32; 3])> {
    let m = vec_sub(ray.origin, center);
    let bb = vec_dot(m, ray.direction);
    let cc = vec_dot(m, m) - r * r;
    if cc > 0.0 && bb > 0.0 {
        return None;
    }
    let discr = bb * bb - cc;
    if !discr.is_finite() || discr < 0.0 {
        return None;
    }
    let sqrt_discr = discr.sqrt();
    let mut t = -bb - sqrt_discr;
    if t < -RAY_EPSILON {
        t = -bb + sqrt_discr;
    }
    if t < -RAY_EPSILON || t > max_distance + RAY_EPSILON {
        return None;
    }
    let t_clamped = clamp(t, 0.0, max_distance);
    let point = ray.point_at(t_clamped);
    let rel = vec_sub(point, center);
    let along = vec_dot(rel, axis_dir);
    let cap_ok = if is_a {
        along <= COLLISION_EPSILON
    } else {
        along >= -COLLISION_EPSILON
    };
    if !cap_ok {
        return None;
    }
    let normal = vec_norm(rel).unwrap_or_else(|| vec_scale(ray.direction, -1.0));
    Some((t_clamped, normal))
}

fn ray_capsule(
    ray: Ray,
    capsule: Capsule,
    max_distance: f32,
    collider_id: Option<ColliderId>,
    layer: CollisionLayer,
) -> Result<Option<QueryHit>, CollisionError> {
    capsule.validate()?;
    let (a, b, r) = (capsule.a, capsule.b, capsule.radius);
    let origin_f = v3_from(ray.origin);
    let closest_axis = point_segment_closest_f64(origin_f, v3_from(capsule.a), v3_from(capsule.b));
    let radius_f = f64::from(capsule.radius);
    if v3_len_sq(v3_sub(origin_f, closest_axis)) <= radius_f * radius_f {
        return Ok(Some(make_hit(
            0.0,
            ray.origin,
            vec_scale(ray.direction, -1.0),
            collider_id,
            layer,
        )));
    }
    let ab = vec_sub(b, a);
    let ao = vec_sub(ray.origin, a);
    let ab_len2 = vec_dot(ab, ab);
    if !ab_len2.is_finite() {
        return Err(CollisionError::NumericOverflow);
    }
    if ab_len2 <= COLLISION_EPSILON * COLLISION_EPSILON {
        return ray_sphere(
            ray,
            Sphere {
                center: a,
                radius: r,
            },
            max_distance,
            collider_id,
            layer,
        );
    }

    let mut best_t = f32::INFINITY;
    let mut best_normal = [0.0f32; 3];
    let mut found = false;

    if let Some((t, n)) = ray_capsule_cylinder(ray, a, ab, ab_len2, ao, r, max_distance) {
        best_t = t;
        best_normal = n;
        found = true;
    }

    let axis_dir = vec_scale(ab, 1.0 / ab_len2.sqrt());
    for (center, is_a) in [(a, true), (b, false)] {
        if let Some((t, n)) = ray_capsule_cap(ray, center, r, axis_dir, is_a, max_distance) {
            if t < best_t {
                best_t = t;
                best_normal = n;
                found = true;
            }
        }
    }

    if !found {
        if point_capsule_distance_sq(ray.origin, capsule)
            <= (r + COLLISION_EPSILON) * (r + COLLISION_EPSILON)
        {
            let point = ray.origin;
            let normal = capsule_outward_normal(point, capsule)
                .unwrap_or_else(|| vec_scale(ray.direction, -1.0));
            return Ok(Some(make_hit(0.0, point, normal, collider_id, layer)));
        }
        return Ok(None);
    }

    let point = ray.point_at(best_t);
    Ok(Some(make_hit(
        best_t,
        point,
        best_normal,
        collider_id,
        layer,
    )))
}
fn point_segment_closest(point: [f32; 3], a: [f32; 3], b: [f32; 3]) -> ([f32; 3], f32) {
    let ab = vec_sub(b, a);
    let denom = vec_dot(ab, ab);
    let t = if denom <= COLLISION_EPSILON * COLLISION_EPSILON {
        0.0
    } else {
        clamp(vec_dot(vec_sub(point, a), ab) / denom, 0.0, 1.0)
    };
    (vec_add(a, vec_scale(ab, t)), t)
}

fn point_capsule_distance_sq(point: [f32; 3], capsule: Capsule) -> f32 {
    let (closest, _) = point_segment_closest(point, capsule.a, capsule.b);
    vec_len_sq(vec_sub(point, closest))
}

fn capsule_outward_normal(point: [f32; 3], capsule: Capsule) -> Option<[f32; 3]> {
    let (closest, _) = point_segment_closest(point, capsule.a, capsule.b);
    vec_norm(vec_sub(point, closest))
}

fn ray_obb(
    ray: Ray,
    obb: Obb,
    max_distance: f32,
    collider_id: Option<ColliderId>,
    layer: CollisionLayer,
) -> Result<Option<QueryHit>, CollisionError> {
    obb.validate()?;
    let rel = vec_sub(ray.origin, obb.center);
    let local_origin = [
        vec_dot(rel, obb.axes[0]),
        vec_dot(rel, obb.axes[1]),
        vec_dot(rel, obb.axes[2]),
    ];
    let local_dir = [
        vec_dot(ray.direction, obb.axes[0]),
        vec_dot(ray.direction, obb.axes[1]),
        vec_dot(ray.direction, obb.axes[2]),
    ];
    let local_aabb = Aabb {
        min: [
            -obb.half_extents[0],
            -obb.half_extents[1],
            -obb.half_extents[2],
        ],
        max: [
            obb.half_extents[0],
            obb.half_extents[1],
            obb.half_extents[2],
        ],
    };
    // local_dir length should be ~1 for orthonormal axes. But be safe.
    let local_dir_len = vec_len(local_dir);
    if !local_dir_len.is_finite() || local_dir_len <= COLLISION_EPSILON {
        return Err(CollisionError::DegenerateAxes);
    }
    // Scale ray so direction is normalized in local space for consistent t.
    let local_ray_n = Ray {
        origin: local_origin,
        direction: vec_scale(local_dir, 1.0 / local_dir_len),
    };
    // But we need t in world units. local t is in local units; since orthonormal, same scale.
    // However if not orthonormal, we normalized. We'll use local_ray_n and it matches world t.
    let hit = ray_aabb(local_ray_n, local_aabb, max_distance, collider_id, layer)?;
    let Some(hit) = hit else {
        return Ok(None);
    };
    // Transform normal back to world.
    let n_local = hit.normal;
    let world_normal = vec_add(
        vec_add(
            vec_scale(obb.axes[0], n_local[0]),
            vec_scale(obb.axes[1], n_local[1]),
        ),
        vec_scale(obb.axes[2], n_local[2]),
    );
    let world_normal = vec_norm(world_normal).unwrap_or(world_normal);
    let world_point = ray.point_at(hit.t);
    Ok(Some(make_hit(
        hit.t,
        world_point,
        world_normal,
        collider_id,
        layer,
    )))
}

fn ray_shape(
    ray: Ray,
    shape: &Shape,
    max_distance: f32,
    collider_id: Option<ColliderId>,
    layer: CollisionLayer,
) -> Result<Option<QueryHit>, CollisionError> {
    shape.validate()?;
    let hit = match shape {
        Shape::Sphere(s) => ray_sphere(ray, *s, max_distance, collider_id, layer)?,
        Shape::Capsule(s) => ray_capsule(ray, *s, max_distance, collider_id, layer)?,
        Shape::Aabb(s) => ray_aabb(ray, *s, max_distance, collider_id, layer)?,
        Shape::Obb(s) => ray_obb(ray, *s, max_distance, collider_id, layer)?,
    };
    if let Some(hit) = hit {
        let finite = hit.t.is_finite()
            && hit.distance.is_finite()
            && hit.point.iter().all(|v| v.is_finite())
            && hit.normal.iter().all(|v| v.is_finite());
        if !finite {
            return Err(CollisionError::NumericOverflow);
        }
    }
    Ok(hit)
}

/// Raycast a single shape. `direction` is normalized internally; `max_distance` must be > 0.
pub fn raycast_shape(
    origin: [f32; 3],
    direction: [f32; 3],
    max_distance: f32,
    shape: &Shape,
) -> Result<Option<QueryHit>, CollisionError> {
    shape.validate()?;
    let ray = validate_raycast_args(origin, direction, max_distance)?;
    ray_shape(ray, shape, max_distance, None, CollisionLayer(0))
}
/// Find the closest point on a shape to a point.
pub fn closest_point_on_shape(point: [f32; 3], shape: &Shape) -> Result<QueryHit, CollisionError> {
    let point = ensure_finite3(point, "point")?;
    shape.validate()?;
    let (closest, normal) = match shape {
        Shape::Sphere(s) => closest_point_sphere(point, *s),
        Shape::Capsule(s) => closest_point_capsule(point, *s),
        Shape::Aabb(s) => closest_point_aabb(point, *s),
        Shape::Obb(s) => closest_point_obb(point, *s),
    };
    let dist = vec_len(vec_sub(point, closest));
    let normal = vec_norm(normal).unwrap_or([0.0, 1.0, 0.0]);
    let finite = dist.is_finite()
        && closest.iter().all(|v| v.is_finite())
        && normal.iter().all(|v| v.is_finite());
    if !finite {
        return Err(CollisionError::NumericOverflow);
    }
    Ok(QueryHit {
        t: dist,
        distance: dist,
        point: closest,
        normal,
        collider_id: None,
        layer: CollisionLayer(0),
    })
}

fn closest_point_sphere(point: [f32; 3], s: Sphere) -> ([f32; 3], [f32; 3]) {
    let v = vec_sub(point, s.center);
    let d2 = vec_len_sq(v);
    if d2 <= COLLISION_EPSILON * COLLISION_EPSILON || s.radius <= COLLISION_EPSILON {
        let n = [0.0, 1.0, 0.0];
        return (vec_add(s.center, vec_scale(n, s.radius)), n);
    }
    let d = d2.sqrt();
    let n = vec_scale(v, 1.0 / d);
    (vec_add(s.center, vec_scale(n, s.radius)), n)
}

fn closest_point_capsule(point: [f32; 3], c: Capsule) -> ([f32; 3], [f32; 3]) {
    let (seg, _) = point_segment_closest(point, c.a, c.b);
    let v = vec_sub(point, seg);
    let d2 = vec_len_sq(v);
    if d2 <= COLLISION_EPSILON * COLLISION_EPSILON {
        // Point on axis; pick normal perpendicular to capsule axis.
        let axis = vec_sub(c.b, c.a);
        let n = vec_norm(vec_cross(axis, [1.0, 0.0, 0.0]))
            .or_else(|| vec_norm(vec_cross(axis, [0.0, 1.0, 0.0])))
            .unwrap_or([0.0, 1.0, 0.0]);
        return (vec_add(seg, vec_scale(n, c.radius)), n);
    }
    let d = d2.sqrt();
    let n = vec_scale(v, 1.0 / d);
    (vec_add(seg, vec_scale(n, c.radius)), n)
}

fn closest_point_aabb(point: [f32; 3], b: Aabb) -> ([f32; 3], [f32; 3]) {
    let inside = point[0] >= b.min[0]
        && point[0] <= b.max[0]
        && point[1] >= b.min[1]
        && point[1] <= b.max[1]
        && point[2] >= b.min[2]
        && point[2] <= b.max[2];
    if inside {
        // Point inside: closest point lies on the nearest face.
        let mut best_axis = 0usize;
        let mut best_dist = f32::INFINITY;
        let mut best_sign = 1.0f32;
        for axis in 0..3 {
            let dl = point[axis] - b.min[axis];
            let dr = b.max[axis] - point[axis];
            if dl < best_dist {
                best_dist = dl;
                best_axis = axis;
                best_sign = -1.0;
            }
            if dr < best_dist {
                best_dist = dr;
                best_axis = axis;
                best_sign = 1.0;
            }
        }
        let mut closest = point;
        closest[best_axis] = if best_sign > 0.0 {
            b.max[best_axis]
        } else {
            b.min[best_axis]
        };
        let mut n = [0.0f32; 3];
        n[best_axis] = best_sign;
        return (closest, n);
    }
    let closest = [
        clamp(point[0], b.min[0], b.max[0]),
        clamp(point[1], b.min[1], b.max[1]),
        clamp(point[2], b.min[2], b.max[2]),
    ];
    let v = vec_sub(point, closest);
    let d2 = vec_len_sq(v);
    if d2 > 0.0 {
        let d = d2.sqrt();
        let n = vec_scale(v, 1.0 / d);
        return (closest, n);
    }
    // Numerically on the boundary but not strictly inside.
    let mut best_axis = 0usize;
    let mut best_dist = f32::INFINITY;
    let mut best_sign = 1.0f32;
    for axis in 0..3 {
        let dl = (point[axis] - b.min[axis]).abs();
        let dr = (b.max[axis] - point[axis]).abs();
        if dl < best_dist {
            best_dist = dl;
            best_axis = axis;
            best_sign = -1.0;
        }
        if dr < best_dist {
            best_dist = dr;
            best_axis = axis;
            best_sign = 1.0;
        }
    }
    let mut n = [0.0f32; 3];
    n[best_axis] = best_sign;
    (closest, n)
}

fn closest_point_obb(point: [f32; 3], o: Obb) -> ([f32; 3], [f32; 3]) {
    let rel = vec_sub(point, o.center);
    let local = [
        vec_dot(rel, o.axes[0]),
        vec_dot(rel, o.axes[1]),
        vec_dot(rel, o.axes[2]),
    ];
    let inside = local[0].abs() <= o.half_extents[0]
        && local[1].abs() <= o.half_extents[1]
        && local[2].abs() <= o.half_extents[2];
    let to_world = |p: [f32; 3]| -> [f32; 3] {
        vec_add(
            vec_add(
                vec_add(o.center, vec_scale(o.axes[0], p[0])),
                vec_scale(o.axes[1], p[1]),
            ),
            vec_scale(o.axes[2], p[2]),
        )
    };
    if inside {
        let mut best_axis = 0usize;
        let mut best_dist = f32::INFINITY;
        let mut best_sign = 1.0f32;
        for axis in 0..3 {
            let dl = local[axis] + o.half_extents[axis];
            let dr = o.half_extents[axis] - local[axis];
            if dl < best_dist {
                best_dist = dl;
                best_axis = axis;
                best_sign = -1.0;
            }
            if dr < best_dist {
                best_dist = dr;
                best_axis = axis;
                best_sign = 1.0;
            }
        }
        let mut clamped = local;
        clamped[best_axis] = if best_sign > 0.0 {
            o.half_extents[best_axis]
        } else {
            -o.half_extents[best_axis]
        };
        let closest = to_world(clamped);
        let normal = vec_scale(o.axes[best_axis], best_sign);
        return (closest, vec_norm(normal).unwrap_or([0.0, 1.0, 0.0]));
    }
    let clamped = [
        clamp(local[0], -o.half_extents[0], o.half_extents[0]),
        clamp(local[1], -o.half_extents[1], o.half_extents[1]),
        clamp(local[2], -o.half_extents[2], o.half_extents[2]),
    ];
    let closest = to_world(clamped);
    let v = vec_sub(point, closest);
    let d2 = vec_len_sq(v);
    if d2 > 0.0 {
        let d = d2.sqrt();
        return (closest, vec_scale(v, 1.0 / d));
    }
    let mut best_axis = 0usize;
    let mut best_dist = f32::INFINITY;
    let mut best_sign = 1.0f32;
    for axis in 0..3 {
        let dl = (local[axis] + o.half_extents[axis]).abs();
        let dr = (o.half_extents[axis] - local[axis]).abs();
        if dl < best_dist {
            best_dist = dl;
            best_axis = axis;
            best_sign = -1.0;
        }
        if dr < best_dist {
            best_dist = dr;
            best_axis = axis;
            best_sign = 1.0;
        }
    }
    let normal = vec_scale(o.axes[best_axis], best_sign);
    (closest, vec_norm(normal).unwrap_or([0.0, 1.0, 0.0]))
}
fn segment_segment_closest(
    a0: [f32; 3],
    a1: [f32; 3],
    b0: [f32; 3],
    b1: [f32; 3],
) -> ([f32; 3], [f32; 3], f32, f32) {
    let d1 = vec_sub(a1, a0);
    let d2 = vec_sub(b1, b0);
    let r = vec_sub(a0, b0);
    let a = vec_dot(d1, d1);
    let e = vec_dot(d2, d2);
    let f = vec_dot(d2, r);

    let mut s;
    let mut t;
    if a <= COLLISION_EPSILON * COLLISION_EPSILON && e <= COLLISION_EPSILON * COLLISION_EPSILON {
        return (a0, b0, 0.0, 0.0);
    }
    if a <= COLLISION_EPSILON * COLLISION_EPSILON {
        s = 0.0;
        t = clamp(f / e, 0.0, 1.0);
    } else {
        let c = vec_dot(d1, r);
        if e <= COLLISION_EPSILON * COLLISION_EPSILON {
            t = 0.0;
            s = clamp(-c / a, 0.0, 1.0);
        } else {
            let b = vec_dot(d1, d2);
            let denom = a * e - b * b;
            if denom.abs() > COLLISION_EPSILON {
                s = clamp((b * f - c * e) / denom, 0.0, 1.0);
            } else {
                s = 0.0;
            }
            t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = clamp(-c / a, 0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = clamp((b - c) / a, 0.0, 1.0);
            }
        }
    }
    let p = vec_add(a0, vec_scale(d1, s));
    let q = vec_add(b0, vec_scale(d2, t));
    (p, q, s, t)
}

fn point_segment_closest_f64(p: V3, a: V3, b: V3) -> V3 {
    let ab = v3_sub(b, a);
    let denom = v3_len_sq(ab);
    if denom <= 1.0e-30 {
        return a;
    }
    let t = (v3_dot(v3_sub(p, a), ab) / denom).clamp(0.0, 1.0);
    v3_add(a, v3_scale(ab, t))
}

/// Whether a point lies inside or on the boundary of a shape.
pub fn overlap_point_shape(point: [f32; 3], shape: &Shape) -> Result<bool, CollisionError> {
    let point = ensure_finite3(point, "point")?;
    shape.validate()?;
    let p = v3_from(point);
    let eps = f64::from(COLLISION_EPSILON);
    Ok(match shape {
        Shape::Sphere(s) => {
            let d = v3_sub(p, v3_from(s.center));
            v3_len_sq(d) <= (f64::from(s.radius) + eps).powi(2)
        }
        Shape::Capsule(c) => {
            let closest = point_segment_closest_f64(p, v3_from(c.a), v3_from(c.b));
            v3_len_sq(v3_sub(p, closest)) <= (f64::from(c.radius) + eps).powi(2)
        }
        Shape::Aabb(b) => {
            p[0] >= f64::from(b.min[0]) - eps
                && p[0] <= f64::from(b.max[0]) + eps
                && p[1] >= f64::from(b.min[1]) - eps
                && p[1] <= f64::from(b.max[1]) + eps
                && p[2] >= f64::from(b.min[2]) - eps
                && p[2] <= f64::from(b.max[2]) + eps
        }
        Shape::Obb(o) => {
            let rel = v3_sub(p, v3_from(o.center));
            let local = [
                v3_dot(rel, v3_from(o.axes[0])),
                v3_dot(rel, v3_from(o.axes[1])),
                v3_dot(rel, v3_from(o.axes[2])),
            ];
            local[0].abs() <= f64::from(o.half_extents[0]) + eps
                && local[1].abs() <= f64::from(o.half_extents[1]) + eps
                && local[2].abs() <= f64::from(o.half_extents[2]) + eps
        }
    })
}

/// Whether two shapes overlap or touch within [`COLLISION_EPSILON`].
///
/// All shape pairs are resolved through exact convex support queries in f64, so
/// results are symmetric, deterministic and unaffected by f32 intermediate
/// overflow.
pub fn overlap_shapes(a: &Shape, b: &Shape) -> Result<bool, CollisionError> {
    a.validate()?;
    b.validate()?;
    let g = gjk_distance(&ShapeF::from_shape(a), &ShapeF::from_shape(b), v3_zero())?;
    Ok(g.intersects || g.distance <= f64::from(COLLISION_EPSILON))
}
fn aabb_closest_point_to_aabb(a: Aabb, b: Aabb) -> ([f32; 3], [f32; 3]) {
    // Closest pair between two AABBs. If overlapping, clamp to overlap region center-ish.
    let mut pa = [0.0f32; 3];
    let mut pb = [0.0f32; 3];
    for i in 0..3 {
        if a.max[i] < b.min[i] {
            pa[i] = a.max[i];
            pb[i] = b.min[i];
        } else if b.max[i] < a.min[i] {
            pa[i] = a.min[i];
            pb[i] = b.max[i];
        } else {
            // overlap on axis: pick midpoint of overlap
            let lo = a.min[i].max(b.min[i]);
            let hi = a.max[i].min(b.max[i]);
            let v = 0.5 * (lo + hi);
            pa[i] = v;
            pb[i] = v;
        }
    }
    (pa, pb)
}

fn obb_vertices(o: Obb) -> [[f32; 3]; 8] {
    let mut out = [[0.0f32; 3]; 8];
    let mut idx = 0;
    for sx in [-1.0f32, 1.0f32] {
        for sy in [-1.0f32, 1.0f32] {
            for sz in [-1.0f32, 1.0f32] {
                out[idx] = vec_add(
                    vec_add(
                        vec_add(o.center, vec_scale(o.axes[0], sx * o.half_extents[0])),
                        vec_scale(o.axes[1], sy * o.half_extents[1]),
                    ),
                    vec_scale(o.axes[2], sz * o.half_extents[2]),
                );
                idx += 1;
            }
        }
    }
    out
}

fn obb_closest_to_point_obb(obb: Obb, point: [f32; 3]) -> [f32; 3] {
    closest_point_obb(point, obb).0
}

fn closest_points_obb_obb(a: Obb, b: Obb) -> ([f32; 3], [f32; 3]) {
    // Exact for separated/just-touching polyhedra by vertex-face and edge-edge candidates.
    let mut best_d2 = f32::INFINITY;
    let mut best_pa = a.center;
    let mut best_pb = b.center;

    let va = obb_vertices(a);
    let vb = obb_vertices(b);
    // vertices of A against B
    for p in va {
        let q = obb_closest_to_point_obb(b, p);
        let d2 = vec_len_sq(vec_sub(p, q));
        if d2 < best_d2 {
            best_d2 = d2;
            best_pa = p;
            best_pb = q;
        }
    }
    // vertices of B against A
    for p in vb {
        let q = obb_closest_to_point_obb(a, p);
        let d2 = vec_len_sq(vec_sub(p, q));
        if d2 < best_d2 {
            best_d2 = d2;
            best_pa = q;
            best_pb = p;
        }
    }
    // edge-edge
    let edges_a = obb_edges(a);
    let edges_b = obb_edges(b);
    for ea in &edges_a {
        for eb in &edges_b {
            let (pa, pb, _, _) = segment_segment_closest(ea[0], ea[1], eb[0], eb[1]);
            let d2 = vec_len_sq(vec_sub(pa, pb));
            if d2 < best_d2 {
                best_d2 = d2;
                best_pa = pa;
                best_pb = pb;
            }
        }
    }
    // If overlapping, keep a reasonable pair (centers projected) - distance treated as 0.
    if obb_obb_penetration_f64(&ObbF::from_obb(&a), &ObbF::from_obb(&b)).is_some() {
        // pick closest points as same point along separating-minimum? Use centers projection.
        let pa = closest_point_obb(b.center, a).0;
        let pb = closest_point_obb(pa, b).0;
        return (pa, pb);
    }
    (best_pa, best_pb)
}

fn obb_edges(o: Obb) -> [[[f32; 3]; 2]; 12] {
    let v = obb_vertices(o);
    // Vertex ordering from obb_vertices: sx(-1,+1), sy(-1,+1), sz(-1,+1) => index = ((sx_i*2+sy_i)*2+sz_i)
    // indices: 0: - - -, 1: - - +, 2: - + -, 3: - + +, 4: + - -, 5: + - +, 6: + + -, 7: + + +
    [
        [v[0], v[1]],
        [v[2], v[3]],
        [v[4], v[5]],
        [v[6], v[7]], // z edges
        [v[0], v[2]],
        [v[1], v[3]],
        [v[4], v[6]],
        [v[5], v[7]], // y edges
        [v[0], v[4]],
        [v[1], v[5]],
        [v[2], v[6]],
        [v[3], v[7]], // x edges
    ]
}

fn closest_points_aabb_obb(a: Aabb, b: Obb) -> ([f32; 3], [f32; 3]) {
    let a_obb = Obb {
        center: a.center(),
        half_extents: vec_scale(a.extents(), 0.5),
        axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    };
    closest_points_obb_obb(a_obb, b)
}
#[derive(Clone, Copy, Debug, PartialEq)]
/// Closest pair of points between two shapes.
pub struct ClosestPoints {
    /// Closest point on the first shape.
    pub point_a: [f32; 3],
    /// Closest point on the second shape.
    pub point_b: [f32; 3],
    /// Euclidean distance between the two points.
    pub distance: f32,
    /// Normalized direction from A toward B when distance > epsilon, otherwise a stable fallback.
    pub normal: [f32; 3],
}

fn closest_points_result(point_a: [f32; 3], point_b: [f32; 3]) -> ClosestPoints {
    let d = vec_sub(point_b, point_a);
    let dist = vec_len(d);
    let normal = if dist > COLLISION_EPSILON {
        vec_scale(d, 1.0 / dist)
    } else {
        [0.0, 1.0, 0.0]
    };
    ClosestPoints {
        point_a,
        point_b,
        distance: dist,
        normal,
    }
}

fn closest_capsule_aabb(c: Capsule, bb: Aabb) -> ClosestPoints {
    let d = vec_sub(c.b, c.a);
    let f = |t: f32| -> f32 {
        let p = vec_add(c.a, vec_scale(d, t));
        let cp = closest_point_aabb(p, bb).0;
        vec_len_sq(vec_sub(p, cp))
    };
    let mut lo = 0.0f32;
    let mut hi = 1.0f32;
    for _ in 0..48 {
        let m1 = lo + (hi - lo) / 3.0;
        let m2 = hi - (hi - lo) / 3.0;
        if f(m1) > f(m2) {
            lo = m1;
        } else {
            hi = m2;
        }
    }
    let mut best_t = 0.0f32;
    let mut best_d2 = f32::INFINITY;
    for &t in &[0.0f32, 1.0, lo, hi, 0.5 * (lo + hi)] {
        let d2 = f(t);
        if d2 < best_d2 {
            best_d2 = d2;
            best_t = t;
        }
    }
    let pa_seg = vec_add(c.a, vec_scale(d, best_t));
    let pb = closest_point_aabb(pa_seg, bb).0;
    let v = vec_sub(pb, pa_seg);
    let dist = vec_len(v);
    let n = if dist > COLLISION_EPSILON {
        vec_scale(v, 1.0 / dist)
    } else {
        [0.0, 1.0, 0.0]
    };
    closest_points_result(vec_add(pa_seg, vec_scale(n, c.radius)), pb)
}

fn closest_capsule_obb(c: Capsule, o: Obb) -> Result<ClosestPoints, CollisionError> {
    let to_local = |p: [f32; 3]| -> [f32; 3] {
        let rel = vec_sub(p, o.center);
        [
            vec_dot(rel, o.axes[0]),
            vec_dot(rel, o.axes[1]),
            vec_dot(rel, o.axes[2]),
        ]
    };
    let to_world = |p: [f32; 3]| -> [f32; 3] {
        vec_add(
            vec_add(
                vec_add(o.center, vec_scale(o.axes[0], p[0])),
                vec_scale(o.axes[1], p[1]),
            ),
            vec_scale(o.axes[2], p[2]),
        )
    };
    let local_aabb = Aabb {
        min: [-o.half_extents[0], -o.half_extents[1], -o.half_extents[2]],
        max: [o.half_extents[0], o.half_extents[1], o.half_extents[2]],
    };
    let local_capsule = Capsule {
        a: to_local(c.a),
        b: to_local(c.b),
        radius: c.radius,
    };
    let local_res = closest_points_pair(&Shape::Capsule(local_capsule), &Shape::Aabb(local_aabb))?;
    Ok(closest_points_result(
        to_world(local_res.point_a),
        to_world(local_res.point_b),
    ))
}

fn swapped_closest(a: &Shape, b: &Shape) -> Result<ClosestPoints, CollisionError> {
    let r = closest_points_pair(b, a)?;
    Ok(ClosestPoints {
        point_a: r.point_b,
        point_b: r.point_a,
        distance: r.distance,
        normal: vec_scale(r.normal, -1.0),
    })
}

fn closest_points_pair(a: &Shape, b: &Shape) -> Result<ClosestPoints, CollisionError> {
    Ok(match (a, b) {
        (Shape::Sphere(sa), Shape::Sphere(sb)) => {
            let d = vec_sub(sb.center, sa.center);
            let dist = vec_len(d);
            let n = if dist > COLLISION_EPSILON {
                vec_scale(d, 1.0 / dist)
            } else {
                [0.0, 1.0, 0.0]
            };
            closest_points_result(
                vec_add(sa.center, vec_scale(n, sa.radius)),
                vec_sub(sb.center, vec_scale(n, sb.radius)),
            )
        }
        (Shape::Sphere(s), Shape::Aabb(bb)) => {
            let pb = closest_point_aabb(s.center, *bb).0;
            let v = vec_sub(pb, s.center);
            let dist = vec_len(v);
            let n = if dist > COLLISION_EPSILON {
                vec_scale(v, 1.0 / dist)
            } else {
                [0.0, 1.0, 0.0]
            };
            closest_points_result(vec_add(s.center, vec_scale(n, s.radius)), pb)
        }
        (Shape::Sphere(s), Shape::Capsule(c)) => {
            let (seg, _) = point_segment_closest(s.center, c.a, c.b);
            let v = vec_sub(seg, s.center);
            let dist = vec_len(v);
            let n = if dist > COLLISION_EPSILON {
                vec_scale(v, 1.0 / dist)
            } else {
                [0.0, 1.0, 0.0]
            };
            closest_points_result(
                vec_add(s.center, vec_scale(n, s.radius)),
                vec_sub(seg, vec_scale(n, c.radius)),
            )
        }
        (Shape::Sphere(s), Shape::Obb(o)) => {
            let pb = closest_point_obb(s.center, *o).0;
            let v = vec_sub(pb, s.center);
            let dist = vec_len(v);
            let n = if dist > COLLISION_EPSILON {
                vec_scale(v, 1.0 / dist)
            } else {
                [0.0, 1.0, 0.0]
            };
            closest_points_result(vec_add(s.center, vec_scale(n, s.radius)), pb)
        }
        (Shape::Aabb(aa), Shape::Aabb(ab)) => {
            let (pa, pb) = aabb_closest_point_to_aabb(*aa, *ab);
            closest_points_result(pa, pb)
        }
        (Shape::Capsule(ca), Shape::Capsule(cb)) => {
            let (pa_seg, pb_seg, _, _) = segment_segment_closest(ca.a, ca.b, cb.a, cb.b);
            let v = vec_sub(pb_seg, pa_seg);
            let dist = vec_len(v);
            let n = if dist > COLLISION_EPSILON {
                vec_scale(v, 1.0 / dist)
            } else {
                let axis = vec_sub(ca.b, ca.a);
                vec_norm(vec_cross(axis, [1.0, 0.0, 0.0]))
                    .or_else(|| vec_norm(vec_cross(axis, [0.0, 1.0, 0.0])))
                    .unwrap_or([0.0, 1.0, 0.0])
            };
            closest_points_result(
                vec_add(pa_seg, vec_scale(n, ca.radius)),
                vec_sub(pb_seg, vec_scale(n, cb.radius)),
            )
        }
        (Shape::Capsule(c), Shape::Aabb(bb)) => closest_capsule_aabb(*c, *bb),
        (Shape::Capsule(c), Shape::Obb(o)) => closest_capsule_obb(*c, *o)?,
        (Shape::Aabb(aa), Shape::Obb(ob)) => {
            let (pa, pb) = closest_points_aabb_obb(*aa, *ob);
            closest_points_result(pa, pb)
        }
        (Shape::Obb(oa), Shape::Obb(ob)) => {
            let (pa, pb) = closest_points_obb_obb(*oa, *ob);
            closest_points_result(pa, pb)
        }
        (Shape::Aabb(_) | Shape::Capsule(_) | Shape::Obb(_), Shape::Sphere(_))
        | (Shape::Aabb(_) | Shape::Obb(_), Shape::Capsule(_))
        | (Shape::Obb(_), Shape::Aabb(_)) => swapped_closest(a, b)?,
    })
}

/// Compute the closest points between two validated shapes.
///
/// `normal` is the unit direction from `point_a` toward `point_b` when the
/// shapes are separated; for overlapping shapes a finite deterministic fallback
/// is returned. Distances are Euclidean metres.
pub fn closest_points_shapes(a: &Shape, b: &Shape) -> Result<ClosestPoints, CollisionError> {
    a.validate()?;
    b.validate()?;
    let result = closest_points_pair(a, b)?;
    let finite = result.distance.is_finite()
        && result.point_a.iter().all(|v| v.is_finite())
        && result.point_b.iter().all(|v| v.is_finite())
        && result.normal.iter().all(|v| v.is_finite());
    if !finite {
        return Err(CollisionError::NumericOverflow);
    }
    let normal = vec_norm(result.normal).unwrap_or([0.0, 1.0, 0.0]);
    Ok(ClosestPoints {
        point_a: result.point_a,
        point_b: result.point_b,
        distance: result.distance,
        normal,
    })
}
/// Penetration result for a pair of shapes.
///
/// Invariants:
/// - `normal` is a finite unit vector pointing from shape B toward shape A.
/// - `depth > 0` is the minimum translation distance that separates the shapes
///   (within numerical tolerance).
/// - `correction == normal * depth`; translating shape A by `correction`
///   resolves the penetration.
/// - `point_a` and `point_b` are support points on A and B along the penetration
///   normal; `point` is their midpoint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Penetration {
    /// Unit direction from shape B toward shape A.
    pub normal: [f32; 3],
    /// Penetration depth in metres (positive).
    pub depth: f32,
    /// Contact point (midpoint of the support points along the penetration normal).
    pub point: [f32; 3],
    /// Support point on shape A along the penetration normal.
    pub point_a: [f32; 3],
    /// Support point on shape B along the penetration normal.
    pub point_b: [f32; 3],
    /// Minimum translation vector to apply to shape A (`normal * depth`).
    pub correction: [f32; 3],
}

#[derive(Clone, Copy)]
struct ObbF {
    center: V3,
    half: V3,
    axes: [V3; 3],
}

impl ObbF {
    fn from_aabb(aabb: &Aabb) -> Self {
        let min = v3_from(aabb.min);
        let max = v3_from(aabb.max);
        Self {
            center: v3_scale(v3_add(min, max), 0.5),
            half: v3_scale(v3_sub(max, min), 0.5),
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
    }

    fn from_obb(obb: &Obb) -> Self {
        Self {
            center: v3_from(obb.center),
            half: v3_from(obb.half_extents),
            axes: [
                v3_from(obb.axes[0]),
                v3_from(obb.axes[1]),
                v3_from(obb.axes[2]),
            ],
        }
    }

    fn to_local(self, point: V3) -> V3 {
        let rel = v3_sub(point, self.center);
        [
            v3_dot(rel, self.axes[0]),
            v3_dot(rel, self.axes[1]),
            v3_dot(rel, self.axes[2]),
        ]
    }

    fn direction_to_world(&self, local: V3) -> V3 {
        v3_add(
            v3_add(
                v3_scale(self.axes[0], local[0]),
                v3_scale(self.axes[1], local[1]),
            ),
            v3_scale(self.axes[2], local[2]),
        )
    }

    fn to_shape_f(self) -> ShapeF {
        ShapeF::Obb {
            center: self.center,
            half: self.half,
            axes: self.axes,
        }
    }
}

fn segment_segment_closest_f64(a0: V3, a1: V3, b0: V3, b1: V3) -> (V3, V3, f64, f64) {
    let d1 = v3_sub(a1, a0);
    let d2 = v3_sub(b1, b0);
    let r = v3_sub(a0, b0);
    let a = v3_dot(d1, d1);
    let e = v3_dot(d2, d2);
    let f = v3_dot(d2, r);
    let tiny = 1.0e-24;
    let mut s;
    let mut t;
    if a <= tiny && e <= tiny {
        return (a0, b0, 0.0, 0.0);
    }
    if a <= tiny {
        s = 0.0;
        t = if e > tiny {
            (f / e).clamp(0.0, 1.0)
        } else {
            0.0
        };
    } else {
        let c = v3_dot(d1, r);
        if e <= tiny {
            t = 0.0;
            s = (-c / a).clamp(0.0, 1.0);
        } else {
            let b = v3_dot(d1, d2);
            let denom = a * e - b * b;
            if denom.abs() > tiny {
                s = ((b * f - c * e) / denom).clamp(0.0, 1.0);
            } else {
                s = 0.0;
            }
            t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
        }
    }
    let p = v3_add(a0, v3_scale(d1, s));
    let q = v3_add(b0, v3_scale(d2, t));
    (p, q, s, t)
}

fn perpendicular_axis(axis: V3) -> V3 {
    let candidates = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for candidate in candidates {
        if let Some(n) = v3_norm(v3_cross(axis, candidate)) {
            return n;
        }
    }
    [0.0, 1.0, 0.0]
}

fn segment_intersection_normal(a0: V3, a1: V3, b0: V3, b1: V3) -> V3 {
    let axis_a = v3_sub(a1, a0);
    let axis_b = v3_sub(b1, b0);
    if let Some(n) = v3_norm(v3_cross(axis_a, axis_b)) {
        return n;
    }
    let axis = if v3_len_sq(axis_a) > 1.0e-24 {
        axis_a
    } else if v3_len_sq(axis_b) > 1.0e-24 {
        axis_b
    } else {
        v3_zero()
    };
    if let Some(n) = v3_norm(axis) {
        return perpendicular_axis(n);
    }
    let ca = v3_scale(v3_add(a0, a1), 0.5);
    let cb = v3_scale(v3_add(b0, b1), 0.5);
    v3_norm(v3_sub(ca, cb)).unwrap_or([0.0, 1.0, 0.0])
}

fn capsule_capsule_penetration_f64(
    a0: V3,
    a1: V3,
    radius_a: f64,
    b0: V3,
    b1: V3,
    radius_b: f64,
) -> Option<(V3, f64)> {
    let radius_sum = radius_a + radius_b;
    if radius_sum <= 0.0 {
        return None;
    }
    let (pa, pb, _, _) = segment_segment_closest_f64(a0, a1, b0, b1);
    let diff = v3_sub(pa, pb);
    let dist = v3_len(diff);
    if dist >= radius_sum {
        return None;
    }
    let depth = radius_sum - dist;
    let normal = if dist > 1.0e-12 {
        v3_scale(diff, 1.0 / dist)
    } else {
        segment_intersection_normal(a0, a1, b0, b1)
    };
    Some((normal, depth))
}

fn segment_box_sat_local(a: V3, b: V3, half: V3) -> Option<(V3, f64)> {
    let mid = v3_scale(v3_add(a, b), 0.5);
    let half_seg = v3_scale(v3_sub(b, a), 0.5);
    let box_axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let candidates = [
        box_axes[0],
        box_axes[1],
        box_axes[2],
        v3_cross(half_seg, box_axes[0]),
        v3_cross(half_seg, box_axes[1]),
        v3_cross(half_seg, box_axes[2]),
    ];
    let mut best: Option<(V3, f64)> = None;
    for axis in candidates {
        let len = v3_len(axis);
        if len <= 1.0e-9 {
            continue;
        }
        let n = v3_scale(axis, 1.0 / len);
        let rs = v3_dot(half_seg, n).abs();
        let rb = half[0] * n[0].abs() + half[1] * n[1].abs() + half[2] * n[2].abs();
        let s = v3_dot(mid, n);
        let overlap = rs + rb - s.abs();
        if overlap < -1.0e-6 {
            return None;
        }
        let depth = overlap.max(0.0);
        let dir = if s >= 0.0 { n } else { v3_neg(n) };
        let replace = match best {
            None => true,
            Some((_, best_depth)) => depth < best_depth - 1.0e-9 * best_depth.abs().max(1.0),
        };
        if replace {
            best = Some((dir, depth));
        }
    }
    best
}

fn segment_box_penetration_f64(
    a0: V3,
    a1: V3,
    radius: f64,
    boxf: &ObbF,
) -> Result<Option<(V3, f64)>, CollisionError> {
    let segment_shape = ShapeF::Capsule {
        a: a0,
        b: a1,
        radius: 0.0,
    };
    let box_shape = boxf.to_shape_f();
    let g = gjk_distance(&segment_shape, &box_shape, v3_zero())?;
    if g.intersects || g.distance <= 1.0e-7 {
        let local_a = boxf.to_local(a0);
        let local_b = boxf.to_local(a1);
        if let Some((normal_local, depth_seg)) = segment_box_sat_local(local_a, local_b, boxf.half)
        {
            let normal_world =
                v3_norm(boxf.direction_to_world(normal_local)).unwrap_or([0.0, 1.0, 0.0]);
            let depth = depth_seg + radius;
            if depth <= 0.0 {
                return Ok(None);
            }
            return Ok(Some((normal_world, depth)));
        }
        let mut normal = v3_norm(v3_sub(g.point_a, g.point_b));
        if normal.is_none() {
            normal = v3_norm(v3_neg(g.normal_a_to_b));
        }
        let normal = normal.unwrap_or([0.0, 1.0, 0.0]);
        let depth = radius - g.distance;
        if depth <= 0.0 {
            return Ok(None);
        }
        return Ok(Some((normal, depth)));
    }
    let distance = g.distance;
    if radius <= distance {
        return Ok(None);
    }
    let normal = v3_norm(v3_sub(g.point_a, g.point_b))
        .or_else(|| v3_norm(v3_neg(g.normal_a_to_b)))
        .unwrap_or([0.0, 1.0, 0.0]);
    let depth = radius - distance;
    if depth <= 0.0 {
        return Ok(None);
    }
    Ok(Some((normal, depth)))
}

fn obb_obb_penetration_f64(a: &ObbF, b: &ObbF) -> Option<(V3, f64)> {
    let mut axes = [[0.0f64; 3]; 15];
    axes[0] = a.axes[0];
    axes[1] = a.axes[1];
    axes[2] = a.axes[2];
    axes[3] = b.axes[0];
    axes[4] = b.axes[1];
    axes[5] = b.axes[2];
    let mut idx = 6usize;
    for i in 0..3 {
        for j in 0..3 {
            axes[idx] = v3_cross(a.axes[i], b.axes[j]);
            idx += 1;
        }
    }
    let diff = v3_sub(a.center, b.center);
    let mut best: Option<(V3, f64)> = None;
    for axis in axes {
        let len = v3_len(axis);
        if len <= 1.0e-9 {
            continue;
        }
        let n = v3_scale(axis, 1.0 / len);
        let ra = a.half[0] * v3_dot(a.axes[0], n).abs()
            + a.half[1] * v3_dot(a.axes[1], n).abs()
            + a.half[2] * v3_dot(a.axes[2], n).abs();
        let rb = b.half[0] * v3_dot(b.axes[0], n).abs()
            + b.half[1] * v3_dot(b.axes[1], n).abs()
            + b.half[2] * v3_dot(b.axes[2], n).abs();
        let s = v3_dot(diff, n);
        let overlap = ra + rb - s.abs();
        if overlap < 0.0 {
            return None;
        }
        let dir = if s >= 0.0 { n } else { v3_neg(n) };
        let replace = match best {
            None => true,
            Some((_, best_depth)) => overlap < best_depth - 1.0e-9 * best_depth.abs().max(1.0),
        };
        if replace {
            best = Some((dir, overlap));
        }
    }
    best
}

fn capsule_parts(shape: &Shape) -> Option<(V3, V3, f64)> {
    match shape {
        Shape::Sphere(s) => {
            let c = v3_from(s.center);
            Some((c, c, f64::from(s.radius)))
        }
        Shape::Capsule(c) => Some((v3_from(c.a), v3_from(c.b), f64::from(c.radius))),
        Shape::Aabb(_) | Shape::Obb(_) => None,
    }
}

fn box_part(shape: &Shape) -> Option<ObbF> {
    match shape {
        Shape::Aabb(aabb) => Some(ObbF::from_aabb(aabb)),
        Shape::Obb(obb) => Some(ObbF::from_obb(obb)),
        Shape::Sphere(_) | Shape::Capsule(_) => None,
    }
}

fn penetration_pair_raw(a: &Shape, b: &Shape) -> Result<Option<(V3, f64)>, CollisionError> {
    if let (Some((a0, a1, ar)), Some((b0, b1, br))) = (capsule_parts(a), capsule_parts(b)) {
        return Ok(capsule_capsule_penetration_f64(a0, a1, ar, b0, b1, br));
    }
    if let (Some((a0, a1, ar)), Some(box_b)) = (capsule_parts(a), box_part(b)) {
        return segment_box_penetration_f64(a0, a1, ar, &box_b);
    }
    if let (Some(box_a), Some((b0, b1, br))) = (box_part(a), capsule_parts(b)) {
        let raw = segment_box_penetration_f64(b0, b1, br, &box_a)?;
        return Ok(raw.map(|(normal, depth)| (v3_neg(normal), depth)));
    }
    if let (Some(box_a), Some(box_b)) = (box_part(a), box_part(b)) {
        return Ok(obb_obb_penetration_f64(&box_a, &box_b));
    }
    Ok(None)
}

fn build_penetration(
    a: &Shape,
    b: &Shape,
    normal: V3,
    depth: f64,
) -> Result<Option<Penetration>, CollisionError> {
    let normal = v3_norm(normal);
    let Some(normal) = normal else {
        return Ok(None);
    };
    if !depth.is_finite() || depth <= 0.0 {
        return Ok(None);
    }
    let depth = f32_checked(depth)?;
    let shape_a = ShapeF::from_shape(a);
    let shape_b = ShapeF::from_shape(b);
    let point_a = shape_a.support(v3_neg(normal));
    let point_b = shape_b.support(normal);
    let point = v3_scale(v3_add(point_a, point_b), 0.5);
    let point_a = v3_to_f32(point_a)?;
    let point_b = v3_to_f32(point_b)?;
    let point = v3_to_f32(point)?;
    let normal = v3_to_f32(normal)?;
    let normal = vec_norm(normal).ok_or(CollisionError::NumericOverflow)?;
    let correction = vec_scale(normal, depth);
    if !correction.iter().all(|v| v.is_finite()) {
        return Err(CollisionError::NumericOverflow);
    }
    Ok(Some(Penetration {
        normal,
        depth,
        point,
        point_a,
        point_b,
        correction,
    }))
}

fn compute_penetration_internal(
    a: &Shape,
    b: &Shape,
) -> Result<Option<Penetration>, CollisionError> {
    let Some((normal, depth)) = penetration_pair_raw(a, b)? else {
        return Ok(None);
    };
    if !v3_is_finite(normal) {
        return Ok(None);
    }
    build_penetration(a, b, normal, depth)
}

/// Resolve penetration between two shapes, moving shape `a` out of shape `b`.
///
/// Returns `None` when the shapes are separated or touch within
/// [`COLLISION_EPSILON`]. `normal` points from `b` toward `a`; applying
/// `correction` (equal to `normal * depth`) to `a` separates them.
pub fn resolve_penetration(a: &Shape, b: &Shape) -> Result<Option<Penetration>, CollisionError> {
    a.validate()?;
    b.validate()?;
    let Some(penetration) = compute_penetration_internal(a, b)? else {
        return Ok(None);
    };
    if penetration.depth <= COLLISION_EPSILON {
        return Ok(None);
    }
    Ok(Some(penetration))
}

const SWEEP_MAX_ITERATIONS: usize = 96;
const SWEEP_CONTACT_TOLERANCE: f64 = 1.0e-6;

fn sweep_start_hit(
    moving: &Shape,
    target: &Shape,
    dir: V3,
    g: &GjkResult,
) -> Result<Option<SweepHit>, CollisionError> {
    let mut normal_f64 = None;
    let mut penetration_point = None;
    if let Some(penetration) = compute_penetration_internal(moving, target)? {
        normal_f64 = Some(v3_from(penetration.normal));
        penetration_point = Some(v3_from(penetration.point_a));
    }
    if normal_f64.is_none() {
        if let Some(n) = v3_norm(v3_neg(g.normal_a_to_b)) {
            normal_f64 = Some(n);
        } else if let Some(n) = v3_norm(v3_sub(g.point_a, g.point_b)) {
            normal_f64 = Some(n);
        } else if let Some(n) = v3_norm(v3_neg(dir)) {
            normal_f64 = Some(n);
        }
    }
    let normal_v = normal_f64.unwrap_or([0.0, 1.0, 0.0]);
    let normal = v3_to_f32(v3_norm(normal_v).unwrap_or([0.0, 1.0, 0.0]))?;
    let normal = vec_norm(normal).ok_or(CollisionError::NumericOverflow)?;
    let point_f64 = if let Some(point) = penetration_point {
        point
    } else if g.distance > 1.0e-9 {
        g.point_a
    } else {
        let shape_a = ShapeF::from_shape(moving);
        shape_a.support(v3_neg(v3_from(normal)))
    };
    let point = v3_to_f32(point_f64)?;
    Ok(Some(SweepHit {
        toi: 0.0,
        point,
        normal,
        collider_id: None,
        layer: CollisionLayer(0),
    }))
}

struct SweepContext<'a> {
    moving: &'a Shape,
    target: &'a Shape,
    dir: V3,
    shape_a: ShapeF,
    shape_b: ShapeF,
    max_distance: f64,
}

impl SweepContext<'_> {
    fn contact_hit(
        &self,
        point_f64: V3,
        last_normal_a_to_b: V3,
        local_normal: Option<V3>,
        toi: f32,
    ) -> Result<SweepHit, CollisionError> {
        let mut normal_v = v3_norm(v3_neg(last_normal_a_to_b));
        if normal_v.is_none() {
            normal_v = local_normal.and_then(v3_norm);
        }
        if normal_v.is_none() {
            if let Some(penetration) = compute_penetration_internal(self.moving, self.target)? {
                normal_v = Some(v3_from(penetration.normal));
            }
        }
        let normal_v =
            normal_v.unwrap_or_else(|| v3_norm(v3_neg(self.dir)).unwrap_or([0.0, 1.0, 0.0]));
        let normal = v3_to_f32(v3_norm(normal_v).unwrap_or([0.0, 1.0, 0.0]))?;
        let normal = vec_norm(normal).ok_or(CollisionError::NumericOverflow)?;
        let point = v3_to_f32(point_f64)?;
        if !toi.is_finite() {
            return Err(CollisionError::NumericOverflow);
        }
        Ok(SweepHit {
            toi,
            point,
            normal,
            collider_id: None,
            layer: CollisionLayer(0),
        })
    }

    fn end_contact(
        &self,
        remaining: f64,
        last_normal_a_to_b: V3,
        last_point_a: V3,
    ) -> Result<Option<SweepHit>, CollisionError> {
        let end_offset = v3_scale(self.dir, self.max_distance);
        let g_end = gjk_distance(&self.shape_a, &self.shape_b, end_offset)?;
        if !g_end.intersects && g_end.distance > SWEEP_CONTACT_TOLERANCE {
            return Ok(None);
        }
        let point_f64 = if g_end.intersects {
            v3_add(last_point_a, v3_scale(self.dir, remaining))
        } else {
            g_end.point_a
        };
        let local_normal = if g_end.intersects {
            None
        } else {
            Some(v3_sub(g_end.point_a, g_end.point_b))
        };
        Ok(Some(self.contact_hit(
            point_f64,
            last_normal_a_to_b,
            local_normal,
            1.0,
        )?))
    }

    fn cast(&self, start: &GjkResult) -> Result<Option<SweepHit>, CollisionError> {
        let mut traveled = 0.0f64;
        let mut last_normal_a_to_b = start.normal_a_to_b;
        let mut last_point_a = start.point_a;
        for _ in 0..SWEEP_MAX_ITERATIONS {
            let offset = v3_scale(self.dir, traveled);
            let g = gjk_distance(&self.shape_a, &self.shape_b, offset)?;
            if !v3_is_finite(g.point_a) || !v3_is_finite(g.point_b) {
                return Err(CollisionError::NumericOverflow);
            }
            if !g.intersects && g.distance > SWEEP_CONTACT_TOLERANCE {
                last_normal_a_to_b = g.normal_a_to_b;
                last_point_a = g.point_a;
            }
            if g.intersects || g.distance <= SWEEP_CONTACT_TOLERANCE {
                let point_f64 = if g.intersects {
                    last_point_a
                } else {
                    g.point_a
                };
                let local_normal = if g.intersects {
                    None
                } else {
                    Some(v3_sub(g.point_a, g.point_b))
                };
                let toi = (traveled / self.max_distance).clamp(0.0, 1.0) as f32;
                return Ok(Some(self.contact_hit(
                    point_f64,
                    last_normal_a_to_b,
                    local_normal,
                    toi,
                )?));
            }
            let rate = v3_dot(self.dir, g.normal_a_to_b);
            let remaining = self.max_distance - traveled;
            if rate <= 0.0 || remaining <= 0.0 {
                return Ok(None);
            }
            let step = g.distance / rate;
            if !step.is_finite() {
                return Err(CollisionError::NumericOverflow);
            }
            if step >= remaining {
                return self.end_contact(remaining, last_normal_a_to_b, last_point_a);
            }
            last_point_a = v3_add(last_point_a, v3_scale(self.dir, step));
            traveled += step;
        }
        // Budget exhausted (pathological grazing geometry): return the conservative
        // lower-bound TOI reached so far, which by construction cannot tunnel.
        let toi = (traveled / self.max_distance).clamp(0.0, 1.0) as f32;
        Ok(Some(self.contact_hit(
            last_point_a,
            last_normal_a_to_b,
            None,
            toi,
        )?))
    }
}

/// Sweep a convex shape against a static shape without tunneling.
///
/// Uses conservative advancement over exact GJK distances: every step advances
/// only to the point where the previous separating plane closes, so movement
/// cannot pass through arbitrarily thin targets regardless of `max_distance`.
/// Returns TOI in `[0, 1]` as a fraction of `max_distance` along the normalized
/// `direction`, with `normal` pointing away from the static target and `point`
/// on the moving shape at the time of impact. Starting overlap returns `toi = 0`.
pub fn sweep_shape(
    moving: &Shape,
    direction: [f32; 3],
    max_distance: f32,
    target: &Shape,
) -> Result<Option<SweepHit>, CollisionError> {
    moving.validate()?;
    target.validate()?;
    let dir_f32 = normalize_direction(direction, "sweep.direction")?;
    let max_distance = validate_max_distance(max_distance, "sweep.max_distance")?;
    let _ = checked_translate_shape(moving, checked_scaled_direction(dir_f32, max_distance)?)?;
    let shape_a = ShapeF::from_shape(moving);
    let shape_b = ShapeF::from_shape(target);
    let dir = v3_from(dir_f32);
    let start = gjk_distance(&shape_a, &shape_b, v3_zero())?;
    if start.intersects || start.distance <= f64::from(COLLISION_EPSILON) {
        return sweep_start_hit(moving, target, dir, &start);
    }
    let context = SweepContext {
        moving,
        target,
        dir,
        shape_a,
        shape_b,
        max_distance: f64::from(max_distance),
    };
    context.cast(&start)
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// Kind of collider rigid-body motion.
pub enum ColliderKind {
    /// Immovable static collider.
    Static,
    /// Moved kinematically by gameplay code.
    Kinematic,
}

#[derive(Clone, Debug, PartialEq)]
/// Collider entry stored in a collision world.
pub struct Collider {
    /// Unique collider identifier.
    pub id: ColliderId,
    /// Collision shape.
    pub shape: Shape,
    /// Collision layer and mask filter.
    pub filter: CollisionFilter,
    /// Collider motion kind.
    pub kind: ColliderKind,
    /// Whether the collider participates in queries.
    pub enabled: bool,
}

/// Upper bound for penetration solver correction passes.
pub const MAX_PENETRATION_ITERATIONS: u32 = 32;

/// Configuration for deterministic world penetration resolution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PenetrationSolverConfig {
    /// Maximum number of correction passes (1..=`MAX_PENETRATION_ITERATIONS`).
    pub max_iterations: u32,
    /// Residual penetration depth treated as resolved (finite, >= 0).
    pub tolerance: f32,
    /// Maximum total correction magnitude in metres (finite, > 0).
    pub max_correction: f32,
}

impl Default for PenetrationSolverConfig {
    fn default() -> Self {
        Self {
            max_iterations: 8,
            tolerance: COLLISION_EPSILON,
            max_correction: 1_000_000.0,
        }
    }
}

impl PenetrationSolverConfig {
    /// Validate configuration limits and finiteness.
    pub fn validate(&self) -> Result<(), CollisionError> {
        if self.max_iterations == 0 || self.max_iterations > MAX_PENETRATION_ITERATIONS {
            return Err(CollisionError::InvalidParameter(
                "penetration.max_iterations",
            ));
        }
        let tolerance = ensure_finite(self.tolerance, "penetration.tolerance")?;
        if tolerance < 0.0 {
            return Err(CollisionError::InvalidParameter("penetration.tolerance"));
        }
        let max_correction = ensure_finite(self.max_correction, "penetration.max_correction")?;
        if max_correction <= 0.0 {
            return Err(CollisionError::InvalidParameter(
                "penetration.max_correction",
            ));
        }
        Ok(())
    }
}

/// One penetration contact produced while resolving a shape against a world.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PenetrationContact {
    /// Identifier of the contacted collider.
    pub collider_id: ColliderId,
    /// Layer of the contacted collider.
    pub layer: CollisionLayer,
    /// Unit normal pointing away from the collider toward the query shape.
    pub normal: [f32; 3],
    /// Penetration depth measured for this contact in metres.
    pub depth: f32,
    /// Contact point (midpoint of the support points along the normal).
    pub point: [f32; 3],
}

/// Deterministic result of resolving a query shape against a world.
#[derive(Clone, Debug, PartialEq)]
pub struct PenetrationResponse {
    /// Accumulated translation applied to the query shape from its input pose.
    pub correction: [f32; 3],
    /// Query shape after applying `correction`.
    pub shape: Shape,
    /// Whether no residual penetration above tolerance remains.
    pub resolved: bool,
    /// Number of correction passes completed (`<= config.max_iterations`).
    pub iterations: u32,
    /// Contacts from the latest resolution/verification pass, sorted by `ColliderId`.
    pub contacts: Vec<PenetrationContact>,
}

#[derive(Clone, Debug, Default, PartialEq)]
/// Deterministic bounded registry of colliders keyed by identifier.
pub struct CollisionWorld {
    colliders: BTreeMap<u32, Collider>,
}

impl CollisionWorld {
    #[must_use]
    /// Create an empty collision world.
    pub fn new() -> Self {
        Self {
            colliders: BTreeMap::new(),
        }
    }

    #[must_use]
    /// Number of registered colliders.
    pub fn len(&self) -> usize {
        self.colliders.len()
    }

    #[must_use]
    /// Whether the collision world has no colliders.
    pub fn is_empty(&self) -> bool {
        self.colliders.is_empty()
    }

    /// Validate and insert a collider, returning its identifier.
    ///
    /// Failed validation, duplicate ids and limit errors leave the world
    /// unchanged. Duplicate ids are reported before the capacity limit.
    pub fn insert(&mut self, collider: Collider) -> Result<ColliderId, CollisionError> {
        collider.shape.validate()?;
        let _ = checked_bounding_aabb(&collider.shape)?;
        let id = collider.id;
        if self.colliders.contains_key(&id.0) {
            return Err(CollisionError::DuplicateCollider(id));
        }
        if self.colliders.len() >= MAX_COLLIDERS {
            return Err(CollisionError::TooManyColliders {
                limit: MAX_COLLIDERS,
            });
        }
        self.colliders.insert(id.0, collider);
        Ok(id)
    }

    /// Remove a collider by identifier and return it.
    pub fn remove(&mut self, id: ColliderId) -> Result<Collider, CollisionError> {
        self.colliders
            .remove(&id.0)
            .ok_or(CollisionError::UnknownCollider(id))
    }

    /// Look up a collider by identifier.
    pub fn get(&self, id: ColliderId) -> Option<&Collider> {
        self.colliders.get(&id.0)
    }

    /// Look up a collider mutably by identifier.
    ///
    /// Direct field mutation bypasses validation; prefer [`Self::update_shape`]
    /// and the other checked mutators so stored shapes remain valid.
    pub fn get_mut(&mut self, id: ColliderId) -> Option<&mut Collider> {
        self.colliders.get_mut(&id.0)
    }

    /// Replace the shape of an existing collider after validation.
    ///
    /// Validation and lookup happen before any mutation, so failed updates are
    /// transactional.
    pub fn update_shape(&mut self, id: ColliderId, shape: Shape) -> Result<(), CollisionError> {
        shape.validate()?;
        let _ = checked_bounding_aabb(&shape)?;
        let c = self
            .colliders
            .get_mut(&id.0)
            .ok_or(CollisionError::UnknownCollider(id))?;
        c.shape = shape;
        Ok(())
    }

    /// Replace the collision filter of an existing collider.
    pub fn update_filter(
        &mut self,
        id: ColliderId,
        filter: CollisionFilter,
    ) -> Result<(), CollisionError> {
        let c = self
            .colliders
            .get_mut(&id.0)
            .ok_or(CollisionError::UnknownCollider(id))?;
        c.filter = filter;
        Ok(())
    }

    /// Enable or disable an existing collider.
    pub fn set_enabled(&mut self, id: ColliderId, enabled: bool) -> Result<(), CollisionError> {
        let c = self
            .colliders
            .get_mut(&id.0)
            .ok_or(CollisionError::UnknownCollider(id))?;
        c.enabled = enabled;
        Ok(())
    }

    /// Remove all colliders.
    pub fn clear(&mut self) {
        self.colliders.clear();
    }

    /// Iterate over colliders in ascending identifier order.
    pub fn iter(&self) -> impl Iterator<Item = &Collider> {
        self.colliders.values()
    }

    fn broadphase_aabb(
        &self,
        query_aabb: Aabb,
        filter: CollisionFilter,
    ) -> impl Iterator<Item = &Collider> + '_ {
        self.colliders.values().filter(move |c| {
            c.enabled
                && filter.should_collide(c.filter)
                && query_aabb.intersects(&c.shape.bounding_aabb())
        })
    }

    /// Raycast world. Returns hits sorted by `(t, ColliderId)`.
    pub fn raycast(
        &self,
        origin: [f32; 3],
        direction: [f32; 3],
        max_distance: f32,
        filter: CollisionFilter,
    ) -> Result<Vec<QueryHit>, CollisionError> {
        let ray = validate_raycast_args(origin, direction, max_distance)?;
        // Broadphase: ray AABB over segment.
        let end = ray.point_at(max_distance);
        if !end.iter().all(|v| v.is_finite()) {
            return Err(CollisionError::NumericOverflow);
        }
        let query_aabb = Aabb {
            min: vec_min(ray.origin, end),
            max: vec_max(ray.origin, end),
        };
        let mut hits: Vec<QueryHit> = Vec::new();
        for c in self.broadphase_aabb(query_aabb, filter) {
            if let Some(mut hit) =
                ray_shape(ray, &c.shape, max_distance, Some(c.id), c.filter.layer)?
            {
                hit.collider_id = Some(c.id);
                hit.layer = c.filter.layer;
                hits.push(hit);
            }
        }
        hits.sort_by(|a, b| {
            a.t.partial_cmp(&b.t)
                .unwrap_or(core::cmp::Ordering::Equal)
                .then_with(|| {
                    a.collider_id
                        .unwrap_or(ColliderId(u32::MAX))
                        .cmp(&b.collider_id.unwrap_or(ColliderId(u32::MAX)))
                })
        });
        Ok(hits)
    }

    /// First hit by `(t, ColliderId)`.
    pub fn raycast_first(
        &self,
        origin: [f32; 3],
        direction: [f32; 3],
        max_distance: f32,
        filter: CollisionFilter,
    ) -> Result<Option<QueryHit>, CollisionError> {
        let hits = self.raycast(origin, direction, max_distance, filter)?;
        Ok(hits.into_iter().next())
    }

    /// Overlap a shape against the world. Returns collider ids sorted.
    pub fn overlap_shape(
        &self,
        shape: &Shape,
        filter: CollisionFilter,
    ) -> Result<Vec<ColliderId>, CollisionError> {
        shape.validate()?;
        let query_aabb = checked_bounding_aabb(shape)?;
        let mut out: Vec<ColliderId> = Vec::new();
        for c in self.broadphase_aabb(query_aabb, filter) {
            if overlap_shapes(shape, &c.shape)? {
                out.push(c.id);
            }
        }
        out.sort();
        out.dedup();
        Ok(out)
    }

    /// Sweep a shape against world. Returns hits sorted by `(toi, ColliderId)`.
    pub fn sweep(
        &self,
        shape: &Shape,
        direction: [f32; 3],
        max_distance: f32,
        filter: CollisionFilter,
    ) -> Result<Vec<SweepHit>, CollisionError> {
        shape.validate()?;
        let dir = normalize_direction(direction, "sweep.direction")?;
        let max_distance = validate_max_distance(max_distance, "sweep.max_distance")?;
        let delta = checked_scaled_direction(dir, max_distance)?;
        let start_aabb = checked_bounding_aabb(shape)?;
        let end_shape = checked_translate_shape(shape, delta)?;
        let end_aabb = checked_bounding_aabb(&end_shape)?;
        let query_aabb = Aabb {
            min: vec_min(start_aabb.min, end_aabb.min),
            max: vec_max(start_aabb.max, end_aabb.max),
        };

        let mut hits: Vec<SweepHit> = Vec::new();
        for c in self.broadphase_aabb(query_aabb, filter) {
            if let Some(mut hit) = sweep_shape(shape, dir, max_distance, &c.shape)? {
                hit.collider_id = Some(c.id);
                hit.layer = c.filter.layer;
                hits.push(hit);
            }
        }
        hits.sort_by(|a, b| {
            a.toi
                .partial_cmp(&b.toi)
                .unwrap_or(core::cmp::Ordering::Equal)
                .then_with(|| {
                    a.collider_id
                        .unwrap_or(ColliderId(u32::MAX))
                        .cmp(&b.collider_id.unwrap_or(ColliderId(u32::MAX)))
                })
        });
        Ok(hits)
    }

    /// Return the closest sweep hit among all matching colliders, if any.
    pub fn sweep_first(
        &self,
        shape: &Shape,
        direction: [f32; 3],
        max_distance: f32,
        filter: CollisionFilter,
    ) -> Result<Option<SweepHit>, CollisionError> {
        let hits = self.sweep(shape, direction, max_distance, filter)?;
        Ok(hits.into_iter().next())
    }

    /// Resolve penetrations of a query shape against this world with default settings.
    ///
    /// Colliders are visited in ascending `ColliderId` order each pass; corrections
    /// are applied to a local copy of the query shape and never mutate the world.
    /// See [`PenetrationSolverConfig`] and [`PenetrationResponse`] for limits and
    /// determinism guarantees.
    pub fn resolve_penetration(
        &self,
        shape: &Shape,
        filter: CollisionFilter,
    ) -> Result<PenetrationResponse, CollisionError> {
        self.resolve_penetration_with_config(shape, filter, PenetrationSolverConfig::default())
    }

    /// Resolve penetrations of a query shape against this world with explicit settings.
    ///
    /// The solver performs at most `config.max_iterations` correction passes plus
    /// one bounded verification pass, applies at most `config.max_correction`
    /// metres of total correction, and reports residual overlap through
    /// `resolved = false` instead of looping or returning non-finite values.
    pub fn resolve_penetration_with_config(
        &self,
        shape: &Shape,
        filter: CollisionFilter,
        config: PenetrationSolverConfig,
    ) -> Result<PenetrationResponse, CollisionError> {
        shape.validate()?;
        config.validate()?;
        let max_passes = config.max_iterations as usize;
        let tolerance = f64::from(config.tolerance);
        let max_correction = f64::from(config.max_correction);
        let mut current = *shape;
        let mut total = [0.0f32; 3];
        let mut contacts: Vec<PenetrationContact> = Vec::new();
        let mut resolved = false;
        let mut iterations = 0u32;
        for pass in 0..=max_passes {
            let query_aabb = checked_bounding_aabb(&current)?;
            let verify_only = pass == max_passes;
            let mut pass_contacts: Vec<PenetrationContact> = Vec::new();
            let mut limit_hit = false;
            for collider in self.broadphase_aabb(query_aabb, filter) {
                collider.shape.validate()?;
                let Some(penetration) = compute_penetration_internal(&current, &collider.shape)?
                else {
                    continue;
                };
                if f64::from(penetration.depth) <= tolerance {
                    continue;
                }
                let contact = PenetrationContact {
                    collider_id: collider.id,
                    layer: collider.filter.layer,
                    normal: penetration.normal,
                    depth: penetration.depth,
                    point: penetration.point,
                };
                if verify_only {
                    pass_contacts.push(contact);
                    continue;
                }
                let candidate = [
                    total[0] + penetration.correction[0],
                    total[1] + penetration.correction[1],
                    total[2] + penetration.correction[2],
                ];
                if !candidate.iter().all(|v| v.is_finite()) {
                    return Err(CollisionError::NumericOverflow);
                }
                let candidate_len = v3_len(v3_from(candidate));
                if !candidate_len.is_finite() {
                    return Err(CollisionError::NumericOverflow);
                }
                if candidate_len > max_correction {
                    limit_hit = true;
                    break;
                }
                current = checked_translate_shape(&current, penetration.correction)?;
                total = candidate;
                pass_contacts.push(contact);
            }
            if verify_only {
                let clean = pass_contacts.is_empty();
                if !clean {
                    contacts = pass_contacts;
                }
                resolved = clean && !limit_hit;
                break;
            }
            if limit_hit {
                if !pass_contacts.is_empty() {
                    contacts = pass_contacts;
                    iterations = (pass + 1) as u32;
                }
                resolved = false;
                break;
            }
            if pass_contacts.is_empty() {
                resolved = true;
                break;
            }
            contacts = pass_contacts;
            iterations = (pass + 1) as u32;
        }
        Ok(PenetrationResponse {
            correction: total,
            shape: current,
            resolved,
            iterations,
            contacts,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    fn v_approx(a: [f32; 3], b: [f32; 3], eps: f32) -> bool {
        approx(a[0], b[0], eps) && approx(a[1], b[1], eps) && approx(a[2], b[2], eps)
    }

    #[test]
    fn shape_validation_rejects_bad_inputs() {
        assert!(Sphere::new([0.0, 0.0, 0.0], -1.0).is_err());
        assert!(Sphere::new([f32::NAN, 0.0, 0.0], 1.0).is_err());
        assert!(Capsule::new([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], -0.1).is_err());
        assert!(Capsule::new([0.0, f32::INFINITY, 0.0], [0.0, 1.0, 0.0], 1.0).is_err());
        assert!(Aabb::new([1.0, 0.0, 0.0], [0.0, 1.0, 1.0]).is_err());
        assert!(Aabb::new([0.0, 0.0, 0.0], [0.0, 1.0, f32::NAN]).is_err());
        let bad_obb = Obb::from_axes(
            [0.0; 3],
            [1.0, 1.0, 1.0],
            [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        );
        assert!(bad_obb.is_err());
        let bad_he = Obb::from_axes(
            [0.0; 3],
            [-1.0, 1.0, 1.0],
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        );
        assert!(bad_he.is_err());
    }

    #[test]
    fn raycast_sphere_hit_miss_tangent() {
        let s = Shape::Sphere(Sphere::new([0.0, 0.0, 5.0], 1.0).unwrap());
        let hit = raycast_shape([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 100.0, &s)
            .unwrap()
            .unwrap();
        assert!(approx(hit.t, 4.0, 1e-4));
        assert!(v_approx(hit.point, [0.0, 0.0, 4.0], 1e-4));
        assert!(v_approx(hit.normal, [0.0, 0.0, -1.0], 1e-3));
        let miss = raycast_shape([0.0, 2.0, 0.0], [0.0, 0.0, 1.0], 100.0, &s).unwrap();
        assert!(miss.is_none());
        // tangent (grazes at y=1)
        let tangent = raycast_shape([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], 100.0, &s)
            .unwrap()
            .unwrap();
        assert!(approx(tangent.t, 5.0, 1e-3));
    }

    #[test]
    fn raycast_aabb_and_obb() {
        let b = Shape::Aabb(Aabb::new([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]).unwrap());
        let hit = raycast_shape([0.0, 0.0, -5.0], [0.0, 0.0, 1.0], 100.0, &b)
            .unwrap()
            .unwrap();
        assert!(approx(hit.t, 4.0, 1e-4));
        assert!(v_approx(hit.normal, [0.0, 0.0, -1.0], 1e-4));

        // OBB rotated 45 degrees around Z.
        let ang = core::f32::consts::FRAC_PI_4;
        let rot = Motor::rotation([0.0, 0.0, 1.0], ang).unwrap();
        let obb = Shape::Obb(Obb::from_motor([5.0, 0.0, 0.0], [1.0, 0.5, 1.0], &rot).unwrap());
        let hit2 = raycast_shape([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 100.0, &obb).unwrap();
        assert!(hit2.is_some());
        let miss = raycast_shape([0.0, 5.0, 0.0], [1.0, 0.0, 0.0], 100.0, &obb).unwrap();
        assert!(miss.is_none());
    }

    #[test]
    fn raycast_capsule() {
        let cap = Shape::Capsule(Capsule::new([0.0, -1.0, 5.0], [0.0, 1.0, 5.0], 0.5).unwrap());
        let hit = raycast_shape([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 100.0, &cap)
            .unwrap()
            .unwrap();
        assert!(approx(hit.t, 4.5, 1e-3));
        let miss = raycast_shape([2.0, 0.0, 0.0], [0.0, 0.0, 1.0], 100.0, &cap).unwrap();
        assert!(miss.is_none());
    }

    #[test]
    fn raycast_rejects_bad_args() {
        let s = Shape::Sphere(Sphere::new([0.0, 0.0, 0.0], 1.0).unwrap());
        assert!(raycast_shape([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 10.0, &s).is_err());
        assert!(raycast_shape([0.0, 0.0, 0.0], [f32::NAN, 0.0, 1.0], 10.0, &s).is_err());
        assert!(raycast_shape([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0, &s).is_err());
        assert!(raycast_shape([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], -1.0, &s).is_err());
        assert!(raycast_shape([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], f32::INFINITY, &s).is_err());
    }

    #[test]
    fn overlap_and_filters() {
        let a = Shape::Sphere(Sphere::new([0.0, 0.0, 0.0], 1.0).unwrap());
        let b = Shape::Sphere(Sphere::new([1.5, 0.0, 0.0], 1.0).unwrap());
        let c = Shape::Sphere(Sphere::new([3.0, 0.0, 0.0], 1.0).unwrap());
        assert!(overlap_shapes(&a, &b).unwrap());
        assert!(!overlap_shapes(&a, &c).unwrap());
        assert!(overlap_point_shape([0.5, 0.0, 0.0], &a).unwrap());
        assert!(!overlap_point_shape([2.0, 0.0, 0.0], &a).unwrap());

        let phys = CollisionFilter::new(CollisionLayer::PHYSICS, CollisionLayer::PHYSICS);
        let vis = CollisionFilter::new(CollisionLayer::VISUAL, CollisionLayer::PHYSICS);
        let hitbox = CollisionFilter::new(CollisionLayer::HITBOX, CollisionLayer::HITBOX);
        let climb = CollisionFilter::new(CollisionLayer::CLIMB, CollisionLayer::CLIMB);
        let grab = CollisionFilter::new(CollisionLayer::GRAB, CollisionLayer::GRAB);
        assert!(phys.should_collide(phys));
        assert!(!vis.should_collide(phys));
        assert!(!phys.should_collide(vis));
        assert!(hitbox.should_collide(hitbox));
        assert!(!hitbox.should_collide(phys));
        assert!(!climb.should_collide(phys));
        assert!(!grab.should_collide(phys));
        assert!(!climb.should_collide(grab));
    }

    #[test]
    fn closest_point_point_to_shape() {
        let s = Shape::Sphere(Sphere::new([0.0, 0.0, 0.0], 1.0).unwrap());
        let cp = closest_point_on_shape([2.0, 0.0, 0.0], &s).unwrap();
        assert!(v_approx(cp.point, [1.0, 0.0, 0.0], 1e-4));
        assert!(approx(cp.distance, 1.0, 1e-4));

        let b = Shape::Aabb(Aabb::new([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]).unwrap());
        let cpb = closest_point_on_shape([2.0, 0.5, 0.0], &b).unwrap();
        assert!(v_approx(cpb.point, [1.0, 0.5, 0.0], 1e-4));

        let cap = Shape::Capsule(Capsule::new([0.0, -1.0, 0.0], [0.0, 1.0, 0.0], 0.5).unwrap());
        let cpc = closest_point_on_shape([2.0, 0.0, 0.0], &cap).unwrap();
        assert!(v_approx(cpc.point, [0.5, 0.0, 0.0], 1e-3));

        let obb = Shape::Obb(
            Obb::from_axes(
                [0.0, 0.0, 0.0],
                [1.0, 2.0, 1.0],
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            )
            .unwrap(),
        );
        let cpo = closest_point_on_shape([3.0, 0.0, 0.0], &obb).unwrap();
        assert!(v_approx(cpo.point, [1.0, 0.0, 0.0], 1e-4));
    }

    #[test]
    fn closest_points_shape_to_shape() {
        let a = Shape::Sphere(Sphere::new([0.0, 0.0, 0.0], 1.0).unwrap());
        let b = Shape::Sphere(Sphere::new([3.0, 0.0, 0.0], 1.0).unwrap());
        let cp = closest_points_shapes(&a, &b).unwrap();
        assert!(approx(cp.distance, 1.0, 1e-3));
        assert!(v_approx(cp.point_a, [1.0, 0.0, 0.0], 1e-3));
        assert!(v_approx(cp.point_b, [2.0, 0.0, 0.0], 1e-3));

        let cap = Shape::Capsule(Capsule::new([0.0, -1.0, 0.0], [0.0, 1.0, 0.0], 0.25).unwrap());
        let boxs = Shape::Aabb(Aabb::new([2.0, -1.0, -1.0], [3.0, 1.0, 1.0]).unwrap());
        let cp2 = closest_points_shapes(&cap, &boxs).unwrap();
        assert!(approx(cp2.distance, 1.75, 1e-2));
    }

    #[test]
    fn sweep_sphere_hits_aabb() {
        let moving = Shape::Sphere(Sphere::new([0.0, 0.0, 0.0], 0.5).unwrap());
        let wall = Shape::Aabb(Aabb::new([5.0, -2.0, -2.0], [6.0, 2.0, 2.0]).unwrap());
        let hit = sweep_shape(&moving, [1.0, 0.0, 0.0], 10.0, &wall)
            .unwrap()
            .unwrap();
        assert!(hit.toi > 0.4 && hit.toi < 0.5);
        assert!(hit.normal[0] < -0.9);

        let miss = sweep_shape(&moving, [0.0, 1.0, 0.0], 10.0, &wall).unwrap();
        assert!(miss.is_none());
    }

    #[test]
    fn sweep_capsule_hits_sphere() {
        let moving = Shape::Capsule(Capsule::vertical([0.0, 0.0, 0.0], 0.5, 0.25).unwrap());
        let target = Shape::Sphere(Sphere::new([3.0, 0.0, 0.0], 0.5).unwrap());
        let hit = sweep_shape(&moving, [1.0, 0.0, 0.0], 10.0, &target)
            .unwrap()
            .unwrap();
        assert!(hit.toi > 0.2 && hit.toi < 0.3);
        assert!(hit.normal[0] < -0.5);
    }

    #[test]
    fn sweep_overlap_returns_zero() {
        let moving = Shape::Sphere(Sphere::new([0.0, 0.0, 0.0], 1.0).unwrap());
        let target = Shape::Sphere(Sphere::new([0.5, 0.0, 0.0], 1.0).unwrap());
        let hit = sweep_shape(&moving, [1.0, 0.0, 0.0], 1.0, &target)
            .unwrap()
            .unwrap();
        assert!(approx(hit.toi, 0.0, 1e-6));
    }

    #[test]
    fn world_raycast_overlap_sweep_and_filters() {
        let mut world = CollisionWorld::new();
        let f = CollisionFilter::new(CollisionLayer::PHYSICS, CollisionLayer::PHYSICS);
        world
            .insert(Collider {
                id: ColliderId(2),
                shape: Shape::Aabb(Aabb::new([4.0, -1.0, -1.0], [5.0, 1.0, 1.0]).unwrap()),
                filter: f,
                kind: ColliderKind::Static,
                enabled: true,
            })
            .unwrap();
        world
            .insert(Collider {
                id: ColliderId(1),
                shape: Shape::Aabb(Aabb::new([2.0, -1.0, -1.0], [3.0, 1.0, 1.0]).unwrap()),
                filter: f,
                kind: ColliderKind::Static,
                enabled: true,
            })
            .unwrap();
        // visual should be ignored
        let vis = CollisionFilter::new(CollisionLayer::VISUAL, CollisionLayer::PHYSICS);
        world
            .insert(Collider {
                id: ColliderId(3),
                shape: Shape::Aabb(Aabb::new([1.0, -1.0, -1.0], [1.5, 1.0, 1.0]).unwrap()),
                filter: vis,
                kind: ColliderKind::Static,
                enabled: true,
            })
            .unwrap();

        let hits = world
            .raycast([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 10.0, f)
            .unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].collider_id, Some(ColliderId(1)));
        assert_eq!(hits[1].collider_id, Some(ColliderId(2)));

        let first = world
            .raycast_first([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 10.0, f)
            .unwrap()
            .unwrap();
        assert_eq!(first.collider_id, Some(ColliderId(1)));

        let q = Shape::Sphere(Sphere::new([2.2, 0.0, 0.0], 0.5).unwrap());
        let ids = world.overlap_shape(&q, f).unwrap();
        assert_eq!(ids, vec![ColliderId(1)]);

        let moving = Shape::Sphere(Sphere::new([0.0, 0.0, 0.0], 0.25).unwrap());
        let sweep_hits = world.sweep(&moving, [1.0, 0.0, 0.0], 10.0, f).unwrap();
        assert_eq!(sweep_hits[0].collider_id, Some(ColliderId(1)));
        assert!(sweep_hits[0].toi < sweep_hits[1].toi);
    }

    #[test]
    fn world_update_remove_stable_and_errors() {
        let mut world = CollisionWorld::new();
        let f = CollisionFilter::physics_world();
        world
            .insert(Collider {
                id: ColliderId(10),
                shape: Shape::Sphere(Sphere::new([0.0, 0.0, 0.0], 1.0).unwrap()),
                filter: f,
                kind: ColliderKind::Kinematic,
                enabled: true,
            })
            .unwrap();
        assert!(matches!(
            world.insert(Collider {
                id: ColliderId(10),
                shape: Shape::Sphere(Sphere::new([1.0, 0.0, 0.0], 1.0).unwrap()),
                filter: f,
                kind: ColliderKind::Kinematic,
                enabled: true
            }),
            Err(CollisionError::DuplicateCollider(_))
        ));
        world
            .update_shape(
                ColliderId(10),
                Shape::Sphere(Sphere::new([5.0, 0.0, 0.0], 1.0).unwrap()),
            )
            .unwrap();
        world.set_enabled(ColliderId(10), false).unwrap();
        let hits = world
            .raycast([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 10.0, f)
            .unwrap();
        assert!(hits.is_empty());
        let removed = world.remove(ColliderId(10)).unwrap();
        assert_eq!(removed.id, ColliderId(10));
        assert!(matches!(
            world.remove(ColliderId(10)),
            Err(CollisionError::UnknownCollider(_))
        ));
    }

    fn v_len(v: [f32; 3]) -> f32 {
        (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
    }

    fn v_unit(n: [f32; 3]) -> bool {
        (v_len(n) - 1.0).abs() <= 1.0e-4
    }

    fn f32_approx(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    fn translate(shape: &Shape, delta: [f32; 3]) -> Shape {
        checked_translate_shape(shape, delta).unwrap()
    }

    fn rot_z_obb(center: [f32; 3], half: [f32; 3], angle: f32) -> Obb {
        let c = angle.cos();
        let s = angle.sin();
        Obb::from_axes(center, half, [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]).unwrap()
    }

    fn assert_penetration_resolves(a: &Shape, b: &Shape) {
        let pen = resolve_penetration(a, b)
            .unwrap()
            .unwrap_or_else(|| panic!("expected penetration"));
        assert!(pen.depth > 0.0);
        assert!(v_unit(pen.normal), "normal not unit: {:?}", pen.normal);
        assert!(v_approx(
            pen.correction,
            vec_scale(pen.normal, pen.depth),
            1.0e-4
        ));
        assert!(pen.point.iter().all(|v| v.is_finite()));
        assert!(pen.point_a.iter().all(|v| v.is_finite()));
        assert!(pen.point_b.iter().all(|v| v.is_finite()));
        let moved = translate(a, pen.correction);
        let residual = resolve_penetration(&moved, b).unwrap();
        assert!(
            residual.is_none(),
            "correction did not resolve penetration: {residual:?}"
        );
    }

    #[test]
    fn validation_limits_are_typed_and_transactional() {
        assert!(Sphere::new([0.0; 3], 0.0).is_ok());
        assert!(Capsule::new([0.0; 3], [0.0; 3], 0.0).is_ok());
        assert!(Aabb::new([0.0; 3], [0.0; 3]).is_ok());
        assert!(Obb::from_axes(
            [0.0; 3],
            [0.0; 3],
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        )
        .is_ok());
        // Non-orthogonal basis must be rejected.
        assert!(Obb::from_axes(
            [0.0; 3],
            [1.0, 1.0, 1.0],
            [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        )
        .is_err());
        let huge_axes = Obb::from_axes(
            [0.0; 3],
            [1.0; 3],
            [
                [f32::MAX, 0.0, 0.0],
                [0.0, f32::MAX, 0.0],
                [0.0, 0.0, f32::MAX],
            ],
        )
        .unwrap();
        assert!(v_unit(huge_axes.axes[0]));
        assert!(v_unit(huge_axes.axes[1]));
        assert!(v_unit(huge_axes.axes[2]));
        assert!(Aabb::from_points(&[]).is_none());
        assert!(Aabb::from_points(&[[0.0; 3], [f32::NAN, 0.0, 0.0]]).is_none());
        assert!(Aabb::new([-f32::MAX; 3], [f32::MAX; 3])
            .unwrap()
            .expanded(f32::MAX)
            .is_err());
        assert!(Capsule::vertical([0.0, 0.0, 0.0], -1.0, 1.0).is_err());
        assert!(Capsule::vertical([0.0, f32::MAX, 0.0], f32::MAX, 1.0).is_err());
        assert!(Ray::new([0.0; 3], [0.0; 3]).is_err());
        assert!(Ray::new([0.0; 3], [1.0e-7, 0.0, 0.0]).is_err());
        assert!(Ray::new([0.0; 3], [f32::INFINITY, 0.0, 0.0]).is_err());
        let normalized = Ray::new([0.0; 3], [f32::MAX, 0.0, 0.0]).unwrap();
        assert!(v_approx(normalized.direction, [1.0, 0.0, 0.0], 1.0e-6));
        let bad_shape = Shape::Sphere(Sphere {
            center: [0.0; 3],
            radius: -1.0,
        });
        let good_shape = Shape::Sphere(Sphere::new([0.0; 3], 1.0).unwrap());
        assert!(ShapeCast::new(bad_shape, [1.0, 0.0, 0.0], 1.0).is_err());
        assert!(ShapeCast::new(good_shape, [0.0; 3], 1.0).is_err());
        assert!(ShapeCast::new(good_shape, [1.0, 0.0, 0.0], 0.0).is_err());
        assert!(ShapeCast::new(good_shape, [1.0, 0.0, 0.0], -1.0).is_err());
        assert!(ShapeCast::new(good_shape, [1.0, 0.0, 0.0], f32::NAN).is_err());
        assert!(ShapeCast::new(good_shape, [1.0, 0.0, 0.0], f32::INFINITY).is_err());
        assert!(sweep_shape(&bad_shape, [1.0, 0.0, 0.0], 1.0, &good_shape).is_err());
        assert!(sweep_shape(&good_shape, [f32::NAN, 0.0, 0.0], 1.0, &good_shape).is_err());
        assert!(sweep_shape(&good_shape, [0.0; 3], 1.0, &good_shape).is_err());
        assert!(sweep_shape(&good_shape, [1.0, 0.0, 0.0], 0.0, &good_shape).is_err());
        assert!(sweep_shape(&good_shape, [1.0, 0.0, 0.0], f32::INFINITY, &good_shape).is_err());
        let huge = Shape::Sphere(Sphere::new([f32::MAX, 0.0, 0.0], 1.0).unwrap());
        assert!(matches!(
            sweep_shape(&huge, [1.0, 0.0, 0.0], f32::MAX, &good_shape),
            Err(CollisionError::NumericOverflow)
        ));
        let far_ray = raycast_shape(
            [f32::MAX, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            f32::MAX,
            &good_shape,
        );
        assert!(far_ray.is_err());
    }

    #[test]
    fn world_errors_are_transactional_and_typed() {
        let good_shape = Shape::Sphere(Sphere::new([0.0; 3], 1.0).unwrap());
        let bad_shape = Shape::Sphere(Sphere {
            center: [0.0; 3],
            radius: -1.0,
        });
        let mut world = CollisionWorld::new();
        let f = CollisionFilter::physics_world();
        let collider = |id: u32, center: [f32; 3]| Collider {
            id: ColliderId(id),
            shape: Shape::Sphere(Sphere::new(center, 1.0).unwrap()),
            filter: f,
            kind: ColliderKind::Static,
            enabled: true,
        };
        world.insert(collider(1, [0.0; 3])).unwrap();
        assert!(matches!(
            world.insert(collider(1, [5.0, 0.0, 0.0])),
            Err(CollisionError::DuplicateCollider(ColliderId(1)))
        ));
        let before = world.get(ColliderId(1)).unwrap().shape;
        assert!(matches!(
            world.update_shape(ColliderId(9), good_shape),
            Err(CollisionError::UnknownCollider(ColliderId(9)))
        ));
        assert!(matches!(
            world.update_shape(ColliderId(1), bad_shape),
            Err(CollisionError::InvalidRadius { .. })
        ));
        assert_eq!(world.get(ColliderId(1)).unwrap().shape, before);
        assert!(matches!(
            world.update_filter(ColliderId(9), f),
            Err(CollisionError::UnknownCollider(ColliderId(9)))
        ));
        assert!(matches!(
            world.set_enabled(ColliderId(9), false),
            Err(CollisionError::UnknownCollider(ColliderId(9)))
        ));
        assert_eq!(world.len(), 1);
    }

    #[test]
    fn raycast_inside_consistency_and_all_shapes() {
        let sphere = Shape::Sphere(Sphere::new([0.0, 0.0, 5.0], 1.0).unwrap());
        let inside = raycast_shape([0.0, 0.0, 5.2], [1.0, 0.0, 0.0], 10.0, &sphere)
            .unwrap()
            .unwrap();
        assert!(f32_approx(inside.t, 0.0, 0.0));
        assert!(v_approx(inside.point, [0.0, 0.0, 5.2], 1.0e-6));
        assert!(v_approx(inside.normal, [-1.0, 0.0, 0.0], 1.0e-6));

        let aabb = Shape::Aabb(Aabb::new([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]).unwrap());
        let inside_box = raycast_shape([0.2, 0.0, 0.0], [0.0, 1.0, 0.0], 10.0, &aabb)
            .unwrap()
            .unwrap();
        assert!(f32_approx(inside_box.t, 0.0, 0.0));
        assert!(v_approx(inside_box.normal, [0.0, -1.0, 0.0], 1.0e-6));

        let capsule =
            Shape::Capsule(Capsule::new([-1.0, -1.0, 0.0], [1.0, 1.0, 0.0], 0.5).unwrap());
        let cap_hit = raycast_shape([0.0, 0.0, -5.0], [0.0, 0.0, 1.0], 100.0, &capsule)
            .unwrap()
            .unwrap();
        assert!(f32_approx(cap_hit.t, 4.5, 1.0e-3));
        assert!(v_approx(cap_hit.normal, [0.0, 0.0, -1.0], 1.0e-3));
        assert!(f32_approx(cap_hit.t, cap_hit.distance, 0.0));
        assert!(v_unit(cap_hit.normal));
        let cap_inside = raycast_shape([0.0, 0.0, 0.1], [0.0, 0.0, 1.0], 10.0, &capsule)
            .unwrap()
            .unwrap();
        assert!(f32_approx(cap_inside.t, 0.0, 0.0));
        assert!(v_approx(cap_inside.normal, [0.0, 0.0, -1.0], 1.0e-6));

        let vertical = Shape::Capsule(Capsule::vertical([0.0, 0.0, 0.0], 1.0, 0.5).unwrap());
        let top = raycast_shape([0.0, 3.0, 0.0], [0.0, -1.0, 0.0], 10.0, &vertical)
            .unwrap()
            .unwrap();
        assert!(f32_approx(top.t, 1.5, 1.0e-3));
        assert!(v_approx(top.normal, [0.0, 1.0, 0.0], 1.0e-3));
        assert!(v_unit(top.normal));

        // OBB rotated 90 degrees around Z: half [2,1,1] maps x extent to 1.
        let obb = Shape::Obb(rot_z_obb(
            [3.0, 0.0, 0.0],
            [2.0, 1.0, 1.0],
            core::f32::consts::FRAC_PI_2,
        ));
        let obb_hit = raycast_shape([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 10.0, &obb)
            .unwrap()
            .unwrap();
        assert!(f32_approx(obb_hit.t, 2.0, 1.0e-3));
        assert!(v_approx(obb_hit.normal, [-1.0, 0.0, 0.0], 1.0e-3));
        assert!(v_unit(obb_hit.normal));
        let obb_inside = raycast_shape([3.0, 0.0, 0.0], [1.0, 0.0, 0.0], 10.0, &obb)
            .unwrap()
            .unwrap();
        assert!(f32_approx(obb_inside.t, 0.0, 0.0));
        assert!(v_approx(obb_inside.normal, [-1.0, 0.0, 0.0], 1.0e-6));

        // Segment semantics do not report a degenerate capsule as a hit.
        let zero_capsule = Shape::Capsule(Capsule::new([0.0; 3], [0.0; 3], 0.0).unwrap());
        assert!(
            raycast_shape([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], 10.0, &zero_capsule)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn overlap_all_pairs_symmetric_and_point_checks() {
        let sphere = Shape::Sphere(Sphere::new([0.0; 3], 0.5).unwrap());
        let capsule = Shape::Capsule(Capsule::vertical([3.0, 0.0, 0.0], 1.0, 0.25).unwrap());
        let aabb = Shape::Aabb(Aabb::new([-3.5, -0.5, -0.5], [-2.5, 0.5, 0.5]).unwrap());
        let obb = Shape::Obb(rot_z_obb(
            [0.0, 3.0, 0.0],
            [0.5, 0.5, 0.5],
            core::f32::consts::FRAC_PI_4,
        ));
        let shapes = [sphere, capsule, aabb, obb];
        for a in &shapes {
            for b in &shapes {
                assert_eq!(overlap_shapes(a, b).unwrap(), overlap_shapes(b, a).unwrap());
            }
        }
        let touching = Shape::Sphere(Sphere::new([1.0, 0.0, 0.0], 0.5).unwrap());
        assert!(overlap_shapes(&sphere, &touching).unwrap());
        let far = Shape::Sphere(Sphere::new([1.1, 0.0, 0.0], 0.5).unwrap());
        assert!(!overlap_shapes(&sphere, &far).unwrap());

        let boxs = Shape::Aabb(Aabb::new([0.0, -1.0, -1.0], [1.0, 1.0, 1.0]).unwrap());
        let ball = Shape::Sphere(Sphere::new([-0.2, 0.0, 0.0], 0.5).unwrap());
        assert!(overlap_shapes(&ball, &boxs).unwrap());
        let epsilon_ball = Shape::Sphere(Sphere::new([-0.6, 0.0, 0.0], 0.5).unwrap());
        assert!(!overlap_shapes(&epsilon_ball, &boxs).unwrap());

        // Sphere/OBB inside checks work even when the nearest boundary point is far.
        let diamond = Shape::Obb(rot_z_obb(
            [0.0; 3],
            [1.0, 1.0, 1.0],
            core::f32::consts::FRAC_PI_4,
        ));
        let point_ball = Shape::Sphere(Sphere::new([0.0; 3], 0.0).unwrap());
        assert!(overlap_shapes(&point_ball, &diamond).unwrap());
        let near_corner = Shape::Sphere(Sphere::new([1.5, 0.0, 0.0], 0.0).unwrap());
        assert!(!overlap_shapes(&near_corner, &diamond).unwrap());
        assert!(overlap_point_shape([0.0; 3], &diamond).unwrap());
        assert!(!overlap_point_shape([2.0, 0.0, 0.0], &diamond).unwrap());
        assert!(overlap_point_shape([0.1, 0.0, 0.0], &ball).unwrap());
        assert!(!overlap_point_shape([1.0, 0.0, 0.0], &ball).unwrap());
    }

    #[test]
    fn closest_points_and_points_inside_shapes() {
        let sphere = Shape::Sphere(Sphere::new([0.0; 3], 1.0).unwrap());
        let cp = closest_point_on_shape([0.5, 0.0, 0.0], &sphere).unwrap();
        assert!(v_approx(cp.point, [1.0, 0.0, 0.0], 1.0e-4));
        assert!(f32_approx(cp.distance, 0.5, 1.0e-4));
        assert!(v_approx(cp.normal, [1.0, 0.0, 0.0], 1.0e-4));

        let aabb = Shape::Aabb(Aabb::new([-1.0; 3], [1.0; 3]).unwrap());
        let cp = closest_point_on_shape([0.2, 0.0, 0.0], &aabb).unwrap();
        assert!(v_approx(cp.point, [1.0, 0.0, 0.0], 1.0e-4));
        assert!(f32_approx(cp.distance, 0.8, 1.0e-4));
        assert!(v_approx(cp.normal, [1.0, 0.0, 0.0], 1.0e-4));

        let obb_axis = rot_z_obb([0.0; 3], [1.0, 2.0, 1.0], core::f32::consts::FRAC_PI_4);
        let axis0 = obb_axis.axes[0];
        let inside_point = [axis0[0] * 0.5, axis0[1] * 0.5, axis0[2] * 0.5];
        let obb_shape = Shape::Obb(obb_axis);
        let cp = closest_point_on_shape(inside_point, &obb_shape).unwrap();
        assert!(f32_approx(cp.distance, 0.5, 1.0e-3));
        assert!(v_unit(cp.normal));
        assert!(v_approx(cp.point, [axis0[0], axis0[1], axis0[2]], 1.0e-3));

        let capsule = Shape::Capsule(Capsule::vertical([0.0; 3], 1.0, 0.5).unwrap());
        let cp = closest_point_on_shape([0.1, 0.0, 0.0], &capsule).unwrap();
        assert!(v_approx(cp.point, [0.5, 0.0, 0.0], 1.0e-3));
        assert!(f32_approx(cp.distance, 0.4, 1.0e-3));
        assert!(v_approx(cp.normal, [1.0, 0.0, 0.0], 1.0e-3));

        let samples = [
            Shape::Sphere(Sphere::new([0.0; 3], 0.5).unwrap()),
            Shape::Capsule(Capsule::vertical([3.0, 0.0, 0.0], 1.0, 0.25).unwrap()),
            aabb,
            obb_shape,
        ];
        for i in 0..samples.len() {
            for j in (i + 1)..samples.len() {
                let a = samples[i];
                let b = samples[j];
                let cp = closest_points_shapes(&a, &b).unwrap();
                assert!(cp.distance > 0.0);
                assert!(v_unit(cp.normal));
                let diff = vec_sub(cp.point_b, cp.point_a);
                assert!(f32_approx(v_len(diff), cp.distance, 1.0e-3));
                assert!(v_approx(vec_scale(cp.normal, cp.distance), diff, 1.0e-3));
                let swapped = closest_points_shapes(&b, &a).unwrap();
                assert!(f32_approx(cp.distance, swapped.distance, 1.0e-4));
                assert!(v_approx(cp.point_a, swapped.point_b, 1.0e-4));
                assert!(v_approx(cp.point_b, swapped.point_a, 1.0e-4));
                assert!(v_approx(cp.normal, vec_scale(swapped.normal, -1.0), 1.0e-3));
            }
        }
    }

    #[test]
    fn penetration_sphere_and_capsule_exact() {
        let a = Shape::Sphere(Sphere::new([0.0; 3], 1.0).unwrap());
        let b = Shape::Sphere(Sphere::new([1.5, 0.0, 0.0], 1.0).unwrap());
        let pen = resolve_penetration(&a, &b).unwrap().unwrap();
        assert!(f32_approx(pen.depth, 0.5, 1.0e-4));
        assert!(v_approx(pen.normal, [-1.0, 0.0, 0.0], 1.0e-4));
        assert!(v_approx(pen.point_a, [1.0, 0.0, 0.0], 1.0e-3));
        assert!(v_approx(pen.point_b, [0.5, 0.0, 0.0], 1.0e-3));
        assert!(v_approx(pen.point, [0.75, 0.0, 0.0], 1.0e-3));
        assert_penetration_resolves(&a, &b);
        let swapped = resolve_penetration(&b, &a).unwrap().unwrap();
        assert!(v_approx(swapped.normal, [1.0, 0.0, 0.0], 1.0e-4));
        assert!(f32_approx(swapped.depth, pen.depth, 1.0e-4));

        let concentric = Shape::Sphere(Sphere::new([0.0; 3], 2.0).unwrap());
        let pen = resolve_penetration(&a, &concentric).unwrap().unwrap();
        assert!(f32_approx(pen.depth, 3.0, 1.0e-4));
        assert!(v_unit(pen.normal));
        assert_penetration_resolves(&a, &concentric);

        let capsule = Shape::Capsule(Capsule::vertical([0.0, 0.0, 0.0], 1.0, 0.5).unwrap());
        let touch = Shape::Sphere(Sphere::new([1.0, 0.0, 0.0], 0.5).unwrap());
        assert!(resolve_penetration(&touch, &capsule).unwrap().is_none());
        let overlap_sphere = Shape::Sphere(Sphere::new([0.8, 0.0, 0.0], 0.5).unwrap());
        let pen = resolve_penetration(&overlap_sphere, &capsule)
            .unwrap()
            .unwrap();
        assert!(f32_approx(pen.depth, 0.2, 1.0e-4));
        assert!(v_approx(pen.normal, [1.0, 0.0, 0.0], 1.0e-4));
        assert_penetration_resolves(&overlap_sphere, &capsule);

        let horizontal =
            Shape::Capsule(Capsule::new([-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], 0.25).unwrap());
        let vertical = Shape::Capsule(Capsule::vertical([0.0, 0.0, 0.0], 1.0, 0.25).unwrap());
        let pen = resolve_penetration(&horizontal, &vertical)
            .unwrap()
            .unwrap();
        assert!(f32_approx(pen.depth, 0.5, 1.0e-4));
        assert!(f32_approx(pen.normal[2].abs(), 1.0, 1.0e-4));
        assert_penetration_resolves(&horizontal, &vertical);

        let parallel_b = translate(&horizontal, [0.0, 0.3, 0.0]);
        let pen = resolve_penetration(&horizontal, &parallel_b)
            .unwrap()
            .unwrap();
        assert!(f32_approx(pen.depth, 0.2, 1.0e-4));
        assert!(v_approx(pen.normal, [0.0, -1.0, 0.0], 1.0e-4));
        assert_penetration_resolves(&horizontal, &parallel_b);

        let collinear = translate(&horizontal, [1.5, 0.0, 0.0]);
        let pen = resolve_penetration(&horizontal, &collinear)
            .unwrap()
            .unwrap();
        assert!(f32_approx(pen.depth, 0.5, 1.0e-4));
        assert!(f32_approx(pen.normal[0], 0.0, 1.0e-3));
        assert!(v_unit(pen.normal));
        assert_penetration_resolves(&horizontal, &collinear);

        let point = Shape::Sphere(Sphere::new([0.0; 3], 0.0).unwrap());
        let unit = Shape::Sphere(Sphere::new([0.0; 3], 1.0).unwrap());
        assert_penetration_resolves(&point, &unit);
        let pen = resolve_penetration(&point, &unit).unwrap().unwrap();
        assert!(f32_approx(pen.depth, 1.0, 1.0e-4));
        assert!(resolve_penetration(&point, &point).unwrap().is_none());

        let bad = Shape::Sphere(Sphere {
            center: [f32::NAN, 0.0, 0.0],
            radius: 1.0,
        });
        assert!(resolve_penetration(&bad, &a).is_err());
        assert!(resolve_penetration(&a, &bad).is_err());
    }

    #[test]
    fn penetration_box_pairs_exact_and_rotated() {
        let wall = Shape::Aabb(Aabb::new([0.0, -1.0, -1.0], [2.0, 1.0, 1.0]).unwrap());
        let sphere = Shape::Sphere(Sphere::new([-0.3, 0.0, 0.0], 0.5).unwrap());
        let pen = resolve_penetration(&sphere, &wall).unwrap().unwrap();
        assert!(f32_approx(pen.depth, 0.2, 1.0e-4));
        assert!(v_approx(pen.normal, [-1.0, 0.0, 0.0], 1.0e-4));
        assert_penetration_resolves(&sphere, &wall);

        let corner_box = Shape::Aabb(Aabb::new([0.0; 3], [2.0; 3]).unwrap());
        let corner_sphere = Shape::Sphere(Sphere::new([-0.2, -0.2, 0.0], 0.5).unwrap());
        let pen = resolve_penetration(&corner_sphere, &corner_box)
            .unwrap()
            .unwrap();
        let expected_depth = 0.5 - (0.2f32 * 0.2 + 0.2 * 0.2).sqrt();
        assert!(f32_approx(pen.depth, expected_depth, 1.0e-4));
        let inv = 1.0 / 2.0f32.sqrt();
        assert!(v_approx(pen.normal, [-inv, -inv, 0.0], 1.0e-3));
        assert_penetration_resolves(&corner_sphere, &corner_box);

        let cube = Shape::Aabb(Aabb::new([-1.0; 3], [1.0; 3]).unwrap());
        let inside_ball = Shape::Sphere(Sphere::new([0.2, 0.0, 0.0], 0.5).unwrap());
        let pen = resolve_penetration(&inside_ball, &cube).unwrap().unwrap();
        assert!(f32_approx(pen.depth, 1.3, 1.0e-4));
        assert!(v_approx(pen.normal, [1.0, 0.0, 0.0], 1.0e-4));
        assert_penetration_resolves(&inside_ball, &cube);

        let cap = Shape::Capsule(Capsule::new([-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], 0.25).unwrap());
        let near_wall = Shape::Aabb(Aabb::new([1.2, -1.0, -1.0], [3.0, 1.0, 1.0]).unwrap());
        let pen = resolve_penetration(&cap, &near_wall).unwrap().unwrap();
        assert!(f32_approx(pen.depth, 0.05, 1.0e-4));
        assert!(v_approx(pen.normal, [-1.0, 0.0, 0.0], 1.0e-4));
        assert_penetration_resolves(&cap, &near_wall);

        let through = Shape::Aabb(Aabb::new([-1.0; 3], [1.0; 3]).unwrap());
        let long_cap =
            Shape::Capsule(Capsule::new([-2.0, 0.0, 0.0], [2.0, 0.0, 0.0], 0.25).unwrap());
        let pen = resolve_penetration(&long_cap, &through).unwrap().unwrap();
        assert!(f32_approx(pen.depth, 1.25, 1.0e-4));
        assert!(v_approx(pen.normal, [0.0, 1.0, 0.0], 1.0e-4));
        assert_penetration_resolves(&long_cap, &through);

        let diamond = Shape::Obb(rot_z_obb(
            [0.0; 3],
            [1.0, 1.0, 1.0],
            core::f32::consts::FRAC_PI_4,
        ));
        let sqrt2 = 2.0f32.sqrt();
        let ball = Shape::Sphere(Sphere::new([-(sqrt2 + 0.2), 0.0, 0.0], 0.5).unwrap());
        let pen = resolve_penetration(&ball, &diamond).unwrap().unwrap();
        assert!(f32_approx(pen.depth, 0.3, 1.0e-3));
        assert!(v_approx(pen.normal, [-1.0, 0.0, 0.0], 2.0e-3));
        assert_penetration_resolves(&ball, &diamond);

        let box_a = Shape::Aabb(Aabb::new([-1.0; 3], [1.0; 3]).unwrap());
        let box_b = Shape::Aabb(Aabb::new([0.5, -1.0, -1.0], [2.5, 1.0, 1.0]).unwrap());
        let pen = resolve_penetration(&box_a, &box_b).unwrap().unwrap();
        assert!(f32_approx(pen.depth, 0.5, 1.0e-4));
        assert!(v_approx(pen.normal, [-1.0, 0.0, 0.0], 1.0e-4));
        assert_penetration_resolves(&box_a, &box_b);
        let swapped = resolve_penetration(&box_b, &box_a).unwrap().unwrap();
        assert!(v_approx(swapped.normal, [1.0, 0.0, 0.0], 1.0e-4));
        assert!(f32_approx(swapped.depth, pen.depth, 1.0e-4));

        let small = Shape::Aabb(Aabb::new([-1.0; 3], [1.0; 3]).unwrap());
        let big = Shape::Aabb(Aabb::new([-3.0; 3], [3.0; 3]).unwrap());
        let pen = resolve_penetration(&small, &big).unwrap().unwrap();
        assert!(f32_approx(pen.depth, 4.0, 1.0e-4));
        assert!(v_unit(pen.normal));
        assert_penetration_resolves(&small, &big);

        let obb_a = Shape::Obb(rot_z_obb([0.0; 3], [1.0, 0.5, 1.0], 0.6));
        let obb_b = Shape::Obb(rot_z_obb([0.9, 0.1, 0.0], [1.0, 0.5, 1.0], 0.6));
        assert_penetration_resolves(&obb_a, &obb_b);
        let p1 = resolve_penetration(&obb_a, &obb_b).unwrap().unwrap();
        let p2 = resolve_penetration(&obb_b, &obb_a).unwrap().unwrap();
        assert!(f32_approx(p1.depth, p2.depth, 1.0e-3));
        assert!(v_approx(p1.normal, vec_scale(p2.normal, -1.0), 2.0e-3));

        let mixed_obb = Shape::Obb(rot_z_obb([0.8, 0.0, 0.0], [1.0, 1.0, 1.0], 0.6));
        assert_penetration_resolves(&box_a, &mixed_obb);
        let rotated_cap = Shape::Capsule(Capsule::vertical([0.0; 3], 1.0, 0.25).unwrap());
        let rotated_obb = Shape::Obb(rot_z_obb([0.2, 0.1, 0.0], [1.0, 1.0, 1.0], 0.6));
        assert_penetration_resolves(&rotated_cap, &rotated_obb);
        assert_penetration_resolves(&rotated_obb, &rotated_cap);

        // Touching shapes produce no penetration response.
        let touch_a = Shape::Aabb(Aabb::new([0.0; 3], [1.0; 3]).unwrap());
        let touch_b = Shape::Aabb(Aabb::new([1.0, 0.0, 0.0], [2.0; 3]).unwrap());
        assert!(resolve_penetration(&touch_a, &touch_b).unwrap().is_none());
    }

    #[test]
    fn sweep_all_shape_pairs_analytic() {
        let base_shapes = [
            Shape::Sphere(Sphere::new([0.0; 3], 0.5).unwrap()),
            Shape::Capsule(Capsule::vertical([0.0; 3], 1.0, 0.25).unwrap()),
            Shape::Aabb(Aabb::new([-0.5; 3], [0.5; 3]).unwrap()),
            Shape::Obb(rot_z_obb(
                [0.0; 3],
                [1.0, 1.0, 1.0],
                core::f32::consts::FRAC_PI_4,
            )),
        ];
        let sqrt2 = 2.0f32.sqrt();
        let extents = [0.5, 0.25, 0.5, sqrt2];
        for (mi, moving_base) in base_shapes.iter().enumerate() {
            let moving = translate(moving_base, [-5.0, 0.0, 0.0]);
            for (ti, target) in base_shapes.iter().enumerate() {
                let expected_travel = 5.0 - extents[mi] - extents[ti];
                let expected_toi = expected_travel / 10.0;
                let hit = sweep_shape(&moving, [1.0, 0.0, 0.0], 10.0, target)
                    .unwrap()
                    .unwrap_or_else(|| panic!("missing hit for pair {mi}->{ti}"));
                assert!(
                    f32_approx(hit.toi, expected_toi, 5.0e-4),
                    "pair {mi}->{ti}: toi {} expected {}",
                    hit.toi,
                    expected_toi
                );
                assert!(v_unit(hit.normal));
                assert!(
                    v_approx(hit.normal, [-1.0, 0.0, 0.0], 2.0e-2),
                    "pair {mi}->{ti}: normal {:?}",
                    hit.normal
                );
                let moved = translate(&moving, vec_scale([1.0, 0.0, 0.0], hit.toi * 10.0));
                let cp = closest_point_on_shape(hit.point, &moved).unwrap();
                assert!(
                    cp.distance <= 2.0e-3,
                    "pair {mi}->{ti}: contact point off moving shape by {}",
                    cp.distance
                );
                let miss = sweep_shape(&moving, [-1.0, 0.0, 0.0], 10.0, target).unwrap();
                assert!(miss.is_none());
            }
        }
    }

    #[test]
    fn sweep_diagonal_orientation_and_rotation_oracles() {
        let moving = Shape::Sphere(Sphere::new([0.0; 3], 0.5).unwrap());
        let target = Shape::Sphere(Sphere::new([3.0, 4.0, 0.0], 1.0).unwrap());
        let hit = sweep_shape(&moving, [6.0, 8.0, 0.0], 10.0, &target)
            .unwrap()
            .unwrap();
        assert!(f32_approx(hit.toi, 0.35, 1.0e-3), "toi {}", hit.toi);
        assert!(
            v_approx(hit.normal, [-0.6, -0.8, 0.0], 1.0e-3),
            "normal {:?}",
            hit.normal
        );
        assert!(
            v_approx(hit.point, [2.4, 3.2, 0.0], 2.0e-3),
            "point {:?}",
            hit.point
        );

        let axis = [0.0, 1.0 / 2.0f32.sqrt(), 1.0 / 2.0f32.sqrt()];
        let cap = Shape::Capsule(
            Capsule::new([-5.0, -axis[1], -axis[2]], [-5.0, axis[1], axis[2]], 0.25).unwrap(),
        );
        let wall = Shape::Aabb(Aabb::new([0.0, -3.0, -3.0], [1.0, 3.0, 3.0]).unwrap());
        let hit = sweep_shape(&cap, [1.0, 0.0, 0.0], 10.0, &wall)
            .unwrap()
            .unwrap();
        assert!(f32_approx(hit.toi, 0.475, 5.0e-4));
        assert!(v_approx(hit.normal, [-1.0, 0.0, 0.0], 1.0e-3));

        // Two identically oriented rotated OBBs along an arbitrary diagonal.
        // The Minkowski sum has half extents `2 * half`; the first contact along a
        // line through both centers is the radial extent of that box along `dir`.
        let angle = 0.6f32;
        let half = [0.8, 0.4, 0.7];
        let orientation = rot_z_obb([0.0; 3], half, angle);
        let dir_len = (1.0f32 + 4.0 + 1.0).sqrt();
        let dir = [1.0 / dir_len, 2.0 / dir_len, -1.0 / dir_len];
        let mut radial_extent = f32::INFINITY;
        let mut limiting_axis = 0usize;
        let mut limiting_dot = 0.0f32;
        for i in 0..3 {
            let dot = orientation.axes[i][0] * dir[0]
                + orientation.axes[i][1] * dir[1]
                + orientation.axes[i][2] * dir[2];
            if dot.abs() > 1.0e-6 {
                let candidate = 2.0 * half[i] / dot.abs();
                if candidate < radial_extent {
                    radial_extent = candidate;
                    limiting_axis = i;
                    limiting_dot = dot;
                }
            }
        }
        let distance = 10.0f32;
        let moving_center = [-dir[0] * distance, -dir[1] * distance, -dir[2] * distance];
        let moving_obb = Shape::Obb(Obb::from_axes(moving_center, half, orientation.axes).unwrap());
        let target_obb = Shape::Obb(orientation);
        let expected_travel = distance - radial_extent;
        let expected_normal = vec_scale(
            orientation.axes[limiting_axis],
            if limiting_dot >= 0.0 { -1.0 } else { 1.0 },
        );
        let hit = sweep_shape(&moving_obb, dir, 20.0, &target_obb)
            .unwrap()
            .unwrap();
        assert!(
            f32_approx(hit.toi, expected_travel / 20.0, 2.0e-3),
            "toi {} expected {}",
            hit.toi,
            expected_travel / 20.0
        );
        assert!(v_unit(hit.normal));
        assert!(
            v_approx(hit.normal, expected_normal, 2.0e-2),
            "normal {:?} expected {:?}",
            hit.normal,
            expected_normal
        );
        let moved = translate(&moving_obb, vec_scale(dir, hit.toi * 20.0));
        let cp = closest_point_on_shape(hit.point, &moved).unwrap();
        assert!(cp.distance <= 3.0e-3);
    }

    #[test]
    fn sweep_thin_walls_no_tunneling() {
        let sphere = Shape::Sphere(Sphere::new([-5.0, 0.0, 0.0], 0.1).unwrap());
        let thin = Shape::Aabb(Aabb::new([0.0, -2.0, -2.0], [0.001, 2.0, 2.0]).unwrap());
        let hit = sweep_shape(&sphere, [1.0, 0.0, 0.0], 100.0, &thin)
            .unwrap()
            .unwrap();
        assert!(f32_approx(hit.toi, 4.9 / 100.0, 2.0e-5));
        assert!(v_approx(hit.normal, [-1.0, 0.0, 0.0], 1.0e-3));

        let tiny_sphere = Shape::Sphere(Sphere::new([-100.0, 0.0, 0.0], 0.001).unwrap());
        let thinner = Shape::Aabb(Aabb::new([0.0, -1.0, -1.0], [0.0005, 1.0, 1.0]).unwrap());
        let hit = sweep_shape(&tiny_sphere, [1.0, 0.0, 0.0], 100_000.0, &thinner)
            .unwrap()
            .unwrap();
        assert!(f32_approx(hit.toi, 99.999 / 100_000.0, 1.0e-6));
        assert!(v_approx(hit.normal, [-1.0, 0.0, 0.0], 1.0e-3));

        // Thin wall is rotated so its 0.002 width lies along the sweep axis.
        let thin_obb = Shape::Obb(
            Obb::from_axes(
                [0.0; 3],
                [5.0, 0.001, 5.0],
                [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            )
            .unwrap(),
        );
        let rotated_sphere = Shape::Sphere(Sphere::new([-100.0, 0.0, 0.0], 0.1).unwrap());
        let hit = sweep_shape(&rotated_sphere, [1.0, 0.0, 0.0], 100_000.0, &thin_obb)
            .unwrap()
            .unwrap();
        assert!(f32_approx(hit.toi, 99.899 / 100_000.0, 1.0e-6));
        assert!(v_approx(hit.normal, [-1.0, 0.0, 0.0], 2.0e-2));
    }

    #[test]
    fn sweep_tangent_miss_and_start_overlap_cases() {
        let moving = Shape::Sphere(Sphere::new([-5.0, 1.0, 0.0], 0.5).unwrap());
        let target = Shape::Sphere(Sphere::new([0.0, 0.0, 0.0], 0.5).unwrap());
        let tangent = sweep_shape(&moving, [1.0, 0.0, 0.0], 10.0, &target)
            .unwrap()
            .unwrap();
        assert!(f32_approx(tangent.toi, 0.5, 2.0e-3));
        assert!(v_unit(tangent.normal));
        assert!(tangent.normal[1] > 0.95);

        let miss = Shape::Sphere(Sphere::new([-5.0, 1.01, 0.0], 0.5).unwrap());
        assert!(sweep_shape(&miss, [1.0, 0.0, 0.0], 10.0, &target)
            .unwrap()
            .is_none());

        let slight = Shape::Sphere(Sphere::new([-5.0, 0.99, 0.0], 0.5).unwrap());
        let hit = sweep_shape(&slight, [1.0, 0.0, 0.0], 10.0, &target)
            .unwrap()
            .unwrap();
        let expected_x = -(1.0f32 - 0.99 * 0.99).sqrt();
        let expected_toi = (5.0 + expected_x) / 10.0;
        assert!(f32_approx(hit.toi, expected_toi, 2.0e-3));
        let inv = 1.0 / (expected_x * expected_x + 0.99 * 0.99).sqrt();
        assert!(v_approx(
            hit.normal,
            [expected_x * inv, 0.99 * inv, 0.0],
            2.0e-2
        ));

        // Starting overlap returns toi = 0 with normal away from the target.
        let overlap_a = Shape::Sphere(Sphere::new([0.0; 3], 1.0).unwrap());
        let overlap_b = Shape::Sphere(Sphere::new([0.5, 0.0, 0.0], 1.0).unwrap());
        let hit = sweep_shape(&overlap_a, [1.0, 0.0, 0.0], 1.0, &overlap_b)
            .unwrap()
            .unwrap();
        assert!(f32_approx(hit.toi, 0.0, 0.0));
        assert!(v_approx(hit.normal, [-1.0, 0.0, 0.0], 1.0e-3));
        let cp = closest_point_on_shape(hit.point, &overlap_a).unwrap();
        assert!(cp.distance <= 1.0e-3);

        let box_a = Shape::Aabb(Aabb::new([-1.0; 3], [1.0; 3]).unwrap());
        let box_b = Shape::Aabb(Aabb::new([0.5, -1.0, -1.0], [1.5, 1.0, 1.0]).unwrap());
        let hit = sweep_shape(&box_a, [1.0, 0.0, 0.0], 1.0, &box_b)
            .unwrap()
            .unwrap();
        assert!(f32_approx(hit.toi, 0.0, 0.0));
        assert!(hit.normal[0] < -0.5);
        assert!(v_unit(hit.normal));
        let cp = closest_point_on_shape(hit.point, &box_a).unwrap();
        assert!(cp.distance <= 1.0e-3);

        let touch_a = Shape::Sphere(Sphere::new([0.0; 3], 1.0).unwrap());
        let touch_b = Shape::Sphere(Sphere::new([2.0, 0.0, 0.0], 1.0).unwrap());
        let hit = sweep_shape(&touch_a, [1.0, 0.0, 0.0], 1.0, &touch_b)
            .unwrap()
            .unwrap();
        assert!(f32_approx(hit.toi, 0.0, 0.0));
        assert!(v_unit(hit.normal));
        assert!(hit.normal[0] < -0.5);
    }

    #[test]
    fn sweep_max_distance_boundary_and_determinism() {
        let moving = Shape::Sphere(Sphere::new([0.0; 3], 0.5).unwrap());
        let target = Shape::Sphere(Sphere::new([5.0, 0.0, 0.0], 1.0).unwrap());
        assert!(sweep_shape(&moving, [1.0, 0.0, 0.0], 3.49, &target)
            .unwrap()
            .is_none());
        let exact = sweep_shape(&moving, [1.0, 0.0, 0.0], 3.5, &target)
            .unwrap()
            .unwrap();
        assert!(f32_approx(exact.toi, 1.0, 1.0e-5));
        let longer = sweep_shape(&moving, [1.0, 0.0, 0.0], 3.51, &target)
            .unwrap()
            .unwrap();
        assert!(f32_approx(longer.toi, 3.5 / 3.51, 2.0e-4));

        let first = sweep_shape(&moving, [1.0, 0.0, 0.0], 10.0, &target)
            .unwrap()
            .unwrap();
        let second = sweep_shape(&moving, [1.0, 0.0, 0.0], 10.0, &target)
            .unwrap()
            .unwrap();
        let scaled = sweep_shape(&moving, [4.0, 0.0, 0.0], 10.0, &target)
            .unwrap()
            .unwrap();
        assert_eq!(first, second);
        assert_eq!(first, scaled);
    }

    #[test]
    fn world_penetration_corner_multi_and_bounded_limits() {
        let f = CollisionFilter::physics_world();
        let mut world = CollisionWorld::new();
        let insert_box = |world: &mut CollisionWorld, id: u32, min: [f32; 3], max: [f32; 3]| {
            world
                .insert(Collider {
                    id: ColliderId(id),
                    shape: Shape::Aabb(Aabb::new(min, max).unwrap()),
                    filter: f,
                    kind: ColliderKind::Static,
                    enabled: true,
                })
                .unwrap();
        };
        // Wall X is higher id than wall Y to prove ordering is by ColliderId.
        insert_box(&mut world, 5, [0.5, -5.0, -5.0], [2.0, 5.0, 5.0]);
        insert_box(&mut world, 2, [-5.0, 0.5, -5.0], [5.0, 2.0, 5.0]);
        insert_box(&mut world, 7, [-5.0, -5.0, 0.5], [5.0, 5.0, 2.0]);
        let query = Shape::Sphere(Sphere::new([0.0; 3], 1.0).unwrap());
        let response = world.resolve_penetration(&query, f).unwrap();
        assert!(response.resolved);
        assert!(response.iterations <= MAX_PENETRATION_ITERATIONS);
        assert!(f32_approx(response.correction[0], -0.5, 1.0e-3));
        assert!(f32_approx(response.correction[1], -0.5, 1.0e-3));
        assert!(f32_approx(response.correction[2], -0.5, 1.0e-3));
        let ids: Vec<ColliderId> = response.contacts.iter().map(|c| c.collider_id).collect();
        assert_eq!(ids, vec![ColliderId(2), ColliderId(5), ColliderId(7)]);
        assert_eq!(response.shape, translate(&query, response.correction));
        // No sticking: resolving the resolved shape is a no-op.
        let again = world.resolve_penetration(&response.shape, f).unwrap();
        assert!(again.resolved);
        assert!(f32_approx(again.correction[0], 0.0, 1.0e-5));
        assert!(f32_approx(again.correction[1], 0.0, 1.0e-5));
        assert!(f32_approx(again.correction[2], 0.0, 1.0e-5));
        assert_eq!(again.iterations, 0);
        assert!(again.contacts.is_empty());

        // Empty world and non-overlapping queries are resolved in zero passes.
        let empty = CollisionWorld::new();
        let clean = empty.resolve_penetration(&query, f).unwrap();
        assert!(clean.resolved);
        assert_eq!(clean.iterations, 0);
        assert!(clean.contacts.is_empty());
        assert_eq!(clean.shape, query);
        assert_eq!(clean.correction, [0.0; 3]);
    }

    #[test]
    fn world_penetration_bounded_limits_and_config_errors() {
        let f = CollisionFilter::physics_world();
        // Impossible squeeze between two walls: bounded iterations, deterministic failure.
        let mut squeeze = CollisionWorld::new();
        let insert = |world: &mut CollisionWorld, id: u32, min: [f32; 3], max: [f32; 3]| {
            world
                .insert(Collider {
                    id: ColliderId(id),
                    shape: Shape::Aabb(Aabb::new(min, max).unwrap()),
                    filter: f,
                    kind: ColliderKind::Static,
                    enabled: true,
                })
                .unwrap();
        };
        insert(&mut squeeze, 1, [-2.0, -2.0, -2.0], [0.25, 2.0, 2.0]);
        insert(&mut squeeze, 2, [1.75, -2.0, -2.0], [4.0, 2.0, 2.0]);
        let trapped = Shape::Sphere(Sphere::new([1.0, 0.0, 0.0], 1.0).unwrap());
        let config = PenetrationSolverConfig {
            max_iterations: 4,
            ..PenetrationSolverConfig::default()
        };
        let first = squeeze
            .resolve_penetration_with_config(&trapped, f, config)
            .unwrap();
        let second = squeeze
            .resolve_penetration_with_config(&trapped, f, config)
            .unwrap();
        assert_eq!(first, second);
        assert!(!first.resolved);
        assert_eq!(first.iterations, 4);
        assert!(first.correction.iter().all(|v| v.is_finite()));
        assert!(v_len(first.correction) <= config.max_correction);
        assert!(!first.contacts.is_empty());

        // Correction cap returns a bounded, unresolved response without mutating the world.
        let world_len = squeeze.len();
        let capped = squeeze
            .resolve_penetration_with_config(
                &trapped,
                f,
                PenetrationSolverConfig {
                    max_correction: 0.1,
                    ..PenetrationSolverConfig::default()
                },
            )
            .unwrap();
        assert!(!capped.resolved);
        assert!(v_len(capped.correction) <= 0.1 + 1.0e-6);
        assert_eq!(squeeze.len(), world_len);
    }

    #[test]
    fn world_penetration_rejects_invalid_config_and_shapes() {
        let f = CollisionFilter::physics_world();
        let mut squeeze = CollisionWorld::new();
        squeeze
            .insert(Collider {
                id: ColliderId(1),
                shape: Shape::Aabb(Aabb::new([-2.0; 3], [0.25, 2.0, 2.0]).unwrap()),
                filter: f,
                kind: ColliderKind::Static,
                enabled: true,
            })
            .unwrap();
        let trapped = Shape::Sphere(Sphere::new([0.0; 3], 1.0).unwrap());
        // Invalid config and shape errors are typed.
        assert!(squeeze
            .resolve_penetration_with_config(
                &trapped,
                f,
                PenetrationSolverConfig {
                    max_iterations: 0,
                    ..PenetrationSolverConfig::default()
                }
            )
            .is_err());
        assert!(squeeze
            .resolve_penetration_with_config(
                &trapped,
                f,
                PenetrationSolverConfig {
                    max_iterations: MAX_PENETRATION_ITERATIONS + 1,
                    ..PenetrationSolverConfig::default()
                }
            )
            .is_err());
        assert!(squeeze
            .resolve_penetration_with_config(
                &trapped,
                f,
                PenetrationSolverConfig {
                    tolerance: -1.0,
                    ..PenetrationSolverConfig::default()
                }
            )
            .is_err());
        assert!(squeeze
            .resolve_penetration_with_config(
                &trapped,
                f,
                PenetrationSolverConfig {
                    max_correction: 0.0,
                    ..PenetrationSolverConfig::default()
                }
            )
            .is_err());
        let invalid_shape = Shape::Sphere(Sphere {
            center: [0.0; 3],
            radius: f32::NAN,
        });
        assert!(squeeze.resolve_penetration(&invalid_shape, f).is_err());
    }

    #[test]
    fn world_queries_stable_ties_and_collider_limit() {
        let f = CollisionFilter::physics_world();
        let mut world = CollisionWorld::new();
        for id in [7u32, 3, 5] {
            world
                .insert(Collider {
                    id: ColliderId(id),
                    shape: Shape::Aabb(Aabb::new([2.0, -1.0, -1.0], [3.0, 1.0, 1.0]).unwrap()),
                    filter: f,
                    kind: ColliderKind::Static,
                    enabled: true,
                })
                .unwrap();
        }
        let ray_hits = world
            .raycast([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 10.0, f)
            .unwrap();
        let ray_ids: Vec<ColliderId> = ray_hits
            .iter()
            .map(|h| h.collider_id.unwrap_or(ColliderId(u32::MAX)))
            .collect();
        assert_eq!(ray_ids, vec![ColliderId(3), ColliderId(5), ColliderId(7)]);
        let sweep_hits = world
            .sweep(
                &Shape::Sphere(Sphere::new([0.0; 3], 0.25).unwrap()),
                [1.0, 0.0, 0.0],
                10.0,
                f,
            )
            .unwrap();
        let sweep_ids: Vec<ColliderId> = sweep_hits
            .iter()
            .map(|h| h.collider_id.unwrap_or(ColliderId(u32::MAX)))
            .collect();
        assert_eq!(sweep_ids, vec![ColliderId(3), ColliderId(5), ColliderId(7)]);
        assert!(sweep_hits.windows(2).all(|w| w[0].toi <= w[1].toi));

        // MAX_COLLIDERS boundary and duplicate precedence at the limit.
        let mut limit_world = CollisionWorld::new();
        for id in 0..MAX_COLLIDERS {
            limit_world
                .insert(Collider {
                    id: ColliderId(id as u32),
                    shape: Shape::Sphere(Sphere::new([0.0; 3], 0.0).unwrap()),
                    filter: f,
                    kind: ColliderKind::Static,
                    enabled: true,
                })
                .unwrap();
        }
        assert_eq!(limit_world.len(), MAX_COLLIDERS);
        assert!(matches!(
            limit_world.insert(Collider {
                id: ColliderId(MAX_COLLIDERS as u32),
                shape: Shape::Sphere(Sphere::new([0.0; 3], 0.0).unwrap()),
                filter: f,
                kind: ColliderKind::Static,
                enabled: true,
            }),
            Err(CollisionError::TooManyColliders { limit }) if limit == MAX_COLLIDERS
        ));
        assert!(matches!(
            limit_world.insert(Collider {
                id: ColliderId(0),
                shape: Shape::Sphere(Sphere::new([0.0; 3], 0.0).unwrap()),
                filter: f,
                kind: ColliderKind::Static,
                enabled: true,
            }),
            Err(CollisionError::DuplicateCollider(ColliderId(0)))
        ));
        assert_eq!(limit_world.len(), MAX_COLLIDERS);
    }

    #[test]
    fn deterministic_benchmark_smoke_without_time() {
        fn fold_run() -> (u64, u32) {
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            let mut ops = 0u32;
            let mut mix = |value: f32| {
                hash ^= u64::from(value.to_bits());
                hash = hash.wrapping_mul(0x100_0000_01b3);
            };
            let shapes = [
                Shape::Sphere(Sphere::new([0.0; 3], 0.5).unwrap()),
                Shape::Capsule(Capsule::vertical([0.0; 3], 1.0, 0.25).unwrap()),
                Shape::Aabb(Aabb::new([-0.5; 3], [0.5; 3]).unwrap()),
                Shape::Obb(rot_z_obb([0.0; 3], [0.5, 0.5, 0.5], 0.7)),
            ];
            for i in 0..64u32 {
                let fi = i as f32;
                let moving = translate(&shapes[(i as usize) % 4], [-4.0, 0.0, 0.0]);
                let target = translate(&shapes[((i as usize) * 3 + 1) % 4], [fi * 0.01, 0.0, 0.0]);
                if let Some(hit) = sweep_shape(&moving, [1.0, 0.25, 0.0], 10.0, &target).unwrap() {
                    mix(hit.toi);
                    mix(hit.normal[0]);
                    ops += 1;
                }
                let ray = raycast_shape([-4.0, 0.1, 0.0], [1.0, 0.25, 0.0], 10.0, &target).unwrap();
                if let Some(hit) = ray {
                    mix(hit.t);
                    mix(hit.normal[1]);
                    ops += 1;
                }
                let cp = closest_points_shapes(&moving, &target).unwrap();
                mix(cp.distance);
                mix(cp.normal[2]);
                ops += 1;
                if let Some(pen) = resolve_penetration(&moving, &target).unwrap() {
                    mix(pen.depth);
                    mix(pen.normal[0]);
                    mix(pen.correction[1]);
                    ops += 1;
                }
                let overlap = overlap_shapes(&moving, &target).unwrap();
                mix(if overlap { 1.0 } else { 0.0 });
                ops += 1;
            }
            (hash, ops)
        }
        let first = fold_run();
        let second = fold_run();
        assert_eq!(first, second);
        assert_ne!(first.0, 0);
        assert!(first.1 > 0);
    }
}
