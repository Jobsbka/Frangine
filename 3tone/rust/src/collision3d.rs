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
        let a = [center[0], center[1] - half_height, center[2]];
        let b = [center[0], center[1] + half_height, center[2]];
        Self::new(a, b, radius)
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
        let m = [margin, margin, margin];
        Self::new(vec_sub(self.min, m), vec_add(self.max, m))
    }

    #[must_use]
    /// Compute the tight AABB enclosing a slice of points, or `None` if empty.
    pub fn from_points(points: &[[f32; 3]]) -> Option<Self> {
        let mut it = points.iter().copied();
        let first = it.next()?;
        let mut min = first;
        let mut max = first;
        for p in it {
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
            let n = vec_len(axis);
            if !n.is_finite() || n <= COLLISION_EPSILON {
                return Err(CollisionError::DegenerateAxes);
            }
            // Keep provided direction but normalize to avoid drift.
            out_axes[i] = vec_scale(axis, 1.0 / n);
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
    pub fn to_aabb(&self) -> Aabb {
        // Conservative enclosure.
        let mut r = [0.0f32; 3];
        for i in 0..3 {
            r[0] += self.axes[i][0].abs() * self.half_extents[i];
            r[1] += self.axes[i][1].abs() * self.half_extents[i];
            r[2] += self.axes[i][2].abs() * self.half_extents[i];
        }
        Aabb {
            min: vec_sub(self.center, r),
            max: vec_add(self.center, r),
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
    pub fn bounding_aabb(&self) -> Aabb {
        match self {
            Self::Sphere(s) => Aabb {
                min: vec_sub(s.center, [s.radius, s.radius, s.radius]),
                max: vec_add(s.center, [s.radius, s.radius, s.radius]),
            },
            Self::Capsule(s) => {
                let min = vec_min(s.a, s.b);
                let max = vec_max(s.a, s.b);
                let r = [s.radius, s.radius, s.radius];
                Aabb {
                    min: vec_sub(min, r),
                    max: vec_add(max, r),
                }
            }
            Self::Aabb(a) => *a,
            Self::Obb(o) => o.to_aabb(),
        }
    }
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
        let direction = ensure_finite3(direction, "ray.direction")?;
        let n = vec_len(direction);
        if !n.is_finite() || n <= COLLISION_EPSILON {
            return Err(CollisionError::DegenerateDirection);
        }
        // Accept near-unit directions but normalize for stable `t = distance` semantics.
        let dir = vec_scale(direction, 1.0 / n);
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
        let direction = ensure_finite3(direction, "shape_cast.direction")?;
        let n = vec_len(direction);
        if !n.is_finite() || n <= COLLISION_EPSILON {
            return Err(CollisionError::DegenerateDirection);
        }
        let max_distance = ensure_finite(max_distance, "shape_cast.max_distance")?;
        if max_distance <= 0.0 {
            return Err(CollisionError::InvalidMaxDistance { max_distance });
        }
        Ok(Self {
            shape,
            direction: vec_scale(direction, 1.0 / n),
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
        // Maybe inside; report entry at 0 if inside.
        if tmax >= 0.0 && tmin < 0.0 && tmax <= max_distance + RAY_EPSILON {
            let point = ray.point_at(0.0);
            let normal = if has_normal {
                hit_normal
            } else {
                [-ray.direction[0], -ray.direction[1], -ray.direction[2]]
            };
            return Ok(Some(make_hit(0.0, point, normal, collider_id, layer)));
        }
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
    let ab = vec_sub(b, a);
    let ao = vec_sub(ray.origin, a);
    let ab_len2 = vec_dot(ab, ab);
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
    match shape {
        Shape::Sphere(s) => ray_sphere(ray, *s, max_distance, collider_id, layer),
        Shape::Capsule(s) => ray_capsule(ray, *s, max_distance, collider_id, layer),
        Shape::Aabb(s) => ray_aabb(ray, *s, max_distance, collider_id, layer),
        Shape::Obb(s) => ray_obb(ray, *s, max_distance, collider_id, layer),
    }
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
    let closest = [
        clamp(point[0], b.min[0], b.max[0]),
        clamp(point[1], b.min[1], b.max[1]),
        clamp(point[2], b.min[2], b.max[2]),
    ];
    let v = vec_sub(point, closest);
    let d2 = vec_len_sq(v);
    if d2 > COLLISION_EPSILON * COLLISION_EPSILON {
        let d = d2.sqrt();
        return (closest, vec_scale(v, 1.0 / d));
    }
    // Point inside: choose nearest face.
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
    let clamped = [
        clamp(local[0], -o.half_extents[0], o.half_extents[0]),
        clamp(local[1], -o.half_extents[1], o.half_extents[1]),
        clamp(local[2], -o.half_extents[2], o.half_extents[2]),
    ];
    let closest = vec_add(
        vec_add(
            vec_add(o.center, vec_scale(o.axes[0], clamped[0])),
            vec_scale(o.axes[1], clamped[1]),
        ),
        vec_scale(o.axes[2], clamped[2]),
    );
    let v = vec_sub(point, closest);
    let d2 = vec_len_sq(v);
    if d2 > COLLISION_EPSILON * COLLISION_EPSILON {
        let d = d2.sqrt();
        return (closest, vec_scale(v, 1.0 / d));
    }
    // Inside: nearest face in local space.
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
    let mut n_local = [0.0f32; 3];
    n_local[best_axis] = best_sign;
    let normal = vec_add(
        vec_add(
            vec_scale(o.axes[0], n_local[0]),
            vec_scale(o.axes[1], n_local[1]),
        ),
        vec_scale(o.axes[2], n_local[2]),
    );
    (closest, normal)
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

fn segment_aabb_distance_sq(a: [f32; 3], b: [f32; 3], aabb: Aabb) -> f32 {
    // Convex distance function along segment => ternary search.
    let d = vec_sub(b, a);
    let f = |t: f32| -> f32 {
        let p = vec_add(a, vec_scale(d, t));
        let c = [
            clamp(p[0], aabb.min[0], aabb.max[0]),
            clamp(p[1], aabb.min[1], aabb.max[1]),
            clamp(p[2], aabb.min[2], aabb.max[2]),
        ];
        vec_len_sq(vec_sub(p, c))
    };
    let mut lo = 0.0f32;
    let mut hi = 1.0f32;
    let mut best = f(0.0).min(f(1.0));
    // Also check t where point projects into slab boundaries per axis? ternary is enough.
    for _ in 0..48 {
        let m1 = lo + (hi - lo) / 3.0;
        let m2 = hi - (hi - lo) / 3.0;
        let f1 = f(m1);
        let f2 = f(m2);
        if f1 < best {
            best = f1;
        }
        if f2 < best {
            best = f2;
        }
        if f1 > f2 {
            lo = m1;
        } else {
            hi = m2;
        }
    }
    best.min(f(lo)).min(f(hi))
}

fn segment_obb_distance_sq(a: [f32; 3], b: [f32; 3], obb: Obb) -> f32 {
    // Transform to OBB local space.
    let to_local = |p: [f32; 3]| -> [f32; 3] {
        let rel = vec_sub(p, obb.center);
        [
            vec_dot(rel, obb.axes[0]),
            vec_dot(rel, obb.axes[1]),
            vec_dot(rel, obb.axes[2]),
        ]
    };
    let la = to_local(a);
    let lb = to_local(b);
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
    segment_aabb_distance_sq(la, lb, local_aabb)
}

/// Whether a point lies inside or on the boundary of a shape.
pub fn overlap_point_shape(point: [f32; 3], shape: &Shape) -> Result<bool, CollisionError> {
    let point = ensure_finite3(point, "point")?;
    shape.validate()?;
    Ok(match shape {
        Shape::Sphere(s) => {
            vec_len_sq(vec_sub(point, s.center))
                <= (s.radius + COLLISION_EPSILON) * (s.radius + COLLISION_EPSILON)
        }
        Shape::Capsule(c) => {
            point_capsule_distance_sq(point, *c)
                <= (c.radius + COLLISION_EPSILON) * (c.radius + COLLISION_EPSILON)
        }
        Shape::Aabb(b) => {
            point[0] >= b.min[0] - COLLISION_EPSILON
                && point[0] <= b.max[0] + COLLISION_EPSILON
                && point[1] >= b.min[1] - COLLISION_EPSILON
                && point[1] <= b.max[1] + COLLISION_EPSILON
                && point[2] >= b.min[2] - COLLISION_EPSILON
                && point[2] <= b.max[2] + COLLISION_EPSILON
        }
        Shape::Obb(o) => {
            let rel = vec_sub(point, o.center);
            let local = [
                vec_dot(rel, o.axes[0]),
                vec_dot(rel, o.axes[1]),
                vec_dot(rel, o.axes[2]),
            ];
            local[0].abs() <= o.half_extents[0] + COLLISION_EPSILON
                && local[1].abs() <= o.half_extents[1] + COLLISION_EPSILON
                && local[2].abs() <= o.half_extents[2] + COLLISION_EPSILON
        }
    })
}

fn overlap_sphere_sphere(a: Sphere, b: Sphere) -> bool {
    let r = a.radius + b.radius + COLLISION_EPSILON;
    vec_len_sq(vec_sub(a.center, b.center)) <= r * r
}
fn overlap_sphere_aabb(s: Sphere, b: Aabb) -> bool {
    let closest = [
        clamp(s.center[0], b.min[0], b.max[0]),
        clamp(s.center[1], b.min[1], b.max[1]),
        clamp(s.center[2], b.min[2], b.max[2]),
    ];
    vec_len_sq(vec_sub(s.center, closest))
        <= (s.radius + COLLISION_EPSILON) * (s.radius + COLLISION_EPSILON)
}
fn overlap_sphere_capsule(s: Sphere, c: Capsule) -> bool {
    let (closest, _) = point_segment_closest(s.center, c.a, c.b);
    let r = s.radius + c.radius + COLLISION_EPSILON;
    vec_len_sq(vec_sub(s.center, closest)) <= r * r
}
fn overlap_capsule_capsule(a: Capsule, b: Capsule) -> bool {
    let (pa, pb, _, _) = segment_segment_closest(a.a, a.b, b.a, b.b);
    let r = a.radius + b.radius + COLLISION_EPSILON;
    vec_len_sq(vec_sub(pa, pb)) <= r * r
}
fn overlap_capsule_aabb(c: Capsule, b: Aabb) -> bool {
    let dist2 = segment_aabb_distance_sq(c.a, c.b, b);
    let r = c.radius + COLLISION_EPSILON;
    dist2 <= r * r
}
fn overlap_sphere_obb(s: Sphere, o: Obb) -> bool {
    let (closest, _) = closest_point_obb(s.center, o);
    vec_len_sq(vec_sub(s.center, closest))
        <= (s.radius + COLLISION_EPSILON) * (s.radius + COLLISION_EPSILON)
}
fn overlap_capsule_obb(c: Capsule, o: Obb) -> bool {
    let dist2 = segment_obb_distance_sq(c.a, c.b, o);
    let r = c.radius + COLLISION_EPSILON;
    dist2 <= r * r
}

fn overlap_obb_obb(a: Obb, b: Obb) -> bool {
    // SAT on A's axes, B's axes, and cross products.
    let r = vec_sub(b.center, a.center);
    // Axes to test: 3 + 3 + 9 = 15
    let mut axes: [[f32; 3]; 15] = [[0.0; 3]; 15];
    axes[..3].copy_from_slice(&a.axes);
    axes[3..6].copy_from_slice(&b.axes);
    let mut k = 6usize;
    for i in 0..3 {
        for j in 0..3 {
            axes[k] = vec_cross(a.axes[i], b.axes[j]);
            k += 1;
        }
    }
    for axis in axes.iter().copied() {
        let len2 = vec_len_sq(axis);
        if len2 <= COLLISION_EPSILON * COLLISION_EPSILON {
            continue; // parallel axes
        }
        // Project both OBBs onto axis
        let dist = vec_dot(r, axis).abs();
        let ra = a.half_extents[0] * vec_dot(a.axes[0], axis).abs()
            + a.half_extents[1] * vec_dot(a.axes[1], axis).abs()
            + a.half_extents[2] * vec_dot(a.axes[2], axis).abs();
        let rb = b.half_extents[0] * vec_dot(b.axes[0], axis).abs()
            + b.half_extents[1] * vec_dot(b.axes[1], axis).abs()
            + b.half_extents[2] * vec_dot(b.axes[2], axis).abs();
        if dist > ra + rb + COLLISION_EPSILON * len2.sqrt() {
            return false;
        }
    }
    true
}

fn overlap_aabb_obb(a: Aabb, b: Obb) -> bool {
    let center = a.center();
    let he = vec_scale(a.extents(), 0.5);
    let a_obb = Obb {
        center,
        half_extents: he,
        axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    };
    overlap_obb_obb(a_obb, b)
}

/// Whether two shapes overlap or touch.
pub fn overlap_shapes(a: &Shape, b: &Shape) -> Result<bool, CollisionError> {
    a.validate()?;
    b.validate()?;
    Ok(match (a, b) {
        (Shape::Sphere(sa), Shape::Sphere(sb)) => overlap_sphere_sphere(*sa, *sb),
        (Shape::Sphere(s), Shape::Aabb(bb)) | (Shape::Aabb(bb), Shape::Sphere(s)) => {
            overlap_sphere_aabb(*s, *bb)
        }
        (Shape::Sphere(s), Shape::Capsule(c)) | (Shape::Capsule(c), Shape::Sphere(s)) => {
            overlap_sphere_capsule(*s, *c)
        }
        (Shape::Sphere(s), Shape::Obb(o)) | (Shape::Obb(o), Shape::Sphere(s)) => {
            overlap_sphere_obb(*s, *o)
        }
        (Shape::Aabb(aa), Shape::Aabb(ab)) => aa.intersects(ab),
        (Shape::Capsule(ca), Shape::Capsule(cb)) => overlap_capsule_capsule(*ca, *cb),
        (Shape::Capsule(c), Shape::Aabb(bb)) | (Shape::Aabb(bb), Shape::Capsule(c)) => {
            overlap_capsule_aabb(*c, *bb)
        }
        (Shape::Capsule(c), Shape::Obb(o)) | (Shape::Obb(o), Shape::Capsule(c)) => {
            overlap_capsule_obb(*c, *o)
        }
        (Shape::Aabb(aa), Shape::Obb(ob)) => overlap_aabb_obb(*aa, *ob),
        (Shape::Obb(oa), Shape::Aabb(ab)) => overlap_aabb_obb(*ab, *oa),
        (Shape::Obb(oa), Shape::Obb(ob)) => overlap_obb_obb(*oa, *ob),
    })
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
    if overlap_obb_obb(a, b) {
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
pub fn closest_points_shapes(a: &Shape, b: &Shape) -> Result<ClosestPoints, CollisionError> {
    a.validate()?;
    b.validate()?;
    closest_points_pair(a, b)
}
fn translate_shape(shape: &Shape, delta: [f32; 3]) -> Shape {
    match *shape {
        Shape::Sphere(s) => Shape::Sphere(Sphere {
            center: vec_add(s.center, delta),
            radius: s.radius,
        }),
        Shape::Capsule(c) => Shape::Capsule(Capsule {
            a: vec_add(c.a, delta),
            b: vec_add(c.b, delta),
            radius: c.radius,
        }),
        Shape::Aabb(b) => Shape::Aabb(Aabb {
            min: vec_add(b.min, delta),
            max: vec_add(b.max, delta),
        }),
        Shape::Obb(o) => Shape::Obb(Obb {
            center: vec_add(o.center, delta),
            half_extents: o.half_extents,
            axes: o.axes,
        }),
    }
}

/// Sweep a shape (sphere or capsule, but works for any shape) against a static shape.
/// Returns TOI in `[0, 1]` as fraction of `max_distance` along normalized `direction`.
pub fn sweep_shape(
    moving: &Shape,
    direction: [f32; 3],
    max_distance: f32,
    target: &Shape,
) -> Result<Option<SweepHit>, CollisionError> {
    moving.validate()?;
    target.validate()?;
    let direction = ensure_finite3(direction, "sweep.direction")?;
    let dir_len = vec_len(direction);
    if !dir_len.is_finite() || dir_len <= COLLISION_EPSILON {
        return Err(CollisionError::DegenerateDirection);
    }
    let max_distance = ensure_finite(max_distance, "sweep.max_distance")?;
    if max_distance <= 0.0 {
        return Err(CollisionError::InvalidMaxDistance { max_distance });
    }
    let dir = vec_scale(direction, 1.0 / dir_len);

    // Initial overlap => TOI 0.
    if overlap_shapes(moving, target)? {
        let cp = closest_points_shapes(moving, target)?;
        let normal = if vec_len_sq(cp.normal) > COLLISION_EPSILON * COLLISION_EPSILON {
            cp.normal
        } else {
            // Fallback: push out opposite movement.
            vec_scale(dir, -1.0)
        };
        // Normal should point away from target (static shape), i.e. from target to moving.
        let normal = if vec_dot(normal, dir) > 0.0 {
            vec_scale(normal, -1.0)
        } else {
            normal
        };
        return Ok(Some(SweepHit {
            toi: 0.0,
            point: cp.point_a,
            normal,
            collider_id: None,
            layer: CollisionLayer(0),
        }));
    }

    // Quick reject by distance.
    let end = translate_shape(moving, vec_scale(dir, max_distance));
    let cp_end = closest_points_shapes(&end, target)?;
    if cp_end.distance > COLLISION_EPSILON && !overlap_shapes(&end, target)? {
        // Could still miss but also could pass through thin shapes? For convex-vs-convex sweep with binary search
        // we need to detect if any point along path overlaps. Binary search assumes monotonicity of separation in some cases,
        // which is not always true. So sample coarsely then refine.
    }

    // Coarse sampling to detect penetration interval (handles pass-through for thin targets).
    let steps = 24usize;
    let mut hit_hi: Option<f32> = None;
    let mut prev_t = 0.0f32;
    for i in 1..=steps {
        let t = (i as f32) / (steps as f32);
        let moved = translate_shape(moving, vec_scale(dir, max_distance * t));
        if overlap_shapes(&moved, target)? {
            hit_hi = Some(t);
            break;
        }
        prev_t = t;
    }
    let Some(mut hi) = hit_hi else {
        return Ok(None);
    };
    let mut lo = prev_t;
    // Refine.
    for _ in 0..32 {
        let mid = 0.5 * (lo + hi);
        let moved = translate_shape(moving, vec_scale(dir, max_distance * mid));
        if overlap_shapes(&moved, target)? {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let toi = clamp(hi, 0.0, 1.0);
    let moved = translate_shape(moving, vec_scale(dir, max_distance * toi));
    let cp = closest_points_shapes(&moved, target)?;
    // Normal points away from static target.
    let mut normal = vec_sub(cp.point_a, cp.point_b);
    let nlen = vec_len(normal);
    normal = if nlen > COLLISION_EPSILON {
        vec_scale(normal, 1.0 / nlen)
    } else {
        // Use movement opposite as fallback.
        vec_scale(dir, -1.0)
    };
    Ok(Some(SweepHit {
        toi,
        point: cp.point_a,
        normal,
        collider_id: None,
        layer: CollisionLayer(0),
    }))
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
    pub fn insert(&mut self, collider: Collider) -> Result<ColliderId, CollisionError> {
        collider.shape.validate()?;
        if self.colliders.len() >= MAX_COLLIDERS {
            return Err(CollisionError::TooManyColliders {
                limit: MAX_COLLIDERS,
            });
        }
        let id = collider.id;
        if self.colliders.contains_key(&id.0) {
            return Err(CollisionError::DuplicateCollider(id));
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
    pub fn get_mut(&mut self, id: ColliderId) -> Option<&mut Collider> {
        self.colliders.get_mut(&id.0)
    }

    /// Replace the shape of an existing collider after validation.
    pub fn update_shape(&mut self, id: ColliderId, shape: Shape) -> Result<(), CollisionError> {
        shape.validate()?;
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
        let query_aabb = shape.bounding_aabb();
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
        // Validate direction/max_distance via ShapeCast-like checks.
        let direction = ensure_finite3(direction, "sweep.direction")?;
        let dir_len = vec_len(direction);
        if !dir_len.is_finite() || dir_len <= COLLISION_EPSILON {
            return Err(CollisionError::DegenerateDirection);
        }
        let max_distance = ensure_finite(max_distance, "sweep.max_distance")?;
        if max_distance <= 0.0 {
            return Err(CollisionError::InvalidMaxDistance { max_distance });
        }
        let dir = vec_scale(direction, 1.0 / dir_len);

        let start_aabb = shape.bounding_aabb();
        let end_shape = translate_shape(shape, vec_scale(dir, max_distance));
        let end_aabb = end_shape.bounding_aabb();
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
}
