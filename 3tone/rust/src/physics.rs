//! Deterministic rigid-body dynamics and constraints for 3Tone.
//!
//! The module provides a bounded, deterministic sequential-impulse solver with
//! semi-implicit Euler integration, fixed substeps, linear/angular damping,
//! point contacts (plane, sphere, oriented/AABB boxes), distance joints and
//! point-to-point (hinge) joints. All public entry points validate their inputs
//! and are transactional: on error the world state is left untouched.
//!
//! Determinism contract:
//! - bodies and constraints live in [`BTreeMap`] keyed by monotonic handles;
//! - contact pairs are generated in ascending handle order;
//! - solver iterations visit constraints then contacts in stable order;
//! - no hash maps, clocks, threads or random numbers are used.
//!
//! Limits and clamps are documented by the `MAX_*` constants and enforced with
//! typed [`PhysicsError`] values instead of panics.

use crate::json;
use std::collections::BTreeMap;
use std::fmt;

/// 3D vector layout `[x, y, z]`, right-handed, Y up.
pub type Vec3 = [f32; 3];
/// Quaternion layout `[x, y, z, w]` with unit length.
pub type Quat = [f32; 4];

/// Maximum number of bodies in a single world.
pub const MAX_BODIES: usize = 4_096;
/// Maximum number of constraints in a single world.
pub const MAX_CONSTRAINTS: usize = 4_096;
/// Maximum number of contacts generated per substep.
pub const MAX_CONTACTS: usize = 8_192;
/// Maximum number of solver iterations per substep.
pub const MAX_SOLVER_ITERATIONS: u32 = 64;
/// Maximum number of substeps per [`PhysicsWorld::step`] call.
pub const MAX_SUBSTEPS: u32 = 16;
/// Maximum accepted step duration in seconds.
pub const MAX_DT: f32 = 1.0;
/// Maximum accepted mass for a dynamic body.
pub const MAX_MASS: f32 = 1.0e9;
/// Maximum accepted restitution coefficient (perfectly elastic = 1).
pub const MAX_RESTITUTION: f32 = 1.0;
/// Maximum accepted Coulomb friction coefficient.
pub const MAX_FRICTION: f32 = 100.0;
/// Maximum accepted damping coefficient.
pub const MAX_DAMPING: f32 = 1_000.0;
/// Maximum accepted gravity vector magnitude.
pub const MAX_GRAVITY: f32 = 1.0e4;
/// Maximum accepted contact slop.
pub const MAX_CONTACT_SLOP: f32 = 1.0;
/// Maximum accepted restitution velocity threshold.
pub const MAX_RESTITUTION_THRESHOLD: f32 = 1.0e3;
/// Maximum accepted initial coordinate / anchor magnitude.
pub const MAX_COORDINATE: f32 = 1.0e6;
/// Maximum accepted shape radius or half-extent.
pub const MAX_SHAPE_EXTENT: f32 = 1.0e4;
/// Maximum linear speed after solver/impulse clamping.
pub const MAX_LINEAR_VELOCITY: f32 = 1.0e3;
/// Maximum angular speed (rad/s) after solver/impulse clamping.
pub const MAX_ANGULAR_VELOCITY: f32 = 200.0;
/// Maximum single impulse magnitude accepted by `apply_*_impulse`.
pub const MAX_IMPULSE: f32 = 1.0e6;
/// Maximum accumulated force magnitude.
pub const MAX_FORCE: f32 = 1.0e6;
/// Maximum accumulated torque magnitude.
pub const MAX_TORQUE: f32 = 1.0e6;
/// Maximum accumulated contact/joint impulse within one solver solve.
pub const MAX_SOLVER_IMPULSE: f32 = 1.0e6;
/// Maximum Baumgarte bias velocity used for penetration/error correction.
pub const MAX_BIAS_VELOCITY: f32 = 100.0;

const MAX_JSON_SAFE_INTEGER: u64 = (1_u64 << 53) - 1;
const CONTACT_BAUMGARTE: f32 = 0.2;
const JOINT_BAUMGARTE: f32 = 0.2;
const MIN_EFFECTIVE_MASS: f32 = 1.0e-9;
const MIN_QUAT_NORM: f32 = 1.0e-6;
const GEOMETRY_EPSILON: f32 = 1.0e-6;

/// Stable identifier of a body within a [`PhysicsWorld`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct BodyHandle(u64);

impl BodyHandle {
    /// Construct a handle from a persisted raw identifier; zero is rejected.
    #[must_use]
    pub const fn from_raw(raw: u64) -> Option<Self> {
        if raw == 0 {
            None
        } else {
            Some(Self(raw))
        }
    }

    /// Raw identifier used in JSON documents.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for BodyHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "body#{}", self.0)
    }
}

/// Stable identifier of a constraint within a [`PhysicsWorld`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ConstraintHandle(u64);

impl ConstraintHandle {
    /// Construct a handle from a persisted raw identifier; zero is rejected.
    #[must_use]
    pub const fn from_raw(raw: u64) -> Option<Self> {
        if raw == 0 {
            None
        } else {
            Some(Self(raw))
        }
    }

    /// Raw identifier used in JSON documents.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for ConstraintHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "constraint#{}", self.0)
    }
}

/// Typed errors returned by physics world operations.
#[derive(Clone, Debug, PartialEq)]
pub enum PhysicsError {
    /// A scalar or vector contains NaN/infinity.
    NonFinite(&'static str),
    /// A scalar is outside its documented range.
    OutOfRange {
        /// Name of the invalid field.
        field: &'static str,
        /// Invalid value.
        value: f32,
    },
    /// A vector magnitude exceeds its documented limit.
    MagnitudeLimit {
        /// Name of the invalid vector field.
        field: &'static str,
        /// Maximum allowed magnitude.
        limit: f32,
    },
    /// Mass is non-positive for a dynamic body or otherwise invalid.
    InvalidMass(f32),
    /// Computed inertia tensor is degenerate or non-finite.
    DegenerateInertia(&'static str),
    /// Orientation quaternion is zero, non-finite or non-normalizable.
    DegenerateOrientation,
    /// Referenced body handle does not exist.
    UnknownBody(BodyHandle),
    /// Referenced constraint handle does not exist.
    UnknownConstraint(ConstraintHandle),
    /// Constraint description is invalid (self-reference, bad rest length, ...).
    InvalidConstraint(&'static str),
    /// Body capacity exceeded.
    BodyLimit {
        /// Maximum number of rigid bodies.
        limit: usize,
    },
    /// Constraint capacity exceeded.
    ConstraintLimit {
        /// Maximum number of constraints.
        limit: usize,
    },
    /// Contact capacity exceeded during a substep.
    ContactLimit {
        /// Maximum number of contacts per substep.
        limit: usize,
    },
    /// Identifier space for bodies/constraints is exhausted.
    IdExhausted(&'static str),
    /// Step duration is not finite, non-positive or above `MAX_DT`.
    InvalidStep(f32),
    /// Solver iteration count is zero or above `MAX_SOLVER_ITERATIONS`.
    InvalidIterations(u32),
    /// Substeps count is zero or above `MAX_SUBSTEPS`.
    InvalidSubsteps(u32),
    /// World configuration field is invalid.
    InvalidConfig(&'static str),
    /// JSON schema version is unsupported.
    UnsupportedSchema(u64),
    /// JSON parsing/serialization failed.
    Serialization(String),
    /// Duplicate body/constraint identifier in a JSON document.
    DuplicateId(&'static str, u64),
    /// JSON object contains an unknown field.
    UnknownField(String),
    /// JSON object is missing a required field.
    MissingField(&'static str),
    /// JSON field has the wrong type or invalid value.
    InvalidField(&'static str),
    /// Arithmetic overflow/non-finite state during simulation.
    NumericOverflow(&'static str),
}

impl fmt::Display for PhysicsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite(ctx) => write!(f, "non-finite value in {ctx}"),
            Self::OutOfRange { field, value } => {
                write!(f, "{field} is out of range: {value}")
            }
            Self::MagnitudeLimit { field, limit } => {
                write!(f, "{field} magnitude exceeds limit {limit}")
            }
            Self::InvalidMass(mass) => write!(f, "invalid mass: {mass}"),
            Self::DegenerateInertia(ctx) => write!(f, "degenerate inertia tensor: {ctx}"),
            Self::DegenerateOrientation => f.write_str("degenerate orientation quaternion"),
            Self::UnknownBody(handle) => write!(f, "unknown body {handle}"),
            Self::UnknownConstraint(handle) => write!(f, "unknown constraint {handle}"),
            Self::InvalidConstraint(ctx) => write!(f, "invalid constraint: {ctx}"),
            Self::BodyLimit { limit } => write!(f, "body limit {limit} exceeded"),
            Self::ConstraintLimit { limit } => {
                write!(f, "constraint limit {limit} exceeded")
            }
            Self::ContactLimit { limit } => write!(f, "contact limit {limit} exceeded"),
            Self::IdExhausted(kind) => write!(f, "{kind} identifier space exhausted"),
            Self::InvalidStep(dt) => write!(f, "invalid step duration: {dt}"),
            Self::InvalidIterations(iterations) => {
                write!(f, "invalid solver iteration count: {iterations}")
            }
            Self::InvalidSubsteps(substeps) => write!(f, "invalid substep count: {substeps}"),
            Self::InvalidConfig(ctx) => write!(f, "invalid world config: {ctx}"),
            Self::UnsupportedSchema(version) => {
                write!(f, "unsupported physics schema version {version}")
            }
            Self::Serialization(message) => write!(f, "physics serialization error: {message}"),
            Self::DuplicateId(kind, raw) => write!(f, "duplicate {kind} id {raw}"),
            Self::UnknownField(name) => write!(f, "unknown field {name}"),
            Self::MissingField(name) => write!(f, "missing field {name}"),
            Self::InvalidField(name) => write!(f, "invalid field {name}"),
            Self::NumericOverflow(ctx) => write!(f, "numeric overflow in {ctx}"),
        }
    }
}

impl std::error::Error for PhysicsError {}

// ---------------------------------------------------------------------------
// Small deterministic vector/quaternion helpers (f32, no dependencies).
// ---------------------------------------------------------------------------

fn v_add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn v_sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn v_scale(a: Vec3, s: f32) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn v_dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn v_cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn v_len_sq(a: Vec3) -> f32 {
    v_dot(a, a)
}

fn v_len(a: Vec3) -> f32 {
    v_len_sq(a).sqrt()
}

fn v_is_finite(a: Vec3) -> bool {
    a[0].is_finite() && a[1].is_finite() && a[2].is_finite()
}

fn q_rotate(q: Quat, v: Vec3) -> Vec3 {
    let u = [q[0], q[1], q[2]];
    let t = v_scale(v_cross(u, v), 2.0);
    v_add(v_add(v, v_scale(t, q[3])), v_cross(u, t))
}

fn q_rotate_inv(q: Quat, v: Vec3) -> Vec3 {
    let conjugate = [-q[0], -q[1], -q[2], q[3]];
    q_rotate(conjugate, v)
}

fn q_mul(a: Quat, b: Quat) -> Quat {
    let (ax, ay, az, aw) = (a[0], a[1], a[2], a[3]);
    let (bx, by, bz, bw) = (b[0], b[1], b[2], b[3]);
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

fn q_normalize(q: Quat) -> Option<Quat> {
    if !q.iter().all(|v| v.is_finite()) {
        return None;
    }
    let norm_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    let norm = norm_sq.sqrt();
    if !norm.is_finite() || norm < MIN_QUAT_NORM {
        return None;
    }
    Some([q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm])
}

fn q_integrate(q: Quat, omega: Vec3, h: f32) -> Option<Quat> {
    let spin = [omega[0], omega[1], omega[2], 0.0];
    let delta = q_mul(spin, q);
    let integrated = [
        q[0] + 0.5 * h * delta[0],
        q[1] + 0.5 * h * delta[1],
        q[2] + 0.5 * h * delta[2],
        q[3] + 0.5 * h * delta[3],
    ];
    q_normalize(integrated)
}

fn tangent_basis(normal: Vec3) -> (Vec3, Vec3) {
    let reference = if normal[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let mut t1 = v_cross(normal, reference);
    let len = v_len(t1);
    if len > GEOMETRY_EPSILON {
        t1 = v_scale(t1, 1.0 / len);
    } else {
        t1 = [0.0, 0.0, 1.0];
    }
    let t2 = v_cross(normal, t1);
    (t1, t2)
}

// ---------------------------------------------------------------------------
// Validation helpers.
// ---------------------------------------------------------------------------

fn ensure_finite(value: f32, field: &'static str) -> Result<(), PhysicsError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(PhysicsError::NonFinite(field))
    }
}

fn ensure_finite_vec3(value: Vec3, field: &'static str) -> Result<(), PhysicsError> {
    if v_is_finite(value) {
        Ok(())
    } else {
        Err(PhysicsError::NonFinite(field))
    }
}

fn ensure_range(value: f32, min: f32, max: f32, field: &'static str) -> Result<(), PhysicsError> {
    ensure_finite(value, field)?;
    if value < min || value > max {
        return Err(PhysicsError::OutOfRange { field, value });
    }
    Ok(())
}

fn ensure_coordinate_vec3(value: Vec3, field: &'static str) -> Result<(), PhysicsError> {
    ensure_finite_vec3(value, field)?;
    for component in value {
        if !(-MAX_COORDINATE..=MAX_COORDINATE).contains(&component) {
            return Err(PhysicsError::OutOfRange {
                field,
                value: component,
            });
        }
    }
    Ok(())
}

fn ensure_magnitude(value: Vec3, limit: f32, field: &'static str) -> Result<(), PhysicsError> {
    ensure_finite_vec3(value, field)?;
    let limit_sq = limit * limit;
    if v_len_sq(value) > limit_sq {
        return Err(PhysicsError::MagnitudeLimit { field, limit });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Shapes and mass properties.
// ---------------------------------------------------------------------------

/// Collision/dynamics shape of a rigid body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    /// Sphere with positive radius.
    Sphere {
        /// Sphere radius in metres (positive).
        radius: f32,
    },
    /// Box with positive half-extents along local axes.
    Box {
        /// Half extents along local axes in metres (positive).
        half_extents: Vec3,
    },
}

impl Shape {
    /// Validate shape dimensions (finite and within documented limits).
    pub fn validate(&self) -> Result<(), PhysicsError> {
        match self {
            Self::Sphere { radius } => ensure_range(
                *radius,
                f32::MIN_POSITIVE,
                MAX_SHAPE_EXTENT,
                "sphere.radius",
            ),
            Self::Box { half_extents } => {
                for component in *half_extents {
                    ensure_range(
                        component,
                        f32::MIN_POSITIVE,
                        MAX_SHAPE_EXTENT,
                        "box.half_extents",
                    )?;
                }
                Ok(())
            }
        }
    }

    /// Diagonal inertia tensor in local body axes for the given mass.
    #[must_use]
    pub fn inertia_diagonal(&self, mass: f32) -> Vec3 {
        match self {
            Self::Sphere { radius } => {
                let inertia = 0.4 * mass * radius * radius;
                [inertia, inertia, inertia]
            }
            Self::Box { half_extents } => {
                let hx = half_extents[0];
                let hy = half_extents[1];
                let hz = half_extents[2];
                let factor = mass / 3.0;
                [
                    factor * (hy * hy + hz * hz),
                    factor * (hx * hx + hz * hz),
                    factor * (hx * hx + hy * hy),
                ]
            }
        }
    }

    /// Conservative bounding radius around the body origin.
    #[must_use]
    pub fn bounding_radius(&self) -> f32 {
        match self {
            Self::Sphere { radius } => *radius,
            Self::Box { half_extents } => v_len(*half_extents),
        }
    }
}

/// Motion type of a rigid body.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BodyMotion {
    /// Infinite mass, never moves, unaffected by forces/impulses.
    Static,
    /// Infinite mass, moves by its own velocity, unaffected by forces/impulses.
    Kinematic,
    /// Finite mass, responds to gravity, forces, impulses and contacts.
    Dynamic,
}

impl BodyMotion {
    fn as_str(self) -> &'static str {
        match self {
            Self::Static => "static",
            Self::Kinematic => "kinematic",
            Self::Dynamic => "dynamic",
        }
    }

    fn parse(text: &str) -> Option<Self> {
        match text {
            "static" => Some(Self::Static),
            "kinematic" => Some(Self::Kinematic),
            "dynamic" => Some(Self::Dynamic),
            _ => None,
        }
    }
}

/// Constructor description of a rigid body.
#[derive(Clone, Debug, PartialEq)]
pub struct BodyDesc {
    /// Collision/dynamics shape.
    pub shape: Shape,
    /// Motion type.
    pub motion: BodyMotion,
    /// World-space center of mass.
    pub position: Vec3,
    /// Unit orientation quaternion `[x, y, z, w]`.
    pub orientation: Quat,
    /// Linear velocity in world space.
    pub linear_velocity: Vec3,
    /// Angular velocity in world space (rad/s).
    pub angular_velocity: Vec3,
    /// Mass (must be positive for dynamic bodies).
    pub mass: f32,
    /// Restitution coefficient in `[0, 1]`.
    pub restitution: f32,
    /// Coulomb friction coefficient in `[0, MAX_FRICTION]`.
    pub friction: f32,
    /// Linear damping coefficient in `[0, MAX_DAMPING]`.
    pub linear_damping: f32,
    /// Angular damping coefficient in `[0, MAX_DAMPING]`.
    pub angular_damping: f32,
}

impl Default for BodyDesc {
    fn default() -> Self {
        Self {
            shape: Shape::Sphere { radius: 0.5 },
            motion: BodyMotion::Dynamic,
            position: [0.0, 0.0, 0.0],
            orientation: [0.0, 0.0, 0.0, 1.0],
            linear_velocity: [0.0, 0.0, 0.0],
            angular_velocity: [0.0, 0.0, 0.0],
            mass: 1.0,
            restitution: 0.2,
            friction: 0.5,
            linear_damping: 0.0,
            angular_damping: 0.0,
        }
    }
}

impl BodyDesc {
    /// Dynamic sphere with the given radius and mass.
    #[must_use]
    pub fn sphere(radius: f32, mass: f32) -> Self {
        Self {
            shape: Shape::Sphere { radius },
            mass,
            ..Self::default()
        }
    }

    /// Dynamic box with the given half-extents and mass.
    #[must_use]
    pub fn cuboid(half_extents: Vec3, mass: f32) -> Self {
        Self {
            shape: Shape::Box { half_extents },
            mass,
            ..Self::default()
        }
    }

    /// Replace the motion type.
    #[must_use]
    pub fn with_motion(mut self, motion: BodyMotion) -> Self {
        self.motion = motion;
        self
    }

    /// Replace the world position.
    #[must_use]
    pub fn with_position(mut self, position: Vec3) -> Self {
        self.position = position;
        self
    }

    /// Replace the orientation (normalized on insertion if valid).
    #[must_use]
    pub fn with_orientation(mut self, orientation: Quat) -> Self {
        self.orientation = orientation;
        self
    }
}

/// Validated runtime body stored in a [`PhysicsWorld`].
#[derive(Clone, Debug, PartialEq)]
pub struct RigidBody {
    shape: Shape,
    motion: BodyMotion,
    position: Vec3,
    orientation: Quat,
    linear_velocity: Vec3,
    angular_velocity: Vec3,
    mass: f32,
    inv_mass: f32,
    inv_inertia_local: Vec3,
    restitution: f32,
    friction: f32,
    linear_damping: f32,
    angular_damping: f32,
    force: Vec3,
    torque: Vec3,
}

impl RigidBody {
    /// Shape used for contacts and inertia.
    #[must_use]
    pub fn shape(&self) -> Shape {
        self.shape
    }

    /// Motion type.
    #[must_use]
    pub fn motion(&self) -> BodyMotion {
        self.motion
    }

    /// Whether the body responds to forces, impulses and contacts.
    #[must_use]
    pub fn is_dynamic(&self) -> bool {
        self.motion == BodyMotion::Dynamic
    }

    /// World-space center of mass.
    #[must_use]
    pub fn position(&self) -> Vec3 {
        self.position
    }

    /// Unit orientation quaternion.
    #[must_use]
    pub fn orientation(&self) -> Quat {
        self.orientation
    }

    /// Linear velocity in world space.
    #[must_use]
    pub fn linear_velocity(&self) -> Vec3 {
        self.linear_velocity
    }

    /// Angular velocity in world space.
    #[must_use]
    pub fn angular_velocity(&self) -> Vec3 {
        self.angular_velocity
    }

    /// Mass (for static/kinematic bodies this is the configured value).
    #[must_use]
    pub fn mass(&self) -> f32 {
        self.mass
    }

    /// Inverse mass (`0` for static/kinematic bodies).
    #[must_use]
    pub fn inverse_mass(&self) -> f32 {
        self.inv_mass
    }

    /// Diagonal inverse inertia tensor in local body axes.
    #[must_use]
    pub fn inverse_inertia_local(&self) -> Vec3 {
        self.inv_inertia_local
    }

    /// Restitution coefficient.
    #[must_use]
    pub fn restitution(&self) -> f32 {
        self.restitution
    }

    /// Friction coefficient.
    #[must_use]
    pub fn friction(&self) -> f32 {
        self.friction
    }

    /// Linear damping coefficient.
    #[must_use]
    pub fn linear_damping(&self) -> f32 {
        self.linear_damping
    }

    /// Angular damping coefficient.
    #[must_use]
    pub fn angular_damping(&self) -> f32 {
        self.angular_damping
    }

    /// Accumulated force waiting for the next step.
    #[must_use]
    pub fn force(&self) -> Vec3 {
        self.force
    }

    /// Accumulated torque waiting for the next step.
    #[must_use]
    pub fn torque(&self) -> Vec3 {
        self.torque
    }

    fn inertia_apply_inverse(&self, value: Vec3) -> Vec3 {
        let local = q_rotate_inv(self.orientation, value);
        let scaled = [
            local[0] * self.inv_inertia_local[0],
            local[1] * self.inv_inertia_local[1],
            local[2] * self.inv_inertia_local[2],
        ];
        q_rotate(self.orientation, scaled)
    }

    fn point_velocity(&self, lever: Vec3) -> Vec3 {
        v_add(self.linear_velocity, v_cross(self.angular_velocity, lever))
    }

    fn clamp_velocities(&mut self) {
        let linear_sq = v_len_sq(self.linear_velocity);
        if !linear_sq.is_finite() {
            self.linear_velocity = [0.0, 0.0, 0.0];
        } else if linear_sq > MAX_LINEAR_VELOCITY * MAX_LINEAR_VELOCITY {
            let scale = MAX_LINEAR_VELOCITY / linear_sq.sqrt();
            self.linear_velocity = v_scale(self.linear_velocity, scale);
        }
        let angular_sq = v_len_sq(self.angular_velocity);
        if !angular_sq.is_finite() {
            self.angular_velocity = [0.0, 0.0, 0.0];
        } else if angular_sq > MAX_ANGULAR_VELOCITY * MAX_ANGULAR_VELOCITY {
            let scale = MAX_ANGULAR_VELOCITY / angular_sq.sqrt();
            self.angular_velocity = v_scale(self.angular_velocity, scale);
        }
    }

    fn apply_impulse_internal(&mut self, impulse: Vec3, lever: Vec3) {
        if self.inv_mass == 0.0 {
            return;
        }
        self.linear_velocity = v_add(self.linear_velocity, v_scale(impulse, self.inv_mass));
        let angular = self.inertia_apply_inverse(v_cross(lever, impulse));
        self.angular_velocity = v_add(self.angular_velocity, angular);
        self.clamp_velocities();
    }
}

fn build_rigid_body(desc: &BodyDesc) -> Result<RigidBody, PhysicsError> {
    desc.shape.validate()?;
    ensure_coordinate_vec3(desc.position, "position")?;
    ensure_coordinate_vec3(desc.linear_velocity, "linear_velocity")?;
    ensure_coordinate_vec3(desc.angular_velocity, "angular_velocity")?;
    ensure_magnitude(desc.linear_velocity, MAX_LINEAR_VELOCITY, "linear_velocity")?;
    ensure_magnitude(
        desc.angular_velocity,
        MAX_ANGULAR_VELOCITY,
        "angular_velocity",
    )?;
    if !desc.orientation.iter().all(|v| v.is_finite()) {
        return Err(PhysicsError::NonFinite("orientation"));
    }
    let orientation = q_normalize(desc.orientation).ok_or(PhysicsError::DegenerateOrientation)?;
    ensure_finite(desc.mass, "mass")?;
    if desc.mass < 0.0 || desc.mass > MAX_MASS {
        return Err(PhysicsError::InvalidMass(desc.mass));
    }
    if desc.motion == BodyMotion::Dynamic && desc.mass <= 0.0 {
        return Err(PhysicsError::InvalidMass(desc.mass));
    }
    ensure_range(desc.restitution, 0.0, MAX_RESTITUTION, "restitution")?;
    ensure_range(desc.friction, 0.0, MAX_FRICTION, "friction")?;
    ensure_range(desc.linear_damping, 0.0, MAX_DAMPING, "linear_damping")?;
    ensure_range(desc.angular_damping, 0.0, MAX_DAMPING, "angular_damping")?;

    let (inv_mass, inv_inertia_local) = if desc.motion == BodyMotion::Dynamic {
        let inverse_mass = 1.0 / desc.mass;
        let inertia = desc.shape.inertia_diagonal(desc.mass);
        if !v_is_finite(inertia) || inertia.iter().any(|v| *v <= 0.0) {
            return Err(PhysicsError::DegenerateInertia("body shape"));
        }
        let inverse = [1.0 / inertia[0], 1.0 / inertia[1], 1.0 / inertia[2]];
        if !v_is_finite(inverse) || !inverse_mass.is_finite() {
            return Err(PhysicsError::DegenerateInertia("inverse tensor"));
        }
        (inverse_mass, inverse)
    } else {
        (0.0, [0.0, 0.0, 0.0])
    };

    Ok(RigidBody {
        shape: desc.shape,
        motion: desc.motion,
        position: desc.position,
        orientation,
        linear_velocity: desc.linear_velocity,
        angular_velocity: desc.angular_velocity,
        mass: desc.mass,
        inv_mass,
        inv_inertia_local,
        restitution: desc.restitution,
        friction: desc.friction,
        linear_damping: desc.linear_damping,
        angular_damping: desc.angular_damping,
        force: [0.0, 0.0, 0.0],
        torque: [0.0, 0.0, 0.0],
    })
}

// ---------------------------------------------------------------------------
// Constraints.
// ---------------------------------------------------------------------------

/// Kind of a kinematic constraint between anchors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ConstraintKind {
    /// Keeps the distance between anchors equal to `rest_length`.
    Distance {
        /// Target distance between anchors in metres.
        rest_length: f32,
    },
    /// Keeps the two anchor points coincident (ball / pin joint).
    Hinge,
    /// Limits the unsigned angle between two directions.
    ///
    /// `axis_a` is a direction in `body_a` local space. `axis_b` is a
    /// direction in `body_b` local space when `body_b` is `Some`, otherwise it
    /// is a fixed world-space direction. At runtime both axes are normalized
    /// after rotating them into world space and the solver keeps
    /// `min_angle <= angle <= max_angle`, where `angle` is the unsigned angle
    /// in `[0, PI]` between them.
    AngularLimit {
        /// Direction in `body_a` local space (non-zero, finite).
        axis_a: Vec3,
        /// Direction in `body_b` local space or world space (non-zero, finite).
        axis_b: Vec3,
        /// Minimum allowed angle in radians (`0 <= min_angle <= max_angle`).
        min_angle: f32,
        /// Maximum allowed angle in radians (`min_angle <= max_angle <= PI`).
        max_angle: f32,
    },
    /// Drives relative angular velocity around an axis toward a target.
    ///
    /// `axis` is a direction in `body_a` local space and rotates with
    /// `body_a`. With `body_b` the motor drives
    /// `(angular_velocity_a - angular_velocity_b) . axis_world`; without it
    /// the motor drives the world-space angular velocity of `body_a`
    /// projected on `axis_world`. The applied angular impulse per substep is
    /// bounded by `max_torque * dt` and by [`MAX_SOLVER_IMPULSE`].
    AngularMotor {
        /// Direction in `body_a` local space (non-zero, finite).
        axis: Vec3,
        /// Target relative angular velocity along the axis in rad/s.
        target_angular_velocity: f32,
        /// Maximum torque magnitude in N*m (non-negative, finite).
        max_torque: f32,
    },
    /// A soft spring-damper constraint between two anchors.
    ///
    /// `rest_length` is the rest distance in metres. `stiffness` (k >= 0) is
    /// the spring constant. `damping` (d >= 0) is the damper coefficient.
    /// `max_force` (f >= 0) limits the accumulated impulse per substep.
    /// When `body_b` is `None` the spring pulls `body_a` toward `anchor_b`
    /// in world space.
    SpringDistance {
        /// Rest length in metres (non-negative, finite).
        rest_length: f32,
        /// Spring stiffness k >= 0 (0 = no force).
        stiffness: f32,
        /// Damper coefficient d >= 0 (0 = no damping).
        damping: f32,
        /// Maximum force magnitude per substep (non-negative, finite).
        max_force: f32,
    },
}

/// Constructor description of a constraint.
///
/// `anchor_a` is local to `body_a`; `anchor_b` is local to `body_b` when
/// `body_b` is `Some`, otherwise it is a fixed world-space anchor.
#[derive(Clone, Debug, PartialEq)]
pub struct ConstraintDesc {
    /// Constraint kind and parameters.
    pub kind: ConstraintKind,
    /// First constrained body.
    pub body_a: BodyHandle,
    /// Optional second body; `None` pins/measures against the world.
    pub body_b: Option<BodyHandle>,
    /// Anchor point in `body_a` local space.
    pub anchor_a: Vec3,
    /// Anchor point in `body_b` local space, or world space when `body_b` is `None`.
    pub anchor_b: Vec3,
}

/// Validated runtime constraint stored in a [`PhysicsWorld`].
#[derive(Clone, Debug, PartialEq)]
pub struct Constraint {
    kind: ConstraintKind,
    body_a: BodyHandle,
    body_b: Option<BodyHandle>,
    anchor_a: Vec3,
    anchor_b: Vec3,
}

impl Constraint {
    /// Constraint kind and parameters.
    #[must_use]
    pub fn kind(&self) -> ConstraintKind {
        self.kind
    }

    /// First constrained body.
    #[must_use]
    pub fn body_a(&self) -> BodyHandle {
        self.body_a
    }

    /// Optional second body.
    #[must_use]
    pub fn body_b(&self) -> Option<BodyHandle> {
        self.body_b
    }

    /// Anchor point in `body_a` local space.
    #[must_use]
    pub fn anchor_a(&self) -> Vec3 {
        self.anchor_a
    }

    /// Anchor point in `body_b` local space or world space.
    #[must_use]
    pub fn anchor_b(&self) -> Vec3 {
        self.anchor_b
    }
}

fn validate_axis(axis: Vec3, field: &'static str) -> Result<(), PhysicsError> {
    if !v_is_finite(axis) {
        return Err(PhysicsError::InvalidConstraint(match field {
            "axis_a" => "axis_a must be finite and non-zero",
            "axis_b" => "axis_b must be finite and non-zero",
            _ => "axis must be finite and non-zero",
        }));
    }
    let len_sq = v_len_sq(axis);
    if !len_sq.is_finite() || len_sq < GEOMETRY_EPSILON * GEOMETRY_EPSILON {
        return Err(PhysicsError::InvalidConstraint(match field {
            "axis_a" => "axis_a must be finite and non-zero",
            "axis_b" => "axis_b must be finite and non-zero",
            _ => "axis must be finite and non-zero",
        }));
    }
    Ok(())
}

fn validate_constraint_desc(
    desc: &ConstraintDesc,
    bodies: &BTreeMap<BodyHandle, RigidBody>,
) -> Result<Constraint, PhysicsError> {
    if !bodies.contains_key(&desc.body_a) {
        return Err(PhysicsError::UnknownBody(desc.body_a));
    }
    if let Some(body_b) = desc.body_b {
        if body_b == desc.body_a {
            return Err(PhysicsError::InvalidConstraint(
                "constraint references the same body twice",
            ));
        }
        if !bodies.contains_key(&body_b) {
            return Err(PhysicsError::UnknownBody(body_b));
        }
    }
    ensure_coordinate_vec3(desc.anchor_a, "anchor_a")?;
    ensure_coordinate_vec3(desc.anchor_b, "anchor_b")?;
    match desc.kind {
        ConstraintKind::Distance { rest_length } => {
            ensure_range(rest_length, 0.0, MAX_COORDINATE, "rest_length")?;
        }
        ConstraintKind::SpringDistance {
            rest_length,
            stiffness,
            damping,
            max_force,
        } => {
            ensure_range(rest_length, 0.0, MAX_COORDINATE, "rest_length")?;
            ensure_range(stiffness, 0.0, MAX_FORCE, "stiffness")?;
            ensure_range(damping, 0.0, MAX_DAMPING, "damping")?;
            ensure_range(max_force, 0.0, MAX_FORCE, "max_force")?;
        }
        ConstraintKind::Hinge => {}
        ConstraintKind::AngularLimit {
            axis_a,
            axis_b,
            min_angle,
            max_angle,
        } => {
            validate_axis(axis_a, "axis_a")?;
            validate_axis(axis_b, "axis_b")?;
            ensure_range(min_angle, 0.0, std::f32::consts::PI, "min_angle")?;
            ensure_range(max_angle, 0.0, std::f32::consts::PI, "max_angle")?;
            if min_angle > max_angle {
                return Err(PhysicsError::InvalidConstraint(
                    "min_angle must not exceed max_angle",
                ));
            }
        }
        ConstraintKind::AngularMotor {
            axis,
            target_angular_velocity,
            max_torque,
        } => {
            validate_axis(axis, "axis")?;
            ensure_range(
                target_angular_velocity,
                -MAX_ANGULAR_VELOCITY,
                MAX_ANGULAR_VELOCITY,
                "target_angular_velocity",
            )?;
            ensure_range(max_torque, 0.0, MAX_TORQUE, "max_torque")?;
        }
    }
    Ok(Constraint {
        kind: desc.kind,
        body_a: desc.body_a,
        body_b: desc.body_b,
        anchor_a: desc.anchor_a,
        anchor_b: desc.anchor_b,
    })
}

// ---------------------------------------------------------------------------
// World configuration.
// ---------------------------------------------------------------------------

/// Configuration of a [`PhysicsWorld`].
#[derive(Clone, Debug, PartialEq)]
pub struct WorldConfig {
    /// Gravity acceleration in world space (m/s^2).
    pub gravity: Vec3,
    /// Default step duration used by [`PhysicsWorld::step_fixed`].
    pub fixed_dt: f32,
    /// Number of solver substeps per step (`1..=MAX_SUBSTEPS`).
    pub substeps: u32,
    /// Number of sequential-impulse iterations per substep (`1..=MAX_SOLVER_ITERATIONS`).
    pub solver_iterations: u32,
    /// Optional static horizontal ground plane at `y = ground_y`.
    pub ground_y: Option<f32>,
    /// Penetration allowed before Baumgarte correction kicks in.
    pub contact_slop: f32,
    /// Minimum closing speed for restitution to apply.
    pub restitution_threshold: f32,
}

impl Default for WorldConfig {
    fn default() -> Self {
        Self {
            gravity: [0.0, -9.81, 0.0],
            fixed_dt: 1.0 / 60.0,
            substeps: 1,
            solver_iterations: 8,
            ground_y: None,
            contact_slop: 0.005,
            restitution_threshold: 0.5,
        }
    }
}

impl WorldConfig {
    /// Validate every configuration field against documented limits.
    pub fn validate(&self) -> Result<(), PhysicsError> {
        ensure_finite_vec3(self.gravity, "gravity")?;
        ensure_magnitude(self.gravity, MAX_GRAVITY, "gravity")?;
        ensure_finite(self.fixed_dt, "fixed_dt")?;
        if self.fixed_dt <= 0.0 || self.fixed_dt > MAX_DT {
            return Err(PhysicsError::InvalidStep(self.fixed_dt));
        }
        if self.substeps == 0 || self.substeps > MAX_SUBSTEPS {
            return Err(PhysicsError::InvalidSubsteps(self.substeps));
        }
        if self.solver_iterations == 0 || self.solver_iterations > MAX_SOLVER_ITERATIONS {
            return Err(PhysicsError::InvalidIterations(self.solver_iterations));
        }
        if let Some(ground_y) = self.ground_y {
            ensure_finite(ground_y, "ground_y")?;
            if ground_y.abs() > MAX_COORDINATE {
                return Err(PhysicsError::OutOfRange {
                    field: "ground_y",
                    value: ground_y,
                });
            }
        }
        ensure_range(self.contact_slop, 0.0, MAX_CONTACT_SLOP, "contact_slop")?;
        ensure_range(
            self.restitution_threshold,
            0.0,
            MAX_RESTITUTION_THRESHOLD,
            "restitution_threshold",
        )?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Contacts and constraints state.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Contact {
    body_a: BodyHandle,
    body_b: Option<BodyHandle>,
    normal: Vec3,
    point: Vec3,
    penetration: f32,
    friction: f32,
    restitution: f32,
}

#[derive(Clone, Debug)]
struct ContactState {
    normal_impulse: f32,
    tangent_impulse: [f32; 2],
    target_velocity: f32,
    k_normal: f32,
    k_tangent: [f32; 2],
    tangent: [Vec3; 2],
    lever_a: Vec3,
    lever_b: Vec3,
}

#[derive(Clone, Debug)]
struct ConstraintState {
    accumulated: [f32; 3],
}

/// Summary of a completed [`PhysicsWorld::step`] call.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StepReport {
    /// Number of substeps executed.
    pub substeps: u32,
    /// Total contacts processed across substeps.
    pub contacts: usize,
    /// Number of constraints in the world.
    pub constraints: usize,
    /// Solver iterations per substep.
    pub solver_iterations: u32,
}

// ---------------------------------------------------------------------------
// World.
// ---------------------------------------------------------------------------

/// Deterministic rigid-body world with bounded solver.
#[derive(Clone, Debug, PartialEq)]
pub struct PhysicsWorld {
    config: WorldConfig,
    bodies: BTreeMap<BodyHandle, RigidBody>,
    constraints: BTreeMap<ConstraintHandle, Constraint>,
    next_body_id: u64,
    next_constraint_id: u64,
}

impl Default for PhysicsWorld {
    fn default() -> Self {
        Self {
            config: WorldConfig::default(),
            bodies: BTreeMap::new(),
            constraints: BTreeMap::new(),
            next_body_id: 1,
            next_constraint_id: 1,
        }
    }
}

impl PhysicsWorld {
    /// Create an empty world with a validated configuration.
    pub fn new(config: WorldConfig) -> Result<Self, PhysicsError> {
        config.validate()?;
        Ok(Self {
            config,
            bodies: BTreeMap::new(),
            constraints: BTreeMap::new(),
            next_body_id: 1,
            next_constraint_id: 1,
        })
    }

    /// Current world configuration.
    #[must_use]
    pub fn config(&self) -> &WorldConfig {
        &self.config
    }

    /// Replace the world configuration transactionally (validated first).
    pub fn set_config(&mut self, config: WorldConfig) -> Result<(), PhysicsError> {
        config.validate()?;
        self.config = config;
        Ok(())
    }

    /// Number of bodies in the world.
    #[must_use]
    pub fn body_count(&self) -> usize {
        self.bodies.len()
    }

    /// Number of constraints in the world.
    #[must_use]
    pub fn constraint_count(&self) -> usize {
        self.constraints.len()
    }

    /// Bodies in ascending handle order.
    pub fn bodies(&self) -> impl Iterator<Item = (BodyHandle, &RigidBody)> {
        self.bodies.iter().map(|(handle, body)| (*handle, body))
    }

    /// Constraints in ascending handle order.
    pub fn constraints(&self) -> impl Iterator<Item = (ConstraintHandle, &Constraint)> {
        self.constraints
            .iter()
            .map(|(handle, item)| (*handle, item))
    }

    /// Look up a body by handle.
    #[must_use]
    pub fn body(&self, handle: BodyHandle) -> Option<&RigidBody> {
        self.bodies.get(&handle)
    }

    /// Look up a constraint by handle.
    #[must_use]
    pub fn constraint(&self, handle: ConstraintHandle) -> Option<&Constraint> {
        self.constraints.get(&handle)
    }

    /// Add a validated body and return its stable handle.
    ///
    /// Transactional: all checks happen before any mutation.
    pub fn add_body(&mut self, desc: BodyDesc) -> Result<BodyHandle, PhysicsError> {
        if self.next_body_id >= MAX_JSON_SAFE_INTEGER {
            return Err(PhysicsError::IdExhausted("body"));
        }
        if self.bodies.len().saturating_add(1) > MAX_BODIES {
            return Err(PhysicsError::BodyLimit { limit: MAX_BODIES });
        }
        let body = build_rigid_body(&desc)?;
        let handle = BodyHandle(self.next_body_id);
        self.next_body_id = self
            .next_body_id
            .checked_add(1)
            .ok_or(PhysicsError::IdExhausted("body"))?;
        self.bodies.insert(handle, body);
        Ok(handle)
    }

    /// Remove a body and all constraints referencing it.
    ///
    /// Returns the removed body; unknown handles fail without mutation.
    pub fn remove_body(&mut self, handle: BodyHandle) -> Result<RigidBody, PhysicsError> {
        if !self.bodies.contains_key(&handle) {
            return Err(PhysicsError::UnknownBody(handle));
        }
        let body = self
            .bodies
            .remove(&handle)
            .ok_or(PhysicsError::UnknownBody(handle))?;
        self.constraints.retain(|_, constraint| {
            constraint.body_a != handle && constraint.body_b != Some(handle)
        });
        Ok(body)
    }

    /// Add a validated constraint and return its stable handle.
    ///
    /// Transactional: handles, limits and bodies are validated before insertion.
    pub fn add_constraint(
        &mut self,
        desc: ConstraintDesc,
    ) -> Result<ConstraintHandle, PhysicsError> {
        if self.next_constraint_id >= MAX_JSON_SAFE_INTEGER {
            return Err(PhysicsError::IdExhausted("constraint"));
        }
        if self.constraints.len().saturating_add(1) > MAX_CONSTRAINTS {
            return Err(PhysicsError::ConstraintLimit {
                limit: MAX_CONSTRAINTS,
            });
        }
        let constraint = validate_constraint_desc(&desc, &self.bodies)?;
        let handle = ConstraintHandle(self.next_constraint_id);
        self.next_constraint_id = self
            .next_constraint_id
            .checked_add(1)
            .ok_or(PhysicsError::IdExhausted("constraint"))?;
        self.constraints.insert(handle, constraint);
        Ok(handle)
    }

    /// Remove a constraint by handle.
    pub fn remove_constraint(
        &mut self,
        handle: ConstraintHandle,
    ) -> Result<Constraint, PhysicsError> {
        self.constraints
            .remove(&handle)
            .ok_or(PhysicsError::UnknownConstraint(handle))
    }

    /// Replace linear velocity after validation.
    pub fn set_linear_velocity(
        &mut self,
        handle: BodyHandle,
        velocity: Vec3,
    ) -> Result<(), PhysicsError> {
        ensure_magnitude(velocity, MAX_LINEAR_VELOCITY, "linear_velocity")?;
        let body = self
            .bodies
            .get_mut(&handle)
            .ok_or(PhysicsError::UnknownBody(handle))?;
        body.linear_velocity = velocity;
        Ok(())
    }

    /// Replace angular velocity after validation.
    pub fn set_angular_velocity(
        &mut self,
        handle: BodyHandle,
        velocity: Vec3,
    ) -> Result<(), PhysicsError> {
        ensure_magnitude(velocity, MAX_ANGULAR_VELOCITY, "angular_velocity")?;
        let body = self
            .bodies
            .get_mut(&handle)
            .ok_or(PhysicsError::UnknownBody(handle))?;
        body.angular_velocity = velocity;
        Ok(())
    }

    /// Apply a linear impulse at the body center of mass.
    pub fn apply_central_impulse(
        &mut self,
        handle: BodyHandle,
        impulse: Vec3,
    ) -> Result<(), PhysicsError> {
        ensure_magnitude(impulse, MAX_IMPULSE, "impulse")?;
        let body = self
            .bodies
            .get_mut(&handle)
            .ok_or(PhysicsError::UnknownBody(handle))?;
        body.apply_impulse_internal(impulse, [0.0, 0.0, 0.0]);
        Ok(())
    }

    /// Apply a linear impulse at a world-space point; the lever arm produces angular impulse.
    pub fn apply_impulse(
        &mut self,
        handle: BodyHandle,
        impulse: Vec3,
        world_point: Vec3,
    ) -> Result<(), PhysicsError> {
        ensure_magnitude(impulse, MAX_IMPULSE, "impulse")?;
        ensure_coordinate_vec3(world_point, "world_point")?;
        let body = self
            .bodies
            .get_mut(&handle)
            .ok_or(PhysicsError::UnknownBody(handle))?;
        let lever = v_sub(world_point, body.position);
        body.apply_impulse_internal(impulse, lever);
        Ok(())
    }

    /// Apply an angular impulse (change of angular momentum in world space).
    pub fn apply_angular_impulse(
        &mut self,
        handle: BodyHandle,
        angular_impulse: Vec3,
    ) -> Result<(), PhysicsError> {
        ensure_magnitude(angular_impulse, MAX_IMPULSE, "angular_impulse")?;
        let body = self
            .bodies
            .get_mut(&handle)
            .ok_or(PhysicsError::UnknownBody(handle))?;
        if body.inv_mass == 0.0 {
            return Ok(());
        }
        let delta = body.inertia_apply_inverse(angular_impulse);
        body.angular_velocity = v_add(body.angular_velocity, delta);
        body.clamp_velocities();
        Ok(())
    }

    /// Apply a force at a world-space point for the next step; cleared after the step.
    pub fn apply_force(
        &mut self,
        handle: BodyHandle,
        force: Vec3,
        world_point: Vec3,
    ) -> Result<(), PhysicsError> {
        ensure_magnitude(force, MAX_FORCE, "force")?;
        ensure_coordinate_vec3(world_point, "world_point")?;
        let body = self
            .bodies
            .get_mut(&handle)
            .ok_or(PhysicsError::UnknownBody(handle))?;
        let lever = v_sub(world_point, body.position);
        Self::accumulate_force_torque(body, force, v_cross(lever, force))
    }

    /// Apply a force at the body center of mass for the next step.
    pub fn apply_central_force(
        &mut self,
        handle: BodyHandle,
        force: Vec3,
    ) -> Result<(), PhysicsError> {
        ensure_magnitude(force, MAX_FORCE, "force")?;
        let body = self
            .bodies
            .get_mut(&handle)
            .ok_or(PhysicsError::UnknownBody(handle))?;
        Self::accumulate_force_torque(body, force, [0.0, 0.0, 0.0])
    }

    /// Apply a pure torque for the next step; cleared after the step.
    pub fn apply_torque(&mut self, handle: BodyHandle, torque: Vec3) -> Result<(), PhysicsError> {
        ensure_magnitude(torque, MAX_TORQUE, "torque")?;
        let body = self
            .bodies
            .get_mut(&handle)
            .ok_or(PhysicsError::UnknownBody(handle))?;
        let updated = v_add(body.torque, torque);
        ensure_magnitude(updated, MAX_TORQUE, "torque")?;
        body.torque = updated;
        Ok(())
    }

    fn accumulate_force_torque(
        body: &mut RigidBody,
        force: Vec3,
        torque_delta: Vec3,
    ) -> Result<(), PhysicsError> {
        let updated_force = v_add(body.force, force);
        let updated_torque = v_add(body.torque, torque_delta);
        ensure_magnitude(updated_force, MAX_FORCE, "force")?;
        ensure_magnitude(updated_torque, MAX_TORQUE, "torque")?;
        body.force = updated_force;
        body.torque = updated_torque;
        Ok(())
    }

    /// Advance the world with a fixed substep count.
    pub fn step_fixed(&mut self) -> Result<StepReport, PhysicsError> {
        let dt = self.config.fixed_dt;
        self.step(dt)
    }

    /// Advance the world by `dt` seconds using `config.substeps` substeps.
    ///
    /// Semi-implicit Euler order per substep:
    /// 1. integrate gravity/forces/damping into velocities;
    /// 2. generate contacts from current positions;
    /// 3. sequential-impulse solve of constraints then contacts;
    /// 4. integrate positions/orientations and clamp velocities.
    ///
    /// Forces and torques accumulated via `apply_*` are consumed (cleared) after
    /// the step. Transactional: any error leaves the world unchanged.
    pub fn step(&mut self, dt: f32) -> Result<StepReport, PhysicsError> {
        ensure_finite(dt, "dt")?;
        if dt <= 0.0 || dt > MAX_DT {
            return Err(PhysicsError::InvalidStep(dt));
        }
        let mut working = self.clone();
        let report = working.step_inner(dt)?;
        *self = working;
        Ok(report)
    }

    fn step_inner(&mut self, dt: f32) -> Result<StepReport, PhysicsError> {
        let substeps = self.config.substeps;
        let h = dt / substeps as f32;
        if !h.is_finite() || h <= 0.0 {
            return Err(PhysicsError::InvalidStep(dt));
        }
        let mut report = StepReport {
            substeps,
            contacts: 0,
            constraints: self.constraints.len(),
            solver_iterations: self.config.solver_iterations,
        };
        for _ in 0..substeps {
            self.substep(h, &mut report)?;
        }
        for body in self.bodies.values_mut() {
            body.force = [0.0, 0.0, 0.0];
            body.torque = [0.0, 0.0, 0.0];
        }
        Ok(report)
    }

    fn substep(&mut self, h: f32, report: &mut StepReport) -> Result<(), PhysicsError> {
        let config = self.config.clone();
        // 1. Gravity, accumulated forces/torques and damping.
        for body in self.bodies.values_mut() {
            if body.motion != BodyMotion::Dynamic {
                continue;
            }
            let acceleration = v_add(config.gravity, v_scale(body.force, body.inv_mass));
            body.linear_velocity = v_add(body.linear_velocity, v_scale(acceleration, h));
            let angular_acceleration = body.inertia_apply_inverse(body.torque);
            body.angular_velocity = v_add(body.angular_velocity, v_scale(angular_acceleration, h));
            let linear_factor = 1.0 / (1.0 + h * body.linear_damping);
            let angular_factor = 1.0 / (1.0 + h * body.angular_damping);
            body.linear_velocity = v_scale(body.linear_velocity, linear_factor);
            body.angular_velocity = v_scale(body.angular_velocity, angular_factor);
            body.clamp_velocities();
        }

        // 2. Contact generation.
        let contacts = generate_contacts(&self.bodies, &config)?;
        report.contacts = report.contacts.saturating_add(contacts.len());

        // 3. Sequential-impulse solver.
        let mut contact_states = prepare_contact_states(&contacts, &self.bodies, &config, h);
        let mut constraint_states: Vec<ConstraintState> = self
            .constraints
            .values()
            .map(|_| ConstraintState {
                accumulated: [0.0, 0.0, 0.0],
            })
            .collect();
        for _ in 0..config.solver_iterations {
            solve_constraints(
                &mut self.bodies,
                &self.constraints,
                &mut constraint_states,
                h,
            );
            solve_contacts(&mut self.bodies, &contacts, &mut contact_states);
        }

        // 4. Position/orientation integration.
        for body in self.bodies.values_mut() {
            if body.motion == BodyMotion::Static {
                continue;
            }
            body.position = v_add(body.position, v_scale(body.linear_velocity, h));
            if !v_is_finite(body.position) {
                return Err(PhysicsError::NumericOverflow("position"));
            }
            ensure_coordinate_vec3(body.position, "position")
                .map_err(|_| PhysicsError::NumericOverflow("position"))?;
            body.orientation = q_integrate(body.orientation, body.angular_velocity, h)
                .ok_or(PhysicsError::NumericOverflow("orientation"))?;
            body.clamp_velocities();
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // JSON persistence (versioned, strict, deterministic).
    // -----------------------------------------------------------------------

    /// Serialize the world into the strict version-1 JSON schema.
    pub fn to_json(&self) -> Result<String, PhysicsError> {
        use json::Value as Json;
        let mut document = Json::object();
        jinsert(&mut document, "version", jnum(1.0, "version")?)?;
        jinsert(&mut document, "config", config_to_json(&self.config)?)?;
        jinsert(
            &mut document,
            "next_body_id",
            j_u64_id(self.next_body_id, "next_body_id")?,
        )?;
        jinsert(
            &mut document,
            "next_constraint_id",
            j_u64_id(self.next_constraint_id, "next_constraint_id")?,
        )?;
        let mut body_records = Vec::with_capacity(self.bodies.len());
        for (handle, body) in &self.bodies {
            body_records.push(body_to_json(*handle, body)?);
        }
        jinsert(&mut document, "bodies", Json::Array(body_records))?;
        let mut constraint_records = Vec::with_capacity(self.constraints.len());
        for (handle, constraint) in &self.constraints {
            constraint_records.push(constraint_to_json(*handle, constraint)?);
        }
        jinsert(
            &mut document,
            "constraints",
            Json::Array(constraint_records),
        )?;
        json::to_string_pretty(&document).map_err(json_error)
    }

    /// Load a world from the strict version-1 JSON schema.
    ///
    /// Rejects unknown/missing fields, duplicate/invalid ids, limit violations
    /// and invalid values. Constructs a fresh world, so errors never expose a
    /// partially loaded state.
    pub fn from_json(text: &str) -> Result<Self, PhysicsError> {
        let document = json::parse(text).map_err(json_error)?;
        let entries = document
            .as_object()
            .ok_or(PhysicsError::InvalidField("document"))?;
        ensure_exact_keys(
            entries,
            &[
                "version",
                "config",
                "next_body_id",
                "next_constraint_id",
                "bodies",
                "constraints",
            ],
            "world",
        )?;
        let version = field(&document, "version")?
            .as_u64()
            .ok_or(PhysicsError::InvalidField("version"))?;
        if version != 1 {
            return Err(PhysicsError::UnsupportedSchema(version));
        }
        let config = config_from_json(field(&document, "config")?)?;
        config.validate()?;
        let next_body_id = json_u64(field(&document, "next_body_id")?, "next_body_id")?;
        let next_constraint_id = json_u64(
            field(&document, "next_constraint_id")?,
            "next_constraint_id",
        )?;
        let body_array = field(&document, "bodies")?
            .as_array()
            .ok_or(PhysicsError::InvalidField("bodies"))?;
        if body_array.len() > MAX_BODIES {
            return Err(PhysicsError::BodyLimit { limit: MAX_BODIES });
        }
        let constraint_array = field(&document, "constraints")?
            .as_array()
            .ok_or(PhysicsError::InvalidField("constraints"))?;
        if constraint_array.len() > MAX_CONSTRAINTS {
            return Err(PhysicsError::ConstraintLimit {
                limit: MAX_CONSTRAINTS,
            });
        }
        let mut world = Self::new(config)?;
        let mut max_body_id = 0_u64;
        for record in body_array {
            let (handle, body) = body_from_json(record)?;
            if world.bodies.insert(handle, body).is_some() {
                return Err(PhysicsError::DuplicateId("body", handle.get()));
            }
            max_body_id = max_body_id.max(handle.get());
        }
        validate_next_id(next_body_id, max_body_id, "body")?;
        let mut max_constraint_id = 0_u64;
        for record in constraint_array {
            let (handle, constraint) = constraint_from_json(record, &world.bodies)?;
            if world.constraints.insert(handle, constraint).is_some() {
                return Err(PhysicsError::DuplicateId("constraint", handle.get()));
            }
            max_constraint_id = max_constraint_id.max(handle.get());
        }
        validate_next_id(next_constraint_id, max_constraint_id, "constraint")?;
        world.next_body_id = next_body_id;
        world.next_constraint_id = next_constraint_id;
        Ok(world)
    }
}

fn validate_next_id(next_id: u64, maximum_id: u64, kind: &'static str) -> Result<(), PhysicsError> {
    if next_id == 0 || next_id >= MAX_JSON_SAFE_INTEGER || next_id <= maximum_id {
        return Err(PhysicsError::InvalidField(match kind {
            "body" => "next_body_id",
            _ => "next_constraint_id",
        }));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Contact generation.
// ---------------------------------------------------------------------------

fn generate_contacts(
    bodies: &BTreeMap<BodyHandle, RigidBody>,
    config: &WorldConfig,
) -> Result<Vec<Contact>, PhysicsError> {
    let mut contacts = Vec::new();
    if let Some(ground_y) = config.ground_y {
        for (handle, body) in bodies {
            if !body.is_dynamic() {
                continue;
            }
            if let Some(contact) = plane_contact(*handle, body, ground_y) {
                push_contact(&mut contacts, contact)?;
            }
        }
    }
    let handles: Vec<BodyHandle> = bodies.keys().copied().collect();
    for i in 0..handles.len() {
        for j in (i + 1)..handles.len() {
            let a_handle = handles[i];
            let b_handle = handles[j];
            let (Some(a), Some(b)) = (bodies.get(&a_handle), bodies.get(&b_handle)) else {
                continue;
            };
            if !a.is_dynamic() && !b.is_dynamic() {
                continue;
            }
            let delta = v_sub(b.position, a.position);
            let radius_sum = a.shape.bounding_radius() + b.shape.bounding_radius();
            if v_len_sq(delta) > radius_sum * radius_sum {
                continue;
            }
            if let Some(contact) = pair_contact(a_handle, a, b_handle, b) {
                push_contact(&mut contacts, contact)?;
            }
        }
    }
    for contact in &contacts {
        if !v_is_finite(contact.normal)
            || !v_is_finite(contact.point)
            || !contact.normal.iter().all(|v| v.is_finite())
            || !contact.penetration.is_finite()
        {
            return Err(PhysicsError::NonFinite("contact"));
        }
    }
    Ok(contacts)
}

fn push_contact(contacts: &mut Vec<Contact>, contact: Contact) -> Result<(), PhysicsError> {
    if contacts.len() >= MAX_CONTACTS {
        return Err(PhysicsError::ContactLimit {
            limit: MAX_CONTACTS,
        });
    }
    contacts.push(contact);
    Ok(())
}

fn plane_contact(handle: BodyHandle, body: &RigidBody, ground_y: f32) -> Option<Contact> {
    let normal = [0.0, -1.0, 0.0];
    let (lowest_y, point) = match body.shape {
        Shape::Sphere { radius } => {
            let lowest = body.position[1] - radius;
            (
                lowest,
                [
                    body.position[0],
                    body.position[1] - radius,
                    body.position[2],
                ],
            )
        }
        Shape::Box { half_extents } => {
            let ext = rotated_axes(body.orientation);
            let extent_y = ext[0][1].abs() * half_extents[0]
                + ext[1][1].abs() * half_extents[1]
                + ext[2][1].abs() * half_extents[2];
            let lowest = body.position[1] - extent_y;
            let mut point = body.position;
            for axis in 0..3 {
                let component = ext[axis][1];
                let sign = if component > 0.0 {
                    1.0
                } else if component < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                point = v_sub(point, v_scale(ext[axis], sign * half_extents[axis]));
            }
            (lowest, point)
        }
    };
    let penetration = ground_y - lowest_y;
    if penetration <= 0.0 {
        return None;
    }
    Some(Contact {
        body_a: handle,
        body_b: None,
        normal,
        point,
        penetration,
        friction: body.friction,
        restitution: body.restitution,
    })
}

fn rotated_axes(orientation: Quat) -> [Vec3; 3] {
    [
        q_rotate(orientation, [1.0, 0.0, 0.0]),
        q_rotate(orientation, [0.0, 1.0, 0.0]),
        q_rotate(orientation, [0.0, 0.0, 1.0]),
    ]
}

fn pair_contact(
    a_handle: BodyHandle,
    a: &RigidBody,
    b_handle: BodyHandle,
    b: &RigidBody,
) -> Option<Contact> {
    let (normal, point, penetration) = match (a.shape, b.shape) {
        (Shape::Sphere { radius: ra }, Shape::Sphere { radius: rb }) => {
            sphere_sphere(a, ra, b, rb)?
        }
        (Shape::Box { half_extents }, Shape::Sphere { radius }) => {
            sphere_box(b, radius, a, half_extents)?
        }
        (Shape::Sphere { radius }, Shape::Box { half_extents }) => {
            let (n, p, pen) = sphere_box(a, radius, b, half_extents)?;
            (v_scale(n, -1.0), p, pen)
        }
        (Shape::Box { half_extents: ha }, Shape::Box { half_extents: hb }) => {
            box_box_aabb(a, ha, b, hb)?
        }
    };
    Some(Contact {
        body_a: a_handle,
        body_b: Some(b_handle),
        normal,
        point,
        penetration,
        friction: (a.friction * b.friction).sqrt(),
        restitution: a.restitution.max(b.restitution),
    })
}

fn sphere_sphere(a: &RigidBody, ra: f32, b: &RigidBody, rb: f32) -> Option<(Vec3, Vec3, f32)> {
    let delta = v_sub(b.position, a.position);
    let distance_sq = v_len_sq(delta);
    let radius_sum = ra + rb;
    if distance_sq >= radius_sum * radius_sum {
        return None;
    }
    let distance = distance_sq.sqrt();
    let normal = if distance > GEOMETRY_EPSILON {
        v_scale(delta, 1.0 / distance)
    } else {
        [0.0, 1.0, 0.0]
    };
    let penetration = radius_sum - distance;
    let point = v_add(a.position, v_scale(normal, ra - 0.5 * penetration));
    Some((normal, point, penetration))
}

fn sphere_box(
    sphere: &RigidBody,
    radius: f32,
    box_body: &RigidBody,
    half_extents: Vec3,
) -> Option<(Vec3, Vec3, f32)> {
    let relative_world = v_sub(sphere.position, box_body.position);
    let local_center = q_rotate_inv(box_body.orientation, relative_world);
    let mut closest = [0.0; 3];
    for axis in 0..3 {
        let limit = half_extents[axis];
        closest[axis] = local_center[axis].clamp(-limit, limit);
    }
    let delta = v_sub(local_center, closest);
    let distance_sq = v_len_sq(delta);
    if distance_sq >= radius * radius {
        return None;
    }
    let distance = distance_sq.sqrt();
    let (local_normal, penetration) = if distance > GEOMETRY_EPSILON {
        (v_scale(delta, 1.0 / distance), radius - distance)
    } else {
        let mut best_axis = 0;
        let mut best_depth = f32::INFINITY;
        for axis in 0..3 {
            let depth = half_extents[axis] - local_center[axis].abs();
            if depth < best_depth {
                best_depth = depth;
                best_axis = axis;
            }
        }
        let sign = if local_center[best_axis] < 0.0 {
            -1.0
        } else {
            1.0
        };
        let mut normal = [0.0; 3];
        normal[best_axis] = sign;
        (normal, radius + best_depth)
    };
    let normal = q_rotate(box_body.orientation, local_normal);
    let closest_local = v_add(closest, [0.0, 0.0, 0.0]);
    let closest_world = v_add(
        box_body.position,
        q_rotate(box_body.orientation, closest_local),
    );
    let point = if distance > GEOMETRY_EPSILON {
        closest_world
    } else {
        v_sub(sphere.position, v_scale(normal, radius))
    };
    Some((normal, point, penetration))
}

fn box_box_aabb(a: &RigidBody, ha: Vec3, b: &RigidBody, hb: Vec3) -> Option<(Vec3, Vec3, f32)> {
    let extent_a = world_aabb_extents(a.orientation, ha);
    let extent_b = world_aabb_extents(b.orientation, hb);
    let min_a = v_sub(a.position, extent_a);
    let max_a = v_add(a.position, extent_a);
    let min_b = v_sub(b.position, extent_b);
    let max_b = v_add(b.position, extent_b);
    let mut best_axis = 0;
    let mut best_overlap = f32::INFINITY;
    for axis in 0..3 {
        let overlap = max_a[axis].min(max_b[axis]) - min_a[axis].max(min_b[axis]);
        if overlap <= 0.0 {
            return None;
        }
        if overlap < best_overlap {
            best_overlap = overlap;
            best_axis = axis;
        }
    }
    let direction = b.position[best_axis] - a.position[best_axis];
    let sign = if direction < 0.0 { -1.0 } else { 1.0 };
    let mut normal = [0.0; 3];
    normal[best_axis] = sign;
    let mut point = [0.0; 3];
    for axis in 0..3 {
        let low = min_a[axis].max(min_b[axis]);
        let high = max_a[axis].min(max_b[axis]);
        point[axis] = 0.5 * (low + high);
    }
    Some((normal, point, best_overlap))
}

fn world_aabb_extents(orientation: Quat, half_extents: Vec3) -> Vec3 {
    let axes = rotated_axes(orientation);
    let mut extents = [0.0; 3];
    for world_axis in 0..3 {
        extents[world_axis] = axes[0][world_axis].abs() * half_extents[0]
            + axes[1][world_axis].abs() * half_extents[1]
            + axes[2][world_axis].abs() * half_extents[2];
    }
    extents
}

// ---------------------------------------------------------------------------
// Velocity-level sequential-impulse solver.
// ---------------------------------------------------------------------------

fn effective_mass_axis(
    bodies: &BTreeMap<BodyHandle, RigidBody>,
    body_a: BodyHandle,
    body_b: Option<BodyHandle>,
    levers: (Vec3, Vec3),
    axis: Vec3,
) -> f32 {
    let mut k = 0.0;
    if let Some(body) = bodies.get(&body_a) {
        k += body.inv_mass;
        let angular = v_cross(
            body.inertia_apply_inverse(v_cross(levers.0, axis)),
            levers.0,
        );
        k += v_dot(axis, angular);
    }
    if let Some(hb) = body_b {
        if let Some(body) = bodies.get(&hb) {
            k += body.inv_mass;
            let angular = v_cross(
                body.inertia_apply_inverse(v_cross(levers.1, axis)),
                levers.1,
            );
            k += v_dot(axis, angular);
        }
    }
    if k.is_finite() {
        k.max(0.0)
    } else {
        0.0
    }
}

fn apply_pair_impulse(
    bodies: &mut BTreeMap<BodyHandle, RigidBody>,
    body_a: BodyHandle,
    body_b: Option<BodyHandle>,
    levers: (Vec3, Vec3),
    impulse_on_a: Vec3,
) {
    if let Some(body) = bodies.get_mut(&body_a) {
        if body.inv_mass > 0.0 {
            body.apply_impulse_internal(impulse_on_a, levers.0);
        }
    }
    if let Some(hb) = body_b {
        if let Some(body) = bodies.get_mut(&hb) {
            if body.inv_mass > 0.0 {
                body.apply_impulse_internal(v_scale(impulse_on_a, -1.0), levers.1);
            }
        }
    }
}

fn relative_contact_velocity(
    bodies: &BTreeMap<BodyHandle, RigidBody>,
    contact: &Contact,
    state: &ContactState,
) -> Vec3 {
    let mut relative = [0.0; 3];
    if let Some(body) = bodies.get(&contact.body_a) {
        relative = v_sub(relative, body.point_velocity(state.lever_a));
    }
    if let Some(hb) = contact.body_b {
        if let Some(body) = bodies.get(&hb) {
            relative = v_add(relative, body.point_velocity(state.lever_b));
        }
    }
    relative
}

fn prepare_contact_states(
    contacts: &[Contact],
    bodies: &BTreeMap<BodyHandle, RigidBody>,
    config: &WorldConfig,
    h: f32,
) -> Vec<ContactState> {
    let mut states = Vec::with_capacity(contacts.len());
    for contact in contacts {
        let lever_a = bodies
            .get(&contact.body_a)
            .map_or([0.0; 3], |b| v_sub(contact.point, b.position));
        let lever_b = contact
            .body_b
            .and_then(|hb| bodies.get(&hb))
            .map_or([0.0; 3], |b| v_sub(contact.point, b.position));
        let levers = (lever_a, lever_b);
        let (t1, t2) = tangent_basis(contact.normal);
        let k_normal = effective_mass_axis(
            bodies,
            contact.body_a,
            contact.body_b,
            levers,
            contact.normal,
        );
        let k_tangent = [
            effective_mass_axis(bodies, contact.body_a, contact.body_b, levers, t1),
            effective_mass_axis(bodies, contact.body_a, contact.body_b, levers, t2),
        ];
        let initial = relative_contact_velocity(
            bodies,
            contact,
            &ContactState {
                normal_impulse: 0.0,
                tangent_impulse: [0.0; 2],
                target_velocity: 0.0,
                k_normal,
                k_tangent,
                tangent: [t1, t2],
                lever_a,
                lever_b,
            },
        );
        let vn0 = v_dot(initial, contact.normal);
        let restitution_target = if vn0 < -config.restitution_threshold {
            -contact.restitution * vn0
        } else {
            0.0
        };
        let depth = (contact.penetration - config.contact_slop).max(0.0);
        let baumgarte_target = (CONTACT_BAUMGARTE * depth / h).min(MAX_BIAS_VELOCITY);
        states.push(ContactState {
            normal_impulse: 0.0,
            tangent_impulse: [0.0; 2],
            target_velocity: restitution_target.max(baumgarte_target),
            k_normal,
            k_tangent,
            tangent: [t1, t2],
            lever_a,
            lever_b,
        });
    }
    states
}

fn solve_contacts(
    bodies: &mut BTreeMap<BodyHandle, RigidBody>,
    contacts: &[Contact],
    states: &mut [ContactState],
) {
    for (contact, state) in contacts.iter().zip(states.iter_mut()) {
        let levers = (state.lever_a, state.lever_b);
        if state.k_normal > MIN_EFFECTIVE_MASS {
            let relative = relative_contact_velocity(bodies, contact, state);
            let vn = v_dot(relative, contact.normal);
            let candidate = (state.normal_impulse + (state.target_velocity - vn) / state.k_normal)
                .clamp(0.0, MAX_SOLVER_IMPULSE);
            let delta = candidate - state.normal_impulse;
            if delta != 0.0 {
                state.normal_impulse = candidate;
                apply_pair_impulse(
                    bodies,
                    contact.body_a,
                    contact.body_b,
                    levers,
                    v_scale(contact.normal, -delta),
                );
            }
        }
        for tangent_index in 0..2 {
            let k_tangent = state.k_tangent[tangent_index];
            if k_tangent <= MIN_EFFECTIVE_MASS {
                continue;
            }
            let tangent = state.tangent[tangent_index];
            let relative = relative_contact_velocity(bodies, contact, state);
            let vt = v_dot(relative, tangent);
            let max_friction = contact.friction * state.normal_impulse;
            let old = state.tangent_impulse[tangent_index];
            let candidate = (old + vt / k_tangent).clamp(-max_friction, max_friction);
            let delta = candidate - old;
            if delta != 0.0 {
                state.tangent_impulse[tangent_index] = candidate;
                apply_pair_impulse(
                    bodies,
                    contact.body_a,
                    contact.body_b,
                    levers,
                    v_scale(tangent, delta),
                );
            }
        }
    }
}

fn constraint_world_anchors(
    constraint: &Constraint,
    bodies: &BTreeMap<BodyHandle, RigidBody>,
) -> (Vec3, Vec3, Vec3, Vec3) {
    let (p_a, r_a) = if let Some(body) = bodies.get(&constraint.body_a) {
        let lever = q_rotate(body.orientation, constraint.anchor_a);
        (v_add(body.position, lever), lever)
    } else {
        ([0.0; 3], [0.0; 3])
    };
    let (p_b, r_b) = match constraint.body_b {
        Some(handle) => match bodies.get(&handle) {
            Some(body) => {
                let lever = q_rotate(body.orientation, constraint.anchor_b);
                (v_add(body.position, lever), lever)
            }
            None => ([0.0; 3], [0.0; 3]),
        },
        None => (constraint.anchor_b, [0.0; 3]),
    };
    (p_a, p_b, r_a, r_b)
}

fn solve_constraints(
    bodies: &mut BTreeMap<BodyHandle, RigidBody>,
    constraints: &BTreeMap<ConstraintHandle, Constraint>,
    states: &mut [ConstraintState],
    h: f32,
) {
    for (constraint, state) in constraints.values().zip(states.iter_mut()) {
        match constraint.kind {
            ConstraintKind::Distance { rest_length } => {
                solve_distance_joint(bodies, constraint, state, rest_length, h);
            }
            ConstraintKind::SpringDistance { .. } => {
                solve_spring_distance(bodies, constraint, state, h);
            }
            ConstraintKind::Hinge => solve_hinge_joint(bodies, constraint, state, h),
            ConstraintKind::AngularLimit { .. } => {
                solve_angular_limit(bodies, constraint, state, h);
            }
            ConstraintKind::AngularMotor { .. } => {
                solve_angular_motor(bodies, constraint, state, h);
            }
        }
    }
}

fn solve_distance_joint(
    bodies: &mut BTreeMap<BodyHandle, RigidBody>,
    constraint: &Constraint,
    state: &mut ConstraintState,
    rest_length: f32,
    h: f32,
) {
    let (p_a, p_b, r_a, r_b) = constraint_world_anchors(constraint, bodies);
    let delta = v_sub(p_b, p_a);
    let length = v_len(delta);
    let normal = if length > GEOMETRY_EPSILON {
        v_scale(delta, 1.0 / length)
    } else {
        [0.0, 1.0, 0.0]
    };
    let error = length - rest_length;
    let target = (-(JOINT_BAUMGARTE / h) * error).clamp(-MAX_BIAS_VELOCITY, MAX_BIAS_VELOCITY);
    let levers = (r_a, r_b);
    let k = effective_mass_axis(bodies, constraint.body_a, constraint.body_b, levers, normal);
    if k <= MIN_EFFECTIVE_MASS {
        return;
    }
    let relative = anchor_relative_velocity(bodies, constraint, levers);
    let c_dot = v_dot(relative, normal);
    let j = (c_dot - target) / k;
    let old = state.accumulated[0];
    let candidate = (old + j).clamp(-MAX_SOLVER_IMPULSE, MAX_SOLVER_IMPULSE);
    let delta_impulse = candidate - old;
    if delta_impulse != 0.0 {
        state.accumulated[0] = candidate;
        apply_pair_impulse(
            bodies,
            constraint.body_a,
            constraint.body_b,
            levers,
            v_scale(normal, delta_impulse),
        );
    }
}

fn solve_spring_distance(
    bodies: &mut BTreeMap<BodyHandle, RigidBody>,
    constraint: &Constraint,
    state: &mut ConstraintState,
    h: f32,
) {
    let ConstraintKind::SpringDistance {
        rest_length,
        stiffness,
        damping,
        max_force,
    } = constraint.kind
    else {
        return;
    };
    if stiffness == 0.0 && damping == 0.0 {
        return;
    }
    if !h.is_finite() || h <= 0.0 {
        return;
    }
    // Apply once per substep (soft force, not an iterative hard constraint).
    if state.accumulated[2] != 0.0 {
        return;
    }
    let (p_a, p_b, r_a, r_b) = constraint_world_anchors(constraint, bodies);
    let delta = v_sub(p_b, p_a);
    let length = v_len(delta);
    let normal = if length > GEOMETRY_EPSILON {
        v_scale(delta, 1.0 / length)
    } else {
        [0.0, 1.0, 0.0]
    };
    let error = length - rest_length;
    let levers = (r_a, r_b);
    let k = effective_mass_axis(bodies, constraint.body_a, constraint.body_b, levers, normal);
    if k <= MIN_EFFECTIVE_MASS {
        return;
    }
    let relative = anchor_relative_velocity(bodies, constraint, levers);
    let v_dot_n = v_dot(relative, normal);
    // Soft spring-damper impulse along the constraint normal.
    // Positive impulse pulls body_a toward body_b (and body_b toward body_a),
    // which reduces positive stretch error (distance > rest_length).
    let max_impulse = (max_force * h).clamp(0.0, MAX_SOLVER_IMPULSE);
    let spring_impulse = (stiffness * error * h).clamp(-max_impulse, max_impulse);
    // Damping resists relative velocity but is clamped to avoid reversing it
    // (prevents explicit-damper instability at large damping coefficients).
    let raw_damping_impulse = damping * v_dot_n * h;
    let max_damping_impulse = (v_dot_n.abs() / k).min(max_impulse);
    let damping_impulse = raw_damping_impulse.clamp(-max_damping_impulse, max_damping_impulse);
    let desired = (spring_impulse + damping_impulse).clamp(-max_impulse, max_impulse);
    if !desired.is_finite() || desired == 0.0 {
        state.accumulated[2] = 1.0;
        return;
    }
    state.accumulated[0] = desired;
    state.accumulated[2] = 1.0;
    apply_pair_impulse(
        bodies,
        constraint.body_a,
        constraint.body_b,
        levers,
        v_scale(normal, desired),
    );
}
fn solve_hinge_joint(
    bodies: &mut BTreeMap<BodyHandle, RigidBody>,
    constraint: &Constraint,
    state: &mut ConstraintState,
    h: f32,
) {
    let (p_a, p_b, r_a, r_b) = constraint_world_anchors(constraint, bodies);
    let levers = (r_a, r_b);
    let error = v_sub(p_b, p_a);
    let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for axis_index in 0..3 {
        let axis = axes[axis_index];
        let k = effective_mass_axis(bodies, constraint.body_a, constraint.body_b, levers, axis);
        if k <= MIN_EFFECTIVE_MASS {
            continue;
        }
        let target = (-(JOINT_BAUMGARTE / h) * v_dot(error, axis))
            .clamp(-MAX_BIAS_VELOCITY, MAX_BIAS_VELOCITY);
        let relative = anchor_relative_velocity(bodies, constraint, levers);
        let c_dot = v_dot(relative, axis);
        let j = (c_dot - target) / k;
        let old = state.accumulated[axis_index];
        let candidate = (old + j).clamp(-MAX_SOLVER_IMPULSE, MAX_SOLVER_IMPULSE);
        let delta_impulse = candidate - old;
        if delta_impulse != 0.0 {
            state.accumulated[axis_index] = candidate;
            apply_pair_impulse(
                bodies,
                constraint.body_a,
                constraint.body_b,
                levers,
                v_scale(axis, delta_impulse),
            );
        }
    }
}

fn normalized_finite(v: Vec3) -> Option<Vec3> {
    if !v_is_finite(v) {
        return None;
    }
    let len_sq = v_len_sq(v);
    if !len_sq.is_finite() || len_sq < GEOMETRY_EPSILON * GEOMETRY_EPSILON {
        return None;
    }
    let len = len_sq.sqrt();
    if !len.is_finite() || len <= 0.0 {
        return None;
    }
    Some(v_scale(v, 1.0 / len))
}

fn effective_angular_mass(
    bodies: &BTreeMap<BodyHandle, RigidBody>,
    body_a: BodyHandle,
    body_b: Option<BodyHandle>,
    axis: Vec3,
) -> f32 {
    let mut k = 0.0;
    if let Some(body) = bodies.get(&body_a) {
        if body.is_dynamic() {
            let response = body.inertia_apply_inverse(axis);
            k += v_dot(axis, response);
        }
    }
    if let Some(hb) = body_b {
        if let Some(body) = bodies.get(&hb) {
            if body.is_dynamic() {
                let response = body.inertia_apply_inverse(axis);
                k += v_dot(axis, response);
            }
        }
    }
    if k.is_finite() {
        k.max(0.0)
    } else {
        0.0
    }
}

fn apply_pair_angular_impulse(
    bodies: &mut BTreeMap<BodyHandle, RigidBody>,
    body_a: BodyHandle,
    body_b: Option<BodyHandle>,
    angular_impulse_on_a: Vec3,
) {
    if !v_is_finite(angular_impulse_on_a) {
        return;
    }
    if let Some(body) = bodies.get_mut(&body_a) {
        if body.is_dynamic() {
            let delta = body.inertia_apply_inverse(angular_impulse_on_a);
            let updated = v_add(body.angular_velocity, delta);
            if v_is_finite(updated) {
                body.angular_velocity = updated;
            }
            body.clamp_velocities();
        }
    }
    if let Some(hb) = body_b {
        if let Some(body) = bodies.get_mut(&hb) {
            if body.is_dynamic() {
                let delta = body.inertia_apply_inverse(v_scale(angular_impulse_on_a, -1.0));
                let updated = v_add(body.angular_velocity, delta);
                if v_is_finite(updated) {
                    body.angular_velocity = updated;
                }
                body.clamp_velocities();
            }
        }
    }
}

fn solve_angular_limit(
    bodies: &mut BTreeMap<BodyHandle, RigidBody>,
    constraint: &Constraint,
    state: &mut ConstraintState,
    h: f32,
) {
    let ConstraintKind::AngularLimit {
        axis_a,
        axis_b,
        min_angle,
        max_angle,
    } = constraint.kind
    else {
        return;
    };
    let (world_a, world_b, omega_a, omega_b) = {
        let Some(body_a) = bodies.get(&constraint.body_a) else {
            return;
        };
        let Some(wa) = normalized_finite(q_rotate(body_a.orientation, axis_a)) else {
            return;
        };
        let (wb, omega_b, dynamic_b) = if let Some(hb) = constraint.body_b {
            let Some(body_b) = bodies.get(&hb) else {
                return;
            };
            let Some(wb) = normalized_finite(q_rotate(body_b.orientation, axis_b)) else {
                return;
            };
            (wb, body_b.angular_velocity, body_b.is_dynamic())
        } else {
            let Some(wb) = normalized_finite(axis_b) else {
                return;
            };
            (wb, [0.0, 0.0, 0.0], false)
        };
        if !body_a.is_dynamic() && !dynamic_b {
            return;
        }
        (wa, wb, body_a.angular_velocity, omega_b)
    };

    let cos_theta = v_dot(world_a, world_b).clamp(-1.0, 1.0);
    let theta = cos_theta.acos();
    let (violation, upper_side) = if theta > max_angle {
        (theta - max_angle, true)
    } else if theta < min_angle {
        (min_angle - theta, false)
    } else {
        return;
    };
    if !violation.is_finite() || violation <= 0.0 {
        return;
    }

    let cross = v_cross(world_a, world_b);
    let m = normalized_finite(cross).unwrap_or_else(|| tangent_basis(world_a).0);
    let k = effective_angular_mass(bodies, constraint.body_a, constraint.body_b, m);
    if k <= MIN_EFFECTIVE_MASS {
        return;
    }

    // d(theta)/dt = -(omega_a - omega_b) . normalize(axis_a x axis_b).
    let relative = v_sub(omega_a, omega_b);
    let rate = -v_dot(relative, m);
    let bias = ((JOINT_BAUMGARTE / h) * violation)
        .clamp(-MAX_BIAS_VELOCITY, MAX_BIAS_VELOCITY)
        .abs();
    let target_rate = if upper_side { -bias } else { bias };
    let j = (rate - target_rate) / k;
    if !j.is_finite() {
        return;
    }
    let old = state.accumulated[0];
    let candidate = (old + j).clamp(-MAX_SOLVER_IMPULSE, MAX_SOLVER_IMPULSE);
    let delta_impulse = candidate - old;
    if delta_impulse != 0.0 && delta_impulse.is_finite() {
        state.accumulated[0] = candidate;
        apply_pair_angular_impulse(
            bodies,
            constraint.body_a,
            constraint.body_b,
            v_scale(m, delta_impulse),
        );
    }
}

fn solve_angular_motor(
    bodies: &mut BTreeMap<BodyHandle, RigidBody>,
    constraint: &Constraint,
    state: &mut ConstraintState,
    h: f32,
) {
    let ConstraintKind::AngularMotor {
        axis,
        target_angular_velocity,
        max_torque,
    } = constraint.kind
    else {
        return;
    };
    let (world_axis, omega_a, omega_b) = {
        let Some(body_a) = bodies.get(&constraint.body_a) else {
            return;
        };
        let Some(wa) = normalized_finite(q_rotate(body_a.orientation, axis)) else {
            return;
        };
        let (omega_b, dynamic_b) = if let Some(hb) = constraint.body_b {
            let Some(body_b) = bodies.get(&hb) else {
                return;
            };
            (body_b.angular_velocity, body_b.is_dynamic())
        } else {
            ([0.0, 0.0, 0.0], false)
        };
        if !body_a.is_dynamic() && !dynamic_b {
            return;
        }
        (wa, body_a.angular_velocity, omega_b)
    };
    let k = effective_angular_mass(bodies, constraint.body_a, constraint.body_b, world_axis);
    if k <= MIN_EFFECTIVE_MASS {
        return;
    }
    let max_impulse = (max_torque * h).min(MAX_SOLVER_IMPULSE);
    if !max_impulse.is_finite() || max_impulse <= 0.0 {
        return;
    }
    let w_rel = v_dot(v_sub(omega_a, omega_b), world_axis);
    let error = target_angular_velocity - w_rel;
    if !error.is_finite() {
        return;
    }
    let j = error / k;
    if !j.is_finite() {
        return;
    }
    let old = state.accumulated[0];
    let candidate = (old + j).clamp(-max_impulse, max_impulse);
    let delta_impulse = candidate - old;
    if delta_impulse != 0.0 && delta_impulse.is_finite() {
        state.accumulated[0] = candidate;
        apply_pair_angular_impulse(
            bodies,
            constraint.body_a,
            constraint.body_b,
            v_scale(world_axis, delta_impulse),
        );
    }
}

fn anchor_relative_velocity(
    bodies: &BTreeMap<BodyHandle, RigidBody>,
    constraint: &Constraint,
    levers: (Vec3, Vec3),
) -> Vec3 {
    let mut relative = [0.0; 3];
    if let Some(body) = bodies.get(&constraint.body_a) {
        relative = v_sub(relative, body.point_velocity(levers.0));
    }
    if let Some(hb) = constraint.body_b {
        if let Some(body) = bodies.get(&hb) {
            relative = v_add(relative, body.point_velocity(levers.1));
        }
    }
    relative
}

// ---------------------------------------------------------------------------
// JSON helpers.
// ---------------------------------------------------------------------------

fn json_error(error: json::JsonError) -> PhysicsError {
    PhysicsError::Serialization(error.to_string())
}

fn jnum(value: f32, field: &'static str) -> Result<json::Value, PhysicsError> {
    json::Value::number(f64::from(value)).map_err(|_| PhysicsError::NonFinite(field))
}

fn j_u64_id(value: u64, field: &'static str) -> Result<json::Value, PhysicsError> {
    if value > MAX_JSON_SAFE_INTEGER {
        return Err(PhysicsError::InvalidField(field));
    }
    json::Value::number(value as f64).map_err(|_| PhysicsError::NonFinite(field))
}

fn jinsert(
    object: &mut json::Value,
    key: &'static str,
    value: json::Value,
) -> Result<(), PhysicsError> {
    object.insert(key, value).map_err(json_error)
}

fn jvec3(value: Vec3, field: &'static str) -> Result<json::Value, PhysicsError> {
    Ok(json::Value::Array(vec![
        jnum(value[0], field)?,
        jnum(value[1], field)?,
        jnum(value[2], field)?,
    ]))
}

fn field<'a>(
    document: &'a json::Value,
    name: &'static str,
) -> Result<&'a json::Value, PhysicsError> {
    document.get(name).ok_or(PhysicsError::MissingField(name))
}

fn ensure_exact_keys(
    entries: &[(String, json::Value)],
    expected: &[&str],
    _context: &'static str,
) -> Result<(), PhysicsError> {
    for (key, _) in entries {
        if !expected.contains(&key.as_str()) {
            return Err(PhysicsError::UnknownField(key.clone()));
        }
    }
    for name in expected {
        if !entries.iter().any(|(key, _)| key == name) {
            return Err(PhysicsError::MissingField(match *name {
                "version" => "version",
                "config" => "config",
                "next_body_id" => "next_body_id",
                "next_constraint_id" => "next_constraint_id",
                "bodies" => "bodies",
                "constraints" => "constraints",
                "gravity" => "gravity",
                "fixed_dt" => "fixed_dt",
                "substeps" => "substeps",
                "solver_iterations" => "solver_iterations",
                "ground_y" => "ground_y",
                "contact_slop" => "contact_slop",
                "restitution_threshold" => "restitution_threshold",
                "id" => "id",
                "shape" => "shape",
                "motion" => "motion",
                "position" => "position",
                "orientation" => "orientation",
                "linear_velocity" => "linear_velocity",
                "angular_velocity" => "angular_velocity",
                "mass" => "mass",
                "restitution" => "restitution",
                "friction" => "friction",
                "linear_damping" => "linear_damping",
                "angular_damping" => "angular_damping",
                "type" => "type",
                "radius" => "radius",
                "half_extents" => "half_extents",
                "kind" => "kind",
                "body_a" => "body_a",
                "body_b" => "body_b",
                "anchor_a" => "anchor_a",
                "anchor_b" => "anchor_b",
                "rest_length" => "rest_length",
                "axis_a" => "axis_a",
                "axis_b" => "axis_b",
                "axis" => "axis",
                "min_angle" => "min_angle",
                "max_angle" => "max_angle",
                "target_angular_velocity" => "target_angular_velocity",
                "max_torque" => "max_torque",
                _ => return Err(PhysicsError::InvalidField("missing key")),
            }));
        }
    }
    Ok(())
}

fn json_f32(value: &json::Value, field_name: &'static str) -> Result<f32, PhysicsError> {
    let json::Value::Number(number) = value else {
        return Err(PhysicsError::InvalidField(field_name));
    };
    if !number.is_finite() || *number > f64::from(f32::MAX) || *number < f64::from(f32::MIN) {
        return Err(PhysicsError::NonFinite(field_name));
    }
    Ok(*number as f32)
}

fn json_u64(value: &json::Value, field_name: &'static str) -> Result<u64, PhysicsError> {
    value.as_u64().ok_or(PhysicsError::InvalidField(field_name))
}

fn json_vec3(value: &json::Value, field_name: &'static str) -> Result<Vec3, PhysicsError> {
    let array = value
        .as_array()
        .ok_or(PhysicsError::InvalidField(field_name))?;
    if array.len() != 3 {
        return Err(PhysicsError::InvalidField(field_name));
    }
    Ok([
        json_f32(&array[0], field_name)?,
        json_f32(&array[1], field_name)?,
        json_f32(&array[2], field_name)?,
    ])
}

fn json_quat(value: &json::Value, field_name: &'static str) -> Result<Quat, PhysicsError> {
    let array = value
        .as_array()
        .ok_or(PhysicsError::InvalidField(field_name))?;
    if array.len() != 4 {
        return Err(PhysicsError::InvalidField(field_name));
    }
    Ok([
        json_f32(&array[0], field_name)?,
        json_f32(&array[1], field_name)?,
        json_f32(&array[2], field_name)?,
        json_f32(&array[3], field_name)?,
    ])
}

fn config_to_json(config: &WorldConfig) -> Result<json::Value, PhysicsError> {
    let mut object = json::Value::object();
    jinsert(&mut object, "gravity", jvec3(config.gravity, "gravity")?)?;
    jinsert(&mut object, "fixed_dt", jnum(config.fixed_dt, "fixed_dt")?)?;
    jinsert(
        &mut object,
        "substeps",
        jnum(config.substeps as f32, "substeps")?,
    )?;
    jinsert(
        &mut object,
        "solver_iterations",
        jnum(config.solver_iterations as f32, "solver_iterations")?,
    )?;
    let ground = match config.ground_y {
        Some(y) => jnum(y, "ground_y")?,
        None => json::Value::Null,
    };
    jinsert(&mut object, "ground_y", ground)?;
    jinsert(
        &mut object,
        "contact_slop",
        jnum(config.contact_slop, "contact_slop")?,
    )?;
    jinsert(
        &mut object,
        "restitution_threshold",
        jnum(config.restitution_threshold, "restitution_threshold")?,
    )?;
    Ok(object)
}

fn config_from_json(value: &json::Value) -> Result<WorldConfig, PhysicsError> {
    let entries = value
        .as_object()
        .ok_or(PhysicsError::InvalidField("config"))?;
    ensure_exact_keys(
        entries,
        &[
            "gravity",
            "fixed_dt",
            "substeps",
            "solver_iterations",
            "ground_y",
            "contact_slop",
            "restitution_threshold",
        ],
        "config",
    )?;
    let gravity = json_vec3(field(value, "gravity")?, "gravity")?;
    let fixed_dt = json_f32(field(value, "fixed_dt")?, "fixed_dt")?;
    let substeps_raw = json_u64(field(value, "substeps")?, "substeps")?;
    let iterations_raw = json_u64(field(value, "solver_iterations")?, "solver_iterations")?;
    let substeps =
        u32::try_from(substeps_raw).map_err(|_| PhysicsError::InvalidField("substeps"))?;
    let solver_iterations = u32::try_from(iterations_raw)
        .map_err(|_| PhysicsError::InvalidField("solver_iterations"))?;
    let ground_y = match field(value, "ground_y")? {
        json::Value::Null => None,
        other => Some(json_f32(other, "ground_y")?),
    };
    let contact_slop = json_f32(field(value, "contact_slop")?, "contact_slop")?;
    let restitution_threshold = json_f32(
        field(value, "restitution_threshold")?,
        "restitution_threshold",
    )?;
    Ok(WorldConfig {
        gravity,
        fixed_dt,
        substeps,
        solver_iterations,
        ground_y,
        contact_slop,
        restitution_threshold,
    })
}

fn shape_to_json(shape: Shape) -> Result<json::Value, PhysicsError> {
    let mut object = json::Value::object();
    match shape {
        Shape::Sphere { radius } => {
            jinsert(&mut object, "type", json::Value::string("sphere"))?;
            jinsert(&mut object, "radius", jnum(radius, "radius")?)?;
        }
        Shape::Box { half_extents } => {
            jinsert(&mut object, "type", json::Value::string("box"))?;
            jinsert(
                &mut object,
                "half_extents",
                jvec3(half_extents, "half_extents")?,
            )?;
        }
    }
    Ok(object)
}

fn shape_from_json(value: &json::Value) -> Result<Shape, PhysicsError> {
    let entries = value
        .as_object()
        .ok_or(PhysicsError::InvalidField("shape"))?;
    let kind = field(value, "type")?
        .as_str()
        .ok_or(PhysicsError::InvalidField("shape.type"))?;
    match kind {
        "sphere" => {
            ensure_exact_keys(entries, &["type", "radius"], "shape")?;
            let radius = json_f32(field(value, "radius")?, "radius")?;
            let shape = Shape::Sphere { radius };
            shape.validate()?;
            Ok(shape)
        }
        "box" => {
            ensure_exact_keys(entries, &["type", "half_extents"], "shape")?;
            let half_extents = json_vec3(field(value, "half_extents")?, "half_extents")?;
            let shape = Shape::Box { half_extents };
            shape.validate()?;
            Ok(shape)
        }
        _ => Err(PhysicsError::InvalidField("shape.type")),
    }
}

fn body_to_json(handle: BodyHandle, body: &RigidBody) -> Result<json::Value, PhysicsError> {
    let mut object = json::Value::object();
    jinsert(&mut object, "id", j_u64_id(handle.get(), "body.id")?)?;
    jinsert(&mut object, "shape", shape_to_json(body.shape)?)?;
    jinsert(
        &mut object,
        "motion",
        json::Value::string(body.motion.as_str()),
    )?;
    jinsert(&mut object, "position", jvec3(body.position, "position")?)?;
    jinsert(
        &mut object,
        "orientation",
        json::Value::Array(vec![
            jnum(body.orientation[0], "orientation")?,
            jnum(body.orientation[1], "orientation")?,
            jnum(body.orientation[2], "orientation")?,
            jnum(body.orientation[3], "orientation")?,
        ]),
    )?;
    jinsert(
        &mut object,
        "linear_velocity",
        jvec3(body.linear_velocity, "linear_velocity")?,
    )?;
    jinsert(
        &mut object,
        "angular_velocity",
        jvec3(body.angular_velocity, "angular_velocity")?,
    )?;
    jinsert(&mut object, "mass", jnum(body.mass, "mass")?)?;
    jinsert(
        &mut object,
        "restitution",
        jnum(body.restitution, "restitution")?,
    )?;
    jinsert(&mut object, "friction", jnum(body.friction, "friction")?)?;
    jinsert(
        &mut object,
        "linear_damping",
        jnum(body.linear_damping, "linear_damping")?,
    )?;
    jinsert(
        &mut object,
        "angular_damping",
        jnum(body.angular_damping, "angular_damping")?,
    )?;
    Ok(object)
}

fn body_from_json(value: &json::Value) -> Result<(BodyHandle, RigidBody), PhysicsError> {
    let entries = value
        .as_object()
        .ok_or(PhysicsError::InvalidField("body"))?;
    ensure_exact_keys(
        entries,
        &[
            "id",
            "shape",
            "motion",
            "position",
            "orientation",
            "linear_velocity",
            "angular_velocity",
            "mass",
            "restitution",
            "friction",
            "linear_damping",
            "angular_damping",
        ],
        "body",
    )?;
    let raw_id = json_u64(field(value, "id")?, "body.id")?;
    if raw_id > MAX_JSON_SAFE_INTEGER {
        return Err(PhysicsError::InvalidField("body.id"));
    }
    let handle = BodyHandle::from_raw(raw_id).ok_or(PhysicsError::InvalidField("body.id"))?;
    let shape = shape_from_json(field(value, "shape")?)?;
    let motion_text = field(value, "motion")?
        .as_str()
        .ok_or(PhysicsError::InvalidField("motion"))?;
    let motion = BodyMotion::parse(motion_text).ok_or(PhysicsError::InvalidField("motion"))?;
    let desc = BodyDesc {
        shape,
        motion,
        position: json_vec3(field(value, "position")?, "position")?,
        orientation: json_quat(field(value, "orientation")?, "orientation")?,
        linear_velocity: json_vec3(field(value, "linear_velocity")?, "linear_velocity")?,
        angular_velocity: json_vec3(field(value, "angular_velocity")?, "angular_velocity")?,
        mass: json_f32(field(value, "mass")?, "mass")?,
        restitution: json_f32(field(value, "restitution")?, "restitution")?,
        friction: json_f32(field(value, "friction")?, "friction")?,
        linear_damping: json_f32(field(value, "linear_damping")?, "linear_damping")?,
        angular_damping: json_f32(field(value, "angular_damping")?, "angular_damping")?,
    };
    let body = build_rigid_body(&desc)?;
    Ok((handle, body))
}

fn constraint_to_json(
    handle: ConstraintHandle,
    constraint: &Constraint,
) -> Result<json::Value, PhysicsError> {
    let mut object = json::Value::object();
    jinsert(&mut object, "id", j_u64_id(handle.get(), "constraint.id")?)?;
    let kind_name = match constraint.kind {
        ConstraintKind::Distance { .. } => "distance",
        ConstraintKind::SpringDistance { .. } => "spring_distance",
        ConstraintKind::Hinge => "hinge",
        ConstraintKind::AngularLimit { .. } => "angular_limit",
        ConstraintKind::AngularMotor { .. } => "angular_motor",
    };
    jinsert(&mut object, "kind", json::Value::string(kind_name))?;
    jinsert(
        &mut object,
        "body_a",
        j_u64_id(constraint.body_a.get(), "body_a")?,
    )?;
    let body_b = match constraint.body_b {
        Some(handle) => j_u64_id(handle.get(), "body_b")?,
        None => json::Value::Null,
    };
    jinsert(&mut object, "body_b", body_b)?;
    jinsert(
        &mut object,
        "anchor_a",
        jvec3(constraint.anchor_a, "anchor_a")?,
    )?;
    jinsert(
        &mut object,
        "anchor_b",
        jvec3(constraint.anchor_b, "anchor_b")?,
    )?;
    match constraint.kind {
        ConstraintKind::Distance { rest_length } => {
            jinsert(
                &mut object,
                "rest_length",
                jnum(rest_length, "rest_length")?,
            )?;
        }
        ConstraintKind::SpringDistance {
            rest_length,
            stiffness,
            damping,
            max_force,
        } => {
            jinsert(
                &mut object,
                "rest_length",
                jnum(rest_length, "rest_length")?,
            )?;
            jinsert(&mut object, "stiffness", jnum(stiffness, "stiffness")?)?;
            jinsert(&mut object, "damping", jnum(damping, "damping")?)?;
            jinsert(&mut object, "max_force", jnum(max_force, "max_force")?)?;
        }
        ConstraintKind::Hinge => {
            jinsert(&mut object, "rest_length", jnum(0.0, "rest_length")?)?;
        }
        ConstraintKind::AngularLimit {
            axis_a,
            axis_b,
            min_angle,
            max_angle,
        } => {
            jinsert(&mut object, "axis_a", jvec3(axis_a, "axis_a")?)?;
            jinsert(&mut object, "axis_b", jvec3(axis_b, "axis_b")?)?;
            jinsert(&mut object, "min_angle", jnum(min_angle, "min_angle")?)?;
            jinsert(&mut object, "max_angle", jnum(max_angle, "max_angle")?)?;
        }
        ConstraintKind::AngularMotor {
            axis,
            target_angular_velocity,
            max_torque,
        } => {
            jinsert(&mut object, "axis", jvec3(axis, "axis")?)?;
            jinsert(
                &mut object,
                "target_angular_velocity",
                jnum(target_angular_velocity, "target_angular_velocity")?,
            )?;
            jinsert(&mut object, "max_torque", jnum(max_torque, "max_torque")?)?;
        }
    }
    Ok(object)
}

#[allow(clippy::too_many_lines)]
fn constraint_from_json(
    value: &json::Value,
    bodies: &BTreeMap<BodyHandle, RigidBody>,
) -> Result<(ConstraintHandle, Constraint), PhysicsError> {
    let entries = value
        .as_object()
        .ok_or(PhysicsError::InvalidField("constraint"))?;
    let kind_text = field(value, "kind")?
        .as_str()
        .ok_or(PhysicsError::InvalidField("constraint.kind"))?;
    let expected_keys: &[&str] = match kind_text {
        "distance" | "hinge" => &[
            "id",
            "kind",
            "body_a",
            "body_b",
            "anchor_a",
            "anchor_b",
            "rest_length",
        ],
        "spring_distance" => &[
            "id",
            "kind",
            "body_a",
            "body_b",
            "anchor_a",
            "anchor_b",
            "rest_length",
            "stiffness",
            "damping",
            "max_force",
        ],
        "angular_limit" => &[
            "id",
            "kind",
            "body_a",
            "body_b",
            "anchor_a",
            "anchor_b",
            "axis_a",
            "axis_b",
            "min_angle",
            "max_angle",
        ],
        "angular_motor" => &[
            "id",
            "kind",
            "body_a",
            "body_b",
            "anchor_a",
            "anchor_b",
            "axis",
            "target_angular_velocity",
            "max_torque",
        ],
        _ => return Err(PhysicsError::InvalidField("constraint.kind")),
    };
    ensure_exact_keys(entries, expected_keys, "constraint")?;
    let raw_id = json_u64(field(value, "id")?, "constraint.id")?;
    if raw_id > MAX_JSON_SAFE_INTEGER {
        return Err(PhysicsError::InvalidField("constraint.id"));
    }
    let handle =
        ConstraintHandle::from_raw(raw_id).ok_or(PhysicsError::InvalidField("constraint.id"))?;
    let kind = match kind_text {
        "distance" => ConstraintKind::Distance {
            rest_length: json_f32(field(value, "rest_length")?, "rest_length")?,
        },
        "spring_distance" => ConstraintKind::SpringDistance {
            rest_length: json_f32(field(value, "rest_length")?, "rest_length")?,
            stiffness: json_f32(field(value, "stiffness")?, "stiffness")?,
            damping: json_f32(field(value, "damping")?, "damping")?,
            max_force: json_f32(field(value, "max_force")?, "max_force")?,
        },
        "hinge" => {
            let rest_length = json_f32(field(value, "rest_length")?, "rest_length")?;
            ensure_finite(rest_length, "rest_length")?;
            if rest_length != 0.0 {
                return Err(PhysicsError::InvalidConstraint(
                    "hinge rest_length must be zero",
                ));
            }
            ConstraintKind::Hinge
        }
        "angular_limit" => ConstraintKind::AngularLimit {
            axis_a: json_vec3(field(value, "axis_a")?, "axis_a")?,
            axis_b: json_vec3(field(value, "axis_b")?, "axis_b")?,
            min_angle: json_f32(field(value, "min_angle")?, "min_angle")?,
            max_angle: json_f32(field(value, "max_angle")?, "max_angle")?,
        },
        "angular_motor" => ConstraintKind::AngularMotor {
            axis: json_vec3(field(value, "axis")?, "axis")?,
            target_angular_velocity: json_f32(
                field(value, "target_angular_velocity")?,
                "target_angular_velocity",
            )?,
            max_torque: json_f32(field(value, "max_torque")?, "max_torque")?,
        },
        _ => return Err(PhysicsError::InvalidField("constraint.kind")),
    };
    let raw_a = json_u64(field(value, "body_a")?, "body_a")?;
    let body_a = BodyHandle::from_raw(raw_a).ok_or(PhysicsError::InvalidField("body_a"))?;
    let body_b = match field(value, "body_b")? {
        json::Value::Null => None,
        other => {
            let raw = json_u64(other, "body_b")?;
            Some(BodyHandle::from_raw(raw).ok_or(PhysicsError::InvalidField("body_b"))?)
        }
    };
    let desc = ConstraintDesc {
        kind,
        body_a,
        body_b,
        anchor_a: json_vec3(field(value, "anchor_a")?, "anchor_a")?,
        anchor_b: json_vec3(field(value, "anchor_b")?, "anchor_b")?,
    };
    let constraint = validate_constraint_desc(&desc, bodies)?;
    Ok((handle, constraint))
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn config_no_gravity() -> WorldConfig {
        WorldConfig {
            gravity: [0.0, 0.0, 0.0],
            ..WorldConfig::default()
        }
    }

    fn ground_config() -> WorldConfig {
        WorldConfig {
            ground_y: Some(0.0),
            substeps: 4,
            solver_iterations: 12,
            ..WorldConfig::default()
        }
    }

    fn approx(actual: f32, expected: f32, tolerance: f32) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected}, got {actual} (tolerance {tolerance})"
        );
    }

    fn add_raw_constraint(
        world: &mut PhysicsWorld,
        body_a: BodyHandle,
        body_b: Option<BodyHandle>,
        kind: ConstraintKind,
    ) -> Result<ConstraintHandle, PhysicsError> {
        world.add_constraint(ConstraintDesc {
            kind,
            body_a,
            body_b,
            anchor_a: [0.0; 3],
            anchor_b: [0.0; 3],
        })
    }

    fn quat_about_z(angle: f32) -> Quat {
        [0.0, 0.0, (angle * 0.5).sin(), (angle * 0.5).cos()]
    }

    fn rewrite_constraint_json(
        json_text: &str,
        index: usize,
        field: Option<&str>,
        replacement: Option<json::Value>,
    ) -> String {
        let doc = json::parse(json_text).unwrap();
        let constraints = doc
            .get("constraints")
            .and_then(json::Value::as_array)
            .unwrap();
        let mut new_constraints = Vec::new();
        for (record_index, record) in constraints.iter().enumerate() {
            let mut rebuilt = json::Value::object();
            for (key, value) in record.as_object().unwrap() {
                if record_index == index && field == Some(key.as_str()) {
                    if let Some(rep) = &replacement {
                        rebuilt.insert(key.clone(), rep.clone()).unwrap();
                    }
                } else {
                    rebuilt.insert(key.clone(), value.clone()).unwrap();
                }
            }
            new_constraints.push(rebuilt);
        }
        let mut root = json::Value::object();
        for (key, value) in doc.as_object().unwrap() {
            if key == "constraints" {
                root.insert(key.clone(), json::Value::Array(new_constraints.clone()))
                    .unwrap();
            } else {
                root.insert(key.clone(), value.clone()).unwrap();
            }
        }
        json::to_string_pretty(&root).unwrap()
    }

    #[test]
    fn free_fall_matches_semi_implicit_euler() {
        let config = WorldConfig {
            gravity: [0.0, -10.0, 0.0],
            substeps: 1,
            ..WorldConfig::default()
        };
        let mut world = PhysicsWorld::new(config).unwrap();
        let body = world
            .add_body(BodyDesc::sphere(0.5, 2.0).with_position([0.0, 100.0, 0.0]))
            .unwrap();
        let dt = 1.0 / 60.0;
        let steps = 60;
        for _ in 0..steps {
            world.step(dt).unwrap();
        }
        let state = world.body(body).unwrap();
        let n = steps as f32;
        let expected_vy = -10.0 * n * dt;
        let expected_y = 100.0 - 10.0 * dt * dt * n * (n + 1.0) / 2.0;
        approx(state.linear_velocity()[1], expected_vy, 1.0e-3);
        approx(state.position()[1], expected_y, 5.0e-2);
        approx(state.position()[0], 0.0, 1.0e-6);
    }

    #[test]
    fn damping_reduces_velocity_deterministically() {
        let config = WorldConfig {
            gravity: [0.0, 0.0, 0.0],
            substeps: 1,
            ..WorldConfig::default()
        };
        let mut world = PhysicsWorld::new(config).unwrap();
        let mut desc = BodyDesc::sphere(0.5, 1.0);
        desc.linear_damping = 2.0;
        desc.angular_damping = 3.0;
        let body = world.add_body(desc).unwrap();
        world.set_linear_velocity(body, [10.0, 0.0, 0.0]).unwrap();
        world.set_angular_velocity(body, [0.0, 8.0, 0.0]).unwrap();
        let dt = 0.05;
        let steps = 20;
        for _ in 0..steps {
            world.step(dt).unwrap();
        }
        let factor = 1.0 / (1.0 + dt * 2.0);
        let expected_linear = 10.0 * factor.powi(steps);
        let angular_factor = 1.0 / (1.0 + dt * 3.0);
        let expected_angular = 8.0 * angular_factor.powi(steps);
        let state = world.body(body).unwrap();
        approx(state.linear_velocity()[0], expected_linear, 1.0e-3);
        approx(state.angular_velocity()[1], expected_angular, 1.0e-3);
        assert!(state.linear_velocity()[0] > 0.0);
        assert!(state.angular_velocity()[1] > 0.0);
    }

    #[test]
    fn impulse_at_point_produces_rotation_and_conserves_linear_momentum() {
        let mut world = PhysicsWorld::new(config_no_gravity()).unwrap();
        let body = world.add_body(BodyDesc::sphere(0.5, 2.0)).unwrap();
        world
            .apply_impulse(body, [0.0, 0.0, 4.0], [0.5, 0.0, 0.0])
            .unwrap();
        let state = world.body(body).unwrap();
        approx(state.linear_velocity()[2], 2.0, 1.0e-6);
        // r x J = (0.5, 0, 0) x (0, 0, 4) = (0, -2, 0); inertia = 0.4*2*0.25 = 0.2.
        approx(state.angular_velocity()[1], -10.0, 1.0e-4);

        let central = world.add_body(BodyDesc::sphere(0.5, 2.0)).unwrap();
        world
            .apply_central_impulse(central, [0.0, 0.0, 4.0])
            .unwrap();
        let central_state = world.body(central).unwrap();
        approx(central_state.angular_velocity()[1], 0.0, 1.0e-6);
        approx(central_state.linear_velocity()[2], 2.0, 1.0e-6);

        world
            .apply_angular_impulse(central, [0.0, 0.2, 0.0])
            .unwrap();
        let after = world.body(central).unwrap();
        approx(after.angular_velocity()[1], 1.0, 1.0e-4);
    }

    #[test]
    fn force_and_torque_accumulate_then_clear_after_step() {
        let mut world = PhysicsWorld::new(config_no_gravity()).unwrap();
        let body = world.add_body(BodyDesc::sphere(0.5, 2.0)).unwrap();
        world
            .apply_force(body, [0.0, 0.0, 4.0], [0.25, 0.0, 0.0])
            .unwrap();
        world.apply_torque(body, [0.0, 2.0, 0.0]).unwrap();
        let before = world.body(body).unwrap();
        assert_eq!(before.force(), [0.0, 0.0, 4.0]);
        // Lever torque is (0.25, 0, 0) x (0, 0, 4) = (0, -1, 0), net torque (0, 1, 0).
        assert_eq!(before.torque(), [0.0, 1.0, 0.0]);
        let dt = 0.5;
        world.step(dt).unwrap();
        let body_after = world.body(body).unwrap();
        approx(body_after.linear_velocity()[2], 1.0, 1.0e-5);
        assert!(body_after.angular_velocity()[1].abs() > 0.0);
        assert_eq!(body_after.force(), [0.0, 0.0, 0.0]);
        assert_eq!(body_after.torque(), [0.0, 0.0, 0.0]);
        let v_after_first = body_after.linear_velocity();
        let w_after_first = body_after.angular_velocity();
        world.step(dt).unwrap();
        let body_second = world.body(body).unwrap();
        assert_eq!(body_second.linear_velocity(), v_after_first);
        assert_eq!(body_second.angular_velocity(), w_after_first);
    }

    #[test]
    fn restitution_bounces_sphere_from_plane() {
        let config = WorldConfig {
            gravity: [0.0, 0.0, 0.0],
            ground_y: Some(0.0),
            substeps: 2,
            solver_iterations: 8,
            ..WorldConfig::default()
        };
        let mut world = PhysicsWorld::new(config).unwrap();
        let mut desc = BodyDesc::sphere(0.5, 1.0);
        desc.restitution = 0.5;
        desc.friction = 0.0;
        desc.position = [0.0, 0.51, 0.0];
        desc.linear_velocity = [0.0, -6.0, 0.0];
        let body = world.add_body(desc).unwrap();
        let mut minimum_y = f32::INFINITY;
        for _ in 0..16 {
            world.step(0.02).unwrap();
            minimum_y = minimum_y.min(world.body(body).unwrap().position()[1]);
        }
        assert!(minimum_y < 0.55);
        let state = world.body(body).unwrap();
        assert!(
            state.linear_velocity()[1] > 2.0,
            "expected upward rebound, got {}",
            state.linear_velocity()[1]
        );
        approx(state.linear_velocity()[1], 3.0, 0.6);
        assert!(state.position()[1] > 0.5);
    }

    #[test]
    fn inelastic_body_rests_on_plane_without_sinking() {
        let mut world = PhysicsWorld::new(ground_config()).unwrap();
        let mut sphere_desc = BodyDesc::sphere(0.5, 1.0);
        sphere_desc.restitution = 0.0;
        sphere_desc.position = [0.0, 0.5, 0.0];
        let sphere = world.add_body(sphere_desc).unwrap();
        let mut box_desc = BodyDesc::cuboid([0.5, 0.25, 0.75], 3.0);
        box_desc.restitution = 0.0;
        box_desc.position = [3.0, 0.75, 0.0];
        let box_body = world.add_body(box_desc).unwrap();
        for _ in 0..180 {
            world.step(1.0 / 60.0).unwrap();
        }
        let sphere_state = world.body(sphere).unwrap();
        approx(sphere_state.position()[1], 0.5, 0.02);
        assert!(sphere_state.linear_velocity()[1].abs() < 0.05);
        let box_state = world.body(box_body).unwrap();
        approx(box_state.position()[1], 0.25, 0.02);
        assert!(box_state.linear_velocity()[1].abs() < 0.05);
    }

    #[test]
    fn friction_slows_sliding_body_and_zero_friction_preserves_speed() {
        let make_world = |friction: f32| -> (PhysicsWorld, BodyHandle) {
            let mut world = PhysicsWorld::new(ground_config()).unwrap();
            let mut desc = BodyDesc::sphere(0.5, 1.0);
            desc.restitution = 0.0;
            desc.friction = friction;
            desc.position = [0.0, 0.5, 0.0];
            desc.linear_velocity = [4.0, 0.0, 0.0];
            let body = world.add_body(desc).unwrap();
            (world, body)
        };
        let (mut rough, rough_body) = make_world(0.6);
        let (mut smooth, smooth_body) = make_world(0.0);
        for _ in 0..90 {
            rough.step(1.0 / 60.0).unwrap();
            smooth.step(1.0 / 60.0).unwrap();
        }
        let rough_state = rough.body(rough_body).unwrap();
        let rough_vx = rough_state.linear_velocity()[0];
        let smooth_vx = smooth.body(smooth_body).unwrap().linear_velocity()[0];
        assert!(
            rough_vx < smooth_vx * 0.8,
            "friction should slow sliding: rough={rough_vx} smooth={smooth_vx}"
        );
        assert!(
            rough_state.angular_velocity()[2] < -0.5,
            "friction should spin the rolling sphere, got {:?}",
            rough_state.angular_velocity()
        );
        approx(smooth_vx, 4.0, 1.0e-3);
        approx(rough.body(rough_body).unwrap().position()[1], 0.5, 0.02);
    }

    #[test]
    fn distance_joint_holds_rest_length_under_gravity() {
        let mut world = PhysicsWorld::new(WorldConfig::default()).unwrap();
        let anchor = world
            .add_body(
                BodyDesc::sphere(0.2, 1.0)
                    .with_motion(BodyMotion::Static)
                    .with_position([0.0, 5.0, 0.0]),
            )
            .unwrap();
        let pendulum = world
            .add_body(BodyDesc::sphere(0.2, 1.0).with_position([1.5, 5.0, 0.0]))
            .unwrap();
        let joint = world
            .add_constraint(ConstraintDesc {
                kind: ConstraintKind::Distance { rest_length: 1.5 },
                body_a: anchor,
                body_b: Some(pendulum),
                anchor_a: [0.0; 3],
                anchor_b: [0.0; 3],
            })
            .unwrap();
        assert!(world.constraint(joint).is_some());
        for _ in 0..180 {
            world.step(1.0 / 60.0).unwrap();
        }
        let pa = world.body(anchor).unwrap().position();
        let pb = world.body(pendulum).unwrap().position();
        let distance = v_len(v_sub(pb, pa));
        approx(distance, 1.5, 0.08);
        assert!(pb[1] < 5.0, "pendulum should swing under gravity");
    }

    #[test]
    fn spring_distance_holds_rest_length_with_stiffness() {
        let mut world = PhysicsWorld::new(WorldConfig::default()).unwrap();
        let anchor = world
            .add_body(
                BodyDesc::sphere(0.2, 1.0)
                    .with_motion(BodyMotion::Static)
                    .with_position([0.0, 5.0, 0.0]),
            )
            .unwrap();
        let spring = world
            .add_body(BodyDesc::sphere(0.2, 1.0).with_position([1.5, 5.0, 0.0]))
            .unwrap();
        let joint = world
            .add_constraint(ConstraintDesc {
                kind: ConstraintKind::SpringDistance {
                    rest_length: 1.5,
                    stiffness: 100.0,
                    damping: 10.0,
                    max_force: 1_000.0,
                },
                body_a: anchor,
                body_b: Some(spring),
                anchor_a: [0.0; 3],
                anchor_b: [0.0; 3],
            })
            .unwrap();
        assert!(world.constraint(joint).is_some());
        for _ in 0..180 {
            world.step(1.0 / 60.0).unwrap();
        }
        let pa = world.body(anchor).unwrap().position();
        let pb = world.body(spring).unwrap().position();
        let distance = v_len(v_sub(pb, pa));
        approx(distance, 1.5, 0.1);
        assert!(pb[1] < 5.0, "pendulum should settle near rest_length");
    }

    #[test]
    fn spring_distance_no_stiffness_no_force() {
        let config = WorldConfig {
            gravity: [0.0, 0.0, 0.0],
            ..WorldConfig::default()
        };
        let mut world = PhysicsWorld::new(config).unwrap();
        let anchor = world
            .add_body(
                BodyDesc::sphere(0.2, 1.0)
                    .with_motion(BodyMotion::Static)
                    .with_position([0.0, 5.0, 0.0]),
            )
            .unwrap();
        let movable = world
            .add_body(BodyDesc::sphere(0.2, 1.0).with_position([1.5, 5.0, 0.0]))
            .unwrap();
        let joint = world
            .add_constraint(ConstraintDesc {
                kind: ConstraintKind::SpringDistance {
                    rest_length: 1.5,
                    stiffness: 0.0,
                    damping: 0.0,
                    max_force: 1_000.0,
                },
                body_a: anchor,
                body_b: Some(movable),
                anchor_a: [0.0; 3],
                anchor_b: [0.0; 3],
            })
            .unwrap();
        assert!(world.constraint(joint).is_some());
        for _ in 0..60 {
            world.step(1.0 / 60.0).unwrap();
        }
        let pa = world.body(anchor).unwrap().position();
        let pb = world.body(movable).unwrap().position();
        let distance = v_len(v_sub(pb, pa));
        // With zero stiffness and damping, the spring applies no force.
        approx(distance, 1.5, 1.0e-4);
    }

    #[test]
    fn spring_distance_with_damping_wo_no_oscillate() {
        let mut world = PhysicsWorld::new(WorldConfig::default()).unwrap();
        let anchor = world
            .add_body(
                BodyDesc::sphere(0.2, 1.0)
                    .with_motion(BodyMotion::Static)
                    .with_position([0.0, 5.0, 0.0]),
            )
            .unwrap();
        let movable = world
            .add_body(BodyDesc::sphere(0.2, 1.0).with_position([1.5, 5.0, 0.0]))
            .unwrap();
        let joint = world
            .add_constraint(ConstraintDesc {
                kind: ConstraintKind::SpringDistance {
                    rest_length: 1.5,
                    stiffness: 100.0,
                    damping: 1000.0,
                    max_force: 1_000.0,
                },
                body_a: anchor,
                body_b: Some(movable),
                anchor_a: [0.0; 3],
                anchor_b: [0.0; 3],
            })
            .unwrap();
        assert!(world.constraint(joint).is_some());
        for _ in 0..180 {
            world.step(1.0 / 60.0).unwrap();
        }
        let pa = world.body(anchor).unwrap().position();
        let pb = world.body(movable).unwrap().position();
        let distance = v_len(v_sub(pb, pa));
        // With high damping, the spring should settle close to rest_length
        approx(distance, 1.5, 0.1);
    }

    #[test]
    fn spring_distance_max_force_clamp() {
        let mut world = PhysicsWorld::new(WorldConfig::default()).unwrap();
        let anchor = world
            .add_body(
                BodyDesc::sphere(0.2, 1.0)
                    .with_motion(BodyMotion::Static)
                    .with_position([0.0, 5.0, 0.0]),
            )
            .unwrap();
        let movable = world
            .add_body(BodyDesc::sphere(0.2, 1.0).with_position([3.0, 5.0, 0.0]))
            .unwrap();
        let joint = world
            .add_constraint(ConstraintDesc {
                kind: ConstraintKind::SpringDistance {
                    rest_length: 1.5,
                    stiffness: 1_000_000.0,
                    damping: 0.0,
                    max_force: 10.0,
                },
                body_a: anchor,
                body_b: Some(movable),
                anchor_a: [0.0; 3],
                anchor_b: [0.0; 3],
            })
            .unwrap();
        assert!(world.constraint(joint).is_some());
        for _ in 0..60 {
            world.step(1.0 / 60.0).unwrap();
        }
        let pa = world.body(anchor).unwrap().position();
        let pb = world.body(movable).unwrap().position();
        let distance = v_len(v_sub(pb, pa));
        // max_force should prevent excessive acceleration; distance may deviate significantly
        assert!(distance.is_finite());
    }

    #[test]
    fn spring_distance_world_anchor() {
        let mut world = PhysicsWorld::new(WorldConfig::default()).unwrap();
        let movable = world
            .add_body(BodyDesc::sphere(0.2, 1.0).with_position([1.5, 5.0, 0.0]))
            .unwrap();
        let joint = world
            .add_constraint(ConstraintDesc {
                kind: ConstraintKind::SpringDistance {
                    rest_length: 1.5,
                    stiffness: 100.0,
                    damping: 10.0,
                    max_force: 1_000.0,
                },
                body_a: movable,
                body_b: None,
                anchor_a: [0.0; 3],
                anchor_b: [0.0, 5.0, 0.0],
            })
            .unwrap();
        assert!(world.constraint(joint).is_some());
        for _ in 0..180 {
            world.step(1.0 / 60.0).unwrap();
        }
        let pb = world.body(movable).unwrap().position();
        let distance = v_len(v_sub(pb, [0.0, 5.0, 0.0]));
        approx(distance, 1.5, 0.1);
    }

    #[test]
    fn spring_distance_json_round_trip() {
        let mut world = PhysicsWorld::new(WorldConfig::default()).unwrap();
        let anchor = world
            .add_body(
                BodyDesc::sphere(0.2, 1.0)
                    .with_motion(BodyMotion::Static)
                    .with_position([0.0, 5.0, 0.0]),
            )
            .unwrap();
        let movable = world
            .add_body(BodyDesc::sphere(0.2, 1.0).with_position([1.5, 5.0, 0.0]))
            .unwrap();
        let _joint = world
            .add_constraint(ConstraintDesc {
                kind: ConstraintKind::SpringDistance {
                    rest_length: 1.5,
                    stiffness: 50.0,
                    damping: 5.0,
                    max_force: 500.0,
                },
                body_a: anchor,
                body_b: Some(movable),
                anchor_a: [0.1, 0.0, 0.0],
                anchor_b: [-0.2, 0.3, 0.0],
            })
            .unwrap();
        let json_text = world.to_json().unwrap();
        let restored = PhysicsWorld::from_json(&json_text).unwrap();
        assert_eq!(restored, world);
        assert_eq!(restored.to_json().unwrap(), json_text);
    }

    #[test]
    fn spring_distance_json_rejects_unknown_fields() {
        let mut world = PhysicsWorld::new(WorldConfig::default()).unwrap();
        let anchor = world
            .add_body(
                BodyDesc::sphere(0.2, 1.0)
                    .with_motion(BodyMotion::Static)
                    .with_position([0.0, 5.0, 0.0]),
            )
            .unwrap();
        world
            .add_constraint(ConstraintDesc {
                kind: ConstraintKind::SpringDistance {
                    rest_length: 1.5,
                    stiffness: 10.0,
                    damping: 0.5,
                    max_force: 100.0,
                },
                body_a: anchor,
                body_b: None,
                anchor_a: [0.0; 3],
                anchor_b: [0.0, 1.0, 0.0],
            })
            .unwrap();
        let json_text = world.to_json().unwrap();
        let bad = json_text.replacen("\"max_force\":", "\"unknown_field\":true,\"max_force\":", 1);
        assert_ne!(bad, json_text, "test setup must inject unknown field");
        let result = PhysicsWorld::from_json(&bad);
        assert!(matches!(
            result.unwrap_err(),
            PhysicsError::UnknownField(name) if name == "unknown_field"
        ));
    }

    #[test]
    fn spring_distance_json_rejects_missing_fields() {
        let mut world = PhysicsWorld::new(WorldConfig::default()).unwrap();
        let anchor = world
            .add_body(
                BodyDesc::sphere(0.2, 1.0)
                    .with_motion(BodyMotion::Static)
                    .with_position([0.0, 5.0, 0.0]),
            )
            .unwrap();
        world
            .add_constraint(ConstraintDesc {
                kind: ConstraintKind::SpringDistance {
                    rest_length: 1.5,
                    stiffness: 10.0,
                    damping: 0.5,
                    max_force: 100.0,
                },
                body_a: anchor,
                body_b: None,
                anchor_a: [0.0; 3],
                anchor_b: [0.0, 1.0, 0.0],
            })
            .unwrap();
        let json_text = world.to_json().unwrap();
        let mut bad = json_text.clone();
        for needle in [
            "\"rest_length\": 1.5,\n",
            "\"rest_length\":1.5,\n",
            "\"rest_length\": 1.5,",
            "\"rest_length\":1.5,",
        ] {
            if bad.contains(needle) {
                bad = bad.replacen(needle, "", 1);
                break;
            }
        }
        assert_ne!(bad, json_text, "test setup must remove rest_length");
        let result = PhysicsWorld::from_json(&bad);
        assert!(matches!(
            result.unwrap_err(),
            PhysicsError::MissingField(name) if name == "rest_length"
        ));
    }

    #[test]
    fn spring_distance_invalid_rest_length_negative() {
        let mut world = PhysicsWorld::new(WorldConfig::default()).unwrap();
        let anchor = world
            .add_body(
                BodyDesc::sphere(0.2, 1.0)
                    .with_motion(BodyMotion::Static)
                    .with_position([0.0, 5.0, 0.0]),
            )
            .unwrap();
        let movable = world
            .add_body(BodyDesc::sphere(0.2, 1.0).with_position([1.5, 5.0, 0.0]))
            .unwrap();
        let result = world.add_constraint(ConstraintDesc {
            kind: ConstraintKind::SpringDistance {
                rest_length: -1.0,
                stiffness: 100.0,
                damping: 10.0,
                max_force: 1_000.0,
            },
            body_a: anchor,
            body_b: Some(movable),
            anchor_a: [0.0; 3],
            anchor_b: [0.0; 3],
        });
        assert!(result.is_err());
    }

    #[test]
    fn spring_distance_infinite_or_nan_fields() {
        let mut world = PhysicsWorld::new(WorldConfig::default()).unwrap();
        let anchor = world
            .add_body(
                BodyDesc::sphere(0.2, 1.0)
                    .with_motion(BodyMotion::Static)
                    .with_position([0.0, 5.0, 0.0]),
            )
            .unwrap();
        let movable = world
            .add_body(BodyDesc::sphere(0.2, 1.0).with_position([1.5, 5.0, 0.0]))
            .unwrap();
        // negative stiffness
        let result = world.add_constraint(ConstraintDesc {
            kind: ConstraintKind::SpringDistance {
                rest_length: 1.5,
                stiffness: -1.0,
                damping: 10.0,
                max_force: 1_000.0,
            },
            body_a: anchor,
            body_b: Some(movable),
            anchor_a: [0.0; 3],
            anchor_b: [0.0; 3],
        });
        assert!(matches!(
            result.unwrap_err(),
            PhysicsError::OutOfRange {
                field: "stiffness",
                ..
            }
        ));
        // NaN rest_length
        let mut world2 = PhysicsWorld::new(WorldConfig::default()).unwrap();
        let anchor2 = world2
            .add_body(
                BodyDesc::sphere(0.2, 1.0)
                    .with_motion(BodyMotion::Static)
                    .with_position([0.0, 5.0, 0.0]),
            )
            .unwrap();
        let movable2 = world2
            .add_body(BodyDesc::sphere(0.2, 1.0).with_position([1.5, 5.0, 0.0]))
            .unwrap();
        let result2 = world2.add_constraint(ConstraintDesc {
            kind: ConstraintKind::SpringDistance {
                rest_length: f32::NAN,
                stiffness: 100.0,
                damping: 10.0,
                max_force: 1_000.0,
            },
            body_a: anchor2,
            body_b: Some(movable2),
            anchor_a: [0.0; 3],
            anchor_b: [0.0; 3],
        });
        assert!(matches!(
            result2.unwrap_err(),
            PhysicsError::NonFinite("rest_length")
        ));
    }

    #[test]
    fn hinge_joint_pins_body_to_world_and_second_body() {
        let mut world = PhysicsWorld::new(WorldConfig::default()).unwrap();
        let body = world
            .add_body(BodyDesc::sphere(0.2, 1.0).with_position([1.0, 3.0, 0.0]))
            .unwrap();
        let world_anchor = [0.0, 3.0, 0.0];
        world
            .add_constraint(ConstraintDesc {
                kind: ConstraintKind::Hinge,
                body_a: body,
                body_b: None,
                anchor_a: [0.0; 3],
                anchor_b: world_anchor,
            })
            .unwrap();
        for _ in 0..120 {
            world.step(1.0 / 60.0).unwrap();
        }
        let position = world.body(body).unwrap().position();
        let error = v_len(v_sub(position, world_anchor));
        assert!(error < 0.08, "hinge drifted by {error}");

        let second = world
            .add_body(BodyDesc::sphere(0.2, 1.0).with_position([0.0, 0.0, 0.0]))
            .unwrap();
        let third = world
            .add_body(BodyDesc::sphere(0.2, 1.0).with_position([1.0, 0.0, 0.0]))
            .unwrap();
        world
            .add_constraint(ConstraintDesc {
                kind: ConstraintKind::Hinge,
                body_a: second,
                body_b: Some(third),
                anchor_a: [0.5, 0.0, 0.0],
                anchor_b: [-0.5, 0.0, 0.0],
            })
            .unwrap();
        for _ in 0..120 {
            world.step(1.0 / 60.0).unwrap();
        }
        let p2 = world.body(second).unwrap();
        let p3 = world.body(third).unwrap();
        let anchor_a = v_add(p2.position(), q_rotate(p2.orientation(), [0.5, 0.0, 0.0]));
        let anchor_b = v_add(p3.position(), q_rotate(p3.orientation(), [-0.5, 0.0, 0.0]));
        assert!(
            v_len(v_sub(anchor_a, anchor_b)) < 0.08,
            "two-body hinge anchors diverged"
        );
    }

    #[test]
    fn sphere_sphere_and_sphere_box_contacts_separate_bodies() {
        let mut world = PhysicsWorld::new(config_no_gravity()).unwrap();
        let a = world
            .add_body(BodyDesc::sphere(0.5, 1.0).with_position([0.0, 0.0, 0.0]))
            .unwrap();
        let b = world
            .add_body(BodyDesc::sphere(0.5, 1.0).with_position([0.75, 0.0, 0.0]))
            .unwrap();
        world.step(1.0 / 60.0).unwrap();
        let va = world.body(a).unwrap().linear_velocity();
        let vb = world.body(b).unwrap().linear_velocity();
        assert!(va[0] < 0.0);
        assert!(vb[0] > 0.0);
        approx(va[0], -vb[0], 1.0e-3);

        let mut world = PhysicsWorld::new(WorldConfig {
            gravity: [0.0, -9.81, 0.0],
            substeps: 4,
            solver_iterations: 12,
            ..WorldConfig::default()
        })
        .unwrap();
        let ground_box = world
            .add_body(
                BodyDesc::cuboid([2.0, 0.5, 2.0], 10.0)
                    .with_motion(BodyMotion::Static)
                    .with_position([0.0, 0.0, 0.0]),
            )
            .unwrap();
        let mut ball_desc = BodyDesc::sphere(0.25, 1.0);
        ball_desc.restitution = 0.0;
        ball_desc.position = [0.0, 1.0, 0.0];
        let ball = world.add_body(ball_desc).unwrap();
        for _ in 0..180 {
            world.step(1.0 / 60.0).unwrap();
        }
        let ball_y = world.body(ball).unwrap().position()[1];
        approx(ball_y, 0.75, 0.03);
        assert!(world.body(ground_box).unwrap().position()[1].abs() < 1.0e-6);
    }

    #[test]
    fn box_rests_on_rotated_support_and_box_box_aabb_contact_works() {
        let mut world = PhysicsWorld::new(WorldConfig {
            gravity: [0.0, -9.81, 0.0],
            ground_y: Some(0.0),
            substeps: 4,
            solver_iterations: 10,
            ..WorldConfig::default()
        })
        .unwrap();
        let mut desc = BodyDesc::cuboid([0.5, 0.5, 0.5], 1.0);
        desc.restitution = 0.0;
        desc.position = [0.0, 1.0, 0.0];
        // 45 degrees around Z: vertical half extent = 0.5*sqrt(2) ~= 0.7071.
        let angle = std::f32::consts::FRAC_PI_4;
        desc.orientation = [0.0, 0.0, (angle * 0.5).sin(), (angle * 0.5).cos()];
        let body = world.add_body(desc).unwrap();
        for _ in 0..180 {
            world.step(1.0 / 60.0).unwrap();
        }
        let expected_y = 0.5 * 2.0_f32.sqrt();
        approx(world.body(body).unwrap().position()[1], expected_y, 0.03);

        let mut world = PhysicsWorld::new(WorldConfig {
            gravity: [0.0, -9.81, 0.0],
            ground_y: Some(0.0),
            substeps: 4,
            solver_iterations: 12,
            ..WorldConfig::default()
        })
        .unwrap();
        let mut lower = BodyDesc::cuboid([1.0, 0.5, 1.0], 5.0);
        lower.motion = BodyMotion::Static;
        lower.position = [0.0, 0.5, 0.0];
        world.add_body(lower).unwrap();
        let mut upper = BodyDesc::cuboid([0.5, 0.5, 0.5], 1.0);
        upper.restitution = 0.0;
        upper.position = [0.0, 2.0, 0.0];
        let upper_handle = world.add_body(upper).unwrap();
        for _ in 0..180 {
            world.step(1.0 / 60.0).unwrap();
        }
        approx(world.body(upper_handle).unwrap().position()[1], 1.5, 0.04);
    }

    #[test]
    fn static_and_kinematic_bodies_ignore_forces_and_gravity() {
        let mut world = PhysicsWorld::new(WorldConfig::default()).unwrap();
        let static_body = world
            .add_body(
                BodyDesc::sphere(0.5, 1.0)
                    .with_motion(BodyMotion::Static)
                    .with_position([0.0, 0.0, 0.0]),
            )
            .unwrap();
        let kinematic = world
            .add_body(
                BodyDesc::sphere(0.5, 1.0)
                    .with_motion(BodyMotion::Kinematic)
                    .with_position([0.0, 0.0, 0.0]),
            )
            .unwrap();
        world
            .set_linear_velocity(kinematic, [2.0, 0.0, 0.0])
            .unwrap();
        let _ = world.apply_central_impulse(static_body, [10.0, 0.0, 0.0]);
        let _ = world.apply_central_impulse(kinematic, [10.0, 0.0, 0.0]);
        let _ = world.apply_central_force(kinematic, [0.0, 100.0, 0.0]);
        for _ in 0..60 {
            world.step(1.0 / 60.0).unwrap();
        }
        let s = world.body(static_body).unwrap();
        assert_eq!(s.position(), [0.0, 0.0, 0.0]);
        assert_eq!(s.linear_velocity(), [0.0, 0.0, 0.0]);
        let k = world.body(kinematic).unwrap();
        approx(k.position()[0], 2.0, 1.0e-3);
        assert_eq!(k.position()[1], 0.0);
        approx(k.linear_velocity()[0], 2.0, 1.0e-4);
    }

    #[test]
    fn removal_cascades_constraints_and_handles_are_not_reused() {
        let mut world = PhysicsWorld::new(config_no_gravity()).unwrap();
        let a = world.add_body(BodyDesc::sphere(0.5, 1.0)).unwrap();
        let b = world.add_body(BodyDesc::sphere(0.5, 1.0)).unwrap();
        let joint = world
            .add_constraint(ConstraintDesc {
                kind: ConstraintKind::Distance { rest_length: 1.0 },
                body_a: a,
                body_b: Some(b),
                anchor_a: [0.0; 3],
                anchor_b: [0.0; 3],
            })
            .unwrap();
        assert_eq!(world.constraint_count(), 1);
        world.remove_body(b).unwrap();
        assert!(world.constraint(joint).is_none());
        assert_eq!(
            world.remove_body(b).unwrap_err(),
            PhysicsError::UnknownBody(b)
        );
        assert_eq!(
            world.remove_constraint(joint).unwrap_err(),
            PhysicsError::UnknownConstraint(joint)
        );
        let c = world.add_body(BodyDesc::sphere(0.5, 1.0)).unwrap();
        assert_eq!(c.get(), 3);
        assert_eq!(a.get(), 1);
    }

    #[test]
    fn rejects_invalid_inputs_without_mutation() {
        let mut world = PhysicsWorld::new(WorldConfig::default()).unwrap();
        let good = world.add_body(BodyDesc::sphere(0.5, 1.0)).unwrap();
        let snapshot = world.clone();

        let mut nan_pos = BodyDesc::sphere(0.5, 1.0);
        nan_pos.position = [f32::NAN, 0.0, 0.0];
        assert_eq!(
            world.add_body(nan_pos).unwrap_err(),
            PhysicsError::NonFinite("position")
        );
        let mut inf_vel = BodyDesc::sphere(0.5, 1.0);
        inf_vel.linear_velocity = [0.0, f32::INFINITY, 0.0];
        assert_eq!(
            world.add_body(inf_vel).unwrap_err(),
            PhysicsError::NonFinite("linear_velocity")
        );
        assert_eq!(
            world.add_body(BodyDesc::sphere(0.5, 0.0)).unwrap_err(),
            PhysicsError::InvalidMass(0.0)
        );
        assert_eq!(
            world.add_body(BodyDesc::sphere(0.5, -2.0)).unwrap_err(),
            PhysicsError::InvalidMass(-2.0)
        );
        assert!(world.add_body(BodyDesc::sphere(0.0, 1.0)).is_err());
        assert!(world.add_body(BodyDesc::sphere(f32::NAN, 1.0)).is_err());
        assert!(world
            .add_body(BodyDesc::cuboid([0.5, -1.0, 0.5], 1.0))
            .is_err());
        let mut bad_quat = BodyDesc::sphere(0.5, 1.0);
        bad_quat.orientation = [0.0, 0.0, 0.0, 0.0];
        assert_eq!(
            world.add_body(bad_quat).unwrap_err(),
            PhysicsError::DegenerateOrientation
        );
        let mut bad_rest = BodyDesc::sphere(0.5, 1.0);
        bad_rest.restitution = 1.5;
        assert!(matches!(
            world.add_body(bad_rest).unwrap_err(),
            PhysicsError::OutOfRange {
                field: "restitution",
                ..
            }
        ));
        let mut bad_friction = BodyDesc::sphere(0.5, 1.0);
        bad_friction.friction = -1.0;
        assert!(matches!(
            world.add_body(bad_friction).unwrap_err(),
            PhysicsError::OutOfRange {
                field: "friction",
                ..
            }
        ));
        let mut bad_damping = BodyDesc::sphere(0.5, 1.0);
        bad_damping.linear_damping = f32::NAN;
        assert_eq!(
            world.add_body(bad_damping).unwrap_err(),
            PhysicsError::NonFinite("linear_damping")
        );

        // Failed mutations leave the world untouched.
        assert_eq!(world, snapshot);

        assert_eq!(world.step(0.0).unwrap_err(), PhysicsError::InvalidStep(0.0));
        assert!(matches!(
            world.step(-0.1).unwrap_err(),
            PhysicsError::InvalidStep(_)
        ));
        assert!(matches!(
            world.step(f32::NAN).unwrap_err(),
            PhysicsError::NonFinite("dt")
        ));
        assert!(matches!(
            world.step(5.0).unwrap_err(),
            PhysicsError::InvalidStep(_)
        ));
        assert_eq!(world, snapshot);

        assert_eq!(
            world
                .apply_central_impulse(BodyHandle::from_raw(999).unwrap(), [1.0, 0.0, 0.0])
                .unwrap_err(),
            PhysicsError::UnknownBody(BodyHandle::from_raw(999).unwrap())
        );
        assert!(matches!(
            world
                .apply_central_impulse(good, [f32::NAN, 0.0, 0.0])
                .unwrap_err(),
            PhysicsError::NonFinite("impulse")
        ));
        assert!(matches!(
            world
                .apply_central_impulse(good, [MAX_IMPULSE * 2.0, 0.0, 0.0])
                .unwrap_err(),
            PhysicsError::MagnitudeLimit { .. }
        ));
        assert!(matches!(
            world
                .apply_force(good, [0.0, 0.0, 0.0], [f32::INFINITY, 0.0, 0.0])
                .unwrap_err(),
            PhysicsError::NonFinite("world_point")
        ));
        assert_eq!(world, snapshot);
    }

    #[test]
    fn rejects_invalid_config_and_limits() {
        let base = WorldConfig::default();
        let mut bad_gravity = base.clone();
        bad_gravity.gravity = [0.0, f32::NAN, 0.0];
        assert_eq!(
            PhysicsWorld::new(bad_gravity).unwrap_err(),
            PhysicsError::NonFinite("gravity")
        );
        let mut bad_substeps = base.clone();
        bad_substeps.substeps = 0;
        assert_eq!(
            PhysicsWorld::new(bad_substeps).unwrap_err(),
            PhysicsError::InvalidSubsteps(0)
        );
        let mut too_many_substeps = base.clone();
        too_many_substeps.substeps = MAX_SUBSTEPS + 1;
        assert_eq!(
            PhysicsWorld::new(too_many_substeps).unwrap_err(),
            PhysicsError::InvalidSubsteps(MAX_SUBSTEPS + 1)
        );
        let mut bad_iterations = base.clone();
        bad_iterations.solver_iterations = 0;
        assert_eq!(
            PhysicsWorld::new(bad_iterations).unwrap_err(),
            PhysicsError::InvalidIterations(0)
        );
        let mut too_many_iterations = base.clone();
        too_many_iterations.solver_iterations = MAX_SOLVER_ITERATIONS + 1;
        assert_eq!(
            PhysicsWorld::new(too_many_iterations).unwrap_err(),
            PhysicsError::InvalidIterations(MAX_SOLVER_ITERATIONS + 1)
        );
        let mut bad_dt = base.clone();
        bad_dt.fixed_dt = 0.0;
        assert_eq!(
            PhysicsWorld::new(bad_dt).unwrap_err(),
            PhysicsError::InvalidStep(0.0)
        );
        let mut bad_slop = base.clone();
        bad_slop.contact_slop = -0.1;
        assert!(matches!(
            PhysicsWorld::new(bad_slop).unwrap_err(),
            PhysicsError::OutOfRange {
                field: "contact_slop",
                ..
            }
        ));
        let mut bad_threshold = base.clone();
        bad_threshold.restitution_threshold = f32::INFINITY;
        assert_eq!(
            PhysicsWorld::new(bad_threshold).unwrap_err(),
            PhysicsError::NonFinite("restitution_threshold")
        );
        let mut bad_ground = base;
        bad_ground.ground_y = Some(f32::NAN);
        assert_eq!(
            PhysicsWorld::new(bad_ground).unwrap_err(),
            PhysicsError::NonFinite("ground_y")
        );
    }

    #[test]
    fn enforces_body_and_constraint_limits() {
        let mut world = PhysicsWorld::new(config_no_gravity()).unwrap();
        for _ in 0..MAX_BODIES {
            world.add_body(BodyDesc::sphere(0.5, 1.0)).unwrap();
        }
        assert_eq!(
            world.add_body(BodyDesc::sphere(0.5, 1.0)).unwrap_err(),
            PhysicsError::BodyLimit { limit: MAX_BODIES }
        );
        assert_eq!(world.body_count(), MAX_BODIES);

        let mut joint_world = PhysicsWorld::new(config_no_gravity()).unwrap();
        let a = joint_world.add_body(BodyDesc::sphere(0.5, 1.0)).unwrap();
        let b = joint_world.add_body(BodyDesc::sphere(0.5, 1.0)).unwrap();
        assert_eq!(
            joint_world
                .add_constraint(ConstraintDesc {
                    kind: ConstraintKind::Hinge,
                    body_a: a,
                    body_b: Some(a),
                    anchor_a: [0.0; 3],
                    anchor_b: [0.0; 3],
                })
                .unwrap_err(),
            PhysicsError::InvalidConstraint("constraint references the same body twice")
        );
        assert!(matches!(
            joint_world
                .add_constraint(ConstraintDesc {
                    kind: ConstraintKind::Distance {
                        rest_length: f32::NAN
                    },
                    body_a: a,
                    body_b: Some(b),
                    anchor_a: [0.0; 3],
                    anchor_b: [0.0; 3],
                })
                .unwrap_err(),
            PhysicsError::NonFinite("rest_length")
        ));
        assert_eq!(
            joint_world
                .add_constraint(ConstraintDesc {
                    kind: ConstraintKind::Hinge,
                    body_a: a,
                    body_b: Some(BodyHandle::from_raw(99).unwrap()),
                    anchor_a: [0.0; 3],
                    anchor_b: [0.0; 3],
                })
                .unwrap_err(),
            PhysicsError::UnknownBody(BodyHandle::from_raw(99).unwrap())
        );
        for _ in 0..MAX_CONSTRAINTS {
            joint_world
                .add_constraint(ConstraintDesc {
                    kind: ConstraintKind::Distance { rest_length: 1.0 },
                    body_a: a,
                    body_b: Some(b),
                    anchor_a: [0.0; 3],
                    anchor_b: [0.0; 3],
                })
                .unwrap();
        }
        assert_eq!(
            joint_world
                .add_constraint(ConstraintDesc {
                    kind: ConstraintKind::Hinge,
                    body_a: a,
                    body_b: Some(b),
                    anchor_a: [0.0; 3],
                    anchor_b: [0.0; 3],
                })
                .unwrap_err(),
            PhysicsError::ConstraintLimit {
                limit: MAX_CONSTRAINTS
            }
        );
    }

    #[test]
    fn contact_limit_is_transactional() {
        // 140 overlapping spheres produce 140*139/2 = 9730 > MAX_CONTACTS pairs.
        let mut world = PhysicsWorld::new(config_no_gravity()).unwrap();
        for index in 0..140 {
            let mut desc = BodyDesc::sphere(1.0, 1.0);
            desc.position = [index as f32 * 0.01, 0.0, 0.0];
            world.add_body(desc).unwrap();
        }
        let snapshot = world.clone();
        let error = world.step(1.0 / 60.0).unwrap_err();
        assert_eq!(
            error,
            PhysicsError::ContactLimit {
                limit: MAX_CONTACTS
            }
        );
        assert_eq!(world, snapshot);
    }

    #[test]
    fn empty_world_steps_and_round_trips() {
        let mut world = PhysicsWorld::new(WorldConfig::default()).unwrap();
        let report = world.step(1.0 / 60.0).unwrap();
        assert_eq!(report.contacts, 0);
        assert_eq!(report.substeps, 1);
        assert_eq!(report.constraints, 0);
        let json = world.to_json().unwrap();
        let restored = PhysicsWorld::from_json(&json).unwrap();
        assert_eq!(restored, world);
        assert_eq!(restored.to_json().unwrap(), json);
    }

    #[test]
    fn json_round_trip_preserves_bodies_constraints_and_config() {
        let config = WorldConfig {
            gravity: [0.0, -9.81, 0.0],
            fixed_dt: 1.0 / 120.0,
            substeps: 3,
            solver_iterations: 10,
            ground_y: Some(-0.5),
            contact_slop: 0.01,
            restitution_threshold: 0.75,
        };
        let mut world = PhysicsWorld::new(config).unwrap();
        let mut sphere = BodyDesc::sphere(0.35, 2.5);
        sphere.position = [1.0, 4.0, -2.0];
        sphere.orientation = [0.1, 0.2, 0.3, 0.927];
        sphere.linear_velocity = [0.5, -1.0, 0.25];
        sphere.angular_velocity = [0.0, 1.5, -0.5];
        sphere.restitution = 0.7;
        sphere.friction = 0.4;
        sphere.linear_damping = 0.05;
        sphere.angular_damping = 0.1;
        let sphere_handle = world.add_body(sphere).unwrap();
        let mut box_desc = BodyDesc::cuboid([0.25, 0.5, 0.75], 3.0);
        box_desc.position = [-1.0, 2.0, 0.5];
        box_desc.motion = BodyMotion::Kinematic;
        let box_handle = world.add_body(box_desc).unwrap();
        let static_handle = world
            .add_body(
                BodyDesc::cuboid([5.0, 0.25, 5.0], 0.0)
                    .with_motion(BodyMotion::Static)
                    .with_position([0.0, -0.25, 0.0]),
            )
            .unwrap();
        world
            .add_constraint(ConstraintDesc {
                kind: ConstraintKind::Distance { rest_length: 2.0 },
                body_a: sphere_handle,
                body_b: Some(box_handle),
                anchor_a: [0.1, 0.0, 0.0],
                anchor_b: [-0.2, 0.3, 0.0],
            })
            .unwrap();
        world
            .add_constraint(ConstraintDesc {
                kind: ConstraintKind::Hinge,
                body_a: static_handle,
                body_b: None,
                anchor_a: [0.0, 0.5, 0.0],
                anchor_b: [0.0, 1.5, 0.0],
            })
            .unwrap();
        let json_text = world.to_json().unwrap();
        let restored = PhysicsWorld::from_json(&json_text).unwrap();
        assert_eq!(restored, world);
        assert_eq!(restored.to_json().unwrap(), json_text);
        assert_eq!(restored.body_count(), 3);
        assert_eq!(restored.constraint_count(), 2);
        // Handles keep advancing after restore.
        let mut restored = restored;
        let new_handle = restored.add_body(BodyDesc::sphere(0.1, 1.0)).unwrap();
        assert_eq!(new_handle.get(), 4);
    }

    #[test]
    fn json_rejects_malformed_and_inconsistent_documents() {
        let mut world = PhysicsWorld::new(WorldConfig::default()).unwrap();
        world.add_body(BodyDesc::sphere(0.5, 1.0)).unwrap();
        let json_text = world.to_json().unwrap();

        assert_eq!(
            PhysicsWorld::from_json("{").unwrap_err(),
            PhysicsError::Serialization(json::parse("{").unwrap_err().to_string())
        );
        let wrong_version = json_text.replace("\"version\": 1", "\"version\": 2");
        assert_eq!(
            PhysicsWorld::from_json(&wrong_version).unwrap_err(),
            PhysicsError::UnsupportedSchema(2)
        );
        let unknown_field =
            json_text.replace("\"version\": 1,\n", "\"version\": 1,\n    \"extra\": 1,\n");
        assert!(matches!(
            PhysicsWorld::from_json(&unknown_field).unwrap_err(),
            PhysicsError::UnknownField(name) if name == "extra"
        ));
        let missing = json_text.replace("\"constraints\": []", "\"unused\": []");
        assert!(PhysicsWorld::from_json(&missing).is_err());
        let duplicate_body = {
            let doc = json::parse(&json_text).unwrap();
            let body = doc.get("bodies").and_then(json::Value::as_array).unwrap()[0].clone();
            // Rebuild document with duplicated body record.
            let mut rebuilt = json::Value::object();
            for (key, value) in doc.as_object().unwrap() {
                if key == "bodies" {
                    rebuilt
                        .insert(
                            key.clone(),
                            json::Value::Array(vec![body.clone(), body.clone()]),
                        )
                        .unwrap();
                } else {
                    rebuilt.insert(key.clone(), value.clone()).unwrap();
                }
            }
            json::to_string(&rebuilt).unwrap()
        };
        assert_eq!(
            PhysicsWorld::from_json(&duplicate_body).unwrap_err(),
            PhysicsError::DuplicateId("body", 1)
        );
        let bad_mass = json_text.replace("\"mass\": 1", "\"mass\": 0");
        assert_eq!(
            PhysicsWorld::from_json(&bad_mass).unwrap_err(),
            PhysicsError::InvalidMass(0.0)
        );
        let bad_orientation = {
            let doc = json::parse(&json_text).unwrap();
            let mut rebuilt = json::Value::object();
            for (key, value) in doc.as_object().unwrap() {
                if key == "bodies" {
                    let mut bodies = value.as_array().unwrap().to_vec();
                    let mut record = json::Value::object();
                    let body = bodies[0].as_object().unwrap();
                    for (body_key, body_value) in body {
                        if body_key == "orientation" {
                            record
                                .insert(body_key.clone(), json::parse("[0, 0, 0, 0]").unwrap())
                                .unwrap();
                        } else {
                            record.insert(body_key.clone(), body_value.clone()).unwrap();
                        }
                    }
                    bodies[0] = record;
                    rebuilt
                        .insert(key.clone(), json::Value::Array(bodies))
                        .unwrap();
                } else {
                    rebuilt.insert(key.clone(), value.clone()).unwrap();
                }
            }
            json::to_string(&rebuilt).unwrap()
        };
        assert_eq!(
            PhysicsWorld::from_json(&bad_orientation).unwrap_err(),
            PhysicsError::DegenerateOrientation
        );
        let bad_next_id = json_text.replace("\"next_body_id\": 2", "\"next_body_id\": 1");
        assert_eq!(
            PhysicsWorld::from_json(&bad_next_id).unwrap_err(),
            PhysicsError::InvalidField("next_body_id")
        );
        let bad_shape = json_text.replace("\"type\": \"sphere\"", "\"type\": \"cone\"");
        assert_eq!(
            PhysicsWorld::from_json(&bad_shape).unwrap_err(),
            PhysicsError::InvalidField("shape.type")
        );
        let garbage_field = json_text.replace(
            "\"radius\": 0.5",
            "\"radius\": 0.5,\n        \"extra\": true",
        );
        assert!(matches!(
            PhysicsWorld::from_json(&garbage_field).unwrap_err(),
            PhysicsError::UnknownField(name) if name == "extra"
        ));
    }

    #[test]
    fn json_rejects_invalid_constraints() {
        let mut world = PhysicsWorld::new(config_no_gravity()).unwrap();
        let a = world.add_body(BodyDesc::sphere(0.5, 1.0)).unwrap();
        let b = world.add_body(BodyDesc::sphere(0.5, 1.0)).unwrap();
        world
            .add_constraint(ConstraintDesc {
                kind: ConstraintKind::Distance { rest_length: 1.0 },
                body_a: a,
                body_b: Some(b),
                anchor_a: [0.0; 3],
                anchor_b: [0.0; 3],
            })
            .unwrap();
        let json_text = world.to_json().unwrap();
        let bad_ref = json_text.replace("\"body_a\": 1", "\"body_a\": 99");
        assert_eq!(
            PhysicsWorld::from_json(&bad_ref).unwrap_err(),
            PhysicsError::UnknownBody(BodyHandle::from_raw(99).unwrap())
        );
        let same_body = json_text.replace("\"body_b\": 2", "\"body_b\": 1");
        assert_eq!(
            PhysicsWorld::from_json(&same_body).unwrap_err(),
            PhysicsError::InvalidConstraint("constraint references the same body twice")
        );
        let hinge_nonzero_rest = "{\"id\":1,\"kind\":\"hinge\",\"body_a\":1,\"body_b\":null,\"anchor_a\":[0,0,0],\"anchor_b\":[0,1,0],\"rest_length\":0.5}";
        let doc = json::parse(&json_text).unwrap();
        let mut rebuilt = json::Value::object();
        for (key, value) in doc.as_object().unwrap() {
            if key == "constraints" {
                rebuilt
                    .insert(
                        key.clone(),
                        json::Value::Array(vec![json::parse(hinge_nonzero_rest).unwrap()]),
                    )
                    .unwrap();
            } else {
                rebuilt.insert(key.clone(), value.clone()).unwrap();
            }
        }
        assert_eq!(
            PhysicsWorld::from_json(&json::to_string(&rebuilt).unwrap()).unwrap_err(),
            PhysicsError::InvalidConstraint("hinge rest_length must be zero")
        );
    }

    #[test]
    fn simulation_is_bitwise_deterministic() {
        let build = || -> PhysicsWorld {
            let config = WorldConfig {
                gravity: [0.0, -9.81, 0.0],
                fixed_dt: 1.0 / 60.0,
                substeps: 2,
                solver_iterations: 10,
                ground_y: Some(0.0),
                contact_slop: 0.005,
                restitution_threshold: 0.5,
            };
            let mut world = PhysicsWorld::new(config).unwrap();
            let anchor = world
                .add_body(
                    BodyDesc::sphere(0.1, 1.0)
                        .with_motion(BodyMotion::Static)
                        .with_position([0.0, 3.0, 0.0]),
                )
                .unwrap();
            for index in 0..12 {
                let mut desc = if index % 2 == 0 {
                    BodyDesc::sphere(0.25, 1.0 + index as f32 * 0.1)
                } else {
                    BodyDesc::cuboid([0.2, 0.3, 0.25], 1.5)
                };
                desc.position = [
                    (index % 4) as f32 * 0.55 - 0.8,
                    1.0 + index as f32 * 0.3,
                    (index / 4) as f32 * 0.5,
                ];
                desc.restitution = 0.3;
                desc.friction = 0.5;
                let handle = world.add_body(desc).unwrap();
                if index == 0 {
                    world
                        .add_constraint(ConstraintDesc {
                            kind: ConstraintKind::Distance { rest_length: 2.0 },
                            body_a: anchor,
                            body_b: Some(handle),
                            anchor_a: [0.0; 3],
                            anchor_b: [0.0; 3],
                        })
                        .unwrap();
                }
            }
            world
        };
        let mut first = build();
        let mut second = build();
        for _ in 0..90 {
            let a = first.step_fixed().unwrap();
            let b = second.step_fixed().unwrap();
            assert_eq!(a, b);
        }
        assert_eq!(first, second);
        assert_eq!(first.to_json().unwrap(), second.to_json().unwrap());
        for (_, body) in first.bodies() {
            assert!(v_is_finite(body.position()));
            assert!(v_is_finite(body.linear_velocity()));
            assert!(v_is_finite(body.angular_velocity()));
            assert!(body.orientation().iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn insertion_order_produces_deterministic_sorted_handles() {
        let mut world = PhysicsWorld::new(config_no_gravity()).unwrap();
        let handles: Vec<BodyHandle> = (0..4)
            .map(|index| {
                world
                    .add_body(BodyDesc::sphere(0.5, 1.0).with_position([index as f32, 0.0, 0.0]))
                    .unwrap()
            })
            .collect();
        assert_eq!(
            handles.iter().map(|h| h.get()).collect::<Vec<_>>(),
            vec![1, 2, 3, 4]
        );
        let ordered: Vec<BodyHandle> = world.bodies().map(|(h, _)| h).collect();
        assert_eq!(ordered, handles);
        let snapshot = world.clone();
        // Removing and re-adding appends a fresh handle without reordering others.
        world.remove_body(handles[1]).unwrap();
        let replacement = world.add_body(BodyDesc::sphere(0.5, 1.0)).unwrap();
        assert_eq!(replacement.get(), 5);
        let remaining: Vec<BodyHandle> = world.bodies().map(|(h, _)| h).collect();
        assert_eq!(
            remaining,
            vec![handles[0], handles[2], handles[3], replacement]
        );
        assert_eq!(snapshot.body_count(), 4);
    }

    #[test]
    fn benchmark_smoke_many_bodies_and_steps() {
        let mut world = PhysicsWorld::new(WorldConfig {
            gravity: [0.0, -9.81, 0.0],
            substeps: 2,
            solver_iterations: 8,
            ground_y: Some(0.0),
            ..WorldConfig::default()
        })
        .unwrap();
        let mut handles = Vec::new();
        for index in 0..64 {
            let mut desc = if index % 2 == 0 {
                BodyDesc::sphere(0.25, 1.0)
            } else {
                BodyDesc::cuboid([0.2, 0.2, 0.2], 1.0)
            };
            desc.position = [
                (index % 8) as f32 * 0.8 - 3.0,
                0.5 + (index / 8) as f32 * 0.7,
                (index % 5) as f32 * 0.7 - 1.0,
            ];
            desc.restitution = 0.1;
            desc.friction = 0.6;
            handles.push(world.add_body(desc).unwrap());
        }
        let mut total_contacts = 0;
        let mut checksum = 0_i64;
        for _ in 0..60 {
            let report = world.step_fixed().unwrap();
            total_contacts += report.contacts;
            checksum = checksum.wrapping_add(report.contacts as i64);
        }
        assert!(total_contacts > 0);
        for handle in handles {
            let body = world.body(handle).unwrap();
            assert!(body.position()[1] > -0.25);
            assert!(v_is_finite(body.position()));
            assert!(v_is_finite(body.linear_velocity()));
            assert!(v_is_finite(body.angular_velocity()));
            let quantized = (body.position()[1] * 1000.0) as i64;
            checksum = checksum.wrapping_add(quantized);
        }
        // Deterministic smoke checksum (no wall-clock); value is stable for this scenario.
        assert_ne!(checksum, 0);
    }

    #[test]
    fn json_round_trip_preserves_large_safe_integer_ids() {
        // IDs above 2^24 lose precision in f32; serialization must preserve them as integer-safe f64.
        let large_id: u64 = (1_u64 << 40) + 12345;
        let large_constraint_id: u64 = (1_u64 << 40) + 999;
        let json_text = format!(
            concat!(
                "{{\"version\":1,",
                "\"config\":{{\"gravity\":[0,0,0],\"fixed_dt\":0.016666668,",
                "\"substeps\":1,\"solver_iterations\":8,",
                "\"ground_y\":null,\"contact_slop\":0.005,\"restitution_threshold\":0.5}},",
                "\"next_body_id\":{},\"next_constraint_id\":{},",
                "\"bodies\":[{{\"id\":{},\"shape\":{{\"type\":\"sphere\",\"radius\":0.5}},",
                "\"motion\":\"dynamic\",\"position\":[0,1,0],\"orientation\":[0,0,0,1],",
                "\"linear_velocity\":[0,0,0],\"angular_velocity\":[0,0,0],",
                "\"mass\":1,\"restitution\":0.2,\"friction\":0.5,",
                "\"linear_damping\":0,\"angular_damping\":0}}],",
                "\"constraints\":[{{\"id\":{},\"kind\":\"hinge\",\"body_a\":{},\"body_b\":null,",
                "\"anchor_a\":[0,0,0],\"anchor_b\":[0,2,0],\"rest_length\":0}}]}}"
            ),
            large_id + 1,
            large_constraint_id + 1,
            large_id,
            large_constraint_id,
            large_id
        );
        let world = PhysicsWorld::from_json(&json_text).unwrap();
        let serialized = world.to_json().unwrap();
        let restored = PhysicsWorld::from_json(&serialized).unwrap();
        assert_eq!(restored, world);

        let parsed = json::parse(&serialized).unwrap();
        let bodies = parsed
            .get("bodies")
            .and_then(json::Value::as_array)
            .unwrap();
        let body_id = bodies[0].get("id").and_then(json::Value::as_u64).unwrap();
        assert_eq!(body_id, large_id);
        let constraints = parsed
            .get("constraints")
            .and_then(json::Value::as_array)
            .unwrap();
        let constraint_id = constraints[0]
            .get("id")
            .and_then(json::Value::as_u64)
            .unwrap();
        assert_eq!(constraint_id, large_constraint_id);
        let next_body_id = parsed
            .get("next_body_id")
            .and_then(json::Value::as_u64)
            .unwrap();
        assert_eq!(next_body_id, large_id + 1);
    }

    #[test]
    fn json_rejects_next_id_at_safe_integer_limit() {
        let json_text = format!(
            concat!(
                "{{\"version\":1,",
                "\"config\":{{\"gravity\":[0,0,0],\"fixed_dt\":0.016666668,",
                "\"substeps\":1,\"solver_iterations\":8,",
                "\"ground_y\":null,\"contact_slop\":0.005,\"restitution_threshold\":0.5}},",
                "\"next_body_id\":{},\"next_constraint_id\":1,",
                "\"bodies\":[],\"constraints\":[]}}"
            ),
            MAX_JSON_SAFE_INTEGER
        );
        assert_eq!(
            PhysicsWorld::from_json(&json_text).unwrap_err(),
            PhysicsError::InvalidField("next_body_id")
        );
    }

    #[test]
    fn step_rejects_position_overflow_transactionally() {
        let mut world = PhysicsWorld::new(WorldConfig {
            gravity: [0.0, 0.0, 0.0],
            substeps: 1,
            ..WorldConfig::default()
        })
        .unwrap();
        let mut desc = BodyDesc::sphere(0.5, 1.0);
        desc.position = [MAX_COORDINATE - 1.0, 0.0, 0.0];
        desc.linear_velocity = [MAX_LINEAR_VELOCITY, 0.0, 0.0];
        let body = world.add_body(desc).unwrap();
        let snapshot = world.clone();
        let mut saw_overflow = false;
        for _ in 0..200 {
            match world.step(1.0) {
                Ok(_) => {}
                Err(PhysicsError::NumericOverflow("position")) => {
                    saw_overflow = true;
                    break;
                }
                Err(other) => panic!("unexpected error: {other:?}"),
            }
        }
        assert!(
            saw_overflow,
            "simulation should eventually exceed coordinate limit"
        );
        // World was mutated by successful steps before overflow; transactional guarantee is per-step.
        // A failed step must not leave a partially-integrated state: compare against re-simulated prefix.
        let mut replay = snapshot;
        let mut replay_overflow = false;
        for _ in 0..200 {
            match replay.step(1.0) {
                Ok(_) => {}
                Err(PhysicsError::NumericOverflow("position")) => {
                    replay_overflow = true;
                    break;
                }
                Err(other) => panic!("unexpected replay error: {other:?}"),
            }
        }
        assert!(replay_overflow);
        assert_eq!(world, replay);
        let pos = world.body(body).unwrap().position()[0];
        assert!(pos.is_finite());
        assert!(pos <= MAX_COORDINATE);
    }

    #[test]
    fn invalid_step_does_not_mutate_world() {
        let mut world = PhysicsWorld::new(WorldConfig::default()).unwrap();
        let body = world
            .add_body(BodyDesc::sphere(0.5, 1.0).with_position([0.0, 10.0, 0.0]))
            .unwrap();
        let snapshot = world.clone();
        assert!(world.step(f32::NAN).is_err());
        assert!(world.step(f32::INFINITY).is_err());
        assert!(world.step(-1.0).is_err());
        assert!(world.step(0.0).is_err());
        assert!(world.step(MAX_DT + 1.0).is_err());
        assert_eq!(world, snapshot);
        assert_eq!(world.body(body).unwrap().position(), [0.0, 10.0, 0.0]);
    }

    #[test]
    fn invalid_force_accumulation_is_transactional() {
        let mut world = PhysicsWorld::new(config_no_gravity()).unwrap();
        let body = world.add_body(BodyDesc::sphere(0.5, 1.0)).unwrap();
        world.apply_central_force(body, [100.0, 0.0, 0.0]).unwrap();
        let snapshot = world.clone();
        assert!(world
            .apply_central_force(body, [f32::NAN, 0.0, 0.0])
            .is_err());
        assert!(world
            .apply_central_force(body, [MAX_FORCE, 0.0, 0.0])
            .is_err());
        assert!(world
            .apply_torque(body, [0.0, MAX_TORQUE * 2.0, 0.0])
            .is_err());
        assert!(world
            .apply_force(body, [1.0, 0.0, 0.0], [f32::INFINITY, 0.0, 0.0])
            .is_err());
        assert_eq!(world, snapshot);
    }

    #[test]
    fn angular_constraint_validation_rejects_bad_axes_and_bodies_transactionally() {
        let mut world = PhysicsWorld::new(config_no_gravity()).unwrap();
        let a = world.add_body(BodyDesc::sphere(0.5, 1.0)).unwrap();
        let b = world.add_body(BodyDesc::sphere(0.5, 1.0)).unwrap();
        assert!(add_raw_constraint(
            &mut world,
            a,
            Some(b),
            ConstraintKind::AngularLimit {
                axis_a: [2.0, 0.0, 0.0],
                axis_b: [0.0, 1.0, 0.0],
                min_angle: 0.1,
                max_angle: 1.0,
            },
        )
        .is_ok());
        assert!(add_raw_constraint(
            &mut world,
            a,
            None,
            ConstraintKind::AngularMotor {
                axis: [0.0, 0.0, 1.0],
                target_angular_velocity: 2.0,
                max_torque: 1.0,
            },
        )
        .is_ok());
        let snapshot = world.clone();

        let bad_axes = [
            ([0.0, 0.0, 0.0], 0),
            ([f32::NAN, 0.0, 0.0], 1),
            ([0.0, f32::INFINITY, 0.0], 2),
        ];
        for (axis, case) in bad_axes {
            let limit_a = ConstraintKind::AngularLimit {
                axis_a: axis,
                axis_b: [0.0, 1.0, 0.0],
                min_angle: 0.0,
                max_angle: 1.0,
            };
            let limit_b = ConstraintKind::AngularLimit {
                axis_a: [1.0, 0.0, 0.0],
                axis_b: axis,
                min_angle: 0.0,
                max_angle: 1.0,
            };
            let motor = ConstraintKind::AngularMotor {
                axis,
                target_angular_velocity: 1.0,
                max_torque: 1.0,
            };
            assert!(
                matches!(
                    add_raw_constraint(&mut world, a, Some(b), limit_a),
                    Err(PhysicsError::InvalidConstraint(_))
                ),
                "axis_a case {case} must be rejected"
            );
            assert!(matches!(
                add_raw_constraint(&mut world, a, Some(b), limit_b),
                Err(PhysicsError::InvalidConstraint(_))
            ));
            assert!(matches!(
                add_raw_constraint(&mut world, a, None, motor),
                Err(PhysicsError::InvalidConstraint(_))
            ));
        }
        let unknown = BodyHandle::from_raw(99).unwrap();
        let motor = ConstraintKind::AngularMotor {
            axis: [0.0, 1.0, 0.0],
            target_angular_velocity: 1.0,
            max_torque: 1.0,
        };
        assert_eq!(
            add_raw_constraint(&mut world, unknown, None, motor).unwrap_err(),
            PhysicsError::UnknownBody(unknown)
        );
        let limit = ConstraintKind::AngularLimit {
            axis_a: [1.0, 0.0, 0.0],
            axis_b: [0.0, 1.0, 0.0],
            min_angle: 0.0,
            max_angle: 1.0,
        };
        assert_eq!(
            add_raw_constraint(&mut world, a, Some(unknown), limit).unwrap_err(),
            PhysicsError::UnknownBody(unknown)
        );
        assert_eq!(
            add_raw_constraint(&mut world, a, Some(a), limit).unwrap_err(),
            PhysicsError::InvalidConstraint("constraint references the same body twice")
        );
        assert_eq!(world, snapshot);
    }

    #[test]
    fn angular_constraint_validation_rejects_bad_angle_and_motor_ranges() {
        let mut world = PhysicsWorld::new(config_no_gravity()).unwrap();
        let a = world.add_body(BodyDesc::sphere(0.5, 1.0)).unwrap();
        let b = world.add_body(BodyDesc::sphere(0.5, 1.0)).unwrap();
        let snapshot = world.clone();
        let limit = |min_angle: f32, max_angle: f32| ConstraintKind::AngularLimit {
            axis_a: [1.0, 0.0, 0.0],
            axis_b: [0.0, 1.0, 0.0],
            min_angle,
            max_angle,
        };
        let motor = |target: f32, max_torque: f32| ConstraintKind::AngularMotor {
            axis: [0.0, 1.0, 0.0],
            target_angular_velocity: target,
            max_torque,
        };
        assert!(matches!(
            add_raw_constraint(&mut world, a, Some(b), limit(-0.1, 1.0)),
            Err(PhysicsError::OutOfRange {
                field: "min_angle",
                ..
            })
        ));
        assert!(matches!(
            add_raw_constraint(
                &mut world,
                a,
                Some(b),
                limit(0.0, std::f32::consts::PI + 0.01)
            ),
            Err(PhysicsError::OutOfRange {
                field: "max_angle",
                ..
            })
        ));
        assert_eq!(
            add_raw_constraint(&mut world, a, Some(b), limit(f32::NAN, 1.0)).unwrap_err(),
            PhysicsError::NonFinite("min_angle")
        );
        assert_eq!(
            add_raw_constraint(&mut world, a, Some(b), limit(1.5, 1.0)).unwrap_err(),
            PhysicsError::InvalidConstraint("min_angle must not exceed max_angle")
        );
        assert!(matches!(
            add_raw_constraint(&mut world, a, None, motor(1.0, -0.5)),
            Err(PhysicsError::OutOfRange {
                field: "max_torque",
                ..
            })
        ));
        assert_eq!(
            add_raw_constraint(&mut world, a, None, motor(1.0, f32::NAN)).unwrap_err(),
            PhysicsError::NonFinite("max_torque")
        );
        assert_eq!(
            add_raw_constraint(&mut world, a, None, motor(f32::INFINITY, 1.0)).unwrap_err(),
            PhysicsError::NonFinite("target_angular_velocity")
        );
        assert!(matches!(
            add_raw_constraint(&mut world, a, None, motor(MAX_ANGULAR_VELOCITY + 1.0, 1.0)),
            Err(PhysicsError::OutOfRange {
                field: "target_angular_velocity",
                ..
            })
        ));
        assert_eq!(world, snapshot);
    }

    #[test]
    fn angular_constraints_share_global_limit() {
        let mut limited = PhysicsWorld::new(config_no_gravity()).unwrap();
        let limited_a = limited.add_body(BodyDesc::sphere(0.5, 1.0)).unwrap();
        let limited_b = limited.add_body(BodyDesc::sphere(0.5, 1.0)).unwrap();
        for _ in 0..MAX_CONSTRAINTS {
            add_raw_constraint(
                &mut limited,
                limited_a,
                Some(limited_b),
                ConstraintKind::AngularMotor {
                    axis: [0.0, 1.0, 0.0],
                    target_angular_velocity: 1.0,
                    max_torque: 1.0,
                },
            )
            .unwrap();
        }
        assert_eq!(
            add_raw_constraint(
                &mut limited,
                limited_a,
                Some(limited_b),
                ConstraintKind::AngularLimit {
                    axis_a: [1.0, 0.0, 0.0],
                    axis_b: [0.0, 1.0, 0.0],
                    min_angle: 0.0,
                    max_angle: 1.0,
                },
            )
            .unwrap_err(),
            PhysicsError::ConstraintLimit {
                limit: MAX_CONSTRAINTS
            }
        );
    }

    #[test]
    fn angular_limit_holds_range_for_moving_two_body_joint() {
        let mut world = PhysicsWorld::new(config_no_gravity()).unwrap();
        let anchor = world
            .add_body(
                BodyDesc::sphere(0.5, 1.0)
                    .with_motion(BodyMotion::Static)
                    .with_position([0.0, 0.0, 0.0]),
            )
            .unwrap();
        let mut body_desc = BodyDesc::sphere(0.5, 1.0);
        body_desc.orientation = quat_about_z(-std::f32::consts::FRAC_PI_4);
        body_desc.angular_velocity = [0.0, 0.0, -3.0];
        let body = world.add_body(body_desc).unwrap();
        let max_angle = 1.8_f32;
        let min_angle = 0.5_f32;
        add_raw_constraint(
            &mut world,
            anchor,
            Some(body),
            ConstraintKind::AngularLimit {
                axis_a: [0.0, 1.0, 0.0],
                axis_b: [1.0, 0.0, 0.0],
                min_angle,
                max_angle,
            },
        )
        .unwrap();
        let mut max_seen = 0.0_f32;
        let mut max_speed = 0.0_f32;
        for step_index in 0..240 {
            world.step(1.0 / 60.0).unwrap();
            let state = world.body(body).unwrap();
            let axis_a_world = [0.0, 1.0, 0.0];
            let axis_b_world = q_rotate(state.orientation(), [1.0, 0.0, 0.0]);
            let angle = v_dot(axis_a_world, axis_b_world).clamp(-1.0, 1.0).acos();
            assert!(angle.is_finite());
            assert!(
                state.angular_velocity().iter().all(|v| v.is_finite()),
                "non-finite angular velocity"
            );
            if step_index >= 60 {
                max_seen = max_seen.max(angle);
                max_speed = max_speed.max(v_len(state.angular_velocity())).max(0.0);
            }
            assert!(angle >= -1.0e-4);
        }
        assert!(
            max_seen <= max_angle + 0.08,
            "angle exceeded limit: max={max_seen} limit={max_angle}"
        );
        assert!(max_seen >= min_angle);
        assert!(
            max_speed < 8.0,
            "angular velocity grew under limit constraint: {max_speed}"
        );
    }

    #[test]
    fn angular_limit_inside_range_is_noop_and_non_dynamic_bodies_ignored() {
        let build = |with_constraint: bool| -> (PhysicsWorld, BodyHandle) {
            let mut world = PhysicsWorld::new(config_no_gravity()).unwrap();
            let anchor = world
                .add_body(
                    BodyDesc::sphere(0.5, 1.0)
                        .with_motion(BodyMotion::Static)
                        .with_position([2.0, 0.0, 0.0]),
                )
                .unwrap();
            let mut body_desc = BodyDesc::sphere(0.5, 1.0);
            body_desc.angular_velocity = [0.0, 0.0, -2.0];
            let body = world.add_body(body_desc).unwrap();
            if with_constraint {
                add_raw_constraint(
                    &mut world,
                    anchor,
                    Some(body),
                    ConstraintKind::AngularLimit {
                        axis_a: [0.0, 1.0, 0.0],
                        axis_b: [1.0, 0.0, 0.0],
                        min_angle: 0.5,
                        max_angle: 2.5,
                    },
                )
                .unwrap();
            }
            (world, body)
        };
        let (mut constrained, constrained_body) = build(true);
        let (mut free, free_body) = build(false);
        // 10 steps keep the unsigned axis angle inside [0.5, 2.5] rad while
        // the body freely precesses around Z.
        for _ in 0..10 {
            constrained.step(1.0 / 60.0).unwrap();
            free.step(1.0 / 60.0).unwrap();
        }
        assert_eq!(
            constrained.body(constrained_body).unwrap(),
            free.body(free_body).unwrap()
        );

        // Kinematic and static bodies keep their velocities/orientations unchanged
        // even when the angular limit is violated.
        let mut world = PhysicsWorld::new(config_no_gravity()).unwrap();
        let mut kinematic_desc = BodyDesc::sphere(0.5, 1.0)
            .with_motion(BodyMotion::Kinematic)
            .with_orientation(quat_about_z(std::f32::consts::FRAC_PI_4));
        kinematic_desc.angular_velocity = [0.0, 0.0, 2.0];
        let kinematic = world.add_body(kinematic_desc).unwrap();
        let static_body = world
            .add_body(
                BodyDesc::sphere(0.5, 1.0)
                    .with_motion(BodyMotion::Static)
                    .with_orientation(quat_about_z(std::f32::consts::FRAC_PI_4)),
            )
            .unwrap();
        for handle in [kinematic, static_body] {
            add_raw_constraint(
                &mut world,
                handle,
                None,
                ConstraintKind::AngularLimit {
                    axis_a: [1.0, 0.0, 0.0],
                    axis_b: [1.0, 0.0, 0.0],
                    min_angle: 0.0,
                    max_angle: 0.2,
                },
            )
            .unwrap();
        }
        for _ in 0..10 {
            world.step(1.0 / 60.0).unwrap();
        }
        let kinematic_state = world.body(kinematic).unwrap();
        approx(kinematic_state.angular_velocity()[2], 2.0, 1.0e-6);
        assert_eq!(kinematic_state.angular_velocity()[0], 0.0);
        assert_eq!(kinematic_state.angular_velocity()[1], 0.0);
        let static_state = world.body(static_body).unwrap();
        assert_eq!(static_state.angular_velocity(), [0.0, 0.0, 0.0]);
        assert_eq!(
            static_state.orientation(),
            quat_about_z(std::f32::consts::FRAC_PI_4)
        );
    }

    #[test]
    fn angular_limit_corrects_world_anchor_violation() {
        let mut world = PhysicsWorld::new(config_no_gravity()).unwrap();
        let mut desc = BodyDesc::sphere(0.5, 1.0);
        desc.orientation = quat_about_z(std::f32::consts::FRAC_PI_4);
        let body = world.add_body(desc).unwrap();
        let max_angle = 0.2_f32;
        add_raw_constraint(
            &mut world,
            body,
            None,
            ConstraintKind::AngularLimit {
                axis_a: [1.0, 0.0, 0.0],
                axis_b: [1.0, 0.0, 0.0],
                min_angle: 0.0,
                max_angle,
            },
        )
        .unwrap();
        for _ in 0..180 {
            world.step(1.0 / 60.0).unwrap();
        }
        let state = world.body(body).unwrap();
        let axis_world = q_rotate(state.orientation(), [1.0, 0.0, 0.0]);
        let angle = axis_world[0].clamp(-1.0, 1.0).acos();
        assert!(
            angle <= max_angle + 0.03,
            "world-anchor violation not corrected: angle={angle}"
        );
        assert!(angle >= 0.0 && angle.is_finite());
        assert!(state.angular_velocity().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn angular_motor_respects_torque_limit_and_reaches_target() {
        let mut world = PhysicsWorld::new(config_no_gravity()).unwrap();
        let body = world.add_body(BodyDesc::sphere(0.5, 1.0)).unwrap();
        // Sphere radius 0.5, mass 1 => inertia 0.1, max torque 0.5 => max
        // angular acceleration 5 rad/s^2, i.e. 0.08333 rad/s per 1/60 step.
        add_raw_constraint(
            &mut world,
            body,
            None,
            ConstraintKind::AngularMotor {
                axis: [0.0, 1.0, 0.0],
                target_angular_velocity: 5.0,
                max_torque: 0.5,
            },
        )
        .unwrap();
        world.step(1.0 / 60.0).unwrap();
        let after_first = world.body(body).unwrap().angular_velocity();
        assert!(
            after_first[1] > 0.0 && after_first[1] <= 0.5 * (1.0 / 60.0) / 0.1 + 1.0e-4,
            "motor exceeded torque limit in one step: {after_first:?}"
        );
        approx(after_first[1], 0.083_333, 0.005);
        for _ in 0..59 {
            world.step(1.0 / 60.0).unwrap();
        }
        let state = world.body(body).unwrap();
        approx(state.angular_velocity()[1], 5.0, 0.05);
        assert!(state.angular_velocity()[1] <= 5.0 + 0.05);
        for _ in 0..60 {
            world.step(1.0 / 60.0).unwrap();
        }
        approx(world.body(body).unwrap().angular_velocity()[1], 5.0, 0.05);

        // Zero torque is a no-op.
        let mut world = PhysicsWorld::new(config_no_gravity()).unwrap();
        let mut desc = BodyDesc::sphere(0.5, 1.0);
        desc.angular_velocity = [0.0, 3.0, 0.0];
        let body = world.add_body(desc).unwrap();
        add_raw_constraint(
            &mut world,
            body,
            None,
            ConstraintKind::AngularMotor {
                axis: [0.0, 1.0, 0.0],
                target_angular_velocity: 8.0,
                max_torque: 0.0,
            },
        )
        .unwrap();
        for _ in 0..20 {
            world.step(1.0 / 60.0).unwrap();
        }
        approx(world.body(body).unwrap().angular_velocity()[1], 3.0, 1.0e-6);

        // Target zero brakes without reversing spin.
        let mut world = PhysicsWorld::new(config_no_gravity()).unwrap();
        let mut desc = BodyDesc::sphere(0.5, 1.0);
        desc.angular_velocity = [0.0, 3.0, 0.0];
        let body = world.add_body(desc).unwrap();
        add_raw_constraint(
            &mut world,
            body,
            None,
            ConstraintKind::AngularMotor {
                axis: [0.0, 1.0, 0.0],
                target_angular_velocity: 0.0,
                max_torque: 0.5,
            },
        )
        .unwrap();
        for _ in 0..60 {
            world.step(1.0 / 60.0).unwrap();
            let wy = world.body(body).unwrap().angular_velocity()[1];
            assert!(wy >= -0.05, "braking motor reversed spin: {wy}");
        }
        approx(world.body(body).unwrap().angular_velocity()[1], 0.0, 0.05);

        // Rotated body maps the local motor axis into world space correctly.
        let mut world = PhysicsWorld::new(config_no_gravity()).unwrap();
        let mut desc = BodyDesc::sphere(0.5, 1.0);
        desc.orientation = quat_about_z(std::f32::consts::FRAC_PI_2);
        let body = world.add_body(desc).unwrap();
        add_raw_constraint(
            &mut world,
            body,
            None,
            ConstraintKind::AngularMotor {
                axis: [1.0, 0.0, 0.0],
                target_angular_velocity: 3.0,
                max_torque: 1.0,
            },
        )
        .unwrap();
        for _ in 0..60 {
            world.step(1.0 / 60.0).unwrap();
        }
        let omega = world.body(body).unwrap().angular_velocity();
        approx(omega[0], 0.0, 0.05);
        approx(omega[1], 3.0, 0.05);
        approx(omega[2], 0.0, 0.05);
    }

    #[test]
    fn angular_motor_two_bodies_applies_opposite_moments_and_conserves_momentum() {
        let mut world = PhysicsWorld::new(config_no_gravity()).unwrap();
        let a = world.add_body(BodyDesc::sphere(0.5, 1.0)).unwrap();
        let b = world.add_body(BodyDesc::sphere(0.5, 1.0)).unwrap();
        add_raw_constraint(
            &mut world,
            a,
            Some(b),
            ConstraintKind::AngularMotor {
                axis: [0.0, 1.0, 0.0],
                target_angular_velocity: 4.0,
                max_torque: 1.0,
            },
        )
        .unwrap();
        world.step(1.0 / 60.0).unwrap();
        let wa_first = world.body(a).unwrap().angular_velocity()[1];
        let wb_first = world.body(b).unwrap().angular_velocity()[1];
        let relative_first = wa_first - wb_first;
        // Both spheres have inertia 0.1 => max relative delta per step 0.3333.
        assert!(
            relative_first > 0.0 && relative_first <= 0.4,
            "two-body motor exceeded impulse limit: {relative_first}"
        );
        for _ in 0..59 {
            world.step(1.0 / 60.0).unwrap();
        }
        let wa = world.body(a).unwrap().angular_velocity()[1];
        let wb = world.body(b).unwrap().angular_velocity()[1];
        approx(wa - wb, 4.0, 0.05);
        approx(wa + wb, 0.0, 1.0e-3);
        assert!(wa > 0.0 && wb < 0.0);
    }

    #[test]
    fn angular_constraints_json_round_trip_and_reject_bad_documents() {
        let mut world = PhysicsWorld::new(config_no_gravity()).unwrap();
        let a = world.add_body(BodyDesc::sphere(0.5, 1.0)).unwrap();
        let b = world.add_body(BodyDesc::sphere(0.5, 1.0)).unwrap();
        add_raw_constraint(
            &mut world,
            a,
            Some(b),
            ConstraintKind::AngularLimit {
                axis_a: [1.0, 0.0, 0.0],
                axis_b: [0.0, 1.0, 0.0],
                min_angle: 0.25,
                max_angle: 2.0,
            },
        )
        .unwrap();
        add_raw_constraint(
            &mut world,
            a,
            None,
            ConstraintKind::AngularMotor {
                axis: [0.0, 0.0, 1.0],
                target_angular_velocity: -1.5,
                max_torque: 2.5,
            },
        )
        .unwrap();
        let json_text = world.to_json().unwrap();
        let restored = PhysicsWorld::from_json(&json_text).unwrap();
        assert_eq!(restored, world);
        assert_eq!(restored.to_json().unwrap(), json_text);
        let parsed = json::parse(&json_text).unwrap();
        let constraints = parsed
            .get("constraints")
            .and_then(json::Value::as_array)
            .unwrap();
        assert_eq!(constraints.len(), 2);
        assert_eq!(
            constraints[0].get("kind").and_then(json::Value::as_str),
            Some("angular_limit")
        );
        assert_eq!(
            constraints[1].get("kind").and_then(json::Value::as_str),
            Some("angular_motor")
        );

        let unknown_kind = json_text.replace("angular_limit", "angular_lock");
        assert_eq!(
            PhysicsWorld::from_json(&unknown_kind).unwrap_err(),
            PhysicsError::InvalidField("constraint.kind")
        );
        let missing_field = rewrite_constraint_json(&json_text, 1, Some("max_torque"), None);
        assert_eq!(
            PhysicsWorld::from_json(&missing_field).unwrap_err(),
            PhysicsError::MissingField("max_torque")
        );
        let zero_axis = rewrite_constraint_json(
            &json_text,
            1,
            Some("axis"),
            Some(json::parse("[0, 0, 0]").unwrap()),
        );
        assert!(matches!(
            PhysicsWorld::from_json(&zero_axis).unwrap_err(),
            PhysicsError::InvalidConstraint(_)
        ));
        let negative_torque = rewrite_constraint_json(
            &json_text,
            1,
            Some("max_torque"),
            Some(json::parse("-0.5").unwrap()),
        );
        assert!(matches!(
            PhysicsWorld::from_json(&negative_torque).unwrap_err(),
            PhysicsError::OutOfRange {
                field: "max_torque",
                ..
            }
        ));
        let bad_limits = rewrite_constraint_json(
            &json_text,
            0,
            Some("min_angle"),
            Some(json::parse("2.5").unwrap()),
        );
        assert_eq!(
            PhysicsWorld::from_json(&bad_limits).unwrap_err(),
            PhysicsError::InvalidConstraint("min_angle must not exceed max_angle")
        );
    }

    #[test]
    fn angular_constraints_are_deterministic_and_stable_under_stress() {
        let build = || -> PhysicsWorld {
            let mut world = PhysicsWorld::new(WorldConfig {
                gravity: [0.0, 0.0, 0.0],
                fixed_dt: 1.0 / 30.0,
                substeps: 4,
                solver_iterations: 12,
                ground_y: None,
                contact_slop: 0.005,
                restitution_threshold: 0.5,
            })
            .unwrap();
            let anchor = world
                .add_body(
                    BodyDesc::sphere(0.5, 1.0)
                        .with_motion(BodyMotion::Static)
                        .with_position([0.0, 8.0, 0.0]),
                )
                .unwrap();
            let mut bodies = Vec::new();
            for index in 0..24 {
                let mut desc = if index % 2 == 0 {
                    BodyDesc::sphere(0.3, 1.0 + index as f32 * 0.05)
                } else {
                    BodyDesc::cuboid([0.2, 0.3, 0.25], 1.5 + index as f32 * 0.02)
                };
                desc.position = [index as f32 * 4.0 - 48.0, 8.0, (index % 3) as f32 * 3.0];
                desc.angular_velocity = [
                    (index as f32 - 12.0) * 4.0,
                    ((index % 5) as f32 - 2.0) * 20.0,
                    -(index as f32) * 3.0,
                ];
                let handle = world.add_body(desc).unwrap();
                bodies.push(handle);
            }
            for (index, handle) in bodies.iter().enumerate() {
                let kind = if index % 2 == 0 {
                    ConstraintKind::AngularLimit {
                        axis_a: [1.0, 0.0, 0.0],
                        axis_b: [0.0, 1.0, 0.0],
                        min_angle: 0.1,
                        max_angle: 1.2,
                    }
                } else {
                    ConstraintKind::AngularMotor {
                        axis: [0.0, 0.0, 1.0],
                        target_angular_velocity: (index as f32 - 10.0) * 15.0,
                        max_torque: 50.0,
                    }
                };
                add_raw_constraint(&mut world, *handle, None, kind).unwrap();
            }
            // Mix angular constraints with existing linear joints.
            for (index, handle) in bodies.iter().take(8).enumerate() {
                let kind = if index % 2 == 0 {
                    ConstraintKind::Distance { rest_length: 6.0 }
                } else {
                    ConstraintKind::Hinge
                };
                add_raw_constraint(&mut world, anchor, Some(*handle), kind).unwrap();
            }
            world
        };
        let mut first = build();
        let mut second = build();
        for _ in 0..45 {
            let report_a = first.step(0.25).unwrap();
            let report_b = second.step(0.25).unwrap();
            assert_eq!(report_a, report_b);
            assert_eq!(report_a.constraints, 32);
        }
        assert_eq!(first, second);
        assert_eq!(first.to_json().unwrap(), second.to_json().unwrap());
        for (_, body) in first.bodies() {
            assert!(v_is_finite(body.position()));
            assert!(v_is_finite(body.linear_velocity()));
            assert!(v_is_finite(body.angular_velocity()));
            assert!(body.orientation().iter().all(|v| v.is_finite()));
            let angular_speed = v_len(body.angular_velocity());
            assert!(
                angular_speed <= MAX_ANGULAR_VELOCITY + 1.0e-3,
                "angular velocity escaped clamp: {angular_speed}"
            );
        }
    }
}
