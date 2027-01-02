//! Ragdoll / articulated-chain builder on top of [`crate::physics`].
//!
//! [`Ragdoll::from_skeleton`] builds one rigid body per skeleton joint and
//! connects parent-child pairs with a hinge (coincident anchors at the joint)
//! plus an angular limit. The result is a deterministic, bounded simulation
//! handle that can be stepped, poked with impulses, or reset to a pose.
//!
//! Invariants and safety contract:
//! - no `unsafe`, no heap allocation inside stepping (delegated to the physics
//!   world), no panics; all public operations return typed errors;
//! - all inputs are validated (finite numbers, ranges, skeleton/pose match,
//!   documented joint/constraint limits); errors are transactional where noted;
//! - construction and stepping order are deterministic (joint index order);
//! - masses/inertias are finite and positive for dynamic parts.

use crate::ga::{GaError, Motor};
use crate::ogon::{OgonDocument, OgonError, OgonMetadata, OgonNode, OgonValue, OGON_VERSION};
use crate::physics::{
    BodyDesc, BodyHandle, BodyMotion, ConstraintDesc, ConstraintHandle, ConstraintKind,
    PhysicsError, PhysicsWorld, Quat, Shape, StepReport, Vec3, WorldConfig, MAX_BODIES,
    MAX_CONSTRAINTS, MAX_COORDINATE, MAX_DAMPING, MAX_FRICTION, MAX_RESTITUTION, MAX_SHAPE_EXTENT,
};
use crate::skeleton::{Pose, SkeletonAsset, SkeletonError, MAX_JOINTS};
use std::collections::BTreeMap;
use std::f32::consts::PI;
use std::fmt;

/// Maximum number of ragdoll parts (one per joint). Kept in sync with
/// [`MAX_JOINTS`] and capped by physics world limits.
pub const MAX_RAGDOLL_PARTS: usize = MAX_JOINTS;

/// Maximum mass per ragdoll part (kg-equivalent), defensive upper bound.
pub const MAX_PART_MASS: f32 = 10_000.0;
/// Minimum mass per dynamic ragdoll part.
pub const MIN_PART_MASS: f32 = 0.001;
/// Maximum linear impulse magnitude accepted by joint impulse helpers.
pub const MAX_JOINT_IMPULSE: f32 = 1.0e6;
/// Maximum allowed absolute coordinate for generated positions/anchors.
pub const MAX_RAGDOLL_COORDINATE: f32 = MAX_COORDINATE;
/// Default joint angular cone limit (radians), used when config limit is unset.
pub const DEFAULT_MAX_ANGLE: f32 = PI / 3.0;

/// Shape kind used for generated ragdoll bodies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RagdollShapeKind {
    /// A sphere with radius derived from config.
    Sphere,
    /// An axis-aligned-in-local-space box with half-extents derived from config.
    Cuboid,
}

/// Configuration for [`Ragdoll::from_skeleton`].
///
/// All fields are validated. Distances are in the same linear units as the
/// skeleton/physics world, angles in radians, mass in kg-equivalent.
#[derive(Clone, Debug, PartialEq)]
pub struct RagdollConfig {
    /// Body shape kind.
    pub shape: RagdollShapeKind,
    /// Mass assigned to each dynamic joint body.
    pub mass_per_joint: f32,
    /// Base radius used for spheres and as the minor half-extent for cuboids.
    pub radius: f32,
    /// Extra half-height added along local Y for cuboids (total half-height is
    /// `radius + half_height`). Ignored for spheres.
    pub half_height: f32,
    /// Uniform scale applied to generated positions and shape sizes.
    pub scale: f32,
    /// Linear damping passed to each body.
    pub linear_damping: f32,
    /// Angular damping passed to each body.
    pub angular_damping: f32,
    /// Restitution passed to each body.
    pub restitution: f32,
    /// Friction passed to each body.
    pub friction: f32,
    /// Minimum angular-limit angle in radians (must be in `[0, PI]`).
    pub min_angle: f32,
    /// Maximum angular-limit angle in radians (must be in `[min_angle, PI]`).
    pub max_angle: f32,
    /// When `true`, the root joint body is kinematic (anchored). When `false`,
    /// the root is dynamic and the ragdoll falls freely.
    pub pin_root: bool,
}

impl Default for RagdollConfig {
    fn default() -> Self {
        Self {
            shape: RagdollShapeKind::Sphere,
            mass_per_joint: 1.0,
            radius: 0.05,
            half_height: 0.05,
            scale: 1.0,
            linear_damping: 0.05,
            angular_damping: 0.1,
            restitution: 0.05,
            friction: 0.5,
            min_angle: 0.0,
            max_angle: DEFAULT_MAX_ANGLE,
            pin_root: false,
        }
    }
}

impl RagdollConfig {
    /// Validate configuration values.
    pub fn validate(&self) -> Result<(), RagdollError> {
        ensure_finite_positive(self.mass_per_joint, "mass_per_joint")?;
        if self.mass_per_joint < MIN_PART_MASS || self.mass_per_joint > MAX_PART_MASS {
            return Err(RagdollError::InvalidConfig("mass_per_joint out of range"));
        }
        ensure_finite_positive(self.radius, "radius")?;
        ensure_finite_non_negative(self.half_height, "half_height")?;
        ensure_finite_positive(self.scale, "scale")?;
        if self.radius * self.scale > MAX_SHAPE_EXTENT
            || (self.radius + self.half_height) * self.scale > MAX_SHAPE_EXTENT
        {
            return Err(RagdollError::InvalidConfig("shape extent exceeds limit"));
        }
        ensure_finite_non_negative(self.linear_damping, "linear_damping")?;
        ensure_finite_non_negative(self.angular_damping, "angular_damping")?;
        ensure_finite_non_negative(self.restitution, "restitution")?;
        ensure_finite_non_negative(self.friction, "friction")?;
        if self.linear_damping > MAX_DAMPING || self.angular_damping > MAX_DAMPING {
            return Err(RagdollError::InvalidConfig("damping exceeds limit"));
        }
        if self.restitution > MAX_RESTITUTION {
            return Err(RagdollError::InvalidConfig("restitution exceeds limit"));
        }
        if self.friction > MAX_FRICTION {
            return Err(RagdollError::InvalidConfig("friction exceeds limit"));
        }
        if !self.min_angle.is_finite() || !self.max_angle.is_finite() {
            return Err(RagdollError::InvalidConfig("angle limit is not finite"));
        }
        if self.min_angle < 0.0 || self.max_angle > PI || self.min_angle > self.max_angle {
            return Err(RagdollError::InvalidConfig("invalid angular limit range"));
        }
        Ok(())
    }
}

/// Absolute shape override for a single ragdoll joint body.
///
/// Dimensions are in the same linear units as the physics world (before any
/// external scaling is applied by the caller). All values are validated as
/// finite and within [`MAX_SHAPE_EXTENT`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum JointShapeOverride {
    /// Sphere with an explicit radius.
    Sphere {
        /// Radius in world units (positive, finite).
        radius: f32,
    },
    /// Box with explicit half-extents.
    Cuboid {
        /// Half-extents along local axes (each positive, finite).
        half_extents: [f32; 3],
    },
}

impl JointShapeOverride {
    /// Validate shape values.
    pub fn validate(&self) -> Result<(), RagdollError> {
        match self {
            Self::Sphere { radius } => {
                ensure_finite_positive(*radius, "joint_override.radius")?;
                if *radius > MAX_SHAPE_EXTENT {
                    return Err(RagdollError::InvalidConfig(
                        "joint override sphere radius exceeds limit",
                    ));
                }
                Ok(())
            }
            Self::Cuboid { half_extents } => {
                for (axis, value) in half_extents.iter().enumerate() {
                    if !value.is_finite() || *value <= 0.0 {
                        return Err(RagdollError::NonFinite(match axis {
                            0 => "joint_override.half_extents.x",
                            1 => "joint_override.half_extents.y",
                            _ => "joint_override.half_extents.z",
                        }));
                    }
                    if *value > MAX_SHAPE_EXTENT {
                        return Err(RagdollError::InvalidConfig(
                            "joint override cuboid extent exceeds limit",
                        ));
                    }
                }
                Ok(())
            }
        }
    }
}

/// Per-joint override applied when building a [`Ragdoll`].
///
/// All fields are optional; `None` means "use the value derived from
/// [`RagdollConfig`]". Overrides are validated during construction and errors
/// are transactional (no partial ragdoll/world is produced).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct JointRagdollOverride {
    /// Multiplier applied to `RagdollConfig::mass_per_joint` for this body.
    pub mass_scale: Option<f32>,
    /// Multiplier applied to config-derived shape dimensions for this body.
    /// Ignored when [`Self::shape`] is an absolute [`JointShapeOverride`].
    pub radius_scale: Option<f32>,
    /// Absolute shape override for this body.
    pub shape: Option<JointShapeOverride>,
    /// Angular limit range in radians `(min_angle, max_angle)`.
    /// When set, replaces `RagdollConfig` min/max for constraints touching
    /// this joint as the child joint.
    pub angular_limit: Option<(f32, f32)>,
    /// Local bone axis in the child body local space. When set, replaces the
    /// default local +Y axis used for angular-limit axis construction.
    /// The parent-side axis is derived from this same world direction.
    pub local_axis: Option<Vec3>,
    /// When set, forces this joint body motion type (`true` = kinematic,
    /// `false` = dynamic), overriding `RagdollConfig::pin_root` for that joint.
    pub kinematic: Option<bool>,
}

impl JointRagdollOverride {
    /// Validate override values independently of skeleton/config context.
    pub fn validate(&self) -> Result<(), RagdollError> {
        if let Some(scale) = self.mass_scale {
            ensure_finite_positive(scale, "joint_override.mass_scale")?;
            if !(0.0001..=1_000_000.0).contains(&scale) {
                return Err(RagdollError::InvalidConfig(
                    "joint override mass_scale out of range",
                ));
            }
        }
        if let Some(scale) = self.radius_scale {
            ensure_finite_positive(scale, "joint_override.radius_scale")?;
            if !(0.0001..=1_000_000.0).contains(&scale) {
                return Err(RagdollError::InvalidConfig(
                    "joint override radius_scale out of range",
                ));
            }
        }
        if let Some(shape) = &self.shape {
            shape.validate()?;
        }
        if let Some((min_angle, max_angle)) = self.angular_limit {
            if !min_angle.is_finite() || !max_angle.is_finite() {
                return Err(RagdollError::NonFinite("joint_override.angular_limit"));
            }
            if min_angle < 0.0 || max_angle > PI || min_angle > max_angle {
                return Err(RagdollError::InvalidConfig(
                    "joint override angular limit range is invalid",
                ));
            }
        }
        if let Some(axis) = self.local_axis {
            ensure_finite_vec3(axis, "joint_override.local_axis")?;
            let len_sq = vec3_len_sq(axis);
            if !len_sq.is_finite() || len_sq <= 1.0e-12 {
                return Err(RagdollError::InvalidConfig(
                    "joint override local_axis must be non-zero",
                ));
            }
        }
        Ok(())
    }
}

/// Errors returned by ragdoll construction and operations.
#[derive(Clone, Debug, PartialEq)]
pub enum RagdollError {
    /// Skeleton failed validation or is incompatible.
    InvalidSkeleton(SkeletonError),
    /// Skeleton has no joints.
    EmptySkeleton,
    /// Skeleton exceeds the supported ragdoll joint limit.
    TooManyJoints {
        /// Joint count encountered.
        count: usize,
    },
    /// A numeric input was NaN/infinite or out of range.
    NonFinite(&'static str),
    /// Configuration is invalid.
    InvalidConfig(&'static str),
    /// Pose does not match the skeleton.
    PoseMismatch,
    /// A motor->physics conversion failed.
    InvalidPoseTransform {
        /// Joint index.
        joint: usize,
        /// Source GA error.
        source: GaError,
    },
    /// Generated coordinate/shape is outside supported limits.
    LimitExceeded(&'static str),
    /// Joint index is not part of the ragdoll.
    UnknownJoint(usize),
    /// A per-joint override references an unknown joint index.
    UnknownJointOverride(usize),
    /// A per-joint override is invalid for a specific joint.
    InvalidJointOverride {
        /// Joint index.
        joint: usize,
        /// Reason.
        reason: &'static str,
    },
    /// State does not match the ragdoll structure.
    StateMismatch(&'static str),
    /// A state field is invalid.
    InvalidState(&'static str),
    /// OGON payload is malformed or violates the ragdoll schema.
    InvalidOgon(String),
    /// JSON is not accepted by this OGON codec.
    JsonNotAllowed,
    /// OGON payload exceeds the configured size limit.
    OgonTooLarge {
        /// Actual size in bytes.
        size: usize,
        /// Configured limit in bytes.
        limit: usize,
    },
    /// OGON parser/serializer error.
    Ogon(OgonError),
    /// Underlying physics world returned an error.
    Physics(PhysicsError),
}

impl fmt::Display for RagdollError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSkeleton(err) => write!(f, "invalid skeleton: {err}"),
            Self::EmptySkeleton => f.write_str("skeleton has no joints"),
            Self::TooManyJoints { count } => {
                write!(f, "skeleton joint count {count} exceeds ragdoll limit")
            }
            Self::NonFinite(name) => write!(f, "non-finite or invalid value: {name}"),
            Self::InvalidConfig(msg) => write!(f, "invalid ragdoll config: {msg}"),
            Self::PoseMismatch => f.write_str("pose does not match skeleton joint count"),
            Self::InvalidPoseTransform { joint, source } => {
                write!(f, "invalid pose transform for joint {joint}: {source}")
            }
            Self::LimitExceeded(msg) => write!(f, "ragdoll limit exceeded: {msg}"),
            Self::UnknownJoint(index) => write!(f, "unknown ragdoll joint index {index}"),
            Self::UnknownJointOverride(index) => {
                write!(f, "unknown joint index {index} in ragdoll override")
            }
            Self::InvalidJointOverride { joint, reason } => {
                write!(f, "invalid ragdoll override for joint {joint}: {reason}")
            }
            Self::StateMismatch(msg) => write!(f, "ragdoll state mismatch: {msg}"),
            Self::InvalidState(msg) => write!(f, "invalid ragdoll state: {msg}"),
            Self::InvalidOgon(msg) => write!(f, "invalid ragdoll OGON: {msg}"),
            Self::JsonNotAllowed => f.write_str("JSON is not accepted by the ragdoll OGON codec"),
            Self::OgonTooLarge { size, limit } => {
                write!(
                    f,
                    "ragdoll OGON payload is too large: {size} bytes (limit {limit})"
                )
            }
            Self::Ogon(err) => write!(f, "ragdoll OGON error: {err}"),
            Self::Physics(err) => write!(f, "physics error: {err}"),
        }
    }
}

impl std::error::Error for RagdollError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidSkeleton(err) => Some(err),
            Self::InvalidPoseTransform { source, .. } => Some(source),
            Self::Ogon(err) => Some(err),
            Self::Physics(err) => Some(err),
            _ => None,
        }
    }
}

impl From<PhysicsError> for RagdollError {
    fn from(value: PhysicsError) -> Self {
        Self::Physics(value)
    }
}

impl From<SkeletonError> for RagdollError {
    fn from(value: SkeletonError) -> Self {
        Self::InvalidSkeleton(value)
    }
}

impl From<OgonError> for RagdollError {
    fn from(value: OgonError) -> Self {
        Self::Ogon(value)
    }
}

/// Mapping between a skeleton joint and its physics body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RagdollPart {
    /// Skeleton joint index.
    pub joint_index: usize,
    /// Physics body handle.
    pub body: BodyHandle,
    /// Shape used for the body.
    pub shape: Shape,
}

/// Snapshot of one ragdoll body state, keyed by skeleton joint index.
#[derive(Clone, Debug, PartialEq)]
pub struct RagdollBodyState {
    /// Skeleton joint index this body belongs to.
    pub joint_index: usize,
    /// World-space position.
    pub position: Vec3,
    /// World-space orientation quaternion `[x, y, z, w]`.
    pub orientation: Quat,
    /// Linear velocity.
    pub linear_velocity: Vec3,
    /// Angular velocity.
    pub angular_velocity: Vec3,
    /// Body mass (kg-equivalent). For dynamic bodies must be in range.
    pub mass: f32,
    /// Restitution coefficient.
    pub restitution: f32,
    /// Friction coefficient.
    pub friction: f32,
    /// Linear damping.
    pub linear_damping: f32,
    /// Angular damping.
    pub angular_damping: f32,
    /// Collision shape.
    pub shape: Shape,
    /// Motion type.
    pub motion: BodyMotion,
}

/// Serializable snapshot of a [`Ragdoll`] simulation state.
#[derive(Clone, Debug, PartialEq)]
pub struct RagdollState {
    /// Root joint index, if any.
    pub root_joint: Option<usize>,
    /// Per-joint body states in deterministic joint order.
    pub bodies: Vec<RagdollBodyState>,
}

pub const RAGDOLL_CONFIG_OGON_FORMAT: &str = "3tone.physics.ragdoll";
pub const RAGDOLL_STATE_OGON_FORMAT: &str = "3tone.physics.ragdoll_state";
pub const RAGDOLL_OGON_SCHEMA: &str = "1";
const RAGDOLL_CONFIG_OGON_NODE_TYPE: &str = "RagdollConfig";
const RAGDOLL_CONFIG_OGON_NODE_ID: &str = "ragdoll_config";
const RAGDOLL_STATE_OGON_NODE_TYPE: &str = "RagdollState";
const RAGDOLL_STATE_OGON_NODE_ID: &str = "ragdoll_state";
const MAX_RAGDOLL_OGON_BYTES: usize = 2 * 1024 * 1024;

/// A ragdoll built from a skeleton/pose.
///
/// The world owns the simulated bodies/constraints; parts provide the stable
/// joint-to-body mapping.
#[derive(Clone, Debug, PartialEq)]
pub struct Ragdoll {
    world: PhysicsWorld,
    parts: Vec<RagdollPart>,
    constraints: Vec<ConstraintHandle>,
    root_joint: Option<usize>,
    overrides: BTreeMap<usize, JointRagdollOverride>,
}

impl Ragdoll {
    /// Build a ragdoll from a validated skeleton and a matching pose.
    ///
    /// Transactional: on any error no partial ragdoll is returned.
    pub fn from_skeleton(
        skeleton: &SkeletonAsset,
        pose: &Pose,
        config: &RagdollConfig,
        world_config: Option<WorldConfig>,
    ) -> Result<Self, RagdollError> {
        let empty: BTreeMap<usize, JointRagdollOverride> = BTreeMap::new();
        Self::from_skeleton_with_overrides(skeleton, pose, config, world_config, &empty)
    }

    /// Build a ragdoll with per-joint overrides.
    ///
    /// Overrides are keyed by skeleton joint index. Unknown indices, invalid
    /// override values, or override-derived shapes/masses outside limits produce
    /// typed errors. The operation is transactional: on any error no partial
    /// ragdoll/world is returned.
    pub fn from_skeleton_with_overrides(
        skeleton: &SkeletonAsset,
        pose: &Pose,
        config: &RagdollConfig,
        world_config: Option<WorldConfig>,
        overrides: &BTreeMap<usize, JointRagdollOverride>,
    ) -> Result<Self, RagdollError> {
        let (joint_count, max_constraints) = validate_skeleton_inputs(skeleton, pose, config)?;
        validate_joint_overrides(overrides, joint_count, config)?;
        let mut world = PhysicsWorld::new(world_config.unwrap_or_default())?;
        let spawned = spawn_ragdoll_parts(&mut world, pose, config, joint_count, overrides)?;
        let mut constraints: Vec<ConstraintHandle> = Vec::with_capacity(max_constraints);
        connect_ragdoll_joints(
            skeleton,
            config,
            overrides,
            &mut world,
            &spawned,
            &mut constraints,
        )?;

        Ok(Self {
            world,
            parts: spawned.parts,
            constraints,
            root_joint: if joint_count > 0 { Some(0) } else { None },
            overrides: overrides.clone(),
        })
    }

    /// Borrow the underlying physics world.
    #[must_use]
    pub fn world(&self) -> &PhysicsWorld {
        &self.world
    }

    /// Mutably borrow the underlying physics world.
    pub fn world_mut(&mut self) -> &mut PhysicsWorld {
        &mut self.world
    }

    /// Parts in deterministic joint order.
    #[must_use]
    pub fn parts(&self) -> &[RagdollPart] {
        &self.parts
    }

    /// Constraint handles created by this ragdoll.
    #[must_use]
    pub fn constraints(&self) -> &[ConstraintHandle] {
        &self.constraints
    }

    /// Per-joint overrides used to build this ragdoll.
    #[must_use]
    pub fn joint_overrides(&self) -> &BTreeMap<usize, JointRagdollOverride> {
        &self.overrides
    }

    /// Root joint index, if present.
    #[must_use]
    pub fn root_joint(&self) -> Option<usize> {
        self.root_joint
    }

    /// Number of parts.
    #[must_use]
    pub fn len(&self) -> usize {
        self.parts.len()
    }

    /// Whether the ragdoll has no parts.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }

    /// Step the world by `dt` seconds.
    pub fn step(&mut self, dt: f32) -> Result<StepReport, RagdollError> {
        Ok(self.world.step(dt)?)
    }

    /// Step the world by the configured fixed dt.
    pub fn step_fixed(&mut self) -> Result<StepReport, RagdollError> {
        Ok(self.world.step_fixed()?)
    }

    /// Get body position for a joint index.
    pub fn joint_position(&self, joint_index: usize) -> Result<Vec3, RagdollError> {
        let part = self.part_for_joint(joint_index)?;
        let body = self
            .world
            .body(part.body)
            .ok_or(RagdollError::Physics(PhysicsError::UnknownBody(part.body)))?;
        Ok(body.position())
    }

    /// Alias for [`Self::joint_position`].
    pub fn body_position(&self, joint_index: usize) -> Result<Vec3, RagdollError> {
        self.joint_position(joint_index)
    }

    /// Get the physics body handle for a joint index.
    pub fn body_handle(&self, joint_index: usize) -> Result<BodyHandle, RagdollError> {
        Ok(self.part_for_joint(joint_index)?.body)
    }

    /// Get body orientation for a joint index.
    pub fn joint_orientation(&self, joint_index: usize) -> Result<Quat, RagdollError> {
        let part = self.part_for_joint(joint_index)?;
        let body = self
            .world
            .body(part.body)
            .ok_or(RagdollError::Physics(PhysicsError::UnknownBody(part.body)))?;
        Ok(body.orientation())
    }

    /// Get body linear velocity for a joint index.
    pub fn joint_linear_velocity(&self, joint_index: usize) -> Result<Vec3, RagdollError> {
        let part = self.part_for_joint(joint_index)?;
        let body = self
            .world
            .body(part.body)
            .ok_or(RagdollError::Physics(PhysicsError::UnknownBody(part.body)))?;
        Ok(body.linear_velocity())
    }

    /// Apply a central impulse to a joint body.
    pub fn apply_impulse_to_joint(
        &mut self,
        joint_index: usize,
        impulse: Vec3,
    ) -> Result<(), RagdollError> {
        ensure_finite_vec3(impulse, "impulse")?;
        ensure_vec3_magnitude(impulse, MAX_JOINT_IMPULSE, "impulse")?;
        let part = self.part_for_joint(joint_index)?;
        self.world.apply_central_impulse(part.body, impulse)?;
        Ok(())
    }

    /// Apply an impulse at a world point to a joint body.
    pub fn apply_impulse_at_point(
        &mut self,
        joint_index: usize,
        impulse: Vec3,
        world_point: Vec3,
    ) -> Result<(), RagdollError> {
        ensure_finite_vec3(impulse, "impulse")?;
        ensure_vec3_magnitude(impulse, MAX_JOINT_IMPULSE, "impulse")?;
        ensure_finite_vec3(world_point, "world_point")?;
        ensure_vec3_abs(world_point, MAX_RAGDOLL_COORDINATE, "world_point")?;
        let part = self.part_for_joint(joint_index)?;
        self.world.apply_impulse(part.body, impulse, world_point)?;
        Ok(())
    }

    /// Return `true` when all dynamic bodies are below the given linear/angular
    /// speed thresholds.
    pub fn is_settled(
        &self,
        linear_threshold: f32,
        angular_threshold: f32,
    ) -> Result<bool, RagdollError> {
        ensure_finite_non_negative(linear_threshold, "linear_threshold")?;
        ensure_finite_non_negative(angular_threshold, "angular_threshold")?;
        let lin_sq = linear_threshold * linear_threshold;
        let ang_sq = angular_threshold * angular_threshold;
        for part in &self.parts {
            let body = self
                .world
                .body(part.body)
                .ok_or(RagdollError::Physics(PhysicsError::UnknownBody(part.body)))?;
            if !body.is_dynamic() {
                continue;
            }
            if vec3_len_sq(body.linear_velocity()) > lin_sq {
                return Ok(false);
            }
            if vec3_len_sq(body.angular_velocity()) > ang_sq {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Reset all ragdoll bodies to the given pose and zero velocities.
    ///
    /// Transactional: validates inputs and builds a replacement world before
    /// mutating `self`. Preserves per-joint overrides that were used to build
    /// this ragdoll.
    pub fn reset_to_pose(
        &mut self,
        skeleton: &SkeletonAsset,
        pose: &Pose,
        config: &RagdollConfig,
    ) -> Result<(), RagdollError> {
        skeleton.validate()?;
        config.validate()?;
        let joint_count = skeleton.len();
        if joint_count != self.parts.len() {
            return Err(RagdollError::PoseMismatch);
        }
        if pose.world().len() != joint_count || pose.local().len() != joint_count {
            return Err(RagdollError::PoseMismatch);
        }
        let overrides = self.overrides.clone();
        // Build replacement first (transactional). Preserves current world config
        // and per-joint overrides.
        let mut rebuilt = Self::from_skeleton_with_overrides(
            skeleton,
            pose,
            config,
            Some(self.world.config().clone()),
            &overrides,
        )?;
        std::mem::swap(&mut self.world, &mut rebuilt.world);
        std::mem::swap(&mut self.parts, &mut rebuilt.parts);
        std::mem::swap(&mut self.constraints, &mut rebuilt.constraints);
        self.root_joint = rebuilt.root_joint;
        // overrides unchanged (same map) but keep explicit for clarity.
        self.overrides = overrides;
        Ok(())
    }

    /// Set the root body to kinematic/static-like behavior by zeroing velocities.
    ///
    /// Note: physics motion type is fixed at construction; this helper provides a
    /// safe control surface by zeroing root motion. For true kinematic root,
    /// build with `RagdollConfig { pin_root: true, .. }`.
    pub fn freeze_root(&mut self) -> Result<(), RagdollError> {
        let root = self.root_part()?;
        self.world.set_linear_velocity(root.body, [0.0, 0.0, 0.0])?;
        self.world
            .set_angular_velocity(root.body, [0.0, 0.0, 0.0])?;
        Ok(())
    }

    fn root_part(&self) -> Result<RagdollPart, RagdollError> {
        let index = self.root_joint.ok_or(RagdollError::EmptySkeleton)?;
        self.part_for_joint(index).copied()
    }

    fn part_for_joint(&self, joint_index: usize) -> Result<&RagdollPart, RagdollError> {
        self.parts
            .iter()
            .find(|part| part.joint_index == joint_index)
            .ok_or(RagdollError::UnknownJoint(joint_index))
    }
}
impl RagdollConfig {
    /// Serialize this config (with no per-joint overrides) to a strict schema-1 OGON document.
    pub fn to_ogon_document(&self) -> Result<OgonDocument, RagdollError> {
        self.to_ogon_document_with_overrides(&BTreeMap::new())
    }

    /// Serialize this config and per-joint overrides to a strict schema-1 OGON document.
    pub fn to_ogon_document_with_overrides(
        &self,
        overrides: &BTreeMap<usize, JointRagdollOverride>,
    ) -> Result<OgonDocument, RagdollError> {
        self.validate()?;
        validate_joint_overrides_for_config(self, overrides)?;
        let mut custom = BTreeMap::new();
        custom.insert("format".to_owned(), RAGDOLL_CONFIG_OGON_FORMAT.to_owned());
        custom.insert("schema".to_owned(), RAGDOLL_OGON_SCHEMA.to_owned());
        let mut node = OgonNode::new(RAGDOLL_CONFIG_OGON_NODE_TYPE, RAGDOLL_CONFIG_OGON_NODE_ID);
        node.attributes.insert(
            "shape".to_owned(),
            OgonValue::String(shape_kind_name(self.shape).to_owned()),
        );
        node.attributes.insert(
            "mass_per_joint".to_owned(),
            ogon_f32(self.mass_per_joint, "mass_per_joint")?,
        );
        node.attributes
            .insert("radius".to_owned(), ogon_f32(self.radius, "radius")?);
        node.attributes.insert(
            "half_height".to_owned(),
            ogon_f32(self.half_height, "half_height")?,
        );
        node.attributes
            .insert("scale".to_owned(), ogon_f32(self.scale, "scale")?);
        node.attributes.insert(
            "linear_damping".to_owned(),
            ogon_f32(self.linear_damping, "linear_damping")?,
        );
        node.attributes.insert(
            "angular_damping".to_owned(),
            ogon_f32(self.angular_damping, "angular_damping")?,
        );
        node.attributes.insert(
            "restitution".to_owned(),
            ogon_f32(self.restitution, "restitution")?,
        );
        node.attributes
            .insert("friction".to_owned(), ogon_f32(self.friction, "friction")?);
        node.attributes.insert(
            "min_angle".to_owned(),
            ogon_f32(self.min_angle, "min_angle")?,
        );
        node.attributes.insert(
            "max_angle".to_owned(),
            ogon_f32(self.max_angle, "max_angle")?,
        );
        node.attributes
            .insert("pin_root".to_owned(), OgonValue::Bool(self.pin_root));
        node.attributes
            .insert("overrides".to_owned(), encode_overrides(overrides)?);

        let mut document = OgonDocument::new();
        document.metadata = OgonMetadata {
            version: Some(OGON_VERSION.to_owned()),
            author: None,
            description: None,
            custom,
        };
        document.graph.add_node(node).map_err(RagdollError::Ogon)?;
        Ok(document)
    }

    /// Parse a strict schema-1 OGON config document (overrides must be empty/defaulted by helper).
    pub fn from_ogon_document(document: &OgonDocument) -> Result<Self, RagdollError> {
        Ok(Self::from_ogon_document_with_overrides(document)?.0)
    }

    /// Parse a strict schema-1 OGON config document and its per-joint overrides.
    pub fn from_ogon_document_with_overrides(
        document: &OgonDocument,
    ) -> Result<(Self, BTreeMap<usize, JointRagdollOverride>), RagdollError> {
        validate_ogon_metadata(&document.metadata, RAGDOLL_CONFIG_OGON_FORMAT)?;
        if !document.schemas.is_empty() {
            return Err(invalid_ogon(
                "ragdoll config OGON document must not contain schemas",
            ));
        }
        if !document.graph.edges.is_empty() {
            return Err(invalid_ogon(
                "ragdoll config OGON document must not contain edges",
            ));
        }
        if document.graph.nodes.len() != 1 {
            return Err(invalid_ogon(
                "ragdoll config OGON document must contain exactly one node",
            ));
        }
        let node = document
            .graph
            .nodes
            .first()
            .ok_or_else(|| invalid_ogon("ragdoll config OGON document is missing node"))?;
        if node.type_name != RAGDOLL_CONFIG_OGON_NODE_TYPE {
            return Err(invalid_ogon(format!(
                "ragdoll config OGON node type must be {RAGDOLL_CONFIG_OGON_NODE_TYPE:?}"
            )));
        }
        if node.id != RAGDOLL_CONFIG_OGON_NODE_ID {
            return Err(invalid_ogon(format!(
                "ragdoll config OGON node id must be {RAGDOLL_CONFIG_OGON_NODE_ID:?}"
            )));
        }
        if !node.tags.is_empty() {
            return Err(invalid_ogon("ragdoll config OGON node must not have tags"));
        }
        let allowed = [
            "shape",
            "mass_per_joint",
            "radius",
            "half_height",
            "scale",
            "linear_damping",
            "angular_damping",
            "restitution",
            "friction",
            "min_angle",
            "max_angle",
            "pin_root",
            "overrides",
        ];
        ensure_only_keys(&node.attributes, &allowed, "ragdoll config OGON node")?;

        let shape = parse_shape_kind(expect_attr(&node.attributes, "shape")?)?;
        let mass_per_joint = expect_f32(
            expect_attr(&node.attributes, "mass_per_joint")?,
            "mass_per_joint",
        )?;
        let radius = expect_f32(expect_attr(&node.attributes, "radius")?, "radius")?;
        let half_height = expect_f32(expect_attr(&node.attributes, "half_height")?, "half_height")?;
        let scale = expect_f32(expect_attr(&node.attributes, "scale")?, "scale")?;
        let linear_damping = expect_f32(
            expect_attr(&node.attributes, "linear_damping")?,
            "linear_damping",
        )?;
        let angular_damping = expect_f32(
            expect_attr(&node.attributes, "angular_damping")?,
            "angular_damping",
        )?;
        let restitution = expect_f32(expect_attr(&node.attributes, "restitution")?, "restitution")?;
        let friction = expect_f32(expect_attr(&node.attributes, "friction")?, "friction")?;
        let min_angle = expect_f32(expect_attr(&node.attributes, "min_angle")?, "min_angle")?;
        let max_angle = expect_f32(expect_attr(&node.attributes, "max_angle")?, "max_angle")?;
        let pin_root = expect_bool(expect_attr(&node.attributes, "pin_root")?, "pin_root")?;
        let overrides = decode_overrides(expect_attr(&node.attributes, "overrides")?)?;

        let config = Self {
            shape,
            mass_per_joint,
            radius,
            half_height,
            scale,
            linear_damping,
            angular_damping,
            restitution,
            friction,
            min_angle,
            max_angle,
            pin_root,
        };
        config.validate()?;
        validate_joint_overrides_for_config(&config, &overrides)?;
        Ok((config, overrides))
    }

    /// Serialize this config to a canonical deterministic OGON string.
    pub fn to_ogon_string(&self) -> Result<String, RagdollError> {
        self.to_ogon_string_with_overrides(&BTreeMap::new())
    }

    /// Serialize this config and overrides to a canonical deterministic OGON string.
    pub fn to_ogon_string_with_overrides(
        &self,
        overrides: &BTreeMap<usize, JointRagdollOverride>,
    ) -> Result<String, RagdollError> {
        let document = self.to_ogon_document_with_overrides(overrides)?;
        let text = document.to_ogon().map_err(RagdollError::Ogon)?;
        if text.len() > MAX_RAGDOLL_OGON_BYTES {
            return Err(RagdollError::OgonTooLarge {
                size: text.len(),
                limit: MAX_RAGDOLL_OGON_BYTES,
            });
        }
        Ok(text)
    }

    /// Parse a strict schema-1 OGON string into a config.
    pub fn from_ogon_str(text: &str) -> Result<Self, RagdollError> {
        Ok(Self::from_ogon_str_with_overrides(text)?.0)
    }

    /// Parse a strict schema-1 OGON string into a config and overrides.
    pub fn from_ogon_str_with_overrides(
        text: &str,
    ) -> Result<(Self, BTreeMap<usize, JointRagdollOverride>), RagdollError> {
        if text.len() > MAX_RAGDOLL_OGON_BYTES {
            return Err(RagdollError::OgonTooLarge {
                size: text.len(),
                limit: MAX_RAGDOLL_OGON_BYTES,
            });
        }
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(invalid_ogon("ragdoll OGON is empty"));
        }
        if trimmed.starts_with('{') || trimmed.starts_with('[') {
            return Err(RagdollError::JsonNotAllowed);
        }
        let document = OgonDocument::parse(text).map_err(RagdollError::Ogon)?;
        Self::from_ogon_document_with_overrides(&document)
    }
}

impl RagdollState {
    /// Validate the state snapshot.
    pub fn validate(&self) -> Result<(), RagdollError> {
        if self.bodies.len() > MAX_RAGDOLL_PARTS {
            return Err(RagdollError::LimitExceeded(
                "state body count exceeds limit",
            ));
        }
        let mut seen = BTreeMap::new();
        for (index, body) in self.bodies.iter().enumerate() {
            if body.joint_index >= MAX_RAGDOLL_PARTS {
                return Err(RagdollError::InvalidState("joint_index exceeds limit"));
            }
            if seen.insert(body.joint_index, index).is_some() {
                return Err(RagdollError::InvalidState("duplicate joint_index in state"));
            }
            validate_body_state(body)?;
        }
        match self.root_joint {
            Some(root) => {
                if !seen.contains_key(&root) {
                    return Err(RagdollError::InvalidState(
                        "root_joint is not present in state bodies",
                    ));
                }
            }
            None => {
                if !self.bodies.is_empty() {
                    return Err(RagdollError::InvalidState(
                        "non-empty state must declare root_joint",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Serialize this state to a strict schema-1 OGON document.
    pub fn to_ogon_document(&self) -> Result<OgonDocument, RagdollError> {
        self.validate()?;
        let mut custom = BTreeMap::new();
        custom.insert("format".to_owned(), RAGDOLL_STATE_OGON_FORMAT.to_owned());
        custom.insert("schema".to_owned(), RAGDOLL_OGON_SCHEMA.to_owned());
        let mut node = OgonNode::new(RAGDOLL_STATE_OGON_NODE_TYPE, RAGDOLL_STATE_OGON_NODE_ID);
        node.attributes.insert(
            "root_joint".to_owned(),
            match self.root_joint {
                Some(v) => ogon_usize(v, "root_joint")?,
                None => OgonValue::Null,
            },
        );
        let mut bodies = Vec::with_capacity(self.bodies.len());
        for body in &self.bodies {
            bodies.push(encode_body_state(body)?);
        }
        node.attributes
            .insert("bodies".to_owned(), OgonValue::Array(bodies));

        let mut document = OgonDocument::new();
        document.metadata = OgonMetadata {
            version: Some(OGON_VERSION.to_owned()),
            author: None,
            description: None,
            custom,
        };
        document.graph.add_node(node).map_err(RagdollError::Ogon)?;
        Ok(document)
    }

    /// Parse a strict schema-1 OGON state document.
    pub fn from_ogon_document(document: &OgonDocument) -> Result<Self, RagdollError> {
        validate_ogon_metadata(&document.metadata, RAGDOLL_STATE_OGON_FORMAT)?;
        if !document.schemas.is_empty() {
            return Err(invalid_ogon(
                "ragdoll state OGON document must not contain schemas",
            ));
        }
        if !document.graph.edges.is_empty() {
            return Err(invalid_ogon(
                "ragdoll state OGON document must not contain edges",
            ));
        }
        if document.graph.nodes.len() != 1 {
            return Err(invalid_ogon(
                "ragdoll state OGON document must contain exactly one node",
            ));
        }
        let node = document
            .graph
            .nodes
            .first()
            .ok_or_else(|| invalid_ogon("ragdoll state OGON document is missing node"))?;
        if node.type_name != RAGDOLL_STATE_OGON_NODE_TYPE {
            return Err(invalid_ogon(format!(
                "ragdoll state OGON node type must be {RAGDOLL_STATE_OGON_NODE_TYPE:?}"
            )));
        }
        if node.id != RAGDOLL_STATE_OGON_NODE_ID {
            return Err(invalid_ogon(format!(
                "ragdoll state OGON node id must be {RAGDOLL_STATE_OGON_NODE_ID:?}"
            )));
        }
        if !node.tags.is_empty() {
            return Err(invalid_ogon("ragdoll state OGON node must not have tags"));
        }
        ensure_only_keys(
            &node.attributes,
            &["root_joint", "bodies"],
            "ragdoll state OGON node",
        )?;

        let root_joint = match expect_attr(&node.attributes, "root_joint")? {
            OgonValue::Null => None,
            v @ (OgonValue::Int(_) | OgonValue::Float(_)) => {
                Some(expect_usize_number(v, "root_joint")?)
            }
            _ => {
                return Err(invalid_ogon(
                    "ragdoll state root_joint must be integer or null",
                ))
            }
        };
        let bodies_value = expect_attr(&node.attributes, "bodies")?;
        let OgonValue::Array(items) = bodies_value else {
            return Err(invalid_ogon("ragdoll state bodies must be an array"));
        };
        if items.len() > MAX_RAGDOLL_PARTS {
            return Err(RagdollError::LimitExceeded(
                "state body count exceeds limit",
            ));
        }
        let mut bodies = Vec::with_capacity(items.len());
        for item in items {
            bodies.push(decode_body_state(item)?);
        }
        let state = Self { root_joint, bodies };
        state.validate()?;
        Ok(state)
    }

    /// Serialize this state to a canonical deterministic OGON string.
    pub fn to_ogon_string(&self) -> Result<String, RagdollError> {
        let document = self.to_ogon_document()?;
        let text = document.to_ogon().map_err(RagdollError::Ogon)?;
        if text.len() > MAX_RAGDOLL_OGON_BYTES {
            return Err(RagdollError::OgonTooLarge {
                size: text.len(),
                limit: MAX_RAGDOLL_OGON_BYTES,
            });
        }
        Ok(text)
    }

    /// Parse a strict schema-1 OGON string into a state snapshot.
    pub fn from_ogon_str(text: &str) -> Result<Self, RagdollError> {
        if text.len() > MAX_RAGDOLL_OGON_BYTES {
            return Err(RagdollError::OgonTooLarge {
                size: text.len(),
                limit: MAX_RAGDOLL_OGON_BYTES,
            });
        }
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(invalid_ogon("ragdoll state OGON is empty"));
        }
        if trimmed.starts_with('{') || trimmed.starts_with('[') {
            return Err(RagdollError::JsonNotAllowed);
        }
        let document = OgonDocument::parse(text).map_err(RagdollError::Ogon)?;
        Self::from_ogon_document(&document)
    }
}

impl Ragdoll {
    /// Snapshot the current simulation state.
    ///
    /// The snapshot is keyed by skeleton joint index and contains body
    /// transforms, velocities, and material/shape/motion properties needed for
    /// deterministic restoration.
    pub fn snapshot_state(&self) -> Result<RagdollState, RagdollError> {
        let mut bodies = Vec::with_capacity(self.parts.len());
        for part in &self.parts {
            let body = self
                .world
                .body(part.body)
                .ok_or(RagdollError::Physics(PhysicsError::UnknownBody(part.body)))?;
            bodies.push(RagdollBodyState {
                joint_index: part.joint_index,
                position: body.position(),
                orientation: body.orientation(),
                linear_velocity: body.linear_velocity(),
                angular_velocity: body.angular_velocity(),
                mass: body.mass(),
                restitution: body.restitution(),
                friction: body.friction(),
                linear_damping: body.linear_damping(),
                angular_damping: body.angular_damping(),
                shape: body.shape(),
                motion: body.motion(),
            });
        }
        let state = RagdollState {
            root_joint: self.root_joint,
            bodies,
        };
        state.validate()?;
        Ok(state)
    }

    /// Restore a previously captured state into this ragdoll.
    ///
    /// Transactional: validates the state and rebuilds a replacement world
    /// before mutating `self`. The joint-to-part mapping and handle values are
    /// preserved (bodies/constraints are recreated in the same deterministic
    /// order).
    pub fn restore_state(&mut self, state: &RagdollState) -> Result<(), RagdollError> {
        state.validate()?;
        if state.bodies.len() != self.parts.len() {
            return Err(RagdollError::StateMismatch(
                "state body count does not match ragdoll",
            ));
        }
        if state.root_joint != self.root_joint {
            return Err(RagdollError::StateMismatch(
                "root_joint does not match ragdoll",
            ));
        }

        // Build lookup by joint index and validate exact mapping.
        let mut by_joint: BTreeMap<usize, &RagdollBodyState> = BTreeMap::new();
        for body in &state.bodies {
            if by_joint.insert(body.joint_index, body).is_some() {
                return Err(RagdollError::InvalidState("duplicate joint_index in state"));
            }
        }
        for part in &self.parts {
            if !by_joint.contains_key(&part.joint_index) {
                return Err(RagdollError::StateMismatch(
                    "state is missing a ragdoll joint",
                ));
            }
        }
        if by_joint.len() != self.parts.len() {
            return Err(RagdollError::StateMismatch(
                "state joint set does not match ragdoll",
            ));
        }

        // Capture constraint descriptors from current world before mutation.
        let mut constraint_descs: Vec<ConstraintDesc> = Vec::with_capacity(self.constraints.len());
        for handle in &self.constraints {
            let c = self.world.constraint(*handle).ok_or(RagdollError::Physics(
                PhysicsError::UnknownConstraint(*handle),
            ))?;
            constraint_descs.push(ConstraintDesc {
                kind: c.kind(),
                body_a: c.body_a(),
                body_b: c.body_b(),
                anchor_a: c.anchor_a(),
                anchor_b: c.anchor_b(),
            });
        }

        // Build replacement world transactionally.
        let mut world = PhysicsWorld::new(self.world.config().clone())?;
        let mut parts: Vec<RagdollPart> = Vec::with_capacity(self.parts.len());
        for part in &self.parts {
            let saved = by_joint
                .get(&part.joint_index)
                .ok_or(RagdollError::StateMismatch(
                    "state is missing a ragdoll joint",
                ))?;
            // Validate shape/motion/mass consistency for this body.
            let desc = body_desc_from_state(saved)?;
            let handle = world.add_body(desc)?;
            parts.push(RagdollPart {
                joint_index: part.joint_index,
                body: handle,
                shape: saved.shape,
            });
        }
        let mut constraints: Vec<ConstraintHandle> = Vec::with_capacity(constraint_descs.len());
        for desc in constraint_descs {
            let h = world.add_constraint(desc)?;
            constraints.push(h);
        }

        // Commit.
        self.world = world;
        self.parts = parts;
        self.constraints = constraints;
        Ok(())
    }

    /// Save the ragdoll config+overrides and current state as OGON strings.
    pub fn save_to_ogon(&self, config: &RagdollConfig) -> Result<(String, String), RagdollError> {
        let config_ogon = config.to_ogon_string_with_overrides(&self.overrides)?;
        let state_ogon = self.snapshot_state()?.to_ogon_string()?;
        Ok((config_ogon, state_ogon))
    }

    /// Load a ragdoll from OGON config+overrides and OGON state.
    ///
    /// The skeleton/pose are required to build the structural ragdoll; the state
    /// is then restored transactionally. This validates both OGON payloads and
    /// the restored state.
    pub fn load_from_ogon(
        skeleton: &SkeletonAsset,
        pose: &Pose,
        config_ogon: &str,
        state_ogon: &str,
        world_config: Option<WorldConfig>,
    ) -> Result<Self, RagdollError> {
        let (config, overrides) = RagdollConfig::from_ogon_str_with_overrides(config_ogon)?;
        let state = RagdollState::from_ogon_str(state_ogon)?;
        let mut ragdoll =
            Self::from_skeleton_with_overrides(skeleton, pose, &config, world_config, &overrides)?;
        ragdoll.restore_state(&state)?;
        Ok(ragdoll)
    }
}

fn invalid_ogon(message: impl Into<String>) -> RagdollError {
    RagdollError::InvalidOgon(message.into())
}

fn validate_ogon_metadata(
    metadata: &OgonMetadata,
    expected_format: &str,
) -> Result<(), RagdollError> {
    match metadata.version.as_deref() {
        Some(OGON_VERSION) => {}
        Some(other) => {
            return Err(invalid_ogon(format!(
                "unsupported OGON version {other:?}, expected {OGON_VERSION:?}"
            )))
        }
        None => return Err(invalid_ogon("missing OGON version metadata")),
    }
    let format = metadata
        .custom
        .get("format")
        .map(String::as_str)
        .ok_or_else(|| invalid_ogon("missing OGON format metadata"))?;
    if format != expected_format {
        return Err(invalid_ogon(format!(
            "unsupported OGON format {format:?}, expected {expected_format:?}"
        )));
    }
    let schema = metadata
        .custom
        .get("schema")
        .map(String::as_str)
        .ok_or_else(|| invalid_ogon("missing OGON schema metadata"))?;
    if schema != RAGDOLL_OGON_SCHEMA {
        return Err(invalid_ogon(format!(
            "unsupported OGON schema {schema:?}, expected {RAGDOLL_OGON_SCHEMA:?}"
        )));
    }
    // Strict: no unknown custom metadata keys.
    for key in metadata.custom.keys() {
        if key != "format" && key != "schema" {
            return Err(invalid_ogon(format!("unknown OGON metadata key {key:?}")));
        }
    }
    if metadata.author.is_some() || metadata.description.is_some() {
        return Err(invalid_ogon(
            "ragdoll OGON metadata author/description are not supported",
        ));
    }
    Ok(())
}

fn ensure_only_keys(
    map: &BTreeMap<String, OgonValue>,
    allowed: &[&str],
    context: &str,
) -> Result<(), RagdollError> {
    for key in map.keys() {
        if !allowed.iter().any(|a| a == &key.as_str()) {
            return Err(invalid_ogon(format!("unknown field {key:?} in {context}")));
        }
    }
    for key in allowed {
        if !map.contains_key(*key) {
            return Err(invalid_ogon(format!("missing field {key:?} in {context}")));
        }
    }
    Ok(())
}

fn expect_attr<'a>(
    map: &'a BTreeMap<String, OgonValue>,
    key: &str,
) -> Result<&'a OgonValue, RagdollError> {
    map.get(key)
        .ok_or_else(|| invalid_ogon(format!("missing field {key:?}")))
}

fn expect_f32(value: &OgonValue, name: &'static str) -> Result<f32, RagdollError> {
    let n = match value {
        OgonValue::Float(n) => *n,
        OgonValue::Int(n) => *n as f64,
        _ => return Err(invalid_ogon(format!("field {name:?} must be a number"))),
    };
    if !n.is_finite() {
        return Err(RagdollError::NonFinite(name));
    }
    let v = n as f32;
    if !v.is_finite() {
        return Err(RagdollError::NonFinite(name));
    }
    Ok(v)
}

fn expect_bool(value: &OgonValue, name: &str) -> Result<bool, RagdollError> {
    match value {
        OgonValue::Bool(v) => Ok(*v),
        _ => Err(invalid_ogon(format!("field {name:?} must be a bool"))),
    }
}

fn expect_usize_number(value: &OgonValue, name: &str) -> Result<usize, RagdollError> {
    let n: i64 = match value {
        OgonValue::Int(n) => *n,
        OgonValue::Float(n) => {
            if !n.is_finite() || n.fract() != 0.0 {
                return Err(invalid_ogon(format!(
                    "field {name:?} must be a non-negative integer"
                )));
            }
            if *n < 0.0 || *n > (i64::MAX as f64) {
                return Err(invalid_ogon(format!("field {name:?} is out of range")));
            }
            *n as i64
        }
        _ => return Err(invalid_ogon(format!("field {name:?} must be an integer"))),
    };
    if n < 0 {
        return Err(invalid_ogon(format!(
            "field {name:?} must be a non-negative integer"
        )));
    }
    usize::try_from(n).map_err(|_| invalid_ogon(format!("field {name:?} is out of range")))
}

fn ogon_f32(value: f32, name: &'static str) -> Result<OgonValue, RagdollError> {
    if !value.is_finite() {
        return Err(RagdollError::NonFinite(name));
    }
    Ok(OgonValue::Float(f64::from(value)))
}

fn ogon_vec3(value: Vec3, name: &'static str) -> Result<OgonValue, RagdollError> {
    ensure_finite_vec3(value, name)?;
    Ok(OgonValue::Array(vec![
        OgonValue::Float(f64::from(value[0])),
        OgonValue::Float(f64::from(value[1])),
        OgonValue::Float(f64::from(value[2])),
    ]))
}

fn ogon_quat(value: Quat, name: &'static str) -> Result<OgonValue, RagdollError> {
    if value.iter().any(|v| !v.is_finite()) {
        return Err(RagdollError::NonFinite(name));
    }
    Ok(OgonValue::Array(vec![
        OgonValue::Float(f64::from(value[0])),
        OgonValue::Float(f64::from(value[1])),
        OgonValue::Float(f64::from(value[2])),
        OgonValue::Float(f64::from(value[3])),
    ]))
}

fn ogon_usize(value: usize, name: &str) -> Result<OgonValue, RagdollError> {
    let n = i64::try_from(value)
        .map_err(|_| invalid_ogon(format!("field {name:?} is out of range")))?;
    Ok(OgonValue::Int(n))
}

fn expect_vec3(value: &OgonValue, name: &'static str) -> Result<Vec3, RagdollError> {
    let OgonValue::Array(items) = value else {
        return Err(invalid_ogon(format!(
            "field {name:?} must be an array of 3 numbers"
        )));
    };
    if items.len() != 3 {
        return Err(invalid_ogon(format!(
            "field {name:?} must have exactly 3 elements"
        )));
    }
    let mut out = [0.0_f32; 3];
    for (i, item) in items.iter().enumerate() {
        out[i] = expect_f32(item, name)?;
    }
    ensure_finite_vec3(out, name)?;
    Ok(out)
}

fn expect_quat(value: &OgonValue, name: &'static str) -> Result<Quat, RagdollError> {
    let OgonValue::Array(items) = value else {
        return Err(invalid_ogon(format!(
            "field {name:?} must be an array of 4 numbers"
        )));
    };
    if items.len() != 4 {
        return Err(invalid_ogon(format!(
            "field {name:?} must have exactly 4 elements"
        )));
    }
    let mut out = [0.0_f32; 4];
    for (i, item) in items.iter().enumerate() {
        out[i] = expect_f32(item, name)?;
    }
    if out.iter().any(|v| !v.is_finite()) {
        return Err(RagdollError::NonFinite(name));
    }
    let len_sq = out[0] * out[0] + out[1] * out[1] + out[2] * out[2] + out[3] * out[3];
    if !len_sq.is_finite() || len_sq <= 1.0e-12 {
        return Err(RagdollError::InvalidState(
            "orientation quaternion has zero length",
        ));
    }
    // Normalize for robustness? No - keep strict/canonical. Accept normalized-ish values but store as-is.
    // Require reasonably normalized.
    let len = len_sq.sqrt();
    if (len - 1.0).abs() > 1.0e-3 {
        return Err(RagdollError::InvalidState(
            "orientation quaternion is not normalized",
        ));
    }
    Ok(out)
}

fn shape_kind_name(kind: RagdollShapeKind) -> &'static str {
    match kind {
        RagdollShapeKind::Sphere => "sphere",
        RagdollShapeKind::Cuboid => "cuboid",
    }
}

fn parse_shape_kind(value: &OgonValue) -> Result<RagdollShapeKind, RagdollError> {
    let OgonValue::String(s) = value else {
        return Err(invalid_ogon("field \"shape\" must be a string"));
    };
    match s.as_str() {
        "sphere" => Ok(RagdollShapeKind::Sphere),
        "cuboid" => Ok(RagdollShapeKind::Cuboid),
        _ => Err(invalid_ogon(format!("unknown ragdoll shape {s:?}"))),
    }
}

fn encode_shape(shape: Shape) -> Result<OgonValue, RagdollError> {
    let mut map = BTreeMap::new();
    match shape {
        Shape::Sphere { radius } => {
            map.insert("type".to_owned(), OgonValue::String("sphere".to_owned()));
            map.insert("radius".to_owned(), ogon_f32(radius, "shape.radius")?);
        }
        Shape::Box { half_extents } => {
            map.insert("type".to_owned(), OgonValue::String("cuboid".to_owned()));
            map.insert(
                "half_extents".to_owned(),
                ogon_vec3(half_extents, "shape.half_extents")?,
            );
        }
    }
    Ok(OgonValue::Object(map))
}

fn decode_shape(value: &OgonValue) -> Result<Shape, RagdollError> {
    let OgonValue::Object(map) = value else {
        return Err(invalid_ogon("shape must be an object"));
    };
    let ty = match map.get("type") {
        Some(OgonValue::String(s)) => s.as_str(),
        _ => return Err(invalid_ogon("shape.type must be a string")),
    };
    match ty {
        "sphere" => {
            ensure_only_keys(map, &["type", "radius"], "shape")?;
            let radius = expect_f32(expect_attr(map, "radius")?, "shape.radius")?;
            let shape = Shape::Sphere { radius };
            shape
                .validate()
                .map_err(|e| invalid_ogon(format!("invalid shape: {e}")))?;
            Ok(shape)
        }
        "cuboid" => {
            ensure_only_keys(map, &["type", "half_extents"], "shape")?;
            let half_extents =
                expect_vec3(expect_attr(map, "half_extents")?, "shape.half_extents")?;
            let shape = Shape::Box { half_extents };
            shape
                .validate()
                .map_err(|e| invalid_ogon(format!("invalid shape: {e}")))?;
            Ok(shape)
        }
        _ => Err(invalid_ogon(format!("unknown shape type {ty:?}"))),
    }
}

fn encode_motion(motion: BodyMotion) -> OgonValue {
    let name = match motion {
        BodyMotion::Static => "static",
        BodyMotion::Kinematic => "kinematic",
        BodyMotion::Dynamic => "dynamic",
    };
    OgonValue::String(name.to_owned())
}

fn decode_motion(value: &OgonValue) -> Result<BodyMotion, RagdollError> {
    let OgonValue::String(s) = value else {
        return Err(invalid_ogon("motion must be a string"));
    };
    match s.as_str() {
        "static" => Ok(BodyMotion::Static),
        "kinematic" => Ok(BodyMotion::Kinematic),
        "dynamic" => Ok(BodyMotion::Dynamic),
        _ => Err(invalid_ogon(format!("unknown motion {s:?}"))),
    }
}

fn encode_joint_shape_override(shape: &JointShapeOverride) -> Result<OgonValue, RagdollError> {
    let mut map = BTreeMap::new();
    match *shape {
        JointShapeOverride::Sphere { radius } => {
            map.insert("type".to_owned(), OgonValue::String("sphere".to_owned()));
            map.insert(
                "radius".to_owned(),
                ogon_f32(radius, "joint_override.radius")?,
            );
        }
        JointShapeOverride::Cuboid { half_extents } => {
            map.insert("type".to_owned(), OgonValue::String("cuboid".to_owned()));
            map.insert(
                "half_extents".to_owned(),
                ogon_vec3(half_extents, "joint_override.half_extents")?,
            );
        }
    }
    Ok(OgonValue::Object(map))
}

fn decode_joint_shape_override(value: &OgonValue) -> Result<JointShapeOverride, RagdollError> {
    let OgonValue::Object(map) = value else {
        return Err(invalid_ogon("joint override shape must be an object"));
    };
    let ty = match map.get("type") {
        Some(OgonValue::String(s)) => s.as_str(),
        _ => return Err(invalid_ogon("joint override shape.type must be a string")),
    };
    match ty {
        "sphere" => {
            ensure_only_keys(map, &["type", "radius"], "joint override shape")?;
            let radius = expect_f32(expect_attr(map, "radius")?, "joint_override.radius")?;
            let out = JointShapeOverride::Sphere { radius };
            out.validate()
                .map_err(|e| invalid_ogon(format!("invalid joint override shape: {e}")))?;
            Ok(out)
        }
        "cuboid" => {
            ensure_only_keys(map, &["type", "half_extents"], "joint override shape")?;
            let half_extents = expect_vec3(
                expect_attr(map, "half_extents")?,
                "joint_override.half_extents",
            )?;
            let out = JointShapeOverride::Cuboid { half_extents };
            out.validate()
                .map_err(|e| invalid_ogon(format!("invalid joint override shape: {e}")))?;
            Ok(out)
        }
        _ => Err(invalid_ogon(format!(
            "unknown joint override shape type {ty:?}"
        ))),
    }
}

fn encode_overrides(
    overrides: &BTreeMap<usize, JointRagdollOverride>,
) -> Result<OgonValue, RagdollError> {
    // Encode as array of objects sorted by joint index (BTreeMap gives determinism).
    let mut items = Vec::with_capacity(overrides.len());
    for (joint_index, ov) in overrides {
        ov.validate()
            .map_err(|e| invalid_ogon(format!("invalid joint override {joint_index}: {e}")))?;
        let mut map = BTreeMap::new();
        map.insert(
            "joint_index".to_owned(),
            ogon_usize(*joint_index, "joint_index")?,
        );
        map.insert(
            "mass_scale".to_owned(),
            match ov.mass_scale {
                Some(v) => ogon_f32(v, "joint_override.mass_scale")?,
                None => OgonValue::Null,
            },
        );
        map.insert(
            "radius_scale".to_owned(),
            match ov.radius_scale {
                Some(v) => ogon_f32(v, "joint_override.radius_scale")?,
                None => OgonValue::Null,
            },
        );
        map.insert(
            "shape".to_owned(),
            match &ov.shape {
                Some(s) => encode_joint_shape_override(s)?,
                None => OgonValue::Null,
            },
        );
        map.insert(
            "angular_limit".to_owned(),
            match ov.angular_limit {
                Some((min_angle, max_angle)) => OgonValue::Array(vec![
                    ogon_f32(min_angle, "joint_override.angular_limit.min")?,
                    ogon_f32(max_angle, "joint_override.angular_limit.max")?,
                ]),
                None => OgonValue::Null,
            },
        );
        map.insert(
            "local_axis".to_owned(),
            match ov.local_axis {
                Some(axis) => ogon_vec3(axis, "joint_override.local_axis")?,
                None => OgonValue::Null,
            },
        );
        map.insert(
            "kinematic".to_owned(),
            match ov.kinematic {
                Some(v) => OgonValue::Bool(v),
                None => OgonValue::Null,
            },
        );
        items.push(OgonValue::Object(map));
    }
    Ok(OgonValue::Array(items))
}

fn decode_overrides(
    value: &OgonValue,
) -> Result<BTreeMap<usize, JointRagdollOverride>, RagdollError> {
    let OgonValue::Array(items) = value else {
        return Err(invalid_ogon("overrides must be an array"));
    };
    if items.len() > MAX_RAGDOLL_PARTS {
        return Err(RagdollError::LimitExceeded("override count exceeds limit"));
    }
    let mut out = BTreeMap::new();
    for item in items {
        let OgonValue::Object(map) = item else {
            return Err(invalid_ogon("override entry must be an object"));
        };
        ensure_only_keys(
            map,
            &[
                "joint_index",
                "mass_scale",
                "radius_scale",
                "shape",
                "angular_limit",
                "local_axis",
                "kinematic",
            ],
            "joint override",
        )?;
        let joint_index = expect_usize_number(expect_attr(map, "joint_index")?, "joint_index")?;
        if joint_index >= MAX_RAGDOLL_PARTS {
            return Err(RagdollError::InvalidConfig(
                "joint override index exceeds limit",
            ));
        }
        let mass_scale = match expect_attr(map, "mass_scale")? {
            OgonValue::Null => None,
            v => Some(expect_f32(v, "joint_override.mass_scale")?),
        };
        let radius_scale = match expect_attr(map, "radius_scale")? {
            OgonValue::Null => None,
            v => Some(expect_f32(v, "joint_override.radius_scale")?),
        };
        let shape = match expect_attr(map, "shape")? {
            OgonValue::Null => None,
            v => Some(decode_joint_shape_override(v)?),
        };
        let angular_limit = match expect_attr(map, "angular_limit")? {
            OgonValue::Null => None,
            OgonValue::Array(arr) => {
                if arr.len() != 2 {
                    return Err(invalid_ogon("angular_limit must have exactly 2 elements"));
                }
                let min_angle = expect_f32(&arr[0], "joint_override.angular_limit.min")?;
                let max_angle = expect_f32(&arr[1], "joint_override.angular_limit.max")?;
                Some((min_angle, max_angle))
            }
            _ => return Err(invalid_ogon("angular_limit must be [min,max] or null")),
        };
        let local_axis = match expect_attr(map, "local_axis")? {
            OgonValue::Null => None,
            v => Some(expect_vec3(v, "joint_override.local_axis")?),
        };
        let kinematic = match expect_attr(map, "kinematic")? {
            OgonValue::Null => None,
            OgonValue::Bool(b) => Some(*b),
            _ => return Err(invalid_ogon("kinematic must be bool or null")),
        };
        let ov = JointRagdollOverride {
            mass_scale,
            radius_scale,
            shape,
            angular_limit,
            local_axis,
            kinematic,
        };
        ov.validate()
            .map_err(|e| invalid_ogon(format!("invalid joint override {joint_index}: {e}")))?;
        if out.insert(joint_index, ov).is_some() {
            return Err(invalid_ogon(format!(
                "duplicate joint override for index {joint_index}"
            )));
        }
    }
    Ok(out)
}

fn validate_joint_overrides_for_config(
    config: &RagdollConfig,
    overrides: &BTreeMap<usize, JointRagdollOverride>,
) -> Result<(), RagdollError> {
    if overrides.len() > MAX_RAGDOLL_PARTS {
        return Err(RagdollError::LimitExceeded(
            "joint override count exceeds limit",
        ));
    }
    for (joint_index, joint_override) in overrides {
        if *joint_index >= MAX_RAGDOLL_PARTS {
            return Err(RagdollError::UnknownJointOverride(*joint_index));
        }
        joint_override.validate().map_err(|err| match err {
            RagdollError::NonFinite(name) => RagdollError::InvalidJointOverride {
                joint: *joint_index,
                reason: name,
            },
            RagdollError::InvalidConfig(reason) => RagdollError::InvalidJointOverride {
                joint: *joint_index,
                reason,
            },
            other => other,
        })?;
        let mass_scale = joint_override.mass_scale.unwrap_or(1.0);
        let mass = config.mass_per_joint * mass_scale;
        if !mass.is_finite() || !(MIN_PART_MASS..=MAX_PART_MASS).contains(&mass) {
            return Err(RagdollError::InvalidJointOverride {
                joint: *joint_index,
                reason: "effective mass out of range",
            });
        }
        let radius_scale = joint_override.radius_scale.unwrap_or(1.0);
        if joint_override.shape.is_none() {
            let radius = config.radius * config.scale * radius_scale;
            let half_y = (config.radius + config.half_height) * config.scale * radius_scale;
            if !radius.is_finite() || !half_y.is_finite() || radius <= 0.0 || half_y <= 0.0 {
                return Err(RagdollError::InvalidJointOverride {
                    joint: *joint_index,
                    reason: "effective shape dimensions are invalid",
                });
            }
            if radius > MAX_SHAPE_EXTENT || half_y > MAX_SHAPE_EXTENT {
                return Err(RagdollError::InvalidJointOverride {
                    joint: *joint_index,
                    reason: "effective shape extent exceeds limit",
                });
            }
        }
    }
    Ok(())
}

fn validate_body_state(body: &RagdollBodyState) -> Result<(), RagdollError> {
    if body.joint_index >= MAX_RAGDOLL_PARTS {
        return Err(RagdollError::InvalidState("joint_index exceeds limit"));
    }
    ensure_finite_vec3(body.position, "state.position")?;
    ensure_vec3_abs(body.position, MAX_RAGDOLL_COORDINATE, "state.position")?;
    if body.orientation.iter().any(|v| !v.is_finite()) {
        return Err(RagdollError::NonFinite("state.orientation"));
    }
    let q = body.orientation;
    let len_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !len_sq.is_finite() || len_sq <= 1.0e-12 {
        return Err(RagdollError::InvalidState(
            "orientation quaternion has zero length",
        ));
    }
    let len = len_sq.sqrt();
    if (len - 1.0).abs() > 1.0e-3 {
        return Err(RagdollError::InvalidState(
            "orientation quaternion is not normalized",
        ));
    }
    ensure_finite_vec3(body.linear_velocity, "state.linear_velocity")?;
    ensure_finite_vec3(body.angular_velocity, "state.angular_velocity")?;
    if !body.mass.is_finite() || body.mass < 0.0 || body.mass > MAX_PART_MASS {
        return Err(RagdollError::InvalidState("state mass is out of range"));
    }
    if matches!(body.motion, BodyMotion::Dynamic)
        && !(MIN_PART_MASS..=MAX_PART_MASS).contains(&body.mass)
    {
        return Err(RagdollError::InvalidState(
            "dynamic state mass is out of range",
        ));
    }
    if !body.restitution.is_finite() || body.restitution < 0.0 || body.restitution > MAX_RESTITUTION
    {
        return Err(RagdollError::InvalidState(
            "state restitution is out of range",
        ));
    }
    if !body.friction.is_finite() || body.friction < 0.0 || body.friction > MAX_FRICTION {
        return Err(RagdollError::InvalidState("state friction is out of range"));
    }
    if !body.linear_damping.is_finite()
        || body.linear_damping < 0.0
        || body.linear_damping > MAX_DAMPING
    {
        return Err(RagdollError::InvalidState(
            "state linear_damping is out of range",
        ));
    }
    if !body.angular_damping.is_finite()
        || body.angular_damping < 0.0
        || body.angular_damping > MAX_DAMPING
    {
        return Err(RagdollError::InvalidState(
            "state angular_damping is out of range",
        ));
    }
    body.shape
        .validate()
        .map_err(|_| RagdollError::InvalidState("state shape is invalid"))?;
    Ok(())
}

fn body_desc_from_state(state: &RagdollBodyState) -> Result<BodyDesc, RagdollError> {
    validate_body_state(state)?;
    Ok(BodyDesc {
        shape: state.shape,
        motion: state.motion,
        position: state.position,
        orientation: state.orientation,
        linear_velocity: state.linear_velocity,
        angular_velocity: state.angular_velocity,
        mass: state.mass,
        restitution: state.restitution,
        friction: state.friction,
        linear_damping: state.linear_damping,
        angular_damping: state.angular_damping,
    })
}

fn encode_body_state(body: &RagdollBodyState) -> Result<OgonValue, RagdollError> {
    validate_body_state(body)?;
    let mut map = BTreeMap::new();
    map.insert(
        "joint_index".to_owned(),
        ogon_usize(body.joint_index, "joint_index")?,
    );
    map.insert(
        "position".to_owned(),
        ogon_vec3(body.position, "state.position")?,
    );
    map.insert(
        "orientation".to_owned(),
        ogon_quat(body.orientation, "state.orientation")?,
    );
    map.insert(
        "linear_velocity".to_owned(),
        ogon_vec3(body.linear_velocity, "state.linear_velocity")?,
    );
    map.insert(
        "angular_velocity".to_owned(),
        ogon_vec3(body.angular_velocity, "state.angular_velocity")?,
    );
    map.insert("mass".to_owned(), ogon_f32(body.mass, "state.mass")?);
    map.insert(
        "restitution".to_owned(),
        ogon_f32(body.restitution, "state.restitution")?,
    );
    map.insert(
        "friction".to_owned(),
        ogon_f32(body.friction, "state.friction")?,
    );
    map.insert(
        "linear_damping".to_owned(),
        ogon_f32(body.linear_damping, "state.linear_damping")?,
    );
    map.insert(
        "angular_damping".to_owned(),
        ogon_f32(body.angular_damping, "state.angular_damping")?,
    );
    map.insert("shape".to_owned(), encode_shape(body.shape)?);
    map.insert("motion".to_owned(), encode_motion(body.motion));
    Ok(OgonValue::Object(map))
}

fn decode_body_state(value: &OgonValue) -> Result<RagdollBodyState, RagdollError> {
    let OgonValue::Object(map) = value else {
        return Err(invalid_ogon("state body entry must be an object"));
    };
    ensure_only_keys(
        map,
        &[
            "joint_index",
            "position",
            "orientation",
            "linear_velocity",
            "angular_velocity",
            "mass",
            "restitution",
            "friction",
            "linear_damping",
            "angular_damping",
            "shape",
            "motion",
        ],
        "state body",
    )?;
    let joint_index = expect_usize_number(expect_attr(map, "joint_index")?, "joint_index")?;
    let body = RagdollBodyState {
        joint_index,
        position: expect_vec3(expect_attr(map, "position")?, "state.position")?,
        orientation: expect_quat(expect_attr(map, "orientation")?, "state.orientation")?,
        linear_velocity: expect_vec3(
            expect_attr(map, "linear_velocity")?,
            "state.linear_velocity",
        )?,
        angular_velocity: expect_vec3(
            expect_attr(map, "angular_velocity")?,
            "state.angular_velocity",
        )?,
        mass: expect_f32(expect_attr(map, "mass")?, "state.mass")?,
        restitution: expect_f32(expect_attr(map, "restitution")?, "state.restitution")?,
        friction: expect_f32(expect_attr(map, "friction")?, "state.friction")?,
        linear_damping: expect_f32(expect_attr(map, "linear_damping")?, "state.linear_damping")?,
        angular_damping: expect_f32(
            expect_attr(map, "angular_damping")?,
            "state.angular_damping",
        )?,
        shape: decode_shape(expect_attr(map, "shape")?)?,
        motion: decode_motion(expect_attr(map, "motion")?)?,
    };
    validate_body_state(&body)?;
    Ok(body)
}

fn validate_skeleton_inputs(
    skeleton: &SkeletonAsset,
    pose: &Pose,
    config: &RagdollConfig,
) -> Result<(usize, usize), RagdollError> {
    skeleton.validate()?;
    config.validate()?;
    let joint_count = skeleton.len();
    if joint_count == 0 {
        return Err(RagdollError::EmptySkeleton);
    }
    if joint_count > MAX_RAGDOLL_PARTS {
        return Err(RagdollError::TooManyJoints { count: joint_count });
    }
    if pose.world().len() != joint_count || pose.local().len() != joint_count {
        return Err(RagdollError::PoseMismatch);
    }
    if joint_count > MAX_BODIES {
        return Err(RagdollError::LimitExceeded(
            "body count exceeds physics limit",
        ));
    }
    let max_constraints = joint_count.saturating_sub(1).saturating_mul(2);
    if max_constraints > MAX_CONSTRAINTS {
        return Err(RagdollError::LimitExceeded(
            "constraint count exceeds physics limit",
        ));
    }
    Ok((joint_count, max_constraints))
}

fn validate_joint_overrides(
    overrides: &BTreeMap<usize, JointRagdollOverride>,
    joint_count: usize,
    config: &RagdollConfig,
) -> Result<(), RagdollError> {
    if overrides.len() > joint_count {
        // Cannot have more overrides than joints; also catches absurd maps.
        return Err(RagdollError::LimitExceeded(
            "joint override count exceeds joint count",
        ));
    }
    for (joint_index, joint_override) in overrides {
        if *joint_index >= joint_count {
            return Err(RagdollError::UnknownJointOverride(*joint_index));
        }
        joint_override.validate().map_err(|err| match err {
            RagdollError::NonFinite(name) => RagdollError::InvalidJointOverride {
                joint: *joint_index,
                reason: name,
            },
            RagdollError::InvalidConfig(reason) => RagdollError::InvalidJointOverride {
                joint: *joint_index,
                reason,
            },
            other => other,
        })?;

        let mass_scale = joint_override.mass_scale.unwrap_or(1.0);
        let mass = config.mass_per_joint * mass_scale;
        if !mass.is_finite() || !(MIN_PART_MASS..=MAX_PART_MASS).contains(&mass) {
            return Err(RagdollError::InvalidJointOverride {
                joint: *joint_index,
                reason: "effective mass out of range",
            });
        }

        let radius_scale = joint_override.radius_scale.unwrap_or(1.0);
        if let Some(shape) = &joint_override.shape {
            // Absolute shape already validated for extent; also ensure scaled position
            // constraints will be checked later. Nothing else to do here.
            let _ = shape;
        } else {
            let radius = config.radius * config.scale * radius_scale;
            let half_y = (config.radius + config.half_height) * config.scale * radius_scale;
            if !radius.is_finite() || !half_y.is_finite() || radius <= 0.0 || half_y <= 0.0 {
                return Err(RagdollError::InvalidJointOverride {
                    joint: *joint_index,
                    reason: "effective shape dimensions are invalid",
                });
            }
            if radius > MAX_SHAPE_EXTENT || half_y > MAX_SHAPE_EXTENT {
                return Err(RagdollError::InvalidJointOverride {
                    joint: *joint_index,
                    reason: "effective shape extent exceeds limit",
                });
            }
        }

        // local_axis is validated in JointRagdollOverride::validate (finite + non-zero).
        // angular_limit is validated there too.
        let _ = radius_scale;
    }
    Ok(())
}

struct SpawnedParts {
    parts: Vec<RagdollPart>,
    positions: Vec<Vec3>,
    orientations: Vec<Quat>,
}

fn spawn_ragdoll_parts(
    world: &mut PhysicsWorld,
    pose: &Pose,
    config: &RagdollConfig,
    joint_count: usize,
    overrides: &BTreeMap<usize, JointRagdollOverride>,
) -> Result<SpawnedParts, RagdollError> {
    let mut parts: Vec<RagdollPart> = Vec::with_capacity(joint_count);
    let mut positions: Vec<Vec3> = Vec::with_capacity(joint_count);
    let mut orientations: Vec<Quat> = Vec::with_capacity(joint_count);

    for index in 0..joint_count {
        let motor = pose
            .world_joint(index)
            .copied()
            .ok_or(RagdollError::PoseMismatch)?;
        let (position, orientation) = motor_to_transform(motor, config.scale, index)?;
        let joint_override = overrides.get(&index);
        let shape = make_shape_for_joint(config, joint_override, index)?;
        let motion = resolve_joint_motion(config, joint_override, index);
        let mass = resolve_joint_mass(config, joint_override, index)?;
        let desc = BodyDesc {
            shape,
            motion,
            position,
            orientation,
            linear_velocity: [0.0, 0.0, 0.0],
            angular_velocity: [0.0, 0.0, 0.0],
            mass,
            restitution: config.restitution,
            friction: config.friction,
            linear_damping: config.linear_damping,
            angular_damping: config.angular_damping,
        };
        let body = world.add_body(desc)?;
        parts.push(RagdollPart {
            joint_index: index,
            body,
            shape,
        });
        positions.push(position);
        orientations.push(orientation);
    }
    Ok(SpawnedParts {
        parts,
        positions,
        orientations,
    })
}

fn connect_ragdoll_joints(
    skeleton: &SkeletonAsset,
    config: &RagdollConfig,
    overrides: &BTreeMap<usize, JointRagdollOverride>,
    world: &mut PhysicsWorld,
    spawned: &SpawnedParts,
    constraints: &mut Vec<ConstraintHandle>,
) -> Result<(), RagdollError> {
    for index in 0..skeleton.len() {
        let joint = skeleton.joint(index).ok_or(RagdollError::PoseMismatch)?;
        let Some(parent_index_u16) = joint.parent else {
            continue;
        };
        let parent_index = parent_index_u16 as usize;
        if parent_index >= index || parent_index >= spawned.parts.len() {
            return Err(RagdollError::InvalidSkeleton(
                SkeletonError::InvalidParent {
                    joint: index,
                    parent: parent_index_u16,
                },
            ));
        }
        let child_pos = spawned.positions[index];
        let parent_pos = spawned.positions[parent_index];
        let parent_orient = spawned.orientations[parent_index];
        let child_orient = spawned.orientations[index];
        let anchor_a = world_anchor_to_local(parent_pos, parent_orient, child_pos);

        let joint_override = overrides.get(&index);
        let child_axis = resolve_child_axis(joint_override, index)?;
        let axis_a = quat_rotate_inv(parent_orient, quat_rotate(child_orient, child_axis));
        let axis_a = normalize_or_error(axis_a, index, "derived parent axis is invalid")?;
        let (min_angle, max_angle) = resolve_angular_limit(config, joint_override);

        let hinge = world.add_constraint(ConstraintDesc {
            kind: ConstraintKind::Hinge,
            body_a: spawned.parts[parent_index].body,
            body_b: Some(spawned.parts[index].body),
            anchor_a,
            anchor_b: [0.0, 0.0, 0.0],
        })?;
        constraints.push(hinge);

        // Angular limit: constrain swing between parent and child local axes.
        let limit = world.add_constraint(ConstraintDesc {
            kind: ConstraintKind::AngularLimit {
                axis_a,
                axis_b: child_axis,
                min_angle,
                max_angle,
            },
            body_a: spawned.parts[parent_index].body,
            body_b: Some(spawned.parts[index].body),
            anchor_a: [0.0, 0.0, 0.0],
            anchor_b: [0.0, 0.0, 0.0],
        })?;
        constraints.push(limit);
    }
    Ok(())
}

fn resolve_angular_limit(
    config: &RagdollConfig,
    joint_override: Option<&JointRagdollOverride>,
) -> (f32, f32) {
    if let Some((min_angle, max_angle)) = joint_override.and_then(|o| o.angular_limit) {
        (min_angle, max_angle)
    } else {
        (config.min_angle, config.max_angle)
    }
}

fn resolve_child_axis(
    joint_override: Option<&JointRagdollOverride>,
    joint: usize,
) -> Result<Vec3, RagdollError> {
    let axis = joint_override
        .and_then(|o| o.local_axis)
        .unwrap_or([0.0, 1.0, 0.0]);
    normalize_or_error(axis, joint, "joint override local_axis must be non-zero")
}

fn normalize_or_error(
    axis: Vec3,
    joint: usize,
    reason: &'static str,
) -> Result<Vec3, RagdollError> {
    let len_sq = vec3_len_sq(axis);
    if !len_sq.is_finite() || len_sq <= 1.0e-12 {
        return Err(RagdollError::InvalidJointOverride { joint, reason });
    }
    let len = len_sq.sqrt();
    Ok([axis[0] / len, axis[1] / len, axis[2] / len])
}

fn resolve_joint_mass(
    config: &RagdollConfig,
    joint_override: Option<&JointRagdollOverride>,
    joint: usize,
) -> Result<f32, RagdollError> {
    let scale = joint_override.and_then(|o| o.mass_scale).unwrap_or(1.0);
    let mass = config.mass_per_joint * scale;
    if !mass.is_finite() || !(MIN_PART_MASS..=MAX_PART_MASS).contains(&mass) {
        return Err(RagdollError::InvalidJointOverride {
            joint,
            reason: "effective mass out of range",
        });
    }
    Ok(mass)
}

fn resolve_joint_motion(
    config: &RagdollConfig,
    joint_override: Option<&JointRagdollOverride>,
    index: usize,
) -> BodyMotion {
    if let Some(kinematic) = joint_override.and_then(|o| o.kinematic) {
        return if kinematic {
            BodyMotion::Kinematic
        } else {
            BodyMotion::Dynamic
        };
    }
    if index == 0 && config.pin_root {
        BodyMotion::Kinematic
    } else {
        BodyMotion::Dynamic
    }
}

fn make_shape_for_joint(
    config: &RagdollConfig,
    joint_override: Option<&JointRagdollOverride>,
    joint: usize,
) -> Result<Shape, RagdollError> {
    if let Some(shape) = joint_override.and_then(|o| o.shape) {
        return match shape {
            JointShapeOverride::Sphere { radius } => {
                if !radius.is_finite() || radius <= 0.0 || radius > MAX_SHAPE_EXTENT {
                    return Err(RagdollError::InvalidJointOverride {
                        joint,
                        reason: "sphere radius out of range",
                    });
                }
                Ok(Shape::Sphere { radius })
            }
            JointShapeOverride::Cuboid { half_extents } => {
                for value in half_extents {
                    if !value.is_finite() || value <= 0.0 || value > MAX_SHAPE_EXTENT {
                        return Err(RagdollError::InvalidJointOverride {
                            joint,
                            reason: "cuboid half_extent out of range",
                        });
                    }
                }
                Ok(Shape::Box { half_extents })
            }
        };
    }

    let radius_scale = joint_override.and_then(|o| o.radius_scale).unwrap_or(1.0);
    if !radius_scale.is_finite() || radius_scale <= 0.0 {
        return Err(RagdollError::InvalidJointOverride {
            joint,
            reason: "radius_scale is invalid",
        });
    }
    match config.shape {
        RagdollShapeKind::Sphere => {
            let radius = config.radius * config.scale * radius_scale;
            if !radius.is_finite() || radius <= 0.0 || radius > MAX_SHAPE_EXTENT {
                return Err(RagdollError::InvalidJointOverride {
                    joint,
                    reason: "effective sphere radius out of range",
                });
            }
            Ok(Shape::Sphere { radius })
        }
        RagdollShapeKind::Cuboid => {
            let radius = config.radius * config.scale * radius_scale;
            let half_y = (config.radius + config.half_height) * config.scale * radius_scale;
            if !radius.is_finite()
                || !half_y.is_finite()
                || radius <= 0.0
                || half_y <= 0.0
                || radius > MAX_SHAPE_EXTENT
                || half_y > MAX_SHAPE_EXTENT
            {
                return Err(RagdollError::InvalidJointOverride {
                    joint,
                    reason: "effective cuboid extents out of range",
                });
            }
            Ok(Shape::Box {
                half_extents: [radius, half_y, radius],
            })
        }
    }
}

fn motor_to_transform(
    motor: Motor,
    scale: f32,
    joint: usize,
) -> Result<(Vec3, Quat), RagdollError> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(RagdollError::InvalidConfig("scale out of range"));
    }
    let p = motor
        .apply_point([0.0, 0.0, 0.0])
        .map_err(|source| RagdollError::InvalidPoseTransform { joint, source })?;
    let position = [p[0] * scale, p[1] * scale, p[2] * scale];
    ensure_finite_vec3(position, "position").map_err(|_| RagdollError::InvalidPoseTransform {
        joint,
        source: GaError::NonFinite,
    })?;
    ensure_vec3_abs(position, MAX_RAGDOLL_COORDINATE, "position")
        .map_err(|_| RagdollError::LimitExceeded("joint position exceeds coordinate limit"))?;
    let q = motor
        .to_quaternion()
        .map_err(|source| RagdollError::InvalidPoseTransform { joint, source })?;
    let orientation = [q.x, q.y, q.z, q.w];
    // Physics normalizes, but we reject non-finite early.
    if orientation.iter().any(|v| !v.is_finite()) {
        return Err(RagdollError::InvalidPoseTransform {
            joint,
            source: GaError::NonFinite,
        });
    }
    Ok((position, orientation))
}

fn world_anchor_to_local(body_pos: Vec3, body_orient: Quat, world_point: Vec3) -> Vec3 {
    let rel = vec3_sub(world_point, body_pos);
    quat_rotate_inv(body_orient, rel)
}

fn quat_rotate_inv(q: Quat, v: Vec3) -> Vec3 {
    let conjugate = [-q[0], -q[1], -q[2], q[3]];
    quat_rotate(conjugate, v)
}

fn quat_rotate(q: Quat, v: Vec3) -> Vec3 {
    let qv = [q[0], q[1], q[2]];
    let t = vec3_scale(vec3_cross(qv, v), 2.0);
    vec3_add(vec3_add(v, vec3_scale(t, q[3])), vec3_cross(qv, t))
}

fn vec3_add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn vec3_sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn vec3_scale(v: Vec3, s: f32) -> Vec3 {
    [v[0] * s, v[1] * s, v[2] * s]
}

fn vec3_cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn vec3_len_sq(v: Vec3) -> f32 {
    v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
}

fn ensure_finite_positive(value: f32, name: &'static str) -> Result<(), RagdollError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(RagdollError::NonFinite(name));
    }
    Ok(())
}

fn ensure_finite_non_negative(value: f32, name: &'static str) -> Result<(), RagdollError> {
    if !value.is_finite() || value < 0.0 {
        return Err(RagdollError::NonFinite(name));
    }
    Ok(())
}

fn ensure_finite_vec3(value: Vec3, name: &'static str) -> Result<(), RagdollError> {
    if value.iter().any(|v| !v.is_finite()) {
        return Err(RagdollError::NonFinite(name));
    }
    Ok(())
}

fn ensure_vec3_magnitude(value: Vec3, max: f32, name: &'static str) -> Result<(), RagdollError> {
    ensure_finite_vec3(value, name)?;
    if vec3_len_sq(value) > max * max {
        return Err(RagdollError::LimitExceeded(name));
    }
    Ok(())
}

fn ensure_vec3_abs(value: Vec3, max_abs: f32, name: &'static str) -> Result<(), RagdollError> {
    ensure_finite_vec3(value, name)?;
    if value.iter().any(|v| v.abs() > max_abs) {
        return Err(RagdollError::LimitExceeded(name));
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::ga::Motor;
    use crate::skeleton::{RestJoint, SkeletonAsset};
    use std::collections::BTreeMap;

    fn rest_joint(name: &str, parent: Option<u16>, translation: [f32; 3]) -> RestJoint {
        RestJoint {
            name: name.to_owned(),
            parent,
            rest_local: Motor::translation(translation[0], translation[1], translation[2])
                .unwrap_or_else(|_| Motor::identity()),
            deform: true,
            socket: false,
            limits: crate::skeleton::JointLimits::default(),
        }
    }

    fn make_chain_skeleton() -> SkeletonAsset {
        // Root at origin, child up Y, grandchild further up Y.
        let joints = vec![
            rest_joint("root", None, [0.0, 0.0, 0.0]),
            rest_joint("spine", Some(0), [0.0, 1.0, 0.0]),
            rest_joint("chest", Some(1), [0.0, 1.0, 0.0]),
            rest_joint("head", Some(2), [0.0, 0.5, 0.0]),
        ];
        SkeletonAsset::from_rest_pose(joints).unwrap_or_else(|e| panic!("skeleton: {e}"))
    }

    fn make_pose(skeleton: &SkeletonAsset) -> Pose {
        Pose::new(skeleton)
    }

    fn default_world_config() -> WorldConfig {
        WorldConfig {
            gravity: [0.0, -9.81, 0.0],
            fixed_dt: 1.0 / 60.0,
            substeps: 2,
            solver_iterations: 8,
            ground_y: None,
            contact_slop: 0.005,
            restitution_threshold: 0.5,
        }
    }

    #[test]
    fn builds_ragdoll_from_chain() {
        let skeleton = make_chain_skeleton();
        let pose = make_pose(&skeleton);
        let config = RagdollConfig::default();
        let ragdoll =
            Ragdoll::from_skeleton(&skeleton, &pose, &config, Some(default_world_config()))
                .unwrap_or_else(|e| panic!("build: {e}"));
        assert_eq!(ragdoll.len(), 4);
        assert_eq!(ragdoll.parts().len(), 4);
        // 3 edges * 2 constraints (hinge + angular limit)
        assert_eq!(ragdoll.constraints().len(), 6);
        assert_eq!(ragdoll.world().body_count(), 4);
        assert_eq!(ragdoll.world().constraint_count(), 6);
        assert_eq!(ragdoll.root_joint(), Some(0));
        for (i, part) in ragdoll.parts().iter().enumerate() {
            assert_eq!(part.joint_index, i);
            let pos = ragdoll
                .joint_position(i)
                .unwrap_or_else(|e| panic!("pos {i}: {e}"));
            assert!(pos.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn max_sized_chain_builds_and_limit_error_display() {
        // MAX_RAGDOLL_PARTS == MAX_JOINTS; skeleton cannot exceed it, so the ragdoll
        // defensive limit is validated via the error type itself.
        let err = RagdollError::TooManyJoints {
            count: MAX_RAGDOLL_PARTS + 1,
        };
        let msg = err.to_string();
        assert!(msg.contains("exceeds"));

        // A modest chain builds fine.
        let mut joints = Vec::new();
        for i in 0..8 {
            let parent = if i == 0 { None } else { Some((i - 1) as u16) };
            joints.push(rest_joint(&format!("j{i}"), parent, [0.0, 0.2, 0.0]));
        }
        let skeleton = SkeletonAsset::from_rest_pose(joints).unwrap();
        let pose = make_pose(&skeleton);
        let config = RagdollConfig::default();
        let ragdoll =
            Ragdoll::from_skeleton(&skeleton, &pose, &config, Some(default_world_config()))
                .unwrap();
        assert_eq!(ragdoll.len(), 8);
        assert_eq!(ragdoll.constraints().len(), 14); // 7 edges * 2
    }

    #[test]
    fn invalid_config_rejected() {
        let bad = RagdollConfig {
            mass_per_joint: f32::NAN,
            ..RagdollConfig::default()
        };
        let err = bad.validate().unwrap_err();
        assert!(matches!(err, RagdollError::NonFinite("mass_per_joint")));

        let bad2 = RagdollConfig {
            min_angle: 1.0,
            max_angle: 0.5,
            ..RagdollConfig::default()
        };
        let err = bad2.validate().unwrap_err();
        assert!(matches!(err, RagdollError::InvalidConfig(_)));

        let bad3 = RagdollConfig {
            radius: -1.0,
            ..RagdollConfig::default()
        };
        assert!(bad3.validate().is_err());
    }

    #[test]
    fn pose_mismatch_rejected() {
        let skeleton = make_chain_skeleton();
        let other = SkeletonAsset::from_rest_pose(vec![
            rest_joint("root", None, [0.0, 0.0, 0.0]),
            rest_joint("child", Some(0), [0.0, 1.0, 0.0]),
        ])
        .unwrap();
        let pose = make_pose(&other);
        let config = RagdollConfig::default();
        let err = Ragdoll::from_skeleton(&skeleton, &pose, &config, None).unwrap_err();
        assert!(matches!(err, RagdollError::PoseMismatch));
    }

    #[test]
    fn step_fixed_is_deterministic() {
        let skeleton = make_chain_skeleton();
        let pose = make_pose(&skeleton);
        let config = RagdollConfig::default();
        let wc = Some(default_world_config());
        let mut a = Ragdoll::from_skeleton(&skeleton, &pose, &config, wc.clone()).unwrap();
        let mut b = Ragdoll::from_skeleton(&skeleton, &pose, &config, wc).unwrap();
        for _ in 0..120 {
            let ra = a.step_fixed().unwrap();
            let rb = b.step_fixed().unwrap();
            assert_eq!(ra, rb);
        }
        for i in 0..skeleton.len() {
            assert_eq!(a.joint_position(i).unwrap(), b.joint_position(i).unwrap());
            assert_eq!(
                a.joint_orientation(i).unwrap(),
                b.joint_orientation(i).unwrap()
            );
            assert_eq!(
                a.joint_linear_velocity(i).unwrap(),
                b.joint_linear_velocity(i).unwrap()
            );
        }
    }

    #[test]
    fn gravity_pulls_dynamic_bodies_down() {
        let skeleton = make_chain_skeleton();
        let pose = make_pose(&skeleton);
        let config = RagdollConfig {
            pin_root: false,
            ..RagdollConfig::default()
        };
        let mut ragdoll =
            Ragdoll::from_skeleton(&skeleton, &pose, &config, Some(default_world_config()))
                .unwrap();
        let y0 = ragdoll.joint_position(3).unwrap()[1];
        for _ in 0..30 {
            ragdoll.step_fixed().unwrap();
        }
        let y1 = ragdoll.joint_position(3).unwrap()[1];
        assert!(y1 < y0, "expected head to fall: y0={y0} y1={y1}");
        assert!(y1.is_finite());
    }

    #[test]
    fn constraints_keep_chain_together() {
        let skeleton = make_chain_skeleton();
        let pose = make_pose(&skeleton);
        let config = RagdollConfig {
            pin_root: true,
            ..RagdollConfig::default()
        };
        let mut ragdoll =
            Ragdoll::from_skeleton(&skeleton, &pose, &config, Some(default_world_config()))
                .unwrap();
        // Kick the head.
        ragdoll.apply_impulse_to_joint(3, [5.0, 0.0, 0.0]).unwrap();
        for _ in 0..120 {
            ragdoll.step_fixed().unwrap();
        }
        // All positions finite and distances between adjacent joints remain bounded.
        for i in 0..skeleton.len() {
            let p = ragdoll.joint_position(i).unwrap();
            assert!(
                p.iter().all(|v| v.is_finite()),
                "joint {i} non-finite: {p:?}"
            );
            assert!(
                p.iter().all(|v| v.abs() < 100.0),
                "joint {i} escaped: {p:?}"
            );
        }
        let p0 = ragdoll.joint_position(0).unwrap();
        let p1 = ragdoll.joint_position(1).unwrap();
        let p2 = ragdoll.joint_position(2).unwrap();
        let p3 = ragdoll.joint_position(3).unwrap();
        let d01 = vec3_len_sq(vec3_sub(p1, p0)).sqrt();
        let d12 = vec3_len_sq(vec3_sub(p2, p1)).sqrt();
        let d23 = vec3_len_sq(vec3_sub(p3, p2)).sqrt();
        // Rest distances are 1.0, 1.0, 0.5; allow generous solver tolerance.
        assert!(d01 < 2.0, "d01={d01}");
        assert!(d12 < 2.0, "d12={d12}");
        assert!(d23 < 1.5, "d23={d23}");
        assert!(d01 > 0.1, "d01 collapsed: {d01}");
        assert!(d12 > 0.1, "d12 collapsed: {d12}");
        assert!(d23 > 0.05, "d23 collapsed: {d23}");
    }

    #[test]
    fn apply_impulse_changes_velocity() {
        let skeleton = make_chain_skeleton();
        let pose = make_pose(&skeleton);
        let config = RagdollConfig::default();
        let mut ragdoll = Ragdoll::from_skeleton(
            &skeleton,
            &pose,
            &config,
            Some(WorldConfig {
                gravity: [0.0, 0.0, 0.0],
                ..default_world_config()
            }),
        )
        .unwrap();
        let v0 = ragdoll.joint_linear_velocity(2).unwrap();
        assert_eq!(v0, [0.0, 0.0, 0.0]);
        ragdoll.apply_impulse_to_joint(2, [1.0, 2.0, 0.0]).unwrap();
        let v1 = ragdoll.joint_linear_velocity(2).unwrap();
        assert!(v1[0] > 0.0);
        assert!(v1[1] > 0.0);
    }

    #[test]
    fn reset_to_pose_restores_transforms_and_velocities() {
        let skeleton = make_chain_skeleton();
        let pose = make_pose(&skeleton);
        let config = RagdollConfig::default();
        let mut ragdoll =
            Ragdoll::from_skeleton(&skeleton, &pose, &config, Some(default_world_config()))
                .unwrap();
        let initial: Vec<Vec3> = (0..ragdoll.len())
            .map(|i| ragdoll.joint_position(i).unwrap())
            .collect();
        ragdoll.apply_impulse_to_joint(1, [3.0, 0.0, 0.0]).unwrap();
        for _ in 0..30 {
            ragdoll.step_fixed().unwrap();
        }
        // Ensure it moved.
        let moved = ragdoll.joint_position(1).unwrap();
        assert!(vec3_len_sq(vec3_sub(moved, initial[1])) > 0.0001);
        ragdoll.reset_to_pose(&skeleton, &pose, &config).unwrap();
        for (i, expected) in initial.iter().enumerate() {
            let actual = ragdoll.joint_position(i).unwrap();
            for axis in 0..3 {
                assert!(
                    (actual[axis] - expected[axis]).abs() < 1.0e-4,
                    "joint {i} axis {axis}: {actual:?} vs {expected:?}"
                );
            }
            let vel = ragdoll.joint_linear_velocity(i).unwrap();
            assert_eq!(vel, [0.0, 0.0, 0.0], "joint {i} velocity not reset");
        }
    }

    #[test]
    fn pinned_root_stays_in_place() {
        let skeleton = make_chain_skeleton();
        let pose = make_pose(&skeleton);
        let config = RagdollConfig {
            pin_root: true,
            ..RagdollConfig::default()
        };
        let mut ragdoll =
            Ragdoll::from_skeleton(&skeleton, &pose, &config, Some(default_world_config()))
                .unwrap();
        let root0 = ragdoll.joint_position(0).unwrap();
        ragdoll.apply_impulse_to_joint(3, [2.0, 0.0, 1.0]).unwrap();
        for _ in 0..120 {
            ragdoll.step_fixed().unwrap();
        }
        let root1 = ragdoll.joint_position(0).unwrap();
        for axis in 0..3 {
            assert!(
                (root1[axis] - root0[axis]).abs() < 1.0e-3,
                "root moved: {root0:?} -> {root1:?}"
            );
        }
    }

    #[test]
    fn extreme_impulse_and_dt_remain_finite() {
        let skeleton = make_chain_skeleton();
        let pose = make_pose(&skeleton);
        let config = RagdollConfig::default();
        let mut ragdoll =
            Ragdoll::from_skeleton(&skeleton, &pose, &config, Some(default_world_config()))
                .unwrap();
        // Large but valid impulse.
        ragdoll
            .apply_impulse_to_joint(2, [1000.0, -1000.0, 500.0])
            .unwrap();
        // Very small dt and normal dt steps should not produce NaN.
        ragdoll.step(0.001).unwrap();
        ragdoll.step_fixed().unwrap();
        for i in 0..ragdoll.len() {
            let p = ragdoll.joint_position(i).unwrap();
            let v = ragdoll.joint_linear_velocity(i).unwrap();
            assert!(p.iter().all(|x| x.is_finite()), "pos non-finite {i}: {p:?}");
            assert!(v.iter().all(|x| x.is_finite()), "vel non-finite {i}: {v:?}");
        }
        // Invalid dt is rejected.
        let err = ragdoll.step(f32::NAN).unwrap_err();
        assert!(matches!(err, RagdollError::Physics(_)));
        let err = ragdoll.step(0.0).unwrap_err();
        assert!(matches!(err, RagdollError::Physics(_)));
    }

    #[test]
    fn unknown_joint_and_bad_impulse_rejected() {
        let skeleton = make_chain_skeleton();
        let pose = make_pose(&skeleton);
        let config = RagdollConfig::default();
        let mut ragdoll =
            Ragdoll::from_skeleton(&skeleton, &pose, &config, Some(default_world_config()))
                .unwrap();
        let err = ragdoll.joint_position(99).unwrap_err();
        assert!(matches!(err, RagdollError::UnknownJoint(99)));
        let err = ragdoll
            .apply_impulse_to_joint(0, [f32::NAN, 0.0, 0.0])
            .unwrap_err();
        assert!(matches!(err, RagdollError::NonFinite("impulse")));
        let err = ragdoll
            .apply_impulse_to_joint(0, [1.0e9, 0.0, 0.0])
            .unwrap_err();
        assert!(matches!(err, RagdollError::LimitExceeded("impulse")));
    }

    #[test]
    fn settled_detection_works() {
        let skeleton = make_chain_skeleton();
        let pose = make_pose(&skeleton);
        let config = RagdollConfig {
            pin_root: true,
            ..RagdollConfig::default()
        };
        let mut ragdoll = Ragdoll::from_skeleton(
            &skeleton,
            &pose,
            &config,
            Some(WorldConfig {
                gravity: [0.0, 0.0, 0.0],
                ..default_world_config()
            }),
        )
        .unwrap();
        assert!(ragdoll.is_settled(0.01, 0.01).unwrap());
        ragdoll.apply_impulse_to_joint(2, [1.0, 0.0, 0.0]).unwrap();
        assert!(!ragdoll.is_settled(0.01, 0.01).unwrap());
    }

    #[test]
    fn joint_override_changes_mass_radius_shape_and_motion() {
        let skeleton = make_chain_skeleton();
        let pose = make_pose(&skeleton);
        let config = RagdollConfig {
            pin_root: false,
            ..RagdollConfig::default()
        };
        let mut overrides = BTreeMap::new();
        overrides.insert(
            1,
            JointRagdollOverride {
                mass_scale: Some(10.0),
                radius_scale: Some(2.0),
                shape: Some(JointShapeOverride::Cuboid {
                    half_extents: [0.2, 0.3, 0.2],
                }),
                angular_limit: None,
                local_axis: None,
                kinematic: Some(true),
            },
        );
        overrides.insert(
            2,
            JointRagdollOverride {
                shape: Some(JointShapeOverride::Sphere { radius: 0.25 }),
                ..JointRagdollOverride::default()
            },
        );
        let ragdoll = Ragdoll::from_skeleton_with_overrides(
            &skeleton,
            &pose,
            &config,
            Some(default_world_config()),
            &overrides,
        )
        .unwrap();

        let p1 = ragdoll.parts().iter().find(|p| p.joint_index == 1).unwrap();
        let p2 = ragdoll.parts().iter().find(|p| p.joint_index == 2).unwrap();
        let p3 = ragdoll.parts().iter().find(|p| p.joint_index == 3).unwrap();
        assert_eq!(
            p1.shape,
            Shape::Box {
                half_extents: [0.2, 0.3, 0.2]
            }
        );
        assert_eq!(p2.shape, Shape::Sphere { radius: 0.25 });
        assert_eq!(
            p3.shape,
            Shape::Sphere {
                radius: config.radius * config.scale
            }
        );

        let b1 = ragdoll.world().body(p1.body).unwrap();
        let b3 = ragdoll.world().body(p3.body).unwrap();
        assert_eq!(b1.mass(), config.mass_per_joint * 10.0);
        assert_eq!(b3.mass(), config.mass_per_joint);
        assert_eq!(b1.motion(), BodyMotion::Kinematic);
        assert_eq!(b3.motion(), BodyMotion::Dynamic);
        assert_eq!(ragdoll.joint_overrides(), &overrides);
    }

    #[test]
    fn joint_override_mass_scale_affects_impulse_response() {
        let skeleton = make_chain_skeleton();
        let pose = make_pose(&skeleton);
        let base_cfg = RagdollConfig {
            pin_root: true,
            ..RagdollConfig::default()
        };
        let world_cfg = Some(WorldConfig {
            gravity: [0.0, 0.0, 0.0],
            ..default_world_config()
        });
        let mut light =
            Ragdoll::from_skeleton(&skeleton, &pose, &base_cfg, world_cfg.clone()).unwrap();
        let mut heavy_overrides = BTreeMap::new();
        heavy_overrides.insert(
            2,
            JointRagdollOverride {
                mass_scale: Some(10.0),
                ..JointRagdollOverride::default()
            },
        );
        let mut heavy = Ragdoll::from_skeleton_with_overrides(
            &skeleton,
            &pose,
            &base_cfg,
            world_cfg,
            &heavy_overrides,
        )
        .unwrap();

        light.apply_impulse_to_joint(2, [1.0, 0.0, 0.0]).unwrap();
        heavy.apply_impulse_to_joint(2, [1.0, 0.0, 0.0]).unwrap();
        let v_light = light.joint_linear_velocity(2).unwrap()[0];
        let v_heavy = heavy.joint_linear_velocity(2).unwrap()[0];
        assert!(v_light > v_heavy * 2.0, "light={v_light} heavy={v_heavy}");
        assert!(v_heavy > 0.0);
    }

    #[test]
    fn different_joint_limits_behave_differently() {
        let skeleton = make_chain_skeleton();
        let pose = make_pose(&skeleton);
        let config = RagdollConfig {
            pin_root: true,
            max_angle: PI,
            ..RagdollConfig::default()
        };
        let world_cfg = Some(WorldConfig {
            gravity: [0.0, 0.0, 0.0],
            fixed_dt: 1.0 / 120.0,
            substeps: 4,
            solver_iterations: 16,
            ground_y: None,
            contact_slop: 0.005,
            restitution_threshold: 0.5,
        });

        let mut tight_overrides = BTreeMap::new();
        tight_overrides.insert(
            1,
            JointRagdollOverride {
                angular_limit: Some((0.0, 0.05)),
                ..JointRagdollOverride::default()
            },
        );
        tight_overrides.insert(
            2,
            JointRagdollOverride {
                angular_limit: Some((0.0, 1.2)),
                ..JointRagdollOverride::default()
            },
        );
        let mut ragdoll = Ragdoll::from_skeleton_with_overrides(
            &skeleton,
            &pose,
            &config,
            world_cfg,
            &tight_overrides,
        )
        .unwrap();

        ragdoll.apply_impulse_to_joint(1, [8.0, 0.0, 0.0]).unwrap();
        ragdoll.apply_impulse_to_joint(2, [8.0, 0.0, 0.0]).unwrap();
        for _ in 0..180 {
            ragdoll.step_fixed().unwrap();
        }

        let p0 = ragdoll.joint_position(0).unwrap();
        let p1 = ragdoll.joint_position(1).unwrap();
        let p2 = ragdoll.joint_position(2).unwrap();
        let d1x = (p1[0] - p0[0]).abs();
        let d2x = (p2[0] - p1[0]).abs();
        assert!(
            d1x < 0.35,
            "tight joint deflected too much: dx={d1x} p0={p0:?} p1={p1:?}"
        );
        assert!(
            d2x > d1x + 0.05,
            "looser joint should deflect more: d1x={d1x} d2x={d2x} p1={p1:?} p2={p2:?}"
        );
    }

    #[test]
    fn local_axis_override_is_applied_and_keeps_sim_finite() {
        let skeleton = make_chain_skeleton();
        let pose = make_pose(&skeleton);
        let config = RagdollConfig {
            pin_root: true,
            ..RagdollConfig::default()
        };
        let mut overrides = BTreeMap::new();
        overrides.insert(
            1,
            JointRagdollOverride {
                local_axis: Some([1.0, 0.0, 0.0]),
                angular_limit: Some((0.0, 0.2)),
                ..JointRagdollOverride::default()
            },
        );
        let mut ragdoll = Ragdoll::from_skeleton_with_overrides(
            &skeleton,
            &pose,
            &config,
            Some(default_world_config()),
            &overrides,
        )
        .unwrap();
        ragdoll.apply_impulse_to_joint(2, [0.0, 0.0, 4.0]).unwrap();
        for _ in 0..120 {
            ragdoll.step_fixed().unwrap();
        }
        for i in 0..ragdoll.len() {
            let p = ragdoll.joint_position(i).unwrap();
            assert!(p.iter().all(|v| v.is_finite()), "joint {i} pos {p:?}");
        }
    }

    #[test]
    fn invalid_joint_overrides_are_rejected_without_partial_state() {
        let skeleton = make_chain_skeleton();
        let pose = make_pose(&skeleton);
        let config = RagdollConfig::default();

        let mut unknown = BTreeMap::new();
        unknown.insert(99, JointRagdollOverride::default());
        let err = Ragdoll::from_skeleton_with_overrides(&skeleton, &pose, &config, None, &unknown)
            .unwrap_err();
        assert!(matches!(err, RagdollError::UnknownJointOverride(99)));

        let mut bad_mass = BTreeMap::new();
        bad_mass.insert(
            1,
            JointRagdollOverride {
                mass_scale: Some(-1.0),
                ..JointRagdollOverride::default()
            },
        );
        let err = Ragdoll::from_skeleton_with_overrides(&skeleton, &pose, &config, None, &bad_mass)
            .unwrap_err();
        assert!(matches!(
            err,
            RagdollError::InvalidJointOverride { joint: 1, .. }
        ));

        let mut bad_axis = BTreeMap::new();
        bad_axis.insert(
            1,
            JointRagdollOverride {
                local_axis: Some([0.0, 0.0, 0.0]),
                ..JointRagdollOverride::default()
            },
        );
        let err = Ragdoll::from_skeleton_with_overrides(&skeleton, &pose, &config, None, &bad_axis)
            .unwrap_err();
        assert!(matches!(
            err,
            RagdollError::InvalidJointOverride { joint: 1, .. }
        ));

        let mut bad_limit = BTreeMap::new();
        bad_limit.insert(
            2,
            JointRagdollOverride {
                angular_limit: Some((1.0, f32::NAN)),
                ..JointRagdollOverride::default()
            },
        );
        let err =
            Ragdoll::from_skeleton_with_overrides(&skeleton, &pose, &config, None, &bad_limit)
                .unwrap_err();
        assert!(matches!(
            err,
            RagdollError::InvalidJointOverride { joint: 2, .. }
        ));

        let mut too_many = BTreeMap::new();
        for i in 0..=skeleton.len() {
            too_many.insert(i, JointRagdollOverride::default());
        }
        let err = Ragdoll::from_skeleton_with_overrides(&skeleton, &pose, &config, None, &too_many)
            .unwrap_err();
        assert!(matches!(err, RagdollError::LimitExceeded(_)));

        // A valid build still works afterwards (no partial state from failed calls).
        let ok = Ragdoll::from_skeleton(&skeleton, &pose, &config, Some(default_world_config()));
        assert!(ok.is_ok());
    }

    #[test]
    fn reset_to_pose_preserves_overrides_and_remains_deterministic() {
        let skeleton = make_chain_skeleton();
        let pose = make_pose(&skeleton);
        let config = RagdollConfig::default();
        let mut overrides = BTreeMap::new();
        overrides.insert(
            1,
            JointRagdollOverride {
                mass_scale: Some(3.0),
                radius_scale: Some(1.5),
                angular_limit: Some((0.0, 0.4)),
                local_axis: Some([0.0, 1.0, 0.0]),
                shape: Some(JointShapeOverride::Sphere { radius: 0.08 }),
                kinematic: None,
            },
        );
        let world_cfg = Some(default_world_config());
        let mut a = Ragdoll::from_skeleton_with_overrides(
            &skeleton,
            &pose,
            &config,
            world_cfg.clone(),
            &overrides,
        )
        .unwrap();
        let mut b =
            Ragdoll::from_skeleton_with_overrides(&skeleton, &pose, &config, world_cfg, &overrides)
                .unwrap();

        a.apply_impulse_to_joint(2, [2.0, 0.0, 0.0]).unwrap();
        b.apply_impulse_to_joint(2, [2.0, 0.0, 0.0]).unwrap();
        for _ in 0..40 {
            a.step_fixed().unwrap();
            b.step_fixed().unwrap();
        }
        a.reset_to_pose(&skeleton, &pose, &config).unwrap();
        b.reset_to_pose(&skeleton, &pose, &config).unwrap();

        assert_eq!(a.joint_overrides(), &overrides);
        assert_eq!(b.joint_overrides(), &overrides);
        for i in 0..skeleton.len() {
            assert_eq!(a.joint_position(i).unwrap(), b.joint_position(i).unwrap());
            assert_eq!(a.joint_linear_velocity(i).unwrap(), [0.0, 0.0, 0.0]);
        }
        let p1 = a.parts().iter().find(|p| p.joint_index == 1).unwrap();
        assert_eq!(p1.shape, Shape::Sphere { radius: 0.08 });
        let b1 = a.world().body(p1.body).unwrap();
        assert_eq!(b1.mass(), config.mass_per_joint * 3.0);
    }

    #[test]
    fn config_ogon_round_trip_without_overrides() {
        let config = RagdollConfig {
            shape: RagdollShapeKind::Cuboid,
            mass_per_joint: 2.5,
            radius: 0.1,
            half_height: 0.2,
            scale: 1.5,
            linear_damping: 0.3,
            angular_damping: 0.4,
            restitution: 0.2,
            friction: 0.7,
            min_angle: 0.1,
            max_angle: 1.2,
            pin_root: true,
        };
        let ogon = config
            .to_ogon_string()
            .unwrap_or_else(|e| panic!("encode: {e}"));
        let decoded = RagdollConfig::from_ogon_str(&ogon).unwrap_or_else(|e| panic!("decode: {e}"));
        assert_eq!(decoded, config);
        let ogon2 = decoded
            .to_ogon_string()
            .unwrap_or_else(|e| panic!("re-encode: {e}"));
        assert_eq!(ogon, ogon2, "OGON round-trip must be deterministic");
    }

    #[test]
    fn config_ogon_round_trip_with_overrides() {
        let config = RagdollConfig::default();
        let mut overrides = BTreeMap::new();
        overrides.insert(
            1,
            JointRagdollOverride {
                mass_scale: Some(2.0),
                radius_scale: Some(1.5),
                shape: Some(JointShapeOverride::Sphere { radius: 0.12 }),
                angular_limit: Some((0.0, 0.7)),
                local_axis: Some([0.0, 0.0, 1.0]),
                kinematic: Some(false),
            },
        );
        overrides.insert(
            3,
            JointRagdollOverride {
                mass_scale: Some(0.5),
                radius_scale: None,
                shape: Some(JointShapeOverride::Cuboid {
                    half_extents: [0.05, 0.2, 0.05],
                }),
                angular_limit: None,
                local_axis: None,
                kinematic: Some(true),
            },
        );
        let ogon = config
            .to_ogon_string_with_overrides(&overrides)
            .unwrap_or_else(|e| panic!("encode: {e}"));
        let (decoded_config, decoded_overrides) =
            RagdollConfig::from_ogon_str_with_overrides(&ogon)
                .unwrap_or_else(|e| panic!("decode: {e}"));
        assert_eq!(decoded_config, config);
        assert_eq!(decoded_overrides, overrides);
        let ogon2 = decoded_config
            .to_ogon_string_with_overrides(&decoded_overrides)
            .unwrap_or_else(|e| panic!("re-encode: {e}"));
        assert_eq!(ogon, ogon2);
    }

    #[test]
    fn config_ogon_rejects_json_and_bad_inputs() {
        let err = RagdollConfig::from_ogon_str("{\"shape\":\"sphere\"}").unwrap_err();
        assert!(matches!(err, RagdollError::JsonNotAllowed));

        let config = RagdollConfig::default();
        let mut ogon = config.to_ogon_string().unwrap();
        ogon = ogon.replace("max_angle", "max_angle_bad");
        let err = RagdollConfig::from_ogon_str(&ogon).unwrap_err();
        assert!(matches!(err, RagdollError::InvalidOgon(_)));

        let bad = RagdollConfig {
            mass_per_joint: f32::NAN,
            ..RagdollConfig::default()
        };
        let err = bad.to_ogon_string().unwrap_err();
        assert!(matches!(err, RagdollError::NonFinite("mass_per_joint")));
    }

    #[test]
    fn config_ogon_rejects_invalid_overrides_and_limits() {
        let config = RagdollConfig::default();
        let mut overrides = BTreeMap::new();
        overrides.insert(
            99,
            JointRagdollOverride {
                mass_scale: Some(0.0),
                ..JointRagdollOverride::default()
            },
        );
        let err = config
            .to_ogon_string_with_overrides(&overrides)
            .unwrap_err();
        assert!(matches!(
            err,
            RagdollError::InvalidJointOverride { .. } | RagdollError::InvalidOgon(_)
        ));

        // Too large payload limit guard.
        let huge = " ".repeat(MAX_RAGDOLL_OGON_BYTES + 1);
        let err = RagdollConfig::from_ogon_str(&huge).unwrap_err();
        assert!(matches!(err, RagdollError::OgonTooLarge { .. }));
    }

    #[test]
    fn snapshot_restore_round_trip_and_deterministic_continuation() {
        let skeleton = make_chain_skeleton();
        let pose = make_pose(&skeleton);
        let config = RagdollConfig::default();
        let wc = Some(default_world_config());
        let mut a = Ragdoll::from_skeleton(&skeleton, &pose, &config, wc.clone()).unwrap();
        let mut b = Ragdoll::from_skeleton(&skeleton, &pose, &config, wc.clone()).unwrap();

        for _ in 0..60 {
            a.step_fixed().unwrap();
            b.step_fixed().unwrap();
        }
        // Diverge b a bit, then restore from a snapshot.
        b.apply_impulse_to_joint(3, [2.0, 0.0, 0.0]).unwrap();
        b.step_fixed().unwrap();
        let snap = a.snapshot_state().unwrap();
        b.restore_state(&snap).unwrap();

        for i in 0..skeleton.len() {
            assert_eq!(a.joint_position(i).unwrap(), b.joint_position(i).unwrap());
            assert_eq!(
                a.joint_orientation(i).unwrap(),
                b.joint_orientation(i).unwrap()
            );
            assert_eq!(
                a.joint_linear_velocity(i).unwrap(),
                b.joint_linear_velocity(i).unwrap()
            );
        }

        // Continuation after restore must match control run.
        for _ in 0..120 {
            let ra = a.step_fixed().unwrap();
            let rb = b.step_fixed().unwrap();
            assert_eq!(ra, rb);
        }
        for i in 0..skeleton.len() {
            assert_eq!(a.joint_position(i).unwrap(), b.joint_position(i).unwrap());
            assert_eq!(
                a.joint_orientation(i).unwrap(),
                b.joint_orientation(i).unwrap()
            );
            assert_eq!(
                a.joint_linear_velocity(i).unwrap(),
                b.joint_linear_velocity(i).unwrap()
            );
        }
    }

    #[test]
    fn restore_state_rejects_invalid_state_without_mutation() {
        let skeleton = make_chain_skeleton();
        let pose = make_pose(&skeleton);
        let config = RagdollConfig::default();
        let mut ragdoll =
            Ragdoll::from_skeleton(&skeleton, &pose, &config, Some(default_world_config()))
                .unwrap();
        ragdoll.apply_impulse_to_joint(2, [1.0, 0.5, 0.0]).unwrap();
        ragdoll.step_fixed().unwrap();
        let before = ragdoll.snapshot_state().unwrap();

        // Wrong size
        let mut bad = before.clone();
        bad.bodies.pop();
        let err = ragdoll.restore_state(&bad).unwrap_err();
        assert!(matches!(err, RagdollError::StateMismatch(_)));
        assert_eq!(ragdoll.snapshot_state().unwrap(), before);

        // Wrong joint index
        let mut bad = before.clone();
        bad.bodies[1].joint_index = 999;
        let err = ragdoll.restore_state(&bad).unwrap_err();
        assert!(matches!(
            err,
            RagdollError::StateMismatch(_) | RagdollError::InvalidState(_)
        ));
        assert_eq!(ragdoll.snapshot_state().unwrap(), before);

        // NaN position
        let mut bad = before.clone();
        bad.bodies[0].position[0] = f32::NAN;
        let err = ragdoll.restore_state(&bad).unwrap_err();
        assert!(matches!(err, RagdollError::NonFinite(_)));
        assert_eq!(ragdoll.snapshot_state().unwrap(), before);

        // Bad root
        let mut bad = before.clone();
        bad.root_joint = Some(42);
        let err = ragdoll.restore_state(&bad).unwrap_err();
        assert!(matches!(
            err,
            RagdollError::StateMismatch(_) | RagdollError::InvalidState(_)
        ));
        assert_eq!(ragdoll.snapshot_state().unwrap(), before);
    }

    #[test]
    fn state_ogon_round_trip_and_json_reject() {
        let skeleton = make_chain_skeleton();
        let pose = make_pose(&skeleton);
        let config = RagdollConfig::default();
        let mut ragdoll =
            Ragdoll::from_skeleton(&skeleton, &pose, &config, Some(default_world_config()))
                .unwrap();
        for _ in 0..30 {
            ragdoll.step_fixed().unwrap();
        }
        let state = ragdoll.snapshot_state().unwrap();
        let ogon = state
            .to_ogon_string()
            .unwrap_or_else(|e| panic!("encode: {e}"));
        let decoded = RagdollState::from_ogon_str(&ogon).unwrap_or_else(|e| panic!("decode: {e}"));
        assert_eq!(decoded, state);
        let ogon2 = decoded
            .to_ogon_string()
            .unwrap_or_else(|e| panic!("re-encode: {e}"));
        assert_eq!(ogon, ogon2);

        let err = RagdollState::from_ogon_str("{\"bodies\":[]}").unwrap_err();
        assert!(matches!(err, RagdollError::JsonNotAllowed));
    }

    #[test]
    fn save_load_ogon_helpers_round_trip() {
        let skeleton = make_chain_skeleton();
        let pose = make_pose(&skeleton);
        let config = RagdollConfig {
            pin_root: true,
            ..RagdollConfig::default()
        };
        let mut overrides = BTreeMap::new();
        overrides.insert(
            2,
            JointRagdollOverride {
                mass_scale: Some(1.5),
                angular_limit: Some((0.0, 0.5)),
                ..JointRagdollOverride::default()
            },
        );
        let mut ragdoll = Ragdoll::from_skeleton_with_overrides(
            &skeleton,
            &pose,
            &config,
            Some(default_world_config()),
            &overrides,
        )
        .unwrap();
        for _ in 0..40 {
            ragdoll.step_fixed().unwrap();
        }
        let (config_ogon, state_ogon) = ragdoll.save_to_ogon(&config).unwrap();
        let mut loaded = Ragdoll::load_from_ogon(
            &skeleton,
            &pose,
            &config_ogon,
            &state_ogon,
            Some(default_world_config()),
        )
        .unwrap();
        for i in 0..skeleton.len() {
            assert_eq!(
                ragdoll.joint_position(i).unwrap(),
                loaded.joint_position(i).unwrap()
            );
            assert_eq!(
                ragdoll.joint_orientation(i).unwrap(),
                loaded.joint_orientation(i).unwrap()
            );
        }
        // Continue both deterministically.
        for _ in 0..30 {
            let a = ragdoll.step_fixed().unwrap();
            let b = loaded.step_fixed().unwrap();
            assert_eq!(a, b);
        }
    }
}
