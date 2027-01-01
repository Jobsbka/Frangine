//! Deterministic N-bone inverse kinematics chains on `PGA3D` motors and poses.
//!
//! This module complements the analytic two-bone solver in [`crate::ga_ik`]
//! with a general chain solver for `2..=MAX_IK_CHAIN_JOINTS` bones. Two
//! iterative algorithms are provided through [`IkSolverKind`]:
//!
//! - `FABRIK`: forward/backward reaching passes over joint positions.
//! - `CCD`: cyclic coordinate descent rotating each joint toward the target.
//!
//! # Model and units
//!
//! A chain of `n` bones has `n + 1` joint points: root `p[0]`, intermediate
//! joints, and the end effector `p[n]`. Each [`IkChainJoint`] belongs to one
//! bone: `offset` is the rest translation from this joint to the next joint in
//! the joint's local frame, its Euclidean norm is the bone length (in the
//! world linear unit, for example meters), and the normalized offset is the
//! local bone axis. Rotational limits are expressed in radians.
//!
//! All solver inputs and outputs are in world space. `root` and `target` are
//! world points, and `pole` (when present) is a world point that selects the
//! side of the root-to-target axis toward which the chain bends. A pole that
//! is non-finite or collinear with the root-to-target axis is rejected with
//! [`IkChainError::DegeneratePole`].
//!
//! # Joint limits and weights
//!
//! [`IkJointLimit`] has two independent kinds:
//!
//! - Bend angle limits: for joint `0` the angle is measured against
//!   `base_direction`; for joint `i > 0` it is the interior angle between bone
//!   `i - 1` and bone `i`. The allowed range is `[min_angle, max_angle]` within
//!   `[0, PI]`.
//! - Twist limits: the local rotation around the bone axis relative to the
//!   skeleton rest orientation, clamped to `[min_twist, max_twist]` within
//!   `[-PI, PI]`. Twist limits are applied when solving onto a [`Pose`] and
//!   never change bone directions.
//!
//! A positive `softness` compresses angles approaching a hard bound with the
//! smooth exponential falloff `limit + span * (1 - exp(-overshoot / softness))`
//! before the final hard clamp, matching the soft-limit contract of
//! [`crate::ga_ik`]. `softness == 0` is a hard clamp. Per-joint `weight` in
//! `[0, 1]` scales each joint's iterative update (`0` freezes the joint
//! direction, `1` is full response).
//!
//! # Determinism and transactionality
//!
//! Solves are pure functions: identical inputs produce bit-identical outputs,
//! including [`IkChainSolution::joint_motors`]. Iteration order is fixed (CCD
//! visits joints from the end effector toward the root). All inputs, chain
//! joints, limits, weights, tolerances, and pose/skeleton compatibility are
//! validated before any computation mutates state. [`IkChain::apply_to_pose`]
//! commits local transforms transactionally and restores the complete pose if
//! any stage fails.
//!
//! JSON serialization uses the strict schema version
//! [`IK_CHAIN_SCHEMA_VERSION`] (`1`) through [`crate::json`]; unknown fields,
//! missing fields, wrong types, non-finite values, and invalid limits are
//! rejected.

use std::fmt;

use crate::ga::{GaError, Motor};
use crate::json;
use crate::skeleton::{Pose, SkeletonAsset, SkeletonError, MAX_JOINTS};

/// Maximum number of bones in an IK chain.
///
/// Matches the skeleton joint budget; every chain needs `n + 1` skeleton
/// joints in [`IkChain::apply_to_pose`].
pub const MAX_IK_CHAIN_JOINTS: usize = MAX_JOINTS;

/// Minimum number of bones in an IK chain.
pub const MIN_IK_CHAIN_JOINTS: usize = 2;

/// Maximum accepted iteration count for iterative solvers.
pub const MAX_IK_ITERATIONS: u32 = 4096;

/// Schema version of the JSON representation of an [`IkChain`].
pub const IK_CHAIN_SCHEMA_VERSION: u32 = 1;

/// Geometric degeneracy epsilon for lengths, directions, and distances.
const IK_EPSILON: f64 = 1.0e-6;

/// Absolute/relative tolerance for chain-to-skeleton rest offset compatibility.
const COMPAT_TOLERANCE: f64 = 1.0e-3;

const PI_F64: f64 = core::f64::consts::PI;
const PI_F32: f32 = core::f32::consts::PI;

/// Typed errors returned by the N-bone IK chain module.
#[derive(Clone, Debug, PartialEq)]
pub enum IkChainError {
    /// An input value is `NaN`, infinite, or a computed result is non-finite.
    NonFinite,
    /// The chain contains fewer than [`MIN_IK_CHAIN_JOINTS`] bones.
    TooFewJoints {
        /// Supplied bone count.
        count: usize,
    },
    /// The chain contains more than [`MAX_IK_CHAIN_JOINTS`] bones.
    TooManyJoints {
        /// Supplied bone count.
        count: usize,
    },
    /// Bone offset is zero or shorter than the degeneracy epsilon.
    ZeroLengthBone {
        /// Zero-based bone index.
        index: usize,
    },
    /// A direction vector is zero or degenerate.
    DegenerateDirection {
        /// Zero-based bone index, or `0` for the base direction.
        index: usize,
    },
    /// Target coincides with the chain root.
    DegenerateTarget,
    /// Pole point projects to zero on the plane orthogonal to the solve axis.
    DegeneratePole,
    /// Internal geometry became degenerate during a solve.
    DegenerateGeometry,
    /// A skeleton joint index is out of range.
    InvalidJoint {
        /// Offending skeleton joint index.
        joint: usize,
    },
    /// Chain joint indices do not form a consecutive parent-child hierarchy.
    InvalidHierarchy {
        /// Offending skeleton joint index.
        joint: usize,
    },
    /// Chain bone offset disagrees with the skeleton child rest translation.
    IncompatibleOffset {
        /// Skeleton joint whose rest translation disagrees with the chain.
        joint: usize,
    },
    /// Pose buffers do not match the skeleton joint count.
    PoseLengthMismatch,
    /// Number of skeleton joint indices does not equal bones plus one.
    JointCountMismatch {
        /// Expected number of skeleton joint indices.
        expected: usize,
        /// Supplied number of skeleton joint indices.
        actual: usize,
    },
    /// Number of initial directions does not equal the chain bone count.
    DirectionCountMismatch {
        /// Expected number of directions.
        expected: usize,
        /// Supplied number of directions.
        actual: usize,
    },
    /// Joint limits are non-finite, out of range, or inverted.
    InvalidLimit {
        /// Zero-based bone index; `0` for standalone limit validation.
        index: usize,
    },
    /// Per-joint solver weight is outside `[0, 1]`.
    InvalidWeight {
        /// Zero-based bone index.
        index: usize,
    },
    /// Blend weight passed to pose application is outside `[0, 1]`.
    InvalidBlendWeight,
    /// Solver iteration count is zero or exceeds [`MAX_IK_ITERATIONS`].
    InvalidIterations,
    /// Solver tolerance is non-positive.
    InvalidTolerance,
    /// A finite input or intermediate value overflowed the `f32` range.
    Overflow,
    /// JSON structure, field type, or field value is invalid.
    InvalidJson(String),
    /// JSON schema version is not [`IK_CHAIN_SCHEMA_VERSION`].
    UnsupportedSchema(u32),
    /// Underlying strict JSON operation failed.
    Json(json::JsonError),
    /// Underlying Geometric Algebra motor operation failed.
    Ga(GaError),
    /// Underlying skeleton or pose operation failed.
    Skeleton(SkeletonError),
}

impl fmt::Display for IkChainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite => f.write_str("non-finite IK chain input"),
            Self::TooFewJoints { count } => write!(
                f,
                "IK chain has {count} bones; minimum is {MIN_IK_CHAIN_JOINTS}"
            ),
            Self::TooManyJoints { count } => write!(
                f,
                "IK chain has {count} bones; maximum is {MAX_IK_CHAIN_JOINTS}"
            ),
            Self::ZeroLengthBone { index } => {
                write!(f, "IK chain bone {index} has zero or degenerate length")
            }
            Self::DegenerateDirection { index } => {
                write!(f, "IK chain direction {index} is zero or degenerate")
            }
            Self::DegenerateTarget => f.write_str("IK target coincides with the chain root"),
            Self::DegeneratePole => {
                f.write_str("IK pole is degenerate or collinear with the solve axis")
            }
            Self::DegenerateGeometry => f.write_str("IK chain geometry became degenerate"),
            Self::InvalidJoint { joint } => write!(f, "IK joint index {joint} is invalid"),
            Self::InvalidHierarchy { joint } => write!(
                f,
                "IK joint {joint} is not a child of the preceding chain joint"
            ),
            Self::IncompatibleOffset { joint } => write!(
                f,
                "IK bone offset is incompatible with skeleton joint {joint} rest translation"
            ),
            Self::PoseLengthMismatch => {
                f.write_str("pose buffers do not match the skeleton joint count")
            }
            Self::JointCountMismatch { expected, actual } => write!(
                f,
                "IK chain requires {expected} skeleton joint indices, got {actual}"
            ),
            Self::DirectionCountMismatch { expected, actual } => write!(
                f,
                "IK chain requires {expected} initial directions, got {actual}"
            ),
            Self::InvalidLimit { index } => write!(f, "IK joint {index} has invalid limits"),
            Self::InvalidWeight { index } => {
                write!(
                    f,
                    "IK joint {index} weight must be finite and within [0, 1]"
                )
            }
            Self::InvalidBlendWeight => {
                f.write_str("IK blend weight must be finite and within [0, 1]")
            }
            Self::InvalidIterations => {
                write!(f, "IK iterations must be within 1..={MAX_IK_ITERATIONS}")
            }
            Self::InvalidTolerance => f.write_str("IK tolerance must be finite and positive"),
            Self::Overflow => f.write_str("IK chain value overflowed the f32 range"),
            Self::InvalidJson(message) => write!(f, "invalid IK chain JSON: {message}"),
            Self::UnsupportedSchema(version) => {
                write!(f, "unsupported IK chain schema version {version}")
            }
            Self::Json(error) => write!(f, "IK chain JSON error: {error}"),
            Self::Ga(error) => write!(f, "IK chain motor error: {error}"),
            Self::Skeleton(error) => write!(f, "IK chain skeleton error: {error}"),
        }
    }
}

impl std::error::Error for IkChainError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Json(error) => Some(error),
            Self::Ga(error) => Some(error),
            Self::Skeleton(error) => Some(error),
            _ => None,
        }
    }
}

impl From<GaError> for IkChainError {
    fn from(value: GaError) -> Self {
        Self::Ga(value)
    }
}

impl From<SkeletonError> for IkChainError {
    fn from(value: SkeletonError) -> Self {
        Self::Skeleton(value)
    }
}

impl From<json::JsonError> for IkChainError {
    fn from(value: json::JsonError) -> Self {
        Self::Json(value)
    }
}

/// Iterative solver family used by an [`IkChain`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IkSolverKind {
    /// Forward and backward reaching inverse kinematics.
    Fabrik,
    /// Cyclic coordinate descent.
    Ccd,
    /// Two-bone analytic inverse kinematics (law of cosines, deterministic).
    TwoBoneAnalytic,
}

impl IkSolverKind {
    /// Lower-case stable identifier used in JSON.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fabrik => "fabrik",
            Self::Ccd => "ccd",
            Self::TwoBoneAnalytic => "two_bone_analytic",
        }
    }

    /// Parse a stable solver identifier.
    pub fn parse(text: &str) -> Result<Self, IkChainError> {
        match text {
            "fabrik" => Ok(Self::Fabrik),
            "ccd" => Ok(Self::Ccd),
            "two_bone_analytic" => Ok(Self::TwoBoneAnalytic),
            other => Err(IkChainError::InvalidJson(format!(
                "unknown solver kind '{other}'"
            ))),
        }
    }
}

/// Solver settings for an [`IkChain`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IkSolverConfig {
    /// Iterative solver family.
    pub kind: IkSolverKind,
    /// Maximum iterations, in `1..=MAX_IK_ITERATIONS`.
    pub max_iterations: u32,
    /// End-effector convergence tolerance in world linear units, `> 0`.
    pub tolerance: f32,
}

impl Default for IkSolverConfig {
    fn default() -> Self {
        Self {
            kind: IkSolverKind::Fabrik,
            max_iterations: 32,
            tolerance: 1.0e-3,
        }
    }
}

impl IkSolverConfig {
    /// Validate solver settings.
    pub fn validate(&self) -> Result<(), IkChainError> {
        if !self.tolerance.is_finite() {
            return Err(IkChainError::NonFinite);
        }
        if self.tolerance <= 0.0 {
            return Err(IkChainError::InvalidTolerance);
        }
        if self.max_iterations == 0 || self.max_iterations > MAX_IK_ITERATIONS {
            return Err(IkChainError::InvalidIterations);
        }
        Ok(())
    }
}

/// Soft/spring IK parameters for smooth blending with pose or target.
///
/// These parameters control the smooth transition between current pose and
/// IK solution, useful for secondary motion, head tracking, or smooth
/// interpolation between animation frames.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IkSoftParams {
    /// Softness factor in `[0, 1]`; `0` is hard clamp, `1` is fully smooth.
    pub softness: f32,
    /// Inertia factor in `[0, 1]`; controls how quickly the chain responds.
    pub inertia: f32,
}

impl Default for IkSoftParams {
    fn default() -> Self {
        Self {
            softness: 0.5,
            inertia: 0.5,
        }
    }
}

impl IkSoftParams {
    /// Validate soft parameters.
    pub fn validate(&self) -> Result<(), IkChainError> {
        if !self.softness.is_finite() || !self.inertia.is_finite() {
            return Err(IkChainError::NonFinite);
        }
        if self.softness < 0.0 || self.softness > 1.0 {
            return Err(IkChainError::InvalidLimit { index: 0 });
        }
        if self.inertia < 0.0 || self.inertia > 1.0 {
            return Err(IkChainError::InvalidLimit { index: 1 });
        }
        Ok(())
    }
}

/// Look-at/aim configuration for a single joint.
///
/// This helper rotates a joint to face a target direction while clamping
/// the angle within a cone, preventing excessive roll or unnatural rotations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AimConfig {
    /// Target direction in world space, normalized.
    pub target_dir: [f32; 3],
    /// Maximum angle from target before clamping, in `[0, PI]`.
    pub max_cone_angle: f32,
    /// Whether roll is disabled (default: true).
    pub no_roll: bool,
}

impl AimConfig {
    /// Create a look-at configuration with the given target and max cone angle.
    pub fn new(target_dir: [f32; 3], max_cone_angle: f32) -> Result<Self, IkChainError> {
        validate_vec3_f32(target_dir)?;
        let angle = f64::from(max_cone_angle);
        if !(0.0..=PI_F64).contains(&angle) {
            return Err(IkChainError::InvalidLimit { index: 0 });
        }
        let normalized =
            normalize_f32_vec(target_dir).ok_or(IkChainError::DegenerateDirection { index: 0 })?;
        Ok(Self {
            target_dir: normalized,
            max_cone_angle,
            no_roll: true,
        })
    }

    /// Validate aim configuration.
    pub fn validate(&self) -> Result<(), IkChainError> {
        validate_vec3_f32(self.target_dir)?;
        let angle = f64::from(self.max_cone_angle);
        if !(0.0..=PI_F64).contains(&angle) {
            return Err(IkChainError::InvalidLimit { index: 0 });
        }
        Ok(())
    }
}

/// Blend configuration for combining IK solution with keyframe pose/motors.
///
/// This helper allows additive blending of IK results with existing animation
/// poses using weights and joint masks.
#[derive(Clone, Debug, PartialEq)]
pub struct BlendConfig {
    /// Blend weight in `[0, 1]`; `0` preserves original pose, `1` applies IK fully.
    pub weight: f32,
    /// Joint mask: `true` for joints affected by IK, `false` for joints to preserve.
    pub mask: Vec<bool>,
}

impl BlendConfig {
    /// Create a blend config with the given weight and mask.
    pub fn new(weight: f32, mask: Vec<bool>) -> Result<Self, IkChainError> {
        if !weight.is_finite() {
            return Err(IkChainError::NonFinite);
        }
        if !(0.0..=1.0).contains(&weight) {
            return Err(IkChainError::InvalidBlendWeight);
        }
        Ok(Self { weight, mask })
    }

    /// Validate blend configuration.
    pub fn validate(&self) -> Result<(), IkChainError> {
        if !self.weight.is_finite() {
            return Err(IkChainError::NonFinite);
        }
        if !(0.0..=1.0).contains(&self.weight) {
            return Err(IkChainError::InvalidBlendWeight);
        }
        Ok(())
    }
}

/// Bend-angle and twist limits for one chain joint.
///
/// All angles are radians. When `enabled` is `false` the bounds are ignored
/// but every component must still be finite and `softness` must be
/// non-negative.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IkJointLimit {
    /// Whether the limits are enforced.
    pub enabled: bool,
    /// Minimum bend angle relative to the parent/base direction, `[0, PI]`.
    pub min_angle: f32,
    /// Maximum bend angle relative to the parent/base direction, `[0, PI]`.
    pub max_angle: f32,
    /// Minimum twist around the bone axis relative to rest, `[-PI, PI]`.
    pub min_twist: f32,
    /// Maximum twist around the bone axis relative to rest, `[-PI, PI]`.
    pub max_twist: f32,
    /// Soft-limit zone width in radians; `0` is a hard clamp.
    pub softness: f32,
}

impl Default for IkJointLimit {
    fn default() -> Self {
        Self {
            enabled: false,
            min_angle: 0.0,
            max_angle: PI_F32,
            min_twist: -PI_F32,
            max_twist: PI_F32,
            softness: 0.0,
        }
    }
}

impl IkJointLimit {
    /// Validate limit values.
    ///
    /// Standalone validation has no bone index context, so limit-range
    /// failures report [`IkChainError::InvalidLimit`] with `index: 0`;
    /// [`IkChain`] validation replaces it with the offending bone index.
    pub fn validate(&self) -> Result<(), IkChainError> {
        validate_limit_values(self)
    }
}

fn validate_limit_values(limit: &IkJointLimit) -> Result<(), IkChainError> {
    let values = [
        limit.min_angle,
        limit.max_angle,
        limit.min_twist,
        limit.max_twist,
        limit.softness,
    ];
    if values.iter().any(|value| !value.is_finite()) {
        return Err(IkChainError::NonFinite);
    }
    if limit.softness < 0.0 {
        return Err(IkChainError::InvalidLimit { index: 0 });
    }
    if limit.enabled
        && (limit.min_angle < 0.0
            || limit.max_angle > PI_F32
            || limit.min_angle > limit.max_angle
            || limit.min_twist < -PI_F32
            || limit.max_twist > PI_F32
            || limit.min_twist > limit.max_twist)
    {
        return Err(IkChainError::InvalidLimit { index: 0 });
    }
    Ok(())
}

/// One bone of an IK chain.
///
/// `offset` is the rest translation from this joint origin to the next joint
/// origin in this joint's local frame. Its norm is the fixed bone length and
/// its normalized direction is the local bone axis. `weight` scales this
/// joint's iterative update (`0` freezes it, `1` is full response).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IkChainJoint {
    /// Rest translation to the next joint in the joint's local frame.
    pub offset: [f32; 3],
    /// Bend and twist limits for this joint.
    pub limits: IkJointLimit,
    /// Solver influence weight in `[0, 1]`.
    pub weight: f32,
}

impl IkChainJoint {
    /// Create a joint whose bone lies along local `+X` with the given length.
    ///
    /// The returned joint has disabled limits and full weight `1.0`.
    pub fn from_length(length: f32) -> Result<Self, IkChainError> {
        if !length.is_finite() {
            return Err(IkChainError::NonFinite);
        }
        if f64::from(length) <= IK_EPSILON {
            return Err(IkChainError::ZeroLengthBone { index: 0 });
        }
        Ok(Self {
            offset: [length, 0.0, 0.0],
            limits: IkJointLimit::default(),
            weight: 1.0,
        })
    }

    /// Create a joint from a local rest offset vector.
    ///
    /// The returned joint has disabled limits and full weight `1.0`.
    pub fn from_offset(offset: [f32; 3]) -> Result<Self, IkChainError> {
        validate_vec3_f32(offset)?;
        let length = offset_length_f64(offset)?;
        if length <= IK_EPSILON {
            return Err(IkChainError::ZeroLengthBone { index: 0 });
        }
        if length > f64::from(f32::MAX) {
            return Err(IkChainError::Overflow);
        }
        Ok(Self {
            offset,
            limits: IkJointLimit::default(),
            weight: 1.0,
        })
    }

    /// Euclidean bone length in world linear units.
    #[must_use]
    pub fn bone_length(&self) -> f32 {
        offset_length_f64(self.offset).map_or(0.0, |length| length as f32)
    }
}

/// Validated configuration of an N-bone IK chain.
#[derive(Clone, Debug, PartialEq)]
pub struct IkChain {
    joints: Vec<IkChainJoint>,
    solver: IkSolverConfig,
}

impl IkChain {
    /// Construct and validate a chain with the given bones and solver.
    ///
    /// The bone count must be within
    /// `MIN_IK_CHAIN_JOINTS..=MAX_IK_CHAIN_JOINTS`; every bone offset must be
    /// finite and non-degenerate, every weight finite and within `[0, 1]`,
    /// every limit valid, and the solver configuration valid.
    pub fn new(joints: Vec<IkChainJoint>, solver: IkSolverConfig) -> Result<Self, IkChainError> {
        let chain = Self { joints, solver };
        chain.validate()?;
        Ok(chain)
    }

    /// Construct and validate a chain using [`IkSolverConfig::default`].
    pub fn with_default_solver(joints: Vec<IkChainJoint>) -> Result<Self, IkChainError> {
        Self::new(joints, IkSolverConfig::default())
    }

    /// Borrow the chain bones.
    #[must_use]
    pub fn joints(&self) -> &[IkChainJoint] {
        &self.joints
    }

    /// Borrow the solver configuration.
    #[must_use]
    pub const fn solver(&self) -> &IkSolverConfig {
        &self.solver
    }

    /// Number of bones in the chain.
    #[must_use]
    pub fn len(&self) -> usize {
        self.joints.len()
    }

    /// Always `false` for a validated chain (minimum length is two bones).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.joints.is_empty()
    }

    /// Validate chain length, bone offsets, weights, limits, and solver.
    pub fn validate(&self) -> Result<(), IkChainError> {
        let count = self.joints.len();
        if count < MIN_IK_CHAIN_JOINTS {
            return Err(IkChainError::TooFewJoints { count });
        }
        if count > MAX_IK_CHAIN_JOINTS {
            return Err(IkChainError::TooManyJoints { count });
        }
        self.solver.validate()?;
        for (index, joint) in self.joints.iter().enumerate() {
            validate_vec3_f32(joint.offset)?;
            let length = offset_length_f64(joint.offset)?;
            if !length.is_finite() {
                return Err(IkChainError::NonFinite);
            }
            if length > f64::from(f32::MAX) {
                return Err(IkChainError::Overflow);
            }
            if length <= IK_EPSILON {
                return Err(IkChainError::ZeroLengthBone { index });
            }
            if !joint.weight.is_finite() {
                return Err(IkChainError::NonFinite);
            }
            if !(0.0..=1.0).contains(&joint.weight) {
                return Err(IkChainError::InvalidWeight { index });
            }
            joint.limits.validate().map_err(|error| match error {
                IkChainError::InvalidLimit { .. } => IkChainError::InvalidLimit { index },
                other => other,
            })?;
        }
        Ok(())
    }

    /// Solve the chain for a world-space root, target, pole, and initial pose.
    ///
    /// `input.initial_directions` must contain one finite non-zero direction
    /// per bone; directions are normalized internally. For joint `0` bend
    /// limits, `input.base_direction` selects the reference direction (default:
    /// normalized `initial_directions[0]`).
    ///
    /// Unreachable targets (`|target - root|` greater than the sum of bone
    /// lengths) produce a fully extended chain in one deterministic pass and
    /// report `converged == false` unless the residual is within tolerance.
    /// The returned positions, directions, and motors are in world space.
    pub fn solve(&self, input: &IkChainInput) -> Result<IkChainSolution, IkChainError> {
        solve_internal(self, input)
    }

    /// Apply the solved chain to `pose` mapped onto `skeleton` joints.
    ///
    /// `joint_indices` must contain `bones + 1` skeleton joint indices in
    /// root-to-end-effector order, where each subsequent joint is a child of
    /// the preceding one. Each chain bone offset must match the corresponding
    /// child joint's rest local translation within `COMPAT_TOLERANCE`.
    ///
    /// The solver starts from the pose's current world joint positions and
    /// rest bone-0 direction, applies the solved local rotations for the
    /// controlled joints, preserves the chain root origin, restores bone
    /// lengths from rest translations, updates the tip translation, and
    /// updates world transforms. `weight` blends each changed local motor from
    /// its current value toward the solved value; `0` leaves the pose
    /// bit-identical and `1` applies the solved transforms directly.
    ///
    /// The operation is transactional: validation errors, solver errors, or
    /// pose update failures leave `pose` unchanged. The returned solution
    /// describes the full solve before blend weight; twist-limit engagement
    /// sets [`IkChainSolution::limited`].
    pub fn apply_to_pose(
        &self,
        skeleton: &SkeletonAsset,
        pose: &mut Pose,
        joint_indices: &[usize],
        target: [f32; 3],
        pole: Option<[f32; 3]>,
        weight: f32,
    ) -> Result<IkChainSolution, IkChainError> {
        self.validate()?;
        validate_vec3_f32(target)?;
        if let Some(pole_point) = pole {
            validate_vec3_f32(pole_point)?;
        }
        validate_pose_binding(self, skeleton, pose, joint_indices, weight)?;
        let input = collect_pose_initial(self, skeleton, pose, joint_indices, target, pole)?;
        let mut solution = self.solve(&input)?;
        if weight <= 0.0 {
            return Ok(solution);
        }
        let (updates, twist_limited) =
            compute_pose_locals(self, skeleton, pose, joint_indices, &solution)?;
        if twist_limited {
            solution.limited = true;
        }
        commit_pose_updates(skeleton, pose, &updates, weight)?;
        Ok(solution)
    }

    /// Serialize the chain and solver settings to a strict schema-1 JSON value.
    pub fn to_json_value(&self) -> Result<json::Value, IkChainError> {
        self.validate()?;
        let mut object = json::Value::object();
        insert_json(
            &mut object,
            "schema",
            json_number(f64::from(IK_CHAIN_SCHEMA_VERSION))?,
        )?;
        let mut solver_object = json::Value::object();
        insert_json(
            &mut solver_object,
            "kind",
            json::Value::string(self.solver.kind.as_str()),
        )?;
        insert_json(
            &mut solver_object,
            "max_iterations",
            json_number(f64::from(self.solver.max_iterations))?,
        )?;
        insert_json(
            &mut solver_object,
            "tolerance",
            json_number(f64::from(self.solver.tolerance))?,
        )?;
        insert_json(&mut object, "solver", solver_object)?;
        let mut joints = Vec::with_capacity(self.joints.len());
        for joint in &self.joints {
            joints.push(joint_to_json(joint)?);
        }
        insert_json(&mut object, "joints", json::Value::Array(joints))?;
        Ok(object)
    }

    /// Serialize the chain to compact schema-1 JSON text.
    pub fn to_json(&self) -> Result<String, IkChainError> {
        let value = self.to_json_value()?;
        json::to_string(&value).map_err(IkChainError::Json)
    }

    /// Parse and validate a chain from a strict schema-1 JSON value.
    pub fn from_json_value(value: &json::Value) -> Result<Self, IkChainError> {
        let entries = expect_object(value, "IkChain")?;
        ensure_keys(entries, &["schema", "solver", "joints"], "IkChain")?;
        let schema = parse_schema(require_field(value, "schema", "IkChain")?)?;
        if schema != IK_CHAIN_SCHEMA_VERSION {
            return Err(IkChainError::UnsupportedSchema(schema));
        }
        let solver_value = require_field(value, "solver", "IkChain")?;
        let solver_entries = expect_object(solver_value, "solver")?;
        ensure_keys(
            solver_entries,
            &["kind", "max_iterations", "tolerance"],
            "solver",
        )?;
        let kind = IkSolverKind::parse(expect_string(
            require_field(solver_value, "kind", "solver")?,
            "kind",
        )?)?;
        let max_iterations = expect_u32(
            require_field(solver_value, "max_iterations", "solver")?,
            "max_iterations",
        )?;
        let tolerance = expect_f32(
            require_field(solver_value, "tolerance", "solver")?,
            "tolerance",
        )?;
        let joints_value = require_field(value, "joints", "IkChain")?;
        let joints_array = joints_value
            .as_array()
            .ok_or_else(|| invalid_json("'joints' must be an array"))?;
        if joints_array.len() > MAX_IK_CHAIN_JOINTS {
            return Err(IkChainError::TooManyJoints {
                count: joints_array.len(),
            });
        }
        let mut joints = Vec::with_capacity(joints_array.len());
        for item in joints_array {
            joints.push(joint_from_json(item)?);
        }
        Self::new(
            joints,
            IkSolverConfig {
                kind,
                max_iterations,
                tolerance,
            },
        )
    }

    /// Parse and validate a chain from strict schema-1 JSON text.
    pub fn from_json(text: &str) -> Result<Self, IkChainError> {
        let value = json::parse(text).map_err(IkChainError::Json)?;
        Self::from_json_value(&value)
    }
}

/// Input for a pure world-space chain solve.
#[derive(Clone, Debug, PartialEq)]
pub struct IkChainInput {
    /// World-space root joint position.
    pub root: [f32; 3],
    /// World-space end-effector target position.
    pub target: [f32; 3],
    /// Optional world-space pole point selecting the bend side.
    pub pole: Option<[f32; 3]>,
    /// One initial world-space direction per bone (normalized internally).
    pub initial_directions: Vec<[f32; 3]>,
    /// Optional world-space reference direction for joint-0 bend limits.
    pub base_direction: Option<[f32; 3]>,
}

/// Result of an N-bone IK solve.
#[derive(Clone, Debug, PartialEq)]
pub struct IkChainSolution {
    /// World-space joint positions `p[0..=n]` (root to end effector).
    pub joint_positions: Vec<[f32; 3]>,
    /// Unit world-space bone directions `d[0..n]`.
    pub bone_directions: Vec<[f32; 3]>,
    /// Canonical world motors for each bone joint, with minimal twist relative
    /// to parent transport, translation at the joint origin, and rotation
    /// mapping the local bone axis to the solved direction.
    pub joint_motors: Vec<Motor>,
    /// Achieved end-effector world position (`joint_positions[n]`).
    pub achieved: [f32; 3],
    /// Euclidean distance between `achieved` and the requested target.
    pub error: f32,
    /// Iterations executed (`0` when already converged, `1` for analytic
    /// unreachable extension).
    pub iterations: u32,
    /// Whether the final error is within the configured tolerance.
    pub converged: bool,
    /// Whether any joint angle or twist limit engaged during the solve/apply.
    pub limited: bool,
}

// ---------------------------------------------------------------------------
// Validation helpers
// ---------------------------------------------------------------------------

fn validate_vec3_f32(value: [f32; 3]) -> Result<(), IkChainError> {
    if value.iter().all(|component| component.is_finite()) {
        Ok(())
    } else {
        Err(IkChainError::NonFinite)
    }
}

fn offset_length_f64(offset: [f32; 3]) -> Result<f64, IkChainError> {
    validate_vec3_f32(offset)?;
    let x = f64::from(offset[0]);
    let y = f64::from(offset[1]);
    let z = f64::from(offset[2]);
    let length = (x * x + y * y + z * z).sqrt();
    if length.is_finite() {
        Ok(length)
    } else {
        Err(IkChainError::NonFinite)
    }
}

// ---------------------------------------------------------------------------
// Geometry helpers (f64 internal precision, f32 GA motor boundary)
// ---------------------------------------------------------------------------

fn to_f64_vec(value: [f32; 3]) -> [f64; 3] {
    [
        f64::from(value[0]),
        f64::from(value[1]),
        f64::from(value[2]),
    ]
}

fn checked_f32(value: f64) -> Result<f32, IkChainError> {
    if !value.is_finite() {
        return Err(IkChainError::NonFinite);
    }
    let converted = value as f32;
    if converted.is_finite() {
        Ok(converted)
    } else {
        Err(IkChainError::Overflow)
    }
}

fn to_f32_vec3(value: [f64; 3]) -> Result<[f32; 3], IkChainError> {
    Ok([
        checked_f32(value[0])?,
        checked_f32(value[1])?,
        checked_f32(value[2])?,
    ])
}

fn v_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn v_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn v_scale(v: [f64; 3], scale: f64) -> [f64; 3] {
    [v[0] * scale, v[1] * scale, v[2] * scale]
}

fn v_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn v_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn v_len(v: [f64; 3]) -> f64 {
    v_dot(v, v).sqrt()
}

fn v_norm(v: [f64; 3]) -> Option<[f64; 3]> {
    let length = v_len(v);
    if !length.is_finite() || length <= IK_EPSILON {
        None
    } else {
        Some(v_scale(v, 1.0 / length))
    }
}

fn orthogonal_unit(v: [f64; 3]) -> [f64; 3] {
    let ax = v[0].abs();
    let ay = v[1].abs();
    let az = v[2].abs();
    let candidate = if ax <= ay && ax <= az {
        [1.0, 0.0, 0.0]
    } else if ay <= az {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, 0.0, 1.0]
    };
    v_norm(v_cross(v, candidate)).unwrap_or([0.0, 1.0, 0.0])
}

fn v_rotate(v: [f64; 3], axis: [f64; 3], angle: f64) -> [f64; 3] {
    let cos = angle.cos();
    let sin = angle.sin();
    let cross = v_cross(axis, v);
    let dot = v_dot(axis, v);
    let first = v_scale(v, cos);
    let second = v_scale(cross, sin);
    let third = v_scale(axis, dot * (1.0 - cos));
    v_add(v_add(first, second), third)
}

fn normalize_f64_from_f32(value: [f32; 3]) -> Option<[f64; 3]> {
    v_norm(to_f64_vec(value))
}

fn normalize_f32_vec(value: [f32; 3]) -> Option<[f32; 3]> {
    let normalized = v_norm(to_f64_vec(value))?;
    let result = [
        normalized[0] as f32,
        normalized[1] as f32,
        normalized[2] as f32,
    ];
    if result.iter().all(|component| component.is_finite()) {
        Some(result)
    } else {
        None
    }
}

fn slerp_direction(from: [f64; 3], to: [f64; 3], weight: f64) -> [f64; 3] {
    if weight <= 0.0 {
        return from;
    }
    if weight >= 1.0 {
        return to;
    }
    let cos = v_dot(from, to).clamp(-1.0, 1.0);
    let angle = cos.acos();
    if angle <= 1.0e-12 {
        return to;
    }
    let axis = v_norm(v_cross(from, to)).unwrap_or_else(|| orthogonal_unit(from));
    v_rotate(from, axis, angle * weight)
}

fn soft_clamp_angle(angle: f64, min: f64, max: f64, softness: f64) -> f64 {
    if softness <= 0.0 {
        return angle.clamp(min, max);
    }
    let max_start = (max - softness).max(min);
    if angle > max_start {
        let span = max - max_start;
        if span <= 0.0 {
            return max;
        }
        let overshoot = angle - max_start;
        let compressed = max_start + span * (1.0 - (-overshoot / softness).exp());
        return compressed.clamp(min, max);
    }
    let min_start = (min + softness).min(max);
    if angle < min_start {
        let span = min_start - min;
        if span <= 0.0 {
            return min;
        }
        let overshoot = min_start - angle;
        let compressed = min_start - span * (1.0 - (-overshoot / softness).exp());
        return compressed.clamp(min, max);
    }
    angle
}

fn rotation_between_unit(from: [f64; 3], to: [f64; 3]) -> Option<([f64; 3], f64)> {
    let cos = v_dot(from, to).clamp(-1.0, 1.0);
    let angle = cos.acos();
    if angle <= 1.0e-12 {
        return None;
    }
    let axis = v_norm(v_cross(from, to)).unwrap_or_else(|| orthogonal_unit(from));
    Some((axis, angle))
}

fn shortest_arc_motor(from: [f32; 3], to: [f32; 3]) -> Result<Motor, IkChainError> {
    let from_f64 = normalize_f64_from_f32(from).ok_or(IkChainError::DegenerateGeometry)?;
    let to_f64 = normalize_f64_from_f32(to).ok_or(IkChainError::DegenerateGeometry)?;
    let Some((axis, angle)) = rotation_between_unit(from_f64, to_f64) else {
        return Ok(Motor::identity());
    };
    let axis_f32 = to_f32_vec3(axis)?;
    let angle_f32 = checked_f32(angle)?;
    Ok(Motor::rotation(axis_f32, angle_f32)?)
}

fn rotation_only(motor: &Motor) -> Result<Motor, IkChainError> {
    if !motor.multivector().is_finite() {
        return Err(IkChainError::NonFinite);
    }
    let translation = motor.apply_point([0.0, 0.0, 0.0])?;
    let inverse_translation =
        Motor::translation(-translation[0], -translation[1], -translation[2])?;
    Ok(inverse_translation.compose(motor)?)
}

fn rotation_angle_about_axis(rotation: &Motor, axis: [f32; 3]) -> Result<f32, IkChainError> {
    let quaternion = rotation.to_quaternion()?;
    let axis_f64 = normalize_f64_from_f32(axis).ok_or(IkChainError::DegenerateGeometry)?;
    let vector = [
        f64::from(quaternion.x),
        f64::from(quaternion.y),
        f64::from(quaternion.z),
    ];
    let sin_half = v_dot(vector, axis_f64);
    let cos_half = f64::from(quaternion.w);
    let mut angle = 2.0 * sin_half.atan2(cos_half);
    let two_pi = 2.0 * PI_F64;
    while angle > PI_F64 {
        angle -= two_pi;
    }
    while angle < -PI_F64 {
        angle += two_pi;
    }
    checked_f32(angle)
}

fn vec3_at(values: &[[f64; 3]], index: usize) -> Result<[f64; 3], IkChainError> {
    values
        .get(index)
        .copied()
        .ok_or(IkChainError::DegenerateGeometry)
}

fn vec3_set(values: &mut [[f64; 3]], index: usize, value: [f64; 3]) -> Result<(), IkChainError> {
    let slot = values
        .get_mut(index)
        .ok_or(IkChainError::DegenerateGeometry)?;
    *slot = value;
    Ok(())
}

// ---------------------------------------------------------------------------
// Solver
// ---------------------------------------------------------------------------

struct SolverContext<'a> {
    chain: &'a IkChain,
    lengths: &'a [f64],
    weights: &'a [f64],
    root: [f64; 3],
    target: [f64; 3],
    base: [f64; 3],
    pole_dir: Option<[f64; 3]>,
    tolerance: f64,
    max_iterations: u32,
}

impl SolverContext<'_> {
    fn apply_joint_limit(
        &self,
        index: usize,
        reference: [f64; 3],
        direction: [f64; 3],
        limited: &mut bool,
    ) -> Result<[f64; 3], IkChainError> {
        let joint = self
            .chain
            .joints
            .get(index)
            .ok_or(IkChainError::DegenerateGeometry)?;
        if !joint.limits.enabled {
            return Ok(direction);
        }
        let cos = v_dot(reference, direction).clamp(-1.0, 1.0);
        let angle = cos.acos();
        if !angle.is_finite() {
            return Err(IkChainError::NonFinite);
        }
        let clamped = soft_clamp_angle(
            angle,
            f64::from(joint.limits.min_angle),
            f64::from(joint.limits.max_angle),
            f64::from(joint.limits.softness),
        );
        if !clamped.is_finite() {
            return Err(IkChainError::NonFinite);
        }
        if (clamped - angle).abs() <= 1.0e-9 {
            return Ok(direction);
        }
        *limited = true;
        let delta = angle - clamped;
        let axis =
            v_norm(v_cross(direction, reference)).unwrap_or_else(|| orthogonal_unit(reference));
        Ok(v_rotate(direction, axis, delta))
    }

    fn fabrik_backward(
        &self,
        dirs: &[[f64; 3]],
        points: &mut [[f64; 3]],
    ) -> Result<(), IkChainError> {
        let n = self.lengths.len();
        vec3_set(points, n, self.target)?;
        for index in (0..n).rev() {
            let next = vec3_at(points, index + 1)?;
            let old = vec3_at(points, index)?;
            let fallback = v_scale(vec3_at(dirs, index)?, -1.0);
            let direction = v_norm(v_sub(old, next)).unwrap_or(fallback);
            let length = *self
                .lengths
                .get(index)
                .ok_or(IkChainError::DegenerateGeometry)?;
            vec3_set(points, index, v_add(next, v_scale(direction, length)))?;
        }
        Ok(())
    }

    fn fabrik_forward(
        &self,
        dirs: &mut [[f64; 3]],
        points: &mut [[f64; 3]],
        limited: &mut bool,
    ) -> Result<(), IkChainError> {
        let n = self.lengths.len();
        vec3_set(points, 0, self.root)?;
        for index in 0..n {
            let current = vec3_at(points, index)?;
            let next = vec3_at(points, index + 1)?;
            let previous_dir = vec3_at(dirs, index)?;
            let candidate = v_norm(v_sub(next, current)).unwrap_or(previous_dir);
            let weight = *self
                .weights
                .get(index)
                .ok_or(IkChainError::DegenerateGeometry)?;
            let blended = slerp_direction(previous_dir, candidate, weight);
            let reference = if index == 0 {
                self.base
            } else {
                vec3_at(dirs, index - 1)?
            };
            let dir = self.apply_joint_limit(index, reference, blended, limited)?;
            vec3_set(dirs, index, dir)?;
            let length = *self
                .lengths
                .get(index)
                .ok_or(IkChainError::DegenerateGeometry)?;
            vec3_set(points, index + 1, v_add(current, v_scale(dir, length)))?;
        }
        Ok(())
    }

    fn run_fabrik(
        &self,
        dirs: &mut [[f64; 3]],
        points: &mut [[f64; 3]],
        limited: &mut bool,
    ) -> Result<(u32, bool), IkChainError> {
        let n = self.lengths.len();
        let mut used = 0;
        for iteration in 1..=self.max_iterations {
            used = iteration;
            self.fabrik_backward(dirs, points)?;
            self.fabrik_forward(dirs, points, limited)?;
            let achieved = vec3_at(points, n)?;
            let error = v_len(v_sub(achieved, self.target));
            if !error.is_finite() {
                return Err(IkChainError::NonFinite);
            }
            if error <= self.tolerance {
                return Ok((used, true));
            }
        }
        Ok((used, false))
    }

    fn ccd_sweep(
        &self,
        dirs: &mut [[f64; 3]],
        points: &mut [[f64; 3]],
        limited: &mut bool,
    ) -> Result<(), IkChainError> {
        let n = self.lengths.len();
        for index in (0..n).rev() {
            let joint = vec3_at(points, index)?;
            let end = vec3_at(points, n)?;
            let Some(to_end) = v_norm(v_sub(end, joint)) else {
                continue;
            };
            let Some(to_target) = v_norm(v_sub(self.target, joint)) else {
                continue;
            };
            let weight = *self
                .weights
                .get(index)
                .ok_or(IkChainError::DegenerateGeometry)?;
            if weight <= 0.0 {
                continue;
            }
            let cos = v_dot(to_end, to_target).clamp(-1.0, 1.0);
            let angle = cos.acos();
            if angle <= 1.0e-12 {
                continue;
            }
            let axis =
                v_norm(v_cross(to_end, to_target)).unwrap_or_else(|| orthogonal_unit(to_end));
            let next_point = vec3_at(points, index + 1)?;
            let bone_dir = v_norm(v_sub(next_point, joint)).unwrap_or(vec3_at(dirs, index)?);
            let rotated_bone = v_rotate(bone_dir, axis, angle * weight);
            let reference = if index == 0 {
                self.base
            } else {
                vec3_at(dirs, index - 1)?
            };
            let target_bone = self.apply_joint_limit(index, reference, rotated_bone, limited)?;
            if let Some((sweep_axis, sweep_angle)) = rotation_between_unit(bone_dir, target_bone) {
                for suffix in index..=n {
                    let point = vec3_at(points, suffix)?;
                    let rotated = v_rotate(v_sub(point, joint), sweep_axis, sweep_angle);
                    vec3_set(points, suffix, v_add(joint, rotated))?;
                }
            }
            let updated_point = vec3_at(points, index + 1)?;
            let updated_dir = v_norm(v_sub(updated_point, joint)).unwrap_or(target_bone);
            vec3_set(dirs, index, updated_dir)?;
        }
        for index in 0..n {
            let a = vec3_at(points, index)?;
            let b = vec3_at(points, index + 1)?;
            let dir = v_norm(v_sub(b, a)).unwrap_or(vec3_at(dirs, index)?);
            vec3_set(dirs, index, dir)?;
        }
        Ok(())
    }

    fn run_ccd(
        &self,
        dirs: &mut [[f64; 3]],
        points: &mut [[f64; 3]],
        limited: &mut bool,
    ) -> Result<(u32, bool), IkChainError> {
        let n = self.lengths.len();
        let mut used = 0;
        for iteration in 1..=self.max_iterations {
            used = iteration;
            self.ccd_sweep(dirs, points, limited)?;
            let achieved = vec3_at(points, n)?;
            let error = v_len(v_sub(achieved, self.target));
            if !error.is_finite() {
                return Err(IkChainError::NonFinite);
            }
            if error <= self.tolerance {
                return Ok((used, true));
            }
        }
        Ok((used, false))
    }

    // ---------------------------------------------------------------------------
    // Two-bone analytic solver (law of cosines, deterministic)
    // ---------------------------------------------------------------------------

    fn run_two_bone_analytic(
        &self,
        dirs: &mut [[f64; 3]],
        points: &mut [[f64; 3]],
        limited: &mut bool,
    ) -> Result<(u32, bool), IkChainError> {
        let n = self.lengths.len();
        if n != 2 {
            return Err(IkChainError::DegenerateGeometry);
        }
        let l0 = self.lengths[0];
        let l1 = self.lengths[1];
        let total = l0 + l1;
        let root_to_target = v_sub(self.target, self.root);
        let distance = v_len(root_to_target);
        let unit = v_norm(root_to_target).ok_or(IkChainError::DegenerateTarget)?;
        if distance > total + IK_EPSILON {
            // Unreachable: straighten the chain toward the target and report
            // non-convergence honestly.
            let dir0 = self.apply_joint_limit(0, self.base, unit, limited)?;
            let dir1 = self.apply_joint_limit(1, dir0, unit, limited)?;
            vec3_set(dirs, 0, dir0)?;
            vec3_set(dirs, 1, dir1)?;
            let p1 = v_add(self.root, v_scale(dir0, l0));
            let p2 = v_add(p1, v_scale(dir1, l1));
            vec3_set(points, 0, self.root)?;
            vec3_set(points, 1, p1)?;
            vec3_set(points, 2, p2)?;
            return Ok((1, false));
        }
        let clamped_distance = distance.min(total).max(0.0);
        if clamped_distance <= IK_EPSILON {
            return Err(IkChainError::DegenerateTarget);
        }
        let pole_vec = match self.pole_dir {
            Some(pole) => v_sub(pole, self.root),
            None => orthogonal_unit(unit),
        };
        let perpendicular = {
            let projected = v_sub(pole_vec, v_scale(unit, v_dot(pole_vec, unit)));
            v_norm(projected).unwrap_or_else(|| orthogonal_unit(unit))
        };
        let cos_alpha = ((l0 * l0 + clamped_distance * clamped_distance - l1 * l1)
            / (2.0 * l0 * clamped_distance))
            .clamp(-1.0, 1.0);
        let sin_alpha = (1.0 - cos_alpha * cos_alpha).max(0.0).sqrt();
        let dir0_raw = v_add(v_scale(unit, cos_alpha), v_scale(perpendicular, sin_alpha));
        let dir0 = self.apply_joint_limit(0, self.base, dir0_raw, limited)?;
        let p1 = v_add(self.root, v_scale(dir0, l0));
        let to_target = v_sub(self.target, p1);
        let dir1_raw = v_norm(to_target).ok_or(IkChainError::DegenerateTarget)?;
        let dir1 = self.apply_joint_limit(1, dir0, dir1_raw, limited)?;
        vec3_set(dirs, 0, dir0)?;
        vec3_set(dirs, 1, dir1)?;
        let p2 = v_add(p1, v_scale(dir1, l1));
        vec3_set(points, 0, self.root)?;
        vec3_set(points, 1, p1)?;
        vec3_set(points, 2, p2)?;
        let error = v_len(v_sub(p2, self.target));
        Ok((1, error <= self.tolerance))
    }

    fn run_two_bone_analytic_3bone(
        &self,
        dirs: &mut [[f64; 3]],
        points: &mut [[f64; 3]],
        limited: &mut bool,
    ) -> Result<(u32, bool), IkChainError> {
        let n = self.lengths.len();
        if n != 3 {
            return Err(IkChainError::DegenerateGeometry);
        }
        let l0 = self.lengths[0];
        let l1 = self.lengths[1];
        let l2 = self.lengths[2];
        let total = l0 + l1 + l2;
        let root_to_target = v_sub(self.target, self.root);
        let distance = v_len(root_to_target);
        let unit = v_norm(root_to_target).ok_or(IkChainError::DegenerateTarget)?;
        if distance > total + IK_EPSILON {
            let dir0 = self.apply_joint_limit(0, self.base, unit, limited)?;
            let dir1 = self.apply_joint_limit(1, dir0, unit, limited)?;
            let dir2 = self.apply_joint_limit(2, dir1, unit, limited)?;
            vec3_set(dirs, 0, dir0)?;
            vec3_set(dirs, 1, dir1)?;
            vec3_set(dirs, 2, dir2)?;
            let p1 = v_add(self.root, v_scale(dir0, l0));
            let p2 = v_add(p1, v_scale(dir1, l1));
            let p3 = v_add(p2, v_scale(dir2, l2));
            vec3_set(points, 0, self.root)?;
            vec3_set(points, 1, p1)?;
            vec3_set(points, 2, p2)?;
            vec3_set(points, 3, p3)?;
            return Ok((1, false));
        }
        // Aim the first bone toward the target, then solve the remaining
        // two-bone triangle analytically from the first joint.
        let dir0 = self.apply_joint_limit(0, self.base, unit, limited)?;
        let p1 = v_add(self.root, v_scale(dir0, l0));
        let sub_target = v_sub(self.target, p1);
        let sub_distance = v_len(sub_target);
        if sub_distance > l1 + l2 + IK_EPSILON {
            let dir1 = self.apply_joint_limit(1, dir0, unit, limited)?;
            let dir2 = self.apply_joint_limit(2, dir1, unit, limited)?;
            vec3_set(dirs, 0, dir0)?;
            vec3_set(dirs, 1, dir1)?;
            vec3_set(dirs, 2, dir2)?;
            let p2 = v_add(p1, v_scale(dir1, l1));
            let p3 = v_add(p2, v_scale(dir2, l2));
            vec3_set(points, 0, self.root)?;
            vec3_set(points, 1, p1)?;
            vec3_set(points, 2, p2)?;
            vec3_set(points, 3, p3)?;
            return Ok((1, false));
        }
        let sub_unit = v_norm(sub_target).ok_or(IkChainError::DegenerateTarget)?;
        let clamped = sub_distance.min(l1 + l2).max(IK_EPSILON);
        let pole_vec = match self.pole_dir {
            Some(pole) => v_sub(pole, p1),
            None => orthogonal_unit(sub_unit),
        };
        let perpendicular = {
            let projected = v_sub(pole_vec, v_scale(sub_unit, v_dot(pole_vec, sub_unit)));
            v_norm(projected).unwrap_or_else(|| orthogonal_unit(sub_unit))
        };
        let cos_alpha =
            ((l1 * l1 + clamped * clamped - l2 * l2) / (2.0 * l1 * clamped)).clamp(-1.0, 1.0);
        let sin_alpha = (1.0 - cos_alpha * cos_alpha).max(0.0).sqrt();
        let dir1_raw = v_add(
            v_scale(sub_unit, cos_alpha),
            v_scale(perpendicular, sin_alpha),
        );
        let dir1 = self.apply_joint_limit(1, dir0, dir1_raw, limited)?;
        let p2 = v_add(p1, v_scale(dir1, l1));
        let to_target = v_sub(self.target, p2);
        let dir2_raw = v_norm(to_target).unwrap_or(sub_unit);
        let dir2 = self.apply_joint_limit(2, dir1, dir2_raw, limited)?;
        vec3_set(dirs, 0, dir0)?;
        vec3_set(dirs, 1, dir1)?;
        vec3_set(dirs, 2, dir2)?;
        let p3 = v_add(p2, v_scale(dir2, l2));
        vec3_set(points, 0, self.root)?;
        vec3_set(points, 1, p1)?;
        vec3_set(points, 2, p2)?;
        vec3_set(points, 3, p3)?;
        let error = v_len(v_sub(p3, self.target));
        Ok((1, error <= self.tolerance))
    }

    fn enforce_final_limits(
        &self,
        dirs: &mut [[f64; 3]],
        points: &mut [[f64; 3]],
        limited: &mut bool,
    ) -> Result<(), IkChainError> {
        let n = self.lengths.len();
        vec3_set(points, 0, self.root)?;
        for index in 0..n {
            let current = vec3_at(points, index)?;
            let next = vec3_at(points, index + 1)?;
            let candidate = v_norm(v_sub(next, current)).unwrap_or(vec3_at(dirs, index)?);
            let reference = if index == 0 {
                self.base
            } else {
                vec3_at(dirs, index - 1)?
            };
            let dir = self.apply_joint_limit(index, reference, candidate, limited)?;
            vec3_set(dirs, index, dir)?;
            let length = *self
                .lengths
                .get(index)
                .ok_or(IkChainError::DegenerateGeometry)?;
            vec3_set(points, index + 1, v_add(current, v_scale(dir, length)))?;
        }
        Ok(())
    }
}

fn build_points(
    root: [f64; 3],
    dirs: &[[f64; 3]],
    lengths: &[f64],
) -> Result<Vec<[f64; 3]>, IkChainError> {
    let mut points = Vec::with_capacity(lengths.len() + 1);
    points.push(root);
    for (&dir, &length) in dirs.iter().zip(lengths.iter()) {
        let previous = *points.last().ok_or(IkChainError::DegenerateGeometry)?;
        points.push(v_add(previous, v_scale(dir, length)));
    }
    Ok(points)
}

fn resolve_pole_direction(
    pole: Option<[f32; 3]>,
    root: [f64; 3],
    axis: [f64; 3],
) -> Result<Option<[f64; 3]>, IkChainError> {
    let Some(pole_point) = pole else {
        return Ok(None);
    };
    let pole_vec = v_sub(to_f64_vec(pole_point), root);
    let perpendicular = v_sub(pole_vec, v_scale(axis, v_dot(pole_vec, axis)));
    let length = v_len(perpendicular);
    if !length.is_finite() {
        return Err(IkChainError::NonFinite);
    }
    if length <= IK_EPSILON {
        return Err(IkChainError::DegeneratePole);
    }
    Ok(Some(v_scale(perpendicular, 1.0 / length)))
}

fn project_directions_to_pole_plane(
    dirs: &mut [[f64; 3]],
    axis: [f64; 3],
    pole_dir: [f64; 3],
) -> Result<(), IkChainError> {
    let normal = v_norm(v_cross(axis, pole_dir)).ok_or(IkChainError::DegeneratePole)?;
    for dir in dirs.iter_mut() {
        let projected = v_sub(*dir, v_scale(normal, v_dot(*dir, normal)));
        *dir = if let Some(unit) = v_norm(projected) {
            unit
        } else {
            let sign = if v_dot(*dir, axis) < 0.0 { -1.0 } else { 1.0 };
            v_scale(axis, sign)
        };
    }
    Ok(())
}

fn perpendicular_mass(points: &[[f64; 3]], root: [f64; 3], axis: [f64; 3]) -> f64 {
    let mut sum = 0.0;
    for point in points.iter().skip(1) {
        let relative = v_sub(*point, root);
        let perpendicular = v_sub(relative, v_scale(axis, v_dot(relative, axis)));
        sum += v_len(perpendicular);
    }
    sum
}

fn seed_bent_directions(dirs: &mut [[f64; 3]], seed_dir: [f64; 3]) {
    for (index, dir) in dirs.iter_mut().enumerate() {
        let sign = if index % 2 == 0 { 1.0 } else { -1.0 };
        let candidate = v_add(*dir, v_scale(seed_dir, 0.05 * sign));
        if let Some(normalized) = v_norm(candidate) {
            *dir = normalized;
        }
    }
}

fn apply_pole_orientation(
    points: &mut [[f64; 3]],
    root: [f64; 3],
    axis: [f64; 3],
    pole_dir: [f64; 3],
) -> Result<(), IkChainError> {
    let bone_count = points.len().saturating_sub(1);
    if bone_count < 2 {
        return Ok(());
    }
    let mut perpendicular_sum = [0.0f64; 3];
    for point in points.iter().skip(1).take(bone_count - 1) {
        let relative = v_sub(*point, root);
        let perpendicular = v_sub(relative, v_scale(axis, v_dot(relative, axis)));
        perpendicular_sum = v_add(perpendicular_sum, perpendicular);
    }
    if v_dot(perpendicular_sum, pole_dir) >= 0.0 {
        return Ok(());
    }
    for index in 1..bone_count {
        let point = vec3_at(points, index)?;
        let rotated = v_rotate(v_sub(point, root), axis, PI_F64);
        vec3_set(points, index, v_add(root, rotated))?;
    }
    Ok(())
}

fn convert_vec_list(values: &[[f64; 3]]) -> Result<Vec<[f32; 3]>, IkChainError> {
    values.iter().map(|value| to_f32_vec3(*value)).collect()
}

fn build_joint_motors(
    chain: &IkChain,
    points: &[[f64; 3]],
    dirs: &[[f64; 3]],
) -> Result<Vec<Motor>, IkChainError> {
    let mut motors = Vec::with_capacity(chain.joints.len());
    let mut previous_rotation: Option<Motor> = None;
    for (index, joint) in chain.joints.iter().enumerate() {
        let axis = normalize_f32_vec(joint.offset).ok_or(IkChainError::ZeroLengthBone { index })?;
        let direction = to_f32_vec3(vec3_at(dirs, index)?)?;
        let rotation = match previous_rotation {
            Some(previous) => {
                let predicted = previous.transform_direction(axis)?;
                let delta = shortest_arc_motor(predicted, direction)?;
                delta.compose(&previous)?
            }
            None => shortest_arc_motor(axis, direction)?,
        };
        let position = to_f32_vec3(vec3_at(points, index)?)?;
        let translation = Motor::translation(position[0], position[1], position[2])?;
        motors.push(translation.compose(&rotation)?);
        previous_rotation = Some(rotation);
    }
    Ok(motors)
}

struct PreparedChain {
    lengths: Vec<f64>,
    weights: Vec<f64>,
    dirs: Vec<[f64; 3]>,
    points: Vec<[f64; 3]>,
    total_length: f64,
    root: [f64; 3],
    target: [f64; 3],
    axis: [f64; 3],
    pole_dir: Option<[f64; 3]>,
    base: [f64; 3],
    distance: f64,
}

struct ChainArrays {
    lengths: Vec<f64>,
    weights: Vec<f64>,
    dirs: Vec<[f64; 3]>,
}

fn collect_chain_directions(
    chain: &IkChain,
    input: &IkChainInput,
) -> Result<ChainArrays, IkChainError> {
    let n = chain.joints.len();
    let supplied = input.initial_directions.len();
    if supplied != n {
        return Err(IkChainError::DirectionCountMismatch {
            expected: n,
            actual: supplied,
        });
    }
    let mut lengths = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    let mut dirs = Vec::with_capacity(n);
    for (index, joint) in chain.joints.iter().enumerate() {
        lengths.push(offset_length_f64(joint.offset)?);
        weights.push(f64::from(joint.weight));
        let initial =
            *input
                .initial_directions
                .get(index)
                .ok_or(IkChainError::DirectionCountMismatch {
                    expected: n,
                    actual: supplied,
                })?;
        validate_vec3_f32(initial)?;
        let dir =
            normalize_f64_from_f32(initial).ok_or(IkChainError::DegenerateDirection { index })?;
        dirs.push(dir);
    }
    Ok(ChainArrays {
        lengths,
        weights,
        dirs,
    })
}

fn prepare_chain(chain: &IkChain, input: &IkChainInput) -> Result<PreparedChain, IkChainError> {
    validate_vec3_f32(input.root)?;
    validate_vec3_f32(input.target)?;
    if let Some(pole) = input.pole {
        validate_vec3_f32(pole)?;
    }
    if let Some(base_value) = input.base_direction {
        validate_vec3_f32(base_value)?;
    }
    let ChainArrays {
        lengths,
        weights,
        mut dirs,
    } = collect_chain_directions(chain, input)?;
    let root = to_f64_vec(input.root);
    let target = to_f64_vec(input.target);
    let to_target = v_sub(target, root);
    let distance = v_len(to_target);
    if !distance.is_finite() {
        return Err(IkChainError::NonFinite);
    }
    if distance <= IK_EPSILON {
        return Err(IkChainError::DegenerateTarget);
    }
    let axis = v_scale(to_target, 1.0 / distance);
    let pole_dir = resolve_pole_direction(input.pole, root, axis)?;
    let base = match input.base_direction {
        Some(base_value) => normalize_f64_from_f32(base_value)
            .ok_or(IkChainError::DegenerateDirection { index: 0 })?,
        None => *dirs.first().ok_or(IkChainError::DegenerateGeometry)?,
    };
    let total_length: f64 = lengths.iter().sum();
    if !total_length.is_finite() || total_length <= IK_EPSILON {
        return Err(IkChainError::Overflow);
    }
    if let Some(pole_direction) = pole_dir {
        project_directions_to_pole_plane(&mut dirs, axis, pole_direction)?;
    }
    let mut points = build_points(root, &dirs, &lengths)?;
    if distance < total_length - IK_EPSILON {
        let mass = perpendicular_mass(&points, root, axis);
        if mass <= 1.0e-7 * total_length.max(1.0) {
            let seed_dir = pole_dir.unwrap_or_else(|| orthogonal_unit(axis));
            seed_bent_directions(&mut dirs, seed_dir);
            points = build_points(root, &dirs, &lengths)?;
        }
    }
    Ok(PreparedChain {
        lengths,
        weights,
        dirs,
        points,
        total_length,
        root,
        target,
        axis,
        pole_dir,
        base,
        distance,
    })
}

fn solve_internal(chain: &IkChain, input: &IkChainInput) -> Result<IkChainSolution, IkChainError> {
    chain.validate()?;
    let mut prepared = prepare_chain(chain, input)?;
    let n = chain.joints.len();
    let tolerance = f64::from(chain.solver.tolerance);
    let context = SolverContext {
        chain,
        lengths: &prepared.lengths,
        weights: &prepared.weights,
        root: prepared.root,
        target: prepared.target,
        base: prepared.base,
        pole_dir: prepared.pole_dir,
        tolerance,
        max_iterations: chain.solver.max_iterations,
    };
    let mut limited = false;
    let iterations = if prepared.distance > prepared.total_length {
        prepared.dirs.fill(prepared.axis);
        prepared.points = build_points(prepared.root, &prepared.dirs, &prepared.lengths)?;
        1u32
    } else {
        let initial_achieved = vec3_at(&prepared.points, n)?;
        let initial_error = v_len(v_sub(initial_achieved, prepared.target));
        if initial_error <= tolerance {
            0u32
        } else {
            match chain.solver.kind {
                IkSolverKind::Fabrik => {
                    context
                        .run_fabrik(&mut prepared.dirs, &mut prepared.points, &mut limited)?
                        .0
                }
                IkSolverKind::Ccd => {
                    context
                        .run_ccd(&mut prepared.dirs, &mut prepared.points, &mut limited)?
                        .0
                }
                IkSolverKind::TwoBoneAnalytic => {
                    if n == 2 {
                        context
                            .run_two_bone_analytic(
                                &mut prepared.dirs,
                                &mut prepared.points,
                                &mut limited,
                            )?
                            .0
                    } else if n == 3 {
                        context
                            .run_two_bone_analytic_3bone(
                                &mut prepared.dirs,
                                &mut prepared.points,
                                &mut limited,
                            )?
                            .0
                    } else {
                        return Err(IkChainError::DegenerateGeometry);
                    }
                }
            }
        }
    };
    if let Some(pole_direction) = prepared.pole_dir {
        apply_pole_orientation(
            &mut prepared.points,
            prepared.root,
            prepared.axis,
            pole_direction,
        )?;
    }
    context.enforce_final_limits(&mut prepared.dirs, &mut prepared.points, &mut limited)?;
    let achieved_f64 = vec3_at(&prepared.points, n)?;
    let error_f64 = v_len(v_sub(achieved_f64, prepared.target));
    if !error_f64.is_finite() {
        return Err(IkChainError::NonFinite);
    }
    let converged = error_f64 <= tolerance;
    let joint_motors = build_joint_motors(chain, &prepared.points, &prepared.dirs)?;
    Ok(IkChainSolution {
        joint_positions: convert_vec_list(&prepared.points)?,
        bone_directions: convert_vec_list(&prepared.dirs)?,
        joint_motors,
        achieved: to_f32_vec3(achieved_f64)?,
        error: checked_f32(error_f64)?,
        iterations,
        converged,
        limited,
    })
}

// ---------------------------------------------------------------------------
// Pose application
// ---------------------------------------------------------------------------

fn validate_pose_binding(
    chain: &IkChain,
    skeleton: &SkeletonAsset,
    pose: &Pose,
    joint_indices: &[usize],
    weight: f32,
) -> Result<(), IkChainError> {
    if !weight.is_finite() {
        return Err(IkChainError::NonFinite);
    }
    if !(0.0..=1.0).contains(&weight) {
        return Err(IkChainError::InvalidBlendWeight);
    }
    let skeleton_len = skeleton.len();
    if pose.local().len() != skeleton_len || pose.world().len() != skeleton_len {
        return Err(IkChainError::PoseLengthMismatch);
    }
    let expected = chain.joints.len() + 1;
    if joint_indices.len() != expected {
        return Err(IkChainError::JointCountMismatch {
            expected,
            actual: joint_indices.len(),
        });
    }
    for (position, &joint_index) in joint_indices.iter().enumerate() {
        if joint_index >= skeleton_len {
            return Err(IkChainError::InvalidJoint { joint: joint_index });
        }
        if position > 0 {
            let previous = *joint_indices
                .get(position - 1)
                .ok_or(IkChainError::InvalidJoint { joint: joint_index })?;
            let joint = skeleton
                .joint(joint_index)
                .ok_or(IkChainError::InvalidJoint { joint: joint_index })?;
            let matches = matches!(joint.parent, Some(parent) if usize::from(parent) == previous);
            if !matches {
                return Err(IkChainError::InvalidHierarchy { joint: joint_index });
            }
        }
    }
    Ok(())
}

fn offset_compatible(offset: [f32; 3], rest_translation: [f32; 3]) -> bool {
    let scale = v_len(to_f64_vec(offset)).max(1.0);
    let tolerance = COMPAT_TOLERANCE * scale;
    (0..3).all(|axis| {
        let difference = (f64::from(offset[axis]) - f64::from(rest_translation[axis])).abs();
        difference.is_finite() && difference <= tolerance
    })
}

fn collect_pose_initial(
    chain: &IkChain,
    skeleton: &SkeletonAsset,
    pose: &Pose,
    joint_indices: &[usize],
    target: [f32; 3],
    pole: Option<[f32; 3]>,
) -> Result<IkChainInput, IkChainError> {
    let mut initial_directions = Vec::with_capacity(chain.joints.len());
    for (index, chain_joint) in chain.joints.iter().enumerate() {
        let joint_index = *joint_indices
            .get(index)
            .ok_or(IkChainError::DegenerateGeometry)?;
        let child_index = *joint_indices
            .get(index + 1)
            .ok_or(IkChainError::DegenerateGeometry)?;
        let child = skeleton
            .joint(child_index)
            .ok_or(IkChainError::InvalidJoint { joint: child_index })?;
        let child_translation = child.rest_local.apply_point([0.0, 0.0, 0.0])?;
        if !offset_compatible(chain_joint.offset, child_translation) {
            return Err(IkChainError::IncompatibleOffset { joint: child_index });
        }
        let joint_world = *pose
            .world()
            .get(joint_index)
            .ok_or(IkChainError::InvalidJoint { joint: joint_index })?;
        let child_world = *pose
            .world()
            .get(child_index)
            .ok_or(IkChainError::InvalidJoint { joint: child_index })?;
        let start = joint_world.apply_point([0.0, 0.0, 0.0])?;
        let end = child_world.apply_point([0.0, 0.0, 0.0])?;
        let delta = [end[0] - start[0], end[1] - start[1], end[2] - start[2]];
        let direction = if let Some(unit) = normalize_f32_vec(delta) {
            unit
        } else {
            let axis = normalize_f32_vec(chain_joint.offset)
                .ok_or(IkChainError::ZeroLengthBone { index })?;
            let fallback = joint_world.transform_direction(axis)?;
            normalize_f32_vec(fallback).ok_or(IkChainError::DegenerateDirection { index })?
        };
        initial_directions.push(direction);
    }
    let root_index = *joint_indices
        .first()
        .ok_or(IkChainError::DegenerateGeometry)?;
    let root_world = *pose
        .world()
        .get(root_index)
        .ok_or(IkChainError::InvalidJoint { joint: root_index })?;
    let root = root_world.apply_point([0.0, 0.0, 0.0])?;
    let base_direction = compute_base_direction(chain, skeleton, root_index, &initial_directions)?;
    Ok(IkChainInput {
        root,
        target,
        pole,
        initial_directions,
        base_direction: Some(base_direction),
    })
}

fn compute_base_direction(
    chain: &IkChain,
    skeleton: &SkeletonAsset,
    root_index: usize,
    initial_directions: &[[f32; 3]],
) -> Result<[f32; 3], IkChainError> {
    let first = chain
        .joints
        .first()
        .ok_or(IkChainError::DegenerateGeometry)?;
    let axis = normalize_f32_vec(first.offset).ok_or(IkChainError::ZeroLengthBone { index: 0 })?;
    let root_joint = skeleton
        .joint(root_index)
        .ok_or(IkChainError::InvalidJoint { joint: root_index })?;
    let direction = root_joint.bind_world.transform_direction(axis)?;
    normalize_f32_vec(direction)
        .or_else(|| initial_directions.first().copied())
        .ok_or(IkChainError::DegenerateDirection { index: 0 })
}

fn clamp_local_twist(
    limit: &IkJointLimit,
    rest_rot: &Motor,
    rot_no_twist: Motor,
    desired_q: [f32; 3],
    axis: [f32; 3],
) -> Result<(Motor, bool), IkChainError> {
    let rest_q = rest_rot.transform_direction(axis)?;
    let align_rest = shortest_arc_motor(rest_q, desired_q)?;
    let rest_inverse = rest_rot.inverse()?;
    let align_inverse = align_rest.inverse()?;
    let relative = rot_no_twist
        .compose(&rest_inverse)?
        .compose(&align_inverse)?;
    let twist_angle = rotation_angle_about_axis(&relative, desired_q)?;
    let clamped = soft_clamp_angle(
        f64::from(twist_angle),
        f64::from(limit.min_twist),
        f64::from(limit.max_twist),
        f64::from(limit.softness),
    );
    let clamped_f32 = checked_f32(clamped)?;
    let changed = (f64::from(clamped_f32) - f64::from(twist_angle)).abs() > 1.0e-6;
    let twist_motor = Motor::rotation(desired_q, clamped_f32)?;
    let result = twist_motor.compose(&align_rest)?.compose(rest_rot)?;
    Ok((result, changed))
}

fn compute_pose_locals(
    chain: &IkChain,
    skeleton: &SkeletonAsset,
    pose: &Pose,
    joint_indices: &[usize],
    solution: &IkChainSolution,
) -> Result<(Vec<(usize, Motor)>, bool), IkChainError> {
    let n = chain.joints.len();
    let root_index = *joint_indices
        .first()
        .ok_or(IkChainError::DegenerateGeometry)?;
    let root_skeleton_joint = skeleton
        .joint(root_index)
        .ok_or(IkChainError::InvalidJoint { joint: root_index })?;
    let parent_world = match root_skeleton_joint.parent {
        Some(parent) => {
            let parent_index = usize::from(parent);
            *pose
                .world()
                .get(parent_index)
                .ok_or(IkChainError::InvalidJoint {
                    joint: parent_index,
                })?
        }
        None => Motor::identity(),
    };
    let mut parent_rotation = rotation_only(&parent_world)?;
    let mut updates = Vec::with_capacity(n + 1);
    let mut twist_limited = false;
    for index in 0..n {
        let joint_index = *joint_indices
            .get(index)
            .ok_or(IkChainError::DegenerateGeometry)?;
        let chain_joint = chain
            .joints
            .get(index)
            .ok_or(IkChainError::DegenerateGeometry)?;
        let skeleton_joint = skeleton
            .joint(joint_index)
            .ok_or(IkChainError::InvalidJoint { joint: joint_index })?;
        let axis =
            normalize_f32_vec(chain_joint.offset).ok_or(IkChainError::ZeroLengthBone { index })?;
        let direction = solution
            .bone_directions
            .get(index)
            .copied()
            .ok_or(IkChainError::DegenerateGeometry)?;
        let desired_q = parent_rotation.inverse()?.transform_direction(direction)?;
        let current_local = *pose
            .local()
            .get(joint_index)
            .ok_or(IkChainError::InvalidJoint { joint: joint_index })?;
        let current_rotation = rotation_only(&current_local)?;
        let current_q = current_rotation.transform_direction(axis)?;
        let align_current = shortest_arc_motor(current_q, desired_q)?;
        let rot_no_twist = align_current.compose(&current_rotation)?;
        let local_rotation = if chain_joint.limits.enabled {
            let rest_rotation = rotation_only(&skeleton_joint.rest_local)?;
            let (rot, changed) = clamp_local_twist(
                &chain_joint.limits,
                &rest_rotation,
                rot_no_twist,
                desired_q,
                axis,
            )?;
            twist_limited |= changed;
            rot
        } else {
            rot_no_twist
        };
        let translation = if index == 0 {
            current_local.apply_point([0.0, 0.0, 0.0])?
        } else {
            skeleton_joint.rest_local.apply_point([0.0, 0.0, 0.0])?
        };
        let desired_local = Motor::translation(translation[0], translation[1], translation[2])?
            .compose(&local_rotation)?;
        updates.push((joint_index, desired_local));
        parent_rotation = parent_rotation.compose(&local_rotation)?;
    }
    push_tip_update(skeleton, pose, joint_indices, &mut updates)?;
    Ok((updates, twist_limited))
}

fn push_tip_update(
    skeleton: &SkeletonAsset,
    pose: &Pose,
    joint_indices: &[usize],
    updates: &mut Vec<(usize, Motor)>,
) -> Result<(), IkChainError> {
    let tip_index = *joint_indices
        .last()
        .ok_or(IkChainError::DegenerateGeometry)?;
    let tip_joint = skeleton
        .joint(tip_index)
        .ok_or(IkChainError::InvalidJoint { joint: tip_index })?;
    let current_local = *pose
        .local()
        .get(tip_index)
        .ok_or(IkChainError::InvalidJoint { joint: tip_index })?;
    let current_translation = current_local.apply_point([0.0, 0.0, 0.0])?;
    let rest_translation = tip_joint.rest_local.apply_point([0.0, 0.0, 0.0])?;
    let differs = (0..3).any(|axis| {
        (f64::from(current_translation[axis]) - f64::from(rest_translation[axis])).abs() > 1.0e-6
    });
    if differs {
        let rotation = rotation_only(&current_local)?;
        let desired = Motor::translation(
            rest_translation[0],
            rest_translation[1],
            rest_translation[2],
        )?
        .compose(&rotation)?;
        updates.push((tip_index, desired));
    }
    Ok(())
}

fn commit_pose_updates(
    skeleton: &SkeletonAsset,
    pose: &mut Pose,
    updates: &[(usize, Motor)],
    weight: f32,
) -> Result<(), IkChainError> {
    if weight <= 0.0 {
        return Ok(());
    }
    let backup = pose.clone();
    for &(index, desired) in updates {
        let current = *pose
            .local()
            .get(index)
            .ok_or(IkChainError::InvalidJoint { joint: index })?;
        let value = if weight >= 1.0 {
            desired
        } else {
            match current.nlerp(&desired, weight) {
                Ok(blended) => blended,
                Err(error) => {
                    *pose = backup;
                    return Err(IkChainError::Ga(error));
                }
            }
        };
        if let Err(error) = pose.set_local(index, value) {
            *pose = backup;
            return Err(IkChainError::Skeleton(error));
        }
    }
    if let Err(error) = pose.update_world(skeleton) {
        *pose = backup;
        return Err(IkChainError::Skeleton(error));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Strict JSON schema version 1
// ---------------------------------------------------------------------------

fn invalid_json(message: &str) -> IkChainError {
    IkChainError::InvalidJson(message.to_owned())
}

fn json_number(value: f64) -> Result<json::Value, IkChainError> {
    json::Value::number(value).map_err(IkChainError::Json)
}

fn insert_json(
    object: &mut json::Value,
    key: &str,
    value: json::Value,
) -> Result<(), IkChainError> {
    object.insert(key, value).map_err(IkChainError::Json)
}

fn joint_to_json(joint: &IkChainJoint) -> Result<json::Value, IkChainError> {
    let mut object = json::Value::object();
    let offset = json::Value::Array(
        joint
            .offset
            .iter()
            .map(|value| json_number(f64::from(*value)))
            .collect::<Result<Vec<_>, _>>()?,
    );
    insert_json(&mut object, "offset", offset)?;
    insert_json(&mut object, "weight", json_number(f64::from(joint.weight))?)?;
    let mut limits = json::Value::object();
    insert_json(
        &mut limits,
        "enabled",
        json::Value::Bool(joint.limits.enabled),
    )?;
    insert_json(
        &mut limits,
        "min_angle",
        json_number(f64::from(joint.limits.min_angle))?,
    )?;
    insert_json(
        &mut limits,
        "max_angle",
        json_number(f64::from(joint.limits.max_angle))?,
    )?;
    insert_json(
        &mut limits,
        "min_twist",
        json_number(f64::from(joint.limits.min_twist))?,
    )?;
    insert_json(
        &mut limits,
        "max_twist",
        json_number(f64::from(joint.limits.max_twist))?,
    )?;
    insert_json(
        &mut limits,
        "softness",
        json_number(f64::from(joint.limits.softness))?,
    )?;
    insert_json(&mut object, "limits", limits)?;
    Ok(object)
}

fn expect_object<'a>(
    value: &'a json::Value,
    context: &str,
) -> Result<&'a [(String, json::Value)], IkChainError> {
    value
        .as_object()
        .ok_or_else(|| IkChainError::InvalidJson(format!("'{context}' must be an object")))
}

fn ensure_keys(
    entries: &[(String, json::Value)],
    allowed: &[&str],
    context: &str,
) -> Result<(), IkChainError> {
    for (index, (key, _)) in entries.iter().enumerate() {
        if !allowed.contains(&key.as_str()) {
            return Err(IkChainError::InvalidJson(format!(
                "unknown field '{key}' in {context}"
            )));
        }
        if entries
            .iter()
            .take(index)
            .any(|(previous, _)| previous == key)
        {
            return Err(IkChainError::InvalidJson(format!(
                "duplicate field '{key}' in {context}"
            )));
        }
    }
    Ok(())
}

fn require_field<'a>(
    value: &'a json::Value,
    key: &str,
    context: &str,
) -> Result<&'a json::Value, IkChainError> {
    value
        .get(key)
        .ok_or_else(|| IkChainError::InvalidJson(format!("missing field '{key}' in {context}")))
}

fn expect_string<'a>(value: &'a json::Value, context: &str) -> Result<&'a str, IkChainError> {
    value
        .as_str()
        .ok_or_else(|| IkChainError::InvalidJson(format!("'{context}' must be a string")))
}

fn expect_bool(value: &json::Value, context: &str) -> Result<bool, IkChainError> {
    match value {
        json::Value::Bool(flag) => Ok(*flag),
        _ => Err(IkChainError::InvalidJson(format!(
            "'{context}' must be a boolean"
        ))),
    }
}

fn expect_f32(value: &json::Value, context: &str) -> Result<f32, IkChainError> {
    let json::Value::Number(number) = value else {
        return Err(IkChainError::InvalidJson(format!(
            "'{context}' must be a number"
        )));
    };
    if !number.is_finite() {
        return Err(IkChainError::NonFinite);
    }
    let converted = *number as f32;
    if converted.is_finite() {
        Ok(converted)
    } else {
        Err(IkChainError::Overflow)
    }
}

fn expect_u32(value: &json::Value, context: &str) -> Result<u32, IkChainError> {
    let json::Value::Number(number) = value else {
        return Err(IkChainError::InvalidJson(format!(
            "'{context}' must be a non-negative integer"
        )));
    };
    if !number.is_finite()
        || *number < 0.0
        || number.fract() != 0.0
        || *number > f64::from(u32::MAX)
    {
        return Err(IkChainError::InvalidJson(format!(
            "'{context}' must be a non-negative integer"
        )));
    }
    Ok(*number as u32)
}

fn parse_schema(value: &json::Value) -> Result<u32, IkChainError> {
    let json::Value::Number(number) = value else {
        return Err(invalid_json("'schema' must be a non-negative integer"));
    };
    if !number.is_finite()
        || *number < 0.0
        || number.fract() != 0.0
        || *number > f64::from(u32::MAX)
    {
        return Err(invalid_json("'schema' must be a non-negative integer"));
    }
    Ok(*number as u32)
}

fn expect_vec3(value: &json::Value, context: &str) -> Result<[f32; 3], IkChainError> {
    let array = value
        .as_array()
        .ok_or_else(|| IkChainError::InvalidJson(format!("'{context}' must be an array")))?;
    if array.len() != 3 {
        return Err(IkChainError::InvalidJson(format!(
            "'{context}' must contain 3 numbers"
        )));
    }
    let x = expect_f32(
        array.first().ok_or_else(|| invalid_json("offset x"))?,
        context,
    )?;
    let y = expect_f32(
        array.get(1).ok_or_else(|| invalid_json("offset y"))?,
        context,
    )?;
    let z = expect_f32(
        array.get(2).ok_or_else(|| invalid_json("offset z"))?,
        context,
    )?;
    Ok([x, y, z])
}

fn limit_from_json(value: &json::Value) -> Result<IkJointLimit, IkChainError> {
    let entries = expect_object(value, "limits")?;
    ensure_keys(
        entries,
        &[
            "enabled",
            "min_angle",
            "max_angle",
            "min_twist",
            "max_twist",
            "softness",
        ],
        "limits",
    )?;
    Ok(IkJointLimit {
        enabled: expect_bool(require_field(value, "enabled", "limits")?, "enabled")?,
        min_angle: expect_f32(require_field(value, "min_angle", "limits")?, "min_angle")?,
        max_angle: expect_f32(require_field(value, "max_angle", "limits")?, "max_angle")?,
        min_twist: expect_f32(require_field(value, "min_twist", "limits")?, "min_twist")?,
        max_twist: expect_f32(require_field(value, "max_twist", "limits")?, "max_twist")?,
        softness: expect_f32(require_field(value, "softness", "limits")?, "softness")?,
    })
}

fn joint_from_json(value: &json::Value) -> Result<IkChainJoint, IkChainError> {
    let entries = expect_object(value, "joint")?;
    ensure_keys(entries, &["offset", "weight", "limits"], "joint")?;
    let offset = expect_vec3(require_field(value, "offset", "joint")?, "offset")?;
    let weight = expect_f32(require_field(value, "weight", "joint")?, "weight")?;
    let limits = limit_from_json(require_field(value, "limits", "joint")?)?;
    Ok(IkChainJoint {
        offset,
        limits,
        weight,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ga::GaError;
    use crate::skeleton::{JointLimits, Pose, RestJoint, SkeletonAsset};
    use std::f32::consts::PI;

    const TOL: f32 = 1.0e-3;

    fn config(kind: IkSolverKind, max_iterations: u32, tolerance: f32) -> IkSolverConfig {
        IkSolverConfig {
            kind,
            max_iterations,
            tolerance,
        }
    }

    fn chain_of(lengths: &[f32], solver: IkSolverConfig) -> IkChain {
        let joints = lengths
            .iter()
            .map(|&length| IkChainJoint::from_length(length).expect("valid length"))
            .collect();
        IkChain::new(joints, solver).expect("valid chain")
    }

    fn make_input(
        root: [f32; 3],
        target: [f32; 3],
        pole: Option<[f32; 3]>,
        directions: &[[f32; 3]],
    ) -> IkChainInput {
        IkChainInput {
            root,
            target,
            pole,
            initial_directions: directions.to_vec(),
            base_direction: None,
        }
    }

    fn assert_vec_close(actual: [f32; 3], expected: [f32; 3], tolerance: f32) {
        for axis in 0..3 {
            assert!(
                (actual[axis] - expected[axis]).abs() <= tolerance,
                "axis {axis}: actual {actual:?} expected {expected:?} tol {tolerance}"
            );
        }
    }

    fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let dz = a[2] - b[2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    }

    fn assert_lengths(solution: &IkChainSolution, lengths: &[f32]) {
        for (index, &length) in lengths.iter().enumerate() {
            let a = solution.joint_positions[index];
            let b = solution.joint_positions[index + 1];
            assert!(
                (distance(a, b) - length).abs() <= 1.0e-3,
                "bone {index} length {} expected {length}",
                distance(a, b)
            );
        }
    }

    fn skeleton_for_lengths(lengths: &[f32]) -> SkeletonAsset {
        let mut joints = vec![RestJoint {
            name: "root".into(),
            parent: None,
            rest_local: Motor::identity(),
            deform: true,
            socket: false,
            limits: JointLimits::default(),
        }];
        for (index, &length) in lengths.iter().enumerate() {
            joints.push(RestJoint {
                name: format!("j{}", index + 1),
                parent: Some(index as u16),
                rest_local: Motor::translation(length, 0.0, 0.0).expect("translation"),
                deform: true,
                socket: false,
                limits: JointLimits::default(),
            });
        }
        SkeletonAsset::from_rest_pose(joints).expect("valid skeleton")
    }

    fn dirs_x(count: usize) -> Vec<[f32; 3]> {
        vec![[1.0, 0.0, 0.0]; count]
    }

    #[test]
    fn fabrik_solves_two_bone_chain_with_pole() {
        let chain = chain_of(&[1.0, 1.0], config(IkSolverKind::Fabrik, 64, TOL));
        let input = make_input([0.0; 3], [1.5, 0.0, 0.0], Some([0.0, 1.0, 0.0]), &dirs_x(2));
        let solution = chain.solve(&input).expect("solve");
        assert!(solution.converged, "error {}", solution.error);
        assert!(solution.error <= TOL + 1.0e-5);
        assert_eq!(solution.joint_positions.len(), 3);
        assert_eq!(solution.bone_directions.len(), 2);
        assert_eq!(solution.joint_motors.len(), 2);
        assert_vec_close(solution.achieved, [1.5, 0.0, 0.0], TOL);
        assert_lengths(&solution, &[1.0, 1.0]);
        assert!(solution.joint_positions[1][1] > 0.1);
        for (index, motor) in solution.joint_motors.iter().enumerate() {
            let origin = motor.apply_point([0.0; 3]).expect("origin");
            assert_vec_close(origin, solution.joint_positions[index], 1.0e-4);
            let axis = motor
                .transform_direction([1.0, 0.0, 0.0])
                .expect("direction");
            assert_vec_close(axis, solution.bone_directions[index], 1.0e-4);
        }
    }

    #[test]
    fn ccd_solves_two_and_three_bone_chains() {
        for (lengths, target) in [
            (vec![1.0, 1.0], [1.5, 0.0, 0.0]),
            (vec![1.0, 1.0, 1.0], [1.8, 1.0, 0.3]),
        ] {
            let chain = chain_of(&lengths, config(IkSolverKind::Ccd, 256, TOL));
            let input = make_input(
                [0.0; 3],
                target,
                Some([0.0, 0.0, 1.0]),
                &dirs_x(lengths.len()),
            );
            let solution = chain.solve(&input).expect("solve");
            assert!(solution.converged, "error {}", solution.error);
            assert_vec_close(solution.achieved, target, TOL);
            assert_lengths(&solution, &lengths);
        }
    }

    #[test]
    fn fabrik_solves_three_bone_chain() {
        let chain = chain_of(&[1.0, 1.0, 1.0], config(IkSolverKind::Fabrik, 256, TOL));
        let input = make_input([0.0; 3], [1.8, 1.0, 0.3], Some([0.0, 0.0, 1.0]), &dirs_x(3));
        let solution = chain.solve(&input).expect("solve");
        assert!(solution.converged, "error {}", solution.error);
        assert!(solution.error <= TOL + 1.0e-5);
        assert_vec_close(solution.achieved, [1.8, 1.0, 0.3], TOL);
        assert_lengths(&solution, &[1.0, 1.0, 1.0]);
        assert!(solution.iterations >= 1);
    }

    #[test]
    fn n_bone_chains_converge_for_both_solvers() {
        let lengths = vec![0.5; 8];
        for kind in [IkSolverKind::Fabrik, IkSolverKind::Ccd] {
            let chain = chain_of(&lengths, config(kind, 256, 1.0e-2));
            let input = make_input([0.0; 3], [2.0, 1.5, 0.8], Some([0.0, 0.0, 1.0]), &dirs_x(8));
            let solution = chain.solve(&input).expect("solve");
            assert!(solution.converged, "{kind:?} error {}", solution.error);
            assert_lengths(&solution, &lengths);
            assert_eq!(solution.joint_positions.len(), 9);
        }
    }

    #[test]
    fn unreachable_target_extends_chain_honestly() {
        for kind in [IkSolverKind::Fabrik, IkSolverKind::Ccd] {
            let chain = chain_of(&[1.0, 1.0, 1.0], config(kind, 32, TOL));
            let input = make_input([0.0; 3], [10.0, 0.0, 0.0], None, &dirs_x(3));
            let solution = chain.solve(&input).expect("solve");
            assert!(!solution.converged);
            assert!((solution.error - 7.0).abs() <= 1.0e-3);
            assert_vec_close(solution.achieved, [3.0, 0.0, 0.0], 1.0e-3);
            assert_eq!(solution.iterations, 1);
            assert_lengths(&solution, &[1.0, 1.0, 1.0]);
            for direction in &solution.bone_directions {
                assert_vec_close(*direction, [1.0, 0.0, 0.0], 1.0e-4);
            }
        }
    }

    #[test]
    fn pole_selects_bend_side_for_both_solvers() {
        for kind in [IkSolverKind::Fabrik, IkSolverKind::Ccd] {
            let chain = chain_of(&[1.0, 1.0], config(kind, 64, TOL));
            let positive = chain
                .solve(&make_input(
                    [0.0; 3],
                    [1.5, 0.0, 0.0],
                    Some([0.0, 1.0, 0.0]),
                    &dirs_x(2),
                ))
                .expect("positive pole");
            let negative = chain
                .solve(&make_input(
                    [0.0; 3],
                    [1.5, 0.0, 0.0],
                    Some([0.0, -1.0, 0.0]),
                    &dirs_x(2),
                ))
                .expect("negative pole");
            assert!(positive.joint_positions[1][1] > 0.1, "{kind:?}");
            assert!(negative.joint_positions[1][1] < -0.1, "{kind:?}");
            assert!(positive.converged && negative.converged);
        }
    }

    #[test]
    fn pole_and_target_degeneracies_are_rejected() {
        let chain = chain_of(&[1.0, 1.0], config(IkSolverKind::Fabrik, 64, TOL));
        let collinear = make_input([0.0; 3], [1.5, 0.0, 0.0], Some([3.0, 0.0, 0.0]), &dirs_x(2));
        assert_eq!(
            chain.solve(&collinear).unwrap_err(),
            IkChainError::DegeneratePole
        );
        let nan_pole = make_input(
            [0.0; 3],
            [1.5, 0.0, 0.0],
            Some([0.0, f32::NAN, 0.0]),
            &dirs_x(2),
        );
        assert_eq!(chain.solve(&nan_pole).unwrap_err(), IkChainError::NonFinite);
        let same_point = make_input([0.0; 3], [0.0; 3], None, &dirs_x(2));
        assert_eq!(
            chain.solve(&same_point).unwrap_err(),
            IkChainError::DegenerateTarget
        );
    }

    #[test]
    fn angle_limits_clamp_bend_and_report_honestly() {
        let mut joints = vec![
            IkChainJoint::from_length(1.0).expect("joint"),
            IkChainJoint::from_length(1.0).expect("joint"),
        ];
        joints[1].limits = IkJointLimit {
            enabled: true,
            max_angle: 0.5,
            ..IkJointLimit::default()
        };
        let chain = IkChain::new(joints, config(IkSolverKind::Fabrik, 128, TOL)).expect("chain");
        let input = make_input([0.0; 3], [1.5, 0.0, 0.0], Some([0.0, 1.0, 0.0]), &dirs_x(2));
        let solution = chain.solve(&input).expect("solve");
        assert!(solution.limited);
        assert!(!solution.converged);
        assert!(solution.error > 0.1);
        let dot = solution.bone_directions[0][0] * solution.bone_directions[1][0]
            + solution.bone_directions[0][1] * solution.bone_directions[1][1]
            + solution.bone_directions[0][2] * solution.bone_directions[1][2];
        let bend = dot.clamp(-1.0, 1.0).acos();
        assert!(bend <= 0.5 + 1.0e-3, "bend {bend}");
        assert_lengths(&solution, &[1.0, 1.0]);
    }

    #[test]
    fn root_limit_uses_base_direction() {
        let mut joints = vec![
            IkChainJoint::from_length(1.0).expect("joint"),
            IkChainJoint::from_length(1.0).expect("joint"),
        ];
        joints[0].limits = IkJointLimit {
            enabled: true,
            max_angle: 0.1,
            ..IkJointLimit::default()
        };
        let chain = IkChain::new(joints, config(IkSolverKind::Fabrik, 64, TOL)).expect("chain");
        let mut input = make_input([0.0; 3], [2.0, 0.0, 0.0], None, &dirs_x(2));
        input.base_direction = Some([0.0, 0.0, 1.0]);
        let solution = chain.solve(&input).expect("solve");
        assert!(solution.limited);
        let root_direction = solution.bone_directions[0];
        let angle = root_direction[2].clamp(-1.0, 1.0).acos();
        assert!(angle <= 0.1 + 1.0e-3, "angle {angle}");
        assert!(solution.error > 1.0);
    }

    #[test]
    fn soft_limit_is_softer_than_hard_limit() {
        let solve_with = |softness: f32| {
            let mut joints = vec![
                IkChainJoint::from_length(1.0).expect("joint"),
                IkChainJoint::from_length(1.0).expect("joint"),
            ];
            joints[1].limits = IkJointLimit {
                enabled: true,
                max_angle: 0.5,
                softness,
                ..IkJointLimit::default()
            };
            let chain =
                IkChain::new(joints, config(IkSolverKind::Fabrik, 128, TOL)).expect("chain");
            let input = make_input([0.0; 3], [1.5, 0.0, 0.0], Some([0.0, 1.0, 0.0]), &dirs_x(2));
            let solution = chain.solve(&input).expect("solve");
            let a = solution.bone_directions[0];
            let b = solution.bone_directions[1];
            let bend = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2])
                .clamp(-1.0, 1.0)
                .acos();
            (bend, solution.limited)
        };
        let (hard, hard_limited) = solve_with(0.0);
        let (soft, soft_limited) = solve_with(0.5);
        assert!(hard_limited && soft_limited);
        assert!(soft <= 0.5 + 1.0e-3);
        assert!(soft < hard - 1.0e-3, "hard {hard} soft {soft}");
    }

    #[test]
    fn per_joint_weight_zero_freezes_direction() {
        let mut joints = vec![
            IkChainJoint::from_length(1.0).expect("joint"),
            IkChainJoint::from_length(1.0).expect("joint"),
        ];
        joints[1].weight = 0.0;
        let chain = IkChain::new(joints, config(IkSolverKind::Fabrik, 64, TOL)).expect("chain");
        let input = make_input([0.0; 3], [1.5, 0.5, 0.0], None, &dirs_x(2));
        let solution = chain.solve(&input).expect("solve");
        assert_vec_close(solution.bone_directions[1], [1.0, 0.0, 0.0], 1.0e-5);
        assert!(distance(solution.bone_directions[0], [1.0, 0.0, 0.0]) > 0.05);
    }

    #[test]
    fn benchmark_smoke_sixteen_bones_hundred_iterations() {
        let lengths = vec![0.4; 16];
        let chain = chain_of(&lengths, config(IkSolverKind::Fabrik, 100, 1.0e-3));
        let input = make_input(
            [0.0; 3],
            [3.0, 2.0, 1.5],
            Some([0.0, 0.0, 1.0]),
            &dirs_x(16),
        );
        let solution = chain.solve(&input).expect("solve");
        assert!(solution.iterations <= 100);
        assert_eq!(solution.joint_positions.len(), 17);
        assert!(solution.error.is_finite());
        assert_lengths(&solution, &lengths);
    }

    #[test]
    fn solve_is_bit_deterministic_for_both_solvers() {
        for kind in [IkSolverKind::Fabrik, IkSolverKind::Ccd] {
            let chain = chain_of(&[0.8, 0.7, 0.6, 0.5], config(kind, 128, TOL));
            let input = make_input(
                [0.1, -0.2, 0.3],
                [1.4, 0.9, -0.4],
                Some([0.0, 0.0, 1.0]),
                &[
                    [1.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                ],
            );
            let first = chain.solve(&input).expect("first");
            let second = chain.solve(&input).expect("second");
            assert_eq!(first.iterations, second.iterations);
            assert_eq!(first.error.to_bits(), second.error.to_bits());
            assert_eq!(first.achieved, second.achieved);
            for (a, b) in first
                .joint_positions
                .iter()
                .zip(second.joint_positions.iter())
            {
                for axis in 0..3 {
                    assert_eq!(a[axis].to_bits(), b[axis].to_bits());
                }
            }
            for (a, b) in first.joint_motors.iter().zip(second.joint_motors.iter()) {
                assert_eq!(a.coefficients(), b.coefficients());
            }
        }
    }

    #[test]
    fn apply_to_pose_reaches_target_and_preserves_root() {
        let skeleton = skeleton_for_lengths(&[1.0, 1.0]);
        let chain = chain_of(&[1.0, 1.0], config(IkSolverKind::Fabrik, 128, TOL));
        let mut pose = Pose::new(&skeleton);
        let root_before = pose.world()[0].apply_point([0.0; 3]).expect("origin");
        let solution = chain
            .apply_to_pose(
                &skeleton,
                &mut pose,
                &[0, 1, 2],
                [1.5, 0.5, 0.0],
                Some([0.0, 0.0, 1.0]),
                1.0,
            )
            .expect("apply");
        assert!(solution.converged, "error {}", solution.error);
        let tip = pose.world()[2].apply_point([0.0; 3]).expect("tip");
        let root_after = pose.world()[0].apply_point([0.0; 3]).expect("root");
        let mid = pose.world()[1].apply_point([0.0; 3]).expect("mid");
        assert_vec_close(tip, solution.achieved, 2.0e-3);
        assert_vec_close(tip, [1.5, 0.5, 0.0], 5.0e-3);
        assert_vec_close(root_after, root_before, 1.0e-5);
        assert_vec_close(mid, solution.joint_positions[1], 2.0e-3);
        assert!((distance(root_after, mid) - 1.0).abs() <= 1.0e-3);
        assert!((distance(mid, tip) - 1.0).abs() <= 1.0e-3);
    }

    #[test]
    fn apply_to_pose_weight_blends_and_zero_is_identity() {
        let skeleton = skeleton_for_lengths(&[1.0, 1.0]);
        let chain = chain_of(&[1.0, 1.0], config(IkSolverKind::Fabrik, 128, TOL));
        let original = Pose::new(&skeleton);
        let mut zero = original.clone();
        let solution = chain
            .apply_to_pose(
                &skeleton,
                &mut zero,
                &[0, 1, 2],
                [1.5, 0.5, 0.0],
                Some([0.0, 0.0, 1.0]),
                0.0,
            )
            .expect("zero weight");
        assert!(solution.converged);
        assert_eq!(zero, original);
        let mut half = original.clone();
        chain
            .apply_to_pose(
                &skeleton,
                &mut half,
                &[0, 1, 2],
                [1.5, 0.5, 0.0],
                Some([0.0, 0.0, 1.0]),
                0.5,
            )
            .expect("half weight");
        let mut full = original.clone();
        chain
            .apply_to_pose(
                &skeleton,
                &mut full,
                &[0, 1, 2],
                [1.5, 0.5, 0.0],
                Some([0.0, 0.0, 1.0]),
                1.0,
            )
            .expect("full weight");
        let rest_tip = [2.0, 0.0, 0.0];
        let tip_half = half.world()[2].apply_point([0.0; 3]).expect("half tip");
        let tip_full = full.world()[2].apply_point([0.0; 3]).expect("full tip");
        assert!(distance(tip_half, rest_tip) > 0.05);
        assert!(distance(tip_full, rest_tip) > distance(tip_half, rest_tip));
    }

    #[test]
    fn apply_to_pose_is_deterministic_bit_for_bit() {
        let skeleton = skeleton_for_lengths(&[0.9, 0.8, 0.7]);
        let chain = chain_of(&[0.9, 0.8, 0.7], config(IkSolverKind::Ccd, 128, TOL));
        let mut first = Pose::new(&skeleton);
        let mut second = Pose::new(&skeleton);
        let first_solution = chain
            .apply_to_pose(
                &skeleton,
                &mut first,
                &[0, 1, 2, 3],
                [1.2, 0.9, 0.5],
                Some([0.0, 0.0, 1.0]),
                1.0,
            )
            .expect("first");
        let second_solution = chain
            .apply_to_pose(
                &skeleton,
                &mut second,
                &[0, 1, 2, 3],
                [1.2, 0.9, 0.5],
                Some([0.0, 0.0, 1.0]),
                1.0,
            )
            .expect("second");
        assert_eq!(first_solution, second_solution);
        assert_eq!(first, second);
        for (left, right) in first.local().iter().zip(second.local().iter()) {
            assert_eq!(left.coefficients(), right.coefficients());
        }
    }

    fn twisted_pose(skeleton: &SkeletonAsset, twist: f32) -> Pose {
        let rotation = Motor::rotation([1.0, 0.0, 0.0], twist).expect("rotation");
        let translation = Motor::translation(1.0, 0.0, 0.0).expect("translation");
        let local = translation.compose(&rotation).expect("compose");
        let mut pose = Pose::new(skeleton);
        pose.set_local(1, local).expect("set local");
        pose.update_world(skeleton).expect("update world");
        pose
    }

    #[test]
    fn twist_limit_clamps_pose_joint_without_moving_bones() {
        let skeleton = skeleton_for_lengths(&[1.0, 1.0]);
        let mut joints = vec![
            IkChainJoint::from_length(1.0).expect("joint"),
            IkChainJoint::from_length(1.0).expect("joint"),
        ];
        joints[1].limits = IkJointLimit {
            enabled: true,
            min_twist: 0.0,
            max_twist: 0.5,
            ..IkJointLimit::default()
        };
        let chain = IkChain::new(joints, config(IkSolverKind::Fabrik, 64, TOL)).expect("chain");
        let mut pose = twisted_pose(&skeleton, 1.2);
        let tip_before = pose.world()[2].apply_point([0.0; 3]).expect("tip");
        let solution = chain
            .apply_to_pose(&skeleton, &mut pose, &[0, 1, 2], [2.0, 0.0, 0.0], None, 1.0)
            .expect("apply");
        assert!(solution.limited);
        let tip_after = pose.world()[2].apply_point([0.0; 3]).expect("tip");
        assert_vec_close(tip_after, tip_before, 1.0e-4);
        let expected = Motor::translation(1.0, 0.0, 0.0)
            .expect("translation")
            .compose(&Motor::rotation([1.0, 0.0, 0.0], 0.5).expect("rotation"))
            .expect("compose");
        for (actual, target) in pose.local()[1]
            .coefficients()
            .iter()
            .zip(expected.coefficients().iter())
        {
            assert!(
                (actual - target).abs() <= 1.0e-3,
                "actual {actual} expected {target}"
            );
        }
    }

    #[test]
    fn twist_within_limit_and_disabled_twist_are_preserved() {
        let skeleton = skeleton_for_lengths(&[1.0, 1.0]);
        let mut joints = vec![
            IkChainJoint::from_length(1.0).expect("joint"),
            IkChainJoint::from_length(1.0).expect("joint"),
        ];
        joints[1].limits = IkJointLimit {
            enabled: true,
            min_twist: 0.0,
            max_twist: 0.5,
            ..IkJointLimit::default()
        };
        let chain = IkChain::new(joints, config(IkSolverKind::Fabrik, 64, TOL)).expect("chain");
        let mut pose = twisted_pose(&skeleton, 0.3);
        let before = pose.local()[1];
        let solution = chain
            .apply_to_pose(&skeleton, &mut pose, &[0, 1, 2], [2.0, 0.0, 0.0], None, 1.0)
            .expect("apply");
        assert!(!solution.limited);
        for (actual, target) in pose.local()[1]
            .coefficients()
            .iter()
            .zip(before.coefficients().iter())
        {
            assert!((actual - target).abs() <= 1.0e-4);
        }
    }

    fn assert_rejected_unchanged(
        result: Result<IkChainSolution, IkChainError>,
        pose: &Pose,
        before: &Pose,
    ) -> IkChainError {
        let error = result.expect_err("expected error");
        assert_eq!(pose, before);
        error
    }

    #[test]
    fn apply_to_pose_is_transactional_on_errors() {
        let skeleton = skeleton_for_lengths(&[1.0, 1.0]);
        let chain = chain_of(&[1.0, 1.0], config(IkSolverKind::Fabrik, 64, TOL));
        let mut pose = Pose::new(&skeleton);
        let before = pose.clone();
        let nan_target = chain.apply_to_pose(
            &skeleton,
            &mut pose,
            &[0, 1, 2],
            [f32::NAN, 0.0, 0.0],
            None,
            1.0,
        );
        assert_eq!(
            assert_rejected_unchanged(nan_target, &pose, &before),
            IkChainError::NonFinite
        );
        let bad_pole = chain.apply_to_pose(
            &skeleton,
            &mut pose,
            &[0, 1, 2],
            [1.5, 0.5, 0.0],
            Some([3.0, 1.0, 0.0]),
            1.0,
        );
        assert_eq!(
            assert_rejected_unchanged(bad_pole, &pose, &before),
            IkChainError::DegeneratePole
        );
        let bad_count =
            chain.apply_to_pose(&skeleton, &mut pose, &[0, 1], [1.5, 0.5, 0.0], None, 1.0);
        assert_eq!(
            assert_rejected_unchanged(bad_count, &pose, &before),
            IkChainError::JointCountMismatch {
                expected: 3,
                actual: 2
            }
        );
        let bad_order =
            chain.apply_to_pose(&skeleton, &mut pose, &[0, 2, 1], [1.5, 0.5, 0.0], None, 1.0);
        assert_eq!(
            assert_rejected_unchanged(bad_order, &pose, &before),
            IkChainError::InvalidHierarchy { joint: 2 }
        );
        let bad_index =
            chain.apply_to_pose(&skeleton, &mut pose, &[0, 1, 9], [1.5, 0.5, 0.0], None, 1.0);
        assert_eq!(
            assert_rejected_unchanged(bad_index, &pose, &before),
            IkChainError::InvalidJoint { joint: 9 }
        );
        let bad_weight =
            chain.apply_to_pose(&skeleton, &mut pose, &[0, 1, 2], [1.5, 0.5, 0.0], None, 1.5);
        assert_eq!(
            assert_rejected_unchanged(bad_weight, &pose, &before),
            IkChainError::InvalidBlendWeight
        );
        let degenerate_target =
            chain.apply_to_pose(&skeleton, &mut pose, &[0, 1, 2], [0.0; 3], None, 1.0);
        assert_eq!(
            assert_rejected_unchanged(degenerate_target, &pose, &before),
            IkChainError::DegenerateTarget
        );
    }

    #[test]
    fn apply_to_pose_rejects_incompatible_chain_and_pose() {
        let skeleton = skeleton_for_lengths(&[1.0, 1.0]);
        let chain = chain_of(&[1.0, 2.0], config(IkSolverKind::Fabrik, 64, TOL));
        let mut pose = Pose::new(&skeleton);
        let before = pose.clone();
        let mismatch =
            chain.apply_to_pose(&skeleton, &mut pose, &[0, 1, 2], [1.0, 0.0, 0.0], None, 1.0);
        assert_eq!(
            assert_rejected_unchanged(mismatch, &pose, &before),
            IkChainError::IncompatibleOffset { joint: 2 }
        );
        let single = skeleton_for_lengths(&[]);
        let mut wrong_pose = Pose::new(&single);
        let wrong_before = wrong_pose.clone();
        let matching = chain_of(&[1.0, 1.0], config(IkSolverKind::Fabrik, 64, TOL));
        let length_mismatch = matching.apply_to_pose(
            &skeleton,
            &mut wrong_pose,
            &[0, 1, 2],
            [1.0, 0.0, 0.0],
            None,
            1.0,
        );
        assert_eq!(
            assert_rejected_unchanged(length_mismatch, &wrong_pose, &wrong_before),
            IkChainError::PoseLengthMismatch
        );
    }

    #[test]
    fn joint_helpers_validate_and_report_lengths() {
        assert_eq!(
            IkChainJoint::from_length(0.0).unwrap_err(),
            IkChainError::ZeroLengthBone { index: 0 }
        );
        assert_eq!(
            IkChainJoint::from_length(f32::NAN).unwrap_err(),
            IkChainError::NonFinite
        );
        let joint = IkChainJoint::from_offset([3.0, 4.0, 0.0]).expect("joint");
        assert!((joint.bone_length() - 5.0).abs() <= 1.0e-6);
        assert_eq!(
            IkChainJoint::from_offset([0.0; 3]).unwrap_err(),
            IkChainError::ZeroLengthBone { index: 0 }
        );
        let mut limits = IkJointLimit::default();
        assert_eq!(limits.validate(), Ok(()));
        limits.enabled = true;
        limits.min_angle = 0.5;
        limits.max_angle = 0.2;
        assert_eq!(
            limits.validate().unwrap_err(),
            IkChainError::InvalidLimit { index: 0 }
        );
        assert_eq!(IkSolverKind::parse("fabrik"), Ok(IkSolverKind::Fabrik));
        assert_eq!(IkSolverKind::parse("ccd"), Ok(IkSolverKind::Ccd));
        assert_eq!(IkSolverKind::Ccd.as_str(), "ccd");
        assert!(matches!(
            IkSolverKind::parse("other"),
            Err(IkChainError::InvalidJson(_))
        ));
    }

    #[test]
    fn chain_validation_rejects_bad_configuration() {
        let good = || {
            vec![
                IkChainJoint::from_length(1.0).expect("joint"),
                IkChainJoint::from_length(1.0).expect("joint"),
            ]
        };
        let solver = IkSolverConfig::default();
        assert_eq!(
            IkChain::new(vec![IkChainJoint::from_length(1.0).expect("joint")], solver).unwrap_err(),
            IkChainError::TooFewJoints { count: 1 }
        );
        assert_eq!(
            IkChain::new(vec![], solver).unwrap_err(),
            IkChainError::TooFewJoints { count: 0 }
        );
        assert_eq!(
            IkChain::new(
                vec![IkChainJoint::from_length(1.0).expect("joint"); MAX_IK_CHAIN_JOINTS + 1],
                solver
            )
            .unwrap_err(),
            IkChainError::TooManyJoints {
                count: MAX_IK_CHAIN_JOINTS + 1
            }
        );
        let mut zero = good();
        zero[1].offset = [0.0; 3];
        assert_eq!(
            IkChain::new(zero, solver).unwrap_err(),
            IkChainError::ZeroLengthBone { index: 1 }
        );
        let mut nan = good();
        nan[0].offset = [f32::NAN, 0.0, 0.0];
        assert_eq!(
            IkChain::new(nan, solver).unwrap_err(),
            IkChainError::NonFinite
        );
        let mut overflow = good();
        overflow[0].offset = [f32::MAX, f32::MAX, 0.0];
        assert_eq!(
            IkChain::new(overflow, solver).unwrap_err(),
            IkChainError::Overflow
        );
        let mut heavy = good();
        heavy[0].weight = 1.5;
        assert_eq!(
            IkChain::new(heavy, solver).unwrap_err(),
            IkChainError::InvalidWeight { index: 0 }
        );
        let mut negative = good();
        negative[1].weight = -0.1;
        assert_eq!(
            IkChain::new(negative, solver).unwrap_err(),
            IkChainError::InvalidWeight { index: 1 }
        );
        let mut nan_weight = good();
        nan_weight[1].weight = f32::NAN;
        assert_eq!(
            IkChain::new(nan_weight, solver).unwrap_err(),
            IkChainError::NonFinite
        );
    }

    #[test]
    fn chain_validation_rejects_bad_limits() {
        let good = || {
            vec![
                IkChainJoint::from_length(1.0).expect("joint"),
                IkChainJoint::from_length(1.0).expect("joint"),
            ]
        };
        let solver = IkSolverConfig::default();
        let mut bad_limit = good();
        bad_limit[1].limits = IkJointLimit {
            enabled: true,
            min_angle: 0.5,
            max_angle: 0.2,
            ..IkJointLimit::default()
        };
        assert_eq!(
            IkChain::new(bad_limit, solver).unwrap_err(),
            IkChainError::InvalidLimit { index: 1 }
        );
        let mut angle_range = good();
        angle_range[0].limits = IkJointLimit {
            enabled: true,
            max_angle: PI + 0.1,
            ..IkJointLimit::default()
        };
        assert_eq!(
            IkChain::new(angle_range, solver).unwrap_err(),
            IkChainError::InvalidLimit { index: 0 }
        );
        let mut twist_order = good();
        twist_order[0].limits = IkJointLimit {
            enabled: true,
            min_twist: 0.5,
            max_twist: -0.5,
            ..IkJointLimit::default()
        };
        assert_eq!(
            IkChain::new(twist_order, solver).unwrap_err(),
            IkChainError::InvalidLimit { index: 0 }
        );
        let mut twist_range = good();
        twist_range[0].limits = IkJointLimit {
            enabled: true,
            max_twist: PI + 0.5,
            ..IkJointLimit::default()
        };
        assert_eq!(
            IkChain::new(twist_range, solver).unwrap_err(),
            IkChainError::InvalidLimit { index: 0 }
        );
        let mut softness = good();
        softness[0].limits = IkJointLimit {
            softness: -0.1,
            ..IkJointLimit::default()
        };
        assert_eq!(
            IkChain::new(softness, solver).unwrap_err(),
            IkChainError::InvalidLimit { index: 0 }
        );
        let mut nan_limit = good();
        nan_limit[0].limits = IkJointLimit {
            enabled: true,
            max_angle: f32::NAN,
            ..IkJointLimit::default()
        };
        assert_eq!(
            IkChain::new(nan_limit, solver).unwrap_err(),
            IkChainError::NonFinite
        );
    }

    #[test]
    fn solver_config_validation_rejects_bad_settings() {
        let good = || {
            vec![
                IkChainJoint::from_length(1.0).expect("joint"),
                IkChainJoint::from_length(1.0).expect("joint"),
            ]
        };
        let defaults = IkSolverConfig::default();
        assert_eq!(
            IkChain::new(
                good(),
                IkSolverConfig {
                    max_iterations: 0,
                    ..defaults
                }
            )
            .unwrap_err(),
            IkChainError::InvalidIterations
        );
        assert_eq!(
            IkChain::new(
                good(),
                IkSolverConfig {
                    max_iterations: MAX_IK_ITERATIONS + 1,
                    ..defaults
                }
            )
            .unwrap_err(),
            IkChainError::InvalidIterations
        );
        assert_eq!(
            IkChain::new(
                good(),
                IkSolverConfig {
                    tolerance: 0.0,
                    ..defaults
                }
            )
            .unwrap_err(),
            IkChainError::InvalidTolerance
        );
        assert_eq!(
            IkChain::new(
                good(),
                IkSolverConfig {
                    tolerance: -1.0,
                    ..defaults
                }
            )
            .unwrap_err(),
            IkChainError::InvalidTolerance
        );
        assert_eq!(
            IkChain::new(
                good(),
                IkSolverConfig {
                    tolerance: f32::NAN,
                    ..defaults
                }
            )
            .unwrap_err(),
            IkChainError::NonFinite
        );
    }

    #[test]
    fn solve_validation_rejects_bad_inputs() {
        let chain = chain_of(&[1.0, 1.0], config(IkSolverKind::Fabrik, 64, TOL));
        let base = || make_input([0.0; 3], [1.5, 0.0, 0.0], None, &dirs_x(2));
        let mut count = base();
        count.initial_directions.pop();
        assert_eq!(
            chain.solve(&count).unwrap_err(),
            IkChainError::DirectionCountMismatch {
                expected: 2,
                actual: 1
            }
        );
        let mut zero_dir = base();
        zero_dir.initial_directions[0] = [0.0; 3];
        assert_eq!(
            chain.solve(&zero_dir).unwrap_err(),
            IkChainError::DegenerateDirection { index: 0 }
        );
        let mut nan_dir = base();
        nan_dir.initial_directions[1] = [f32::NAN, 0.0, 0.0];
        assert_eq!(chain.solve(&nan_dir).unwrap_err(), IkChainError::NonFinite);
        let mut inf_root = base();
        inf_root.root = [f32::INFINITY, 0.0, 0.0];
        assert_eq!(chain.solve(&inf_root).unwrap_err(), IkChainError::NonFinite);
        let mut nan_target = base();
        nan_target.target = [0.0, f32::NAN, 0.0];
        assert_eq!(
            chain.solve(&nan_target).unwrap_err(),
            IkChainError::NonFinite
        );
        let mut zero_base = base();
        zero_base.base_direction = Some([0.0; 3]);
        assert_eq!(
            chain.solve(&zero_base).unwrap_err(),
            IkChainError::DegenerateDirection { index: 0 }
        );
        let mut nan_base = base();
        nan_base.base_direction = Some([f32::NAN, 0.0, 1.0]);
        assert_eq!(chain.solve(&nan_base).unwrap_err(), IkChainError::NonFinite);
    }

    #[test]
    fn overflow_is_reported() {
        let joints = vec![
            IkChainJoint::from_length(f32::MAX).expect("joint"),
            IkChainJoint::from_length(f32::MAX).expect("joint"),
        ];
        let chain = IkChain::new(joints, config(IkSolverKind::Fabrik, 1, TOL)).expect("chain");
        let input = make_input([0.0; 3], [f32::MAX, 0.0, 0.0], None, &dirs_x(2));
        assert_eq!(chain.solve(&input).unwrap_err(), IkChainError::Overflow);
    }

    #[test]
    fn errors_display_and_source_chain() {
        let simple = [
            IkChainError::NonFinite,
            IkChainError::TooFewJoints { count: 1 },
            IkChainError::TooManyJoints {
                count: MAX_IK_CHAIN_JOINTS + 1,
            },
            IkChainError::ZeroLengthBone { index: 2 },
            IkChainError::DegenerateDirection { index: 1 },
            IkChainError::DegenerateTarget,
            IkChainError::DegeneratePole,
            IkChainError::DegenerateGeometry,
            IkChainError::InvalidJoint { joint: 4 },
            IkChainError::InvalidHierarchy { joint: 2 },
            IkChainError::IncompatibleOffset { joint: 2 },
            IkChainError::PoseLengthMismatch,
            IkChainError::JointCountMismatch {
                expected: 3,
                actual: 2,
            },
            IkChainError::DirectionCountMismatch {
                expected: 2,
                actual: 1,
            },
            IkChainError::InvalidLimit { index: 0 },
            IkChainError::InvalidWeight { index: 1 },
            IkChainError::InvalidBlendWeight,
            IkChainError::InvalidIterations,
            IkChainError::InvalidTolerance,
            IkChainError::Overflow,
            IkChainError::InvalidJson("bad".into()),
            IkChainError::UnsupportedSchema(2),
        ];
        for error in &simple {
            assert!(!error.to_string().is_empty());
            assert!(std::error::Error::source(error).is_none());
        }
        assert!(std::error::Error::source(&IkChainError::Json(json::JsonError::Type)).is_some());
        assert!(std::error::Error::source(&IkChainError::Ga(GaError::NonFinite)).is_some());
        assert!(
            std::error::Error::source(&IkChainError::Skeleton(SkeletonError::LengthMismatch))
                .is_some()
        );
    }

    fn valid_chain_value() -> (IkChain, json::Value) {
        let chain = chain_of(&[1.0, 1.0], config(IkSolverKind::Fabrik, 32, TOL));
        let value = chain.to_json_value().expect("value");
        (chain, value)
    }

    fn object_entries_mut(value: &mut json::Value) -> &mut Vec<(String, json::Value)> {
        let json::Value::Object(entries) = value else {
            panic!("expected object");
        };
        entries
    }

    fn first_joint_entries_mut(value: &mut json::Value) -> &mut Vec<(String, json::Value)> {
        let entries = object_entries_mut(value);
        let (_, joints) = entries
            .iter_mut()
            .find(|(key, _)| key == "joints")
            .expect("joints");
        let json::Value::Array(items) = joints else {
            panic!("expected joints array");
        };
        let first = items.first_mut().expect("first joint");
        object_entries_mut(first)
    }

    fn solver_entries_mut(value: &mut json::Value) -> &mut Vec<(String, json::Value)> {
        let entries = object_entries_mut(value);
        let (_, solver) = entries
            .iter_mut()
            .find(|(key, _)| key == "solver")
            .expect("solver");
        object_entries_mut(solver)
    }

    fn limits_entries_mut(value: &mut json::Value) -> &mut Vec<(String, json::Value)> {
        let entries = first_joint_entries_mut(value);
        let (_, limits) = entries
            .iter_mut()
            .find(|(key, _)| key == "limits")
            .expect("limits");
        object_entries_mut(limits)
    }

    fn set_entry(entries: &mut [(String, json::Value)], key: &str, value: json::Value) {
        let (_, slot) = entries
            .iter_mut()
            .find(|(name, _)| name == key)
            .expect("entry");
        *slot = value;
    }

    #[test]
    fn json_round_trip_preserves_chain() {
        let mut joints = vec![
            IkChainJoint {
                offset: [1.0, 0.25, 0.0],
                limits: IkJointLimit {
                    enabled: true,
                    min_angle: 0.1,
                    max_angle: 2.5,
                    min_twist: -0.5,
                    max_twist: 0.75,
                    softness: 0.2,
                },
                weight: 0.8,
            },
            IkChainJoint::from_length(1.5).expect("joint"),
            IkChainJoint::from_offset([0.0, 0.0, 2.0]).expect("joint"),
        ];
        joints[1].limits = IkJointLimit {
            enabled: true,
            min_angle: 0.0,
            max_angle: PI,
            min_twist: -0.1,
            max_twist: 0.1,
            softness: 0.0,
        };
        joints[1].weight = 0.5;
        let chain = IkChain::new(
            joints,
            IkSolverConfig {
                kind: IkSolverKind::Ccd,
                max_iterations: 77,
                tolerance: 0.0025,
            },
        )
        .expect("chain");
        let value = chain.to_json_value().expect("value");
        assert_eq!(value.get("schema").and_then(json::Value::as_u64), Some(1));
        assert_eq!(
            IkChain::from_json_value(&value).expect("value roundtrip"),
            chain
        );
        let text = chain.to_json().expect("text");
        assert_eq!(IkChain::from_json(&text).expect("text roundtrip"), chain);
        let parsed = json::parse(&text).expect("strict parse");
        assert_eq!(parsed, value);
    }

    #[test]
    fn json_rejects_broken_structure_and_schema() {
        let (_chain, value) = valid_chain_value();
        assert!(matches!(
            IkChain::from_json("{"),
            Err(IkChainError::Json(_))
        ));
        assert_eq!(
            IkChain::from_json("{\"schema\":1,\"schema\":1}").unwrap_err(),
            IkChainError::Json(json::JsonError::DuplicateKey)
        );
        let mut schema = value.clone();
        set_entry(
            object_entries_mut(&mut schema),
            "schema",
            json::Value::Number(2.0),
        );
        assert_eq!(
            IkChain::from_json_value(&schema).unwrap_err(),
            IkChainError::UnsupportedSchema(2)
        );
        let mut string_schema = value.clone();
        set_entry(
            object_entries_mut(&mut string_schema),
            "schema",
            json::Value::string("1"),
        );
        assert!(matches!(
            IkChain::from_json_value(&string_schema),
            Err(IkChainError::InvalidJson(_))
        ));
        assert!(matches!(
            IkChain::from_json_value(&json::Value::Array(vec![])),
            Err(IkChainError::InvalidJson(_))
        ));
        let mut wrong_type = value.clone();
        set_entry(
            object_entries_mut(&mut wrong_type),
            "joints",
            json::Value::Number(1.0),
        );
        assert!(matches!(
            IkChain::from_json_value(&wrong_type),
            Err(IkChainError::InvalidJson(_))
        ));
        let mut empty_joints = value.clone();
        set_entry(
            object_entries_mut(&mut empty_joints),
            "joints",
            json::Value::Array(vec![]),
        );
        assert_eq!(
            IkChain::from_json_value(&empty_joints).unwrap_err(),
            IkChainError::TooFewJoints { count: 0 }
        );
    }

    #[test]
    fn json_rejects_unknown_missing_and_bad_solver_fields() {
        let (_chain, value) = valid_chain_value();
        let mut missing = value.clone();
        object_entries_mut(&mut missing).retain(|(key, _)| key != "solver");
        assert!(matches!(
            IkChain::from_json_value(&missing),
            Err(IkChainError::InvalidJson(_))
        ));
        let mut unknown_top = value.clone();
        object_entries_mut(&mut unknown_top).push(("extra".into(), json::Value::Number(0.0)));
        assert!(matches!(
            IkChain::from_json_value(&unknown_top),
            Err(IkChainError::InvalidJson(_))
        ));
        let mut unknown_solver = value.clone();
        solver_entries_mut(&mut unknown_solver).push(("extra".into(), json::Value::Number(0.0)));
        assert!(matches!(
            IkChain::from_json_value(&unknown_solver),
            Err(IkChainError::InvalidJson(_))
        ));
        let mut unknown_joint = value.clone();
        first_joint_entries_mut(&mut unknown_joint)
            .push(("extra".into(), json::Value::Number(0.0)));
        assert!(matches!(
            IkChain::from_json_value(&unknown_joint),
            Err(IkChainError::InvalidJson(_))
        ));
        let mut unknown_limit = value.clone();
        limits_entries_mut(&mut unknown_limit).push(("extra".into(), json::Value::Number(0.0)));
        assert!(matches!(
            IkChain::from_json_value(&unknown_limit),
            Err(IkChainError::InvalidJson(_))
        ));
        let mut missing_solver = value.clone();
        solver_entries_mut(&mut missing_solver).retain(|(key, _)| key != "kind");
        assert!(matches!(
            IkChain::from_json_value(&missing_solver),
            Err(IkChainError::InvalidJson(_))
        ));
        let mut fractional = value.clone();
        set_entry(
            solver_entries_mut(&mut fractional),
            "max_iterations",
            json::Value::Number(1.5),
        );
        assert!(matches!(
            IkChain::from_json_value(&fractional),
            Err(IkChainError::InvalidJson(_))
        ));
        let mut unknown_kind = value.clone();
        set_entry(
            solver_entries_mut(&mut unknown_kind),
            "kind",
            json::Value::string("other"),
        );
        assert!(matches!(
            IkChain::from_json_value(&unknown_kind),
            Err(IkChainError::InvalidJson(_))
        ));
    }

    fn set_joint_offset(value: &mut json::Value, offset: [f64; 3]) {
        set_entry(
            first_joint_entries_mut(value),
            "offset",
            json::Value::Array(offset.iter().map(|v| json::Value::Number(*v)).collect()),
        );
    }

    #[test]
    fn json_rejects_invalid_numbers_and_weights() {
        let (_chain, value) = valid_chain_value();
        let mut nan_offset = value.clone();
        set_joint_offset(&mut nan_offset, [f64::NAN, 0.0, 0.0]);
        assert_eq!(
            IkChain::from_json_value(&nan_offset).unwrap_err(),
            IkChainError::NonFinite
        );
        let mut inf_offset = value.clone();
        set_joint_offset(&mut inf_offset, [f64::INFINITY, 0.0, 0.0]);
        assert_eq!(
            IkChain::from_json_value(&inf_offset).unwrap_err(),
            IkChainError::NonFinite
        );
        let mut zero_offset = value.clone();
        set_joint_offset(&mut zero_offset, [0.0, 0.0, 0.0]);
        assert_eq!(
            IkChain::from_json_value(&zero_offset).unwrap_err(),
            IkChainError::ZeroLengthBone { index: 0 }
        );
        let mut huge_offset = value.clone();
        set_joint_offset(&mut huge_offset, [1.0e39, 0.0, 0.0]);
        assert_eq!(
            IkChain::from_json_value(&huge_offset).unwrap_err(),
            IkChainError::Overflow
        );
        let mut heavy = value.clone();
        set_entry(
            first_joint_entries_mut(&mut heavy),
            "weight",
            json::Value::Number(1.5),
        );
        assert_eq!(
            IkChain::from_json_value(&heavy).unwrap_err(),
            IkChainError::InvalidWeight { index: 0 }
        );
        let mut nan_weight = value.clone();
        set_entry(
            first_joint_entries_mut(&mut nan_weight),
            "weight",
            json::Value::Number(f64::NAN),
        );
        assert_eq!(
            IkChain::from_json_value(&nan_weight).unwrap_err(),
            IkChainError::NonFinite
        );
    }

    #[test]
    fn json_rejects_invalid_limits_and_solver_settings() {
        let (_chain, value) = valid_chain_value();
        let mut angle = value.clone();
        set_entry(
            limits_entries_mut(&mut angle),
            "enabled",
            json::Value::Bool(true),
        );
        set_entry(
            limits_entries_mut(&mut angle),
            "max_angle",
            json::Value::Number(4.0),
        );
        assert_eq!(
            IkChain::from_json_value(&angle).unwrap_err(),
            IkChainError::InvalidLimit { index: 0 }
        );
        let mut inverted = value.clone();
        set_entry(
            limits_entries_mut(&mut inverted),
            "enabled",
            json::Value::Bool(true),
        );
        set_entry(
            limits_entries_mut(&mut inverted),
            "min_angle",
            json::Value::Number(2.0),
        );
        set_entry(
            limits_entries_mut(&mut inverted),
            "max_angle",
            json::Value::Number(1.0),
        );
        assert_eq!(
            IkChain::from_json_value(&inverted).unwrap_err(),
            IkChainError::InvalidLimit { index: 0 }
        );
        let mut softness = value.clone();
        set_entry(
            limits_entries_mut(&mut softness),
            "softness",
            json::Value::Number(-1.0),
        );
        assert_eq!(
            IkChain::from_json_value(&softness).unwrap_err(),
            IkChainError::InvalidLimit { index: 0 }
        );
        let mut nan_limit = value.clone();
        set_entry(
            limits_entries_mut(&mut nan_limit),
            "min_twist",
            json::Value::Number(f64::NAN),
        );
        assert_eq!(
            IkChain::from_json_value(&nan_limit).unwrap_err(),
            IkChainError::NonFinite
        );
        let mut iterations = value.clone();
        set_entry(
            solver_entries_mut(&mut iterations),
            "max_iterations",
            json::Value::Number(0.0),
        );
        assert_eq!(
            IkChain::from_json_value(&iterations).unwrap_err(),
            IkChainError::InvalidIterations
        );
        let mut tolerance = value.clone();
        set_entry(
            solver_entries_mut(&mut tolerance),
            "tolerance",
            json::Value::Number(0.0),
        );
        assert_eq!(
            IkChain::from_json_value(&tolerance).unwrap_err(),
            IkChainError::InvalidTolerance
        );
        let mut nan_tolerance = value.clone();
        set_entry(
            solver_entries_mut(&mut nan_tolerance),
            "tolerance",
            json::Value::Number(f64::NAN),
        );
        assert_eq!(
            IkChain::from_json_value(&nan_tolerance).unwrap_err(),
            IkChainError::NonFinite
        );
    }

    // ---------------------------------------------------------------------------
    // Two-bone analytic solver tests
    // ---------------------------------------------------------------------------

    #[test]
    fn two_bone_analytic_solves_known_triangles_2d() {
        for (lengths, target) in [
            (vec![1.0, 1.0], [1.5, 0.0, 0.0]),
            (vec![1.0, 1.0], [2.0, 0.0, 0.0]),
            (vec![1.5, 1.5], [2.0, 1.0, 0.0]),
        ] {
            let chain = chain_of(&lengths, config(IkSolverKind::TwoBoneAnalytic, 1, 1.0e-2));
            let input = make_input(
                [0.0; 3],
                target,
                Some([0.0, 1.0, 0.0]),
                &dirs_x(lengths.len()),
            );
            let solution = chain.solve(&input).expect("solve");
            assert!(solution.converged, "error {}", solution.error);
            assert_vec_close(solution.achieved, target, 1.0e-2);
            assert_lengths(&solution, &lengths);
        }
    }

    #[test]
    fn two_bone_analytic_preserves_bone_lengths() {
        let chain = chain_of(
            &[1.0, 1.0, 1.0],
            config(IkSolverKind::TwoBoneAnalytic, 1, 1.0e-2),
        );
        let input = make_input([0.0; 3], [2.0, 1.0, 0.0], Some([0.0, 0.0, 1.0]), &dirs_x(3));
        let solution = chain.solve(&input).expect("solve");
        assert!(solution.converged);
        assert_lengths(&solution, &[1.0, 1.0, 1.0]);
    }

    #[test]
    fn two_bone_analytic_pole_selects_bend_side() {
        let chain = chain_of(
            &[1.0, 1.0],
            config(IkSolverKind::TwoBoneAnalytic, 1, 1.0e-2),
        );
        let positive = chain
            .solve(&make_input(
                [0.0; 3],
                [1.5, 0.0, 0.0],
                Some([0.0, 1.0, 0.0]),
                &dirs_x(2),
            ))
            .expect("positive pole");
        let negative = chain
            .solve(&make_input(
                [0.0; 3],
                [1.5, 0.0, 0.0],
                Some([0.0, -1.0, 0.0]),
                &dirs_x(2),
            ))
            .expect("negative pole");
        assert!(positive.joint_positions[1][1] > 0.1);
        assert!(negative.joint_positions[1][1] < -0.1);
        assert!(positive.converged && negative.converged);
    }

    #[test]
    fn two_bone_analytic_unreachable_target_straightens_chain() {
        let chain = chain_of(&[1.0, 1.0], config(IkSolverKind::TwoBoneAnalytic, 1, TOL));
        let input = make_input([0.0; 3], [10.0, 0.0, 0.0], None, &dirs_x(2));
        let solution = chain.solve(&input).expect("solve");
        assert!(!solution.converged);
        assert_eq!(solution.iterations, 1);
        assert_lengths(&solution, &[1.0, 1.0]);
        for direction in &solution.bone_directions {
            assert_vec_close(*direction, [1.0, 0.0, 0.0], 1.0e-4);
        }
    }

    #[test]
    fn two_bone_analytic_degenerate_cases_are_rejected() {
        let chain = chain_of(&[1.0, 1.0], config(IkSolverKind::TwoBoneAnalytic, 1, TOL));
        let collinear = make_input([0.0; 3], [1.5, 0.0, 0.0], Some([3.0, 0.0, 0.0]), &dirs_x(2));
        assert_eq!(
            chain.solve(&collinear).unwrap_err(),
            IkChainError::DegeneratePole
        );
        let nan_pole = make_input(
            [0.0; 3],
            [1.5, 0.0, 0.0],
            Some([0.0, f32::NAN, 0.0]),
            &dirs_x(2),
        );
        assert_eq!(chain.solve(&nan_pole).unwrap_err(), IkChainError::NonFinite);
    }

    #[test]
    fn two_bone_analytic_applies_joint_limits() {
        let mut joints = vec![
            IkChainJoint::from_length(1.0).expect("joint"),
            IkChainJoint::from_length(1.0).expect("joint"),
        ];
        joints[1].limits = IkJointLimit {
            enabled: true,
            max_angle: 0.5,
            ..IkJointLimit::default()
        };
        let chain =
            IkChain::new(joints, config(IkSolverKind::TwoBoneAnalytic, 1, TOL)).expect("chain");
        let input = make_input([0.0; 3], [1.5, 0.0, 0.0], Some([0.0, 1.0, 0.0]), &dirs_x(2));
        let solution = chain.solve(&input).expect("solve");
        assert!(solution.limited);
        assert!(!solution.converged);
        let dot = solution.bone_directions[0][0] * solution.bone_directions[1][0]
            + solution.bone_directions[0][1] * solution.bone_directions[1][1]
            + solution.bone_directions[0][2] * solution.bone_directions[1][2];
        let bend = dot.clamp(-1.0, 1.0).acos();
        assert!(bend <= 0.5 + 1.0e-3, "bend {bend}");
        assert_lengths(&solution, &[1.0, 1.0]);
    }

    #[test]
    fn two_bone_analytic_is_deterministic() {
        let chain = chain_of(&[0.8, 0.7], config(IkSolverKind::TwoBoneAnalytic, 1, TOL));
        let input = make_input([0.0; 3], [1.4, 0.9, 0.0], Some([0.0, 0.0, 1.0]), &dirs_x(2));
        let first = chain.solve(&input).expect("first");
        let second = chain.solve(&input).expect("second");
        assert_eq!(first.iterations, second.iterations);
        assert_eq!(first.error.to_bits(), second.error.to_bits());
        assert_eq!(first.achieved, second.achieved);
        for (a, b) in first
            .joint_positions
            .iter()
            .zip(second.joint_positions.iter())
        {
            for axis in 0..3 {
                assert_eq!(a[axis].to_bits(), b[axis].to_bits());
            }
        }
    }

    #[test]
    fn two_bone_analytic_works_with_different_lengths() {
        for (lengths, target) in [
            (vec![0.5, 0.5], [0.8, 0.0, 0.0]),
            (vec![2.0, 1.5], [3.0, 1.0, 0.0]),
            (vec![1.0, 1.0, 1.0], [2.0, 1.0, 1.0]),
        ] {
            let chain = chain_of(&lengths, config(IkSolverKind::TwoBoneAnalytic, 1, 1.0e-2));
            let input = make_input(
                [0.0; 3],
                target,
                Some([0.0, 0.0, 1.0]),
                &dirs_x(lengths.len()),
            );
            let solution = chain.solve(&input).expect("solve");
            assert!(solution.converged);
            assert_lengths(&solution, &lengths);
        }
    }

    // ---------------------------------------------------------------------------
    // Look-at/aim clamp tests
    // ---------------------------------------------------------------------------

    #[test]
    fn aim_config_validates_target_and_angle() {
        assert_eq!(
            AimConfig::new([0.0, 0.0, 0.0], 1.0).unwrap_err(),
            IkChainError::DegenerateDirection { index: 0 }
        );
        assert_eq!(
            AimConfig::new([1.0, 0.0, 0.0], -0.1).unwrap_err(),
            IkChainError::InvalidLimit { index: 0 }
        );
        assert_eq!(
            AimConfig::new([1.0, 0.0, 0.0], PI + 0.1).unwrap_err(),
            IkChainError::InvalidLimit { index: 0 }
        );
    }

    #[test]
    fn aim_config_no_roll_preserves_roll() {
        let config = AimConfig::new([1.0, 0.0, 0.0], 1.0).unwrap();
        assert!(config.no_roll);
    }

    // ---------------------------------------------------------------------------
    // Soft IK tests
    // ---------------------------------------------------------------------------

    #[test]
    fn soft_params_validate() {
        assert_eq!(IkSoftParams::default().validate(), Ok(()));
        let params = IkSoftParams {
            softness: -0.1,
            ..IkSoftParams::default()
        };
        assert_eq!(
            params.validate().unwrap_err(),
            IkChainError::InvalidLimit { index: 0 }
        );
        let params = IkSoftParams {
            softness: 1.5,
            ..IkSoftParams::default()
        };
        assert_eq!(
            params.validate().unwrap_err(),
            IkChainError::InvalidLimit { index: 0 }
        );
        let params = IkSoftParams {
            softness: 0.5,
            inertia: -0.1,
        };
        assert_eq!(
            params.validate().unwrap_err(),
            IkChainError::InvalidLimit { index: 1 }
        );
    }

    // ---------------------------------------------------------------------------
    // Blend tests
    // ---------------------------------------------------------------------------

    #[test]
    fn blend_config_validates_weight_and_mask() {
        assert_eq!(
            BlendConfig::new(1.5, vec![true, true]).unwrap_err(),
            IkChainError::InvalidBlendWeight
        );
        BlendConfig::new(0.5, vec![true, true]).expect("valid config");
        BlendConfig::new(0.0, vec![true, true]).expect("valid config");
    }

    #[test]
    fn blend_config_zero_weight_is_identity() {
        let config = BlendConfig::new(0.0, vec![true, true]).unwrap();
        assert_eq!(config.weight, 0.0);
        assert!(config.mask[0]);
        assert!(config.mask[1]);
    }

    #[test]
    fn blend_config_full_weight_applies_ik() {
        let config = BlendConfig::new(1.0, vec![true, true]).unwrap();
        assert_eq!(config.weight, 1.0);
        assert!(config.mask[0]);
        assert!(config.mask[1]);
    }

    // ---------------------------------------------------------------------------
    // JSON compatibility tests for new solver kind
    // ---------------------------------------------------------------------------

    #[test]
    fn json_round_trip_two_bone_analytic_solver() {
        let chain = chain_of(&[1.0, 1.0], config(IkSolverKind::TwoBoneAnalytic, 1, TOL));
        let value = chain.to_json_value().expect("value");
        let parsed = IkChain::from_json_value(&value).expect("parse");
        assert_eq!(parsed, chain);
        let text = chain.to_json().expect("text");
        let parsed_from_text = IkChain::from_json(&text).expect("text parse");
        assert_eq!(parsed_from_text, chain);
    }

    #[test]
    fn json_parse_unknown_solver_kind_is_rejected() {
        let text = r#"{"schema":1,"solver":{"kind":"unknown","max_iterations":32,"tolerance":0.001},"joints":[]}"#;
        assert_eq!(
            IkChain::from_json(text).unwrap_err(),
            IkChainError::InvalidJson("unknown solver kind 'unknown'".into())
        );
    }

    #[test]
    fn json_parse_two_bone_analytic_solver_kind() {
        let text = r#"{"schema":1,"solver":{"kind":"two_bone_analytic","max_iterations":1,"tolerance":0.001},"joints":[{"offset":[1.0,0.0,0.0],"weight":1.0,"limits":{"enabled":false,"min_angle":0.0,"max_angle":3.141592653589793,"min_twist":-3.141592653589793,"max_twist":3.141592653589793,"softness":0.0}},{"offset":[1.0,0.0,0.0],"weight":1.0,"limits":{"enabled":false,"min_angle":0.0,"max_angle":3.141592653589793,"min_twist":-3.141592653589793,"max_twist":3.141592653589793,"softness":0.0}}]}"#;
        let chain = IkChain::from_json(text).expect("parse");
        assert_eq!(chain.solver.kind, IkSolverKind::TwoBoneAnalytic);
    }
}
