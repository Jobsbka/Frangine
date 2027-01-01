//! Deterministic two-bone analytic inverse kinematics on `PGA3D` motors.
//!
//! This module solves a planar two-bone chain (upper/lower) in 3D using
//! Euclidean point arithmetic for the geometric construction and
//! [`crate::ga::Motor`] for rigid pose outputs. It does not introduce a
//! quaternion/matrix math path for the solved rigid transforms.
//!
//! # Model
//!
//! The chain is `root -> mid -> end` with fixed bone lengths `upper_length`
//! (`L1 = |root-mid|`) and `lower_length` (`L2 = |mid-end|`). The solver
//! computes the mid and end positions that place `end` as close as possible to
//! `target` while respecting reach/angle limits, then emits world motors whose
//! local +X axis is the bone direction and whose translation is the joint
//! origin.
//!
//! # Pole vector
//!
//! `pole` selects the bend plane/direction. The pole is projected onto the
//! plane orthogonal to the root->target direction through the root. A
//! degenerate pole (non-finite, coincident with root, or collinear with the
//! solve direction after projection) returns [`IkError::DegeneratePole`].
//!
//! # Limits and soft IK
//!
//! Reach distance `d = |target-root|` is limited to the feasible interval
//! `[min_reach, max_reach]` where `min_reach = |L1-L2|` and
//! `max_reach = L1+L2`. Bend angle is limited to
//! `[min_bend_angle, max_bend_angle]`.
//!
//! When a softness is zero the corresponding limit is a hard clamp. When a
//! softness is positive, values beyond the hard boundary are compressed with an
//! exponential falloff:
//!
//! ```text
//! soft_clamp(x, limit, softness) = limit + softness * (1 - exp(-overshoot / softness))
//! ```
//!
//! This keeps the result deterministic and finite, never overshoots past the
//! asymptotic limit (`limit + softness` directionally), and approaches the hard
//! boundary smoothly (`C1` at the boundary).
//!
//! # Errors and validation
//!
//! All public inputs are validated before solving: non-finite values return
//! [`IkError::NonFinite`], non-positive/invalid bone lengths return
//! [`IkError::InvalidLength`] or [`IkError::ZeroLengthBone`], invalid limits
//! return [`IkError::InvalidLimit`], invalid softness returns
//! [`IkError::InvalidSoftness`], and degenerate geometric configuration returns
//! [`IkError::DegeneratePole`] / [`IkError::DegenerateTarget`]. No partial
//! mutation is possible because the solver is a pure function.

use crate::ga::{GaError, Motor};
use crate::skeleton::{Pose, SkeletonAsset, SkeletonError};
use std::fmt;

/// Small epsilon for geometric degeneracy checks.
const IK_EPSILON: f32 = 1e-6;

/// Maximum bend angle (straight line).
const MAX_BEND_ANGLE: f32 = core::f32::consts::PI;

/// Typed errors returned by two-bone IK operations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IkError {
    /// An input value is NaN, infinite, or produced a non-finite result.
    NonFinite,
    /// A bone length is zero (or below the degeneracy epsilon).
    ZeroLengthBone {
        /// Human-readable bone name (`"upper"` or `"lower"`).
        bone: &'static str,
    },
    /// A bone length is negative or otherwise invalid.
    InvalidLength {
        /// Human-readable bone name (`"upper"` or `"lower"`).
        bone: &'static str,
    },
    /// Reach/angle limits are invalid (non-finite, out of range, or min > max).
    InvalidLimit,
    /// Softness parameter is negative or non-finite.
    InvalidSoftness,
    /// The pole vector is degenerate or collinear with the solve direction.
    DegeneratePole,
    /// The target direction is degenerate (root coincident with target in a way
    /// that prevents a stable solve direction).
    DegenerateTarget,
    /// A GA motor operation failed.
    Motor(GaError),
    /// A joint index is invalid for the supplied skeleton/pose.
    InvalidJoint {
        /// Zero-based joint index.
        joint: usize,
    },
    /// A joint configuration is degenerate (for example a non-consecutive chain).
    DegenerateJoint,
    /// A blend weight is outside `[0, 1]` or non-finite.
    InvalidWeight,
    /// A vector axis is zero or non-finite.
    InvalidAxis,
    /// A skeleton/pose operation failed.
    Skeleton(SkeletonError),
}

impl fmt::Display for IkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite => f.write_str("non-finite IK input"),
            Self::ZeroLengthBone { bone } => write!(f, "{bone} bone length is zero or degenerate"),
            Self::InvalidLength { bone } => write!(f, "{bone} bone length is invalid"),
            Self::InvalidLimit => f.write_str("IK limits are invalid"),
            Self::InvalidSoftness => f.write_str("IK softness must be finite and non-negative"),
            Self::DegeneratePole => f.write_str("IK pole vector is degenerate"),
            Self::DegenerateTarget => f.write_str("IK target direction is degenerate"),
            Self::Motor(err) => write!(f, "IK motor error: {err}"),
            Self::InvalidJoint { joint } => write!(f, "IK joint index {joint} is invalid"),
            Self::DegenerateJoint => f.write_str("IK joint configuration is degenerate"),
            Self::InvalidWeight => f.write_str("IK blend weight must be finite and within [0, 1]"),
            Self::InvalidAxis => f.write_str("IK axis is zero or non-finite"),
            Self::Skeleton(err) => write!(f, "IK skeleton error: {err}"),
        }
    }
}

impl std::error::Error for IkError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Motor(err) => Some(err),
            Self::Skeleton(err) => Some(err),
            _ => None,
        }
    }
}

impl From<GaError> for IkError {
    fn from(value: GaError) -> Self {
        Self::Motor(value)
    }
}

impl From<SkeletonError> for IkError {
    fn from(value: SkeletonError) -> Self {
        Self::Skeleton(value)
    }
}

/// Reach/angle limits and soft-IK falloff settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoBoneIkLimits {
    /// Minimum interior bend angle at the mid joint, radians in `[0, PI]`.
    /// `0` means fully folded, `PI` means fully straight.
    pub min_bend_angle: f32,
    /// Maximum interior bend angle at the mid joint, radians in `[0, PI]`.
    pub max_bend_angle: f32,
    /// Reach soft-clamp softness in the same length units as the input.
    /// `0.0` applies a hard clamp at the feasible reach interval.
    pub reach_softness: f32,
    /// Bend-angle soft-clamp softness in radians.
    /// `0.0` applies a hard clamp at the bend-angle interval.
    pub angle_softness: f32,
}

impl Default for TwoBoneIkLimits {
    fn default() -> Self {
        Self {
            min_bend_angle: 0.0,
            max_bend_angle: MAX_BEND_ANGLE,
            reach_softness: 0.0,
            angle_softness: 0.0,
        }
    }
}

impl TwoBoneIkLimits {
    /// Validate limit values.
    pub fn validate(&self) -> Result<(), IkError> {
        if !self.min_bend_angle.is_finite()
            || !self.max_bend_angle.is_finite()
            || !self.reach_softness.is_finite()
            || !self.angle_softness.is_finite()
        {
            return Err(IkError::NonFinite);
        }
        if self.reach_softness < 0.0 || self.angle_softness < 0.0 {
            return Err(IkError::InvalidSoftness);
        }
        if !(0.0..=MAX_BEND_ANGLE).contains(&self.min_bend_angle)
            || !(0.0..=MAX_BEND_ANGLE).contains(&self.max_bend_angle)
            || self.min_bend_angle > self.max_bend_angle
        {
            return Err(IkError::InvalidLimit);
        }
        Ok(())
    }
}

/// Input for a deterministic two-bone analytic IK solve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoBoneIkInput {
    /// World-space root joint position.
    pub root: [f32; 3],
    /// World-space target position.
    pub target: [f32; 3],
    /// World-space pole position/direction hint.
    pub pole: [f32; 3],
    /// Upper bone length (`root -> mid`), must be > `IK_EPSILON`.
    pub upper_length: f32,
    /// Lower bone length (`mid -> end`), must be > `IK_EPSILON`.
    pub lower_length: f32,
    /// Reach/angle limits and soft-IK settings.
    pub limits: TwoBoneIkLimits,
}

/// Solved two-bone chain.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoBoneIkSolution {
    /// Root joint position (echoed from input).
    pub root: [f32; 3],
    /// Solved mid joint world position.
    pub mid: [f32; 3],
    /// Solved end-effector world position.
    pub end: [f32; 3],
    /// World motor for the upper bone: translation at `root`, rotation mapping
    /// local +X to the solved `root -> mid` direction.
    pub upper_motor: Motor,
    /// World motor for the lower bone: translation at `mid`, rotation mapping
    /// local +X to the solved `mid -> end` direction.
    pub lower_motor: Motor,
    /// Interior bend angle at the mid joint in radians (`0` folded, `PI` straight).
    pub bend_angle: f32,
    /// Root angle between `root->target` direction and `root->mid`, radians.
    pub root_angle: f32,
    /// Effective distance from root used after reach limiting.
    pub effective_distance: f32,
    /// True when reach limiting changed the requested distance.
    pub reach_limited: bool,
    /// True when bend-angle limiting changed the computed bend angle.
    pub bend_limited: bool,
}

/// Solve a two-bone analytic IK chain using PGA3D motors for output poses.
///
/// The result is deterministic for identical inputs. The solver does not mutate
/// any external state.
pub fn solve_two_bone(input: &TwoBoneIkInput) -> Result<TwoBoneIkSolution, IkError> {
    validate_input(input)?;

    let root = to_f64_array(input.root);
    let target = to_f64_array(input.target);
    let pole = to_f64_array(input.pole);
    let l1 = f64::from(input.upper_length);
    let l2 = f64::from(input.lower_length);

    let to_target = sub3(target, root);
    let target_dist = len3(to_target);
    if !target_dist.is_finite() {
        return Err(IkError::NonFinite);
    }
    if target_dist <= f64::from(IK_EPSILON) {
        return Err(IkError::DegenerateTarget);
    }
    let dir = scale3(to_target, 1.0 / target_dist);

    let pole_vec = sub3(pole, root);
    let pole_dot = dot3(pole_vec, dir);
    let pole_proj = sub3(pole_vec, scale3(dir, pole_dot));
    let pole_len = len3(pole_proj);
    if !pole_len.is_finite() {
        return Err(IkError::NonFinite);
    }
    if pole_len <= f64::from(IK_EPSILON) {
        return Err(IkError::DegeneratePole);
    }
    let pole_dir = scale3(pole_proj, 1.0 / pole_len);

    let min_reach = (l1 - l2).abs();
    let max_reach = l1 + l2;
    if !min_reach.is_finite() || !max_reach.is_finite() || max_reach <= f64::from(IK_EPSILON) {
        return Err(IkError::InvalidLimit);
    }
    let (effective_distance, reach_limited) = apply_soft_reach(
        target_dist,
        min_reach,
        max_reach,
        f64::from(input.limits.reach_softness),
    )?;

    // Law of cosines for interior bend angle at mid joint.
    let cos_mid = clamp_f64(
        (l1 * l1 + l2 * l2 - effective_distance * effective_distance) / (2.0 * l1 * l2),
        -1.0,
        1.0,
    );
    let bend_raw = cos_mid.acos();
    if !bend_raw.is_finite() {
        return Err(IkError::NonFinite);
    }

    let (bend_angle, bend_limited) = apply_soft_angle(
        bend_raw,
        f64::from(input.limits.min_bend_angle),
        f64::from(input.limits.max_bend_angle),
        f64::from(input.limits.angle_softness),
    )?;

    // Recompute effective distance from limited bend angle if angle was limited.
    let cos_bend = bend_angle.cos();
    let sin_bend = bend_angle.sin();
    if !cos_bend.is_finite() || !sin_bend.is_finite() {
        return Err(IkError::NonFinite);
    }
    let effective_distance2 = ((l1 * l1 + l2 * l2 - 2.0 * l1 * l2 * cos_bend).max(0.0)).sqrt();
    if !effective_distance2.is_finite() {
        return Err(IkError::NonFinite);
    }

    // Root angle between root->target and root->mid.
    let cos_root = clamp_f64(
        (l1 * l1 + effective_distance2 * effective_distance2 - l2 * l2)
            / (2.0 * l1 * effective_distance2.max(f64::from(IK_EPSILON))),
        -1.0,
        1.0,
    );
    let root_angle = cos_root.acos();
    let sin_root = root_angle.sin();
    if !root_angle.is_finite() || !sin_root.is_finite() {
        return Err(IkError::NonFinite);
    }

    let mid = add3(
        root,
        add3(scale3(dir, l1 * cos_root), scale3(pole_dir, l1 * sin_root)),
    );
    let end = compute_end_point(root, mid, dir, effective_distance2, l2)?;

    let upper_dir = sub3(mid, root);
    let lower_dir = sub3(end, mid);
    let upper_motor = motor_from_direction(root, upper_dir)?;
    let lower_motor = motor_from_direction(mid, lower_dir)?;

    let root_out = to_f32_array(root)?;
    let mid_out = to_f32_array(mid)?;
    let end_out = to_f32_array(end)?;
    let bend_out = checked_f32(bend_angle)?;
    let root_out_angle = checked_f32(root_angle)?;
    let eff_out = checked_f32(effective_distance2)?;

    Ok(TwoBoneIkSolution {
        root: root_out,
        mid: mid_out,
        end: end_out,
        upper_motor,
        lower_motor,
        bend_angle: bend_out,
        root_angle: root_out_angle,
        effective_distance: eff_out,
        reach_limited,
        bend_limited,
    })
}

fn validate_input(input: &TwoBoneIkInput) -> Result<(), IkError> {
    for value in input
        .root
        .iter()
        .chain(input.target.iter())
        .chain(input.pole.iter())
        .copied()
        .chain([input.upper_length, input.lower_length])
    {
        if !value.is_finite() {
            return Err(IkError::NonFinite);
        }
    }
    validate_bone_length("upper", input.upper_length)?;
    validate_bone_length("lower", input.lower_length)?;
    input.limits.validate()?;
    Ok(())
}

fn validate_bone_length(name: &'static str, length: f32) -> Result<(), IkError> {
    if !length.is_finite() {
        return Err(IkError::NonFinite);
    }
    if length < 0.0 {
        return Err(IkError::InvalidLength { bone: name });
    }
    if length <= IK_EPSILON {
        return Err(IkError::ZeroLengthBone { bone: name });
    }
    Ok(())
}

fn apply_soft_reach(
    distance: f64,
    min_reach: f64,
    max_reach: f64,
    softness: f64,
) -> Result<(f64, bool), IkError> {
    if !distance.is_finite()
        || !min_reach.is_finite()
        || !max_reach.is_finite()
        || !softness.is_finite()
    {
        return Err(IkError::NonFinite);
    }
    if softness < 0.0 {
        return Err(IkError::InvalidSoftness);
    }
    if min_reach > max_reach {
        return Err(IkError::InvalidLimit);
    }
    if softness == 0.0 {
        let clamped = distance.clamp(min_reach, max_reach);
        return Ok((clamped, (clamped - distance).abs() > 0.0));
    }

    let max_soft_start = (max_reach - softness).max(min_reach);
    if distance > max_soft_start {
        let overshoot = distance - max_soft_start;
        let span = max_reach - max_soft_start;
        if span <= 0.0 {
            return Ok((max_reach, (distance - max_reach).abs() > 0.0));
        }
        let compressed = max_soft_start + span * (1.0 - (-overshoot / softness).exp());
        let limited = compressed.clamp(min_reach, max_reach);
        return Ok((limited, true));
    }

    let min_soft_start = (min_reach + softness).min(max_reach);
    if distance < min_soft_start {
        let overshoot = min_soft_start - distance;
        let span = min_soft_start - min_reach;
        if span <= 0.0 {
            return Ok((min_reach, (distance - min_reach).abs() > 0.0));
        }
        let compressed = min_soft_start - span * (1.0 - (-overshoot / softness).exp());
        let limited = compressed.clamp(min_reach, max_reach);
        return Ok((limited, true));
    }

    Ok((distance, false))
}

fn apply_soft_angle(
    angle: f64,
    min_angle: f64,
    max_angle: f64,
    softness: f64,
) -> Result<(f64, bool), IkError> {
    if !angle.is_finite()
        || !min_angle.is_finite()
        || !max_angle.is_finite()
        || !softness.is_finite()
    {
        return Err(IkError::NonFinite);
    }
    if softness < 0.0 {
        return Err(IkError::InvalidSoftness);
    }
    if min_angle < 0.0 || max_angle > f64::from(MAX_BEND_ANGLE) || min_angle > max_angle {
        return Err(IkError::InvalidLimit);
    }
    if softness == 0.0 {
        let clamped = angle.clamp(min_angle, max_angle);
        return Ok((clamped, (clamped - angle).abs() > 0.0));
    }
    let max_soft_start = (max_angle - softness).max(min_angle);
    if angle > max_soft_start {
        let overshoot = angle - max_soft_start;
        let span = max_angle - max_soft_start;
        if span <= 0.0 {
            return Ok((max_angle, (angle - max_angle).abs() > 0.0));
        }
        let compressed = max_soft_start + span * (1.0 - (-overshoot / softness).exp());
        let limited = compressed.clamp(min_angle, max_angle);
        return Ok((limited, true));
    }
    let min_soft_start = (min_angle + softness).min(max_angle);
    if angle < min_soft_start {
        let overshoot = min_soft_start - angle;
        let span = min_soft_start - min_angle;
        if span <= 0.0 {
            return Ok((min_angle, (angle - min_angle).abs() > 0.0));
        }
        let compressed = min_soft_start - span * (1.0 - (-overshoot / softness).exp());
        let limited = compressed.clamp(min_angle, max_angle);
        return Ok((limited, true));
    }
    Ok((angle, false))
}

fn motor_from_direction(origin: [f64; 3], direction: [f64; 3]) -> Result<Motor, IkError> {
    let len = len3(direction);
    if !len.is_finite() || len <= f64::from(IK_EPSILON) {
        return Err(IkError::DegenerateTarget);
    }
    let dir = scale3(direction, 1.0 / len);
    let rotation = rotation_from_x_to(dir)?;
    let origin_f32 = to_f32_array(origin)?;
    let translation = Motor::translation(origin_f32[0], origin_f32[1], origin_f32[2])?;
    Ok(translation.compose(&rotation)?)
}

/// Rotation motor mapping local +X axis to `direction` (unit).
fn rotation_from_x_to(direction: [f64; 3]) -> Result<Motor, IkError> {
    let from = [1.0_f64, 0.0, 0.0];
    let to = direction;
    let dot = clamp_f64(dot3(from, to), -1.0, 1.0);
    let cross = cross3(from, to);
    let cross_len = len3(cross);
    if cross_len <= 1e-9 {
        if dot >= 0.0 {
            return Ok(Motor::identity());
        }
        // Opposite: choose a deterministic stable axis orthogonal to +X.
        // Prefer +Y axis unless degenerate (not possible here), giving 180 deg around Y.
        return Motor::rotation([0.0, 1.0, 0.0], MAX_BEND_ANGLE).map_err(IkError::from);
    }
    let axis = [
        checked_f32(cross[0] / cross_len)?,
        checked_f32(cross[1] / cross_len)?,
        checked_f32(cross[2] / cross_len)?,
    ];
    let angle = checked_f32(cross_len.atan2(dot))?;
    Motor::rotation(axis, angle).map_err(IkError::from)
}

fn checked_f32(value: f64) -> Result<f32, IkError> {
    if !value.is_finite() {
        return Err(IkError::NonFinite);
    }
    let result = value as f32;
    if !result.is_finite() {
        return Err(IkError::NonFinite);
    }
    Ok(result)
}

fn to_f32_array(value: [f64; 3]) -> Result<[f32; 3], IkError> {
    Ok([
        checked_f32(value[0])?,
        checked_f32(value[1])?,
        checked_f32(value[2])?,
    ])
}

fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale3(v: [f64; 3], s: f64) -> [f64; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn len3(v: [f64; 3]) -> f64 {
    dot3(v, v).sqrt()
}

fn clamp_f64(value: f64, min: f64, max: f64) -> f64 {
    if value < min {
        min
    } else if value > max {
        max
    } else {
        value
    }
}

// ---------------------------------------------------------------------------
// Swing-twist joint limits
// ---------------------------------------------------------------------------

/// Swing-twist decomposition limits for a joint rotation.
///
/// `twist_axis` is the axis (in the joint's local space) around which twist is
/// measured. `max_swing` is the half-angle of the cone the swing component may
/// occupy. Twist is clamped to `[min_twist, max_twist]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SwingTwistLimits {
    /// Twist axis in joint-local space.
    pub twist_axis: [f32; 3],
    /// Minimum twist angle in radians.
    pub min_twist: f32,
    /// Maximum twist angle in radians.
    pub max_twist: f32,
    /// Maximum swing half-angle in radians (`[0, PI]`).
    pub max_swing: f32,
    /// Whether the limits are enforced.
    pub enabled: bool,
}

impl Default for SwingTwistLimits {
    fn default() -> Self {
        Self {
            twist_axis: [0.0, 0.0, 1.0],
            min_twist: -core::f32::consts::PI,
            max_twist: core::f32::consts::PI,
            max_swing: core::f32::consts::PI,
            enabled: false,
        }
    }
}

impl SwingTwistLimits {
    /// Validate all components.
    pub fn validate(&self) -> Result<(), IkError> {
        if !self.min_twist.is_finite()
            || !self.max_twist.is_finite()
            || !self.max_swing.is_finite()
            || self.twist_axis.iter().any(|v| !v.is_finite())
        {
            return Err(IkError::NonFinite);
        }
        let axis_len_sq = self.twist_axis[0] * self.twist_axis[0]
            + self.twist_axis[1] * self.twist_axis[1]
            + self.twist_axis[2] * self.twist_axis[2];
        if axis_len_sq <= IK_EPSILON * IK_EPSILON {
            return Err(IkError::InvalidAxis);
        }
        if self.min_twist > self.max_twist {
            return Err(IkError::InvalidLimit);
        }
        if !(0.0..=core::f32::consts::PI).contains(&self.max_swing) {
            return Err(IkError::InvalidLimit);
        }
        Ok(())
    }
}

/// Clamp the rotational part of `motor` to `limits` using swing-twist
/// decomposition. Translation is preserved.
pub fn clamp_swing_twist(motor: Motor, limits: &SwingTwistLimits) -> Result<Motor, IkError> {
    limits.validate()?;
    if !motor.multivector().is_finite() {
        return Err(IkError::NonFinite);
    }
    if !limits.enabled {
        return Ok(motor);
    }
    let translation = motor.apply_point([0.0, 0.0, 0.0])?;
    let q = quat_from_motor(&motor);
    let axis = normalize3(limits.twist_axis)?;
    let (swing, twist) = decompose_swing_twist(q, axis);
    let twist_angle = twist_angle_of(&twist, axis);
    let twist_clamped = twist_angle.clamp(limits.min_twist, limits.max_twist);
    let twist_q = axis_angle_quat(axis, twist_clamped);
    let swing_mag = quat_magnitude_angle(&swing);
    let swing_clamped_mag = if swing_mag > limits.max_swing {
        limits.max_swing
    } else {
        swing_mag
    };
    let swing_axis = quat_axis(&swing);
    let swing_q = if swing_mag <= IK_EPSILON {
        [1.0, 0.0, 0.0, 0.0]
    } else {
        axis_angle_quat(swing_axis, swing_clamped_mag)
    };
    let result_q = quat_mul(swing_q, twist_q);
    let rot = quat_to_rotation_motor(result_q)?;
    let trans = Motor::translation(translation[0], translation[1], translation[2])?;
    trans.compose(&rot).map_err(IkError::from)
}

// ---------------------------------------------------------------------------
// Look-at / aim
// ---------------------------------------------------------------------------

/// Compute a local-space motor for `joint` that aims `forward_axis` at `target`.
///
/// The result is clamped by `limits` and is not blended with the existing pose.
pub fn compute_aim_local(
    skeleton: &SkeletonAsset,
    pose: &Pose,
    joint: usize,
    target: [f32; 3],
    forward_axis: [f32; 3],
    limits: &SwingTwistLimits,
) -> Result<Motor, IkError> {
    limits.validate()?;
    let joint_count = skeleton.len();
    if joint >= joint_count {
        return Err(IkError::InvalidJoint { joint });
    }
    if pose.local().len() != joint_count || pose.world().len() != joint_count {
        return Err(IkError::Skeleton(SkeletonError::LengthMismatch));
    }
    if forward_axis.iter().any(|v| !v.is_finite()) || target.iter().any(|v| !v.is_finite()) {
        return Err(IkError::NonFinite);
    }
    let forward_len_sq = forward_axis[0] * forward_axis[0]
        + forward_axis[1] * forward_axis[1]
        + forward_axis[2] * forward_axis[2];
    if forward_len_sq <= IK_EPSILON * IK_EPSILON {
        return Err(IkError::InvalidAxis);
    }
    let forward_unit = normalize3(forward_axis)?;

    let current_world = pose
        .world_joint(joint)
        .copied()
        .ok_or(IkError::InvalidJoint { joint })?;
    let pos = current_world.apply_point([0.0, 0.0, 0.0])?;
    if pos.iter().any(|v| !v.is_finite()) {
        return Err(IkError::NonFinite);
    }
    let to_target = [target[0] - pos[0], target[1] - pos[1], target[2] - pos[2]];
    let to_len_sq =
        to_target[0] * to_target[0] + to_target[1] * to_target[1] + to_target[2] * to_target[2];
    if to_len_sq <= IK_EPSILON * IK_EPSILON {
        return Err(IkError::DegenerateTarget);
    }
    let desired_dir = normalize3(to_target)?;

    let current_forward = current_world.transform_direction(forward_unit)?;
    let delta = rotation_between(current_forward, desired_dir)?;

    // Extract current rotation: R_current = T(-pos) * current_world.
    let neg_pos = [-pos[0], -pos[1], -pos[2]];
    let t_neg = Motor::translation(neg_pos[0], neg_pos[1], neg_pos[2])?;
    let current_rot = t_neg.compose(&current_world)?;
    let new_rot = delta.compose(&current_rot)?;

    // Rebuild world motor with original position.
    let t_pos = Motor::translation(pos[0], pos[1], pos[2])?;
    let desired_world = t_pos.compose(&new_rot)?;

    // Convert to local space.
    let parent_world = match skeleton.joint(joint).and_then(|j| j.parent) {
        Some(parent_index) => {
            let parent_slot = parent_index as usize;
            if parent_slot >= joint_count {
                return Err(IkError::InvalidJoint { joint });
            }
            pose.world_joint(parent_slot)
                .copied()
                .ok_or(IkError::InvalidJoint { joint: parent_slot })?
        }
        None => Motor::identity(),
    };
    let parent_inv = parent_world.inverse().map_err(IkError::from)?;
    let local_desired = parent_inv.compose(&desired_world)?;
    clamp_swing_twist(local_desired, limits)
}

/// Apply an aim correction to a pose joint with a blend weight.
pub fn apply_aim_to_pose(
    skeleton: &SkeletonAsset,
    pose: &mut Pose,
    joint: usize,
    target: [f32; 3],
    forward_axis: [f32; 3],
    limits: &SwingTwistLimits,
    weight: f32,
) -> Result<(), IkError> {
    validate_weight(weight)?;
    let current_local = pose
        .local()
        .get(joint)
        .copied()
        .ok_or(IkError::InvalidJoint { joint })?;
    let aim_local = compute_aim_local(skeleton, pose, joint, target, forward_axis, limits)?;
    let blended = current_local.nlerp(&aim_local, weight)?;
    backup_set_local_and_update(skeleton, pose, joint, blended, current_local)
}

// ---------------------------------------------------------------------------
// Two-bone application to pose
// ---------------------------------------------------------------------------

/// Apply a solved two-bone chain to a pose.
///
/// `upper_joint` and `lower_joint` must satisfy
/// `skeleton.joint(lower_joint).parent == Some(upper_joint)`.
pub fn apply_two_bone_to_pose(
    skeleton: &SkeletonAsset,
    pose: &mut Pose,
    upper_joint: usize,
    lower_joint: usize,
    solution: &TwoBoneIkSolution,
    weight: f32,
) -> Result<(), IkError> {
    validate_weight(weight)?;
    let joint_count = skeleton.len();
    if upper_joint >= joint_count || lower_joint >= joint_count {
        return Err(IkError::InvalidJoint {
            joint: if upper_joint >= joint_count {
                upper_joint
            } else {
                lower_joint
            },
        });
    }
    let lower_parent = skeleton.joint(lower_joint).and_then(|j| j.parent);
    if lower_parent != Some(upper_joint as u16) {
        return Err(IkError::DegenerateJoint);
    }
    if pose.local().len() != joint_count || pose.world().len() != joint_count {
        return Err(IkError::Skeleton(SkeletonError::LengthMismatch));
    }

    let parent_world = match skeleton.joint(upper_joint).and_then(|j| j.parent) {
        Some(parent_index) => {
            let slot = parent_index as usize;
            pose.world_joint(slot)
                .copied()
                .ok_or(IkError::InvalidJoint { joint: slot })?
        }
        None => Motor::identity(),
    };

    let current_upper = pose
        .local()
        .get(upper_joint)
        .copied()
        .ok_or(IkError::InvalidJoint { joint: upper_joint })?;
    let current_lower = pose
        .local()
        .get(lower_joint)
        .copied()
        .ok_or(IkError::InvalidJoint { joint: lower_joint })?;

    let parent_inv = parent_world.inverse().map_err(IkError::from)?;
    let desired_upper = parent_inv.compose(&solution.upper_motor)?;
    let upper_inv = solution.upper_motor.inverse().map_err(IkError::from)?;
    let desired_lower = upper_inv.compose(&solution.lower_motor)?;

    let blended_upper = current_upper.nlerp(&desired_upper, weight)?;
    let blended_lower = current_lower.nlerp(&desired_lower, weight)?;

    // Transactional update: backup both locals.
    let backup_upper = current_upper;
    let backup_lower = current_lower;
    if let Err(error) = pose.set_local(upper_joint, blended_upper) {
        let _ = pose.set_local(upper_joint, backup_upper);
        return Err(error.into());
    }
    if let Err(error) = pose.set_local(lower_joint, blended_lower) {
        let _ = pose.set_local(upper_joint, backup_upper);
        let _ = pose.set_local(lower_joint, backup_lower);
        return Err(error.into());
    }
    if let Err(error) = pose.update_world(skeleton) {
        let _ = pose.set_local(upper_joint, backup_upper);
        let _ = pose.set_local(lower_joint, backup_lower);
        let _ = pose.update_world(skeleton);
        return Err(error.into());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Procedural override / additive blend
// ---------------------------------------------------------------------------

/// Blend mode for procedural application.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IkBlendMode {
    /// Replace/override the keyframe local transform by blending toward the
    /// procedural transform.
    Override,
    /// Compose the (weighted) procedural transform on top of the keyframe.
    Additive,
}

/// Apply a procedural motor to a pose joint.
pub fn apply_procedural_to_pose(
    skeleton: &SkeletonAsset,
    pose: &mut Pose,
    joint: usize,
    procedural: Motor,
    weight: f32,
    mode: IkBlendMode,
) -> Result<(), IkError> {
    validate_weight(weight)?;
    if !procedural.multivector().is_finite() {
        return Err(IkError::NonFinite);
    }
    let current = pose
        .local()
        .get(joint)
        .copied()
        .ok_or(IkError::InvalidJoint { joint })?;
    let new_local = match mode {
        IkBlendMode::Override => current.nlerp(&procedural, weight)?,
        IkBlendMode::Additive => {
            // Weighted procedural delta: identity -> procedural, then compose.
            let identity = Motor::identity();
            let delta = identity.nlerp(&procedural, weight)?;
            current.compose(&delta)?
        }
    };
    backup_set_local_and_update(skeleton, pose, joint, new_local, current)
}

// ---------------------------------------------------------------------------
// Spring
// ---------------------------------------------------------------------------

/// One-dimensional angular spring state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpringState {
    /// Current value.
    pub value: f32,
    /// Current velocity.
    pub velocity: f32,
    /// Stiffness coefficient (>= 0).
    pub stiffness: f32,
    /// Damping coefficient (>= 0).
    pub damping: f32,
    /// Minimum allowed value.
    pub min_value: f32,
    /// Maximum allowed value.
    pub max_value: f32,
}

impl Default for SpringState {
    fn default() -> Self {
        Self {
            value: 0.0,
            velocity: 0.0,
            stiffness: 10.0,
            damping: 2.0,
            min_value: -core::f32::consts::PI,
            max_value: core::f32::consts::PI,
        }
    }
}

impl SpringState {
    /// Validate coefficients and bounds.
    pub fn validate(&self) -> Result<(), IkError> {
        if !self.value.is_finite()
            || !self.velocity.is_finite()
            || !self.stiffness.is_finite()
            || !self.damping.is_finite()
            || !self.min_value.is_finite()
            || !self.max_value.is_finite()
        {
            return Err(IkError::NonFinite);
        }
        if self.stiffness < 0.0 || self.damping < 0.0 {
            return Err(IkError::InvalidSoftness);
        }
        if self.min_value > self.max_value {
            return Err(IkError::InvalidLimit);
        }
        Ok(())
    }

    /// Advance the spring toward `target` by `dt` seconds (semi-implicit Euler).
    pub fn step(&mut self, target: f32, dt: f32) -> Result<f32, IkError> {
        self.validate()?;
        if !target.is_finite() || !dt.is_finite() {
            return Err(IkError::NonFinite);
        }
        if dt < 0.0 {
            return Err(IkError::InvalidSoftness);
        }
        if dt == 0.0 {
            return Ok(self.value);
        }
        let accel = (target - self.value) * self.stiffness - self.velocity * self.damping;
        self.velocity += accel * dt;
        self.value += self.velocity * dt;
        if self.value < self.min_value {
            self.value = self.min_value;
            if self.velocity < 0.0 {
                self.velocity = 0.0;
            }
        } else if self.value > self.max_value {
            self.value = self.max_value;
            if self.velocity > 0.0 {
                self.velocity = 0.0;
            }
        }
        Ok(self.value)
    }
}

fn compute_end_point(
    root: [f64; 3],
    mid: [f64; 3],
    dir: [f64; 3],
    effective_distance2: f64,
    l2: f64,
) -> Result<[f64; 3], IkError> {
    let to_end_dir = sub3(add3(root, scale3(dir, effective_distance2)), mid);
    let to_end_len = len3(to_end_dir);
    if !to_end_len.is_finite() {
        return Err(IkError::NonFinite);
    }
    if to_end_len <= f64::from(IK_EPSILON) {
        // Degenerate folded case: place end opposite upper direction deterministically.
        let upper_dir = sub3(mid, root);
        let upper_len = len3(upper_dir);
        if upper_len <= f64::from(IK_EPSILON) {
            return Err(IkError::DegenerateTarget);
        }
        let upper_dir_n = scale3(upper_dir, 1.0 / upper_len);
        Ok(add3(mid, scale3(upper_dir_n, -l2)))
    } else {
        Ok(add3(mid, scale3(to_end_dir, l2 / to_end_len)))
    }
}

/// Apply a spring-driven rotation to a pose joint.
#[allow(clippy::too_many_arguments)] // Public signature kept stable (8 documented parameters).
pub fn apply_spring_to_pose(
    skeleton: &SkeletonAsset,
    pose: &mut Pose,
    joint: usize,
    axis: [f32; 3],
    target_angle: f32,
    dt: f32,
    state: &mut SpringState,
    weight: f32,
) -> Result<(), IkError> {
    validate_weight(weight)?;
    let axis_len_sq = axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2];
    if axis_len_sq <= IK_EPSILON * IK_EPSILON || axis.iter().any(|v| !v.is_finite()) {
        return Err(IkError::InvalidAxis);
    }
    if !target_angle.is_finite() {
        return Err(IkError::NonFinite);
    }
    let angle = state.step(target_angle, dt)?;
    let axis_unit = normalize3(axis)?;
    let rot = Motor::rotation(axis_unit, angle)?;
    apply_procedural_to_pose(skeleton, pose, joint, rot, weight, IkBlendMode::Additive)
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn validate_weight(weight: f32) -> Result<(), IkError> {
    if !weight.is_finite() {
        return Err(IkError::InvalidWeight);
    }
    if !(0.0..=1.0).contains(&weight) {
        return Err(IkError::InvalidWeight);
    }
    Ok(())
}

fn backup_set_local_and_update(
    skeleton: &SkeletonAsset,
    pose: &mut Pose,
    joint: usize,
    new_local: Motor,
    backup: Motor,
) -> Result<(), IkError> {
    if let Err(error) = pose.set_local(joint, new_local) {
        let _ = pose.set_local(joint, backup);
        return Err(error.into());
    }
    if let Err(error) = pose.update_world(skeleton) {
        let _ = pose.set_local(joint, backup);
        let _ = pose.update_world(skeleton);
        return Err(error.into());
    }
    Ok(())
}

fn normalize3(v: [f32; 3]) -> Result<[f32; 3], IkError> {
    let len_sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if !v.iter().all(|x| x.is_finite()) || len_sq <= IK_EPSILON * IK_EPSILON {
        return Err(if v.iter().any(|x| !x.is_finite()) {
            IkError::NonFinite
        } else {
            IkError::InvalidAxis
        });
    }
    let len = len_sq.sqrt();
    Ok([v[0] / len, v[1] / len, v[2] / len])
}

fn rotation_between(from: [f32; 3], to: [f32; 3]) -> Result<Motor, IkError> {
    let from = normalize3(from)?;
    let to = normalize3(to)?;
    let dot = (from[0] * to[0] + from[1] * to[1] + from[2] * to[2]).clamp(-1.0, 1.0);
    let cross = [
        from[1] * to[2] - from[2] * to[1],
        from[2] * to[0] - from[0] * to[2],
        from[0] * to[1] - from[1] * to[0],
    ];
    let cross_len_sq = cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2];
    if cross_len_sq <= (IK_EPSILON * IK_EPSILON) {
        if dot >= 0.0 {
            return Ok(Motor::identity());
        }
        // 180 degrees: pick a deterministic perpendicular axis.
        let axis = if from[0].abs() < 0.9 {
            normalize3([0.0, -from[2], from[1]])?
        } else {
            normalize3([-from[1], from[0], 0.0])?
        };
        return Motor::rotation(axis, core::f32::consts::PI).map_err(IkError::from);
    }
    let cross_len = cross_len_sq.sqrt();
    let axis = [
        cross[0] / cross_len,
        cross[1] / cross_len,
        cross[2] / cross_len,
    ];
    let angle = cross_len.atan2(dot);
    Motor::rotation(axis, angle).map_err(IkError::from)
}

fn quat_from_motor(motor: &Motor) -> [f64; 4] {
    let c = motor.coefficients();
    let w = f64::from(c[0]);
    let x = f64::from(-c[6]);
    let y = f64::from(c[5]);
    let z = f64::from(-c[3]);
    [w, x, y, z]
}

fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

fn quat_conjugate(q: [f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

fn quat_norm(q: [f64; 4]) -> f64 {
    (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt()
}

fn normalize_quat(q: [f64; 4]) -> [f64; 4] {
    let n = quat_norm(q);
    if n <= f64::from(IK_EPSILON) {
        return [1.0, 0.0, 0.0, 0.0];
    }
    [q[0] / n, q[1] / n, q[2] / n, q[3] / n]
}

fn decompose_swing_twist(q: [f64; 4], axis: [f32; 3]) -> ([f64; 4], [f64; 4]) {
    let a = [f64::from(axis[0]), f64::from(axis[1]), f64::from(axis[2])];
    let v = [q[1], q[2], q[3]];
    let dotva = v[0] * a[0] + v[1] * a[1] + v[2] * a[2];
    let twist_v = [a[0] * dotva, a[1] * dotva, a[2] * dotva];
    let twist = normalize_quat([q[0], twist_v[0], twist_v[1], twist_v[2]]);
    let swing = quat_mul(q, quat_conjugate(twist));
    let swing = normalize_quat(swing);
    (swing, twist)
}

fn twist_angle_of(twist: &[f64; 4], axis: [f32; 3]) -> f32 {
    let a = [f64::from(axis[0]), f64::from(axis[1]), f64::from(axis[2])];
    let v = [twist[1], twist[2], twist[3]];
    let dotva = v[0] * a[0] + v[1] * a[1] + v[2] * a[2];
    let angle = 2.0 * dotva.atan2(twist[0]);
    angle as f32
}

fn quat_magnitude_angle(q: &[f64; 4]) -> f32 {
    let vnorm = (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    (2.0 * vnorm.atan2(q[0].abs())).abs() as f32
}

fn quat_axis(q: &[f64; 4]) -> [f32; 3] {
    let vnorm = (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if vnorm <= f64::from(IK_EPSILON) {
        return [0.0, 0.0, 1.0];
    }
    [
        (q[1] / vnorm) as f32,
        (q[2] / vnorm) as f32,
        (q[3] / vnorm) as f32,
    ]
}

fn axis_angle_quat(axis: [f32; 3], angle: f32) -> [f64; 4] {
    let half = f64::from(angle) * 0.5;
    let (s, c) = half.sin_cos();
    [
        c,
        f64::from(axis[0]) * s,
        f64::from(axis[1]) * s,
        f64::from(axis[2]) * s,
    ]
}

fn quat_to_rotation_motor(q: [f64; 4]) -> Result<Motor, IkError> {
    let q = normalize_quat(q);
    let vnorm = (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if vnorm <= f64::from(IK_EPSILON) {
        return Ok(Motor::identity());
    }
    let axis = [
        (q[1] / vnorm) as f32,
        (q[2] / vnorm) as f32,
        (q[3] / vnorm) as f32,
    ];
    let angle = (2.0 * vnorm.atan2(q[0])) as f32;
    Motor::rotation(axis, angle).map_err(IkError::from)
}

fn to_f64_array(value: [f32; 3]) -> [f64; 3] {
    [
        f64::from(value[0]),
        f64::from(value[1]),
        f64::from(value[2]),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f32, b: f32, eps: f32) {
        assert!((a - b).abs() <= eps, "expected {a} ~= {b} (eps {eps})");
    }

    fn approx3(a: [f32; 3], b: [f32; 3], eps: f32) {
        approx(a[0], b[0], eps);
        approx(a[1], b[1], eps);
        approx(a[2], b[2], eps);
    }

    fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
        let dx = a[0] - b[0];
        let dy = a[1] - b[1];
        let dz = a[2] - b[2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    }

    fn default_input() -> TwoBoneIkInput {
        TwoBoneIkInput {
            root: [0.0, 0.0, 0.0],
            target: [2.0, 0.0, 0.0],
            pole: [0.0, 1.0, 0.0],
            upper_length: 1.0,
            lower_length: 1.0,
            limits: TwoBoneIkLimits::default(),
        }
    }

    #[test]
    fn straight_reach_analytic() {
        let input = default_input();
        let solution = solve_two_bone(&input).unwrap();
        approx3(solution.root, [0.0, 0.0, 0.0], 1e-6);
        approx3(solution.mid, [1.0, 0.0, 0.0], 1e-4);
        approx3(solution.end, [2.0, 0.0, 0.0], 1e-4);
        approx(solution.bend_angle, MAX_BEND_ANGLE, 1e-4);
        approx(solution.root_angle, 0.0, 1e-4);
        assert!(!solution.reach_limited);
        assert!(!solution.bend_limited);
    }

    #[test]
    fn right_angle_345_triangle() {
        let input = TwoBoneIkInput {
            root: [0.0, 0.0, 0.0],
            target: [5.0, 0.0, 0.0],
            pole: [0.0, 1.0, 0.0],
            upper_length: 3.0,
            lower_length: 4.0,
            limits: TwoBoneIkLimits::default(),
        };
        let solution = solve_two_bone(&input).unwrap();
        // cos(mid)=0 => bend 90deg, cos(root)=(9+25-16)/(2*3*5)=18/30=0.6 => root_angle=acos(0.6)
        approx(solution.bend_angle, core::f32::consts::FRAC_PI_2, 1e-4);
        approx(solution.root_angle, 0.6_f32.acos(), 1e-4);
        approx(dist(solution.root, solution.mid), 3.0, 1e-4);
        approx(dist(solution.mid, solution.end), 4.0, 1e-4);
        approx(dist(solution.root, solution.end), 5.0, 1e-4);
        // mid should be in +Y half-plane because pole is +Y
        assert!(solution.mid[1] > 0.0);
        approx3(solution.end, [5.0, 0.0, 0.0], 1e-3);
    }

    #[test]
    fn pole_selects_bend_direction() {
        let mut up = default_input();
        up.target = [1.0, 0.0, 0.0];
        up.pole = [0.0, 1.0, 0.0];
        let mut down = up;
        down.pole = [0.0, -1.0, 0.0];
        let a = solve_two_bone(&up).unwrap();
        let b = solve_two_bone(&down).unwrap();
        assert!(a.mid[1] > 0.1);
        assert!(b.mid[1] < -0.1);
        approx(a.mid[0], b.mid[0], 1e-4);
        approx(a.mid[1], -b.mid[1], 1e-4);
        approx(a.mid[2], b.mid[2], 1e-4);
    }

    #[test]
    fn motors_map_canonical_x_to_bone_directions() {
        let input = TwoBoneIkInput {
            root: [1.0, 2.0, 3.0],
            target: [3.0, 2.0, 3.0],
            pole: [1.0, 3.0, 3.0],
            upper_length: 1.0,
            lower_length: 1.0,
            limits: TwoBoneIkLimits::default(),
        };
        let solution = solve_two_bone(&input).unwrap();
        let mid_from_motor = solution.upper_motor.apply_point([1.0, 0.0, 0.0]).unwrap();
        let end_from_motor = solution.lower_motor.apply_point([1.0, 0.0, 0.0]).unwrap();
        approx3(mid_from_motor, solution.mid, 1e-3);
        approx3(end_from_motor, solution.end, 1e-3);
        let root_from_motor = solution.upper_motor.apply_point([0.0, 0.0, 0.0]).unwrap();
        let mid_origin = solution.lower_motor.apply_point([0.0, 0.0, 0.0]).unwrap();
        approx3(root_from_motor, solution.root, 1e-4);
        approx3(mid_origin, solution.mid, 1e-4);
    }

    #[test]
    fn hard_reach_clamp_beyond_max() {
        let input = TwoBoneIkInput {
            target: [10.0, 0.0, 0.0],
            ..default_input()
        };
        let solution = solve_two_bone(&input).unwrap();
        approx(dist(solution.root, solution.end), 2.0, 1e-3);
        assert!(solution.reach_limited);
        assert!(solution.end[0] <= 2.0 + 1e-4);
        approx3(solution.end, [2.0, 0.0, 0.0], 1e-3);
    }

    #[test]
    fn hard_reach_clamp_below_min() {
        let input = TwoBoneIkInput {
            target: [0.01, 0.0, 0.0],
            upper_length: 2.0,
            lower_length: 1.0,
            ..default_input()
        };
        let solution = solve_two_bone(&input).unwrap();
        let d = dist(solution.root, solution.end);
        assert!(d >= 1.0 - 2e-3);
        assert!(d <= 1.1);
        assert!(solution.reach_limited);
    }

    #[test]
    fn soft_reach_falloff_is_smooth_and_bounded() {
        let base = TwoBoneIkInput {
            upper_length: 1.0,
            lower_length: 1.0,
            limits: TwoBoneIkLimits {
                reach_softness: 0.5,
                ..TwoBoneIkLimits::default()
            },
            ..default_input()
        };
        let before_soft = solve_two_bone(&TwoBoneIkInput {
            target: [1.4, 0.0, 0.0],
            ..base
        })
        .unwrap();
        let at_soft_start = solve_two_bone(&TwoBoneIkInput {
            target: [1.5, 0.0, 0.0],
            ..base
        })
        .unwrap();
        let slightly_beyond = solve_two_bone(&TwoBoneIkInput {
            target: [2.2, 0.0, 0.0],
            ..base
        })
        .unwrap();
        let far_beyond = solve_two_bone(&TwoBoneIkInput {
            target: [100.0, 0.0, 0.0],
            ..base
        })
        .unwrap();
        let d_before = dist(before_soft.root, before_soft.end);
        let d0 = dist(at_soft_start.root, at_soft_start.end);
        let d1 = dist(slightly_beyond.root, slightly_beyond.end);
        let d2 = dist(far_beyond.root, far_beyond.end);
        approx(d_before, 1.4, 2e-3);
        assert!(!before_soft.reach_limited);
        approx(d0, 1.5, 2e-3);
        assert!(
            d1 > d0 - 1e-4,
            "soft IK should extend beyond soft start: {d0} {d1}"
        );
        assert!(d2 > d1 - 1e-4, "soft IK should be monotonic: {d1} {d2}");
        assert!(
            d2 < 2.0 + 1e-3,
            "soft IK must stay bounded near max reach: {d2}"
        );
        assert!(slightly_beyond.reach_limited);
        assert!(far_beyond.reach_limited);
    }

    #[test]
    fn bend_angle_limits_are_applied() {
        let input = TwoBoneIkInput {
            target: [2.0, 0.0, 0.0],
            limits: TwoBoneIkLimits {
                min_bend_angle: 0.0,
                max_bend_angle: core::f32::consts::FRAC_PI_2,
                reach_softness: 0.0,
                angle_softness: 0.0,
            },
            ..default_input()
        };
        let solution = solve_two_bone(&input).unwrap();
        approx(solution.bend_angle, core::f32::consts::FRAC_PI_2, 1e-3);
        assert!(solution.bend_limited);
        // End should no longer be at full reach.
        assert!(solution.end[0] < 1.99);
    }

    #[test]
    fn soft_angle_limit_falloff() {
        let hard = TwoBoneIkInput {
            target: [2.0, 0.0, 0.0],
            limits: TwoBoneIkLimits {
                max_bend_angle: 1.0,
                angle_softness: 0.0,
                ..TwoBoneIkLimits::default()
            },
            ..default_input()
        };
        let soft = TwoBoneIkInput {
            limits: TwoBoneIkLimits {
                max_bend_angle: 1.0,
                angle_softness: 0.5,
                ..TwoBoneIkLimits::default()
            },
            ..hard
        };
        let hard_s = solve_two_bone(&hard).unwrap();
        let soft_s = solve_two_bone(&soft).unwrap();
        approx(hard_s.bend_angle, 1.0, 1e-3);
        // Soft zone starts at max_angle - softness = 0.5 and asymptotically
        // approaches max_angle = 1.0 from below (never exceeds hard limit).
        // Raw bend is PI, overshoot past soft_start is PI-0.5, span is 0.5:
        // expected = 0.5 + 0.5 * (1 - exp(-(PI - 0.5) / 0.5)) ~= 0.997461.
        let expected = 0.5_f32 + 0.5_f32 * (1.0 - (-(core::f32::consts::PI - 0.5) / 0.5).exp());
        approx(soft_s.bend_angle, expected, 1e-3);
        assert!(soft_s.bend_angle > 0.99);
        assert!(soft_s.bend_angle <= 1.0 + 1e-4);
        assert!(soft_s.bend_limited);
    }

    #[test]
    fn rejects_nan_and_inf() {
        let nan = TwoBoneIkInput {
            target: [f32::NAN, 0.0, 0.0],
            ..default_input()
        };
        assert_eq!(solve_two_bone(&nan).unwrap_err(), IkError::NonFinite);
        let inf = TwoBoneIkInput {
            pole: [0.0, f32::INFINITY, 0.0],
            ..default_input()
        };
        assert_eq!(solve_two_bone(&inf).unwrap_err(), IkError::NonFinite);
    }

    #[test]
    fn rejects_zero_and_negative_lengths() {
        let zero = TwoBoneIkInput {
            upper_length: 0.0,
            ..default_input()
        };
        assert_eq!(
            solve_two_bone(&zero).unwrap_err(),
            IkError::ZeroLengthBone { bone: "upper" }
        );
        let negative = TwoBoneIkInput {
            lower_length: -1.0,
            ..default_input()
        };
        assert_eq!(
            solve_two_bone(&negative).unwrap_err(),
            IkError::InvalidLength { bone: "lower" }
        );
    }

    #[test]
    fn rejects_degenerate_pole() {
        let collinear = TwoBoneIkInput {
            pole: [5.0, 0.0, 0.0], // same line as root->target
            target: [2.0, 0.0, 0.0],
            ..default_input()
        };
        assert_eq!(
            solve_two_bone(&collinear).unwrap_err(),
            IkError::DegeneratePole
        );
    }

    #[test]
    fn rejects_degenerate_target() {
        let same = TwoBoneIkInput {
            target: [0.0, 0.0, 0.0],
            root: [0.0, 0.0, 0.0],
            ..default_input()
        };
        assert_eq!(
            solve_two_bone(&same).unwrap_err(),
            IkError::DegenerateTarget
        );
    }

    #[test]
    fn rejects_invalid_limits() {
        let bad = TwoBoneIkInput {
            limits: TwoBoneIkLimits {
                min_bend_angle: 2.0,
                max_bend_angle: 1.0,
                ..TwoBoneIkLimits::default()
            },
            ..default_input()
        };
        assert_eq!(solve_two_bone(&bad).unwrap_err(), IkError::InvalidLimit);
        let bad_soft = TwoBoneIkInput {
            limits: TwoBoneIkLimits {
                reach_softness: -0.1,
                ..TwoBoneIkLimits::default()
            },
            ..default_input()
        };
        assert_eq!(
            solve_two_bone(&bad_soft).unwrap_err(),
            IkError::InvalidSoftness
        );
    }

    #[test]
    fn deterministic_for_same_input() {
        let input = TwoBoneIkInput {
            root: [0.0, 0.0, 0.0],
            target: [1.2, 0.4, -0.3],
            pole: [0.0, 0.0, 1.0],
            upper_length: 1.0,
            lower_length: 0.8,
            limits: TwoBoneIkLimits::default(),
        };
        let a = solve_two_bone(&input).unwrap();
        let b = solve_two_bone(&input).unwrap();
        assert_eq!(a.mid, b.mid);
        assert_eq!(a.end, b.end);
        assert_eq!(a.bend_angle, b.bend_angle);
        assert_eq!(a.root_angle, b.root_angle);
        assert_eq!(a.upper_motor.coefficients(), b.upper_motor.coefficients());
        assert_eq!(a.lower_motor.coefficients(), b.lower_motor.coefficients());
    }

    #[test]
    fn swing_twist_clamp_limits_twist() {
        let limits = SwingTwistLimits {
            twist_axis: [0.0, 0.0, 1.0],
            min_twist: -0.5,
            max_twist: 0.5,
            max_swing: core::f32::consts::PI,
            enabled: true,
        };
        let motor = Motor::rotation([0.0, 0.0, 1.0], 2.0).unwrap();
        let clamped = clamp_swing_twist(motor, &limits).unwrap();
        // twist should be clamped to 0.5
        let q = quat_from_motor(&clamped);
        let axis = [0.0f32, 0.0, 1.0];
        let angle = twist_angle_of(&q, axis);
        assert!((angle - 0.5).abs() < 1e-3, "angle {angle}");
    }

    #[test]
    fn swing_twist_disabled_passthrough() {
        let limits = SwingTwistLimits::default(); // disabled
        let motor = Motor::rotation([0.0, 0.0, 1.0], 2.0).unwrap();
        let out = clamp_swing_twist(motor, &limits).unwrap();
        assert_eq!(out.coefficients(), motor.coefficients());
    }

    #[test]
    fn swing_twist_rejects_bad_axis() {
        let limits = SwingTwistLimits {
            twist_axis: [0.0, 0.0, 0.0],
            enabled: true,
            ..SwingTwistLimits::default()
        };
        assert_eq!(limits.validate().unwrap_err(), IkError::InvalidAxis);
    }

    #[test]
    fn aim_moves_forward_toward_target() {
        let skeleton = SkeletonAsset::from_rest_pose(vec![crate::skeleton::RestJoint {
            name: "root".into(),
            parent: None,
            rest_local: Motor::identity(),
            deform: true,
            socket: false,
            limits: crate::skeleton::JointLimits::default(),
        }])
        .unwrap();
        let mut pose = Pose::new(&skeleton);
        let limits = SwingTwistLimits::default();
        let target = [0.0, 0.0, -5.0];
        apply_aim_to_pose(
            &skeleton,
            &mut pose,
            0,
            target,
            [0.0, 0.0, -1.0],
            &limits,
            1.0,
        )
        .unwrap();
        let world = pose.world()[0];
        let fwd = world.transform_direction([0.0, 0.0, -1.0]).unwrap();
        // forward should point roughly toward target (0,0,-1)
        assert!(fwd[2] < -0.9, "fwd {fwd:?}");
    }

    #[test]
    fn apply_two_bone_to_pose_updates_world() {
        let rest = vec![
            crate::skeleton::RestJoint {
                name: "root".into(),
                parent: None,
                rest_local: Motor::identity(),
                deform: true,
                socket: false,
                limits: crate::skeleton::JointLimits::default(),
            },
            crate::skeleton::RestJoint {
                name: "mid".into(),
                parent: Some(0),
                rest_local: Motor::translation(1.0, 0.0, 0.0).unwrap(),
                deform: true,
                socket: false,
                limits: crate::skeleton::JointLimits::default(),
            },
        ];
        let skeleton = SkeletonAsset::from_rest_pose(rest).unwrap();
        let mut pose = Pose::new(&skeleton);
        let input = TwoBoneIkInput {
            root: [0.0, 0.0, 0.0],
            target: [1.5, 0.0, 0.0],
            pole: [0.0, 1.0, 0.0],
            upper_length: 1.0,
            lower_length: 1.0,
            limits: TwoBoneIkLimits::default(),
        };
        let sol = solve_two_bone(&input).unwrap();
        apply_two_bone_to_pose(&skeleton, &mut pose, 0, 1, &sol, 1.0).unwrap();
        // world of lower joint should be near solution lower motor translation
        let mid_pos = pose.world()[1].apply_point([0.0, 0.0, 0.0]).unwrap();
        assert!((mid_pos[0] - sol.mid[0]).abs() < 1e-3);
        assert!((mid_pos[1] - sol.mid[1]).abs() < 1e-3);
    }

    #[test]
    fn spring_stable_1000_ticks() {
        let mut state = SpringState::default();
        for _ in 0..1000 {
            state.step(1.0, 0.016).unwrap();
        }
        assert!(state.value.is_finite());
        assert!(state.velocity.is_finite());
    }

    #[test]
    fn procedural_override_weight_zero_keeps_original() {
        let skeleton = SkeletonAsset::from_rest_pose(vec![crate::skeleton::RestJoint {
            name: "root".into(),
            parent: None,
            rest_local: Motor::translation(1.0, 0.0, 0.0).unwrap(),
            deform: true,
            socket: false,
            limits: crate::skeleton::JointLimits::default(),
        }])
        .unwrap();
        let mut pose = Pose::new(&skeleton);
        let before = pose.local()[0];
        let proc = Motor::translation(5.0, 0.0, 0.0).unwrap();
        apply_procedural_to_pose(&skeleton, &mut pose, 0, proc, 0.0, IkBlendMode::Override)
            .unwrap();
        assert_eq!(pose.local()[0].coefficients(), before.coefficients());
    }

    #[test]
    fn rejects_invalid_weight() {
        let skeleton = SkeletonAsset::from_rest_pose(vec![crate::skeleton::RestJoint {
            name: "root".into(),
            parent: None,
            rest_local: Motor::identity(),
            deform: true,
            socket: false,
            limits: crate::skeleton::JointLimits::default(),
        }])
        .unwrap();
        let mut pose = Pose::new(&skeleton);
        let err = apply_procedural_to_pose(
            &skeleton,
            &mut pose,
            0,
            Motor::identity(),
            2.0,
            IkBlendMode::Override,
        )
        .unwrap_err();
        assert_eq!(err, IkError::InvalidWeight);
    }
}
