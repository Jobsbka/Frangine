//! Skeleton asset and pose evaluation on PGA3D motors.
//!
//! A [`SkeletonAsset`] is an immutable, validated hierarchy of joints stored in
//! topological order (every parent index is strictly smaller than its child
//! index, and index `0` is the single root). Each joint carries:
//!
//! - `rest_local`: the local rest transform relative to its parent;
//! - `bind_world`: the world-space bind transform (rest pose in world space);
//! - `inv_bind`: the inverse bind transform used by rigid skinning.
//!
//! Transform composition follows [`Motor`] semantics: `a.compose(&b)` applies
//! `b` first and then `a`. Forward kinematics therefore computes
//! `world[i] = world[parent].compose(&local[i])`, and the root uses
//! `world[0] = local[0]`.
//!
//! [`Pose`] is a mutable, preallocated instance state. Its [`Pose::update_world`]
//! runs a single linear pass over the joints in topological order without
//! allocations, recursion, strings, or hash maps. A fixed stack buffer makes
//! the update transactional: if any composition fails, the previous world
//! transforms remain untouched.
//!
//! Joint limits use degrees for Euler angles and the same linear units as motor
//! translations. Limits are inert when `enabled` is `false`, but every bound
//! must always be finite.

use std::fmt;

use crate::ga::{GaError, Motor};

/// Maximum number of joints supported by a skeleton.
///
/// This is the initial bounded limit matching the linear-blend skinning GPU
/// palette size and keeping [`Pose::update_world`] stack usage bounded; it is
/// not an architectural ceiling (larger skeletons can be supported by raising
/// this limit together with a UBO/texture palette backend).
pub const MAX_JOINTS: usize = 256;

/// Maximum joint name length in Unicode scalar values.
pub const MAX_JOINT_NAME_LEN: usize = 128;

/// Current skeleton asset schema version.
pub const SKELETON_VERSION: u32 = 1;

/// Tolerance used for motor unit checks, bind consistency, and inverse bind
/// consistency.
const BIND_TOLERANCE: f32 = 1.0e-3;

/// Per-joint rotation and translation limits.
///
/// Euler limits are expressed in degrees and translation limits use the
/// skeleton's linear units. When `enabled` is `false` the bounds are ignored by
/// consumers, but [`JointLimits::validate`] still requires every bound to be
/// finite. When `enabled` is `true`, each minimum must be less than or equal to
/// its maximum on all three axes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointLimits {
    /// Minimum Euler angles `[x, y, z]` in degrees.
    pub min_euler: [f32; 3],
    /// Maximum Euler angles `[x, y, z]` in degrees.
    pub max_euler: [f32; 3],
    /// Minimum translation `[x, y, z]`.
    pub min_trans: [f32; 3],
    /// Maximum translation `[x, y, z]`.
    pub max_trans: [f32; 3],
    /// Whether rotation and translation limits are enforced.
    pub enabled: bool,
}

impl Default for JointLimits {
    /// Returns disabled limits with zero bounds on every axis.
    fn default() -> Self {
        Self {
            min_euler: [0.0; 3],
            max_euler: [0.0; 3],
            min_trans: [0.0; 3],
            max_trans: [0.0; 3],
            enabled: false,
        }
    }
}

impl JointLimits {
    /// Validate that all bounds are finite and, when enabled, that `min <= max`
    /// on every axis.
    ///
    /// Standalone validation has no joint index context, so a failure reports
    /// [`SkeletonError::InvalidLimits`] with `joint: 0`. [`SkeletonAsset`]
    /// validation replaces that index with the offending joint index.
    pub fn validate(&self) -> Result<(), SkeletonError> {
        let all_finite = self
            .min_euler
            .iter()
            .chain(self.max_euler.iter())
            .chain(self.min_trans.iter())
            .chain(self.max_trans.iter())
            .all(|value| value.is_finite());
        if !all_finite {
            return Err(SkeletonError::InvalidLimits { joint: 0 });
        }
        if self.enabled
            && (!bounds_ordered(&self.min_euler, &self.max_euler)
                || !bounds_ordered(&self.min_trans, &self.max_trans))
        {
            return Err(SkeletonError::InvalidLimits { joint: 0 });
        }
        Ok(())
    }

    /// Return `true` when [`Self::validate`] succeeds.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.validate().is_ok()
    }
}

fn bounds_ordered(min: &[f32; 3], max: &[f32; 3]) -> bool {
    min.iter().zip(max.iter()).all(|(low, high)| *low <= *high)
}

/// A joint in a [`SkeletonAsset`].
#[derive(Clone, Debug, PartialEq)]
pub struct Joint {
    /// Unique non-empty joint name, at most [`MAX_JOINT_NAME_LEN`] characters.
    pub name: String,
    /// Parent joint index; only joint `0` may have `None`.
    pub parent: Option<u16>,
    /// Local rest transform relative to the parent joint.
    pub rest_local: Motor,
    /// World-space bind transform in the rest pose.
    pub bind_world: Motor,
    /// Inverse bind transform (`bind_world * inv_bind ~= identity`).
    pub inv_bind: Motor,
    /// Whether the joint participates in skinning deformation.
    pub deform: bool,
    /// Whether the joint is a socket/attachment point.
    pub socket: bool,
    /// Optional rotation/translation limits.
    pub limits: JointLimits,
}

/// Rest-pose joint description used by [`SkeletonAsset::from_rest_pose`].
///
/// Bind transforms are derived by forward kinematics from `rest_local`;
/// `inv_bind` is the inverse of the resulting bind transform.
#[derive(Clone, Debug, PartialEq)]
pub struct RestJoint {
    /// Unique non-empty joint name, at most [`MAX_JOINT_NAME_LEN`] characters.
    pub name: String,
    /// Parent joint index; only joint `0` may have `None`.
    pub parent: Option<u16>,
    /// Local rest transform relative to the parent joint.
    pub rest_local: Motor,
    /// Whether the joint participates in skinning deformation.
    pub deform: bool,
    /// Whether the joint is a socket/attachment point.
    pub socket: bool,
    /// Optional rotation/translation limits.
    pub limits: JointLimits,
}

/// Typed errors returned by skeleton and pose operations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SkeletonError {
    /// A skeleton must contain at least one joint.
    EmptySkeleton,
    /// The joint count exceeds [`MAX_JOINTS`].
    TooManyJoints,
    /// A joint has an invalid parent: index `0` must be a root, and every
    /// other joint must reference a parent index strictly smaller than itself.
    InvalidParent {
        /// Zero-based index of the offending joint.
        joint: usize,
        /// Offending parent index.
        parent: u16,
    },
    /// A non-root joint has no parent (a second root).
    MultipleRoots,
    /// A joint name is empty or contains only whitespace.
    EmptyName {
        /// Zero-based index of the offending joint.
        joint: usize,
    },
    /// A joint name exceeds [`MAX_JOINT_NAME_LEN`] characters.
    NameTooLong {
        /// Zero-based index of the offending joint.
        joint: usize,
        /// Name length in Unicode scalar values.
        len: usize,
    },
    /// A joint name contains a control character.
    InvalidName {
        /// Zero-based index of the offending joint.
        joint: usize,
    },
    /// Two joints share the same name.
    DuplicateName {
        /// Zero-based index of the duplicate joint.
        joint: usize,
        /// Zero-based index of the first joint with that name.
        original: usize,
    },
    /// A joint has non-finite or inverted limits.
    InvalidLimits {
        /// Zero-based index of the offending joint.
        joint: usize,
    },
    /// A joint transform is non-finite or is not a unit motor.
    InvalidMotor {
        /// Zero-based index of the offending joint.
        joint: usize,
    },
    /// `bind_world` disagrees with forward kinematics from `rest_local`.
    InconsistentBind {
        /// Zero-based index of the offending joint.
        joint: usize,
    },
    /// `bind_world * inv_bind` is not close to the identity motor.
    InconsistentInverseBind {
        /// Zero-based index of the offending joint.
        joint: usize,
    },
    /// A pose buffer does not match the skeleton joint count.
    LengthMismatch,
    /// A joint index is outside the pose/local buffer bounds.
    InvalidIndex {
        /// Requested out-of-range index.
        index: usize,
        /// Current buffer length.
        len: usize,
    },
    /// The asset version is not [`SKELETON_VERSION`].
    UnsupportedVersion {
        /// Unsupported version value.
        version: u32,
    },
    /// Underlying geometric algebra operation failed.
    Ga(GaError),
}

impl fmt::Display for SkeletonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySkeleton => f.write_str("skeleton must contain at least one joint"),
            Self::TooManyJoints => {
                write!(f, "skeleton exceeds maximum of {MAX_JOINTS} joints")
            }
            Self::InvalidParent { joint, parent } => {
                write!(f, "joint {joint} has invalid parent {parent}")
            }
            Self::MultipleRoots => {
                f.write_str("skeleton must have exactly one root joint at index 0")
            }
            Self::EmptyName { joint } => {
                write!(f, "joint {joint} name must not be empty")
            }
            Self::NameTooLong { joint, len } => write!(
                f,
                "joint {joint} name has {len} characters; maximum is {MAX_JOINT_NAME_LEN}"
            ),
            Self::InvalidName { joint } => {
                write!(f, "joint {joint} name contains control characters")
            }
            Self::DuplicateName { joint, original } => {
                write!(f, "joint {joint} name duplicates joint {original}")
            }
            Self::InvalidLimits { joint } => {
                write!(f, "joint {joint} has invalid joint limits")
            }
            Self::InvalidMotor { joint } => {
                write!(f, "joint {joint} has a non-finite or non-unit motor")
            }
            Self::InconsistentBind { joint } => {
                write!(
                    f,
                    "joint {joint} bind transform is inconsistent with rest FK"
                )
            }
            Self::InconsistentInverseBind { joint } => write!(
                f,
                "joint {joint} inverse bind transform is inconsistent with bind transform"
            ),
            Self::LengthMismatch => f.write_str("pose length does not match skeleton joint count"),
            Self::InvalidIndex { index, len } => {
                write!(f, "joint index {index} is out of range for {len} joints")
            }
            Self::UnsupportedVersion { version } => {
                write!(f, "unsupported skeleton version {version}")
            }
            Self::Ga(error) => write!(f, "skeleton geometric algebra error: {error}"),
        }
    }
}

impl std::error::Error for SkeletonError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Ga(error) => Some(error),
            _ => None,
        }
    }
}

impl From<GaError> for SkeletonError {
    fn from(error: GaError) -> Self {
        Self::Ga(error)
    }
}

/// Immutable, validated skeleton asset.
///
/// Invariants enforced by constructors and [`Self::validate`]:
///
/// - `1..=MAX_JOINTS` joints in topological order;
/// - joint `0` is the single root (`parent == None`), every other joint has
///   `parent == Some(p)` with `p < index`;
/// - names are non-empty, at most [`MAX_JOINT_NAME_LEN`] characters, contain no
///   control characters, and are unique;
/// - limits are valid;
/// - `rest_local`, `bind_world`, and `inv_bind` are finite unit motors;
/// - `bind_world` agrees with forward kinematics of `rest_local` within
///   `BIND_TOLERANCE`;
/// - `bind_world * inv_bind` is within `BIND_TOLERANCE` of the identity.
#[derive(Clone, Debug, PartialEq)]
pub struct SkeletonAsset {
    joints: Vec<Joint>,
    version: u32,
}

impl SkeletonAsset {
    /// Validate `joints` and build a skeleton asset with the current version.
    ///
    /// No partial asset is returned on failure.
    pub fn new(joints: Vec<Joint>) -> Result<Self, SkeletonError> {
        validate_joints(&joints)?;
        Ok(Self {
            joints,
            version: SKELETON_VERSION,
        })
    }

    /// Build a skeleton from rest-pose joints, deriving bind transforms.
    ///
    /// `bind_world` is computed by forward kinematics from `rest_local`, and
    /// `inv_bind` is `bind_world.inverse()`. The resulting joints pass the same
    /// validation as [`Self::new`].
    pub fn from_rest_pose(rest_joints: Vec<RestJoint>) -> Result<Self, SkeletonError> {
        if rest_joints.is_empty() {
            return Err(SkeletonError::EmptySkeleton);
        }
        if rest_joints.len() > MAX_JOINTS {
            return Err(SkeletonError::TooManyJoints);
        }
        let mut joints: Vec<Joint> = Vec::with_capacity(rest_joints.len());
        for (index, rest) in rest_joints.into_iter().enumerate() {
            let RestJoint {
                name,
                parent,
                rest_local,
                deform,
                socket,
                limits,
            } = rest;
            let bind_world = match parent {
                None => {
                    if index != 0 {
                        return Err(SkeletonError::MultipleRoots);
                    }
                    rest_local
                }
                Some(parent_index) => {
                    let parent_slot = parent_index as usize;
                    if parent_slot >= index {
                        return Err(SkeletonError::InvalidParent {
                            joint: index,
                            parent: parent_index,
                        });
                    }
                    let parent_joint =
                        joints
                            .get(parent_slot)
                            .ok_or(SkeletonError::InvalidParent {
                                joint: index,
                                parent: parent_index,
                            })?;
                    parent_joint.bind_world.compose(&rest_local)?
                }
            };
            let inv_bind = bind_world.inverse()?;
            joints.push(Joint {
                name,
                parent,
                rest_local,
                bind_world,
                inv_bind,
                deform,
                socket,
                limits,
            });
        }
        Self::new(joints)
    }

    /// Borrow all joints in topological order.
    #[must_use]
    pub fn joints(&self) -> &[Joint] {
        &self.joints
    }

    /// Borrow a joint by index, or `None` when out of range.
    #[must_use]
    pub fn joint(&self, index: usize) -> Option<&Joint> {
        self.joints.get(index)
    }

    /// Number of joints.
    #[must_use]
    pub fn len(&self) -> usize {
        self.joints.len()
    }

    /// Return `true` when the skeleton has no joints.
    ///
    /// Validated skeletons always contain at least one joint, so this is
    /// always `false` for values produced by safe constructors.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.joints.is_empty()
    }

    /// Schema version of the skeleton asset.
    #[must_use]
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Find a joint index by exact name.
    ///
    /// This is a linear `O(n)` scan intended for import and debugging, not for
    /// per-frame evaluation.
    #[must_use]
    pub fn find_joint(&self, name: &str) -> Option<u16> {
        let index = self.joints.iter().position(|joint| joint.name == name)?;
        u16::try_from(index).ok()
    }

    /// Borrow the root joint (index `0`).
    ///
    /// Validated skeletons always contain at least one joint.
    #[must_use]
    pub fn root(&self) -> &Joint {
        &self.joints[0]
    }

    /// Re-run all invariant checks on this asset.
    pub fn validate(&self) -> Result<(), SkeletonError> {
        if self.version != SKELETON_VERSION {
            return Err(SkeletonError::UnsupportedVersion {
                version: self.version,
            });
        }
        validate_joints(&self.joints)
    }
}

fn validate_joints(joints: &[Joint]) -> Result<(), SkeletonError> {
    if joints.is_empty() {
        return Err(SkeletonError::EmptySkeleton);
    }
    if joints.len() > MAX_JOINTS {
        return Err(SkeletonError::TooManyJoints);
    }
    for (index, joint) in joints.iter().enumerate() {
        match joint.parent {
            None => {
                if index != 0 {
                    return Err(SkeletonError::MultipleRoots);
                }
            }
            Some(parent) => {
                let parent_slot = parent as usize;
                if index == 0 || parent_slot >= index {
                    return Err(SkeletonError::InvalidParent {
                        joint: index,
                        parent,
                    });
                }
            }
        }
        validate_name(joints, index, &joint.name)?;
        if joint.limits.validate().is_err() {
            return Err(SkeletonError::InvalidLimits { joint: index });
        }
        validate_motor(&joint.rest_local)
            .map_err(|_| SkeletonError::InvalidMotor { joint: index })?;
        validate_motor(&joint.bind_world)
            .map_err(|_| SkeletonError::InvalidMotor { joint: index })?;
        validate_motor(&joint.inv_bind)
            .map_err(|_| SkeletonError::InvalidMotor { joint: index })?;
    }
    let identity = Motor::identity();
    for (index, joint) in joints.iter().enumerate() {
        let expected = match joint.parent {
            None => joint.rest_local,
            Some(parent) => {
                let parent_joint =
                    joints
                        .get(parent as usize)
                        .ok_or(SkeletonError::InvalidParent {
                            joint: index,
                            parent,
                        })?;
                parent_joint.bind_world.compose(&joint.rest_local)?
            }
        };
        if !joint.bind_world.approx_eq(&expected, BIND_TOLERANCE) {
            return Err(SkeletonError::InconsistentBind { joint: index });
        }
        let combined = joint.bind_world.compose(&joint.inv_bind)?;
        if !combined.approx_eq(&identity, BIND_TOLERANCE) {
            return Err(SkeletonError::InconsistentInverseBind { joint: index });
        }
    }
    Ok(())
}

fn validate_name(joints: &[Joint], index: usize, name: &str) -> Result<(), SkeletonError> {
    if name.trim().is_empty() {
        return Err(SkeletonError::EmptyName { joint: index });
    }
    let len = name.chars().count();
    if len > MAX_JOINT_NAME_LEN {
        return Err(SkeletonError::NameTooLong { joint: index, len });
    }
    if name.chars().any(char::is_control) {
        return Err(SkeletonError::InvalidName { joint: index });
    }
    for (previous_index, previous) in joints.iter().take(index).enumerate() {
        if previous.name == name {
            return Err(SkeletonError::DuplicateName {
                joint: index,
                original: previous_index,
            });
        }
    }
    Ok(())
}

fn validate_motor(motor: &Motor) -> Result<(), SkeletonError> {
    if !motor.multivector().is_finite() {
        return Err(SkeletonError::Ga(GaError::NonFinite));
    }
    let product = motor
        .multivector()
        .geometric_product(motor.reverse().multivector())?;
    let identity = Motor::identity();
    if !product.approx_eq(identity.multivector(), BIND_TOLERANCE) {
        return Err(SkeletonError::Ga(GaError::InvalidMotor));
    }
    Ok(())
}

/// Mutable, preallocated animation pose for a [`SkeletonAsset`].
///
/// The local and world buffers are allocated once by [`Pose::new`] with exactly
/// `skeleton.len()` entries. Frame evaluation through [`Pose::update_world`]
/// performs no heap allocations. `morph_weights` is reserved for future morph
/// support and is empty in the current version.
#[derive(Clone, Debug, PartialEq)]
pub struct Pose {
    local: Vec<Motor>,
    world: Vec<Motor>,
    morph_weights: Vec<f32>,
}

impl Pose {
    /// Allocate a pose matching `skeleton`, initialized to the rest pose.
    ///
    /// `local` receives each joint's `rest_local`; `world` receives each
    /// joint's validated `bind_world`. No allocations occur during later
    /// [`Self::update_world`] calls.
    #[must_use]
    pub fn new(skeleton: &SkeletonAsset) -> Self {
        let mut local = Vec::with_capacity(skeleton.len());
        let mut world = Vec::with_capacity(skeleton.len());
        for joint in &skeleton.joints {
            local.push(joint.rest_local);
            world.push(joint.bind_world);
        }
        Self {
            local,
            world,
            morph_weights: Vec::new(),
        }
    }

    /// Reset all local transforms to the skeleton rest pose and recompute world
    /// transforms.
    ///
    /// Returns [`SkeletonError::LengthMismatch`] when the pose buffers do not
    /// match the skeleton length, without modifying the pose. A failure during
    /// world recomputation restores the previous local transforms, leaving the
    /// pose unchanged.
    pub fn reset_to_rest(&mut self, skeleton: &SkeletonAsset) -> Result<(), SkeletonError> {
        let len = skeleton.len();
        if self.local.len() != len || self.world.len() != len {
            return Err(SkeletonError::LengthMismatch);
        }
        if len > MAX_JOINTS {
            return Err(SkeletonError::TooManyJoints);
        }
        let mut previous = [Motor::identity(); MAX_JOINTS];
        for (index, slot) in previous.iter_mut().take(len).enumerate() {
            if let Some(motor) = self.local.get(index) {
                *slot = *motor;
            }
        }
        for (index, joint) in skeleton.joints.iter().enumerate() {
            if let Some(slot) = self.local.get_mut(index) {
                *slot = joint.rest_local;
            }
        }
        if let Err(error) = self.update_world(skeleton) {
            for (index, slot) in previous.iter().take(len).enumerate() {
                if let Some(destination) = self.local.get_mut(index) {
                    *destination = *slot;
                }
            }
            return Err(error);
        }
        Ok(())
    }

    /// Evaluate forward kinematics in one linear topological pass.
    ///
    /// For every joint:
    ///
    /// ```text
    /// world[i] = match parent {
    ///     None => local[i],
    ///     Some(p) => world[p].compose(&local[i]),
    /// }
    /// ```
    ///
    /// Lengths are checked before any mutation. The result is staged in a
    /// fixed stack buffer and committed only after the entire pass succeeds, so
    /// an error leaves `world` unchanged. This function performs no heap
    /// allocations, no recursion, and no string or hash-map operations, and it
    /// is deterministic bit-for-bit for identical inputs.
    pub fn update_world(&mut self, skeleton: &SkeletonAsset) -> Result<(), SkeletonError> {
        let joints = &skeleton.joints;
        let len = joints.len();
        if self.local.len() != len || self.world.len() != len {
            return Err(SkeletonError::LengthMismatch);
        }
        if len > MAX_JOINTS {
            return Err(SkeletonError::TooManyJoints);
        }
        let mut buffer = [Motor::identity(); MAX_JOINTS];
        for (index, joint) in joints.iter().enumerate() {
            let local = self
                .local
                .get(index)
                .copied()
                .ok_or(SkeletonError::LengthMismatch)?;
            let world =
                match joint.parent {
                    None => {
                        if index != 0 {
                            return Err(SkeletonError::MultipleRoots);
                        }
                        local
                    }
                    Some(parent) => {
                        let parent_slot = parent as usize;
                        if index == 0 || parent_slot >= index {
                            return Err(SkeletonError::InvalidParent {
                                joint: index,
                                parent,
                            });
                        }
                        let parent_world = buffer.get(parent_slot).copied().ok_or(
                            SkeletonError::InvalidParent {
                                joint: index,
                                parent,
                            },
                        )?;
                        parent_world.compose(&local)?
                    }
                };
            let slot = buffer.get_mut(index).ok_or(SkeletonError::LengthMismatch)?;
            *slot = world;
        }
        self.world.copy_from_slice(&buffer[..len]);
        Ok(())
    }

    /// Borrow the local transforms.
    #[must_use]
    pub fn local(&self) -> &[Motor] {
        &self.local
    }

    /// Mutably borrow the local transforms.
    ///
    /// This raw accessor performs no bounds checks on individual joints; call
    /// [`Self::update_world`] after editing to refresh `world`.
    pub fn local_mut(&mut self) -> &mut [Motor] {
        &mut self.local
    }

    /// Set one local transform by index.
    ///
    /// Returns [`SkeletonError::InvalidIndex`] when `index` is out of range,
    /// leaving the pose unchanged.
    pub fn set_local(&mut self, index: usize, motor: Motor) -> Result<(), SkeletonError> {
        if !motor.multivector().is_finite() {
            return Err(SkeletonError::Ga(GaError::NonFinite));
        }
        let len = self.local.len();
        let slot = self
            .local
            .get_mut(index)
            .ok_or(SkeletonError::InvalidIndex { index, len })?;
        *slot = motor;
        Ok(())
    }

    /// Borrow the evaluated world transforms.
    #[must_use]
    pub fn world(&self) -> &[Motor] {
        &self.world
    }

    /// Borrow one world transform by index, or `None` when out of range.
    #[must_use]
    pub fn world_joint(&self, index: usize) -> Option<&Motor> {
        self.world.get(index)
    }

    /// Borrow the reserved morph weight buffer (empty in the current version).
    #[must_use]
    pub fn morph_weights(&self) -> &[f32] {
        &self.morph_weights
    }

    /// Mutably borrow the reserved morph weight buffer (empty in the current
    /// version).
    pub fn morph_weights_mut(&mut self) -> &mut [f32] {
        &mut self.morph_weights
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;
    use std::f32::consts::FRAC_PI_2;

    const TOL: f32 = 1.0e-4;

    fn translation(x: f32, y: f32, z: f32) -> Motor {
        Motor::translation(x, y, z).unwrap()
    }

    fn rotation(axis: [f32; 3], angle: f32) -> Motor {
        Motor::rotation(axis, angle).unwrap()
    }

    fn transform(axis: [f32; 3], angle: f32, offset: [f32; 3]) -> Motor {
        Motor::from_axis_angle(axis, angle, offset).unwrap()
    }

    fn compose(lhs: &Motor, rhs: &Motor) -> Motor {
        lhs.compose(rhs).unwrap()
    }

    fn rest_joint(name: &str, parent: Option<u16>, rest_local: Motor) -> RestJoint {
        RestJoint {
            name: name.to_owned(),
            parent,
            rest_local,
            deform: true,
            socket: false,
            limits: JointLimits::default(),
        }
    }

    fn joint(name: &str, parent: Option<u16>) -> Joint {
        Joint {
            name: name.to_owned(),
            parent,
            rest_local: Motor::identity(),
            bind_world: Motor::identity(),
            inv_bind: Motor::identity(),
            deform: true,
            socket: false,
            limits: JointLimits::default(),
        }
    }

    fn sample_rest_joints() -> Vec<RestJoint> {
        let mut joints = vec![
            rest_joint(
                "root",
                None,
                transform([0.0, 1.0, 0.0], 0.4, [1.0, 2.0, 3.0]),
            ),
            rest_joint(
                "mid",
                Some(0),
                transform([0.0, 0.0, 1.0], 0.75, [0.5, -1.0, 0.25]),
            ),
            rest_joint(
                "end",
                Some(1),
                transform([1.0, 0.0, 0.0], -0.5, [0.0, 2.0, -0.5]),
            ),
        ];
        joints[0].deform = false;
        joints[1].limits = JointLimits {
            min_euler: [-90.0, -45.0, -30.0],
            max_euler: [90.0, 45.0, 30.0],
            min_trans: [-1.0, -1.0, -1.0],
            max_trans: [1.0, 1.0, 1.0],
            enabled: true,
        };
        joints[2].socket = true;
        joints
    }

    fn sample_skeleton() -> SkeletonAsset {
        SkeletonAsset::from_rest_pose(sample_rest_joints()).unwrap()
    }

    fn identity_chain(count: usize) -> Vec<RestJoint> {
        (0..count)
            .map(|index| {
                rest_joint(
                    &format!("j{index}"),
                    if index == 0 {
                        None
                    } else {
                        Some((index - 1) as u16)
                    },
                    Motor::identity(),
                )
            })
            .collect()
    }

    fn assert_point(actual: [f32; 3], expected: [f32; 3], tolerance: f32) {
        for axis in 0..3 {
            assert!(
                (actual[axis] - expected[axis]).abs() <= tolerance,
                "axis {axis}: actual {actual:?}, expected {expected:?}"
            );
        }
    }

    #[test]
    fn rest_pose_builds_consistent_three_level_hierarchy() {
        let rest = sample_rest_joints();
        let skeleton = SkeletonAsset::from_rest_pose(rest.clone()).unwrap();
        assert_eq!(skeleton.len(), 3);
        assert!(!skeleton.is_empty());
        assert_eq!(skeleton.version(), SKELETON_VERSION);
        assert_eq!(skeleton.root().name, "root");
        assert_eq!(skeleton.find_joint("root"), Some(0));
        assert_eq!(skeleton.find_joint("mid"), Some(1));
        assert_eq!(skeleton.find_joint("end"), Some(2));
        assert_eq!(skeleton.find_joint("missing"), None);
        assert!(skeleton.joint(2).is_some());
        assert!(skeleton.joint(3).is_none());
        assert_eq!(skeleton.joints().len(), 3);
        assert_eq!(skeleton.validate(), Ok(()));
        assert!(skeleton.joints()[1].limits.enabled);
        assert!(skeleton.joints()[2].socket);

        let root = &skeleton.joints()[0];
        assert!(root.bind_world.approx_eq(&root.rest_local, TOL));
        let mid_expected = compose(&root.bind_world, &rest[1].rest_local);
        assert!(skeleton.joints()[1]
            .bind_world
            .approx_eq(&mid_expected, TOL));
        let end_expected = compose(&skeleton.joints()[1].bind_world, &rest[2].rest_local);
        assert!(skeleton.joints()[2]
            .bind_world
            .approx_eq(&end_expected, TOL));

        let identity = Motor::identity();
        for item in skeleton.joints() {
            let product = compose(&item.bind_world, &item.inv_bind);
            assert!(product.approx_eq(&identity, TOL));
        }

        let rebuilt = SkeletonAsset::from_rest_pose(rest).unwrap();
        assert_eq!(skeleton, rebuilt);
        let cloned = skeleton.clone();
        assert_eq!(cloned, skeleton);
        let direct = SkeletonAsset::new(skeleton.joints().to_vec()).unwrap();
        assert_eq!(direct, skeleton);
    }

    #[test]
    fn pose_rest_and_reset_match_bind_world() {
        let skeleton = sample_skeleton();
        let mut pose = Pose::new(&skeleton);
        assert_eq!(pose.local().len(), 3);
        assert_eq!(pose.world().len(), 3);
        assert!(pose.morph_weights().is_empty());
        assert!(pose.morph_weights_mut().is_empty());
        for (index, item) in skeleton.joints().iter().enumerate() {
            assert_eq!(pose.local()[index], item.rest_local);
            assert_eq!(pose.world()[index], item.bind_world);
            assert_eq!(pose.world_joint(index), Some(&item.bind_world));
        }
        assert!(pose.world_joint(3).is_none());

        pose.set_local(1, translation(4.0, 0.0, 0.0)).unwrap();
        pose.update_world(&skeleton).unwrap();
        assert_ne!(pose.world()[1], skeleton.joints()[1].bind_world);
        pose.reset_to_rest(&skeleton).unwrap();
        for (index, item) in skeleton.joints().iter().enumerate() {
            assert_eq!(pose.local()[index], item.rest_local);
            assert_eq!(pose.world()[index], item.bind_world);
        }
    }

    #[test]
    fn pose_local_changes_propagate_to_subtree() {
        let skeleton = sample_skeleton();
        let rest_locals: Vec<Motor> = skeleton
            .joints()
            .iter()
            .map(|item| item.rest_local)
            .collect();
        let mut pose = Pose::new(&skeleton);
        let new_mid = transform([0.0, 0.0, 1.0], 1.1, [0.25, 0.5, -0.75]);
        pose.set_local(1, new_mid).unwrap();
        pose.update_world(&skeleton).unwrap();

        let root_world = skeleton.joints()[0].bind_world;
        let expected_mid = compose(&root_world, &new_mid);
        let expected_end = compose(&expected_mid, &rest_locals[2]);
        assert_eq!(pose.world()[0], root_world);
        assert!(pose.world()[1].approx_eq(&expected_mid, TOL));
        assert!(pose.world()[2].approx_eq(&expected_end, TOL));
        assert!(!pose.world()[2].approx_eq(&skeleton.joints()[2].bind_world, 1.0e-2));

        let new_root = transform([0.0, 1.0, 0.0], -0.6, [2.0, -1.0, 0.5]);
        pose.set_local(0, new_root).unwrap();
        pose.update_world(&skeleton).unwrap();
        let expected_mid_from_root = compose(&new_root, &new_mid);
        let expected_end_from_root = compose(&expected_mid_from_root, &rest_locals[2]);
        assert!(pose.world()[1].approx_eq(&expected_mid_from_root, TOL));
        assert!(pose.world()[2].approx_eq(&expected_end_from_root, TOL));

        let point = [0.3, -0.7, 1.2];
        let actual_point = pose.world()[2].apply_point(point).unwrap();
        let expected_point = expected_end_from_root.apply_point(point).unwrap();
        assert_point(actual_point, expected_point, TOL);

        let first = pose.world().to_vec();
        pose.update_world(&skeleton).unwrap();
        assert_eq!(pose.world(), first.as_slice());
    }

    #[test]
    fn golden_fk_point_transform() {
        let rest = vec![
            rest_joint("root", None, Motor::identity()),
            rest_joint("mid", Some(0), rotation([0.0, 0.0, 1.0], FRAC_PI_2)),
            rest_joint("end", Some(1), translation(1.0, 0.0, 0.0)),
        ];
        let skeleton = SkeletonAsset::from_rest_pose(rest).unwrap();
        let mut pose = Pose::new(&skeleton);
        pose.reset_to_rest(&skeleton).unwrap();
        let origin = [0.0, 0.0, 0.0];
        let rest_point = pose.world_joint(2).unwrap().apply_point(origin).unwrap();
        assert_point(rest_point, [0.0, 1.0, 0.0], TOL);

        pose.set_local(2, translation(0.0, 2.0, 0.0)).unwrap();
        pose.update_world(&skeleton).unwrap();
        let moved_point = pose.world_joint(2).unwrap().apply_point(origin).unwrap();
        assert_point(moved_point, [-2.0, 0.0, 0.0], TOL);

        pose.set_local(0, translation(10.0, -3.0, 0.5)).unwrap();
        pose.update_world(&skeleton).unwrap();
        let root_point = pose.world_joint(2).unwrap().apply_point(origin).unwrap();
        assert_point(root_point, [8.0, -3.0, 0.5], TOL);
    }

    #[test]
    fn repeated_fk_is_finite_and_stable() {
        let skeleton = sample_skeleton();
        let mut pose = Pose::new(&skeleton);
        for step in 0..1000u32 {
            let time = step as f32 * 0.01;
            let root = transform(
                [0.0, 1.0, 0.0],
                time * 0.3,
                [time.sin() * 0.1, 0.0, time.cos() * 0.1],
            );
            let mid = transform([0.0, 0.0, 1.0], time * 0.7, [0.5, time.sin() * 0.2, 0.0]);
            let end = transform([1.0, 0.0, 0.0], -time * 0.5, [0.0, 1.0, time.cos() * 0.2]);
            pose.set_local(0, root).unwrap();
            pose.set_local(1, mid).unwrap();
            pose.set_local(2, end).unwrap();
            pose.update_world(&skeleton).unwrap();
            let expected_end = compose(&compose(&root, &mid), &end);
            for motor in pose.world() {
                assert!(motor.multivector().is_finite());
            }
            assert!(pose.world()[2].approx_eq(&expected_end, TOL));
        }
    }

    /// Deterministic fold of evaluated world motors into a hash. Pure arithmetic
    /// on bit patterns: no clocks, no heap, no hash maps, bit-for-bit stable for
    /// identical inputs. Used by the benchmark-smoke test below.
    #[must_use]
    fn fold_world_hash(pose: &Pose) -> u64 {
        let mut hash: u64 = 0x_cbf2_9ce4_8422_2325;
        for motor in pose.world() {
            for &coeff in motor.coefficients() {
                hash ^= u64::from(coeff.to_bits());
                hash = hash.wrapping_mul(0x0100_0000_01b3);
            }
        }
        hash
    }

    /// Runs `steps` forward-kinematics evaluations over animated locals and
    /// folds every intermediate world pose into one hash.
    #[must_use]
    fn animated_fk_hash(skeleton: &SkeletonAsset, steps: u32) -> u64 {
        let mut pose = Pose::new(skeleton);
        let mut hash = 0u64;
        for step in 0..steps {
            let time = step as f32 * 0.01;
            let root = transform(
                [0.0, 1.0, 0.0],
                time * 0.3,
                [time.sin() * 0.1, 0.0, time.cos() * 0.1],
            );
            let mid = transform([0.0, 0.0, 1.0], time * 0.7, [0.5, time.sin() * 0.2, 0.0]);
            let end = transform([1.0, 0.0, 0.0], -time * 0.5, [0.0, 1.0, time.cos() * 0.2]);
            pose.set_local(0, root).unwrap();
            pose.set_local(1, mid).unwrap();
            pose.set_local(2, end).unwrap();
            pose.update_world(skeleton).unwrap();
            hash ^= fold_world_hash(&pose).wrapping_add(u64::from(step));
        }
        hash
    }

    #[test]
    fn fk_update_world_is_deterministic_and_finite_benchmark_smoke() {
        let skeleton = sample_skeleton();
        let first_hash = animated_fk_hash(&skeleton, 1_000);
        let repeated_hash = animated_fk_hash(&skeleton, 1_000);
        assert_eq!(repeated_hash, first_hash);

        let mut probe = Pose::new(&skeleton);
        for step in 0..100u32 {
            let time = step as f32 * 0.01;
            probe
                .set_local(0, transform([0.0, 1.0, 0.0], time * 0.3, [0.0, 0.0, 0.0]))
                .unwrap();
            probe.update_world(&skeleton).unwrap();
            assert!(probe
                .world()
                .iter()
                .all(|motor| motor.multivector().is_finite()));
        }
    }

    #[test]
    fn rejects_invalid_sizes() {
        assert_eq!(
            SkeletonAsset::new(Vec::new()),
            Err(SkeletonError::EmptySkeleton)
        );
        assert_eq!(
            SkeletonAsset::from_rest_pose(Vec::new()),
            Err(SkeletonError::EmptySkeleton)
        );
        let maximum = SkeletonAsset::from_rest_pose(identity_chain(MAX_JOINTS)).unwrap();
        assert_eq!(maximum.len(), MAX_JOINTS);
        assert_eq!(
            SkeletonAsset::from_rest_pose(identity_chain(MAX_JOINTS + 1)),
            Err(SkeletonError::TooManyJoints)
        );
        let too_many_joints: Vec<Joint> = (0..=MAX_JOINTS)
            .map(|index| {
                joint(
                    &format!("n{index}"),
                    if index == 0 {
                        None
                    } else {
                        Some((index - 1) as u16)
                    },
                )
            })
            .collect();
        assert_eq!(
            SkeletonAsset::new(too_many_joints),
            Err(SkeletonError::TooManyJoints)
        );
    }

    #[test]
    fn accepts_exactly_max_joints_and_rejects_one_more() {
        let maximum = SkeletonAsset::from_rest_pose(identity_chain(MAX_JOINTS)).unwrap();
        assert_eq!(maximum.len(), MAX_JOINTS);
        assert_eq!(
            SkeletonAsset::from_rest_pose(identity_chain(MAX_JOINTS + 1)),
            Err(SkeletonError::TooManyJoints)
        );
        // A >64 chain must pass now that the limit is 256.
        let large = SkeletonAsset::from_rest_pose(identity_chain(128)).unwrap();
        assert_eq!(large.len(), 128);
        let mut pose = Pose::new(&large);
        pose.update_world(&large).unwrap();
        assert_eq!(pose.world().len(), 128);
    }

    #[test]
    fn rejects_invalid_parents() {
        assert_eq!(
            SkeletonAsset::from_rest_pose(vec![rest_joint("root", Some(0), Motor::identity())]),
            Err(SkeletonError::InvalidParent {
                joint: 0,
                parent: 0
            })
        );
        assert_eq!(
            SkeletonAsset::from_rest_pose(vec![
                rest_joint("root", None, Motor::identity()),
                rest_joint("child", Some(2), Motor::identity()),
            ]),
            Err(SkeletonError::InvalidParent {
                joint: 1,
                parent: 2
            })
        );
        assert_eq!(
            SkeletonAsset::from_rest_pose(vec![
                rest_joint("root", None, Motor::identity()),
                rest_joint("child", Some(u16::MAX), Motor::identity()),
            ]),
            Err(SkeletonError::InvalidParent {
                joint: 1,
                parent: u16::MAX
            })
        );
        assert_eq!(
            SkeletonAsset::from_rest_pose(vec![
                rest_joint("root", None, Motor::identity()),
                rest_joint("other", None, Motor::identity()),
            ]),
            Err(SkeletonError::MultipleRoots)
        );
        assert_eq!(
            SkeletonAsset::new(vec![joint("root", None), joint("self", Some(1))]),
            Err(SkeletonError::InvalidParent {
                joint: 1,
                parent: 1
            })
        );
        assert_eq!(
            SkeletonAsset::new(vec![
                joint("root", None),
                joint("child", Some(0)),
                joint("cycle", Some(2)),
            ]),
            Err(SkeletonError::InvalidParent {
                joint: 2,
                parent: 2
            })
        );
    }

    #[test]
    fn rejects_invalid_names() {
        assert_eq!(
            SkeletonAsset::new(vec![joint("", None)]),
            Err(SkeletonError::EmptyName { joint: 0 })
        );
        assert_eq!(
            SkeletonAsset::new(vec![joint("   ", None)]),
            Err(SkeletonError::EmptyName { joint: 0 })
        );
        let too_long = "a".repeat(MAX_JOINT_NAME_LEN + 1);
        assert_eq!(
            SkeletonAsset::new(vec![joint(&too_long, None)]),
            Err(SkeletonError::NameTooLong {
                joint: 0,
                len: MAX_JOINT_NAME_LEN + 1
            })
        );
        let maximum = "a".repeat(MAX_JOINT_NAME_LEN);
        assert!(SkeletonAsset::new(vec![joint(&maximum, None)]).is_ok());
        assert_eq!(
            SkeletonAsset::new(vec![joint("bad\nname", None)]),
            Err(SkeletonError::InvalidName { joint: 0 })
        );
        assert_eq!(
            SkeletonAsset::new(vec![joint("dup", None), joint("dup", Some(0))]),
            Err(SkeletonError::DuplicateName {
                joint: 1,
                original: 0
            })
        );
        assert_eq!(
            SkeletonAsset::new(vec![
                joint("dup", None),
                joint("other", Some(0)),
                joint("dup", Some(0)),
            ]),
            Err(SkeletonError::DuplicateName {
                joint: 2,
                original: 0
            })
        );
    }

    #[test]
    fn rejects_invalid_limits() {
        let mut inverted = rest_joint("root", None, Motor::identity());
        inverted.limits = JointLimits {
            min_euler: [10.0, 0.0, 0.0],
            max_euler: [5.0, 0.0, 0.0],
            min_trans: [0.0; 3],
            max_trans: [0.0; 3],
            enabled: true,
        };
        assert_eq!(
            SkeletonAsset::from_rest_pose(vec![inverted]),
            Err(SkeletonError::InvalidLimits { joint: 0 })
        );

        let mut nan_limits = rest_joint("root", None, Motor::identity());
        nan_limits.limits.min_euler[1] = f32::NAN;
        assert_eq!(
            SkeletonAsset::from_rest_pose(vec![nan_limits.clone()]),
            Err(SkeletonError::InvalidLimits { joint: 0 })
        );
        assert_eq!(
            nan_limits.limits.validate(),
            Err(SkeletonError::InvalidLimits { joint: 0 })
        );
        assert!(!nan_limits.limits.is_valid());

        let mut inf_limits = rest_joint("root", None, Motor::identity());
        inf_limits.limits.max_trans[2] = f32::INFINITY;
        assert_eq!(
            SkeletonAsset::from_rest_pose(vec![inf_limits]),
            Err(SkeletonError::InvalidLimits { joint: 0 })
        );

        let mut disabled_inverted = rest_joint("root", None, Motor::identity());
        disabled_inverted.limits.min_euler = [10.0, 10.0, 10.0];
        disabled_inverted.limits.max_euler = [-10.0, -10.0, -10.0];
        assert!(SkeletonAsset::from_rest_pose(vec![disabled_inverted]).is_ok());
        assert_eq!(JointLimits::default().validate(), Ok(()));
        assert!(JointLimits::default().is_valid());
    }

    #[test]
    fn rejects_inconsistent_bind_and_inverse_bind() {
        let skeleton = sample_skeleton();
        let mut broken_mid = skeleton.joints().to_vec();
        broken_mid[1].bind_world = translation(10.0, 0.0, 0.0);
        assert_eq!(
            SkeletonAsset::new(broken_mid),
            Err(SkeletonError::InconsistentBind { joint: 1 })
        );
        let mut broken_root = skeleton.joints().to_vec();
        broken_root[0].bind_world = translation(0.0, 5.0, 0.0);
        assert_eq!(
            SkeletonAsset::new(broken_root),
            Err(SkeletonError::InconsistentBind { joint: 0 })
        );
        let mut bad_inverse = skeleton.joints().to_vec();
        bad_inverse[1].inv_bind = Motor::identity();
        assert_eq!(
            SkeletonAsset::new(bad_inverse),
            Err(SkeletonError::InconsistentInverseBind { joint: 1 })
        );
        let mut bad_root_inverse = skeleton.joints().to_vec();
        bad_root_inverse[0].inv_bind = Motor::identity();
        assert_eq!(
            SkeletonAsset::new(bad_root_inverse),
            Err(SkeletonError::InconsistentInverseBind { joint: 0 })
        );

        let mut jittered = skeleton.joints().to_vec();
        jittered[0].bind_world = compose(&jittered[0].bind_world, &translation(1.0e-4, 0.0, 0.0));
        assert!(SkeletonAsset::new(jittered).is_ok());
    }

    #[test]
    fn pose_length_mismatch_is_transactional_and_index_checked() {
        let big = sample_skeleton();
        let small = SkeletonAsset::from_rest_pose(identity_chain(2)).unwrap();
        let mut pose = Pose::new(&big);
        let altered = transform([0.0, 0.0, 1.0], 0.5, [1.0, 2.0, 0.0]);
        pose.set_local(1, altered).unwrap();
        pose.update_world(&big).unwrap();
        let before = pose.clone();
        assert_eq!(
            pose.update_world(&small),
            Err(SkeletonError::LengthMismatch)
        );
        assert_eq!(pose, before);
        assert_eq!(
            pose.reset_to_rest(&small),
            Err(SkeletonError::LengthMismatch)
        );
        assert_eq!(pose, before);
        assert_eq!(
            pose.set_local(3, Motor::identity()),
            Err(SkeletonError::InvalidIndex { index: 3, len: 3 })
        );
        assert_eq!(
            pose.set_local(usize::MAX, Motor::identity()),
            Err(SkeletonError::InvalidIndex {
                index: usize::MAX,
                len: 3
            })
        );
        assert_eq!(pose, before);
        pose.local_mut()[1] = altered;
        pose.update_world(&big).unwrap();
        assert_eq!(pose, before);
    }

    #[test]
    fn errors_display_source_and_clone_eq() {
        let errors = vec![
            SkeletonError::EmptySkeleton,
            SkeletonError::TooManyJoints,
            SkeletonError::InvalidParent {
                joint: 1,
                parent: 2,
            },
            SkeletonError::MultipleRoots,
            SkeletonError::EmptyName { joint: 0 },
            SkeletonError::NameTooLong { joint: 0, len: 129 },
            SkeletonError::InvalidName { joint: 0 },
            SkeletonError::DuplicateName {
                joint: 1,
                original: 0,
            },
            SkeletonError::InvalidLimits { joint: 0 },
            SkeletonError::InvalidMotor { joint: 0 },
            SkeletonError::InconsistentBind { joint: 1 },
            SkeletonError::InconsistentInverseBind { joint: 1 },
            SkeletonError::LengthMismatch,
            SkeletonError::InvalidIndex { index: 5, len: 3 },
            SkeletonError::UnsupportedVersion { version: 2 },
            SkeletonError::Ga(GaError::NonFinite),
        ];
        for error in &errors {
            assert!(!error.to_string().is_empty());
            let expected_source = matches!(error, SkeletonError::Ga(_));
            assert_eq!(error.source().is_some(), expected_source);
        }
        assert_eq!(
            SkeletonError::from(GaError::NonFinite),
            SkeletonError::Ga(GaError::NonFinite)
        );
        let ga_error = SkeletonError::Ga(GaError::DegenerateMotor);
        assert_eq!(
            ga_error.source().map(ToString::to_string),
            Some(GaError::DegenerateMotor.to_string())
        );

        let limits = JointLimits {
            min_euler: [-1.0, -2.0, -3.0],
            max_euler: [1.0, 2.0, 3.0],
            min_trans: [-4.0, -5.0, -6.0],
            max_trans: [4.0, 5.0, 6.0],
            enabled: true,
        };
        assert_eq!(limits.clone(), limits);
        assert_eq!(JointLimits::default(), JointLimits::default());

        let skeleton = sample_skeleton();
        let mut pose = Pose::new(&skeleton);
        let cloned = pose.clone();
        assert_eq!(pose, cloned);
        pose.set_local(0, translation(1.0, 0.0, 0.0)).unwrap();
        assert_ne!(pose, cloned);
        assert_eq!(skeleton.clone(), skeleton);
    }
}
