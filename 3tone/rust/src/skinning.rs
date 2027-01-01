//! CPU reference skinning on `PGA3D` motors.
//!
//! This module provides the deterministic, headless reference path for
//! skeletal skinning. It implements two distinct algorithms that are easy to
//! confuse and therefore kept explicit:
//!
//! - **PGA-LBS** ([`SkinningMode::Lbs`]): transforms each vertex position with
//!   every influencing joint palette motor and blends the *transformed*
//!   positions (`v' = sum_i w_i * S_i.apply_point(v)`). Normals blend the
//!   transformed directions and are renormalised; this is the compatibility
//!   path and exhibits the classic candy-wrapper collapse at large twists.
//! - **PGA-DQS** ([`SkinningMode::DualQuaternion`]): blends the palette
//!   *motors* first through [`Motor::blend`] (sign alignment plus Study
//!   projection performed inside `ga.rs`), then applies the single resulting
//!   rigid motor to positions and directions. This is the rigid character path
//!   that preserves volume under twist.
//!
//! A skinning instance stores a preallocated joint palette (`palette[j] =
//! pose.world()[j] * skeleton.joints()[j].inv_bind`), output positions,
//! normals, and tangents. [`SkinInstance::new`] is the only place that
//! allocates; [`SkinInstance::update_palette`] and [`SkinInstance::skin`]
//! perform no heap allocations, use fixed arrays inside the vertex loop, and
//! are deterministic bit-for-bit for identical inputs.
//!
//! # Transactionality and normal contract
//!
//! `skin` validates lengths, all weights, and input finiteness before
//! touching the output buffers. Results are staged in internal preallocated
//! work buffers and committed only after every vertex succeeds, so any error
//! leaves the previous output untouched.
//!
//! When the mesh has no per-vertex normals, `skin` updates only positions and
//! leaves the previously computed normal and tangent buffers untouched while
//! [`SkinInstance::normals`] and [`SkinInstance::tangents`] report empty
//! slices. Normals are computed only when the mesh carries them.
//!
//! For degenerate LBS normal blends (for example a 50/50 twist of 180
//! degrees where the blended direction cancels out) the deterministic
//! fallback is the transformed normal of the first influence with positive
//! weight in canonical slot order, renormalised. If that fallback is also
//! degenerate, [`SkinningError::DegenerateNormal`] is returned.
//!
//! Tangents are optional: [`SkinInstance::skin_with_tangents`] accepts
//! caller-supplied bind-space tangents, transforms them, orthonormalises them
//! against the skinned normal with Gram-Schmidt, and normalises the result.
//! A tangent that becomes degenerate after orthonormalisation reports
//! [`SkinningError::DegenerateNormal`].

use std::fmt;

use crate::assets::MeshAsset;
use crate::ga::{GaError, Motor, EPSILON};
use crate::skeleton::{Pose, SkeletonAsset, SkeletonError, MAX_JOINTS};

/// Maximum number of joint influences stored per vertex.
///
/// `SkinWeights` keeps the top eight influences after canonicalisation. The
/// layout is two compatible four-influence blocks (`joints[0..4]`/`weights[0..4]`
/// and `joints[4..8]`/`weights[4..8]`): four-influence data is represented with
/// zero weights in the second block, so legacy four-influence assets, FBX
/// clusters, and vertices remain valid and render identically when the shader
/// receives zeroed second-block attributes.
pub const MAX_INFLUENCES: usize = 8;

/// Width of the legacy four-influence block used by older assets and GPU
/// attribute layouts (`a_joints`/`a_weights` without the `2` suffix).
pub const LEGACY_INFLUENCES: usize = 4;

/// Maximum number of raw `(joint, weight)` influences accepted by
/// [`SkinWeights::canonicalize`] and [`SkinWeights::from_influences`].
///
/// The canonical result keeps only the top [`MAX_INFLUENCES`] entries; this
/// bound protects the merge pass from unbounded input slices. Larger lists
/// return [`SkinningError::TooManyInfluences`].
pub const MAX_RAW_INFLUENCES: usize = 1024;

/// Maximum number of vertices accepted by a skinning call or
/// [`SkinInstance::try_new`].
///
/// The limit matches the native asset vertex budget and bounds the six CPU
/// buffers maintained by a skinning instance (positions, normals, tangents,
/// and their scratch copies) to about 108 MiB. Constructors and per-call
/// validation reject larger counts with [`SkinningError::TooManyVertices`].
pub const MAX_VERTICES: usize = 1_500_000;

/// Weights at or below this threshold are treated as zero during
/// canonicalisation.
const WEIGHT_EPSILON: f32 = EPSILON;

/// Tolerance used by [`SkinWeights::validate`] for the unit-sum check.
const WEIGHT_SUM_TOLERANCE: f32 = 1.0e-4;

/// Skinning algorithm selection.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SkinningMode {
    /// Linear blend skinning on transformed points (compatibility path).
    Lbs,
    /// Dual-quaternion skinning via [`Motor::blend`] (rigid character path).
    DualQuaternion,
}

impl Default for SkinningMode {
    /// Returns [`SkinningMode::Lbs`], the compatibility default.
    fn default() -> Self {
        Self::Lbs
    }
}

/// Typed errors returned by skinning operations.
#[derive(Clone, Debug, PartialEq)]
pub enum SkinningError {
    /// Two per-vertex counts differ.
    LengthMismatch {
        /// Number of per-vertex weight (or tangent) entries supplied.
        weights: usize,
        /// Number of mesh vertices.
        vertices: usize,
    },
    /// A weight is negative, non-finite, or the total is not normalised.
    InvalidWeight {
        /// Zero-based vertex index; `0` for standalone validation.
        vertex: usize,
    },
    /// All weights are zero or below the degeneracy epsilon.
    DegenerateWeights {
        /// Zero-based vertex index; `0` for standalone validation.
        vertex: usize,
    },
    /// A positive-weight influence references a joint outside the palette.
    InvalidJoint {
        /// Zero-based vertex index; `0` for standalone validation.
        vertex: usize,
        /// Offending joint index.
        joint: u16,
    },
    /// A skinned normal (or tangent) is non-finite or cancelled out.
    DegenerateNormal {
        /// Zero-based vertex index; `0` for standalone operations.
        vertex: usize,
    },
    /// The preallocated output cannot hold all mesh vertices.
    OutputTooSmall {
        /// Number of vertices required by the mesh.
        required: usize,
        /// Number of vertices the output buffer can hold.
        available: usize,
    },
    /// A raw influence list or packed DQS blend exceeded the influence limit.
    TooManyInfluences {
        /// Number of influences supplied.
        count: usize,
        /// Maximum number accepted by the operation.
        limit: usize,
    },
    /// A skinning instance or input buffer exceeds [`MAX_VERTICES`].
    TooManyVertices {
        /// Number of vertices requested.
        count: usize,
        /// Maximum supported vertex count.
        limit: usize,
    },
    /// A preallocated skinning buffer could not be allocated.
    AllocationFailed {
        /// Requested number of vertices or influences for the allocation.
        count: usize,
    },
    /// Underlying skeleton or pose operation failed.
    Skeleton(SkeletonError),
    /// Underlying geometric algebra operation failed.
    Ga(GaError),
}

impl fmt::Display for SkinningError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch { weights, vertices } => write!(
                f,
                "skinning length mismatch: {weights} entries for {vertices} vertices"
            ),
            Self::InvalidWeight { vertex } => {
                write!(f, "vertex {vertex} has an invalid skin weight")
            }
            Self::DegenerateWeights { vertex } => {
                write!(f, "vertex {vertex} has degenerate skin weights")
            }
            Self::InvalidJoint { vertex, joint } => {
                write!(f, "vertex {vertex} references invalid joint {joint}")
            }
            Self::DegenerateNormal { vertex } => {
                write!(f, "vertex {vertex} has a degenerate normal or tangent")
            }
            Self::OutputTooSmall {
                required,
                available,
            } => write!(
                f,
                "skinning output buffer too small: need {required} vertices, have {available}"
            ),
            Self::TooManyInfluences { count, limit } => write!(
                f,
                "skinning influence count {count} exceeds maximum of {limit}"
            ),
            Self::TooManyVertices { count, limit } => write!(
                f,
                "skinning vertex count {count} exceeds maximum of {limit}"
            ),
            Self::AllocationFailed { count } => {
                write!(f, "skinning buffer allocation failed for {count} entries")
            }
            Self::Skeleton(error) => write!(f, "skinning skeleton error: {error}"),
            Self::Ga(error) => write!(f, "skinning geometric algebra error: {error}"),
        }
    }
}

impl std::error::Error for SkinningError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Skeleton(error) => Some(error),
            Self::Ga(error) => Some(error),
            _ => None,
        }
    }
}

impl From<GaError> for SkinningError {
    fn from(error: GaError) -> Self {
        Self::Ga(error)
    }
}

impl From<SkeletonError> for SkinningError {
    fn from(error: SkeletonError) -> Self {
        Self::Skeleton(error)
    }
}

/// Canonical per-vertex skinning weights for up to eight joint influences.
///
/// Slots are ordered by descending weight, breaking exact ties by ascending
/// joint index. Unused slots carry `weight = 0.0` and `joint = 0`. Legacy
/// four-influence data maps to slots `0..4` with zeroed slots `4..8`. Values
/// produced by [`SkinWeights::canonicalize`] or [`SkinWeights::rigid`] satisfy
/// the validation contract of [`SkinWeights::validate`]. The fields are public
/// for GPU upload and serialization boundaries; manually constructed values
/// must be validated before skinning.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkinWeights {
    /// Joint indices for each influence slot.
    pub joints: [u16; MAX_INFLUENCES],
    /// Normalised weights matching `joints`.
    pub weights: [f32; MAX_INFLUENCES],
}

impl SkinWeights {
    /// Build canonical weights from raw `(joint, weight)` influences.
    ///
    /// Validation rules:
    ///
    /// - every weight must be finite and non-negative, otherwise
    ///   [`SkinningError::InvalidWeight`] is returned;
    /// - `influences.len()` must not exceed [`MAX_RAW_INFLUENCES`], otherwise
    ///   [`SkinningError::TooManyInfluences`] is returned;
    /// - weights at or below [`crate::ga::EPSILON`] are discarded;
    /// - duplicate joint entries are merged by summing their weights;
    /// - the remaining influences are sorted by descending weight with ties
    ///   broken by ascending joint index;
    /// - only the top [`MAX_INFLUENCES`] entries are kept;
    /// - the total must exceed [`crate::ga::EPSILON`], otherwise
    ///   [`SkinningError::DegenerateWeights`] is returned;
    /// - kept weights are normalised to sum to one;
    /// - unused slots receive `weight = 0.0` and `joint = 0`.
    ///
    /// The result is independent of input order. Because this constructor has
    /// no vertex context, errors report `vertex = 0`. Allocation failure of
    /// the bounded merge buffer returns [`SkinningError::AllocationFailed`].
    pub fn canonicalize(influences: &[(u16, f32)]) -> Result<Self, SkinningError> {
        Self::canonicalize_at(influences, 0)
    }

    /// Alias for [`SkinWeights::canonicalize`].
    pub fn from_influences(influences: &[(u16, f32)]) -> Result<Self, SkinningError> {
        Self::canonicalize_at(influences, 0)
    }

    fn canonicalize_at(influences: &[(u16, f32)], vertex: usize) -> Result<Self, SkinningError> {
        if influences.len() > MAX_RAW_INFLUENCES {
            return Err(SkinningError::TooManyInfluences {
                count: influences.len(),
                limit: MAX_RAW_INFLUENCES,
            });
        }
        let mut merged: Vec<(u16, f32)> = Vec::new();
        merged
            .try_reserve(influences.len())
            .map_err(|_| SkinningError::AllocationFailed {
                count: influences.len(),
            })?;
        for &(joint, weight) in influences {
            if !weight.is_finite() || weight < 0.0 {
                return Err(SkinningError::InvalidWeight { vertex });
            }
            if weight <= WEIGHT_EPSILON {
                continue;
            }
            if let Some(entry) = merged.iter_mut().find(|(existing, _)| *existing == joint) {
                let sum = f64::from(entry.1) + f64::from(weight);
                entry.1 = checked_f32(sum).map_err(|_| SkinningError::InvalidWeight { vertex })?;
            } else {
                merged.push((joint, weight));
            }
        }
        if merged.is_empty() {
            return Err(SkinningError::DegenerateWeights { vertex });
        }
        merged.sort_by(|lhs, rhs| rhs.1.total_cmp(&lhs.1).then(lhs.0.cmp(&rhs.0)));
        let count = merged.len().min(MAX_INFLUENCES);
        let mut joints = [0u16; MAX_INFLUENCES];
        let mut weights = [0.0f32; MAX_INFLUENCES];
        let mut total = 0.0f64;
        for (slot, &(joint, weight)) in merged.iter().take(count).enumerate() {
            if let (Some(joint_slot), Some(weight_slot)) =
                (joints.get_mut(slot), weights.get_mut(slot))
            {
                *joint_slot = joint;
                *weight_slot = weight;
            }
            total += f64::from(weight);
        }
        if !total.is_finite() || total <= f64::from(EPSILON) {
            return Err(SkinningError::DegenerateWeights { vertex });
        }
        for weight in weights.iter_mut().take(count) {
            let normalized = f64::from(*weight) / total;
            *weight =
                checked_f32(normalized).map_err(|_| SkinningError::InvalidWeight { vertex })?;
        }
        Ok(Self { joints, weights })
    }

    /// Build rigid weights binding a vertex fully to one joint.
    #[must_use]
    pub const fn rigid(joint: u16) -> Self {
        Self {
            joints: [joint, 0, 0, 0, 0, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }
    }

    /// Build weights from a legacy four-influence slot pair.
    ///
    /// Slots `0..4` are copied verbatim and slots `4..8` are filled with
    /// `joint = 0`, `weight = 0.0`. The result is not canonicalised or
    /// validated; callers must validate it before skinning, exactly like a
    /// manually constructed [`SkinWeights`].
    #[must_use]
    pub const fn from_legacy4(
        joints: [u16; LEGACY_INFLUENCES],
        weights: [f32; LEGACY_INFLUENCES],
    ) -> Self {
        Self {
            joints: [joints[0], joints[1], joints[2], joints[3], 0, 0, 0, 0],
            weights: [
                weights[0], weights[1], weights[2], weights[3], 0.0, 0.0, 0.0, 0.0,
            ],
        }
    }

    /// Return `true` when any slot in the second four-influence block is
    /// non-zero (a positive weight or a non-zero joint index).
    ///
    /// Serializers use this to emit the legacy four-slot representation for
    /// four-influence data and the eight-slot representation only when the
    /// second block is actually used.
    #[must_use]
    pub fn uses_second_block(&self) -> bool {
        self.joints
            .iter()
            .zip(self.weights.iter())
            .skip(LEGACY_INFLUENCES)
            .any(|(&joint, &weight)| joint != 0 || weight != 0.0)
    }

    /// Number of slots with a strictly positive weight.
    #[must_use]
    pub fn active_count(&self) -> usize {
        self.weights.iter().filter(|weight| **weight > 0.0).count()
    }

    /// Validate canonical weight invariants against a palette size.
    ///
    /// Every weight must be finite and non-negative; every slot with a
    /// positive weight must reference a joint below `joint_count`; unused
    /// slots may carry any joint index; the weight sum must be within `1e-4`
    /// of one. When no positive weights exist (or their sum does not exceed
    /// `EPSILON`), [`SkinningError::DegenerateWeights`] is returned; negative,
    /// non-finite, or non-normalised sums return
    /// [`SkinningError::InvalidWeight`]; out-of-range positive influences
    /// return [`SkinningError::InvalidJoint`].
    ///
    /// Standalone validation has no vertex context and reports `vertex = 0`.
    pub fn validate(&self, joint_count: usize) -> Result<(), SkinningError> {
        self.validate_at(joint_count, 0)
    }

    fn validate_at(&self, joint_count: usize, vertex: usize) -> Result<(), SkinningError> {
        let mut total = 0.0f64;
        for (&joint, &weight) in self.joints.iter().zip(self.weights.iter()) {
            if !weight.is_finite() || weight < 0.0 {
                return Err(SkinningError::InvalidWeight { vertex });
            }
            if weight > 0.0 {
                if joint as usize >= joint_count {
                    return Err(SkinningError::InvalidJoint { vertex, joint });
                }
                total += f64::from(weight);
            }
        }
        if total <= f64::from(EPSILON) {
            return Err(SkinningError::DegenerateWeights { vertex });
        }
        if (total - 1.0).abs() > f64::from(WEIGHT_SUM_TOLERANCE) {
            return Err(SkinningError::InvalidWeight { vertex });
        }
        Ok(())
    }

    /// Sum of all slot weights.
    ///
    /// Accumulated in `f64` and converted to `f32`. For canonical weights this
    /// is within `1e-4` of `1.0`.
    #[must_use]
    pub fn sum(&self) -> f32 {
        let mut total = 0.0f64;
        for &weight in &self.weights {
            total += f64::from(weight);
        }
        total as f32
    }

    /// Return `true` when every slot weight is zero.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.weights.iter().all(|weight| *weight == 0.0)
    }
}

/// Packed dual-quaternion representation of a rigid PGA3D [`Motor`] for GPU skinning.
///
/// Contract (column-major / GLSL `vec4` lanes, `xyzw` with scalar in `w`):
/// - `real = (rx, ry, rz, rw)` is the rotational quaternion where
///   `rx = -e23`, `ry = e13`, `rz = -e12`, `rw = scalar`.
/// - `dual = (dx, dy, dz, dw)` is the translation/Study dual part where
///   `dx = e1e0`, `dy = e2e0`, `dz = e3e0`, `dw = e1230`.
///
/// The pair is normalized to a unit dual quaternion and projected onto the Study
/// manifold (`real · dual == 0`) before packing. It represents the same rigid
/// transform as [`Motor::to_matrix`]; both `q` and `-q` are valid, so GPU code
/// must align signs before blending.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PackedDualQuaternion {
    /// Rotational quaternion `(x, y, z, w)`.
    pub real: [f32; 4],
    /// Dual quaternion `(x, y, z, w)`.
    pub dual: [f32; 4],
}

impl PackedDualQuaternion {
    /// Identity rigid transform.
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            real: [0.0, 0.0, 0.0, 1.0],
            dual: [0.0, 0.0, 0.0, 0.0],
        }
    }

    /// Return a copy with both quaternions negated (same rigid transform).
    #[must_use]
    pub fn negated(self) -> Self {
        Self {
            real: [-self.real[0], -self.real[1], -self.real[2], -self.real[3]],
            dual: [-self.dual[0], -self.dual[1], -self.dual[2], -self.dual[3]],
        }
    }
}

fn dq_to_f64(v: [f32; 4]) -> [f64; 4] {
    [
        f64::from(v[0]),
        f64::from(v[1]),
        f64::from(v[2]),
        f64::from(v[3]),
    ]
}

fn dq_dot_f64(lhs: [f64; 4], rhs: [f64; 4]) -> f64 {
    lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2] + lhs[3] * rhs[3]
}

fn checked_finite_f32(value: f32) -> Result<f32, SkinningError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(SkinningError::Ga(GaError::NonFinite))
    }
}

/// Pack a [`Motor`] into the GPU dual-quaternion contract.
///
/// The motor is projected by real-part length with Study projection so the
/// resulting pair is safe for DQS blending. The dual part is preserved and the
/// resulting translation `2 * q_d * conj(q_r)` must fit in the finite `f32`
/// range used by the shader; otherwise [`SkinningError::Ga`] is returned.
pub fn pack_motor_dual_quaternion(motor: &Motor) -> Result<PackedDualQuaternion, SkinningError> {
    let projected = Motor::project_unit(motor.multivector())?;
    let coeffs = projected.coefficients();
    let real = [
        -coeffs[6], // rx = -e23
        coeffs[5],  // ry =  e13
        -coeffs[3], // rz = -e12
        coeffs[0],  // rw = scalar
    ];
    let dual = [
        coeffs[9],  // dx = e1e0
        coeffs[10], // dy = e2e0
        coeffs[12], // dz = e3e0
        coeffs[15], // dw = e1230
    ];
    for value in real.into_iter().chain(dual) {
        checked_finite_f32(value)?;
    }
    let (rx, ry, rz, rw) = (
        f64::from(real[0]),
        f64::from(real[1]),
        f64::from(real[2]),
        f64::from(real[3]),
    );
    let (dx, dy, dz, dw) = (
        f64::from(dual[0]),
        f64::from(dual[1]),
        f64::from(dual[2]),
        f64::from(dual[3]),
    );
    let translation = [
        2.0 * (rw * dx - rx * dw + ry * dz - rz * dy),
        2.0 * (rw * dy - ry * dw + rz * dx - rx * dz),
        2.0 * (rw * dz - rz * dw + rx * dy - ry * dx),
    ];
    for component in translation {
        if !component.is_finite()
            || component.abs() > f64::from(f32::MAX)
            || !(component as f32).is_finite()
        {
            return Err(SkinningError::Ga(GaError::NonFinite));
        }
    }
    Ok(PackedDualQuaternion { real, dual })
}

/// Pack a joint palette into dual-quaternion real/dual arrays.
///
/// Returns `(real, dual)` where each entry is one joint in palette order.
/// This is deterministic and allocation-bounded to the output vectors.
pub type DualQuaternionPalette = (Vec<[f32; 4]>, Vec<[f32; 4]>);

/// Pack every palette motor into dual-quaternion real and dual arrays in palette order.
///
/// Palettes longer than [`MAX_JOINTS`] are rejected with
/// [`SkinningError::Skeleton`]`(SkeletonError::TooManyJoints)` before any
/// conversion; otherwise the result is deterministic and the input order is
/// preserved. Allocation failure returns [`SkinningError::AllocationFailed`].
pub fn pack_motor_palette_dual_quaternions(
    palette: &[Motor],
) -> Result<DualQuaternionPalette, SkinningError> {
    if palette.len() > MAX_JOINTS {
        return Err(SkinningError::Skeleton(SkeletonError::TooManyJoints));
    }
    let mut real = Vec::new();
    let mut dual = Vec::new();
    real.try_reserve_exact(palette.len())
        .map_err(|_| SkinningError::AllocationFailed {
            count: palette.len(),
        })?;
    dual.try_reserve_exact(palette.len())
        .map_err(|_| SkinningError::AllocationFailed {
            count: palette.len(),
        })?;
    for motor in palette {
        let packed = pack_motor_dual_quaternion(motor)?;
        real.push(packed.real);
        dual.push(packed.dual);
    }
    Ok((real, dual))
}

fn dq_rotate_vector(real: [f32; 4], v: [f32; 3]) -> [f32; 3] {
    let qv = [real[0], real[1], real[2]];
    let t = [
        2.0 * (qv[1] * v[2] - qv[2] * v[1]),
        2.0 * (qv[2] * v[0] - qv[0] * v[2]),
        2.0 * (qv[0] * v[1] - qv[1] * v[0]),
    ];
    [
        v[0] + real[3] * t[0] + (qv[1] * t[2] - qv[2] * t[1]),
        v[1] + real[3] * t[1] + (qv[2] * t[0] - qv[0] * t[2]),
        v[2] + real[3] * t[2] + (qv[0] * t[1] - qv[1] * t[0]),
    ]
}

/// Apply a packed dual quaternion to a point (CPU reference for shader parity).
pub fn apply_packed_dq_point(dq: PackedDualQuaternion, point: [f32; 3]) -> [f32; 3] {
    let rotated = dq_rotate_vector(dq.real, point);
    let rw = dq.real[3];
    let rx = dq.real[0];
    let ry = dq.real[1];
    let rz = dq.real[2];
    let tx = 2.0 * (rw * dq.dual[0] - rx * dq.dual[3] + ry * dq.dual[2] - rz * dq.dual[1]);
    let ty = 2.0 * (rw * dq.dual[1] - ry * dq.dual[3] + rz * dq.dual[0] - rx * dq.dual[2]);
    let tz = 2.0 * (rw * dq.dual[2] - rz * dq.dual[3] + rx * dq.dual[1] - ry * dq.dual[0]);
    [rotated[0] + tx, rotated[1] + ty, rotated[2] + tz]
}

/// Apply a packed dual quaternion to a direction/normal (CPU reference for shader parity).
pub fn apply_packed_dq_direction(dq: PackedDualQuaternion, direction: [f32; 3]) -> [f32; 3] {
    dq_rotate_vector(dq.real, direction)
}

/// Blend packed dual quaternions with DQS sign alignment and Study projection.
///
/// This mirrors the shader contract: align each influence to the pivot sign
/// (the first influence with weight above [`crate::ga::EPSILON`]), weighted
/// sum, normalize, then project dual onto the Study constraint.
///
/// Validation and limits:
///
/// - the influence slice must contain at most [`MAX_INFLUENCES`] entries,
///   otherwise [`SkinningError::TooManyInfluences`] is returned;
/// - every weight must be finite and non-negative, otherwise
///   [`SkinningError::InvalidWeight`] is returned;
/// - every quaternion component must be finite, otherwise
///   [`SkinningError::Ga`]`(GaError::NonFinite)` is returned;
/// - zero or tiny weights at or below [`crate::ga::EPSILON`] are ignored;
/// - empty input or a total weight at or below [`crate::ga::EPSILON`]
///   returns [`SkinningError::DegenerateWeights`];
/// - a degenerate blended real part returns
///   [`SkinningError::Ga`]`(GaError::DegenerateMotor)`, and an intermediate
///   or translation overflow returns [`SkinningError::Ga`]`(GaError::NonFinite)`.
///
/// Accumulation, normalization, and Study projection use `f64` so large
/// finite weights (for example `f32::MAX`) do not overflow intermediate sums.
/// The result is deterministic, allocation-free, and satisfies the packed DQ
/// invariants (`|real| == 1`, `real · dual == 0`).
fn accumulate_dq_influences(
    influences: &[(PackedDualQuaternion, f32)],
) -> Result<([f64; 4], [f64; 4]), SkinningError> {
    let mut pivot: Option<[f64; 4]> = None;
    let mut real_sum = [0.0f64; 4];
    let mut dual_sum = [0.0f64; 4];
    let mut total = 0.0f64;
    for (dq, weight) in influences {
        if !weight.is_finite() || *weight < 0.0 {
            return Err(SkinningError::InvalidWeight { vertex: 0 });
        }
        for value in dq.real.into_iter().chain(dq.dual) {
            checked_finite_f32(value)?;
        }
        if *weight <= EPSILON {
            continue;
        }
        let mut real = dq_to_f64(dq.real);
        let mut dual = dq_to_f64(dq.dual);
        if let Some(pivot_real) = pivot {
            if dq_dot_f64(real, pivot_real) < 0.0 {
                for value in &mut real {
                    *value = -*value;
                }
                for value in &mut dual {
                    *value = -*value;
                }
            }
        } else {
            pivot = Some(real);
        }
        let weight64 = f64::from(*weight);
        for axis in 0..4 {
            real_sum[axis] += real[axis] * weight64;
            dual_sum[axis] += dual[axis] * weight64;
        }
        total += weight64;
    }
    if !total.is_finite() || total <= f64::from(EPSILON) {
        return Err(SkinningError::DegenerateWeights { vertex: 0 });
    }
    let inv_total = 1.0 / total;
    for axis in 0..4 {
        real_sum[axis] *= inv_total;
        dual_sum[axis] *= inv_total;
    }
    if real_sum
        .iter()
        .chain(dual_sum.iter())
        .any(|value| !value.is_finite())
    {
        return Err(SkinningError::Ga(GaError::NonFinite));
    }
    Ok((real_sum, dual_sum))
}

fn normalize_project_dq(
    mut real: [f64; 4],
    mut dual: [f64; 4],
) -> Result<([f64; 4], [f64; 4]), SkinningError> {
    let len_sq = dq_dot_f64(real, real);
    if !len_sq.is_finite() {
        return Err(SkinningError::Ga(GaError::NonFinite));
    }
    if len_sq <= f64::from(EPSILON) * f64::from(EPSILON) {
        return Err(SkinningError::Ga(GaError::DegenerateMotor));
    }
    let inv_len = len_sq.sqrt().recip();
    for axis in 0..4 {
        real[axis] *= inv_len;
        dual[axis] *= inv_len;
    }
    let projection = dq_dot_f64(real, dual);
    if !projection.is_finite() {
        return Err(SkinningError::Ga(GaError::NonFinite));
    }
    for axis in 0..4 {
        dual[axis] -= real[axis] * projection;
    }
    if real
        .iter()
        .chain(dual.iter())
        .any(|value| !value.is_finite())
    {
        return Err(SkinningError::Ga(GaError::NonFinite));
    }
    Ok((real, dual))
}

pub fn blend_packed_dual_quaternions(
    influences: &[(PackedDualQuaternion, f32)],
) -> Result<PackedDualQuaternion, SkinningError> {
    if influences.is_empty() {
        return Err(SkinningError::DegenerateWeights { vertex: 0 });
    }
    if influences.len() > MAX_INFLUENCES {
        return Err(SkinningError::TooManyInfluences {
            count: influences.len(),
            limit: MAX_INFLUENCES,
        });
    }
    let (real, dual) = accumulate_dq_influences(influences)?;
    let (real, dual) = normalize_project_dq(real, dual)?;
    let (rx, ry, rz, rw) = (real[0], real[1], real[2], real[3]);
    let (dx, dy, dz, dw) = (dual[0], dual[1], dual[2], dual[3]);
    let translation = [
        2.0 * (rw * dx - rx * dw + ry * dz - rz * dy),
        2.0 * (rw * dy - ry * dw + rz * dx - rx * dz),
        2.0 * (rw * dz - rz * dw + rx * dy - ry * dx),
    ];
    for component in translation {
        if !component.is_finite()
            || component.abs() > f64::from(f32::MAX)
            || !(component as f32).is_finite()
        {
            return Err(SkinningError::Ga(GaError::NonFinite));
        }
    }
    let mut packed_real = [0.0f32; 4];
    let mut packed_dual = [0.0f32; 4];
    for axis in 0..4 {
        packed_real[axis] = checked_f32(real[axis])?;
        packed_dual[axis] = checked_f32(dual[axis])?;
    }
    Ok(PackedDualQuaternion {
        real: packed_real,
        dual: packed_dual,
    })
}

/// Result of skinning one vertex with [`skin_vertex`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkinnedVertex {
    /// Skinned position.
    pub position: [f32; 3],
    /// Skinned unit normal, when an input normal was supplied.
    pub normal: Option<[f32; 3]>,
    /// Skinned unit tangent orthogonalised to `normal` when both are present.
    pub tangent: Option<[f32; 3]>,
}

/// Skin one vertex with an explicit palette.
///
/// `weights` is validated against `palette.len()` with vertex index `0` on
/// failure. `normal` and `tangent` are bind-space directions; the tangent is
/// orthonormalised against the skinned normal when the normal is present.
/// The function uses only fixed arrays and performs no allocation.
pub fn skin_vertex(
    position: [f32; 3],
    normal: Option<[f32; 3]>,
    tangent: Option<[f32; 3]>,
    weights: &SkinWeights,
    palette: &[Motor],
    mode: SkinningMode,
) -> Result<SkinnedVertex, SkinningError> {
    weights.validate_at(palette.len(), 0)?;
    evaluate_vertex(position, normal, tangent, weights, palette, mode, 0)
}

/// Preallocated CPU skinning state for one mesh instance.
///
/// All buffers are allocated exactly once by [`SkinInstance::new`] for the
/// skeleton joint count and vertex capacity. Subsequent palette updates and
/// skinning calls do not allocate and can be reused across frames and poses.
///
/// `positions`, `normals`, and `tangents` are updated transactionally only
/// when a skinning call succeeds. When a skinned mesh has no normals, the
/// normal data behind [`SkinInstance::normals`] is emptied logically (the
/// getter returns an empty slice) without overwriting the stored values; a
/// later mesh with normals reuses the existing allocation.
#[derive(Clone, Debug, PartialEq)]
pub struct SkinInstance {
    palette: Vec<Motor>,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    tangents: Vec<[f32; 3]>,
    work_positions: Vec<[f32; 3]>,
    work_normals: Vec<[f32; 3]>,
    work_tangents: Vec<[f32; 3]>,
    active_vertices: usize,
    normals_len: usize,
    tangents_len: usize,
}

impl SkinInstance {
    /// Allocate a skinning instance for `skeleton` and `vertex_count` vertices.
    ///
    /// The palette is initialised to identity motors, positions and scratch
    /// buffers to zero, and the output vertex count to `vertex_count`. This is
    /// the only allocating method of the type.
    ///
    /// This compatibility constructor allocates exactly `vertex_count`
    /// vertices and cannot report allocation or limit failures. Callers that
    /// accept untrusted counts should use [`SkinInstance::try_new`], which
    /// enforces [`MAX_VERTICES`] and reports
    /// [`SkinningError::TooManyVertices`] or [`SkinningError::AllocationFailed`].
    #[must_use]
    pub fn new(skeleton: &SkeletonAsset, vertex_count: usize) -> Self {
        let joint_count = skeleton.len();
        Self {
            palette: vec![Motor::identity(); joint_count],
            positions: vec![[0.0; 3]; vertex_count],
            normals: vec![[0.0; 3]; vertex_count],
            tangents: vec![[0.0; 3]; vertex_count],
            work_positions: vec![[0.0; 3]; vertex_count],
            work_normals: vec![[0.0; 3]; vertex_count],
            work_tangents: vec![[0.0; 3]; vertex_count],
            active_vertices: vertex_count,
            normals_len: 0,
            tangents_len: 0,
        }
    }

    /// Allocate a skinning instance with checked vertex limits and allocation.
    ///
    /// Behaves like [`SkinInstance::new`] but validates `skeleton` joint count
    /// and `vertex_count <= MAX_VERTICES` before allocating, reserves every
    /// buffer fallibly, and returns typed errors instead of aborting on
    /// allocation failure. On failure no partial instance is produced.
    pub fn try_new(skeleton: &SkeletonAsset, vertex_count: usize) -> Result<Self, SkinningError> {
        validate_vertex_count(vertex_count)?;
        let joint_count = skeleton.len();
        if joint_count > MAX_JOINTS {
            return Err(SkinningError::Skeleton(SkeletonError::TooManyJoints));
        }
        let mut palette = Vec::new();
        palette
            .try_reserve_exact(joint_count)
            .map_err(|_| SkinningError::AllocationFailed { count: joint_count })?;
        palette.resize(joint_count, Motor::identity());
        Ok(Self {
            palette,
            positions: zero_vec3(vertex_count)?,
            normals: zero_vec3(vertex_count)?,
            tangents: zero_vec3(vertex_count)?,
            work_positions: zero_vec3(vertex_count)?,
            work_normals: zero_vec3(vertex_count)?,
            work_tangents: zero_vec3(vertex_count)?,
            active_vertices: vertex_count,
            normals_len: 0,
            tangents_len: 0,
        })
    }

    /// Recompute the joint palette from a pose.
    ///
    /// For every joint `j`, `palette[j] = pose.world()[j] * inv_bind[j]`,
    /// matching [`Motor::compose`] order. Length mismatches return
    /// [`SkinningError::Skeleton`]`(SkeletonError::LengthMismatch)` when the
    /// pose does not match the skeleton, or [`SkinningError::LengthMismatch`]
    /// when this instance's palette does not match the skeleton joint count.
    /// Results are staged in a fixed stack buffer and committed only after all
    /// compositions succeed, so an error leaves the palette unchanged. No
    /// allocation occurs.
    pub fn update_palette(
        &mut self,
        skeleton: &SkeletonAsset,
        pose: &Pose,
    ) -> Result<(), SkinningError> {
        let joint_count = skeleton.len();
        if self.palette.len() != joint_count {
            return Err(SkinningError::LengthMismatch {
                weights: self.palette.len(),
                vertices: joint_count,
            });
        }
        let world = pose.world();
        if world.len() != joint_count {
            return Err(SkinningError::Skeleton(SkeletonError::LengthMismatch));
        }
        if joint_count > MAX_JOINTS {
            return Err(SkinningError::Skeleton(SkeletonError::TooManyJoints));
        }
        let mut staged = [Motor::identity(); MAX_JOINTS];
        for (index, joint) in skeleton.joints().iter().enumerate() {
            let world_motor = world
                .get(index)
                .copied()
                .ok_or(SkinningError::Skeleton(SkeletonError::LengthMismatch))?;
            let palette_motor = world_motor.compose(&joint.inv_bind)?;
            let slot = staged
                .get_mut(index)
                .ok_or(SkinningError::Skeleton(SkeletonError::TooManyJoints))?;
            *slot = palette_motor;
        }
        for (destination, source) in self.palette.iter_mut().zip(staged.iter().take(joint_count)) {
            *destination = *source;
        }
        Ok(())
    }

    /// Skin mesh positions and normals into the preallocated buffers.
    ///
    /// Validation before computation:
    ///
    /// - `weights.len()` must equal `mesh.vertices.len()`, otherwise
    ///   [`SkinningError::LengthMismatch`] is returned;
    /// - `mesh.vertices.len()` must not exceed the instance capacity,
    ///   otherwise [`SkinningError::OutputTooSmall`] is returned;
    /// - every weight must satisfy the [`SkinWeights::validate`] contract
    ///   against the palette size (errors carry the offending vertex index);
    /// - vertex positions and mesh normals must be finite.
    ///
    /// A mesh smaller than the instance capacity is allowed and updates only
    /// the first `mesh.vertices.len()` output vertices; the active vertex
    /// count becomes the mesh vertex count. Results are computed into scratch
    /// buffers and committed only on success, so no error leaves partial
    /// output mutations. When the mesh has no normals, the normal output is
    /// logically emptied and the tangent output is emptied, while positions
    /// are updated. The vertex loop performs no allocation, pushes, string
    /// formatting, or hash-map operations.
    pub fn skin(
        &mut self,
        mesh: &MeshAsset,
        weights: &[SkinWeights],
        mode: SkinningMode,
    ) -> Result<(), SkinningError> {
        self.skin_impl(mesh, weights, None, mode)
    }

    /// Skin already-morphed base attributes (morph must be applied BEFORE skinning).
    ///
    /// This is the CPU reference composition path: caller applies morph deltas to
    /// base mesh positions/normals/tangents, then passes the morphed buffers here.
    /// The same validation/transactional/determinism rules as [`Self::skin`] apply.
    fn validate_skin_morphed_inputs(
        &self,
        positions: &[[f32; 3]],
        normals: Option<&[[f32; 3]]>,
        tangents: Option<&[[f32; 3]]>,
        weights: &[SkinWeights],
    ) -> Result<usize, SkinningError> {
        let vertex_count = positions.len();
        validate_vertex_count(vertex_count)?;
        if weights.len() != vertex_count {
            return Err(SkinningError::LengthMismatch {
                weights: weights.len(),
                vertices: vertex_count,
            });
        }
        let capacity = self.positions.len();
        if vertex_count > capacity {
            return Err(SkinningError::OutputTooSmall {
                required: vertex_count,
                available: capacity,
            });
        }
        if let Some(n) = normals {
            if n.len() != vertex_count {
                return Err(SkinningError::LengthMismatch {
                    weights: n.len(),
                    vertices: vertex_count,
                });
            }
        }
        if let Some(t) = tangents {
            if t.len() != vertex_count {
                return Err(SkinningError::LengthMismatch {
                    weights: t.len(),
                    vertices: vertex_count,
                });
            }
        }
        if positions
            .iter()
            .chain(normals.into_iter().flatten())
            .chain(tangents.into_iter().flatten())
            .any(|vector| vector.iter().any(|value| !value.is_finite()))
        {
            return Err(SkinningError::Ga(GaError::NonFinite));
        }
        let joint_count = self.palette.len();
        for (index, entry) in weights.iter().enumerate() {
            entry.validate_at(joint_count, index)?;
        }
        Ok(vertex_count)
    }

    pub fn skin_morphed(
        &mut self,
        positions: &[[f32; 3]],
        normals: Option<&[[f32; 3]]>,
        tangents: Option<&[[f32; 3]]>,
        weights: &[SkinWeights],
        mode: SkinningMode,
    ) -> Result<(), SkinningError> {
        let vertex_count =
            self.validate_skin_morphed_inputs(positions, normals, tangents, weights)?;
        let has_normals = normals.is_some();
        let has_tangents = tangents.is_some();
        let work_positions_len = self.work_positions.len();
        let work_normals_len = self.work_normals.len();
        let work_tangents_len = self.work_tangents.len();
        let palette: &[Motor] = &self.palette;
        let work_positions = &mut self.work_positions;
        let work_normals = &mut self.work_normals;
        let work_tangents = &mut self.work_tangents;
        for index in 0..vertex_count {
            let position = positions[index];
            let normal = normals.map(|slice| slice[index]);
            let tangent = tangents.map(|slice| slice[index]);
            let entry = weights[index];
            let result = evaluate_vertex(position, normal, tangent, &entry, palette, mode, index)?;
            let position_slot =
                work_positions
                    .get_mut(index)
                    .ok_or(SkinningError::OutputTooSmall {
                        required: vertex_count,
                        available: work_positions_len,
                    })?;
            *position_slot = result.position;
            if has_normals {
                let value = result
                    .normal
                    .ok_or(SkinningError::DegenerateNormal { vertex: index })?;
                let slot = work_normals
                    .get_mut(index)
                    .ok_or(SkinningError::OutputTooSmall {
                        required: vertex_count,
                        available: work_normals_len,
                    })?;
                *slot = value;
            }
            if has_tangents {
                let value = result
                    .tangent
                    .ok_or(SkinningError::DegenerateNormal { vertex: index })?;
                let slot = work_tangents
                    .get_mut(index)
                    .ok_or(SkinningError::OutputTooSmall {
                        required: vertex_count,
                        available: work_tangents_len,
                    })?;
                *slot = value;
            }
        }
        commit_skin_outputs(self, vertex_count, has_normals, has_tangents)
    }

    /// Skin mesh positions, normals, and caller-supplied tangents.
    ///
    /// Behaves like [`SkinInstance::skin`] and additionally transforms
    /// `tangents` (one bind-space tangent per mesh vertex), normalises them,
    /// and orthogonalises them against the skinned normals with Gram-Schmidt.
    /// A tangent entry count different from the mesh vertex count returns
    /// [`SkinningError::LengthMismatch`]. When the mesh has no normals, the
    /// tangents are transformed and normalised without orthogonalisation.
    /// Degenerate or parallel tangents return
    /// [`SkinningError::DegenerateNormal`] with the vertex index.
    pub fn skin_with_tangents(
        &mut self,
        mesh: &MeshAsset,
        weights: &[SkinWeights],
        tangents: &[[f32; 3]],
        mode: SkinningMode,
    ) -> Result<(), SkinningError> {
        self.skin_impl(mesh, weights, Some(tangents), mode)
    }

    fn skin_impl(
        &mut self,
        mesh: &MeshAsset,
        weights: &[SkinWeights],
        tangents: Option<&[[f32; 3]]>,
        mode: SkinningMode,
    ) -> Result<(), SkinningError> {
        let capacity = self.positions.len();
        validate_skin_inputs(mesh, weights, tangents, self.palette.len(), capacity)?;
        let vertex_count = mesh.vertices.len();
        let mesh_normals = mesh.normals();
        let has_normals = mesh_normals.is_some();
        let has_tangents = tangents.is_some();
        let work_positions_len = self.work_positions.len();
        let work_normals_len = self.work_normals.len();
        let work_tangents_len = self.work_tangents.len();
        let palette: &[Motor] = &self.palette;
        let work_positions = &mut self.work_positions;
        let work_normals = &mut self.work_normals;
        let work_tangents = &mut self.work_tangents;
        for index in 0..vertex_count {
            let position = mesh
                .vertices
                .get(index)
                .map(|vertex| vertex.position)
                .ok_or(SkinningError::LengthMismatch {
                    weights: mesh.vertices.len(),
                    vertices: vertex_count,
                })?;
            let normal = match mesh_normals {
                Some(slice) => Some(slice.get(index).copied().ok_or(
                    SkinningError::LengthMismatch {
                        weights: slice.len(),
                        vertices: vertex_count,
                    },
                )?),
                None => None,
            };
            let tangent = match tangents {
                Some(slice) => Some(slice.get(index).copied().ok_or(
                    SkinningError::LengthMismatch {
                        weights: slice.len(),
                        vertices: vertex_count,
                    },
                )?),
                None => None,
            };
            let entry = weights.get(index).ok_or(SkinningError::LengthMismatch {
                weights: weights.len(),
                vertices: vertex_count,
            })?;
            let result = evaluate_vertex(position, normal, tangent, entry, palette, mode, index)?;
            let position_slot =
                work_positions
                    .get_mut(index)
                    .ok_or(SkinningError::OutputTooSmall {
                        required: vertex_count,
                        available: work_positions_len,
                    })?;
            *position_slot = result.position;
            if has_normals {
                let value = result
                    .normal
                    .ok_or(SkinningError::DegenerateNormal { vertex: index })?;
                let slot = work_normals
                    .get_mut(index)
                    .ok_or(SkinningError::OutputTooSmall {
                        required: vertex_count,
                        available: work_normals_len,
                    })?;
                *slot = value;
            }
            if has_tangents {
                let value = result
                    .tangent
                    .ok_or(SkinningError::DegenerateNormal { vertex: index })?;
                let slot = work_tangents
                    .get_mut(index)
                    .ok_or(SkinningError::OutputTooSmall {
                        required: vertex_count,
                        available: work_tangents_len,
                    })?;
                *slot = value;
            }
        }
        commit_skin_outputs(self, vertex_count, has_normals, has_tangents)
    }

    /// Borrow the joint palette.
    #[must_use]
    pub fn palette(&self) -> &[Motor] {
        &self.palette
    }

    /// Borrow the currently active output positions.
    #[must_use]
    pub fn positions(&self) -> &[[f32; 3]] {
        self.positions.get(..self.active_vertices).unwrap_or(&[])
    }

    /// Borrow the active skinned normals (empty after skinning a mesh without
    /// normals or before the first skinning call).
    #[must_use]
    pub fn normals(&self) -> &[[f32; 3]] {
        self.normals.get(..self.normals_len).unwrap_or(&[])
    }

    /// Borrow the active skinned tangents (empty unless the last successful
    /// call was [`SkinInstance::skin_with_tangents`]).
    #[must_use]
    pub fn tangents(&self) -> &[[f32; 3]] {
        self.tangents.get(..self.tangents_len).unwrap_or(&[])
    }

    /// Number of active output vertices.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.active_vertices
    }

    /// Number of allocated output vertices.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.positions.len()
    }

    /// Palette joint count.
    #[must_use]
    pub fn joint_count(&self) -> usize {
        self.palette.len()
    }
}

fn validate_vertex_count(vertices: usize) -> Result<(), SkinningError> {
    if vertices > MAX_VERTICES {
        Err(SkinningError::TooManyVertices {
            count: vertices,
            limit: MAX_VERTICES,
        })
    } else {
        Ok(())
    }
}

fn zero_vec3(len: usize) -> Result<Vec<[f32; 3]>, SkinningError> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(len)
        .map_err(|_| SkinningError::AllocationFailed { count: len })?;
    buffer.resize(len, [0.0; 3]);
    Ok(buffer)
}

fn validate_skin_inputs(
    mesh: &MeshAsset,
    weights: &[SkinWeights],
    tangents: Option<&[[f32; 3]]>,
    joint_count: usize,
    capacity: usize,
) -> Result<(), SkinningError> {
    let vertex_count = mesh.vertices.len();
    validate_vertex_count(vertex_count)?;
    if weights.len() != vertex_count {
        return Err(SkinningError::LengthMismatch {
            weights: weights.len(),
            vertices: vertex_count,
        });
    }
    if let Some(tangent_slice) = tangents {
        if tangent_slice.len() != vertex_count {
            return Err(SkinningError::LengthMismatch {
                weights: tangent_slice.len(),
                vertices: vertex_count,
            });
        }
        if tangent_slice
            .iter()
            .any(|tangent| tangent.iter().any(|component| !component.is_finite()))
        {
            return Err(SkinningError::Ga(GaError::NonFinite));
        }
    }
    if vertex_count > capacity {
        return Err(SkinningError::OutputTooSmall {
            required: vertex_count,
            available: capacity,
        });
    }
    if let Some(normal_slice) = mesh.normals() {
        if normal_slice.len() != vertex_count {
            return Err(SkinningError::LengthMismatch {
                weights: normal_slice.len(),
                vertices: vertex_count,
            });
        }
        if normal_slice
            .iter()
            .any(|normal| normal.iter().any(|component| !component.is_finite()))
        {
            return Err(SkinningError::Ga(GaError::NonFinite));
        }
    }
    if mesh.vertices.iter().any(|vertex| {
        vertex
            .position
            .iter()
            .any(|component| !component.is_finite())
    }) {
        return Err(SkinningError::Ga(GaError::NonFinite));
    }
    for (index, entry) in weights.iter().enumerate() {
        entry.validate_at(joint_count, index)?;
    }
    Ok(())
}

fn commit_skin_outputs(
    instance: &mut SkinInstance,
    vertex_count: usize,
    has_normals: bool,
    has_tangents: bool,
) -> Result<(), SkinningError> {
    let capacity = instance.positions.len();
    let outputs_valid = vertex_count <= capacity
        && instance.work_positions.len() >= vertex_count
        && (!has_normals
            || (instance.normals.len() >= vertex_count
                && instance.work_normals.len() >= vertex_count))
        && (!has_tangents
            || (instance.tangents.len() >= vertex_count
                && instance.work_tangents.len() >= vertex_count));
    if !outputs_valid {
        return Err(SkinningError::OutputTooSmall {
            required: vertex_count,
            available: capacity,
        });
    }
    let SkinInstance {
        positions,
        normals,
        tangents: tangent_output,
        work_positions,
        work_normals,
        work_tangents,
        active_vertices,
        normals_len,
        tangents_len,
        ..
    } = instance;
    for (slot, value) in positions
        .iter_mut()
        .zip(work_positions.iter())
        .take(vertex_count)
    {
        *slot = *value;
    }
    if has_normals {
        for (slot, value) in normals
            .iter_mut()
            .zip(work_normals.iter())
            .take(vertex_count)
        {
            *slot = *value;
        }
        *normals_len = vertex_count;
    } else {
        *normals_len = 0;
    }
    if has_tangents {
        for (slot, value) in tangent_output
            .iter_mut()
            .zip(work_tangents.iter())
            .take(vertex_count)
        {
            *slot = *value;
        }
        *tangents_len = vertex_count;
    } else {
        *tangents_len = 0;
    }
    *active_vertices = vertex_count;
    Ok(())
}

fn checked_f32(value: f64) -> Result<f32, GaError> {
    if !value.is_finite() || value.abs() > f64::from(f32::MAX) {
        return Err(GaError::NonFinite);
    }
    Ok(value as f32)
}

fn normalize_components(values: [f64; 3], vertex: usize) -> Result<[f32; 3], SkinningError> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(SkinningError::Ga(GaError::NonFinite));
    }
    let length_squared = values[0] * values[0] + values[1] * values[1] + values[2] * values[2];
    if !length_squared.is_finite() {
        return Err(SkinningError::Ga(GaError::NonFinite));
    }
    let length = length_squared.sqrt();
    if !length.is_finite() {
        return Err(SkinningError::Ga(GaError::NonFinite));
    }
    if length <= f64::from(EPSILON) {
        return Err(SkinningError::DegenerateNormal { vertex });
    }
    let inverse = 1.0 / length;
    Ok([
        checked_f32(values[0] * inverse)?,
        checked_f32(values[1] * inverse)?,
        checked_f32(values[2] * inverse)?,
    ])
}

fn to_f64_components(values: [f32; 3]) -> [f64; 3] {
    [
        f64::from(values[0]),
        f64::from(values[1]),
        f64::from(values[2]),
    ]
}

fn first_influence_direction(
    palette: &[Motor],
    weights: &SkinWeights,
    direction: [f32; 3],
    vertex: usize,
) -> Result<[f32; 3], SkinningError> {
    for (&joint, &weight) in weights.joints.iter().zip(weights.weights.iter()) {
        if weight > 0.0 {
            let motor = palette
                .get(joint as usize)
                .ok_or(SkinningError::InvalidJoint { vertex, joint })?;
            let transformed = motor.transform_direction(direction)?;
            return normalize_components(to_f64_components(transformed), vertex);
        }
    }
    Err(SkinningError::DegenerateWeights { vertex })
}

fn lbs_direction(
    palette: &[Motor],
    weights: &SkinWeights,
    direction: [f32; 3],
    vertex: usize,
) -> Result<[f32; 3], SkinningError> {
    let mut accumulator = [0.0f64; 3];
    for (&joint, &weight) in weights.joints.iter().zip(weights.weights.iter()) {
        if weight <= 0.0 {
            continue;
        }
        let motor = palette
            .get(joint as usize)
            .ok_or(SkinningError::InvalidJoint { vertex, joint })?;
        let transformed = motor.transform_direction(direction)?;
        let weight64 = f64::from(weight);
        accumulator[0] += weight64 * f64::from(transformed[0]);
        accumulator[1] += weight64 * f64::from(transformed[1]);
        accumulator[2] += weight64 * f64::from(transformed[2]);
    }
    match normalize_components(accumulator, vertex) {
        Ok(normalized) => Ok(normalized),
        Err(SkinningError::DegenerateNormal { .. }) => {
            first_influence_direction(palette, weights, direction, vertex)
        }
        Err(other) => Err(other),
    }
}

fn orthogonalize_tangent(
    tangent: [f32; 3],
    normal: [f32; 3],
    vertex: usize,
) -> Result<[f32; 3], SkinningError> {
    let tangent64 = to_f64_components(tangent);
    let normal64 = to_f64_components(normal);
    let dot = tangent64[0] * normal64[0] + tangent64[1] * normal64[1] + tangent64[2] * normal64[2];
    let orthonormal = [
        tangent64[0] - normal64[0] * dot,
        tangent64[1] - normal64[1] * dot,
        tangent64[2] - normal64[2] * dot,
    ];
    normalize_components(orthonormal, vertex)
}

fn evaluate_lbs(
    position: [f32; 3],
    normal: Option<[f32; 3]>,
    tangent: Option<[f32; 3]>,
    weights: &SkinWeights,
    palette: &[Motor],
    vertex: usize,
) -> Result<SkinnedVertex, SkinningError> {
    let mut accumulator = [0.0f64; 3];
    for (&joint, &weight) in weights.joints.iter().zip(weights.weights.iter()) {
        if weight <= 0.0 {
            continue;
        }
        let motor = palette
            .get(joint as usize)
            .ok_or(SkinningError::InvalidJoint { vertex, joint })?;
        let transformed = motor.apply_point(position)?;
        let weight64 = f64::from(weight);
        accumulator[0] += weight64 * f64::from(transformed[0]);
        accumulator[1] += weight64 * f64::from(transformed[1]);
        accumulator[2] += weight64 * f64::from(transformed[2]);
    }
    let out_position = [
        checked_f32(accumulator[0])?,
        checked_f32(accumulator[1])?,
        checked_f32(accumulator[2])?,
    ];
    let out_normal = match normal {
        Some(direction) => Some(lbs_direction(palette, weights, direction, vertex)?),
        None => None,
    };
    let out_tangent = match tangent {
        Some(direction) => {
            let normalized = lbs_direction(palette, weights, direction, vertex)?;
            Some(match out_normal {
                Some(normal_value) => orthogonalize_tangent(normalized, normal_value, vertex)?,
                None => normalized,
            })
        }
        None => None,
    };
    Ok(SkinnedVertex {
        position: out_position,
        normal: out_normal,
        tangent: out_tangent,
    })
}

fn blend_influences(
    palette: &[Motor],
    weights: &SkinWeights,
    vertex: usize,
) -> Result<Motor, SkinningError> {
    let mut influences = [(Motor::identity(), 0.0f32); MAX_INFLUENCES];
    let mut count = 0usize;
    for (&joint, &weight) in weights.joints.iter().zip(weights.weights.iter()) {
        if weight <= 0.0 {
            continue;
        }
        let motor = *palette
            .get(joint as usize)
            .ok_or(SkinningError::InvalidJoint { vertex, joint })?;
        let slot = influences
            .get_mut(count)
            .ok_or(SkinningError::DegenerateWeights { vertex })?;
        *slot = (motor, weight);
        count += 1;
    }
    if count == 0 {
        return Err(SkinningError::DegenerateWeights { vertex });
    }
    let slice = influences
        .get(..count)
        .ok_or(SkinningError::DegenerateWeights { vertex })?;
    Motor::blend(slice).map_err(SkinningError::Ga)
}

fn evaluate_dqs(
    position: [f32; 3],
    normal: Option<[f32; 3]>,
    tangent: Option<[f32; 3]>,
    weights: &SkinWeights,
    palette: &[Motor],
    vertex: usize,
) -> Result<SkinnedVertex, SkinningError> {
    let blended = blend_influences(palette, weights, vertex)?;
    let out_position = blended.apply_point(position)?;
    let out_normal = match normal {
        Some(direction) => {
            let transformed = blended.transform_direction(direction)?;
            Some(normalize_components(
                to_f64_components(transformed),
                vertex,
            )?)
        }
        None => None,
    };
    let out_tangent = match tangent {
        Some(direction) => {
            let transformed = blended.transform_direction(direction)?;
            let normalized = normalize_components(to_f64_components(transformed), vertex)?;
            Some(match out_normal {
                Some(normal_value) => orthogonalize_tangent(normalized, normal_value, vertex)?,
                None => normalized,
            })
        }
        None => None,
    };
    Ok(SkinnedVertex {
        position: out_position,
        normal: out_normal,
        tangent: out_tangent,
    })
}

fn evaluate_vertex(
    position: [f32; 3],
    normal: Option<[f32; 3]>,
    tangent: Option<[f32; 3]>,
    weights: &SkinWeights,
    palette: &[Motor],
    mode: SkinningMode,
    vertex: usize,
) -> Result<SkinnedVertex, SkinningError> {
    match mode {
        SkinningMode::Lbs => evaluate_lbs(position, normal, tangent, weights, palette, vertex),
        SkinningMode::DualQuaternion => {
            evaluate_dqs(position, normal, tangent, weights, palette, vertex)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::{MeshAsset, Vertex3};
    use crate::skeleton::{JointLimits, Pose, RestJoint, SkeletonAsset, SkeletonError};
    use std::error::Error;
    use std::f32::consts::{FRAC_PI_2, PI};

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

    fn two_joint_identity_skeleton() -> SkeletonAsset {
        SkeletonAsset::from_rest_pose(vec![
            rest_joint("root", None, Motor::identity()),
            rest_joint("child", Some(0), Motor::identity()),
        ])
        .unwrap()
    }

    fn four_joint_identity_skeleton() -> SkeletonAsset {
        let joints = (0..4)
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
            .collect();
        SkeletonAsset::from_rest_pose(joints).unwrap()
    }

    fn eight_joint_identity_skeleton() -> SkeletonAsset {
        let joints = (0..MAX_INFLUENCES)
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
            .collect();
        SkeletonAsset::from_rest_pose(joints).unwrap()
    }

    fn sample_skeleton() -> SkeletonAsset {
        SkeletonAsset::from_rest_pose(vec![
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
        ])
        .unwrap()
    }

    fn pose_with_worlds(skeleton: &SkeletonAsset, worlds: &[Motor]) -> Pose {
        let mut pose = Pose::new(skeleton);
        for (index, joint) in skeleton.joints().iter().enumerate() {
            let world = *worlds.get(index).unwrap();
            let local = match joint.parent {
                None => world,
                Some(parent) => {
                    let parent_world = *worlds.get(parent as usize).unwrap();
                    let inverse_parent = parent_world.inverse().unwrap();
                    compose(&inverse_parent, &world)
                }
            };
            pose.set_local(index, local).unwrap();
        }
        pose.update_world(skeleton).unwrap();
        pose
    }

    fn mesh_positions_only(positions: &[[f32; 3]]) -> MeshAsset {
        let vertices = positions
            .iter()
            .map(|position| Vertex3::new(*position, [0.0, 0.0]))
            .collect();
        MeshAsset::new(vertices, vec![]).unwrap()
    }

    fn mesh_with_normals(positions: &[[f32; 3]], normals: &[[f32; 3]]) -> MeshAsset {
        mesh_positions_only(positions)
            .with_normals(normals.to_vec())
            .unwrap()
    }

    fn assert_close(actual: f32, expected: f32, tolerance: f32) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected}, got {actual} with tolerance {tolerance}"
        );
    }

    fn assert_point_close(actual: [f32; 3], expected: [f32; 3], tolerance: f32) {
        for axis in 0..3 {
            assert!(
                (actual[axis] - expected[axis]).abs() <= tolerance,
                "axis {axis}: expected {expected:?}, got {actual:?}"
            );
        }
    }

    fn length(vector: [f32; 3]) -> f32 {
        (vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]).sqrt()
    }

    fn dot(lhs: [f32; 3], rhs: [f32; 3]) -> f32 {
        lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2]
    }

    fn assert_finite(vector: [f32; 3]) {
        assert!(vector.iter().all(|component| component.is_finite()));
    }

    #[test]
    fn canonicalize_selects_top_eight_and_preserves_four_influence_compat() {
        let weights = SkinWeights::canonicalize(&[
            (0, 0.05),
            (1, 0.25),
            (2, 0.20),
            (3, 0.10),
            (4, 0.30),
            (5, 0.10),
        ])
        .unwrap();
        assert_eq!(weights.joints[..6], [4, 1, 2, 3, 5, 0]);
        assert_eq!(weights.joints[6..], [0, 0]);
        assert_close(weights.weights[0], 0.30, 1.0e-6);
        assert_close(weights.weights[1], 0.25, 1.0e-6);
        assert_close(weights.weights[2], 0.20, 1.0e-6);
        assert_close(weights.weights[3], 0.10, 1.0e-6);
        assert_close(weights.weights[5], 0.05, 1.0e-6);
        assert_close(weights.sum(), 1.0, 1.0e-6);
        assert!(!weights.is_empty());
        assert_eq!(weights.active_count(), 6);
        assert!(weights.uses_second_block());
        assert_eq!(
            SkinWeights::from_influences(&[
                (4, 0.3),
                (1, 0.25),
                (2, 0.2),
                (3, 0.1),
                (5, 0.1),
                (0, 0.05)
            ]),
            Ok(weights)
        );

        // Ten raw influences are truncated to the top eight after sorting.
        let ten = SkinWeights::canonicalize(&[
            (0, 0.05),
            (1, 0.15),
            (2, 0.25),
            (3, 0.35),
            (4, 0.02),
            (5, 0.03),
            (6, 0.04),
            (7, 0.01),
            (8, 0.05),
            (9, 0.05),
        ])
        .unwrap();
        assert_eq!(ten.joints, [3, 2, 1, 0, 8, 9, 6, 5]);
        assert_eq!(ten.active_count(), MAX_INFLUENCES);
        assert_close(ten.sum(), 1.0, 1.0e-6);

        // Legacy four-influence data is identical to its historical canonical
        // result and leaves the second block zeroed.
        let legacy =
            SkinWeights::canonicalize(&[(4, 0.30), (1, 0.25), (2, 0.20), (3, 0.10)]).unwrap();
        assert_eq!(legacy.joints[..4], [4, 1, 2, 3]);
        assert_eq!(legacy.joints[4..], [0, 0, 0, 0]);
        assert_close(legacy.weights[0], 0.30 / 0.85, 1.0e-6);
        assert_close(legacy.weights[1], 0.25 / 0.85, 1.0e-6);
        assert_close(legacy.weights[2], 0.20 / 0.85, 1.0e-6);
        assert_close(legacy.weights[3], 0.10 / 0.85, 1.0e-6);
        assert_eq!(legacy.weights[4..], [0.0, 0.0, 0.0, 0.0]);
        assert!(!legacy.uses_second_block());
        assert_eq!(
            legacy,
            SkinWeights::from_legacy4(
                [4, 1, 2, 3],
                [
                    legacy.weights[0],
                    legacy.weights[1],
                    legacy.weights[2],
                    legacy.weights[3],
                ]
            )
        );
    }

    #[test]
    fn canonicalize_breaks_ties_by_joint_and_ignores_order() {
        let forward =
            SkinWeights::canonicalize(&[(5, 0.25), (2, 0.25), (4, 0.25), (1, 0.25)]).unwrap();
        let reverse =
            SkinWeights::canonicalize(&[(1, 0.25), (4, 0.25), (2, 0.25), (5, 0.25)]).unwrap();
        assert_eq!(forward, reverse);
        assert_eq!(forward.joints[..4], [1, 2, 4, 5]);
        assert_eq!(forward.joints[4..], [0, 0, 0, 0]);
        for weight in &forward.weights[..4] {
            assert_close(*weight, 0.25, 1.0e-6);
        }
        assert_eq!(forward.weights[4..], [0.0, 0.0, 0.0, 0.0]);
        assert!(!forward.uses_second_block());
    }

    #[test]
    fn canonicalize_discards_micro_weights_merges_duplicates_and_pads() {
        let weights = SkinWeights::canonicalize(&[
            (3, EPSILON),
            (3, EPSILON * 0.5),
            (0, -0.0),
            (2, 0.4),
            (2, 0.1),
            (7, 0.5),
        ])
        .unwrap();
        assert_eq!(weights.joints, [2, 7, 0, 0, 0, 0, 0, 0]);
        assert_close(weights.weights[0], 0.5, 1.0e-6);
        assert_close(weights.weights[1], 0.5, 1.0e-6);
        for slot in 2..MAX_INFLUENCES {
            assert_eq!(weights.weights[slot], 0.0);
            assert_eq!(weights.joints[slot], 0);
        }

        let tiny_only = SkinWeights::canonicalize(&[(1, EPSILON * 0.5)]);
        assert_eq!(
            tiny_only,
            Err(SkinningError::DegenerateWeights { vertex: 0 })
        );
        assert_eq!(
            SkinWeights::canonicalize(&[]),
            Err(SkinningError::DegenerateWeights { vertex: 0 })
        );
        assert_eq!(
            SkinWeights::canonicalize(&[(0, -1.0)]),
            Err(SkinningError::InvalidWeight { vertex: 0 })
        );
        assert_eq!(
            SkinWeights::canonicalize(&[(0, f32::NAN)]),
            Err(SkinningError::InvalidWeight { vertex: 0 })
        );
        assert_eq!(
            SkinWeights::canonicalize(&[(0, f32::INFINITY)]),
            Err(SkinningError::InvalidWeight { vertex: 0 })
        );
        let merged_overflow = SkinWeights::canonicalize(&[(0, f32::MAX), (0, f32::MAX)]);
        assert_eq!(
            merged_overflow,
            Err(SkinningError::InvalidWeight { vertex: 0 })
        );
    }

    #[test]
    fn weights_validate_rigid_sum_and_range_checks() {
        let rigid = SkinWeights::rigid(2);
        assert_eq!(rigid.joints, [2, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(rigid.weights, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(rigid.validate(3), Ok(()));
        assert_eq!(rigid.sum(), 1.0);
        assert!(!rigid.is_empty());
        assert_eq!(
            rigid.validate(2),
            Err(SkinningError::InvalidJoint {
                vertex: 0,
                joint: 2
            })
        );

        let mut zero_slot_joint = rigid;
        zero_slot_joint.joints[3] = u16::MAX;
        assert_eq!(zero_slot_joint.validate(3), Ok(()));

        let bad_sum = SkinWeights {
            joints: [0, 1, 0, 0, 0, 0, 0, 0],
            weights: [0.5, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        };
        assert_eq!(
            bad_sum.validate(2),
            Err(SkinningError::InvalidWeight { vertex: 0 })
        );
        let nan = SkinWeights {
            joints: [0; 8],
            weights: [f32::NAN, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        };
        assert_eq!(
            nan.validate(2),
            Err(SkinningError::InvalidWeight { vertex: 0 })
        );
        let negative = SkinWeights {
            joints: [0; 8],
            weights: [-0.1, 1.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        };
        assert_eq!(
            negative.validate(2),
            Err(SkinningError::InvalidWeight { vertex: 0 })
        );
        let empty = SkinWeights {
            joints: [0; 8],
            weights: [0.0; 8],
        };
        assert!(empty.is_empty());
        assert_eq!(
            empty.validate(2),
            Err(SkinningError::DegenerateWeights { vertex: 0 })
        );
        assert_eq!(SkinWeights::rigid(0), SkinWeights::rigid(0));
        assert_ne!(SkinWeights::rigid(0), SkinWeights::rigid(1));
    }

    #[test]
    fn lbs_candy_wrapper_matches_analytic_oracle() {
        let skeleton = two_joint_identity_skeleton();
        let radius = 2.0f32;
        let mesh = mesh_positions_only(&[[radius, 0.0, 0.0]]);
        let weights = [SkinWeights::canonicalize(&[(0, 0.5), (1, 0.5)]).unwrap()];
        let mut instance = SkinInstance::new(&skeleton, 1);
        for &degrees in &[90.0f32, 180.0f32] {
            let half = degrees.to_radians() * 0.5;
            let worlds = [
                rotation([0.0, 1.0, 0.0], half),
                rotation([0.0, 1.0, 0.0], -half),
            ];
            let pose = pose_with_worlds(&skeleton, &worlds);
            instance.update_palette(&skeleton, &pose).unwrap();
            instance.skin(&mesh, &weights, SkinningMode::Lbs).unwrap();
            let position = instance.positions()[0];
            assert_finite(position);
            let expected_radius = if degrees == 90.0 {
                radius * 45.0f32.to_radians().cos()
            } else {
                0.0
            };
            assert_close(length(position), expected_radius, 1.0e-4);
        }
    }

    #[test]
    fn dqs_candy_wrapper_preserves_radius_and_registers_finite() {
        let skeleton = two_joint_identity_skeleton();
        let radius = 2.0f32;
        let mesh = mesh_with_normals(
            &[[radius, 0.0, 0.0], [0.0, 3.0, 0.0]],
            &[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        );
        let weights = [
            SkinWeights::canonicalize(&[(0, 0.5), (1, 0.5)]).unwrap(),
            SkinWeights::canonicalize(&[(0, 0.5), (1, 0.5)]).unwrap(),
        ];
        let mut instance = SkinInstance::new(&skeleton, 2);
        for &degrees in &[90.0f32, 180.0f32] {
            let half = degrees.to_radians() * 0.5;
            let worlds = [
                rotation([0.0, 1.0, 0.0], half),
                rotation([0.0, 1.0, 0.0], -half),
            ];
            let pose = pose_with_worlds(&skeleton, &worlds);
            instance.update_palette(&skeleton, &pose).unwrap();
            instance
                .skin(&mesh, &weights, SkinningMode::DualQuaternion)
                .unwrap();
            let position = instance.positions()[0];
            assert_finite(position);
            assert_close(length(position), radius, 1.0e-4);
            let axis_position = instance.positions()[1];
            assert_finite(axis_position);
            assert_point_close(axis_position, [0.0, 3.0, 0.0], 1.0e-4);
            for normal in instance.normals() {
                assert_close(length(*normal), 1.0, 1.0e-4);
            }
        }
    }

    #[test]
    fn lbs_degenerate_normal_uses_first_influence_fallback() {
        let skeleton = two_joint_identity_skeleton();
        let mesh = mesh_with_normals(&[[2.0, 0.0, 0.0]], &[[1.0, 0.0, 0.0]]);
        let weights = [SkinWeights::canonicalize(&[(0, 0.5), (1, 0.5)]).unwrap()];
        let worlds = [
            rotation([0.0, 1.0, 0.0], FRAC_PI_2),
            rotation([0.0, 1.0, 0.0], -FRAC_PI_2),
        ];
        let pose = pose_with_worlds(&skeleton, &worlds);
        let mut instance = SkinInstance::new(&skeleton, 1);
        instance.update_palette(&skeleton, &pose).unwrap();
        instance.skin(&mesh, &weights, SkinningMode::Lbs).unwrap();
        let normal = instance.normals()[0];
        assert_finite(normal);
        assert_close(length(normal), 1.0, 1.0e-5);
        assert_point_close(normal, [0.0, 0.0, -1.0], 1.0e-4);
        assert_point_close(instance.positions()[0], [0.0, 0.0, 0.0], 1.0e-4);
    }

    #[test]
    fn identity_bind_pose_preserves_positions_normals_tangents() {
        let skeleton = sample_skeleton();
        let mut pose = Pose::new(&skeleton);
        pose.reset_to_rest(&skeleton).unwrap();
        let positions = [[0.5, -1.0, 2.0], [-0.25, 3.0, 0.75], [2.0, 0.0, -1.5]];
        let normals = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let tangents = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let mesh = mesh_with_normals(&positions, &normals);
        let weights: Vec<SkinWeights> = (0..3)
            .map(|index| SkinWeights::canonicalize(&[(index as u16, 1.0)]).unwrap())
            .collect();
        let mut instance = SkinInstance::new(&skeleton, 3);
        instance.update_palette(&skeleton, &pose).unwrap();
        for palette_motor in instance.palette() {
            assert!(palette_motor.approx_eq(&Motor::identity(), 1.0e-5));
        }
        for mode in [SkinningMode::Lbs, SkinningMode::DualQuaternion] {
            instance
                .skin_with_tangents(&mesh, &weights, &tangents, mode)
                .unwrap();
            for (actual, expected) in instance.positions().iter().zip(positions.iter()) {
                assert_point_close(*actual, *expected, 1.0e-5);
            }
            for (actual, expected) in instance.normals().iter().zip(normals.iter()) {
                assert_point_close(*actual, *expected, 1.0e-5);
            }
            for (actual, expected) in instance.tangents().iter().zip(tangents.iter()) {
                assert_point_close(*actual, *expected, 1.0e-5);
            }
        }
    }

    #[test]
    fn single_influence_matches_direct_motor_application() {
        let skeleton = two_joint_identity_skeleton();
        let worlds = [
            transform([0.0, 1.0, 0.0], 0.7, [1.5, -2.0, 0.25]),
            transform([1.0, 0.0, 0.0], -1.1, [-0.5, 0.75, 2.0]),
        ];
        let pose = pose_with_worlds(&skeleton, &worlds);
        let positions = [[0.3, -0.4, 1.2], [-1.0, 0.5, 0.0]];
        let normals = [[0.0, 0.6, 0.8], [1.0, 0.0, 0.0]];
        let tangents = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let mesh = mesh_with_normals(&positions, &normals);
        let weights = [SkinWeights::rigid(0), SkinWeights::rigid(1)];
        let mut instance = SkinInstance::new(&skeleton, 2);
        instance.update_palette(&skeleton, &pose).unwrap();
        for mode in [SkinningMode::Lbs, SkinningMode::DualQuaternion] {
            instance
                .skin_with_tangents(&mesh, &weights, &tangents, mode)
                .unwrap();
            for index in 0..2 {
                let motor = instance.palette()[index];
                let expected_position = motor.apply_point(positions[index]).unwrap();
                assert_point_close(instance.positions()[index], expected_position, TOL);
                let expected_normal = motor.transform_direction(normals[index]).unwrap();
                let expected_normal_len = length(expected_normal);
                let scaled_normal = [
                    expected_normal[0] / expected_normal_len,
                    expected_normal[1] / expected_normal_len,
                    expected_normal[2] / expected_normal_len,
                ];
                assert_point_close(instance.normals()[index], scaled_normal, TOL);
            }
        }
    }

    #[test]
    fn multi_influence_matches_independent_reference() {
        let skeleton = four_joint_identity_skeleton();
        let worlds = [
            transform([0.0, 0.0, 1.0], 0.5, [1.0, 0.0, 0.0]),
            transform([0.0, 1.0, 0.0], 1.2, [0.0, 2.0, -0.5]),
            transform([1.0, 0.0, 0.0], -0.8, [-0.25, 0.5, 1.5]),
            transform([1.0, 1.0, 0.0], 0.35, [0.5, -1.25, 0.75]),
        ];
        let pose = pose_with_worlds(&skeleton, &worlds);
        let positions = [[0.4, -0.6, 0.9], [-0.7, 1.1, 0.2], [1.3, 0.2, -0.8]];
        let normals = [[0.3, 0.8, 0.519_615_2], [0.0, 0.0, 1.0], [0.6, 0.0, 0.8]];
        let mesh = mesh_with_normals(&positions, &normals);
        let weight_sets = [
            SkinWeights::canonicalize(&[(0, 0.6), (1, 0.4)]).unwrap(),
            SkinWeights::canonicalize(&[(0, 0.5), (2, 0.3), (3, 0.2)]).unwrap(),
            SkinWeights::canonicalize(&[(0, 0.4), (1, 0.3), (2, 0.2), (3, 0.1)]).unwrap(),
        ];
        let mut instance = SkinInstance::new(&skeleton, 3);
        instance.update_palette(&skeleton, &pose).unwrap();
        let palette = instance.palette().to_vec();

        instance
            .skin(&mesh, &weight_sets, SkinningMode::Lbs)
            .unwrap();
        for index in 0..3 {
            let entry = weight_sets[index];
            let mut accumulator = [0.0f64; 3];
            for (&joint, &weight) in entry.joints.iter().zip(entry.weights.iter()) {
                if weight <= 0.0 {
                    continue;
                }
                let transformed = palette[joint as usize]
                    .apply_point(positions[index])
                    .unwrap();
                for axis in 0..3 {
                    accumulator[axis] += f64::from(weight) * f64::from(transformed[axis]);
                }
            }
            let expected = [
                accumulator[0] as f32,
                accumulator[1] as f32,
                accumulator[2] as f32,
            ];
            assert_point_close(instance.positions()[index], expected, TOL);
        }

        instance
            .skin(&mesh, &weight_sets, SkinningMode::DualQuaternion)
            .unwrap();
        for index in 0..3 {
            let entry = weight_sets[index];
            let mut influences = Vec::new();
            for (&joint, &weight) in entry.joints.iter().zip(entry.weights.iter()) {
                if weight > 0.0 {
                    influences.push((palette[joint as usize], weight));
                }
            }
            let blended = Motor::blend(&influences).unwrap();
            let expected_position = blended.apply_point(positions[index]).unwrap();
            assert_point_close(instance.positions()[index], expected_position, TOL);
            let expected_normal = blended.transform_direction(normals[index]).unwrap();
            let expected_len = length(expected_normal);
            let scaled = [
                expected_normal[0] / expected_len,
                expected_normal[1] / expected_len,
                expected_normal[2] / expected_len,
            ];
            assert_point_close(instance.normals()[index], scaled, TOL);
        }
    }

    #[test]
    fn antipodal_and_large_angles_are_finite_for_both_modes() {
        let skeleton = two_joint_identity_skeleton();
        let worlds = [Motor::identity(), rotation([0.0, 1.0, 0.0], 2.0 * PI)];
        let pose = pose_with_worlds(&skeleton, &worlds);
        let positions = [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [-1.5, 0.5, 0.25]];
        let normals = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let tangents = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let mesh = mesh_with_normals(&positions, &normals);
        let weights = [
            SkinWeights::canonicalize(&[(0, 0.5), (1, 0.5)]).unwrap(),
            SkinWeights::canonicalize(&[(0, 0.7), (1, 0.3)]).unwrap(),
            SkinWeights::canonicalize(&[(0, 0.5), (1, 0.5)]).unwrap(),
        ];
        let mut instance = SkinInstance::new(&skeleton, 3);
        instance.update_palette(&skeleton, &pose).unwrap();
        for mode in [SkinningMode::Lbs, SkinningMode::DualQuaternion] {
            instance
                .skin_with_tangents(&mesh, &weights, &tangents, mode)
                .unwrap();
            for position in instance.positions() {
                assert_finite(*position);
            }
            for normal in instance.normals() {
                assert_finite(*normal);
                assert_close(length(*normal), 1.0, TOL);
            }
            for tangent in instance.tangents() {
                assert_finite(*tangent);
                assert_close(length(*tangent), 1.0, TOL);
            }
            for (normal, tangent) in instance.normals().iter().zip(instance.tangents().iter()) {
                assert!(dot(*normal, *tangent).abs() <= TOL);
            }
        }

        let skeleton_four = four_joint_identity_skeleton();
        let worlds_four = [
            rotation([0.0, 1.0, 0.0], 200.0f32.to_radians()),
            rotation([0.0, 1.0, 0.0], -130.0f32.to_radians()),
            rotation([1.0, 0.0, 0.0], 310.0f32.to_radians()),
            rotation([0.0, 0.0, 1.0], 95.0f32.to_radians()),
        ];
        let pose_four = pose_with_worlds(&skeleton_four, &worlds_four);
        let weights_four = [
            SkinWeights::canonicalize(&[(0, 0.4), (1, 0.35), (2, 0.25)]).unwrap(),
            SkinWeights::canonicalize(&[(0, 0.25), (1, 0.25), (2, 0.25), (3, 0.25)]).unwrap(),
            SkinWeights::canonicalize(&[(1, 0.8), (3, 0.2)]).unwrap(),
        ];
        let mut instance_four = SkinInstance::new(&skeleton_four, 3);
        instance_four
            .update_palette(&skeleton_four, &pose_four)
            .unwrap();
        for mode in [SkinningMode::Lbs, SkinningMode::DualQuaternion] {
            instance_four.skin(&mesh, &weights_four, mode).unwrap();
            for position in instance_four.positions() {
                assert_finite(*position);
            }
            for normal in instance_four.normals() {
                assert_finite(*normal);
                assert_close(length(*normal), 1.0, TOL);
            }
        }
    }

    #[test]
    fn translation_rotation_and_composed_transforms_match_manual_motors() {
        let skeleton = two_joint_identity_skeleton();
        let positions = [[0.5, -0.75, 1.25], [2.0, 1.0, -0.5]];
        let mesh = mesh_with_normals(&positions, &[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]);
        let cases = [
            (translation(3.0, -2.0, 1.5), translation(4.0, 0.0, 0.0)),
            (rotation([0.0, 0.0, 1.0], FRAC_PI_2), Motor::identity()),
            (
                transform([1.0, 1.0, 1.0], 0.9, [0.25, -0.5, 1.0]),
                transform([0.0, 1.0, 0.0], -0.4, [1.0, 2.0, 3.0]),
            ),
        ];
        for (first, second_offset) in cases {
            let second_world = compose(&first, &second_offset);
            let worlds = [first, second_world];
            let pose = pose_with_worlds(&skeleton, &worlds);
            let weights = [SkinWeights::rigid(0), SkinWeights::rigid(1)];
            let mut instance = SkinInstance::new(&skeleton, 2);
            instance.update_palette(&skeleton, &pose).unwrap();
            for mode in [SkinningMode::Lbs, SkinningMode::DualQuaternion] {
                instance.skin(&mesh, &weights, mode).unwrap();
                let expected0 = first.apply_point(positions[0]).unwrap();
                let expected1 = second_world.apply_point(positions[1]).unwrap();
                assert_point_close(instance.positions()[0], expected0, TOL);
                assert_point_close(instance.positions()[1], expected1, TOL);
                let expected_normal0 = first.transform_direction([0.0, 0.0, 1.0]).unwrap();
                assert_point_close(instance.normals()[0], expected_normal0, TOL);
                let expected_normal1 = second_world.transform_direction([0.0, 1.0, 0.0]).unwrap();
                assert_point_close(instance.normals()[1], expected_normal1, TOL);
            }
        }
    }

    #[test]
    fn normals_and_tangents_are_unit_and_orthogonal_with_gram_schmidt() {
        let skeleton = two_joint_identity_skeleton();
        let worlds = [
            transform([0.0, 1.0, 0.0], 0.6, [1.0, -1.0, 0.5]),
            transform([0.0, 1.0, 0.0], -1.0, [-2.0, 0.5, 1.5]),
        ];
        let pose = pose_with_worlds(&skeleton, &worlds);
        let positions = [[0.75, 0.25, -1.25], [-0.5, 1.5, 0.8], [1.0, -0.75, 0.4]];
        let normals = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.6, 0.8]];
        let tangents = [[1.0, 0.5, 0.25], [0.2, 1.0, -0.7], [0.5, -0.2, 1.0]];
        let mesh = mesh_with_normals(&positions, &normals);
        let weights = [
            SkinWeights::canonicalize(&[(0, 0.5), (1, 0.5)]).unwrap(),
            SkinWeights::canonicalize(&[(0, 0.8), (1, 0.2)]).unwrap(),
            SkinWeights::canonicalize(&[(0, 0.25), (1, 0.75)]).unwrap(),
        ];
        let mut instance = SkinInstance::new(&skeleton, 3);
        instance.update_palette(&skeleton, &pose).unwrap();
        for mode in [SkinningMode::Lbs, SkinningMode::DualQuaternion] {
            instance
                .skin_with_tangents(&mesh, &weights, &tangents, mode)
                .unwrap();
            for index in 0..3 {
                let normal = instance.normals()[index];
                let tangent = instance.tangents()[index];
                assert_finite(normal);
                assert_finite(tangent);
                assert_close(length(normal), 1.0, TOL);
                assert_close(length(tangent), 1.0, TOL);
                assert!(
                    dot(normal, tangent).abs() <= TOL,
                    "mode {mode:?} vertex {index}: dot {}",
                    dot(normal, tangent)
                );
            }
        }

        let parallel_tangents = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.6, 0.8]];
        let identity_worlds = [Motor::identity(), Motor::identity()];
        let identity_pose = pose_with_worlds(&skeleton, &identity_worlds);
        instance.update_palette(&skeleton, &identity_pose).unwrap();
        for mode in [SkinningMode::Lbs, SkinningMode::DualQuaternion] {
            let result = instance.skin_with_tangents(&mesh, &weights, &parallel_tangents, mode);
            assert_eq!(result, Err(SkinningError::DegenerateNormal { vertex: 0 }));
        }
    }

    #[test]
    fn mesh_without_normals_updates_only_positions_and_clears_views() {
        let skeleton = two_joint_identity_skeleton();
        let worlds = [translation(1.0, 0.0, 0.0), translation(0.0, 2.0, 0.0)];
        let pose = pose_with_worlds(&skeleton, &worlds);
        let positions = [[0.5, 0.5, 0.0], [-1.0, 0.25, 0.5]];
        let normals = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]];
        let mesh_with = mesh_with_normals(&positions, &normals);
        let mesh_without = mesh_positions_only(&positions);
        let weights = [SkinWeights::rigid(0), SkinWeights::rigid(1)];
        let mut instance = SkinInstance::new(&skeleton, 2);
        instance.update_palette(&skeleton, &pose).unwrap();
        instance
            .skin(&mesh_with, &weights, SkinningMode::Lbs)
            .unwrap();
        assert_eq!(instance.normals().len(), 2);
        let stored_normals = instance.normals().to_vec();
        instance
            .skin(&mesh_without, &weights, SkinningMode::Lbs)
            .unwrap();
        assert!(instance.normals().is_empty());
        assert!(instance.tangents().is_empty());
        assert_eq!(instance.positions().len(), 2);
        assert_point_close(instance.positions()[0], [1.5, 0.5, 0.0], TOL);
        assert_point_close(instance.positions()[1], [-1.0, 2.25, 0.5], TOL);
        instance
            .skin(&mesh_with, &weights, SkinningMode::Lbs)
            .unwrap();
        assert_eq!(instance.normals().len(), 2);
        assert_eq!(instance.normals(), stored_normals.as_slice());
    }

    #[test]
    fn thousand_frames_are_finite_deterministic_and_reuse_buffers() {
        let skeleton = sample_skeleton();
        let positions = [[0.5, -0.25, 1.5], [-1.0, 0.75, 0.25], [0.0, 2.0, -0.5]];
        let normals = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let mesh = mesh_with_normals(&positions, &normals);
        let weights = [
            SkinWeights::rigid(0),
            SkinWeights::canonicalize(&[(0, 0.6), (1, 0.4)]).unwrap(),
            SkinWeights::canonicalize(&[(0, 0.25), (1, 0.25), (2, 0.5)]).unwrap(),
        ];
        let mut pose = Pose::new(&skeleton);
        let mut instance = SkinInstance::new(&skeleton, 3);
        let initial_positions_ptr = instance.positions().as_ptr();
        let initial_normals_ptr = instance.normals().as_ptr();
        let initial_palette_ptr = instance.palette().as_ptr();
        for frame in 0..1000u32 {
            let time = frame as f32 * 0.01;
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
            instance.update_palette(&skeleton, &pose).unwrap();
            for mode in [SkinningMode::Lbs, SkinningMode::DualQuaternion] {
                instance.skin(&mesh, &weights, mode).unwrap();
                for position in instance.positions() {
                    assert_finite(*position);
                }
                for normal in instance.normals() {
                    assert_finite(*normal);
                    assert_close(length(*normal), 1.0, TOL);
                }
                if frame == 500 {
                    let mut fresh = SkinInstance::new(&skeleton, 3);
                    fresh.update_palette(&skeleton, &pose).unwrap();
                    fresh.skin(&mesh, &weights, mode).unwrap();
                    assert_eq!(instance.positions(), fresh.positions());
                    assert_eq!(instance.normals(), fresh.normals());
                }
            }
            assert_eq!(instance.positions().as_ptr(), initial_positions_ptr);
            assert_eq!(instance.palette().as_ptr(), initial_palette_ptr);
            assert_eq!(instance.normals().as_ptr(), initial_normals_ptr);
        }
        assert_eq!(instance.positions().len(), 3);
        assert_eq!(instance.vertex_count(), 3);
        assert_eq!(instance.capacity(), 3);
        assert_eq!(instance.joint_count(), 3);
        let first_positions = {
            instance.update_palette(&skeleton, &pose).unwrap();
            instance.skin(&mesh, &weights, SkinningMode::Lbs).unwrap();
            instance.positions().to_vec()
        };
        instance.skin(&mesh, &weights, SkinningMode::Lbs).unwrap();
        assert_eq!(instance.positions(), first_positions.as_slice());
        assert_eq!(first_positions.len(), 3);
    }

    #[test]
    fn skinned_vertex_free_function_and_validation() {
        let palette = [
            transform([0.0, 1.0, 0.0], 0.5, [1.0, 0.0, 0.0]),
            translation(0.0, 2.0, 0.0),
        ];
        let weights = SkinWeights::canonicalize(&[(0, 0.75), (1, 0.25)]).unwrap();
        for mode in [SkinningMode::Lbs, SkinningMode::DualQuaternion] {
            let result = skin_vertex(
                [0.5, 0.25, -0.75],
                Some([0.0, 1.0, 0.0]),
                Some([1.0, 0.0, 0.0]),
                &weights,
                &palette,
                mode,
            )
            .unwrap();
            assert_finite(result.position);
            let normal = result.normal.unwrap();
            let tangent = result.tangent.unwrap();
            assert_close(length(normal), 1.0, TOL);
            assert_close(length(tangent), 1.0, TOL);
            assert!(dot(normal, tangent).abs() <= TOL);
        }
        let zero_normal = skin_vertex(
            [0.0, 0.0, 0.0],
            Some([0.0, 0.0, 0.0]),
            None,
            &weights,
            &palette,
            SkinningMode::Lbs,
        );
        assert_eq!(
            zero_normal,
            Err(SkinningError::DegenerateNormal { vertex: 0 })
        );
        let invalid_weights = SkinWeights::rigid(5);
        let invalid = skin_vertex(
            [0.0, 0.0, 0.0],
            None,
            None,
            &invalid_weights,
            &palette,
            SkinningMode::Lbs,
        );
        assert_eq!(
            invalid,
            Err(SkinningError::InvalidJoint {
                vertex: 0,
                joint: 5
            })
        );
    }

    #[test]
    fn length_joint_and_output_errors_preserve_state() {
        let skeleton = two_joint_identity_skeleton();
        let worlds = [translation(1.0, 0.0, 0.0), translation(0.0, 1.0, 0.0)];
        let pose = pose_with_worlds(&skeleton, &worlds);
        let positions = [[0.5, 0.25, 0.0], [-0.25, 0.75, 1.0], [1.0, -1.0, 0.5]];
        let mesh = mesh_with_normals(&positions, &[[0.0, 0.0, 1.0]; 3]);
        let good_weights = [
            SkinWeights::rigid(0),
            SkinWeights::rigid(1),
            SkinWeights::canonicalize(&[(0, 0.5), (1, 0.5)]).unwrap(),
        ];
        let mut instance = SkinInstance::new(&skeleton, 3);
        instance.update_palette(&skeleton, &pose).unwrap();
        instance
            .skin(&mesh, &good_weights, SkinningMode::Lbs)
            .unwrap();
        let before_positions = instance.positions().to_vec();
        let before_normals = instance.normals().to_vec();
        let before_palette = instance.palette().to_vec();

        assert_eq!(
            instance.skin(&mesh, &good_weights[..2], SkinningMode::Lbs),
            Err(SkinningError::LengthMismatch {
                weights: 2,
                vertices: 3
            })
        );
        assert_eq!(instance.positions(), before_positions.as_slice());
        assert_eq!(instance.normals(), before_normals.as_slice());

        let mut bad_joint = good_weights;
        bad_joint[2] = SkinWeights::rigid(7);
        assert_eq!(
            instance.skin(&mesh, &bad_joint, SkinningMode::Lbs),
            Err(SkinningError::InvalidJoint {
                vertex: 2,
                joint: 7
            })
        );
        assert_eq!(instance.positions(), before_positions.as_slice());
        assert_eq!(instance.normals(), before_normals.as_slice());

        let mut bad_weight = good_weights;
        bad_weight[1] = SkinWeights {
            joints: [0, 1, 0, 0, 0, 0, 0, 0],
            weights: [0.5, f32::NAN, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        };
        assert_eq!(
            instance.skin(&mesh, &bad_weight, SkinningMode::Lbs),
            Err(SkinningError::InvalidWeight { vertex: 1 })
        );
        assert_eq!(instance.positions(), before_positions.as_slice());

        let mut degenerate = good_weights;
        degenerate[0] = SkinWeights {
            joints: [0; 8],
            weights: [0.0; 8],
        };
        assert_eq!(
            instance.skin(&mesh, &degenerate, SkinningMode::Lbs),
            Err(SkinningError::DegenerateWeights { vertex: 0 })
        );
        assert_eq!(instance.positions(), before_positions.as_slice());
        assert_eq!(instance.palette(), before_palette.as_slice());
    }

    #[test]
    fn output_tangent_and_palette_errors_preserve_state() {
        let skeleton = two_joint_identity_skeleton();
        let worlds = [translation(1.0, 0.0, 0.0), translation(0.0, 1.0, 0.0)];
        let pose = pose_with_worlds(&skeleton, &worlds);
        let positions = [[0.5, 0.25, 0.0], [-0.25, 0.75, 1.0], [1.0, -1.0, 0.5]];
        let mesh = mesh_with_normals(&positions, &[[0.0, 0.0, 1.0]; 3]);
        let good_weights = [
            SkinWeights::rigid(0),
            SkinWeights::rigid(1),
            SkinWeights::canonicalize(&[(0, 0.5), (1, 0.5)]).unwrap(),
        ];
        let mut instance = SkinInstance::new(&skeleton, 3);
        instance.update_palette(&skeleton, &pose).unwrap();
        instance
            .skin(&mesh, &good_weights, SkinningMode::Lbs)
            .unwrap();
        let before_positions = instance.positions().to_vec();
        let before_palette = instance.palette().to_vec();

        let mut small = SkinInstance::new(&skeleton, 2);
        small.update_palette(&skeleton, &pose).unwrap();
        let small_before = small.positions().to_vec();
        assert_eq!(
            small.skin(&mesh, &good_weights, SkinningMode::Lbs),
            Err(SkinningError::OutputTooSmall {
                required: 3,
                available: 2
            })
        );
        assert_eq!(small.positions(), small_before.as_slice());
        assert!(small.normals().is_empty());

        let tangent_mismatch = instance.skin_with_tangents(
            &mesh,
            &good_weights,
            &[[1.0, 0.0, 0.0]],
            SkinningMode::Lbs,
        );
        assert_eq!(
            tangent_mismatch,
            Err(SkinningError::LengthMismatch {
                weights: 1,
                vertices: 3
            })
        );
        assert_eq!(instance.positions(), before_positions.as_slice());

        let other_skeleton = four_joint_identity_skeleton();
        assert_eq!(
            instance.update_palette(&other_skeleton, &pose),
            Err(SkinningError::LengthMismatch {
                weights: 2,
                vertices: 4
            })
        );
        let short_pose_skeleton = sample_skeleton();
        let mut instance_sample = SkinInstance::new(&short_pose_skeleton, 1);
        let big_skeleton = four_joint_identity_skeleton();
        let big_pose = Pose::new(&big_skeleton);
        assert_eq!(
            instance_sample.update_palette(&short_pose_skeleton, &big_pose),
            Err(SkinningError::Skeleton(SkeletonError::LengthMismatch))
        );
        assert!(instance_sample
            .palette()
            .iter()
            .all(|motor| motor.approx_eq(&Motor::identity(), 0.0)));
        assert_eq!(instance.palette(), before_palette.as_slice());
    }

    #[test]
    fn degenerate_normal_and_ga_errors_are_transactional() {
        let skeleton = two_joint_identity_skeleton();
        let worlds = [
            transform([0.0, 1.0, 0.0], 0.4, [1.0, 0.0, 0.0]),
            transform([0.0, 0.0, 1.0], -0.3, [0.0, 2.0, 0.0]),
        ];
        let pose = pose_with_worlds(&skeleton, &worlds);
        let positions = [[0.5, 0.25, 0.0], [-0.25, 0.75, 1.0]];
        let mesh_good = mesh_with_normals(&positions, &[[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]);
        let mesh_bad = mesh_with_normals(&positions, &[[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]);
        let weights = [
            SkinWeights::canonicalize(&[(0, 0.5), (1, 0.5)]).unwrap(),
            SkinWeights::canonicalize(&[(0, 0.5), (1, 0.5)]).unwrap(),
        ];
        let mut instance = SkinInstance::new(&skeleton, 2);
        instance.update_palette(&skeleton, &pose).unwrap();
        instance
            .skin(&mesh_good, &weights, SkinningMode::Lbs)
            .unwrap();
        let before_positions = instance.positions().to_vec();
        let before_normals = instance.normals().to_vec();
        for mode in [SkinningMode::Lbs, SkinningMode::DualQuaternion] {
            assert_eq!(
                instance.skin(&mesh_bad, &weights, mode),
                Err(SkinningError::DegenerateNormal { vertex: 1 })
            );
            assert_eq!(instance.positions(), before_positions.as_slice());
            assert_eq!(instance.normals(), before_normals.as_slice());
        }

        let huge = 3.0e38f32;
        let huge_world = Motor::translation(huge, 0.0, 0.0).unwrap();
        let huge_pose = pose_with_worlds(&skeleton, &[huge_world, Motor::identity()]);
        instance.update_palette(&skeleton, &huge_pose).unwrap();
        let huge_mesh = mesh_positions_only(&[[huge, 0.0, 0.0], [0.0, 0.0, 0.0]]);
        let huge_weights = [SkinWeights::rigid(0), SkinWeights::rigid(0)];
        let result = instance.skin(&huge_mesh, &huge_weights, SkinningMode::Lbs);
        assert_eq!(result, Err(SkinningError::Ga(GaError::NonFinite)));
        assert_eq!(instance.positions(), before_positions.as_slice());
        assert_eq!(instance.normals(), before_normals.as_slice());
    }

    #[test]
    fn errors_display_source_clone_eq_and_from() {
        let errors = vec![
            SkinningError::LengthMismatch {
                weights: 2,
                vertices: 3,
            },
            SkinningError::InvalidWeight { vertex: 1 },
            SkinningError::DegenerateWeights { vertex: 2 },
            SkinningError::InvalidJoint {
                vertex: 3,
                joint: 9,
            },
            SkinningError::DegenerateNormal { vertex: 4 },
            SkinningError::OutputTooSmall {
                required: 5,
                available: 2,
            },
            SkinningError::Skeleton(SkeletonError::LengthMismatch),
            SkinningError::Ga(GaError::NonFinite),
        ];
        for error in &errors {
            assert!(!error.to_string().is_empty());
            let expected_source =
                matches!(error, SkinningError::Skeleton(_) | SkinningError::Ga(_));
            assert_eq!(error.source().is_some(), expected_source);
            let cloned = error.clone();
            assert_eq!(&cloned, error);
            assert_eq!(format!("{error:?}"), format!("{cloned:?}"));
        }
        assert_eq!(
            SkinningError::from(GaError::DegenerateMotor),
            SkinningError::Ga(GaError::DegenerateMotor)
        );
        assert_eq!(
            SkinningError::from(SkeletonError::LengthMismatch),
            SkinningError::Skeleton(SkeletonError::LengthMismatch)
        );
        let ga_error = SkinningError::Ga(GaError::NonFinite);
        assert_eq!(
            ga_error.source().map(ToString::to_string),
            Some(GaError::NonFinite.to_string())
        );
        let skeleton_error = SkinningError::Skeleton(SkeletonError::LengthMismatch);
        assert_eq!(
            skeleton_error.source().map(ToString::to_string),
            Some(SkeletonError::LengthMismatch.to_string())
        );
        assert_eq!(SkinningMode::default(), SkinningMode::Lbs);
        assert_eq!(MAX_INFLUENCES, 8);
        assert_eq!(LEGACY_INFLUENCES, 4);
    }

    #[test]
    fn packed_dq_palette_matches_motor_transforms_on_fixed_poses() {
        let poses = [
            Motor::identity(),
            Motor::translation(1.0, -2.0, 0.5).unwrap(),
            Motor::rotation([0.0, 1.0, 0.0], 0.75).unwrap(),
            transform([1.0, 2.0, 3.0], 0.35, [0.25, -0.5, 1.25]),
        ];
        let points = [[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [-0.5, 0.25, 4.0]];
        let dirs = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.2, 0.9, -0.1]];
        for motor in &poses {
            let packed = pack_motor_dual_quaternion(motor).unwrap();
            // Packed form must be normalized and Study-projected.
            let len = (packed.real[0] * packed.real[0]
                + packed.real[1] * packed.real[1]
                + packed.real[2] * packed.real[2]
                + packed.real[3] * packed.real[3])
                .sqrt();
            assert!((len - 1.0).abs() < 1e-5, "len={len}");
            let study = packed.real[0] * packed.dual[0]
                + packed.real[1] * packed.dual[1]
                + packed.real[2] * packed.dual[2]
                + packed.real[3] * packed.dual[3];
            assert!(study.abs() < 1e-5, "study={study}");
            for point in &points {
                let expected = motor.apply_point(*point).unwrap();
                let actual = apply_packed_dq_point(packed, *point);
                assert_point_close(actual, expected, 1e-4);
            }
            for dir in &dirs {
                let expected = motor.transform_direction(*dir).unwrap();
                let actual = apply_packed_dq_direction(packed, *dir);
                assert_point_close(actual, expected, 1e-4);
            }
        }

        let (real, dual) = pack_motor_palette_dual_quaternions(&poses).unwrap();
        assert_eq!(real.len(), poses.len());
        assert_eq!(dual.len(), poses.len());
    }

    #[test]
    fn packed_dq_blend_aligns_signs_and_matches_motor_blend() {
        let a = transform([0.0, 1.0, 0.0], 0.4, [1.0, 0.0, 0.0]);
        let b = transform([0.0, 1.0, 0.0], -0.9, [0.0, 2.0, 0.5]);
        let pa = pack_motor_dual_quaternion(&a).unwrap();
        let pb = pack_motor_dual_quaternion(&b).unwrap();
        let pb_neg = pb.negated();
        let blended_motor = Motor::blend(&[(a, 0.3), (b, 0.7)]).unwrap();
        let blended_packed = blend_packed_dual_quaternions(&[(pa, 0.3), (pb, 0.7)]).unwrap();
        let blended_neg = blend_packed_dual_quaternions(&[(pa, 0.3), (pb_neg, 0.7)]).unwrap();

        let point = [0.25, -1.0, 2.0];
        let normal = [0.0, 1.0, 0.0];
        let expected_p = blended_motor.apply_point(point).unwrap();
        let expected_n = blended_motor.transform_direction(normal).unwrap();
        assert_point_close(
            apply_packed_dq_point(blended_packed, point),
            expected_p,
            1e-3,
        );
        assert_point_close(
            apply_packed_dq_direction(blended_packed, normal),
            expected_n,
            1e-3,
        );
        // Sign-flipped source must produce the same rigid result.
        assert_point_close(apply_packed_dq_point(blended_neg, point), expected_p, 1e-3);
        assert_point_close(
            apply_packed_dq_direction(blended_neg, normal),
            expected_n,
            1e-3,
        );
    }

    #[test]
    fn canonicalize_enforces_raw_limit_and_large_weight_bounds() {
        let too_many = vec![(0u16, 1.0f32); MAX_RAW_INFLUENCES + 1];
        assert_eq!(
            SkinWeights::canonicalize(&too_many),
            Err(SkinningError::TooManyInfluences {
                count: MAX_RAW_INFLUENCES + 1,
                limit: MAX_RAW_INFLUENCES,
            })
        );
        let at_limit = vec![(3u16, 1.0f32); MAX_RAW_INFLUENCES];
        let merged = SkinWeights::canonicalize(&at_limit).unwrap();
        assert_eq!(merged.joints, [3, 0, 0, 0, 0, 0, 0, 0]);
        assert_close(merged.weights[0], 1.0, 1.0e-6);
        assert_eq!(merged.weights[1], 0.0);

        let mut mixed = Vec::with_capacity(MAX_RAW_INFLUENCES);
        for index in 0..MAX_RAW_INFLUENCES {
            mixed.push(((index % 300) as u16, 1.0f32));
        }
        let canonical = SkinWeights::canonicalize(&mixed).unwrap();
        assert_eq!(canonical.joints, [0, 1, 2, 3, 4, 5, 6, 7]);
        for weight in canonical.weights {
            assert_close(weight, 0.125, 1.0e-6);
        }

        let huge = SkinWeights::canonicalize(&[(0, f32::MAX), (1, f32::MAX)]).unwrap();
        assert_eq!(huge.joints, [0, 1, 0, 0, 0, 0, 0, 0]);
        assert_close(huge.weights[0], 0.5, 1.0e-6);
        assert_close(huge.weights[1], 0.5, 1.0e-6);
        assert_close(huge.sum(), 1.0, 1.0e-6);
    }

    #[test]
    fn try_new_enforces_vertex_limit_and_allocates_zero_capacity() {
        let skeleton = two_joint_identity_skeleton();
        let empty = SkinInstance::try_new(&skeleton, 0).unwrap();
        assert_eq!(empty.capacity(), 0);
        assert_eq!(empty.vertex_count(), 0);
        assert_eq!(empty.joint_count(), 2);
        assert!(empty.positions().is_empty());
        assert!(empty.normals().is_empty());
        assert!(empty.tangents().is_empty());

        let instance = SkinInstance::try_new(&skeleton, 3).unwrap();
        assert_eq!(instance.capacity(), 3);
        assert_eq!(instance.vertex_count(), 3);
        for position in instance.positions() {
            assert_eq!(*position, [0.0, 0.0, 0.0]);
        }
        for motor in instance.palette() {
            assert!(motor.approx_eq(&Motor::identity(), 0.0));
        }
        assert_eq!(validate_vertex_count(MAX_VERTICES), Ok(()));
        let over = MAX_VERTICES + 1;
        assert_eq!(
            validate_vertex_count(over),
            Err(SkinningError::TooManyVertices {
                count: over,
                limit: MAX_VERTICES,
            })
        );
        assert_eq!(
            SkinInstance::try_new(&skeleton, over),
            Err(SkinningError::TooManyVertices {
                count: over,
                limit: MAX_VERTICES,
            })
        );
    }

    #[test]
    fn packed_dq_blend_validates_limits_zero_weights_and_overflow() {
        let identity = PackedDualQuaternion::identity();
        let rotation_motor = rotation([0.0, 1.0, 0.0], 0.6);
        let packed_rotation = pack_motor_dual_quaternion(&rotation_motor).unwrap();
        assert_eq!(
            blend_packed_dual_quaternions(&[]),
            Err(SkinningError::DegenerateWeights { vertex: 0 })
        );
        assert_eq!(
            blend_packed_dual_quaternions(&[(identity, 0.0)]),
            Err(SkinningError::DegenerateWeights { vertex: 0 })
        );
        assert_eq!(
            blend_packed_dual_quaternions(&[(identity, EPSILON)]),
            Err(SkinningError::DegenerateWeights { vertex: 0 })
        );
        assert_eq!(
            blend_packed_dual_quaternions(&[(identity, -0.1)]),
            Err(SkinningError::InvalidWeight { vertex: 0 })
        );
        assert_eq!(
            blend_packed_dual_quaternions(&[(identity, f32::INFINITY)]),
            Err(SkinningError::InvalidWeight { vertex: 0 })
        );
        let nan_quaternion = PackedDualQuaternion {
            real: [f32::NAN, 0.0, 0.0, 1.0],
            dual: [0.0; 4],
        };
        for weight in [0.0f32, 1.0f32] {
            assert_eq!(
                blend_packed_dual_quaternions(&[(nan_quaternion, weight)]),
                Err(SkinningError::Ga(GaError::NonFinite))
            );
        }
        let too_many = [(identity, 1.0f32); MAX_INFLUENCES + 1];
        assert_eq!(
            blend_packed_dual_quaternions(&too_many),
            Err(SkinningError::TooManyInfluences {
                count: MAX_INFLUENCES + 1,
                limit: MAX_INFLUENCES,
            })
        );
        let four = [(identity, 0.25f32); MAX_INFLUENCES];
        let blended_four = blend_packed_dual_quaternions(&four).unwrap();
        let test_point = [1.0, 2.0, -0.5];
        assert_point_close(
            apply_packed_dq_point(blended_four, test_point),
            test_point,
            TOL,
        );

        let blended = blend_packed_dual_quaternions(&[
            (identity, 0.0),
            (packed_rotation, 1.0),
            (identity, 0.0),
        ])
        .unwrap();
        let expected = rotation_motor.apply_point(test_point).unwrap();
        assert_point_close(apply_packed_dq_point(blended, test_point), expected, TOL);

        let heavy =
            blend_packed_dual_quaternions(&[(identity, f32::MAX), (packed_rotation, f32::MAX)])
                .unwrap();
        let normal =
            blend_packed_dual_quaternions(&[(identity, 1.0), (packed_rotation, 1.0)]).unwrap();
        assert_point_close(
            apply_packed_dq_point(heavy, test_point),
            apply_packed_dq_point(normal, test_point),
            TOL,
        );
        let real_len = (f64::from(heavy.real[0]).powi(2)
            + f64::from(heavy.real[1]).powi(2)
            + f64::from(heavy.real[2]).powi(2)
            + f64::from(heavy.real[3]).powi(2))
        .sqrt();
        assert!((real_len - 1.0).abs() <= 1.0e-5);
        let study = f64::from(heavy.real[0]) * f64::from(heavy.dual[0])
            + f64::from(heavy.real[1]) * f64::from(heavy.dual[1])
            + f64::from(heavy.real[2]) * f64::from(heavy.dual[2])
            + f64::from(heavy.real[3]) * f64::from(heavy.dual[3]);
        assert!(study.abs() <= 1.0e-5);

        let overflowing_translation = PackedDualQuaternion {
            real: [0.0, 0.0, 0.0, 1.0],
            dual: [3.0e38, 3.0e38, 0.0, 0.0],
        };
        assert_eq!(
            blend_packed_dual_quaternions(&[(overflowing_translation, 1.0)]),
            Err(SkinningError::Ga(GaError::NonFinite))
        );
        let degenerate = PackedDualQuaternion {
            real: [0.0; 4],
            dual: [0.0; 4],
        };
        assert_eq!(
            blend_packed_dual_quaternions(&[(degenerate, 1.0)]),
            Err(SkinningError::Ga(GaError::DegenerateMotor))
        );
    }

    #[test]
    fn packed_dq_palette_enforces_joint_limit_and_identity_layout() {
        let identity_pack = pack_motor_dual_quaternion(&Motor::identity()).unwrap();
        assert_eq!(identity_pack, PackedDualQuaternion::identity());
        let negated = identity_pack.negated();
        assert_eq!(negated.real, [0.0, 0.0, 0.0, -1.0]);
        assert_eq!(negated.dual, [0.0; 4]);
        let too_many = vec![Motor::identity(); crate::skeleton::MAX_JOINTS + 1];
        assert_eq!(
            pack_motor_palette_dual_quaternions(&too_many),
            Err(SkinningError::Skeleton(SkeletonError::TooManyJoints))
        );
        let empty = pack_motor_palette_dual_quaternions(&[]).unwrap();
        assert!(empty.0.is_empty());
        assert!(empty.1.is_empty());
    }

    #[test]
    fn zero_weight_slots_are_skipped_and_all_zero_weights_rejected() {
        let palette = [translation(1.0, 0.0, 0.0), translation(0.0, 2.0, 0.0)];
        let weights = SkinWeights {
            joints: [0, 1, 0, 0, 0, 0, 0, 0],
            weights: [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        };
        assert_eq!(weights.validate(2), Ok(()));
        for mode in [SkinningMode::Lbs, SkinningMode::DualQuaternion] {
            let result = skin_vertex(
                [0.25, -0.5, 1.0],
                Some([0.0, 1.0, 0.0]),
                Some([1.0, 0.0, 0.0]),
                &weights,
                &palette,
                mode,
            )
            .unwrap();
            assert_point_close(result.position, [0.25, 1.5, 1.0], TOL);
            assert_point_close(result.normal.unwrap(), [0.0, 1.0, 0.0], TOL);
            assert_point_close(result.tangent.unwrap(), [1.0, 0.0, 0.0], TOL);
        }
        let all_zero = SkinWeights {
            joints: [0; 8],
            weights: [0.0; 8],
        };
        for mode in [SkinningMode::Lbs, SkinningMode::DualQuaternion] {
            assert_eq!(
                skin_vertex([0.0; 3], None, None, &all_zero, &palette, mode),
                Err(SkinningError::DegenerateWeights { vertex: 0 })
            );
        }
        let negative_zero = SkinWeights {
            joints: [0, 1, 0, 0, 0, 0, 0, 0],
            weights: [-0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        };
        assert_eq!(negative_zero.validate(2), Ok(()));
        let result = skin_vertex(
            [0.25, -0.5, 1.0],
            None,
            None,
            &negative_zero,
            &palette,
            SkinningMode::Lbs,
        )
        .unwrap();
        assert_point_close(result.position, [0.25, 1.5, 1.0], TOL);
    }

    #[test]
    fn skin_morphed_matches_skin_and_is_transactional() {
        let skeleton = two_joint_identity_skeleton();
        let worlds = [
            transform([0.0, 1.0, 0.0], 0.5, [1.0, 0.0, 0.0]),
            transform([0.0, 0.0, 1.0], -0.4, [0.0, 2.0, 0.5]),
        ];
        let pose = pose_with_worlds(&skeleton, &worlds);
        let weights = [
            SkinWeights::canonicalize(&[(0, 0.7), (1, 0.3)]).unwrap(),
            SkinWeights::rigid(1),
            SkinWeights::canonicalize(&[(0, 0.25), (1, 0.75)]).unwrap(),
        ];
        let positions = [[0.5, -0.25, 1.0], [-1.0, 0.75, 0.25], [0.25, 1.5, -0.5]];
        let normals = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let tangents = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let mesh = mesh_with_normals(&positions, &normals);
        let mut morphed = SkinInstance::try_new(&skeleton, 3).unwrap();
        let mut expected = SkinInstance::try_new(&skeleton, 3).unwrap();
        morphed.update_palette(&skeleton, &pose).unwrap();
        expected.update_palette(&skeleton, &pose).unwrap();
        for mode in [SkinningMode::Lbs, SkinningMode::DualQuaternion] {
            morphed
                .skin_morphed(&positions, Some(&normals), Some(&tangents), &weights, mode)
                .unwrap();
            expected
                .skin_with_tangents(&mesh, &weights, &tangents, mode)
                .unwrap();
            assert_eq!(morphed.positions(), expected.positions());
            assert_eq!(morphed.normals(), expected.normals());
            assert_eq!(morphed.tangents(), expected.tangents());
            assert_eq!(morphed.vertex_count(), 3);
        }
        let before_positions = morphed.positions().to_vec();
        let before_normals = morphed.normals().to_vec();
        let before_tangents = morphed.tangents().to_vec();
        let bad_normals = [[0.0, 0.0, 1.0], [f32::NAN, 0.0, 0.0], [1.0, 0.0, 0.0]];
        assert_eq!(
            morphed.skin_morphed(
                &positions,
                Some(&bad_normals),
                Some(&tangents),
                &weights,
                SkinningMode::Lbs,
            ),
            Err(SkinningError::Ga(GaError::NonFinite))
        );
        assert_eq!(morphed.positions(), before_positions.as_slice());
        assert_eq!(morphed.normals(), before_normals.as_slice());
        assert_eq!(morphed.tangents(), before_tangents.as_slice());
        assert_eq!(
            morphed.skin_morphed(
                &positions,
                Some(&normals),
                Some(&tangents),
                &weights[..2],
                SkinningMode::Lbs,
            ),
            Err(SkinningError::LengthMismatch {
                weights: 2,
                vertices: 3,
            })
        );
        assert_eq!(morphed.positions(), before_positions.as_slice());

        morphed
            .skin_morphed(&positions, None, None, &weights, SkinningMode::Lbs)
            .unwrap();
        assert_eq!(morphed.positions().len(), 3);
        assert!(morphed.normals().is_empty());
        assert!(morphed.tangents().is_empty());
    }

    #[test]
    fn weight_validation_tolerance_boundaries() {
        let just_inside = SkinWeights {
            joints: [0, 1, 0, 0, 0, 0, 0, 0],
            weights: [1.000_05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        };
        assert_eq!(just_inside.validate(2), Ok(()));
        let just_outside = SkinWeights {
            joints: [0, 1, 0, 0, 0, 0, 0, 0],
            weights: [1.000_2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        };
        assert_eq!(
            just_outside.validate(2),
            Err(SkinningError::InvalidWeight { vertex: 0 })
        );
        let canonical_ok = SkinWeights {
            joints: [1, 0, 0, 0, 0, 0, 0, 0],
            weights: [0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        };
        assert_eq!(canonical_ok.validate(2), Ok(()));
        let tiny_positive = SkinWeights {
            joints: [0; 8],
            weights: [EPSILON, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        };
        assert_eq!(
            tiny_positive.validate(1),
            Err(SkinningError::DegenerateWeights { vertex: 0 })
        );
        let out_of_range_zero_weight = SkinWeights {
            joints: [0, u16::MAX, 0, 0, 0, 0, 0, 0],
            weights: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        };
        assert_eq!(out_of_range_zero_weight.validate(1), Ok(()));
    }

    #[test]
    fn limit_error_variants_display_and_have_no_source() {
        let errors = [
            SkinningError::TooManyInfluences { count: 5, limit: 4 },
            SkinningError::TooManyVertices { count: 8, limit: 4 },
            SkinningError::AllocationFailed { count: 3 },
        ];
        for error in &errors {
            let text = error.to_string();
            assert!(!text.is_empty());
            assert!(text.contains("skinning"));
            assert!(error.source().is_none());
            let cloned = (*error).clone();
            assert_eq!(&cloned, error);
        }
    }

    #[test]
    fn benchmark_smoke_deterministic_fold_without_time() {
        let run_once = || -> u64 {
            let skeleton = sample_skeleton();
            let vertex_count = 64usize;
            let mut positions = Vec::with_capacity(vertex_count);
            let mut normals = Vec::with_capacity(vertex_count);
            for index in 0..vertex_count {
                let angle = index as f32 * 0.1;
                positions.push([
                    angle.sin() * 1.5,
                    (index as f32 * 0.05).cos() * 0.5,
                    angle.cos() * 1.25,
                ]);
                normals.push([0.0, 1.0, 0.0]);
            }
            let mesh = mesh_with_normals(&positions, &normals);
            let weights: Vec<SkinWeights> = (0..vertex_count)
                .map(|index| {
                    SkinWeights::canonicalize(&[
                        ((index % 3) as u16, 0.5),
                        (((index + 1) % 3) as u16, 0.5),
                    ])
                    .unwrap()
                })
                .collect();
            let mut pose = Pose::new(&skeleton);
            let mut instance = SkinInstance::try_new(&skeleton, vertex_count).unwrap();
            let mut digest = 0xcbf2_9ce4_8422_2325u64;
            for frame in 0..100u32 {
                let time = frame as f32 * 0.02;
                let root = transform(
                    [0.0, 1.0, 0.0],
                    time * 0.3,
                    [time.sin() * 0.1, 0.0, time.cos() * 0.1],
                );
                let mid = transform([0.0, 0.0, 1.0], time * 0.5, [0.5, time.sin() * 0.2, 0.0]);
                let end = transform([1.0, 0.0, 0.0], -time * 0.4, [0.0, 1.0, time.cos() * 0.2]);
                pose.set_local(0, root).unwrap();
                pose.set_local(1, mid).unwrap();
                pose.set_local(2, end).unwrap();
                pose.update_world(&skeleton).unwrap();
                instance.update_palette(&skeleton, &pose).unwrap();
                for mode in [SkinningMode::Lbs, SkinningMode::DualQuaternion] {
                    instance.skin(&mesh, &weights, mode).unwrap();
                    for vector in instance.positions().iter().chain(instance.normals().iter()) {
                        for component in *vector {
                            digest ^= u64::from(component.to_bits());
                            digest = digest.wrapping_mul(0x0000_0100_0000_01B3);
                        }
                    }
                }
            }
            digest
        };
        let first = run_once();
        let second = run_once();
        assert_eq!(first, second);
        assert_ne!(first, 0);
    }

    fn assert_lbs_oracle(
        actual: &[[f32; 3]],
        positions: &[[f32; 3]],
        weights: &[SkinWeights],
        palette: &[Motor],
    ) {
        for index in 0..positions.len() {
            let entry = weights[index];
            let mut accumulator = [0.0_f64; 3];
            for (&joint, &weight) in entry.joints.iter().zip(entry.weights.iter()) {
                if weight <= 0.0 {
                    continue;
                }
                let transformed = palette[joint as usize]
                    .apply_point(positions[index])
                    .unwrap();
                for axis in 0..3 {
                    accumulator[axis] += f64::from(weight) * f64::from(transformed[axis]);
                }
            }
            let expected = [
                accumulator[0] as f32,
                accumulator[1] as f32,
                accumulator[2] as f32,
            ];
            assert_point_close(actual[index], expected, TOL);
        }
    }

    fn assert_dqs_oracle(
        actual_positions: &[[f32; 3]],
        actual_normals: &[[f32; 3]],
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        weights: &[SkinWeights],
        palette: &[Motor],
    ) {
        for index in 0..positions.len() {
            let entry = weights[index];
            let mut influences = Vec::new();
            for (&joint, &weight) in entry.joints.iter().zip(entry.weights.iter()) {
                if weight > 0.0 {
                    influences.push((palette[joint as usize], weight));
                }
            }
            let blended = Motor::blend(&influences).unwrap();
            let expected_position = blended.apply_point(positions[index]).unwrap();
            assert_point_close(actual_positions[index], expected_position, TOL);
            let expected_normal = blended.transform_direction(normals[index]).unwrap();
            let expected_len = length(expected_normal);
            let scaled = [
                expected_normal[0] / expected_len,
                expected_normal[1] / expected_len,
                expected_normal[2] / expected_len,
            ];
            assert_point_close(actual_normals[index], scaled, TOL);
        }
    }

    #[test]
    fn eight_influence_lbs_and_dqs_match_oracles_and_four_influence_compat() {
        let skeleton = eight_joint_identity_skeleton();
        let worlds = [
            transform([0.0, 0.0, 1.0], 0.35, [1.0, 0.0, 0.0]),
            transform([0.0, 1.0, 0.0], 0.9, [0.0, 0.5, -0.25]),
            transform([1.0, 0.0, 0.0], -0.7, [-0.25, 0.75, 0.5]),
            transform([1.0, 1.0, 0.0], 0.4, [0.5, -1.0, 0.25]),
            transform([0.0, 1.0, 1.0], -0.55, [0.25, 0.75, 1.0]),
            transform([1.0, 0.0, 1.0], 0.85, [-0.5, 0.25, -0.75]),
            transform([1.0, -1.0, 0.0], 1.1, [0.75, 1.25, 0.5]),
            transform([0.0, 0.0, 1.0], -0.3, [-0.25, -0.5, 0.75]),
        ];
        let pose = pose_with_worlds(&skeleton, &worlds);
        let positions = [[0.4, -0.6, 0.9], [-0.7, 1.1, 0.2], [1.3, 0.2, -0.8]];
        let normals = [[0.3, 0.8, 0.519_615_2], [0.0, 0.0, 1.0], [0.6, 0.0, 0.8]];
        let tangents = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.8, 0.6, 0.0]];
        let mesh = mesh_with_normals(&positions, &normals);
        let weight_sets = [
            SkinWeights::canonicalize(&[
                (0, 0.08),
                (1, 0.11),
                (2, 0.09),
                (3, 0.13),
                (4, 0.07),
                (5, 0.15),
                (6, 0.17),
                (7, 0.20),
            ])
            .unwrap(),
            SkinWeights::canonicalize(&[(0, 0.4), (1, 0.3), (2, 0.2), (3, 0.1)]).unwrap(),
            SkinWeights::canonicalize(&[
                (1, 0.05),
                (2, 0.10),
                (3, 0.15),
                (4, 0.20),
                (5, 0.25),
                (6, 0.10),
                (7, 0.10),
                (0, 0.05),
            ])
            .unwrap(),
        ];
        assert_eq!(weight_sets[0].active_count(), MAX_INFLUENCES);
        assert!(weight_sets[0].uses_second_block());
        assert_eq!(weight_sets[1].active_count(), 4);
        assert!(!weight_sets[1].uses_second_block());
        let mut instance = SkinInstance::new(&skeleton, positions.len());
        instance.update_palette(&skeleton, &pose).unwrap();
        let palette = instance.palette().to_vec();

        instance
            .skin_with_tangents(&mesh, &weight_sets, &tangents, SkinningMode::Lbs)
            .unwrap();
        let lbs_positions = instance.positions().to_vec();
        let lbs_normals = instance.normals().to_vec();
        let lbs_tangents = instance.tangents().to_vec();
        assert_lbs_oracle(&lbs_positions, &positions, &weight_sets, &palette);

        instance
            .skin_with_tangents(&mesh, &weight_sets, &tangents, SkinningMode::DualQuaternion)
            .unwrap();
        let dqs_positions = instance.positions().to_vec();
        let dqs_normals = instance.normals().to_vec();
        assert_dqs_oracle(
            &dqs_positions,
            &dqs_normals,
            &positions,
            &normals,
            &weight_sets,
            &palette,
        );

        // Re-running both modes is bit-for-bit deterministic.
        instance
            .skin_with_tangents(&mesh, &weight_sets, &tangents, SkinningMode::Lbs)
            .unwrap();
        assert_eq!(instance.positions(), lbs_positions.as_slice());
        assert_eq!(instance.normals(), lbs_normals.as_slice());
        assert_eq!(instance.tangents(), lbs_tangents.as_slice());
        instance
            .skin_with_tangents(&mesh, &weight_sets, &tangents, SkinningMode::DualQuaternion)
            .unwrap();
        assert_eq!(instance.positions(), dqs_positions.as_slice());
        assert_eq!(instance.normals(), dqs_normals.as_slice());
    }

    #[test]
    fn second_block_joint_validation_and_zero_weight_compat() {
        let second_block = SkinWeights {
            joints: [0, 1, 2, 3, 4, 5, 6, 7],
            weights: [0.125; 8],
        };
        assert_eq!(second_block.validate(8), Ok(()));
        assert_eq!(
            second_block.validate(7),
            Err(SkinningError::InvalidJoint {
                vertex: 0,
                joint: 7
            })
        );
        let mut zero_second = SkinWeights::rigid(2);
        assert!(!zero_second.uses_second_block());
        zero_second.joints[7] = u16::MAX;
        assert_eq!(zero_second.validate(3), Ok(()));
        // Non-zero joint indices in the second block are preserved by serializers.
        assert!(zero_second.uses_second_block());
        let mut odd_zero_second = SkinWeights::rigid(2);
        odd_zero_second.joints[4] = 3;
        assert!(odd_zero_second.uses_second_block());
        assert_eq!(odd_zero_second.validate(3), Ok(()));
    }

    #[test]
    fn eight_influence_benchmark_smoke_deterministic_without_time() {
        let run_once = || -> u64 {
            let skeleton = eight_joint_identity_skeleton();
            let vertex_count = 64usize;
            let mut positions = Vec::with_capacity(vertex_count);
            let mut normals = Vec::with_capacity(vertex_count);
            for index in 0..vertex_count {
                let angle = index as f32 * 0.1;
                positions.push([
                    angle.sin() * 1.5,
                    (index as f32 * 0.05).cos() * 0.5,
                    angle.cos() * 1.25,
                ]);
                normals.push([0.0, 1.0, 0.0]);
            }
            let mesh = mesh_with_normals(&positions, &normals);
            let weights: Vec<SkinWeights> = (0..vertex_count)
                .map(|index| {
                    let raw: Vec<(u16, f32)> = (0..MAX_INFLUENCES)
                        .map(|joint| {
                            (
                                ((index + joint) % MAX_INFLUENCES) as u16,
                                (joint + 1) as f32,
                            )
                        })
                        .collect();
                    SkinWeights::canonicalize(&raw).unwrap()
                })
                .collect();
            let mut pose = Pose::new(&skeleton);
            let mut instance = SkinInstance::try_new(&skeleton, vertex_count).unwrap();
            let mut digest = 0xcbf2_9ce4_8422_2325u64;
            for frame in 0..60u32 {
                let time = frame as f32 * 0.02;
                for joint in 0..MAX_INFLUENCES {
                    let local = transform(
                        [1.0, (joint % 3) as f32, 0.5],
                        time * (0.2 + joint as f32 * 0.03),
                        [
                            time.sin() * 0.1 * joint as f32,
                            joint as f32 * 0.05,
                            time.cos() * 0.05,
                        ],
                    );
                    pose.set_local(joint, local).unwrap();
                }
                pose.update_world(&skeleton).unwrap();
                instance.update_palette(&skeleton, &pose).unwrap();
                for mode in [SkinningMode::Lbs, SkinningMode::DualQuaternion] {
                    instance.skin(&mesh, &weights, mode).unwrap();
                    for vector in instance.positions().iter().chain(instance.normals().iter()) {
                        for component in *vector {
                            digest ^= u64::from(component.to_bits());
                            digest = digest.wrapping_mul(0x0000_0100_0000_01B3);
                        }
                    }
                }
            }
            digest
        };
        let first = run_once();
        let second = run_once();
        assert_eq!(first, second);
        assert_ne!(first, 0);
    }
}
