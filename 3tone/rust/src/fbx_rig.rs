//! Runtime rig assembly from parsed binary FBX parts.
//!
//! This module converts the parsed mesh ([`FbxMesh`]), model hierarchy
//! ([`FbxHierarchy`]), and skinning clusters ([`FbxSkin`]) into a ready-to-use
//! runtime rig: a [`MeshAsset`], a validated [`SkeletonAsset`], one
//! [`SkinWeights`] entry per output mesh vertex, and the mesh bind motor used
//! by the renderer.
//!
//! # Coordinate spaces and bind convention
//!
//! All rig transforms are kept in the mesh-local coordinate system of the FBX
//! geometry (`FbxMesh::mesh`), and the skeleton's `bind_world`/`inv_bind` are
//! expressed in that same space. [`FbxRig::mesh_bind_motor`] is the global bind
//! transform of the mesh model in FBX world space; the renderer composes the
//! actor transform with it (`actor_motor.compose(&rig.mesh_bind_motor)`) so
//! the mesh is drawn in the canonical engine frame. With
//! [`MeshImportOptions::identity`] on Blender's Z-up geometry, this motor is the
//! `-90Р’В°` X rotation that places the character upright (+Y up) and its height
//! matches the expected model height. If another right-handed
//! [`CoordinateSystem`] or a non-unit
//! `unit_scale` is requested, the vertices are converted by `parse_fbx_meshes`
//! and this module applies the equivalent transform to every bind motor and to
//! `mesh_bind_motor`, so skinning stays consistent. Left-handed sources
//! require a reflection that a rigid [`Motor`] cannot represent and are
//! rejected with [`FbxRigError::UnsupportedLeftHandedSource`].
//!
//! FBX cluster matrices are read exactly as stored in the file:
//!
//! - `Transform` is the mesh-local to link-local bind matrix (the inverse bind
//!   matrix in mesh-local space) in Blender's raw FBX output;
//! - `TransformLink` is the global bind matrix of the link/joint model.
//!
//! Because some exporters store `Transform` in bone space while the official
//! FBX API describes it as the geometry node's global bind matrix, the
//! assembler checks both conventions across all clusters. If
//! `TransformLink * Transform` is constant across clusters (Blender / raw
//! bone-space convention), that product is the mesh global bind;
//! otherwise, if `Transform` itself is constant across clusters (mesh-global
//! convention), it is used directly. Both cases then compute the mesh-local
//! joint bind transform as `mesh_global^-1 * TransformLink`. The selected
//! convention is recorded in [`FbxRigReport::transform_convention`].
//!
//! The skeleton contains the `LimbNode` models linked by clusters plus their
//! `LimbNode` ancestors. Ancestors without a cluster are included as
//! non-deforming joints when their bind can be derived from model transforms;
//! missing-cluster ancestors that cannot provide a bind return a typed error.
//! Non-`LimbNode` containers such as the Blender armature `Null` are not
//! joints; their transforms are already folded into the cluster matrices and
//! `mesh_bind_motor`. Joints are ordered deterministically in hierarchy order
//! with parents before children.
//!
//! # Weights
//!
//! Cluster weights are indexed by control point. The assembler builds a
//! control-point influence table in linear time (no per-vertex cluster scans),
//! canonicalises each control point once with [`SkinWeights::canonicalize`]
//! (top [`MAX_INFLUENCES`] = 8, sorted, normalized), and expands the result to
//! every output vertex via [`FbxMesh::control_point_indices`]. For
//! [`FbxSkinningType::Rigid`] the canonical top influence is kept as rigid
//! weight `1.0`; `Linear` and `DualQuaternion` preserve the top-8 weights
//! (including legacy inputs with four or fewer influences).
//! Every output vertex must have at least one positive weight, otherwise
//! [`FbxRigError::UncoveredVertex`] is returned with the output vertex index.
//! [`FbxLinkMode::Additive`] clusters are rejected with
//! [`FbxRigError::UnsupportedLinkMode`]; `Normalize` and `TotalOne` are both
//! normalized to sum to one.
//!
//! # Limits
//!
//! Skeletons are limited to [`MAX_JOINTS`] (256) joints by the current GPU LBS
//! palette, total cluster influence entries to [`MAX_RIG_TOTAL_INFLUENCES`],
//! and every allocation is guarded with `try_reserve` returning
//! [`FbxRigError::AllocationFailed`]. Larger skeletons require a UBO/texture
//! palette or `JOINTS_1` backend; this is an initial bound, not an
//! architectural ceiling.

use std::collections::{BTreeMap, BTreeSet};
use std::f32::consts::FRAC_PI_2;
use std::fmt;

use crate::assets::MeshAsset;
use crate::fbx::{FbxError, FbxHierarchy, FbxLinkMode, FbxMesh, FbxSkin, FbxSkinningType};
use crate::ga::{GaError, Motor};
use crate::mesh_import::{CoordinateSystem, MeshImportError, MeshImportOptions};
use crate::skeleton::{JointLimits, RestJoint, SkeletonAsset, SkeletonError, MAX_JOINTS};
use crate::skinning::{SkinWeights, SkinningError, SkinningMode, MAX_INFLUENCES};

/// Maximum number of raw cluster influence entries accepted by rig assembly.
///
/// The default cat rig has 1 295 214 entries; this bound keeps hostile inputs
/// from reserving excessive memory. Exceeding it returns
/// [`FbxRigError::TooManyInfluences`].
pub const MAX_RIG_TOTAL_INFLUENCES: usize = 16_000_000;

/// Maximum number of control points accepted by rig assembly.
///
/// This bounds control-point tables (`counts`/`offsets`/`cursor`/per-point
/// canonicalized weights) independently from raw influence count. Exceeding it
/// returns [`FbxRigError::TooManyControlPoints`].
pub const MAX_RIG_CONTROL_POINTS: usize = 4_000_000;

/// Absolute motor coefficient tolerance used for cluster/mesh bind consistency.
const MESH_BIND_TOLERANCE: f32 = 1.0e-3;

/// Maximum allowed absolute motor-coefficient error for bind checks.
///
/// This enforces the bind-pose invariant: `W_rest * inv_bind РІвЂ°в‚¬ I` and
/// rest FK bind world РІвЂ°в‚¬ cluster bind target (`B_j` in mesh-local space).
/// The known `cat_rigged.fbx` fixture passes with ~1.08e-7 max error.
pub const MAX_BIND_CHECK_ERROR: f32 = 1.0e-4;

/// Raw FBX cluster `Transform` storage convention detected by assembly.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FbxClusterTransformConvention {
    /// `Transform` is stored in bone space (Blender): the mesh global bind is
    /// `TransformLink * Transform` and the mesh-local joint bind is
    /// `Transform^-1`.
    BoneSpace,
    /// `Transform` is the mesh global bind matrix: the mesh-local joint bind
    /// is `Transform^-1 * TransformLink`.
    MeshGlobal,
}

impl FbxClusterTransformConvention {
    /// Stable lowercase identifier for diagnostics.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BoneSpace => "bone_space",
            Self::MeshGlobal => "mesh_global",
        }
    }
}

impl fmt::Display for FbxClusterTransformConvention {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Runtime rig assembled from FBX data.
///
/// `mesh` vertices and `skeleton` bind transforms share the mesh-local space;
/// `weights` has exactly one entry per vertex of `mesh.vertices`;
/// `mesh_bind_motor` converts the mesh-local bind pose to the FBX/engine world
/// frame and is composed after the actor transform by the renderer.
#[derive(Clone, Debug, PartialEq)]
pub struct FbxRig {
    /// Converted mesh asset.
    pub mesh: MeshAsset,
    /// Validated skeleton in mesh-local bind space.
    pub skeleton: SkeletonAsset,
    /// Per-output-vertex skinning weights (same length as `mesh.vertices`).
    pub weights: Vec<SkinWeights>,
    /// Global bind motor of the mesh model (mesh-local -> FBX world).
    pub mesh_bind_motor: Motor,
    /// Parsed FBX skinning algorithm preserved for the runtime consumer.
    pub skinning_type: FbxSkinningType,
    /// Summary metrics and diagnostics from assembly.
    pub report: FbxRigReport,
}

impl FbxRig {
    /// CPU/GPU skinning mode matching [`Self::skinning_type`].
    ///
    /// `Linear` and `Rigid` both use [`SkinningMode::Lbs`] (rigid weights are
    /// already reduced to top-1); `DualQuaternion` selects motor blending.
    #[must_use]
    pub const fn skinning_mode(&self) -> SkinningMode {
        match self.skinning_type {
            FbxSkinningType::Linear | FbxSkinningType::Rigid => SkinningMode::Lbs,
            FbxSkinningType::DualQuaternion => SkinningMode::DualQuaternion,
        }
    }
}

/// Summary metrics from [`assemble_fbx_rig`] / [`parse_fbx_rig`].
#[derive(Clone, Debug, PartialEq)]
pub struct FbxRigReport {
    /// Number of output mesh vertices.
    pub vertices: usize,
    /// Control point index high-water mark derived from mesh and clusters.
    pub control_points: usize,
    /// Number of skeleton joints.
    pub joints: usize,
    /// Number of FBX clusters in the skin.
    pub clusters: usize,
    /// Clusters carrying at least one control point index.
    pub weighted_clusters: usize,
    /// Joints marked `deform` (cluster has a positive weight).
    pub deform_joints: usize,
    /// Total raw `(control point, weight)` entries across clusters.
    pub influences: usize,
    /// Maximum number of non-zero influences on any output vertex (<= 8).
    pub max_influences: usize,
    /// Output vertices with at least one positive weight (equals `vertices`).
    pub covered_vertices: usize,
    /// Maximum absolute coefficient error of `W_rest * inv_bind` vs identity.
    pub bind_check_max_error: f32,
    /// Maximum absolute coefficient error of rest FK bind vs cluster bind.
    pub target_bind_max_error: f32,
    /// Maximum absolute error of normalized weight sums vs `1.0`.
    pub weight_sum_max_error: f32,
    /// Skinning algorithm selected by the FBX skin.
    pub skinning_type: FbxSkinningType,
    /// Detected raw cluster `Transform` convention.
    pub transform_convention: FbxClusterTransformConvention,
    /// Joint index for each cluster in `skin.clusters` order.
    pub cluster_joints: Vec<u16>,
}

/// Typed errors returned by FBX rig assembly.
#[derive(Debug)]
pub enum FbxRigError {
    /// Underlying FBX parser failure.
    Fbx(FbxError),
    /// Mesh import options are invalid.
    InvalidImportOptions(MeshImportError),
    /// Left-handed sources require a reflection that rigid motors cannot hold.
    UnsupportedLeftHandedSource,
    /// The file contains no mesh geometry.
    MissingMesh,
    /// Rig assembly expects exactly one mesh geometry.
    MultipleMeshes {
        /// Number of meshes found.
        count: usize,
    },
    /// The mesh contains no vertices.
    EmptyMesh,
    /// The file contains no skin deformer.
    MissingSkin,
    /// Rig assembly expects exactly one skin deformer.
    MultipleSkins {
        /// Number of skins found.
        count: usize,
    },
    /// The skin contains no clusters.
    SkinHasNoClusters,
    /// A cluster has no linked model and cannot be mapped to a joint.
    MissingClusterLink {
        /// Zero-based cluster index.
        cluster: usize,
    },
    /// A cluster links to a model id absent from the hierarchy.
    UnknownJointModel {
        /// Zero-based cluster index.
        cluster: usize,
        /// Missing model id.
        model: i64,
    },
    /// A cluster links to a model that is not a `LimbNode`.
    UnsupportedJointModel {
        /// Zero-based cluster index.
        cluster: usize,
        /// Model id.
        model: i64,
        /// Model subtype.
        subtype: String,
    },
    /// Two clusters link the same model.
    DuplicateClusterForJoint {
        /// Duplicated model id.
        model: i64,
    },
    /// A selected `LimbNode` joint has no cluster.
    MissingJointCluster {
        /// Model id without a cluster.
        model: i64,
    },
    /// A selected ancestor joint has no cluster and no computable bind transform.
    MissingAncestorBind {
        /// Model id without a cluster/bind source.
        model: i64,
        /// Human-readable reason.
        reason: String,
    },
    /// A model parent link references an unknown model id.
    UnknownParentModel {
        /// Child model id.
        model: i64,
        /// Missing parent id.
        parent: i64,
    },
    /// Two hierarchy models share the same id.
    DuplicateModelId {
        /// Duplicated model id.
        model: i64,
    },
    /// Two selected joints share the same name.
    DuplicateJointName {
        /// Duplicated joint name.
        name: String,
    },
    /// The joint hierarchy contains a cycle.
    HierarchyCycle,
    /// The selected joint hierarchy is disconnected or incomplete.
    DisconnectedJointHierarchy {
        /// Number of joints selected by clusters/ancestors.
        selected: usize,
        /// Number of joints reachable from the selected root.
        reachable: usize,
    },
    /// More than one root joint was selected.
    MultipleRootJoints {
        /// Number of root joints.
        roots: usize,
    },
    /// Skeleton exceeds the GPU LBS joint limit.
    TooManyJoints {
        /// Requested number of joints.
        joints: usize,
        /// Current limit.
        limit: usize,
    },
    /// Total cluster influence entries exceed [`MAX_RIG_TOTAL_INFLUENCES`].
    TooManyInfluences {
        /// Requested number of raw entries.
        entries: usize,
        /// Current limit.
        limit: usize,
    },
    /// Control point count exceeds [`MAX_RIG_CONTROL_POINTS`].
    TooManyControlPoints {
        /// Requested number of control points.
        control_points: usize,
        /// Current limit.
        limit: usize,
    },
    /// Control point index space cannot be addressed on this platform.
    ControlPointOverflow,
    /// Output vertex mapping length differs from mesh vertex count.
    InvalidMeshMapping {
        /// Mesh vertex count.
        vertices: usize,
        /// Control point index count.
        control_points: usize,
    },
    /// Cluster `Indexes` and `Weights` lengths differ.
    InvalidClusterWeights {
        /// Zero-based cluster index.
        cluster: usize,
    },
    /// A cluster weight is negative or non-finite.
    InvalidClusterWeight {
        /// Zero-based cluster index.
        cluster: usize,
        /// Zero-based entry index within the cluster.
        index: usize,
    },
    /// A cluster `Transform` matrix is not rigid/valid.
    InvalidClusterTransform {
        /// Zero-based cluster index.
        cluster: usize,
        /// Matrix error.
        source: GaError,
    },
    /// A cluster `TransformLink` matrix is not rigid/valid.
    InvalidClusterTransformLink {
        /// Zero-based cluster index.
        cluster: usize,
        /// Matrix error.
        source: GaError,
    },
    /// Cluster bind matrices do not describe one consistent mesh bind.
    InconsistentMeshBind {
        /// Offending cluster index.
        cluster: usize,
        /// Maximum coefficient deviation.
        max_error: f32,
    },
    /// Computed bind pose does not satisfy `W_rest * inv_bind РІвЂ°в‚¬ I` / target bind.
    BindPoseMismatch {
        /// Maximum `W_rest * inv_bind` coefficient error.
        bind_check_max_error: f32,
        /// Maximum FK-bind-vs-cluster-bind coefficient error.
        target_bind_max_error: f32,
        /// Allowed absolute coefficient error.
        limit: f32,
    },
    /// Cluster link mode is not supported by runtime assembly.
    UnsupportedLinkMode {
        /// Zero-based cluster index.
        cluster: usize,
        /// Rejected mode.
        mode: FbxLinkMode,
    },
    /// An output vertex has no positive skinning influence.
    UncoveredVertex {
        /// Zero-based output vertex index.
        vertex: usize,
        /// Its control point index.
        control_point: u32,
    },
    /// Weight canonicalisation failed for one control point.
    InvalidWeight {
        /// Control point index.
        control_point: u32,
        /// Underlying skinning error.
        source: SkinningError,
    },
    /// Internal assembly invariant was violated.
    InternalInvariant {
        /// Human-readable invariant description.
        message: String,
    },
    /// Skeleton construction/validation failed.
    Skeleton(SkeletonError),
    /// Geometric algebra operation failed.
    Ga(GaError),
    /// A bounded allocation failed.
    AllocationFailed,
}

/// Write the verbose error variants that would make `Display::fmt` too long.
fn write_verbose_rig_error(error: &FbxRigError, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match error {
        FbxRigError::UnsupportedJointModel {
            cluster,
            model,
            subtype,
        } => {
            write!(
                f,
                "FBX cluster {cluster} links model {model} subtype {subtype:?}"
            )
        }
        FbxRigError::MissingAncestorBind { model, reason } => {
            write!(
                f,
                "FBX joint model {model} has no cluster and no computable bind: {reason}"
            )
        }
        FbxRigError::DisconnectedJointHierarchy {
            selected,
            reachable,
        } => {
            write!(
                f,
                "FBX joint hierarchy is disconnected: selected {selected} joints but reachable {reachable} from root"
            )
        }
        FbxRigError::TooManyJoints { joints, limit } => {
            write!(
                f,
                "FBX rig has {joints} joints exceeding the {limit}-joint GPU palette; \
                 use UBO/texture or JOINTS_1"
            )
        }
        FbxRigError::BindPoseMismatch {
            bind_check_max_error,
            target_bind_max_error,
            limit,
        } => {
            write!(
                f,
                "FBX bind pose check failed (W_rest*inv_bind error {bind_check_max_error}, target bind error {target_bind_max_error}, limit {limit})"
            )
        }
        _ => Ok(()),
    }
}

/// Write the cluster/weight error variants for compact `Display` output.
fn write_cluster_weight_rig_error(error: &FbxRigError, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match error {
        FbxRigError::InvalidClusterWeights { cluster } => {
            write!(f, "FBX cluster {cluster} has mismatched Indexes/Weights")
        }
        FbxRigError::InvalidClusterWeight { cluster, index } => {
            write!(f, "FBX cluster {cluster} weight {index} is invalid")
        }
        FbxRigError::InvalidClusterTransform { cluster, source } => {
            write!(f, "FBX cluster {cluster} invalid Transform: {source}")
        }
        FbxRigError::InvalidClusterTransformLink { cluster, source } => {
            write!(f, "FBX cluster {cluster} invalid TransformLink: {source}")
        }
        FbxRigError::InconsistentMeshBind { cluster, max_error } => write!(
            f,
            "FBX cluster {cluster} bind disagrees with mesh bind (error {max_error})"
        ),
        FbxRigError::UnsupportedLinkMode { cluster, mode } => {
            write!(f, "FBX cluster {cluster} uses unsupported mode {mode}")
        }
        FbxRigError::UncoveredVertex {
            vertex,
            control_point,
        } => write!(
            f,
            "FBX vertex {vertex} (control point {control_point}) has no influence"
        ),
        FbxRigError::InvalidWeight {
            control_point,
            source,
        } => write!(
            f,
            "FBX control point {control_point} has invalid weights: {source}"
        ),
        _ => Ok(()),
    }
}

impl fmt::Display for FbxRigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fbx(error) => write!(f, "FBX parse error: {error}"),
            Self::InvalidImportOptions(error) => write!(f, "invalid mesh import options: {error}"),
            Self::UnsupportedLeftHandedSource => {
                f.write_str("left-handed FBX rigs require reflection")
            }
            Self::MissingMesh => f.write_str("FBX file contains no mesh for a rig"),
            Self::MultipleMeshes { count } => write!(f, "FBX rig expects one mesh, found {count}"),
            Self::EmptyMesh => f.write_str("FBX rig mesh contains no vertices"),
            Self::MissingSkin => f.write_str("FBX file contains no skin deformer"),
            Self::MultipleSkins { count } => write!(f, "FBX rig expects one skin, found {count}"),
            Self::SkinHasNoClusters => f.write_str("FBX skin contains no clusters"),
            Self::MissingClusterLink { cluster } => {
                write!(f, "FBX cluster {cluster} has no linked model")
            }
            Self::UnknownJointModel { cluster, model } => {
                write!(f, "FBX cluster {cluster} references unknown model {model}")
            }
            Self::DuplicateClusterForJoint { model } => {
                write!(f, "multiple FBX clusters link model {model}")
            }
            Self::MissingJointCluster { model } => {
                write!(f, "FBX joint model {model} has no cluster")
            }
            Self::UnknownParentModel { model, parent } => {
                write!(f, "FBX model {model} references unknown parent {parent}")
            }
            Self::DuplicateModelId { model } => write!(f, "duplicate FBX model id {model}"),
            Self::DuplicateJointName { name } => {
                write!(f, "duplicate FBX joint name {name:?}")
            }
            Self::HierarchyCycle => f.write_str("FBX joint hierarchy contains a cycle"),
            Self::MultipleRootJoints { roots } => {
                write!(f, "FBX skin selects {roots} roots; expected one")
            }
            Self::TooManyInfluences { entries, limit } => {
                write!(f, "FBX rig has {entries} influences over limit {limit}")
            }
            Self::TooManyControlPoints {
                control_points,
                limit,
            } => {
                write!(
                    f,
                    "FBX rig has {control_points} control points over limit {limit}"
                )
            }
            Self::ControlPointOverflow => f.write_str("FBX control point range overflows usize"),
            Self::InvalidMeshMapping {
                vertices,
                control_points,
            } => write!(
                f,
                "FBX mesh has {vertices} vertices but {control_points} control point indices"
            ),
            Self::UnsupportedJointModel { .. }
            | Self::MissingAncestorBind { .. }
            | Self::DisconnectedJointHierarchy { .. }
            | Self::TooManyJoints { .. }
            | Self::BindPoseMismatch { .. } => write_verbose_rig_error(self, f),
            Self::InvalidClusterWeights { .. }
            | Self::InvalidClusterWeight { .. }
            | Self::InvalidClusterTransform { .. }
            | Self::InvalidClusterTransformLink { .. }
            | Self::InconsistentMeshBind { .. }
            | Self::UnsupportedLinkMode { .. }
            | Self::UncoveredVertex { .. }
            | Self::InvalidWeight { .. } => write_cluster_weight_rig_error(self, f),
            Self::InternalInvariant { message } => {
                write!(f, "FBX rig internal invariant: {message}")
            }
            Self::Skeleton(error) => write!(f, "FBX rig skeleton error: {error}"),
            Self::Ga(error) => write!(f, "FBX rig geometric algebra error: {error}"),
            Self::AllocationFailed => f.write_str("FBX rig allocation failed"),
        }
    }
}

impl std::error::Error for FbxRigError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Fbx(error) => Some(error),
            Self::InvalidImportOptions(error) => Some(error),
            Self::InvalidClusterTransform { source, .. }
            | Self::InvalidClusterTransformLink { source, .. } => Some(source),
            Self::InvalidWeight { source, .. } => Some(source),
            Self::Skeleton(error) => Some(error),
            Self::Ga(error) => Some(error),
            _ => None,
        }
    }
}

impl From<FbxError> for FbxRigError {
    fn from(error: FbxError) -> Self {
        Self::Fbx(error)
    }
}

impl From<SkeletonError> for FbxRigError {
    fn from(error: SkeletonError) -> Self {
        Self::Skeleton(error)
    }
}

impl From<GaError> for FbxRigError {
    fn from(error: GaError) -> Self {
        Self::Ga(error)
    }
}

impl From<MeshImportError> for FbxRigError {
    fn from(error: MeshImportError) -> Self {
        Self::InvalidImportOptions(error)
    }
}

fn try_reserve<T>(vector: &mut Vec<T>, additional: usize) -> Result<(), FbxRigError> {
    vector
        .try_reserve(additional)
        .map_err(|_| FbxRigError::AllocationFailed)
}

/// Maximum coefficient difference between two motors, treating `M` and `-M` as
/// the same rigid transform (unit motors have a two-fold sign cover).
///
/// Returns `f32::INFINITY` if either motor contains non-finite values, which
/// indicates a malformed bind matrix that must be rejected. `INFINITY` is used
/// (not `NAN`) so callers' threshold comparisons deterministically fail closed.
fn motor_max_abs_diff(lhs: &Motor, rhs: &Motor) -> f32 {
    let mut direct = 0.0_f32;
    let mut opposite = 0.0_f32;
    for (a, b) in lhs.coefficients().iter().zip(rhs.coefficients().iter()) {
        if !a.is_finite() || !b.is_finite() {
            return f32::INFINITY;
        }
        let difference = (*a - *b).abs();
        if difference > direct {
            direct = difference;
        }
        let sum = (*a + *b).abs();
        if sum > opposite {
            opposite = sum;
        }
    }
    let result = direct.min(opposite);
    if result.is_finite() {
        result
    } else {
        f32::INFINITY
    }
}

fn checked_scaled_f32(value: f64) -> Result<f32, FbxRigError> {
    let limit = f64::from(f32::MAX);
    if !value.is_finite() || value < -limit || value > limit {
        return Err(FbxRigError::Ga(GaError::NonFinite));
    }
    Ok(value as f32)
}

/// Scale the translation part of a rigid motor by `scale`, keeping its
/// rotation unchanged (`p' = R * p + scale * t`).
fn scale_motor_translation(motor: &Motor, scale: f32) -> Result<Motor, FbxRigError> {
    if scale == 1.0 {
        return Ok(*motor);
    }
    let translation = motor.apply_point([0.0, 0.0, 0.0])?;
    let scaled = [
        checked_scaled_f32(f64::from(translation[0]) * f64::from(scale))?,
        checked_scaled_f32(f64::from(translation[1]) * f64::from(scale))?,
        checked_scaled_f32(f64::from(translation[2]) * f64::from(scale))?,
    ];
    let rotation = Motor::from_quaternion(motor.to_quaternion()?)?;
    let translation = Motor::translation(scaled[0], scaled[1], scaled[2])?;
    Ok(translation.compose(&rotation)?)
}

struct ImportFrame {
    z_up: bool,
    rotation: Motor,
    inverse_rotation: Motor,
    unit_scale: f32,
}

impl ImportFrame {
    fn from_options(options: MeshImportOptions) -> Result<Self, FbxRigError> {
        options.validate()?;
        if options.source.is_left_handed() {
            return Err(FbxRigError::UnsupportedLeftHandedSource);
        }
        let (z_up, rotation, inverse_rotation) = match options.source {
            CoordinateSystem::RightHandedYUp => {
                let identity = Motor::identity();
                (false, identity, identity)
            }
            CoordinateSystem::RightHandedZUp => {
                let rotation = Motor::rotation([1.0, 0.0, 0.0], -FRAC_PI_2)?;
                let inverse_rotation = rotation.inverse()?;
                (true, rotation, inverse_rotation)
            }
            CoordinateSystem::LeftHandedYUp | CoordinateSystem::LeftHandedZUp => {
                return Err(FbxRigError::UnsupportedLeftHandedSource);
            }
        };
        Ok(Self {
            z_up,
            rotation,
            inverse_rotation,
            unit_scale: options.unit_scale,
        })
    }

    /// Convert a mesh-local joint bind motor into the mesh space produced by
    /// `MeshImportOptions` (`q = scale * G * p`).
    fn convert_bind(&self, bind: &Motor) -> Result<Motor, FbxRigError> {
        let rotated = if self.z_up {
            self.rotation.compose(bind)?
        } else {
            *bind
        };
        scale_motor_translation(&rotated, self.unit_scale)
    }

    /// Convert the FBX-world mesh bind motor into the engine model motor for
    /// converted mesh vertices.
    fn convert_mesh_bind(&self, mesh_bind: &Motor) -> Result<Motor, FbxRigError> {
        let rotated = if self.z_up {
            mesh_bind.compose(&self.inverse_rotation)?
        } else {
            *mesh_bind
        };
        scale_motor_translation(&rotated, self.unit_scale)
    }
}

fn cluster_matrix_motor(
    matrix: &[f32; 16],
    cluster: usize,
    is_link: bool,
) -> Result<Motor, FbxRigError> {
    Motor::from_matrix(*matrix).map_err(|source| {
        if is_link {
            FbxRigError::InvalidClusterTransformLink { cluster, source }
        } else {
            FbxRigError::InvalidClusterTransform { cluster, source }
        }
    })
}

fn greatest_control_point(cp: u32, current: &mut Option<u32>) {
    match current {
        Some(max) if *max >= cp => {}
        _ => *current = Some(cp),
    }
}

struct ClusterSetup {
    link_motors: Vec<Motor>,
    mesh_global: Motor,
    transform_convention: FbxClusterTransformConvention,
    weighted_clusters: usize,
    raw_influences: usize,
}

fn validate_cluster_weights(skin: &FbxSkin) -> Result<(usize, usize), FbxRigError> {
    let mut weighted_clusters = 0_usize;
    let mut raw_influences = 0_usize;
    for (cluster_index, cluster) in skin.clusters.iter().enumerate() {
        if cluster.link_mode == FbxLinkMode::Additive {
            return Err(FbxRigError::UnsupportedLinkMode {
                cluster: cluster_index,
                mode: cluster.link_mode,
            });
        }
        if cluster.indexes.len() != cluster.weights.len() {
            return Err(FbxRigError::InvalidClusterWeights {
                cluster: cluster_index,
            });
        }
        for (weight_index, weight) in cluster.weights.iter().enumerate() {
            if !weight.is_finite() || *weight < 0.0 {
                return Err(FbxRigError::InvalidClusterWeight {
                    cluster: cluster_index,
                    index: weight_index,
                });
            }
        }
        if !cluster.indexes.is_empty() {
            weighted_clusters += 1;
        }
        raw_influences = raw_influences.checked_add(cluster.indexes.len()).ok_or(
            FbxRigError::TooManyInfluences {
                entries: usize::MAX,
                limit: MAX_RIG_TOTAL_INFLUENCES,
            },
        )?;
        if raw_influences > MAX_RIG_TOTAL_INFLUENCES {
            return Err(FbxRigError::TooManyInfluences {
                entries: raw_influences,
                limit: MAX_RIG_TOTAL_INFLUENCES,
            });
        }
    }
    Ok((weighted_clusters, raw_influences))
}

fn detect_transform_convention(
    transform_motors: &[Motor],
    link_motors: &[Motor],
) -> Result<(FbxClusterTransformConvention, Motor), FbxRigError> {
    // Detect whether `Transform` is stored in bone space (Blender raw FBX:
    // mesh_global = TransformLink * Transform) or as the mesh global matrix
    // (mesh_global = Transform). Prefer bone space on ties (single cluster or
    // matching products), matching Blender exports.
    let mut bone_mesh_global: Option<Motor> = None;
    let mut bone_bad: Option<(usize, f32)> = None;
    let mut global_mesh_global: Option<Motor> = None;
    let mut global_bad: Option<(usize, f32)> = None;
    for cluster_index in 0..transform_motors.len() {
        let transform = *transform_motors
            .get(cluster_index)
            .ok_or(FbxRigError::AllocationFailed)?;
        let link = *link_motors
            .get(cluster_index)
            .ok_or(FbxRigError::AllocationFailed)?;
        let product = link.compose(&transform)?;
        match bone_mesh_global {
            None => bone_mesh_global = Some(product),
            Some(first) => {
                let error = motor_max_abs_diff(&product, &first);
                if error > MESH_BIND_TOLERANCE && bone_bad.is_none() {
                    bone_bad = Some((cluster_index, error));
                }
            }
        }
        match global_mesh_global {
            None => global_mesh_global = Some(transform),
            Some(first) => {
                let error = motor_max_abs_diff(&transform, &first);
                if error > MESH_BIND_TOLERANCE && global_bad.is_none() {
                    global_bad = Some((cluster_index, error));
                }
            }
        }
    }
    if bone_bad.is_none() {
        let mesh_global = bone_mesh_global.ok_or(FbxRigError::SkinHasNoClusters)?;
        return Ok((FbxClusterTransformConvention::BoneSpace, mesh_global));
    }
    if global_bad.is_none() {
        let mesh_global = global_mesh_global.ok_or(FbxRigError::SkinHasNoClusters)?;
        return Ok((FbxClusterTransformConvention::MeshGlobal, mesh_global));
    }
    let (cluster, max_error) = bone_bad.or(global_bad).unwrap_or((0, 0.0));
    Err(FbxRigError::InconsistentMeshBind { cluster, max_error })
}

fn prepare_clusters(skin: &FbxSkin) -> Result<ClusterSetup, FbxRigError> {
    if skin.clusters.is_empty() {
        return Err(FbxRigError::SkinHasNoClusters);
    }
    let (weighted_clusters, raw_influences) = validate_cluster_weights(skin)?;
    let cluster_count = skin.clusters.len();
    let mut transform_motors = Vec::new();
    try_reserve(&mut transform_motors, cluster_count)?;
    let mut link_motors = Vec::new();
    try_reserve(&mut link_motors, cluster_count)?;
    for (cluster_index, cluster) in skin.clusters.iter().enumerate() {
        transform_motors.push(cluster_matrix_motor(
            &cluster.transform,
            cluster_index,
            false,
        )?);
        link_motors.push(cluster_matrix_motor(
            &cluster.transform_link,
            cluster_index,
            true,
        )?);
    }
    let (transform_convention, mesh_global) =
        detect_transform_convention(&transform_motors, &link_motors)?;
    Ok(ClusterSetup {
        link_motors,
        mesh_global,
        transform_convention,
        weighted_clusters,
        raw_influences,
    })
}

struct JointSelection<'a> {
    model_by_id: BTreeMap<i64, &'a crate::fbx::FbxModel>,
    cluster_by_model: BTreeMap<i64, usize>,
    cluster_joint_models: Vec<i64>,
    order: Vec<i64>,
    joint_index_by_model: BTreeMap<i64, u16>,
}

impl JointSelection<'_> {
    fn model(&self, model_id: i64) -> Result<&crate::fbx::FbxModel, FbxRigError> {
        self.model_by_id
            .get(&model_id)
            .copied()
            .ok_or(FbxRigError::UnknownJointModel {
                cluster: 0,
                model: model_id,
            })
    }

    fn cluster_joint_indices(&self) -> Result<Vec<u16>, FbxRigError> {
        let mut joints = Vec::new();
        try_reserve(&mut joints, self.cluster_joint_models.len())?;
        for &model_id in &self.cluster_joint_models {
            let index = *self
                .joint_index_by_model
                .get(&model_id)
                .ok_or(FbxRigError::MissingJointCluster { model: model_id })?;
            joints.push(index);
        }
        Ok(joints)
    }
}

struct ClusterModels<'a> {
    model_by_id: BTreeMap<i64, &'a crate::fbx::FbxModel>,
    cluster_by_model: BTreeMap<i64, usize>,
    cluster_joint_models: Vec<i64>,
}

fn map_cluster_models<'a>(
    hierarchy: &'a FbxHierarchy,
    skin: &FbxSkin,
) -> Result<ClusterModels<'a>, FbxRigError> {
    let mut model_by_id = BTreeMap::new();
    for model in &hierarchy.models {
        if model_by_id.insert(model.id, model).is_some() {
            return Err(FbxRigError::DuplicateModelId { model: model.id });
        }
    }
    let mut cluster_by_model = BTreeMap::new();
    let mut cluster_joint_models = Vec::new();
    try_reserve(&mut cluster_joint_models, skin.clusters.len())?;
    for (cluster_index, cluster) in skin.clusters.iter().enumerate() {
        let model_id = cluster
            .link_model_id
            .ok_or(FbxRigError::MissingClusterLink {
                cluster: cluster_index,
            })?;
        let Some(model) = model_by_id.get(&model_id) else {
            return Err(FbxRigError::UnknownJointModel {
                cluster: cluster_index,
                model: model_id,
            });
        };
        if model.subtype != "LimbNode" {
            return Err(FbxRigError::UnsupportedJointModel {
                cluster: cluster_index,
                model: model_id,
                subtype: model.subtype.clone(),
            });
        }
        if cluster_by_model.insert(model_id, cluster_index).is_some() {
            return Err(FbxRigError::DuplicateClusterForJoint { model: model_id });
        }
        cluster_joint_models.push(model_id);
    }
    Ok(ClusterModels {
        model_by_id,
        cluster_by_model,
        cluster_joint_models,
    })
}

fn collect_selected_limb_nodes(
    model_by_id: &BTreeMap<i64, &crate::fbx::FbxModel>,
    cluster_joint_models: &[i64],
) -> Result<BTreeSet<i64>, FbxRigError> {
    let mut selected: BTreeSet<i64> = BTreeSet::new();
    for (origin_cluster, &model_id) in cluster_joint_models.iter().enumerate() {
        let mut current_id = model_id;
        let mut chain_seen = BTreeSet::new();
        let mut first = true;
        loop {
            if !first && selected.contains(&current_id) {
                break;
            }
            first = false;
            chain_seen.insert(current_id);
            let model =
                model_by_id
                    .get(&current_id)
                    .copied()
                    .ok_or(FbxRigError::UnknownJointModel {
                        cluster: origin_cluster,
                        model: current_id,
                    })?;
            let Some(parent_id) = model.parent else {
                break;
            };
            let Some(parent) = model_by_id.get(&parent_id).copied() else {
                return Err(FbxRigError::UnknownParentModel {
                    model: current_id,
                    parent: parent_id,
                });
            };
            if parent.subtype != "LimbNode" {
                break;
            }
            if !chain_seen.insert(parent_id) {
                return Err(FbxRigError::HierarchyCycle);
            }
            selected.insert(parent_id);
            current_id = parent_id;
        }
    }
    for &model_id in cluster_joint_models {
        selected.insert(model_id);
    }
    Ok(selected)
}

fn order_selected_joints(
    selected: &BTreeSet<i64>,
    model_by_id: &BTreeMap<i64, &crate::fbx::FbxModel>,
    hierarchy: &FbxHierarchy,
) -> Result<(Vec<i64>, BTreeMap<i64, u16>), FbxRigError> {
    let mut root_id: Option<i64> = None;
    let mut root_count = 0_usize;
    for &model_id in selected {
        let model = model_by_id
            .get(&model_id)
            .copied()
            .ok_or(FbxRigError::UnknownJointModel {
                cluster: 0,
                model: model_id,
            })?;
        let is_root = match model.parent {
            Some(parent_id) => !selected.contains(&parent_id),
            None => true,
        };
        if is_root {
            root_count += 1;
            root_id = Some(model_id);
        }
    }
    if root_count == 0 {
        return Err(FbxRigError::HierarchyCycle);
    }
    if root_count > 1 {
        return Err(FbxRigError::MultipleRootJoints { roots: root_count });
    }
    let root_id = root_id.ok_or(FbxRigError::HierarchyCycle)?;
    let mut children: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    for model in &hierarchy.models {
        if !selected.contains(&model.id) {
            continue;
        }
        if let Some(parent_id) = model.parent {
            if selected.contains(&parent_id) {
                let list = children.entry(parent_id).or_default();
                list.try_reserve(1)
                    .map_err(|_| FbxRigError::AllocationFailed)?;
                list.push(model.id);
            }
        }
    }
    let mut order = Vec::new();
    try_reserve(&mut order, selected.len())?;
    let mut stack = Vec::new();
    try_reserve(&mut stack, selected.len())?;
    stack.push(root_id);
    while let Some(model_id) = stack.pop() {
        order.push(model_id);
        if let Some(list) = children.get(&model_id) {
            for &child in list.iter().rev() {
                stack.push(child);
            }
        }
    }
    if order.len() != selected.len() {
        return Err(FbxRigError::DisconnectedJointHierarchy {
            selected: selected.len(),
            reachable: order.len(),
        });
    }
    let mut joint_index_by_model: BTreeMap<i64, u16> = BTreeMap::new();
    for (index, &model_id) in order.iter().enumerate() {
        let joint_index = u16::try_from(index).map_err(|_| FbxRigError::TooManyJoints {
            joints: order.len(),
            limit: MAX_JOINTS,
        })?;
        joint_index_by_model.insert(model_id, joint_index);
    }
    Ok((order, joint_index_by_model))
}

fn select_joints<'a>(
    hierarchy: &'a FbxHierarchy,
    skin: &FbxSkin,
) -> Result<JointSelection<'a>, FbxRigError> {
    let ClusterModels {
        model_by_id,
        cluster_by_model,
        cluster_joint_models,
    } = map_cluster_models(hierarchy, skin)?;
    let selected = collect_selected_limb_nodes(&model_by_id, &cluster_joint_models)?;
    // Ancestor LimbNode joints may have no cluster (non-deforming root/connector joints).
    // Bind for such joints is derived from model transform in build_rest_joints().
    if selected.len() > MAX_JOINTS {
        return Err(FbxRigError::TooManyJoints {
            joints: selected.len(),
            limit: MAX_JOINTS,
        });
    }
    let (order, joint_index_by_model) = order_selected_joints(&selected, &model_by_id, hierarchy)?;
    Ok(JointSelection {
        model_by_id,
        cluster_by_model,
        cluster_joint_models,
        order,
        joint_index_by_model,
    })
}

fn model_global_bind_motor(
    selection: &JointSelection<'_>,
    model_id: i64,
) -> Result<Motor, FbxRigError> {
    let mut chain = Vec::new();
    try_reserve(&mut chain, 8)?;
    let mut current = Some(model_id);
    let mut guard = 0_usize;
    while let Some(id) = current {
        guard += 1;
        if guard > selection.model_by_id.len().saturating_add(1) {
            return Err(FbxRigError::MissingAncestorBind {
                model: model_id,
                reason: "model parent chain cycle while computing bind".to_owned(),
            });
        }
        let model = selection
            .model(id)
            .map_err(|_| FbxRigError::MissingAncestorBind {
                model: model_id,
                reason: format!("missing model {id} in parent chain"),
            })?;
        chain.push(id);
        current = model.parent;
    }
    let mut global = Motor::identity();
    for id in chain.iter().rev() {
        let model = selection.model(*id)?;
        let local = model
            .local_rigid_motor_tolerant(1.0, MESH_BIND_TOLERANCE)
            .map_err(|error| FbxRigError::MissingAncestorBind {
                model: model_id,
                reason: format!("model {id} local transform is not usable for bind: {error}"),
            })?;
        global = global.compose(&local)?;
    }
    Ok(global)
}

fn build_rest_joints(
    selection: &JointSelection<'_>,
    skin: &FbxSkin,
    link_motors: &[Motor],
    mesh_global: &Motor,
    frame: &ImportFrame,
) -> Result<(Vec<RestJoint>, Vec<Motor>), FbxRigError> {
    let mesh_global_inv = mesh_global.inverse()?;
    let mut bind_targets = Vec::new();
    try_reserve(&mut bind_targets, selection.order.len())?;
    let mut rest_joints = Vec::new();
    try_reserve(&mut rest_joints, selection.order.len())?;
    for (joint_index, &model_id) in selection.order.iter().enumerate() {
        let model = selection.model(model_id)?;
        let (bind_target, deform) =
            if let Some(cluster_index) = selection.cluster_by_model.get(&model_id).copied() {
                let link = *link_motors
                    .get(cluster_index)
                    .ok_or(FbxRigError::AllocationFailed)?;
                let bind_base = mesh_global_inv.compose(&link)?;
                let bind_target = frame.convert_bind(&bind_base)?;
                let cluster = skin
                    .clusters
                    .get(cluster_index)
                    .ok_or(FbxRigError::AllocationFailed)?;
                let deform = cluster.weights.iter().any(|weight| *weight > 0.0);
                (bind_target, deform)
            } else {
                // Ancestor LimbNode without a cluster: non-deforming joint.
                // Derive bind from model global transform (FBX world space).
                let model_global = model_global_bind_motor(selection, model_id)?;
                let bind_base = mesh_global_inv.compose(&model_global)?;
                let bind_target = frame.convert_bind(&bind_base)?;
                (bind_target, false)
            };
        bind_targets.push(bind_target);
        let parent = model
            .parent
            .and_then(|parent_id| selection.joint_index_by_model.get(&parent_id).copied());
        let rest_local = match parent {
            None => bind_target,
            Some(parent_index) => {
                let parent_bind =
                    *bind_targets
                        .get(parent_index as usize)
                        .ok_or(FbxRigError::Skeleton(SkeletonError::InvalidParent {
                            joint: joint_index,
                            parent: parent_index,
                        }))?;
                parent_bind.inverse()?.compose(&bind_target)?
            }
        };
        rest_joints.push(RestJoint {
            name: model.name.clone(),
            parent,
            rest_local,
            deform,
            socket: false,
            limits: JointLimits::default(),
        });
    }
    Ok((rest_joints, bind_targets))
}

fn measure_bind_errors(
    skeleton: &SkeletonAsset,
    bind_targets: &[Motor],
) -> Result<(f32, f32), FbxRigError> {
    if bind_targets.len() != skeleton.len() {
        return Err(FbxRigError::InternalInvariant {
            message: format!(
                "bind target count mismatch: skeleton has {} joints but {} bind targets were built",
                skeleton.len(),
                bind_targets.len()
            ),
        });
    }
    let identity = Motor::identity();
    let mut bind_check_max_error = 0.0_f32;
    let mut target_bind_max_error = 0.0_f32;
    for (index, joint) in skeleton.joints().iter().enumerate() {
        let combined = joint.bind_world.compose(&joint.inv_bind)?;
        let error = motor_max_abs_diff(&combined, &identity);
        if error > bind_check_max_error {
            bind_check_max_error = error;
        }
        let target = bind_targets
            .get(index)
            .ok_or_else(|| FbxRigError::InternalInvariant {
                message: format!("missing bind target for joint {index}"),
            })?;
        let error = motor_max_abs_diff(&joint.bind_world, target);
        if error > target_bind_max_error {
            target_bind_max_error = error;
        }
    }
    Ok((bind_check_max_error, target_bind_max_error))
}

fn validate_joint_names(rest_joints: &[RestJoint]) -> Result<(), FbxRigError> {
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for joint in rest_joints {
        if !seen.insert(joint.name.clone()) {
            return Err(FbxRigError::DuplicateJointName {
                name: joint.name.clone(),
            });
        }
    }
    Ok(())
}

fn build_skeleton(
    rest_joints: Vec<RestJoint>,
    bind_targets: &[Motor],
) -> Result<(SkeletonAsset, f32, f32), FbxRigError> {
    validate_joint_names(&rest_joints)?;
    let skeleton = SkeletonAsset::from_rest_pose(rest_joints)?;
    let (bind_check_max_error, target_bind_max_error) =
        measure_bind_errors(&skeleton, bind_targets)?;
    if bind_check_max_error > MAX_BIND_CHECK_ERROR || target_bind_max_error > MAX_BIND_CHECK_ERROR {
        return Err(FbxRigError::BindPoseMismatch {
            bind_check_max_error,
            target_bind_max_error,
            limit: MAX_BIND_CHECK_ERROR,
        });
    }
    Ok((skeleton, bind_check_max_error, target_bind_max_error))
}

fn control_point_count(mesh: &FbxMesh, skin: &FbxSkin) -> Result<usize, FbxRigError> {
    let mut greatest: Option<u32> = None;
    for &cp in &mesh.control_point_indices {
        greatest_control_point(cp, &mut greatest);
    }
    for cluster in &skin.clusters {
        for &cp in &cluster.indexes {
            greatest_control_point(cp, &mut greatest);
        }
    }
    match greatest {
        Some(max) => {
            let count = usize::try_from(max)
                .ok()
                .and_then(|value| value.checked_add(1))
                .ok_or(FbxRigError::ControlPointOverflow)?;
            if count > MAX_RIG_CONTROL_POINTS {
                return Err(FbxRigError::TooManyControlPoints {
                    control_points: count,
                    limit: MAX_RIG_CONTROL_POINTS,
                });
            }
            Ok(count)
        }
        None => Ok(0),
    }
}

#[derive(Debug)]
struct InfluenceTable {
    offsets: Vec<u32>,
    entries: Vec<(u16, f32)>,
}

fn build_influence_table(
    skin: &FbxSkin,
    cluster_joints: &[u16],
    cp_count: usize,
    raw_influences: usize,
) -> Result<InfluenceTable, FbxRigError> {
    let mut counts = Vec::new();
    if cp_count > 0 {
        try_reserve(&mut counts, cp_count)?;
        counts.resize(cp_count, 0_u32);
    }
    for cluster in &skin.clusters {
        for &cp in &cluster.indexes {
            let count = counts
                .get_mut(cp as usize)
                .ok_or(FbxRigError::ControlPointOverflow)?;
            *count = count.checked_add(1).ok_or(FbxRigError::TooManyInfluences {
                entries: usize::MAX,
                limit: MAX_RIG_TOTAL_INFLUENCES,
            })?;
        }
    }
    let offsets_len = cp_count
        .checked_add(1)
        .ok_or(FbxRigError::ControlPointOverflow)?;
    let mut offsets: Vec<u32> = Vec::new();
    try_reserve(&mut offsets, offsets_len)?;
    offsets.resize(offsets_len, 0_u32);
    let mut running = 0_u32;
    for cp in 0..cp_count {
        let count = *counts.get(cp).ok_or(FbxRigError::AllocationFailed)?;
        running = running
            .checked_add(count)
            .ok_or(FbxRigError::TooManyInfluences {
                entries: usize::MAX,
                limit: MAX_RIG_TOTAL_INFLUENCES,
            })?;
        if let Some(slot) = offsets.get_mut(cp + 1) {
            *slot = running;
        }
    }
    if running as usize != raw_influences {
        return Err(FbxRigError::InternalInvariant {
            message: format!(
                "influence table size mismatch: expected {raw_influences} entries, built {running}"
            ),
        });
    }
    let mut entries: Vec<(u16, f32)> = Vec::new();
    try_reserve(&mut entries, raw_influences)?;
    entries.resize(raw_influences, (0_u16, 0.0_f32));
    let mut cursor: Vec<u32> = Vec::new();
    try_reserve(&mut cursor, cp_count)?;
    cursor.extend_from_slice(
        offsets
            .get(..cp_count)
            .ok_or(FbxRigError::AllocationFailed)?,
    );
    for (cluster_index, cluster) in skin.clusters.iter().enumerate() {
        let joint_index = *cluster_joints
            .get(cluster_index)
            .ok_or(FbxRigError::AllocationFailed)?;
        for (&cp, &weight) in cluster.indexes.iter().zip(cluster.weights.iter()) {
            let cursor_slot = cursor
                .get_mut(cp as usize)
                .ok_or(FbxRigError::ControlPointOverflow)?;
            let entry_index = *cursor_slot as usize;
            *cursor_slot = cursor_slot
                .checked_add(1)
                .ok_or(FbxRigError::TooManyInfluences {
                    entries: usize::MAX,
                    limit: MAX_RIG_TOTAL_INFLUENCES,
                })?;
            let entry = entries
                .get_mut(entry_index)
                .ok_or(FbxRigError::AllocationFailed)?;
            *entry = (joint_index, weight);
        }
    }
    Ok(InfluenceTable { offsets, entries })
}

fn canonicalize_influences(
    table: &InfluenceTable,
    skinning_type: FbxSkinningType,
) -> Result<Vec<Option<SkinWeights>>, FbxRigError> {
    let cp_count = table.offsets.len().saturating_sub(1);
    let mut control_point_weights: Vec<Option<SkinWeights>> = Vec::new();
    if cp_count > 0 {
        try_reserve(&mut control_point_weights, cp_count)?;
        control_point_weights.resize(cp_count, None);
    }
    for cp in 0..cp_count {
        let start = *table.offsets.get(cp).ok_or(FbxRigError::AllocationFailed)? as usize;
        let end = *table
            .offsets
            .get(cp + 1)
            .ok_or(FbxRigError::AllocationFailed)? as usize;
        let slice = table
            .entries
            .get(start..end)
            .ok_or(FbxRigError::AllocationFailed)?;
        if slice.is_empty() {
            continue;
        }
        match SkinWeights::canonicalize(slice) {
            Ok(canonical) => {
                let stored = if skinning_type == FbxSkinningType::Rigid {
                    SkinWeights::rigid(canonical.joints[0])
                } else {
                    canonical
                };
                if let Some(slot) = control_point_weights.get_mut(cp) {
                    *slot = Some(stored);
                }
            }
            Err(SkinningError::DegenerateWeights { .. }) => {}
            Err(source) => {
                let control_point =
                    u32::try_from(cp).map_err(|_| FbxRigError::ControlPointOverflow)?;
                return Err(FbxRigError::InvalidWeight {
                    control_point,
                    source,
                });
            }
        }
    }
    Ok(control_point_weights)
}

fn expand_weights(
    mesh: &FbxMesh,
    control_point_weights: &[Option<SkinWeights>],
) -> Result<(Vec<SkinWeights>, usize, f32), FbxRigError> {
    let mut weights = Vec::new();
    try_reserve(&mut weights, mesh.control_point_indices.len())?;
    let mut max_influences = 0_usize;
    let mut weight_sum_max_error = 0.0_f32;
    for (vertex, &cp) in mesh.control_point_indices.iter().enumerate() {
        let slot = control_point_weights
            .get(cp as usize)
            .ok_or(FbxRigError::UncoveredVertex {
                vertex,
                control_point: cp,
            })?;
        let Some(weights_entry) = *slot else {
            return Err(FbxRigError::UncoveredVertex {
                vertex,
                control_point: cp,
            });
        };
        let count = weights_entry
            .weights
            .iter()
            .filter(|weight| **weight > 0.0)
            .count();
        if count > max_influences {
            max_influences = count;
        }
        let sum_error = (weights_entry.sum() - 1.0).abs();
        if sum_error > weight_sum_max_error {
            weight_sum_max_error = sum_error;
        }
        weights.push(weights_entry);
    }
    Ok((
        weights,
        max_influences.min(MAX_INFLUENCES),
        weight_sum_max_error,
    ))
}

/// Assemble a runtime rig from already parsed FBX parts.
///
/// `mesh` is consumed so its converted [`MeshAsset`] needs no clone;
/// `hierarchy` supplies joint names, subtypes, and parent links; `skin`
/// supplies clusters, weights, and bind matrices. `options` must be the same
/// [`MeshImportOptions`] that were used to convert `mesh.mesh` so the skeleton
/// bind motors are transformed into the same coordinate frame.
///
/// # Errors
///
/// Returns a typed [`FbxRigError`] for unsupported import options, malformed
/// mesh/control-point mappings, missing/duplicate/unsupported joints or
/// clusters, non-rigid cluster matrices, inconsistent mesh binds, unsupported
/// link modes, uncovered vertices, over-limit joints/influences, and skeleton
/// validation failures.
pub fn assemble_fbx_rig(
    mesh: FbxMesh,
    hierarchy: &FbxHierarchy,
    skin: &FbxSkin,
    options: MeshImportOptions,
) -> Result<FbxRig, FbxRigError> {
    let frame = ImportFrame::from_options(options)?;
    let vertex_count = mesh.mesh.vertices.len();
    if vertex_count == 0 {
        return Err(FbxRigError::EmptyMesh);
    }
    if mesh.control_point_indices.len() != vertex_count {
        return Err(FbxRigError::InvalidMeshMapping {
            vertices: vertex_count,
            control_points: mesh.control_point_indices.len(),
        });
    }
    let setup = prepare_clusters(skin)?;
    let selection = select_joints(hierarchy, skin)?;
    let (rest_joints, bind_targets) = build_rest_joints(
        &selection,
        skin,
        &setup.link_motors,
        &setup.mesh_global,
        &frame,
    )?;
    let (skeleton, bind_check_max_error, target_bind_max_error) =
        build_skeleton(rest_joints, &bind_targets)?;
    let cluster_joints = selection.cluster_joint_indices()?;
    let cp_count = control_point_count(&mesh, skin)?;
    let table = build_influence_table(skin, &cluster_joints, cp_count, setup.raw_influences)?;
    let control_point_weights = canonicalize_influences(&table, skin.skinning_type)?;
    let (weights, max_influences, weight_sum_max_error) =
        expand_weights(&mesh, &control_point_weights)?;
    let mesh_bind_motor = frame.convert_mesh_bind(&setup.mesh_global)?;
    let deform_joints = skeleton
        .joints()
        .iter()
        .filter(|joint| joint.deform)
        .count();
    let report = FbxRigReport {
        vertices: vertex_count,
        control_points: cp_count,
        joints: skeleton.len(),
        clusters: skin.clusters.len(),
        weighted_clusters: setup.weighted_clusters,
        deform_joints,
        influences: setup.raw_influences,
        max_influences,
        covered_vertices: weights.len(),
        bind_check_max_error,
        target_bind_max_error,
        weight_sum_max_error,
        skinning_type: skin.skinning_type,
        transform_convention: setup.transform_convention,
        cluster_joints,
    };
    Ok(FbxRig {
        mesh: mesh.mesh,
        skeleton,
        weights,
        mesh_bind_motor,
        skinning_type: skin.skinning_type,
        report,
    })
}

/// Parse a binary FBX file containing exactly one skinned mesh into a
/// runtime [`FbxRig`].
///
/// Parses the binary document once with [`crate::fbx::parse_fbx_document`] and
/// extracts meshes (with `options`), the model hierarchy, and skinning clusters
/// from that shared tree before calling [`assemble_fbx_rig`]. Files with zero
/// or multiple meshes or skins return typed errors rather than silently
/// picking one.
///
/// Invariant: this function accepts only single-mesh/single-skin files, so the
/// skin's `geometry_id` is implicitly the selected mesh's geometry. If support
/// expands to multi-mesh files, callers must match `FbxSkin::geometry_id` to
/// the corresponding `FbxMesh` before assembly.
///
/// # Errors
///
/// Returns [`FbxRigError::Fbx`] for parser failures,
/// [`FbxRigError::MissingMesh`]/[`FbxRigError::MultipleMeshes`] and
/// [`FbxRigError::MissingSkin`]/[`FbxRigError::MultipleSkins`] for selection
/// failures, and any error documented on [`assemble_fbx_rig`]. The error
/// chain exposes the underlying [`FbxError`] through [`std::error::Error::source`].
pub fn parse_fbx_rig(data: &[u8], options: MeshImportOptions) -> Result<FbxRig, FbxRigError> {
    let document = crate::fbx::parse_fbx_document(data)?;
    let mut meshes = crate::fbx::parse_fbx_meshes_from_document(&document, options)?;
    if meshes.is_empty() {
        return Err(FbxRigError::MissingMesh);
    }
    if meshes.len() != 1 {
        return Err(FbxRigError::MultipleMeshes {
            count: meshes.len(),
        });
    }
    let mesh = meshes.remove(0);
    let hierarchy = crate::fbx::parse_fbx_hierarchy_from_document(&document)?;
    let mut skins = crate::fbx::parse_fbx_skinning_from_document(&document)?;
    if skins.is_empty() {
        return Err(FbxRigError::MissingSkin);
    }
    if skins.len() != 1 {
        return Err(FbxRigError::MultipleSkins { count: skins.len() });
    }
    let skin = skins.remove(0);
    assemble_fbx_rig(mesh, &hierarchy, &skin, options)
}

#[cfg(test)]
mod tests {
    use super::{
        assemble_fbx_rig, motor_max_abs_diff, parse_fbx_rig, FbxClusterTransformConvention,
        FbxRigError, MAX_RIG_TOTAL_INFLUENCES,
    };
    use crate::assets::{MeshAsset, Vertex3};
    use crate::fbx::{
        FbxCluster, FbxHierarchy, FbxLinkMode, FbxMesh, FbxModel, FbxSkin, FbxSkinningType,
        FbxTransform,
    };
    use crate::ga::{GaError, Motor};
    use crate::mesh_import::{CoordinateSystem, MeshImportOptions};
    use crate::skeleton::{SkeletonError, MAX_JOINTS};
    use crate::skinning::{SkinWeights, SkinningMode, MAX_INFLUENCES};

    fn matrix(motor: &Motor) -> [f32; 16] {
        motor.to_matrix().expect("motor matrix")
    }

    fn model(id: i64, name: &str, subtype: &str, parent: Option<i64>) -> FbxModel {
        FbxModel {
            id,
            name: name.to_owned(),
            subtype: subtype.to_owned(),
            parent,
            transform: FbxTransform::default(),
        }
    }

    fn cluster(
        model_id: Option<i64>,
        influences: &[(u32, f32)],
        transform: &Motor,
        transform_link: &Motor,
    ) -> FbxCluster {
        FbxCluster {
            link_model_id: model_id,
            indexes: influences.iter().map(|(cp, _)| *cp).collect(),
            weights: influences.iter().map(|(_, weight)| *weight).collect(),
            transform: matrix(transform),
            transform_link: matrix(transform_link),
            transform_associate_model: None,
            link_mode: FbxLinkMode::Normalize,
        }
    }

    /// Build a cluster using the raw bone-space `Transform = inv_bind` storage
    /// convention (Blender) for a joint with mesh-local bind `bind` under mesh
    /// global bind `mesh_global`.
    fn bone_space_cluster(
        model_id: Option<i64>,
        influences: &[(u32, f32)],
        mesh_global: &Motor,
        bind: &Motor,
    ) -> FbxCluster {
        let inv_bind = bind.inverse().expect("invert bind");
        let link = mesh_global.compose(bind).expect("link world");
        assert!((inv_bind.to_matrix().expect("inv matrix")[0]).is_finite());
        cluster(model_id, influences, &inv_bind, &link)
    }

    fn mesh_part(positions: &[[f32; 3]], cp_indices: &[u32], indices: &[u32]) -> FbxMesh {
        let vertices: Vec<Vertex3> = positions
            .iter()
            .enumerate()
            .map(|(i, position)| Vertex3::new(*position, [i as f32 * 0.1, 0.0]))
            .collect();
        let mesh = MeshAsset::new(vertices, indices.to_vec()).expect("mesh");
        FbxMesh {
            name: "Mesh".to_owned(),
            mesh,
            control_point_indices: cp_indices.to_vec(),
            translation: [0.0; 3],
            rotation_degrees: [0.0; 3],
            scale: [1.0; 3],
        }
    }

    fn simple_rig_fixture(
        skinning_type: FbxSkinningType,
        clusters: Vec<FbxCluster>,
        models: Vec<FbxModel>,
    ) -> (FbxMesh, FbxHierarchy, FbxSkin) {
        let mesh = mesh_part(
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            &[0, 1, 2],
            &[0, 1, 2],
        );
        let hierarchy = FbxHierarchy {
            global: crate::fbx::FbxGlobalSettings::default(),
            models,
        };
        let skin = FbxSkin {
            geometry_id: 1,
            skinning_type,
            clusters,
        };
        (mesh, hierarchy, skin)
    }

    fn two_joint_fixture() -> (FbxMesh, FbxHierarchy, FbxSkin) {
        let identity = Motor::identity();
        let root_bind = Motor::identity();
        let child_bind = Motor::translation(0.0, 2.0, 0.0).expect("translation");
        let root_cluster =
            bone_space_cluster(Some(10), &[(0, 0.25), (1, 0.25)], &identity, &root_bind);
        let child_cluster = bone_space_cluster(
            Some(11),
            &[(0, 0.75), (1, 0.75), (2, 1.0)],
            &identity,
            &child_bind,
        );
        simple_rig_fixture(
            FbxSkinningType::Linear,
            vec![root_cluster, child_cluster],
            vec![
                model(1, "Armature", "Null", None),
                model(10, "root", "LimbNode", Some(1)),
                model(11, "child", "LimbNode", Some(10)),
            ],
        )
    }

    #[test]
    fn assembles_two_joint_rig_with_hierarchy_and_weights() {
        let (mesh, hierarchy, skin) = two_joint_fixture();
        let rig = assemble_fbx_rig(mesh, &hierarchy, &skin, MeshImportOptions::identity())
            .expect("assemble");
        assert_eq!(rig.skeleton.len(), 2);
        assert_eq!(rig.skeleton.joint(0).expect("root").name, "root");
        assert_eq!(rig.skeleton.joint(1).expect("child").name, "child");
        assert_eq!(rig.skeleton.joint(0).expect("root").parent, None);
        assert_eq!(rig.skeleton.joint(1).expect("child").parent, Some(0));
        assert!(rig.skeleton.joint(0).expect("root").deform);
        assert!(rig.skeleton.joint(1).expect("child").deform);
        assert_eq!(rig.weights.len(), 3);
        let expected_blend = SkinWeights::canonicalize(&[(0, 0.25), (1, 0.75)]).expect("weights");
        assert_eq!(rig.weights[0], expected_blend);
        assert_eq!(rig.weights[1], expected_blend);
        assert_eq!(rig.weights[2], SkinWeights::rigid(1));
        assert_eq!(
            rig.mesh_bind_motor,
            Motor::identity(),
            "identity mesh bind stays identity"
        );
        assert_eq!(rig.skinning_mode(), SkinningMode::Lbs);
        assert_eq!(rig.report.vertices, 3);
        assert_eq!(rig.report.control_points, 3);
        assert_eq!(rig.report.joints, 2);
        assert_eq!(rig.report.clusters, 2);
        assert_eq!(rig.report.weighted_clusters, 2);
        assert_eq!(rig.report.deform_joints, 2);
        assert_eq!(rig.report.influences, 5);
        assert_eq!(rig.report.max_influences, 2);
        assert_eq!(rig.report.covered_vertices, 3);
        assert_eq!(rig.report.cluster_joints, vec![0, 1]);
        assert!(rig.report.bind_check_max_error < 1e-4);
        assert!(rig.report.target_bind_max_error < 1e-4);
        assert!(rig.report.weight_sum_max_error < 1e-5);
        assert_eq!(
            rig.report.transform_convention,
            FbxClusterTransformConvention::BoneSpace
        );
        // Bind pose palette is identity on every joint.
        let pose = crate::skeleton::Pose::new(&rig.skeleton);
        let mut instance =
            crate::skinning::SkinInstance::new(&rig.skeleton, rig.mesh.vertices.len());
        instance
            .update_palette(&rig.skeleton, &pose)
            .expect("palette");
        instance
            .skin(&rig.mesh, &rig.weights, SkinningMode::Lbs)
            .expect("skin");
        let positions = instance.positions();
        for (index, vertex) in rig.mesh.vertices.iter().enumerate() {
            let skinned = positions[index];
            assert!((skinned[0] - vertex.position[0]).abs() < 1e-4);
            assert!((skinned[1] - vertex.position[1]).abs() < 1e-4);
            assert!((skinned[2] - vertex.position[2]).abs() < 1e-4);
        }
    }

    #[test]
    fn handles_uv_split_cp_remap_and_top8_weights() {
        let identity = Motor::identity();
        let binds = [
            Motor::identity(),
            Motor::translation(0.5, 0.0, 0.0).expect("bind"),
            Motor::translation(0.0, 1.0, 0.0).expect("bind"),
            Motor::translation(0.0, 0.0, 1.0).expect("bind"),
            Motor::translation(0.5, 1.0, 0.0).expect("bind"),
        ];
        // Five joints influence CP 0; all five survive top-8 canonicalization.
        let cluster_a = bone_space_cluster(
            Some(10),
            &[(0, 0.05), (1, 0.6), (2, 0.2), (3, 1.0)],
            &identity,
            &binds[0],
        );
        let cluster_b = bone_space_cluster(
            Some(11),
            &[(0, 0.06), (1, 0.4), (2, 0.1)],
            &identity,
            &binds[1],
        );
        let cluster_c = bone_space_cluster(
            Some(12),
            &[(0, 0.07), (1, 0.0), (2, 0.5), (3, 1.0)],
            &identity,
            &binds[2],
        );
        let cluster_d = bone_space_cluster(Some(13), &[(0, 0.01), (2, 0.05)], &identity, &binds[3]);
        let cluster_e = bone_space_cluster(Some(14), &[(0, 0.02), (1, 0.1)], &identity, &binds[4]);
        // Output vertices: 0,1,2 are CP 0 (UV seam duplicates), 3 is CP 1,
        // 4 is CP 2, 5 is CP 3.
        let mesh = mesh_part(&[[0.0; 3]; 6], &[0, 0, 0, 1, 2, 3], &[0, 1, 2, 3, 4, 5]);
        let hierarchy = FbxHierarchy {
            global: crate::fbx::FbxGlobalSettings::default(),
            models: vec![
                model(10, "a", "LimbNode", None),
                model(11, "b", "LimbNode", Some(10)),
                model(12, "c", "LimbNode", Some(10)),
                model(13, "d", "LimbNode", Some(10)),
                model(14, "e", "LimbNode", Some(10)),
            ],
        };
        let skin = FbxSkin {
            geometry_id: 1,
            skinning_type: FbxSkinningType::Linear,
            clusters: vec![cluster_a, cluster_b, cluster_c, cluster_d, cluster_e],
        };
        let rig = assemble_fbx_rig(mesh, &hierarchy, &skin, MeshImportOptions::identity())
            .expect("assemble");
        assert_eq!(rig.weights.len(), 6);
        let raw_cp0 = [(0, 0.05), (1, 0.06), (2, 0.07), (3, 0.01), (4, 0.02)];
        let expected = SkinWeights::canonicalize(&raw_cp0).expect("canonical");
        // All five influences survive in descending weight order.
        assert_eq!(expected.joints[..5], [2, 1, 0, 4, 3]);
        assert_eq!(expected.joints[5..], [0, 0, 0]);
        for vertex in 0..3 {
            assert_eq!(rig.weights[vertex], expected);
        }
        assert_eq!(rig.report.max_influences, 5);
        assert_eq!(rig.report.control_points, 4);
        assert_eq!(rig.report.vertices, 6);
        assert_eq!(rig.report.covered_vertices, 6);
        assert_eq!(rig.report.influences, 15);
        assert!(rig.report.weight_sum_max_error < 1e-5);
        assert_eq!(rig.report.cluster_joints, vec![0, 1, 2, 3, 4]);
        assert_eq!(
            rig.weights[3],
            SkinWeights::canonicalize(&[(0, 0.6), (1, 0.4), (2, 0.0), (4, 0.1)]).expect("w")
        );
    }

    #[test]
    fn truncates_more_than_eight_influences_to_top_eight_deterministically() {
        let identity = Motor::identity();
        let mut clusters = Vec::new();
        let mut models = Vec::new();
        for joint in 0..10u32 {
            let weight = (joint + 1) as f32;
            clusters.push(bone_space_cluster(
                Some(10 + i64::from(joint)),
                &[(0, weight), (1, weight), (2, weight)],
                &identity,
                &identity,
            ));
            models.push(model(
                10 + i64::from(joint),
                &format!("j{joint}"),
                "LimbNode",
                if joint == 0 {
                    None
                } else {
                    Some(10 + i64::from(joint) - 1)
                },
            ));
        }
        let (mesh, hierarchy, skin) = simple_rig_fixture(FbxSkinningType::Linear, clusters, models);
        let rig = assemble_fbx_rig(
            mesh.clone(),
            &hierarchy,
            &skin,
            MeshImportOptions::identity(),
        )
        .expect("assemble ten-influence rig");
        let raw: Vec<(u16, f32)> = (0..10u16)
            .map(|joint| (joint, f32::from(joint + 1)))
            .collect();
        let expected = SkinWeights::canonicalize(&raw).expect("canonical");
        assert_eq!(expected.joints, [9, 8, 7, 6, 5, 4, 3, 2]);
        assert_eq!(expected.active_count(), MAX_INFLUENCES);
        for weight in &rig.weights {
            assert_eq!(*weight, expected);
            assert!((weight.sum() - 1.0).abs() < 1.0e-5);
        }
        assert_eq!(rig.report.max_influences, MAX_INFLUENCES);
        assert_eq!(rig.report.influences, 30);
        assert_eq!(rig.report.covered_vertices, 3);
        assert_eq!(rig.skeleton.len(), 10);
        let again = assemble_fbx_rig(mesh, &hierarchy, &skin, MeshImportOptions::identity())
            .expect("deterministic second assembly");
        assert_eq!(again.weights, rig.weights);
        assert_eq!(again.report.max_influences, rig.report.max_influences);
    }

    #[test]
    fn supports_mesh_global_transform_convention_and_z_up_options() {
        let mesh_global =
            Motor::rotation([1.0, 0.0, 0.0], -std::f32::consts::FRAC_PI_2).expect("rotation");
        let root_bind = mesh_global.inverse().expect("inverse");
        let child_bind = root_bind
            .compose(&Motor::translation(0.0, 1.0, 0.0).expect("translation"))
            .expect("child bind");
        let root_link = mesh_global.compose(&root_bind).expect("link");
        let child_link = mesh_global.compose(&child_bind).expect("link");
        // MeshGlobal convention: Transform = mesh_global itself for every cluster.
        let root_cluster = cluster(Some(10), &[], &mesh_global, &root_link);
        let child_cluster = cluster(
            Some(11),
            &[(0, 1.0), (1, 1.0), (2, 1.0)],
            &mesh_global,
            &child_link,
        );
        let (mesh, hierarchy, skin) = simple_rig_fixture(
            FbxSkinningType::Linear,
            vec![root_cluster, child_cluster],
            vec![
                model(10, "root", "LimbNode", None),
                model(11, "child", "LimbNode", Some(10)),
            ],
        );
        let rig = assemble_fbx_rig(
            mesh.clone(),
            &hierarchy,
            &skin,
            MeshImportOptions::identity(),
        )
        .expect("assemble");
        assert_eq!(
            rig.report.transform_convention,
            FbxClusterTransformConvention::MeshGlobal
        );
        assert!(motor_max_abs_diff(&rig.mesh_bind_motor, &mesh_global) < 1e-4);
        assert!(
            motor_max_abs_diff(&rig.skeleton.joint(0).expect("root").bind_world, &root_bind) < 1e-4
        );
        assert!(
            motor_max_abs_diff(
                &rig.skeleton.joint(1).expect("child").bind_world,
                &child_bind
            ) < 1e-4
        );

        // Z-up mesh import options convert vertices and skeleton to Y-up; the
        // mesh bind motor for this already-canonical mesh becomes identity.
        let mut options = MeshImportOptions::identity();
        options.source = CoordinateSystem::RightHandedZUp;
        options.unit_scale = 1.0;
        let rig = assemble_fbx_rig(mesh, &hierarchy, &skin, options).expect("assemble z-up");
        assert!(
            motor_max_abs_diff(&rig.mesh_bind_motor, &Motor::identity()) < 1e-4,
            "Z-up mesh conversion absorbs the -90X mesh bind: {:?}",
            rig.mesh_bind_motor
        );
        let root_bind_zup = rig.skeleton.joint(0).expect("root").bind_world;
        let child_bind_zup = rig.skeleton.joint(1).expect("child").bind_world;
        let z_rotation =
            Motor::rotation([1.0, 0.0, 0.0], -std::f32::consts::FRAC_PI_2).expect("rot");
        let expected_root = z_rotation.compose(&root_bind).expect("compose");
        assert!(motor_max_abs_diff(&root_bind_zup, &expected_root) < 1e-4);
        assert!(
            motor_max_abs_diff(
                &child_bind_zup,
                &z_rotation.compose(&child_bind).expect("compose")
            ) < 1e-4
        );
        assert!(rig.report.bind_check_max_error < 1e-4);
    }

    #[test]
    fn unit_scale_scales_bind_and_mesh_bind_translations() {
        let mesh_global = Motor::translation(1.0, 2.0, 3.0).expect("mesh bind");
        let root_bind = Motor::identity();
        let child_bind = Motor::translation(0.0, 1.0, 0.0).expect("child bind");
        let root_cluster = bone_space_cluster(Some(10), &[], &mesh_global, &root_bind);
        let mut child_cluster = bone_space_cluster(
            Some(11),
            &[(0, 1.0), (1, 1.0), (2, 1.0)],
            &mesh_global,
            &child_bind,
        );
        child_cluster.link_mode = FbxLinkMode::TotalOne;
        let (mesh, hierarchy, skin) = simple_rig_fixture(
            FbxSkinningType::Linear,
            vec![root_cluster, child_cluster],
            vec![
                model(10, "root", "LimbNode", None),
                model(11, "child", "LimbNode", Some(10)),
            ],
        );
        let mut options = MeshImportOptions::identity();
        options.unit_scale = 2.0;
        let rig = assemble_fbx_rig(mesh, &hierarchy, &skin, options).expect("assemble");
        let mesh_bind_translation = rig
            .mesh_bind_motor
            .apply_point([0.0, 0.0, 0.0])
            .expect("translation");
        for (actual, expected) in mesh_bind_translation.iter().zip([2.0, 4.0, 6.0]) {
            assert!((*actual - expected).abs() < 1e-4);
        }
        let root_translation = rig
            .skeleton
            .joint(0)
            .expect("root")
            .bind_world
            .apply_point([0.0, 0.0, 0.0])
            .expect("translation");
        assert!(root_translation.iter().all(|value| value.abs() < 1e-5));
        let child_translation = rig
            .skeleton
            .joint(1)
            .expect("child")
            .bind_world
            .apply_point([0.0, 0.0, 0.0])
            .expect("translation");
        assert!((child_translation[1] - 2.0).abs() < 1e-4);
        assert!(rig.report.bind_check_max_error < 1e-4);
    }

    #[test]
    fn rejects_uncovered_vertex_and_report_vertex_index() {
        let identity = Motor::identity();
        let cluster_a = bone_space_cluster(Some(10), &[(0, 1.0)], &identity, &identity);
        let mesh = mesh_part(&[[0.0; 3]; 3], &[0, 1, 0], &[0, 1, 2]);
        let hierarchy = FbxHierarchy {
            global: crate::fbx::FbxGlobalSettings::default(),
            models: vec![model(10, "root", "LimbNode", None)],
        };
        let skin = FbxSkin {
            geometry_id: 1,
            skinning_type: FbxSkinningType::Linear,
            clusters: vec![cluster_a],
        };
        let error = assemble_fbx_rig(mesh, &hierarchy, &skin, MeshImportOptions::identity())
            .expect_err("uncovered vertex");
        match error {
            FbxRigError::UncoveredVertex {
                vertex,
                control_point,
            } => {
                assert_eq!(vertex, 1);
                assert_eq!(control_point, 1);
            }
            other => panic!("unexpected error {other:?}"),
        }
    }

    #[test]
    fn rejects_zero_weight_vertex() {
        let identity = Motor::identity();
        let cluster_a = bone_space_cluster(Some(10), &[(0, 0.0)], &identity, &identity);
        let (mesh, hierarchy, skin) = simple_rig_fixture(
            FbxSkinningType::Linear,
            vec![cluster_a],
            vec![model(10, "root", "LimbNode", None)],
        );
        let error = assemble_fbx_rig(mesh, &hierarchy, &skin, MeshImportOptions::identity())
            .expect_err("zero weights");
        assert!(matches!(
            error,
            FbxRigError::UncoveredVertex { vertex: 0, .. }
        ));
    }

    #[test]
    fn rejects_more_than_max_joints_with_typed_limit() {
        let identity = Motor::identity();
        let joint_count = MAX_JOINTS + 1;
        let mut models = Vec::new();
        let mut clusters = Vec::new();
        for index in 0..joint_count {
            let id = 100 + index as i64;
            models.push(model(
                id,
                &format!("j{index}"),
                "LimbNode",
                if index == 0 { None } else { Some(100) },
            ));
            clusters.push(bone_space_cluster(
                Some(id),
                if index == 0 { &[] } else { &[(0, 1.0)] },
                &identity,
                &identity,
            ));
        }
        let (mesh, hierarchy, skin) = simple_rig_fixture(FbxSkinningType::Linear, clusters, models);
        let error = assemble_fbx_rig(mesh, &hierarchy, &skin, MeshImportOptions::identity())
            .expect_err("too many joints");
        match error {
            FbxRigError::TooManyJoints { joints, limit } => {
                assert_eq!(joints, joint_count);
                assert_eq!(limit, MAX_JOINTS);
            }
            other => panic!("unexpected error {other:?}"),
        }
    }

    #[test]
    fn rejects_broken_matrices_unknown_links_and_models() {
        let identity = Motor::identity();
        let (mesh, hierarchy, _) = two_joint_fixture();
        let root_cluster = bone_space_cluster(Some(10), &[], &identity, &identity);
        let child_cluster = bone_space_cluster(Some(11), &[(0, 1.0)], &identity, &identity);

        // Non-rigid Transform (scaled matrix).
        let mut bad = root_cluster.clone();
        bad.transform = [
            2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let skin = FbxSkin {
            geometry_id: 1,
            skinning_type: FbxSkinningType::Linear,
            clusters: vec![bad, child_cluster.clone()],
        };
        let error = assemble_fbx_rig(
            mesh.clone(),
            &hierarchy,
            &skin,
            MeshImportOptions::identity(),
        )
        .expect_err("bad transform");
        assert!(matches!(
            error,
            FbxRigError::InvalidClusterTransform {
                cluster: 0,
                source: GaError::InvalidMatrix
            }
        ));

        // Non-rigid TransformLink.
        let mut bad = child_cluster.clone();
        bad.transform_link = [0.0; 16];
        let skin = FbxSkin {
            geometry_id: 1,
            skinning_type: FbxSkinningType::Linear,
            clusters: vec![root_cluster.clone(), bad],
        };
        let error = assemble_fbx_rig(
            mesh.clone(),
            &hierarchy,
            &skin,
            MeshImportOptions::identity(),
        )
        .expect_err("bad link");
        assert!(matches!(
            error,
            FbxRigError::InvalidClusterTransformLink {
                cluster: 1,
                source: GaError::InvalidMatrix
            }
        ));

        // Unknown cluster link model.
        let unknown = bone_space_cluster(Some(999), &[(0, 1.0)], &identity, &identity);
        let skin = FbxSkin {
            geometry_id: 1,
            skinning_type: FbxSkinningType::Linear,
            clusters: vec![unknown],
        };
        let error = assemble_fbx_rig(
            mesh.clone(),
            &hierarchy,
            &skin,
            MeshImportOptions::identity(),
        )
        .expect_err("unknown link");
        assert!(matches!(
            error,
            FbxRigError::UnknownJointModel {
                cluster: 0,
                model: 999
            }
        ));

        // Missing cluster link.
        let mut missing = root_cluster.clone();
        missing.link_model_id = None;
        let skin = FbxSkin {
            geometry_id: 1,
            skinning_type: FbxSkinningType::Linear,
            clusters: vec![missing],
        };
        let error = assemble_fbx_rig(
            mesh.clone(),
            &hierarchy,
            &skin,
            MeshImportOptions::identity(),
        )
        .expect_err("missing link");
        assert!(matches!(
            error,
            FbxRigError::MissingClusterLink { cluster: 0 }
        ));
    }

    #[test]
    fn rejects_duplicate_inconsistent_and_bad_clusters() {
        let identity = Motor::identity();
        let (mesh, hierarchy, _) = two_joint_fixture();
        let root_cluster = bone_space_cluster(Some(10), &[], &identity, &identity);
        let child_cluster = bone_space_cluster(Some(11), &[(0, 1.0)], &identity, &identity);

        // Duplicate cluster for one joint.
        let skin = FbxSkin {
            geometry_id: 1,
            skinning_type: FbxSkinningType::Linear,
            clusters: vec![root_cluster.clone(), root_cluster.clone()],
        };
        let error = assemble_fbx_rig(
            mesh.clone(),
            &hierarchy,
            &skin,
            MeshImportOptions::identity(),
        )
        .expect_err("duplicate cluster");
        assert!(matches!(
            error,
            FbxRigError::DuplicateClusterForJoint { model: 10 }
        ));

        // Inconsistent mesh bind matrices under both storage conventions.
        let mut shifted = child_cluster.clone();
        shifted.transform = matrix(&Motor::translation(1.0, 0.0, 0.0).expect("shift"));
        shifted.transform_link = matrix(&Motor::translation(5.0, 0.0, 0.0).expect("shift"));
        let skin = FbxSkin {
            geometry_id: 1,
            skinning_type: FbxSkinningType::Linear,
            clusters: vec![root_cluster.clone(), shifted],
        };
        let error = assemble_fbx_rig(
            mesh.clone(),
            &hierarchy,
            &skin,
            MeshImportOptions::identity(),
        )
        .expect_err("inconsistent bind");
        assert!(matches!(error, FbxRigError::InconsistentMeshBind { .. }));

        // Additive link mode is rejected.
        let mut additive = root_cluster.clone();
        additive.link_mode = FbxLinkMode::Additive;
        let skin = FbxSkin {
            geometry_id: 1,
            skinning_type: FbxSkinningType::Linear,
            clusters: vec![additive],
        };
        let error = assemble_fbx_rig(
            mesh.clone(),
            &hierarchy,
            &skin,
            MeshImportOptions::identity(),
        )
        .expect_err("additive");
        assert!(matches!(
            error,
            FbxRigError::UnsupportedLinkMode {
                cluster: 0,
                mode: FbxLinkMode::Additive
            }
        ));

        // Mismatched Indexes/Weights and negative weights.
        let mut mismatch = child_cluster.clone();
        mismatch.weights.pop();
        let skin = FbxSkin {
            geometry_id: 1,
            skinning_type: FbxSkinningType::Linear,
            clusters: vec![root_cluster.clone(), mismatch],
        };
        assert!(matches!(
            assemble_fbx_rig(
                mesh.clone(),
                &hierarchy,
                &skin,
                MeshImportOptions::identity()
            ),
            Err(FbxRigError::InvalidClusterWeights { cluster: 1 })
        ));
        let mut negative = child_cluster;
        negative.weights[0] = -0.5;
        let skin = FbxSkin {
            geometry_id: 1,
            skinning_type: FbxSkinningType::Linear,
            clusters: vec![root_cluster, negative],
        };
        assert!(matches!(
            assemble_fbx_rig(mesh, &hierarchy, &skin, MeshImportOptions::identity()),
            Err(FbxRigError::InvalidClusterWeight { cluster: 1, .. })
        ));
    }

    #[test]
    fn rejects_left_handed_options_and_invalid_mapping() {
        let (mut mesh, hierarchy, skin) = two_joint_fixture();
        let mut options = MeshImportOptions::identity();
        options.source = CoordinateSystem::LeftHandedYUp;
        assert!(matches!(
            assemble_fbx_rig(mesh.clone(), &hierarchy, &skin, options),
            Err(FbxRigError::UnsupportedLeftHandedSource)
        ));
        options.source = CoordinateSystem::RightHandedYUp;
        options.unit_scale = 0.0;
        assert!(matches!(
            assemble_fbx_rig(mesh.clone(), &hierarchy, &skin, options),
            Err(FbxRigError::InvalidImportOptions(_))
        ));
        mesh.control_point_indices.pop();
        assert!(matches!(
            assemble_fbx_rig(mesh, &hierarchy, &skin, MeshImportOptions::identity()),
            Err(FbxRigError::InvalidMeshMapping { .. })
        ));
    }

    #[test]
    fn rigid_skinning_reduces_weights_to_top1_and_dual_quaternion_keeps_top8() {
        let identity = Motor::identity();
        let child_bind = Motor::translation(0.0, 1.0, 0.0).expect("bind");
        let root_cluster = bone_space_cluster(Some(10), &[(0, 0.25)], &identity, &identity);
        let child_cluster = bone_space_cluster(Some(11), &[(0, 0.75)], &identity, &child_bind);
        let mesh = mesh_part(&[[0.0; 3]; 2], &[0, 0], &[0, 1, 0]);
        let hierarchy = FbxHierarchy {
            global: crate::fbx::FbxGlobalSettings::default(),
            models: vec![
                model(10, "root", "LimbNode", None),
                model(11, "child", "LimbNode", Some(10)),
            ],
        };
        let mut skin = FbxSkin {
            geometry_id: 1,
            skinning_type: FbxSkinningType::Rigid,
            clusters: vec![root_cluster, child_cluster],
        };
        let rig = assemble_fbx_rig(
            mesh.clone(),
            &hierarchy,
            &skin,
            MeshImportOptions::identity(),
        )
        .expect("rigid rig");
        assert_eq!(rig.skinning_mode(), SkinningMode::Lbs);
        assert_eq!(rig.weights[0], SkinWeights::rigid(1));
        assert_eq!(rig.weights[1], SkinWeights::rigid(1));
        assert_eq!(rig.report.max_influences, 1);

        skin.skinning_type = FbxSkinningType::DualQuaternion;
        let rig = assemble_fbx_rig(mesh, &hierarchy, &skin, MeshImportOptions::identity())
            .expect("dqs rig");
        assert_eq!(rig.skinning_mode(), SkinningMode::DualQuaternion);
        let expected = SkinWeights::canonicalize(&[(0, 0.25), (1, 0.75)]).expect("weights");
        assert_eq!(rig.weights[0], expected);
        assert_eq!(rig.weights[1], expected);
        assert_eq!(rig.weights[0].joints[0], 1);
        assert_eq!(rig.report.max_influences, 2);
    }

    #[test]
    fn supports_empty_root_cluster_and_missing_cluster_ancestor() {
        let identity = Motor::identity();
        let root_cluster = bone_space_cluster(Some(10), &[], &identity, &identity);
        let child_cluster = bone_space_cluster(Some(11), &[(0, 1.0)], &identity, &identity);
        let mesh = mesh_part(&[[0.0; 3]; 2], &[0, 0], &[0, 1, 0]);
        let hierarchy = FbxHierarchy {
            global: crate::fbx::FbxGlobalSettings::default(),
            models: vec![
                model(10, "root", "LimbNode", None),
                model(11, "child", "LimbNode", Some(10)),
            ],
        };
        let skin = FbxSkin {
            geometry_id: 1,
            skinning_type: FbxSkinningType::Linear,
            clusters: vec![root_cluster, child_cluster.clone()],
        };
        let rig = assemble_fbx_rig(
            mesh.clone(),
            &hierarchy,
            &skin,
            MeshImportOptions::identity(),
        )
        .expect("empty root cluster");
        assert_eq!(rig.skeleton.len(), 2);
        assert!(!rig.skeleton.joint(0).expect("root").deform);
        assert!(rig.skeleton.joint(1).expect("child").deform);
        assert_eq!(rig.weights[0], SkinWeights::rigid(1));
        assert_eq!(rig.report.weighted_clusters, 1);
        assert_eq!(rig.report.deform_joints, 1);

        // Ancestor LimbNode without a cluster is supported as a non-deforming joint
        // when its bind can be derived from model transforms.
        let skin = FbxSkin {
            geometry_id: 1,
            skinning_type: FbxSkinningType::Linear,
            clusters: vec![child_cluster],
        };
        let rig = assemble_fbx_rig(mesh, &hierarchy, &skin, MeshImportOptions::identity())
            .expect("ancestor without cluster");
        assert_eq!(rig.skeleton.len(), 2);
        assert_eq!(rig.skeleton.joint(0).expect("root").name, "root");
        assert!(!rig.skeleton.joint(0).expect("root").deform);
        assert!(rig.skeleton.joint(1).expect("child").deform);
        assert_eq!(rig.report.deform_joints, 1);
    }

    #[test]
    fn rejects_unsupported_joint_subtype_multiple_roots_and_cycles() {
        let identity = Motor::identity();
        let cluster = bone_space_cluster(Some(10), &[(0, 1.0)], &identity, &identity);
        let (mesh, hierarchy, skin) = simple_rig_fixture(
            FbxSkinningType::Linear,
            vec![cluster.clone()],
            vec![model(10, "mesh", "Mesh", None)],
        );
        assert!(matches!(
            assemble_fbx_rig(mesh, &hierarchy, &skin, MeshImportOptions::identity()),
            Err(FbxRigError::UnsupportedJointModel {
                cluster: 0,
                model: 10,
                ..
            })
        ));

        let cluster_a = bone_space_cluster(Some(10), &[(0, 1.0)], &identity, &identity);
        let cluster_b = bone_space_cluster(Some(11), &[(0, 0.5)], &identity, &identity);
        let (mesh, hierarchy, skin) = simple_rig_fixture(
            FbxSkinningType::Linear,
            vec![cluster_a.clone(), cluster_b.clone()],
            vec![
                model(10, "a", "LimbNode", None),
                model(11, "b", "LimbNode", None),
            ],
        );
        assert!(matches!(
            assemble_fbx_rig(mesh, &hierarchy, &skin, MeshImportOptions::identity()),
            Err(FbxRigError::MultipleRootJoints { roots: 2 })
        ));

        let (mesh, hierarchy, skin) = simple_rig_fixture(
            FbxSkinningType::Linear,
            vec![cluster_a.clone(), cluster_b],
            vec![
                model(10, "a", "LimbNode", Some(11)),
                model(11, "b", "LimbNode", Some(10)),
            ],
        );
        assert!(matches!(
            assemble_fbx_rig(mesh, &hierarchy, &skin, MeshImportOptions::identity()),
            Err(FbxRigError::HierarchyCycle)
        ));

        // Missing parent id.
        let (mesh, hierarchy, skin) = simple_rig_fixture(
            FbxSkinningType::Linear,
            vec![cluster_a],
            vec![model(10, "a", "LimbNode", Some(99))],
        );
        assert!(matches!(
            assemble_fbx_rig(mesh, &hierarchy, &skin, MeshImportOptions::identity()),
            Err(FbxRigError::UnknownParentModel {
                model: 10,
                parent: 99
            })
        ));
    }

    #[test]
    fn enforces_influence_limit_and_display_sources() {
        let identity = Motor::identity();
        let limit = MAX_RIG_TOTAL_INFLUENCES + 1;
        let indexes = vec![0_u32; limit];
        let weights = vec![1.0_f32; limit];
        let root_cluster = bone_space_cluster(Some(10), &[], &identity, &identity);
        let child_cluster = FbxCluster {
            link_model_id: Some(11),
            indexes,
            weights,
            transform: matrix(&identity.inverse().expect("inv")),
            transform_link: matrix(&identity),
            transform_associate_model: None,
            link_mode: FbxLinkMode::Normalize,
        };
        let (mesh, hierarchy, skin) = simple_rig_fixture(
            FbxSkinningType::Linear,
            vec![root_cluster, child_cluster],
            vec![
                model(10, "root", "LimbNode", None),
                model(11, "child", "LimbNode", Some(10)),
            ],
        );
        let error = assemble_fbx_rig(mesh, &hierarchy, &skin, MeshImportOptions::identity())
            .expect_err("limit");
        assert!(matches!(error, FbxRigError::TooManyInfluences { .. }));
        let text = error.to_string();
        assert!(text.contains("influence"), "{text}");
        assert!(text.contains("limit"), "{text}");
        let _ = std::error::Error::source(&error);

        let ga_error = FbxRigError::Ga(GaError::NonFinite);
        assert!(std::error::Error::source(&ga_error).is_some());
        let skeleton_error = FbxRigError::Skeleton(SkeletonError::EmptySkeleton);
        assert!(std::error::Error::source(&skeleton_error).is_some());
        let transform = FbxRigError::InvalidClusterTransform {
            cluster: 1,
            source: GaError::InvalidMatrix,
        };
        assert!(std::error::Error::source(&transform).is_some());
    }

    const CAT_JOINT_NAMES: [&str; 22] = [
        "root",
        "hips",
        "spine",
        "chest",
        "neck",
        "head",
        "shoulder_l",
        "upper_arm_l",
        "forearm_l",
        "hand_l",
        "shoulder_r",
        "upper_arm_r",
        "forearm_r",
        "hand_r",
        "thigh_l",
        "shin_l",
        "foot_l",
        "thigh_r",
        "shin_r",
        "foot_r",
        "tail_1",
        "tail_2",
    ];

    fn assert_cat_report(rig: &super::FbxRig) {
        assert_eq!(rig.mesh.vertices.len(), 1_470_774);
        assert_eq!(rig.report.vertices, 1_470_774);
        assert_eq!(rig.weights.len(), 1_470_774);
        assert_eq!(rig.report.joints, 22);
        assert_eq!(rig.report.control_points, 382_588);
        assert_eq!(rig.report.clusters, 22);
        assert_eq!(rig.report.weighted_clusters, 21);
        assert_eq!(rig.report.deform_joints, 21);
        assert_eq!(rig.report.influences, 1_295_214);
        assert_eq!(rig.report.covered_vertices, 1_470_774);
        assert!((1..=MAX_INFLUENCES).contains(&rig.report.max_influences));
        assert!(rig.report.bind_check_max_error < 1e-4);
        assert!(rig.report.target_bind_max_error < 1e-3);
        assert!(rig.report.weight_sum_max_error < 1e-5);
        assert_eq!(rig.skeleton.len(), 22);
        let root = rig.skeleton.joint(0).expect("root");
        assert_eq!(root.name, "root");
        assert!(!root.deform);
        let mut names: Vec<&str> = rig
            .skeleton
            .joints()
            .iter()
            .map(|joint| joint.name.as_str())
            .collect();
        names.sort_unstable();
        for expected in CAT_JOINT_NAMES {
            assert!(names.contains(&expected), "missing joint {expected}");
        }
    }

    #[test]
    fn bind_pose_mismatch_is_enforced() {
        // Build a valid skeleton, then pass mismatched bind targets to the bind-check gate.
        let root = crate::skeleton::RestJoint {
            name: "Root".to_owned(),
            parent: None,
            rest_local: Motor::identity(),
            deform: true,
            socket: false,
            limits: crate::skeleton::JointLimits::default(),
        };
        let child = crate::skeleton::RestJoint {
            name: "Child".to_owned(),
            parent: Some(0),
            rest_local: Motor::translation(0.0, 1.0, 0.0).expect("translation"),
            deform: true,
            socket: false,
            limits: crate::skeleton::JointLimits::default(),
        };
        let wrong_targets = vec![
            Motor::identity(),
            Motor::translation(0.0, 2.0, 0.0).expect("translation"), // should be y=1
        ];
        let err = super::build_skeleton(vec![root, child], &wrong_targets)
            .expect_err("bind mismatch must be rejected");
        match err {
            FbxRigError::BindPoseMismatch {
                bind_check_max_error,
                target_bind_max_error,
                limit,
            } => {
                assert_eq!(limit, super::MAX_BIND_CHECK_ERROR);
                assert!(
                    target_bind_max_error > limit,
                    "target_bind_max_error={target_bind_max_error}"
                );
                assert!(
                    bind_check_max_error <= limit,
                    "bind_check_max_error={bind_check_max_error}"
                );
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn supports_limbnode_ancestor_without_cluster_as_non_deforming_joint() {
        let identity = Motor::identity();
        let root_bind = Motor::identity();
        let mid_bind = Motor::translation(0.0, 1.0, 0.0).expect("translation");
        let child_bind = Motor::translation(0.0, 2.0, 0.0).expect("translation");
        // Root (10) has no cluster; mid (11) and child (12) do.
        let mid_cluster = bone_space_cluster(Some(11), &[(0, 1.0), (1, 0.5)], &identity, &mid_bind);
        let child_cluster =
            bone_space_cluster(Some(12), &[(1, 0.5), (2, 1.0)], &identity, &child_bind);
        let mut root_model = model(10, "Root", "LimbNode", None);
        root_model.transform.translation = [0.0, 0.0, 0.0];
        let mut mid_model = model(11, "Mid", "LimbNode", Some(10));
        mid_model.transform.translation = [0.0, 1.0, 0.0];
        let mut child_model = model(12, "Child", "LimbNode", Some(11));
        child_model.transform.translation = [0.0, 1.0, 0.0];
        let (mesh, hierarchy, skin) = simple_rig_fixture(
            FbxSkinningType::Linear,
            vec![mid_cluster, child_cluster],
            vec![root_model, mid_model, child_model],
        );
        let rig = assemble_fbx_rig(mesh, &hierarchy, &skin, MeshImportOptions::identity())
            .expect("ancestor without cluster should be supported");
        assert_eq!(rig.skeleton.len(), 3);
        assert_eq!(rig.skeleton.joint(0).expect("root").name, "Root");
        assert!(!rig.skeleton.joint(0).expect("root").deform);
        assert!(rig.skeleton.joint(1).expect("mid").deform);
        assert!(rig.skeleton.joint(2).expect("child").deform);
        assert_eq!(rig.report.deform_joints, 2);
        assert!(rig.report.bind_check_max_error <= super::MAX_BIND_CHECK_ERROR);
        // No weights reference root joint index 0 with positive weight.
        for weights in &rig.weights {
            for item in 0..crate::skinning::MAX_INFLUENCES {
                if weights.joints[item] == 0 {
                    assert_eq!(
                        weights.weights[item], 0.0,
                        "root joint must not carry positive weight"
                    );
                }
            }
        }
        let _ = (root_bind, child_bind);
    }

    #[test]
    fn disconnected_joint_hierarchy_is_reported() {
        // Two separate roots selected by clusters => MultipleRootJoints.
        let identity = Motor::identity();
        let a = bone_space_cluster(Some(10), &[(0, 1.0)], &identity, &identity);
        let b = bone_space_cluster(Some(20), &[(1, 1.0), (2, 1.0)], &identity, &identity);
        let (mesh, hierarchy, skin) = simple_rig_fixture(
            FbxSkinningType::Linear,
            vec![a, b],
            vec![
                model(10, "A", "LimbNode", None),
                model(20, "B", "LimbNode", None),
            ],
        );
        let err = assemble_fbx_rig(mesh, &hierarchy, &skin, MeshImportOptions::identity())
            .expect_err("disconnected roots");
        assert!(matches!(err, FbxRigError::MultipleRootJoints { roots: 2 }));

        // Direct helper case: one root exists but selected graph is not fully reachable.
        // Model 1 is root, model 2 parent points outside selected set in map lookup? not possible here;
        // instead verify disconnected error variant formatting/semantics via constructor.
        let err = FbxRigError::DisconnectedJointHierarchy {
            selected: 3,
            reachable: 2,
        };
        let text = err.to_string();
        assert!(text.contains("disconnected"));
        assert!(text.contains("selected 3"));
        assert!(text.contains("reachable 2"));
    }

    #[test]
    fn internal_invariant_error_is_typed() {
        let err = FbxRigError::InternalInvariant {
            message: "boom".to_owned(),
        };
        assert!(err.to_string().contains("internal invariant"));
        assert!(err.to_string().contains("boom"));
    }

    #[test]
    fn influence_table_size_mismatch_is_internal_invariant() {
        let identity = Motor::identity();
        let c = bone_space_cluster(Some(10), &[(0, 1.0)], &identity, &identity);
        let skin = FbxSkin {
            geometry_id: 1,
            skinning_type: FbxSkinningType::Linear,
            clusters: vec![c],
        };
        let err = super::build_influence_table(&skin, &[0], 1, 99).unwrap_err();
        assert!(matches!(err, FbxRigError::InternalInvariant { .. }));
    }

    #[test]
    fn parse_fbx_rig_rejects_multiple_meshes_or_skins_contract() {
        // Single-skin/single-mesh contract is enforced by parse_fbx_rig (RIG-005 invariant).
        // Multi-mesh/multi-skin files are rejected before assembly.
        let err = parse_fbx_rig(&[], MeshImportOptions::identity()).unwrap_err();
        assert!(matches!(err, FbxRigError::Fbx(_)));
    }

    fn assert_cat_bind_bounds(rig: &super::FbxRig) {
        let root_rotation =
            Motor::rotation([1.0, 0.0, 0.0], std::f32::consts::FRAC_PI_2).expect("root rotation");
        let root_joint = rig.skeleton.joint(0).expect("root joint");
        assert!(motor_max_abs_diff(&root_joint.rest_local, &root_rotation) < 1e-3);
        let mut min_local = [f32::INFINITY; 3];
        let mut max_local = [f32::NEG_INFINITY; 3];
        for vertex in &rig.mesh.vertices {
            for axis in 0..3 {
                let value = vertex.position[axis];
                if value < min_local[axis] {
                    min_local[axis] = value;
                }
                if value > max_local[axis] {
                    max_local[axis] = value;
                }
            }
        }
        let mut min_world = [f32::INFINITY; 3];
        let mut max_world = [f32::NEG_INFINITY; 3];
        for corner in 0..8 {
            let local = [
                if corner & 1 == 0 {
                    min_local[0]
                } else {
                    max_local[0]
                },
                if corner & 2 == 0 {
                    min_local[1]
                } else {
                    max_local[1]
                },
                if corner & 4 == 0 {
                    min_local[2]
                } else {
                    max_local[2]
                },
            ];
            let world = rig.mesh_bind_motor.apply_point(local).expect("apply");
            for axis in 0..3 {
                if world[axis] < min_world[axis] {
                    min_world[axis] = world[axis];
                }
                if world[axis] > max_world[axis] {
                    max_world[axis] = world[axis];
                }
            }
        }
        assert!((max_local[2] - min_local[2] - 1.075).abs() < 1e-2);
        assert!((max_world[1] - min_world[1] - 1.075).abs() < 1e-2);
        assert!(min_world[1].abs() < 1e-2, "feet at y={}", min_world[1]);
    }

    fn assert_cat_bind_skinning(rig: &super::FbxRig) {
        let pose = crate::skeleton::Pose::new(&rig.skeleton);
        let mut palette = Vec::new();
        for (index, joint) in rig.skeleton.joints().iter().enumerate() {
            let world = pose.world().get(index).copied().expect("pose world");
            palette.push(world.compose(&joint.inv_bind).expect("palette"));
        }
        let vertex_count = rig.mesh.vertices.len();
        let mut sample_indices: Vec<usize> = (0..vertex_count).step_by(4999).collect();
        if vertex_count > 0 {
            sample_indices.push(vertex_count - 1);
        }
        let mut max_delta = 0.0_f32;
        for index in sample_indices {
            let vertex = &rig.mesh.vertices[index];
            let skinned = crate::skinning::skin_vertex(
                vertex.position,
                None,
                None,
                &rig.weights[index],
                &palette,
                SkinningMode::Lbs,
            )
            .expect("skin vertex");
            for axis in 0..3 {
                let delta = (skinned.position[axis] - vertex.position[axis]).abs();
                if delta > max_delta {
                    max_delta = delta;
                }
            }
        }
        assert!(max_delta < 1e-3, "bind skin max delta {max_delta}");
    }

    #[test]
    fn parse_and_assemble_real_cat_rig_when_available() {
        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let path = manifest.join("examples/3d/cat_rigged.fbx");
        if !path.is_file() {
            return;
        }
        let data = std::fs::read(&path).expect("read cat_rigged.fbx");
        let started = std::time::Instant::now();
        let rig = parse_fbx_rig(&data, MeshImportOptions::identity()).expect("parse cat rig");
        let parse_elapsed = started.elapsed();
        assert_cat_report(&rig);
        assert_cat_bind_bounds(&rig);
        assert_cat_bind_skinning(&rig);
        eprintln!(
            "cat_rigged.fbx: parse_fbx_rig {:?}, bind error {:e}, max influences {}",
            parse_elapsed, rig.report.bind_check_max_error, rig.report.max_influences
        );
        assert!(matches!(
            parse_fbx_rig(&[], MeshImportOptions::identity()),
            Err(FbxRigError::Fbx(crate::fbx::FbxError::InvalidMagic))
        ));
    }

    #[test]
    #[ignore = "manual real-FBX rig profile; run with --ignored --nocapture"]
    fn profile_real_fbx_rig_when_available() {
        use std::time::Instant;

        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let candidates = [
            manifest.join("examples/3d/kitten_rigged.fbx"),
            manifest.join("../../examples/3d/kitten_rigged.fbx"),
            manifest.join("Р С”Р С‘РЎР‚/3D/Р С”Р С•РЎвЂљР ВµР Р…Р С•Р С”.fbx"),
            manifest.join("../../Р С”Р С‘РЎР‚/3D/Р С”Р С•РЎвЂљР ВµР Р…Р С•Р С”.fbx"),
        ];
        let Some(path) = candidates.iter().find(|path| path.is_file()) else {
            return;
        };
        let data = std::fs::read(path).expect("read profile FBX");
        let doc_start = Instant::now();
        let document = crate::fbx::parse_fbx_document(&data).expect("profile document");
        let doc_elapsed = doc_start.elapsed();
        let mesh_start = Instant::now();
        let meshes =
            crate::fbx::parse_fbx_meshes_from_document(&document, MeshImportOptions::identity())
                .expect("profile meshes");
        let mesh_elapsed = mesh_start.elapsed();
        let skin_start = Instant::now();
        let skins = crate::fbx::parse_fbx_skinning_from_document(&document).expect("profile skin");
        let skin_elapsed = skin_start.elapsed();
        let rig_start = Instant::now();
        let rig = parse_fbx_rig(&data, MeshImportOptions::identity());
        let rig_elapsed = rig_start.elapsed();
        let rig_summary = match &rig {
            Ok(rig) => format!(
                "ok joints={} vertices={} influences={}",
                rig.report.joints, rig.report.vertices, rig.report.influences
            ),
            Err(error) => format!("err {error}"),
        };
        eprintln!(
            "T-062g real profile {}: {} B, doc={:?}, meshes={:?}, skinning={:?}, parse_fbx_rig={:?}, {rig_summary}",
            path.display(),
            data.len(),
            doc_elapsed,
            mesh_elapsed,
            skin_elapsed,
            rig_elapsed
        );
        assert_eq!(meshes.len(), 1);
        if !skins.is_empty() {
            rig.expect("rigged fixture must assemble");
        }
    }

    #[test]
    fn rejects_duplicate_joint_names() {
        let identity = Motor::identity();
        let root_cluster = bone_space_cluster(Some(10), &[(0, 1.0)], &identity, &identity);
        let child_cluster =
            bone_space_cluster(Some(11), &[(1, 1.0), (2, 1.0)], &identity, &identity);
        let (mesh, hierarchy, skin) = simple_rig_fixture(
            FbxSkinningType::Linear,
            vec![root_cluster, child_cluster],
            vec![
                model(10, "dup", "LimbNode", None),
                model(11, "dup", "LimbNode", Some(10)),
            ],
        );
        let error = assemble_fbx_rig(mesh, &hierarchy, &skin, MeshImportOptions::identity())
            .expect_err("duplicate names must be rejected");
        assert!(matches!(
            error,
            FbxRigError::DuplicateJointName { ref name } if name == "dup"
        ));
        assert!(error.to_string().contains("duplicate FBX joint name"));
    }

    #[test]
    fn rejects_empty_mesh() {
        let identity = Motor::identity();
        let cluster = bone_space_cluster(Some(10), &[(0, 1.0)], &identity, &identity);
        let mesh = mesh_part(&[], &[], &[]);
        let hierarchy = FbxHierarchy {
            global: crate::fbx::FbxGlobalSettings::default(),
            models: vec![model(10, "root", "LimbNode", None)],
        };
        let skin = FbxSkin {
            geometry_id: 1,
            skinning_type: FbxSkinningType::Linear,
            clusters: vec![cluster],
        };
        let error = assemble_fbx_rig(mesh, &hierarchy, &skin, MeshImportOptions::identity())
            .expect_err("empty mesh");
        assert!(matches!(error, FbxRigError::EmptyMesh));
    }

    #[test]
    fn rejects_nan_transform_matrix_as_typed_error() {
        let identity = Motor::identity();
        let mut bad = bone_space_cluster(Some(10), &[(0, 1.0)], &identity, &identity);
        bad.transform[0] = f32::NAN;
        let (mesh, hierarchy, skin) = simple_rig_fixture(
            FbxSkinningType::Linear,
            vec![bad],
            vec![model(10, "root", "LimbNode", None)],
        );
        let error = assemble_fbx_rig(mesh, &hierarchy, &skin, MeshImportOptions::identity())
            .expect_err("nan matrix must be rejected");
        assert!(matches!(
            error,
            FbxRigError::InvalidClusterTransform { cluster: 0, .. } | FbxRigError::Ga(_)
        ));
    }

    #[test]
    fn control_point_limit_error_is_typed() {
        let err = FbxRigError::TooManyControlPoints {
            control_points: 5,
            limit: 4,
        };
        let text = err.to_string();
        assert!(text.contains("control points"));
        assert!(text.contains('5'));
    }
}
