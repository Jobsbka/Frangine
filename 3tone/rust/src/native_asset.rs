//! Native asset/project format v1 for the 3Tone authoring pipeline.
//!
//! This module is the additive, native-first persistence layer described by
//! `docs/EDITOR_TOOLING.md` (EDITOR-002). Authoring data is stored directly in
//! engine types and semantics rather than in FBX/OBJ conventions:
//!
//! - geometry is a [`MeshAsset`] (positions, UVs, optional normals, triangle
//!   indices) plus stable IDs, material slots, and submesh ranges;
//! - skeletons use [`Motor`] rest/bind/inverse-bind transforms with exact
//!   coefficient preservation, joint flags, and [`JointLimits`];
//! - skinning stores canonical [`SkinWeights`] referencing a stable skeleton
//!   and mesh ID, with a [`SkinningMode`] for later [`SkinInstance`] creation;
//! - animation stores an [`AnimationClip`] (engine [`Track`]s, [`Interpolation`]
//!   modes, scalar keys, motor keys, event markers) and a [`LoopMode`];
//! - materials are stable IDs with names, optional shader names, finite
//!   numeric parameters, and texture-slot references.
//!
//! # Schema v1 contract
//!
//! Serialization is deterministic: object fields are emitted in a fixed order,
//! metadata/parameter maps use [`std::collections::BTreeMap`] order, and every
//! array preserves its declared order. [`NativeAsset::from_json_str`] is
//! transactional: unknown fields, duplicate object keys, wrong types, future
//! or missing schema versions, non-finite numbers, out-of-range indices,
//! duplicate IDs, broken references, non-unit or degenerate motors,
//! non-canonical skin weights, hierarchy cycles, and configured limits all
//! return a typed [`NativeAssetError`] without returning a partial asset.
//!
//! Deserialization canonicalizes skin weights (merges duplicate joint slots,
//! discards zero/epsilon weights, sorts by descending weight and ascending
//! joint index, keeps the top [`MAX_INFLUENCES`] = 8, and normalizes the sum to
//! one). Skin weight entries accept both the legacy four-slot arrays
//! (`joints`/`weights` of length 4) and the eight-slot arrays (length 8);
//! entries are rejected with a typed [`NativeAssetError::InvalidValue`] when
//! the two arrays disagree or either length is outside `{4, 8}`. Serialization
//! validates the asset first, emits four slots for weights whose second
//! four-influence block is unused (keeping old files readable by old readers),
//! and eight slots when slots 4..8 carry data, so
//! `to_json_str -> from_json_str -> to_json_str` is byte-stable.
//!
//! All numeric fields are finite `f32`/`f64` values. Integer fields must be
//! exact JSON integers within the exact f64 safe range (`2^53 - 1`); version
//! mismatches are reported as [`NativeAssetError::UnsupportedVersion`].
//! The format has no FBX dependency at runtime; the `from_fbx_*` adapters are
//! an optional import bridge that consumes already-parsed FBX data.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::animation::{
    AnimationClip, AnimationError, EventMarker, Interpolation, LoopMode, MotorKey, ScalarKey,
    Track, MAX_KEYS_PER_TRACK, MAX_TRACKS,
};
use crate::assets::{AssetError, MeshAsset, Vertex3};
use crate::fbx::{
    parse_fbx_animation, parse_fbx_hierarchy, FbxAnimInterpolation, FbxAnimation,
    FbxAnimationChannel, FbxAnimationCurve, FbxAnimationProperty, FbxAnimationStack, FbxError,
    FbxHierarchy, FbxRotationOrder,
};
use crate::fbx_rig::{parse_fbx_rig, FbxRig};
use crate::ga::{GaError, Motor};
use crate::json::{self, JsonError, Value as Json};
use crate::mesh_import::MeshImportOptions;
use crate::skeleton::{Joint, JointLimits, SkeletonAsset, SkeletonError, MAX_JOINTS};
use crate::skinning::{
    SkinInstance, SkinWeights, SkinningError, SkinningMode, LEGACY_INFLUENCES, MAX_INFLUENCES,
};

/// Version of the native asset JSON schema produced by this module.
pub const NATIVE_ASSET_VERSION: u32 = 1;

/// Maximum number of mesh vertices in one native asset.
///
/// The bound covers the `cat_rigged.fbx` regression asset (1,470,774
/// vertices) while keeping untrusted JSON memory bounded.
pub const MAX_NATIVE_VERTICES: usize = 1_500_000;
/// Maximum number of mesh indices in one native asset.
pub const MAX_NATIVE_INDICES: usize = 8_000_000;
/// Maximum number of skeleton joints in one native skeleton.
pub const MAX_NATIVE_JOINTS: usize = MAX_JOINTS;
/// Maximum number of animations in one native asset.
pub const MAX_NATIVE_ANIMATIONS: usize = 512;
/// Maximum number of tracks in one native animation.
pub const MAX_NATIVE_TRACKS: usize = MAX_TRACKS;
/// Maximum number of keys in one native animation track.
pub const MAX_NATIVE_KEYS_PER_TRACK: usize = MAX_KEYS_PER_TRACK;
/// Maximum number of event markers in one native animation.
pub const MAX_NATIVE_EVENTS: usize = MAX_KEYS_PER_TRACK;
/// Maximum number of materials in one native asset.
pub const MAX_NATIVE_MATERIALS: usize = 1024;
/// Maximum number of submesh ranges in one native mesh.
pub const MAX_NATIVE_SUBMESHES: usize = 4_096;
/// Maximum number of metadata entries in one native asset.
pub const MAX_NATIVE_METADATA_ENTRIES: usize = 1_024;
/// Maximum number of parameters on one native material.
pub const MAX_NATIVE_MATERIAL_PARAMETERS: usize = 256;
/// Maximum number of texture bindings on one native material.
pub const MAX_NATIVE_MATERIAL_TEXTURES: usize = 64;
/// Maximum length of IDs, names, and identifiers in Unicode scalar values.
pub const MAX_NATIVE_STRING_LEN: usize = 256;
/// Maximum length of metadata values in Unicode scalar values.
pub const MAX_NATIVE_METADATA_VALUE_LEN: usize = 2_048;
/// Maximum number of JSON values accepted in one native asset document.
pub const MAX_NATIVE_JSON_ELEMENTS: usize = 32_000_000;

/// Smallest accepted `meters_per_unit` scale.
pub const MIN_NATIVE_UNIT_SCALE: f64 = 1.0e-9;
/// Largest accepted `meters_per_unit` scale.
pub const MAX_NATIVE_UNIT_SCALE: f64 = 1.0e6;

/// Exact integer range that round-trips through the engine JSON number (`f64`).
const MAX_JSON_SAFE_INTEGER: u64 = (1_u64 << 53) - 1;

/// A signed principal coordinate axis stored in native assets.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum NativeAxis {
    /// Positive X axis.
    PosX,
    /// Negative X axis.
    NegX,
    /// Positive Y axis.
    PosY,
    /// Negative Y axis.
    NegY,
    /// Positive Z axis.
    PosZ,
    /// Negative Z axis.
    NegZ,
}

impl NativeAxis {
    /// Stable schema string (`"+X"`, `"-Z"`, ...).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PosX => "+X",
            Self::NegX => "-X",
            Self::PosY => "+Y",
            Self::NegY => "-Y",
            Self::PosZ => "+Z",
            Self::NegZ => "-Z",
        }
    }

    fn parse_exact(text: &str) -> Option<Self> {
        match text {
            "+X" => Some(Self::PosX),
            "-X" => Some(Self::NegX),
            "+Y" => Some(Self::PosY),
            "-Y" => Some(Self::NegY),
            "+Z" => Some(Self::PosZ),
            "-Z" => Some(Self::NegZ),
            _ => None,
        }
    }

    /// Parse a canonical axis string, rejecting unknown spellings.
    pub fn parse(text: &str) -> Result<Self, NativeAssetError> {
        Self::parse_exact(text).ok_or_else(|| NativeAssetError::InvalidValue {
            path: "axis".into(),
            reason: format!("неизвестная ось {text:?}"),
        })
    }

    fn vector(self) -> [i8; 3] {
        match self {
            Self::PosX => [1, 0, 0],
            Self::NegX => [-1, 0, 0],
            Self::PosY => [0, 1, 0],
            Self::NegY => [0, -1, 0],
            Self::PosZ => [0, 0, 1],
            Self::NegZ => [0, 0, -1],
        }
    }
}

impl fmt::Display for NativeAxis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Right-handed authoring frame metadata.
///
/// `forward` must equal `-(right x up)`. The engine-canonical frame is
/// `right = +X`, `up = +Y`, `forward = -Z`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NativeAxes {
    /// Up axis.
    pub up: NativeAxis,
    /// Right axis.
    pub right: NativeAxis,
    /// Forward axis.
    pub forward: NativeAxis,
}

impl NativeAxes {
    /// Engine-canonical right-handed Y-up frame (`+X` right, `+Y` up, `-Z` forward).
    #[must_use]
    pub const fn engine_canonical() -> Self {
        Self {
            up: NativeAxis::PosY,
            right: NativeAxis::PosX,
            forward: NativeAxis::NegZ,
        }
    }

    /// Validate that the three axes form an orthonormal right-handed frame.
    pub fn validate(&self) -> Result<(), NativeAssetError> {
        let right = self.right.vector();
        let up = self.up.vector();
        let cross = [
            right[1] * up[2] - right[2] * up[1],
            right[2] * up[0] - right[0] * up[2],
            right[0] * up[1] - right[1] * up[0],
        ];
        let expected = [-cross[0], -cross[1], -cross[2]];
        if expected != self.forward.vector() {
            return Err(NativeAssetError::InvalidValue {
                path: "axes".into(),
                reason: "оси должны образовывать ортонормированный правый базис (forward = -(right x up))".into(),
            });
        }
        Ok(())
    }
}

impl Default for NativeAxes {
    fn default() -> Self {
        Self::engine_canonical()
    }
}

/// Authoring scale metadata.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NativeUnits {
    /// Metres represented by one authoring unit.
    pub meters_per_unit: f64,
}

impl NativeUnits {
    /// Canonical metres scale (`1.0`).
    #[must_use]
    pub const fn meters() -> Self {
        Self {
            meters_per_unit: 1.0,
        }
    }

    /// Validate that the scale is finite and inside the supported range.
    pub fn validate(&self) -> Result<(), NativeAssetError> {
        if !self.meters_per_unit.is_finite() {
            return Err(NativeAssetError::NonFinite {
                path: "units.meters_per_unit".into(),
            });
        }
        if self.meters_per_unit < MIN_NATIVE_UNIT_SCALE
            || self.meters_per_unit > MAX_NATIVE_UNIT_SCALE
        {
            return Err(NativeAssetError::InvalidValue {
                path: "units.meters_per_unit".into(),
                reason: format!(
                    "масштаб единиц вне диапазона [{MIN_NATIVE_UNIT_SCALE}, {MAX_NATIVE_UNIT_SCALE}]"
                ),
            });
        }
        Ok(())
    }
}

impl Default for NativeUnits {
    fn default() -> Self {
        Self::meters()
    }
}

/// A contiguous triangle range assigned to a material.
///
/// `index_start` and `index_count` address the owning mesh's triangle index
/// buffer; both must be multiples of three, non-overlapping, ascending, and
/// inside the index buffer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeSubmesh {
    /// Material ID resolved against the asset material table.
    pub material: String,
    /// First index of the range (multiple of three).
    pub index_start: u32,
    /// Number of indices in the range (positive multiple of three).
    pub index_count: u32,
}

/// Authoring mesh section preserved in native form.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeMesh {
    /// Stable mesh ID.
    pub id: String,
    /// Vertex positions in metres.
    pub vertices: Vec<[f32; 3]>,
    /// Per-vertex UV coordinates, same length as `vertices`.
    pub uvs: Vec<[f32; 2]>,
    /// Optional per-vertex normals, same length as `vertices` when present.
    pub normals: Option<Vec<[f32; 3]>>,
    /// Triangle index buffer referencing `vertices`.
    pub indices: Vec<u32>,
    /// Optional material submesh ranges.
    pub submeshes: Vec<NativeSubmesh>,
}

fn validate_mesh_geometry(mesh: &NativeMesh) -> Result<(), NativeAssetError> {
    validate_identifier("mesh.id", &mesh.id, MAX_NATIVE_STRING_LEN)?;
    ensure_limit("mesh vertices", mesh.vertices.len(), MAX_NATIVE_VERTICES)?;
    if mesh.uvs.len() != mesh.vertices.len() {
        return Err(NativeAssetError::InvalidValue {
            path: "mesh.uvs".into(),
            reason: format!(
                "число UV {} не совпадает с числом вершин {}",
                mesh.uvs.len(),
                mesh.vertices.len()
            ),
        });
    }
    for (index, vertex) in mesh.vertices.iter().enumerate() {
        ensure_vec_finite("mesh.vertices", index, vertex)?;
    }
    for (index, uv) in mesh.uvs.iter().enumerate() {
        if uv.iter().any(|value| !value.is_finite()) {
            return Err(NativeAssetError::NonFinite {
                path: format!("mesh.uvs[{index}]"),
            });
        }
    }
    if let Some(normals) = &mesh.normals {
        if normals.len() != mesh.vertices.len() {
            return Err(NativeAssetError::InvalidValue {
                path: "mesh.normals".into(),
                reason: format!(
                    "число нормалей {} не совпадает с числом вершин {}",
                    normals.len(),
                    mesh.vertices.len()
                ),
            });
        }
        for (index, normal) in normals.iter().enumerate() {
            let path = format!("mesh.normals[{index}]");
            if normal.iter().any(|value| !value.is_finite()) {
                return Err(NativeAssetError::NonFinite { path });
            }
            let length_squared = normal
                .iter()
                .map(|value| f64::from(*value) * f64::from(*value))
                .sum::<f64>();
            if !length_squared.is_finite() || length_squared <= f64::from(1.0e-12_f32) {
                return Err(NativeAssetError::InvalidValue {
                    path,
                    reason: "вырожденная (нулевая) нормаль".into(),
                });
            }
        }
    }
    ensure_limit("mesh indices", mesh.indices.len(), MAX_NATIVE_INDICES)?;
    for (position, &index) in mesh.indices.iter().enumerate() {
        if usize::try_from(index).map_or(true, |value| value >= mesh.vertices.len()) {
            return Err(NativeAssetError::InvalidValue {
                path: format!("mesh.indices[{position}]"),
                reason: format!(
                    "индекс {index} вне диапазона вершин {}",
                    mesh.vertices.len()
                ),
            });
        }
    }
    Ok(())
}

fn validate_mesh_submeshes(mesh: &NativeMesh) -> Result<(), NativeAssetError> {
    ensure_limit("mesh submeshes", mesh.submeshes.len(), MAX_NATIVE_SUBMESHES)?;
    let mut previous_end = 0_u32;
    let mut have_previous = false;
    for (index, submesh) in mesh.submeshes.iter().enumerate() {
        let path = format!("mesh.submeshes[{index}]");
        validate_identifier(
            &format!("{path}.material"),
            &submesh.material,
            MAX_NATIVE_STRING_LEN,
        )?;
        if submesh.index_count == 0 || submesh.index_count % 3 != 0 {
            return Err(NativeAssetError::InvalidValue {
                path: format!("{path}.index_count"),
                reason: "число индексов должно быть положительным кратно 3".into(),
            });
        }
        if submesh.index_start % 3 != 0 {
            return Err(NativeAssetError::InvalidValue {
                path: format!("{path}.index_start"),
                reason: "начало подмеша должно быть кратно 3".into(),
            });
        }
        let end = submesh
            .index_start
            .checked_add(submesh.index_count)
            .ok_or_else(|| NativeAssetError::InvalidValue {
                path: format!("{path}.index_count"),
                reason: "переполнение диапазона индексов".into(),
            })?;
        if usize::try_from(end).map_or(true, |value| value > mesh.indices.len()) {
            return Err(NativeAssetError::InvalidValue {
                path: format!("{path}.index_count"),
                reason: format!(
                    "конец диапазона {end} превышает число индексов {}",
                    mesh.indices.len()
                ),
            });
        }
        if have_previous && submesh.index_start < previous_end {
            return Err(NativeAssetError::InvalidValue {
                path: format!("{path}.index_start"),
                reason: "подмеши должны идти по возрастанию и не пересекаться".into(),
            });
        }
        previous_end = end;
        have_previous = true;
    }
    Ok(())
}

impl NativeMesh {
    /// Validate ID, finite geometry, index ranges, normal degeneracy, and limits.
    pub fn validate(&self) -> Result<(), NativeAssetError> {
        validate_mesh_geometry(self)?;
        validate_mesh_submeshes(self)
    }

    /// Build a native mesh from an existing [`MeshAsset`].
    ///
    /// Geometry and optional normals are copied losslessly; submeshes are
    /// empty because [`MeshAsset`] carries no material partition.
    pub fn from_mesh(mesh: &MeshAsset, id: impl Into<String>) -> Result<Self, NativeAssetError> {
        let id = id.into();
        validate_identifier("mesh.id", &id, MAX_NATIVE_STRING_LEN)?;
        ensure_limit("mesh vertices", mesh.vertices.len(), MAX_NATIVE_VERTICES)?;
        ensure_limit("mesh indices", mesh.indices.len(), MAX_NATIVE_INDICES)?;
        let mut vertices = Vec::with_capacity(mesh.vertices.len());
        let mut uvs = Vec::with_capacity(mesh.vertices.len());
        for (index, vertex) in mesh.vertices.iter().enumerate() {
            ensure_vec_finite("mesh.vertices", index, &vertex.position)?;
            if vertex.uv.iter().any(|value| !value.is_finite()) {
                return Err(NativeAssetError::NonFinite {
                    path: format!("mesh.uvs[{index}]"),
                });
            }
            vertices.push(vertex.position);
            uvs.push(vertex.uv);
        }
        let normals = mesh.normals().map(<[[f32; 3]]>::to_vec);
        let native = Self {
            id,
            vertices,
            uvs,
            normals,
            indices: mesh.indices.clone(),
            submeshes: Vec::new(),
        };
        native.validate()?;
        Ok(native)
    }

    /// Convert this native mesh into a runtime [`MeshAsset`].
    ///
    /// Material submesh metadata is validated but not representable in
    /// [`MeshAsset`], so callers that need material ranges should read
    /// [`Self::submeshes`] before conversion.
    pub fn to_mesh(&self) -> Result<MeshAsset, NativeAssetError> {
        self.validate()?;
        let vertices = self
            .vertices
            .iter()
            .zip(self.uvs.iter())
            .map(|(position, uv)| Vertex3::new(*position, *uv))
            .collect();
        let mesh = MeshAsset::new(vertices, self.indices.clone()).map_err(map_asset_error)?;
        match &self.normals {
            Some(normals) => mesh.with_normals(normals.clone()).map_err(map_asset_error),
            None => Ok(mesh),
        }
    }
}

/// Native material description with stable ID and authoring parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeMaterial {
    /// Stable material ID.
    pub id: String,
    /// Human-readable material name.
    pub name: String,
    /// Optional shader name.
    pub shader: Option<String>,
    /// Finite scalar parameters in lexicographic key order.
    pub parameters: BTreeMap<String, f32>,
    /// Sampler-to-texture-slot bindings in lexicographic key order.
    pub textures: BTreeMap<String, String>,
}

impl NativeMaterial {
    /// Validate ID, name, shader name, parameter/texture limits, and finiteness.
    pub fn validate(&self) -> Result<(), NativeAssetError> {
        validate_identifier("material.id", &self.id, MAX_NATIVE_STRING_LEN)?;
        validate_name("material.name", &self.name, MAX_NATIVE_STRING_LEN)?;
        if let Some(shader) = &self.shader {
            validate_identifier("material.shader", shader, MAX_NATIVE_STRING_LEN)?;
        }
        ensure_limit(
            "material parameters",
            self.parameters.len(),
            MAX_NATIVE_MATERIAL_PARAMETERS,
        )?;
        for (name, value) in &self.parameters {
            validate_identifier("material.parameters", name, MAX_NATIVE_STRING_LEN)?;
            if !value.is_finite() {
                return Err(NativeAssetError::NonFinite {
                    path: format!("material.parameters.{name}"),
                });
            }
        }
        ensure_limit(
            "material textures",
            self.textures.len(),
            MAX_NATIVE_MATERIAL_TEXTURES,
        )?;
        for (name, slot) in &self.textures {
            validate_identifier("material.textures", name, MAX_NATIVE_STRING_LEN)?;
            validate_identifier("material.textures", slot, MAX_NATIVE_STRING_LEN)?;
        }
        Ok(())
    }

    fn to_json_value(&self) -> Result<Json, NativeAssetError> {
        self.validate()?;
        let mut object = Json::object();
        insert(&mut object, "id", Json::string(&self.id))?;
        insert(&mut object, "name", Json::string(&self.name))?;
        insert(
            &mut object,
            "shader",
            match &self.shader {
                Some(shader) => Json::string(shader),
                None => Json::Null,
            },
        )?;
        let mut parameters = Vec::with_capacity(self.parameters.len());
        for (name, value) in &self.parameters {
            parameters.push((
                name.clone(),
                number_f32(*value, &format!("material.parameters.{name}"))?,
            ));
        }
        insert(&mut object, "parameters", Json::Object(parameters))?;
        let mut textures = Vec::with_capacity(self.textures.len());
        for (name, slot) in &self.textures {
            textures.push((name.clone(), Json::string(slot)));
        }
        insert(&mut object, "textures", Json::Object(textures))?;
        Ok(object)
    }

    fn from_json_value(value: &Json, path: &str) -> Result<Self, NativeAssetError> {
        let entries = expect_object(value, path)?;
        check_fields(
            entries,
            path,
            &["id", "name", "shader", "parameters", "textures"],
        )?;
        let id = read_string(entries, path, "id")?.to_owned();
        let name = read_string(entries, path, "name")?.to_owned();
        let shader_value = field(entries, path, "shader")?;
        let shader = match shader_value {
            Json::Null => None,
            Json::String(text) => Some(text.clone()),
            _ => {
                return Err(NativeAssetError::InvalidType {
                    path: join_path(path, "shader"),
                    expected: "string or null",
                })
            }
        };
        let parameters_path = join_path(path, "parameters");
        let parameter_entries =
            expect_object(field(entries, path, "parameters")?, &parameters_path)?;
        check_duplicate_keys(parameter_entries, &parameters_path)?;
        let mut parameters = BTreeMap::new();
        for (name, value) in parameter_entries {
            let entry_path = join_path(&parameters_path, name);
            validate_identifier(&entry_path, name, MAX_NATIVE_STRING_LEN)?;
            let number = read_f32(value, &entry_path)?;
            parameters.insert(name.clone(), number);
        }
        let textures_path = join_path(path, "textures");
        let texture_entries = expect_object(field(entries, path, "textures")?, &textures_path)?;
        check_duplicate_keys(texture_entries, &textures_path)?;
        let mut textures = BTreeMap::new();
        for (name, value) in texture_entries {
            let entry_path = join_path(&textures_path, name);
            validate_identifier(&entry_path, name, MAX_NATIVE_STRING_LEN)?;
            let slot = value
                .as_str()
                .ok_or_else(|| NativeAssetError::InvalidType {
                    path: entry_path.clone(),
                    expected: "string",
                })?;
            validate_identifier(&entry_path, slot, MAX_NATIVE_STRING_LEN)?;
            textures.insert(name.clone(), slot.to_owned());
        }
        let material = Self {
            id,
            name,
            shader,
            parameters,
            textures,
        };
        material.validate()?;
        Ok(material)
    }
}

/// Native skeleton joint with exact [`Motor`] transforms and limits.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeJoint {
    /// Unique non-empty joint name.
    pub name: String,
    /// Parent joint index; only joint 0 may have `None`.
    pub parent: Option<u16>,
    /// Local rest pose relative to the parent.
    pub rest_local: Motor,
    /// World-space bind transform.
    pub bind_world: Motor,
    /// Inverse bind transform.
    pub inv_bind: Motor,
    /// Whether the joint participates in skinning.
    pub deform: bool,
    /// Whether the joint is a socket/attachment point.
    pub socket: bool,
    /// Rotation/translation limits.
    pub limits: JointLimits,
}

impl NativeJoint {
    fn from_joint(joint: &Joint) -> Self {
        Self {
            name: joint.name.clone(),
            parent: joint.parent,
            rest_local: joint.rest_local,
            bind_world: joint.bind_world,
            inv_bind: joint.inv_bind,
            deform: joint.deform,
            socket: joint.socket,
            limits: joint.limits,
        }
    }

    fn to_joint(&self) -> Joint {
        Joint {
            name: self.name.clone(),
            parent: self.parent,
            rest_local: self.rest_local,
            bind_world: self.bind_world,
            inv_bind: self.inv_bind,
            deform: self.deform,
            socket: self.socket,
            limits: self.limits,
        }
    }

    fn to_json_value(&self, path: &str) -> Result<Json, NativeAssetError> {
        let mut object = Json::object();
        insert(&mut object, "name", Json::string(&self.name))?;
        insert(
            &mut object,
            "parent",
            match self.parent {
                Some(parent) => number_u64(u64::from(parent), path)?,
                None => Json::Null,
            },
        )?;
        insert(
            &mut object,
            "rest_local",
            motor_to_json(&self.rest_local, &join_path(path, "rest_local"))?,
        )?;
        insert(
            &mut object,
            "bind_world",
            motor_to_json(&self.bind_world, &join_path(path, "bind_world"))?,
        )?;
        insert(
            &mut object,
            "inv_bind",
            motor_to_json(&self.inv_bind, &join_path(path, "inv_bind"))?,
        )?;
        insert(&mut object, "deform", Json::Bool(self.deform))?;
        insert(&mut object, "socket", Json::Bool(self.socket))?;
        insert(
            &mut object,
            "limits",
            limits_to_json(&self.limits, &join_path(path, "limits"))?,
        )?;
        Ok(object)
    }

    fn from_json_value(value: &Json, path: &str) -> Result<Self, NativeAssetError> {
        let entries = expect_object(value, path)?;
        check_fields(
            entries,
            path,
            &[
                "name",
                "parent",
                "rest_local",
                "bind_world",
                "inv_bind",
                "deform",
                "socket",
                "limits",
            ],
        )?;
        let name = read_string(entries, path, "name")?.to_owned();
        let parent = match field(entries, path, "parent")? {
            Json::Null => None,
            value => Some(read_u16(value, &join_path(path, "parent"))?),
        };
        let rest_local = motor_from_json(
            field(entries, path, "rest_local")?,
            &join_path(path, "rest_local"),
        )?;
        let bind_world = motor_from_json(
            field(entries, path, "bind_world")?,
            &join_path(path, "bind_world"),
        )?;
        let inv_bind = motor_from_json(
            field(entries, path, "inv_bind")?,
            &join_path(path, "inv_bind"),
        )?;
        let deform = read_bool(entries, path, "deform")?;
        let socket = read_bool(entries, path, "socket")?;
        let limits = limits_from_json(field(entries, path, "limits")?, &join_path(path, "limits"))?;
        Ok(Self {
            name,
            parent,
            rest_local,
            bind_world,
            inv_bind,
            deform,
            socket,
            limits,
        })
    }
}

fn limits_to_json(limits: &JointLimits, path: &str) -> Result<Json, NativeAssetError> {
    let mut object = Json::object();
    insert(
        &mut object,
        "min_euler",
        vec3_to_json(limits.min_euler, path)?,
    )?;
    insert(
        &mut object,
        "max_euler",
        vec3_to_json(limits.max_euler, path)?,
    )?;
    insert(
        &mut object,
        "min_trans",
        vec3_to_json(limits.min_trans, path)?,
    )?;
    insert(
        &mut object,
        "max_trans",
        vec3_to_json(limits.max_trans, path)?,
    )?;
    insert(&mut object, "enabled", Json::Bool(limits.enabled))?;
    Ok(object)
}

fn limits_from_json(value: &Json, path: &str) -> Result<JointLimits, NativeAssetError> {
    let entries = expect_object(value, path)?;
    check_fields(
        entries,
        path,
        &[
            "min_euler",
            "max_euler",
            "min_trans",
            "max_trans",
            "enabled",
        ],
    )?;
    let limits = JointLimits {
        min_euler: read_vec3(entries, path, "min_euler")?,
        max_euler: read_vec3(entries, path, "max_euler")?,
        min_trans: read_vec3(entries, path, "min_trans")?,
        max_trans: read_vec3(entries, path, "max_trans")?,
        enabled: read_bool(entries, path, "enabled")?,
    };
    limits
        .validate()
        .map_err(|_| NativeAssetError::InvalidValue {
            path: path.to_owned(),
            reason: "недопустимые или инвертированные лимиты сустава".into(),
        })?;
    Ok(limits)
}

/// Native skeleton section with stable ID and topological joints.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeSkeleton {
    /// Stable skeleton ID.
    pub id: String,
    /// Joints in topological order (`parent < index`).
    pub joints: Vec<NativeJoint>,
}

impl NativeSkeleton {
    /// Validate ID and all skeleton invariants through [`SkeletonAsset::new`].
    pub fn validate(&self) -> Result<(), NativeAssetError> {
        validate_identifier("skeleton.id", &self.id, MAX_NATIVE_STRING_LEN)?;
        self.build_skeleton().map(|_| ())
    }

    fn build_skeleton(&self) -> Result<SkeletonAsset, NativeAssetError> {
        ensure_limit("skeleton joints", self.joints.len(), MAX_NATIVE_JOINTS)?;
        let joints = self
            .joints
            .iter()
            .map(NativeJoint::to_joint)
            .collect::<Vec<_>>();
        SkeletonAsset::new(joints).map_err(|error| {
            if matches!(error, SkeletonError::TooManyJoints) {
                NativeAssetError::LimitExceeded {
                    what: "skeleton joints",
                    value: self.joints.len(),
                    limit: MAX_NATIVE_JOINTS,
                }
            } else {
                NativeAssetError::InvalidSkeleton(error)
            }
        })
    }

    /// Build a native skeleton from a validated [`SkeletonAsset`].
    pub fn from_skeleton(
        skeleton: &SkeletonAsset,
        id: impl Into<String>,
    ) -> Result<Self, NativeAssetError> {
        let id = id.into();
        validate_identifier("skeleton.id", &id, MAX_NATIVE_STRING_LEN)?;
        skeleton
            .validate()
            .map_err(NativeAssetError::InvalidSkeleton)?;
        let native = Self {
            id,
            joints: skeleton
                .joints()
                .iter()
                .map(NativeJoint::from_joint)
                .collect(),
        };
        native.validate()?;
        Ok(native)
    }

    /// Convert into a validated runtime [`SkeletonAsset`].
    pub fn to_skeleton(&self) -> Result<SkeletonAsset, NativeAssetError> {
        self.validate()?;
        self.build_skeleton()
    }
}

/// Skinning algorithm stored with a native skin.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum NativeSkinningMode {
    /// Linear blend skinning (compatibility path).
    #[default]
    Lbs,
    /// Dual-quaternion skinning via [`Motor::blend`] / `Motor` palette.
    DualQuaternion,
}

impl NativeSkinningMode {
    /// Stable schema string (`"lbs"`, `"dual_quaternion"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lbs => "lbs",
            Self::DualQuaternion => "dual_quaternion",
        }
    }

    fn parse_exact(text: &str) -> Option<Self> {
        match text {
            "lbs" => Some(Self::Lbs),
            "dual_quaternion" => Some(Self::DualQuaternion),
            _ => None,
        }
    }

    /// Parse a canonical skinning mode string.
    pub fn parse(text: &str) -> Result<Self, NativeAssetError> {
        Self::parse_exact(text).ok_or_else(|| NativeAssetError::InvalidValue {
            path: "skin.mode".into(),
            reason: format!("неизвестный режим скиннинга {text:?}"),
        })
    }

    /// Convert to the runtime skinning mode.
    #[must_use]
    pub const fn to_skinning_mode(self) -> SkinningMode {
        match self {
            Self::Lbs => SkinningMode::Lbs,
            Self::DualQuaternion => SkinningMode::DualQuaternion,
        }
    }

    /// Convert from the runtime skinning mode.
    #[must_use]
    pub const fn from_skinning_mode(mode: SkinningMode) -> Self {
        match mode {
            SkinningMode::Lbs => Self::Lbs,
            SkinningMode::DualQuaternion => Self::DualQuaternion,
        }
    }
}

/// Native skin section referencing a mesh and skeleton by stable ID.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeSkin {
    /// Stable skin ID.
    pub id: String,
    /// Referenced mesh ID.
    pub mesh: String,
    /// Referenced skeleton ID.
    pub skeleton: String,
    /// Skinning algorithm.
    pub mode: NativeSkinningMode,
    /// Canonical weights, one per referenced mesh vertex.
    pub weights: Vec<SkinWeights>,
}

impl NativeSkin {
    /// Create a native skin from canonical weights after structural validation.
    ///
    /// Reference existence and vertex-count matching are validated by
    /// [`NativeAsset::validate`], which knows the mesh and skeleton tables.
    pub fn new(
        id: impl Into<String>,
        mesh: impl Into<String>,
        skeleton: impl Into<String>,
        mode: NativeSkinningMode,
        weights: Vec<SkinWeights>,
    ) -> Result<Self, NativeAssetError> {
        let skin = Self {
            id: id.into(),
            mesh: mesh.into(),
            skeleton: skeleton.into(),
            mode,
            weights,
        };
        skin.validate_structure()?;
        Ok(skin)
    }

    fn validate_structure(&self) -> Result<(), NativeAssetError> {
        validate_identifier("skin.id", &self.id, MAX_NATIVE_STRING_LEN)?;
        validate_identifier("skin.mesh", &self.mesh, MAX_NATIVE_STRING_LEN)?;
        validate_identifier("skin.skeleton", &self.skeleton, MAX_NATIVE_STRING_LEN)?;
        ensure_limit("skin weights", self.weights.len(), MAX_NATIVE_VERTICES)?;
        for (vertex, weight) in self.weights.iter().enumerate() {
            // 65536 slots covers every representable `u16` joint index; the
            // owning asset re-checks against the actual skeleton length.
            validate_weight_at(weight, usize::from(u16::MAX) + 1, vertex)?;
        }
        Ok(())
    }

    fn validate_against(
        &self,
        joint_count: usize,
        vertex_count: usize,
    ) -> Result<(), NativeAssetError> {
        self.validate_structure()?;
        if self.weights.len() != vertex_count {
            return Err(NativeAssetError::InvalidSkin(
                SkinningError::LengthMismatch {
                    weights: self.weights.len(),
                    vertices: vertex_count,
                },
            ));
        }
        for (vertex, weight) in self.weights.iter().enumerate() {
            validate_weight_at(weight, joint_count, vertex)?;
        }
        Ok(())
    }

    /// Allocate a runtime [`SkinInstance`] for `vertex_count` vertices.
    ///
    /// All weights are validated against `skeleton` before the instance is
    /// created; no partial instance is returned on error.
    pub fn to_skin_instance(
        &self,
        skeleton: &SkeletonAsset,
        vertex_count: usize,
    ) -> Result<SkinInstance, NativeAssetError> {
        self.validate_against(skeleton.len(), vertex_count)?;
        Ok(SkinInstance::new(skeleton, vertex_count))
    }

    /// Convenience wrapper using `mesh.vertices.len()` as the vertex count.
    pub fn to_skin_instance_for_mesh(
        &self,
        mesh: &MeshAsset,
        skeleton: &SkeletonAsset,
    ) -> Result<SkinInstance, NativeAssetError> {
        self.to_skin_instance(skeleton, mesh.vertices.len())
    }

    fn to_json_value(&self) -> Result<Json, NativeAssetError> {
        self.validate_structure()?;
        let mut object = Json::object();
        insert(&mut object, "id", Json::string(&self.id))?;
        insert(&mut object, "mesh", Json::string(&self.mesh))?;
        insert(&mut object, "skeleton", Json::string(&self.skeleton))?;
        insert(&mut object, "mode", Json::string(self.mode.as_str()))?;
        let mut weights = Vec::with_capacity(self.weights.len());
        for weight in &self.weights {
            let slot_count = if weight.uses_second_block() {
                MAX_INFLUENCES
            } else {
                LEGACY_INFLUENCES
            };
            let mut entry = Json::object();
            insert(
                &mut entry,
                "joints",
                Json::Array(
                    weight
                        .joints
                        .iter()
                        .take(slot_count)
                        .map(|joint| number_u64(u64::from(*joint), "skin.weights"))
                        .collect::<Result<Vec<_>, _>>()?,
                ),
            )?;
            insert(
                &mut entry,
                "weights",
                Json::Array(
                    weight
                        .weights
                        .iter()
                        .take(slot_count)
                        .map(|value| number_f32(*value, "skin.weights"))
                        .collect::<Result<Vec<_>, _>>()?,
                ),
            )?;
            weights.push(entry);
        }
        insert(&mut object, "weights", Json::Array(weights))?;
        Ok(object)
    }

    fn from_json_value(value: &Json, path: &str) -> Result<Self, NativeAssetError> {
        let entries = expect_object(value, path)?;
        check_fields(
            entries,
            path,
            &["id", "mesh", "skeleton", "mode", "weights"],
        )?;
        let id = read_string(entries, path, "id")?.to_owned();
        let mesh = read_string(entries, path, "mesh")?.to_owned();
        let skeleton = read_string(entries, path, "skeleton")?.to_owned();
        let mode_text = read_string(entries, path, "mode")?;
        let mode = NativeSkinningMode::parse_exact(mode_text).ok_or_else(|| {
            NativeAssetError::InvalidValue {
                path: join_path(path, "mode"),
                reason: format!("неизвестный режим скиннинга {mode_text:?}"),
            }
        })?;
        let weights_path = join_path(path, "weights");
        let weight_values = expect_array(field(entries, path, "weights")?, &weights_path)?;
        ensure_limit("skin weights", weight_values.len(), MAX_NATIVE_VERTICES)?;
        let mut weights = Vec::with_capacity(weight_values.len());
        for (vertex, weight_value) in weight_values.iter().enumerate() {
            let entry_path = format!("{weights_path}[{vertex}]");
            let weight_entries = expect_object(weight_value, &entry_path)?;
            check_fields(weight_entries, &entry_path, &["joints", "weights"])?;
            let joints_value = field(weight_entries, &entry_path, "joints")?;
            let joints_path = join_path(&entry_path, "joints");
            let joint_items = expect_array(joints_value, &joints_path)?;
            let slot_count = joint_items.len();
            if slot_count != LEGACY_INFLUENCES && slot_count != MAX_INFLUENCES {
                return Err(NativeAssetError::InvalidValue {
                    path: joints_path,
                    reason: format!(
                        "ожидается {LEGACY_INFLUENCES} или {MAX_INFLUENCES} слотов влияний, получено {slot_count}"
                    ),
                });
            }
            let weights_value_path = join_path(&entry_path, "weights");
            let weight_items = expect_array(
                field(weight_entries, &entry_path, "weights")?,
                &weights_value_path,
            )?;
            if weight_items.len() != slot_count {
                return Err(NativeAssetError::InvalidValue {
                    path: weights_value_path,
                    reason: format!(
                        "ожидается {slot_count} весов по числу слотов joints, получено {}",
                        weight_items.len()
                    ),
                });
            }
            let mut influences = [(0_u16, 0.0_f32); MAX_INFLUENCES];
            for slot in 0..slot_count {
                let joint = read_u16(&joint_items[slot], &format!("{joints_path}[{slot}]"))?;
                let weight = read_f32(
                    &weight_items[slot],
                    &format!("{weights_value_path}[{slot}]"),
                )?;
                influences[slot] = (joint, weight);
            }
            let canonical = SkinWeights::canonicalize(&influences)
                .map_err(|error| map_skinning_error(error, vertex))?;
            weights.push(canonical);
        }
        let skin = Self {
            id,
            mesh,
            skeleton,
            mode,
            weights,
        };
        skin.validate_structure()?;
        Ok(skin)
    }
}

fn validate_weight_at(
    weight: &SkinWeights,
    joint_count: usize,
    vertex: usize,
) -> Result<(), NativeAssetError> {
    weight
        .validate(joint_count)
        .map_err(|error| map_skinning_error(error, vertex))
}

fn map_skinning_error(error: SkinningError, vertex: usize) -> NativeAssetError {
    match error {
        SkinningError::InvalidWeight { .. } => {
            NativeAssetError::InvalidSkin(SkinningError::InvalidWeight { vertex })
        }
        SkinningError::DegenerateWeights { .. } => {
            NativeAssetError::InvalidSkin(SkinningError::DegenerateWeights { vertex })
        }
        SkinningError::InvalidJoint { joint, .. } => {
            NativeAssetError::InvalidSkin(SkinningError::InvalidJoint { vertex, joint })
        }
        other => NativeAssetError::InvalidSkin(other),
    }
}

/// Native animation wrapper preserving the clip and its playback loop policy.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeAnimation {
    /// Stable animation ID.
    pub id: String,
    /// Loop policy associated with the clip.
    pub loop_mode: LoopMode,
    /// Validated engine animation clip.
    pub clip: AnimationClip,
}

impl NativeAnimation {
    /// Create a native animation, validating the ID and rebuilding the clip.
    pub fn new(
        id: impl Into<String>,
        loop_mode: LoopMode,
        clip: AnimationClip,
    ) -> Result<Self, NativeAssetError> {
        let id = id.into();
        validate_identifier("animation.id", &id, MAX_NATIVE_STRING_LEN)?;
        let animation = Self {
            id,
            loop_mode,
            clip,
        };
        animation.to_clip()?;
        Ok(animation)
    }

    /// Build from an existing engine clip.
    pub fn from_clip(
        id: impl Into<String>,
        loop_mode: LoopMode,
        clip: &AnimationClip,
    ) -> Result<Self, NativeAssetError> {
        Self::new(id, loop_mode, clip.clone())
    }

    /// Rebuild and validate the engine [`AnimationClip`].
    pub fn to_clip(&self) -> Result<AnimationClip, NativeAssetError> {
        AnimationClip::new(
            self.clip.name().to_owned(),
            self.clip.duration(),
            self.clip.tracks().to_vec(),
            self.clip.events().to_vec(),
        )
        .map_err(NativeAssetError::InvalidAnimation)
    }

    /// Validate ID and clip invariants.
    pub fn validate(&self) -> Result<(), NativeAssetError> {
        validate_identifier("animation.id", &self.id, MAX_NATIVE_STRING_LEN)?;
        self.to_clip().map(|_| ())
    }

    fn to_json_value(&self) -> Result<Json, NativeAssetError> {
        self.validate()?;
        let mut object = Json::object();
        insert(&mut object, "id", Json::string(&self.id))?;
        insert(
            &mut object,
            "loop",
            Json::string(loop_to_str(self.loop_mode)),
        )?;
        insert(&mut object, "name", Json::string(self.clip.name()))?;
        insert(
            &mut object,
            "duration",
            number_f64(self.clip.duration(), "animation.duration")?,
        )?;
        let mut tracks = Vec::with_capacity(self.clip.tracks().len());
        for (index, track) in self.clip.tracks().iter().enumerate() {
            tracks.push(track_to_json(track, index)?);
        }
        insert(&mut object, "tracks", Json::Array(tracks))?;
        let mut events = Vec::with_capacity(self.clip.events().len());
        for event in self.clip.events() {
            let mut entry = Json::object();
            insert(
                &mut entry,
                "time",
                number_f64(event.time, "animation.events.time")?,
            )?;
            insert(
                &mut entry,
                "id",
                number_u64(u64::from(event.id), "animation.events.id")?,
            )?;
            events.push(entry);
        }
        insert(&mut object, "events", Json::Array(events))?;
        Ok(object)
    }

    fn from_json_value(value: &Json, path: &str) -> Result<Self, NativeAssetError> {
        let entries = expect_object(value, path)?;
        check_fields(
            entries,
            path,
            &["id", "loop", "name", "duration", "tracks", "events"],
        )?;
        let id = read_string(entries, path, "id")?.to_owned();
        let loop_text = read_string(entries, path, "loop")?;
        let loop_mode =
            parse_loop_mode_exact(loop_text).ok_or_else(|| NativeAssetError::InvalidValue {
                path: join_path(path, "loop"),
                reason: format!("неизвестный режим зацикливания {loop_text:?}"),
            })?;
        let name = read_string(entries, path, "name")?.to_owned();
        let duration = read_f64(
            field(entries, path, "duration")?,
            &join_path(path, "duration"),
        )?;
        let tracks_path = join_path(path, "tracks");
        let track_values = expect_array(field(entries, path, "tracks")?, &tracks_path)?;
        ensure_limit("animation tracks", track_values.len(), MAX_NATIVE_TRACKS)?;
        let mut tracks = Vec::with_capacity(track_values.len());
        for (index, track_value) in track_values.iter().enumerate() {
            tracks.push(track_from_json(
                track_value,
                &format!("{tracks_path}[{index}]"),
            )?);
        }
        let events_path = join_path(path, "events");
        let event_values = expect_array(field(entries, path, "events")?, &events_path)?;
        ensure_limit("animation events", event_values.len(), MAX_NATIVE_EVENTS)?;
        let mut events = Vec::with_capacity(event_values.len());
        for (index, event_value) in event_values.iter().enumerate() {
            let entry_path = format!("{events_path}[{index}]");
            let event_entries = expect_object(event_value, &entry_path)?;
            check_fields(event_entries, &entry_path, &["time", "id"])?;
            events.push(EventMarker {
                time: read_f64(
                    field(event_entries, &entry_path, "time")?,
                    &join_path(&entry_path, "time"),
                )?,
                id: read_u32(
                    field(event_entries, &entry_path, "id")?,
                    &join_path(&entry_path, "id"),
                )?,
            });
        }
        let clip = AnimationClip::new(name, duration, tracks, events)
            .map_err(NativeAssetError::InvalidAnimation)?;
        let animation = Self {
            id,
            loop_mode,
            clip,
        };
        animation.validate()?;
        Ok(animation)
    }
}

fn loop_to_str(loop_mode: LoopMode) -> &'static str {
    match loop_mode {
        LoopMode::Clamp => "clamp",
        LoopMode::Loop => "loop",
        LoopMode::PingPong => "ping_pong",
    }
}

fn parse_loop_mode_exact(text: &str) -> Option<LoopMode> {
    match text {
        "clamp" => Some(LoopMode::Clamp),
        "loop" => Some(LoopMode::Loop),
        "ping_pong" => Some(LoopMode::PingPong),
        _ => None,
    }
}

fn interpolation_to_str(interpolation: Interpolation) -> &'static str {
    match interpolation {
        Interpolation::Linear => "linear",
        Interpolation::Step => "step",
        Interpolation::Slerp => "slerp",
        Interpolation::Nlerp => "nlerp",
    }
}

fn parse_interpolation_exact(text: &str) -> Option<Interpolation> {
    match text {
        "linear" => Some(Interpolation::Linear),
        "step" => Some(Interpolation::Step),
        "slerp" => Some(Interpolation::Slerp),
        "nlerp" => Some(Interpolation::Nlerp),
        _ => None,
    }
}

fn track_to_json(track: &Track, index: usize) -> Result<Json, NativeAssetError> {
    let path = format!("animation.tracks[{index}]");
    match track {
        Track::Motor { joint, keys } => {
            let mut object = Json::object();
            insert(&mut object, "kind", Json::string("motor"))?;
            insert(&mut object, "joint", number_u64(u64::from(*joint), &path)?)?;
            let mut encoded = Vec::with_capacity(keys.len());
            for (key_index, key) in keys.iter().enumerate() {
                let key_path = format!("{path}.keys[{key_index}]");
                let mut entry = Json::object();
                insert(&mut entry, "time", number_f64(key.time, &key_path)?)?;
                insert(
                    &mut entry,
                    "value",
                    motor_to_json(&key.value, &join_path(&key_path, "value"))?,
                )?;
                insert(
                    &mut entry,
                    "interpolation",
                    Json::string(interpolation_to_str(key.interpolation)),
                )?;
                encoded.push(entry);
            }
            insert(&mut object, "keys", Json::Array(encoded))?;
            Ok(object)
        }
        Track::Scalar { target, keys } => {
            let mut object = Json::object();
            insert(&mut object, "kind", Json::string("scalar"))?;
            insert(
                &mut object,
                "target",
                number_u64(u64::from(*target), &path)?,
            )?;
            let mut encoded = Vec::with_capacity(keys.len());
            for (key_index, key) in keys.iter().enumerate() {
                let key_path = format!("{path}.keys[{key_index}]");
                let mut entry = Json::object();
                insert(&mut entry, "time", number_f64(key.time, &key_path)?)?;
                insert(
                    &mut entry,
                    "value",
                    number_f32(key.value, &join_path(&key_path, "value"))?,
                )?;
                insert(
                    &mut entry,
                    "interpolation",
                    Json::string(interpolation_to_str(key.interpolation)),
                )?;
                encoded.push(entry);
            }
            insert(&mut object, "keys", Json::Array(encoded))?;
            Ok(object)
        }
    }
}

fn track_from_json(value: &Json, path: &str) -> Result<Track, NativeAssetError> {
    let entries = expect_object(value, path)?;
    let kind = read_string(entries, path, "kind")?;
    match kind {
        "motor" => {
            check_fields(entries, path, &["kind", "joint", "keys"])?;
            let joint = read_u16(field(entries, path, "joint")?, &join_path(path, "joint"))?;
            let keys_path = join_path(path, "keys");
            let key_values = expect_array(field(entries, path, "keys")?, &keys_path)?;
            ensure_limit(
                "animation keys",
                key_values.len(),
                MAX_NATIVE_KEYS_PER_TRACK,
            )?;
            let mut keys = Vec::with_capacity(key_values.len());
            for (index, key_value) in key_values.iter().enumerate() {
                let key_path = format!("{keys_path}[{index}]");
                let key_entries = expect_object(key_value, &key_path)?;
                check_fields(key_entries, &key_path, &["time", "value", "interpolation"])?;
                let time = read_f64(
                    field(key_entries, &key_path, "time")?,
                    &join_path(&key_path, "time"),
                )?;
                let motor = motor_from_json(
                    field(key_entries, &key_path, "value")?,
                    &join_path(&key_path, "value"),
                )?;
                let interpolation_text = read_string(key_entries, &key_path, "interpolation")?;
                let interpolation =
                    parse_interpolation_exact(interpolation_text).ok_or_else(|| {
                        NativeAssetError::InvalidValue {
                            path: join_path(&key_path, "interpolation"),
                            reason: format!("неизвестная интерполяция {interpolation_text:?}"),
                        }
                    })?;
                keys.push(MotorKey {
                    time,
                    value: motor,
                    interpolation,
                });
            }
            Ok(Track::Motor { joint, keys })
        }
        "scalar" => {
            check_fields(entries, path, &["kind", "target", "keys"])?;
            let target = read_u16(field(entries, path, "target")?, &join_path(path, "target"))?;
            let keys_path = join_path(path, "keys");
            let key_values = expect_array(field(entries, path, "keys")?, &keys_path)?;
            ensure_limit(
                "animation keys",
                key_values.len(),
                MAX_NATIVE_KEYS_PER_TRACK,
            )?;
            let mut keys = Vec::with_capacity(key_values.len());
            for (index, key_value) in key_values.iter().enumerate() {
                let key_path = format!("{keys_path}[{index}]");
                let key_entries = expect_object(key_value, &key_path)?;
                check_fields(key_entries, &key_path, &["time", "value", "interpolation"])?;
                let time = read_f64(
                    field(key_entries, &key_path, "time")?,
                    &join_path(&key_path, "time"),
                )?;
                let scalar = read_f32(
                    field(key_entries, &key_path, "value")?,
                    &join_path(&key_path, "value"),
                )?;
                let interpolation_text = read_string(key_entries, &key_path, "interpolation")?;
                let interpolation =
                    parse_interpolation_exact(interpolation_text).ok_or_else(|| {
                        NativeAssetError::InvalidValue {
                            path: join_path(&key_path, "interpolation"),
                            reason: format!("неизвестная интерполяция {interpolation_text:?}"),
                        }
                    })?;
                keys.push(ScalarKey {
                    time,
                    value: scalar,
                    interpolation,
                });
            }
            Ok(Track::Scalar { target, keys })
        }
        other => Err(NativeAssetError::InvalidValue {
            path: join_path(path, "kind"),
            reason: format!("неизвестный тип трека {other:?}"),
        }),
    }
}

/// Root native asset document (schema v1).
#[derive(Clone, Debug, PartialEq)]
pub struct NativeAsset {
    version: u32,
    /// Stable asset identifier.
    pub id: String,
    /// Human-readable asset name.
    pub name: String,
    /// Authoring units metadata.
    pub units: NativeUnits,
    /// Authoring axis frame metadata.
    pub axes: NativeAxes,
    /// Deterministic string metadata (lexicographic key order).
    pub metadata: BTreeMap<String, String>,
    /// Material table referenced by mesh submeshes.
    pub materials: Vec<NativeMaterial>,
    /// Optional mesh geometry.
    pub mesh: Option<NativeMesh>,
    /// Optional skeleton hierarchy.
    pub skeleton: Option<NativeSkeleton>,
    /// Optional skin weights binding the mesh to the skeleton.
    pub skin: Option<NativeSkin>,
    /// Animation clips in deterministic declaration order.
    pub animations: Vec<NativeAnimation>,
}

impl NativeAsset {
    /// Create an empty native asset with canonical units/axes and schema v1.
    pub fn new(id: impl Into<String>, name: impl Into<String>) -> Result<Self, NativeAssetError> {
        let id = id.into();
        let name = name.into();
        validate_identifier("id", &id, MAX_NATIVE_STRING_LEN)?;
        validate_name("name", &name, MAX_NATIVE_STRING_LEN)?;
        Ok(Self {
            version: NATIVE_ASSET_VERSION,
            id,
            name,
            units: NativeUnits::default(),
            axes: NativeAxes::default(),
            metadata: BTreeMap::new(),
            materials: Vec::new(),
            mesh: None,
            skeleton: None,
            skin: None,
            animations: Vec::new(),
        })
    }

    /// Schema version of this asset (always [`NATIVE_ASSET_VERSION`] for valid assets).
    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    /// Validate every section, reference, ID, count, and numeric constraint.
    pub fn validate(&self) -> Result<(), NativeAssetError> {
        if self.version != NATIVE_ASSET_VERSION {
            return Err(NativeAssetError::UnsupportedVersion(u64::from(
                self.version,
            )));
        }
        validate_identifier("id", &self.id, MAX_NATIVE_STRING_LEN)?;
        validate_name("name", &self.name, MAX_NATIVE_STRING_LEN)?;
        self.units.validate()?;
        self.axes.validate()?;
        ensure_limit(
            "metadata entries",
            self.metadata.len(),
            MAX_NATIVE_METADATA_ENTRIES,
        )?;
        for (key, value) in &self.metadata {
            validate_identifier("metadata", key, MAX_NATIVE_STRING_LEN)?;
            validate_free_string(
                &format!("metadata.{key}"),
                value,
                MAX_NATIVE_METADATA_VALUE_LEN,
            )?;
        }
        ensure_limit("materials", self.materials.len(), MAX_NATIVE_MATERIALS)?;
        let mut material_ids = BTreeSet::new();
        for material in &self.materials {
            material.validate()?;
            if !material_ids.insert(material.id.clone()) {
                return Err(NativeAssetError::DuplicateId {
                    kind: "material",
                    id: material.id.clone(),
                });
            }
        }
        if let Some(mesh) = &self.mesh {
            mesh.validate()?;
            for (index, submesh) in mesh.submeshes.iter().enumerate() {
                if !material_ids.contains(&submesh.material) {
                    return Err(NativeAssetError::BrokenReference {
                        from: format!("mesh.submeshes[{index}].material"),
                        to: submesh.material.clone(),
                    });
                }
            }
        }
        let skeleton_asset = match &self.skeleton {
            Some(skeleton) => Some(skeleton.build_skeleton()?),
            None => None,
        };
        if let Some(skin) = &self.skin {
            let mesh = self
                .mesh
                .as_ref()
                .ok_or_else(|| NativeAssetError::BrokenReference {
                    from: "skin.mesh".into(),
                    to: skin.mesh.clone(),
                })?;
            if mesh.id != skin.mesh {
                return Err(NativeAssetError::BrokenReference {
                    from: "skin.mesh".into(),
                    to: skin.mesh.clone(),
                });
            }
            let skeleton =
                self.skeleton
                    .as_ref()
                    .ok_or_else(|| NativeAssetError::BrokenReference {
                        from: "skin.skeleton".into(),
                        to: skin.skeleton.clone(),
                    })?;
            if skeleton.id != skin.skeleton {
                return Err(NativeAssetError::BrokenReference {
                    from: "skin.skeleton".into(),
                    to: skin.skeleton.clone(),
                });
            }
            skin.validate_against(skeleton.joints.len(), mesh.vertices.len())?;
        }
        ensure_limit("animations", self.animations.len(), MAX_NATIVE_ANIMATIONS)?;
        let mut animation_ids = BTreeSet::new();
        for animation in &self.animations {
            animation.validate()?;
            if !animation_ids.insert(animation.id.clone()) {
                return Err(NativeAssetError::DuplicateId {
                    kind: "animation",
                    id: animation.id.clone(),
                });
            }
            if let Some(skeleton) = &skeleton_asset {
                animation
                    .to_clip()?
                    .validate_skeleton(skeleton)
                    .map_err(NativeAssetError::InvalidAnimation)?;
            }
        }
        Ok(())
    }

    /// Serialize to a deterministic [`json::Value`] tree.
    pub fn to_json_value(&self) -> Result<Json, NativeAssetError> {
        self.validate()?;
        let mut object = Json::object();
        insert(
            &mut object,
            "schema_version",
            number_u64(u64::from(self.version), "schema_version")?,
        )?;
        insert(&mut object, "id", Json::string(&self.id))?;
        insert(&mut object, "name", Json::string(&self.name))?;
        let mut units = Json::object();
        insert(
            &mut units,
            "meters_per_unit",
            number_f64(self.units.meters_per_unit, "units.meters_per_unit")?,
        )?;
        insert(&mut object, "units", units)?;
        let mut axes = Json::object();
        insert(&mut axes, "up", Json::string(self.axes.up.as_str()))?;
        insert(&mut axes, "right", Json::string(self.axes.right.as_str()))?;
        insert(
            &mut axes,
            "forward",
            Json::string(self.axes.forward.as_str()),
        )?;
        insert(&mut object, "axes", axes)?;
        let mut metadata = Vec::with_capacity(self.metadata.len());
        for (key, value) in &self.metadata {
            metadata.push((key.clone(), Json::string(value)));
        }
        insert(&mut object, "metadata", Json::Object(metadata))?;
        let mut materials = Vec::with_capacity(self.materials.len());
        for material in &self.materials {
            materials.push(material.to_json_value()?);
        }
        insert(&mut object, "materials", Json::Array(materials))?;
        insert(
            &mut object,
            "mesh",
            match &self.mesh {
                Some(mesh) => mesh_to_json(mesh)?,
                None => Json::Null,
            },
        )?;
        insert(
            &mut object,
            "skeleton",
            match &self.skeleton {
                Some(skeleton) => skeleton_to_json(skeleton)?,
                None => Json::Null,
            },
        )?;
        insert(
            &mut object,
            "skin",
            match &self.skin {
                Some(skin) => skin.to_json_value()?,
                None => Json::Null,
            },
        )?;
        let mut animations = Vec::with_capacity(self.animations.len());
        for animation in &self.animations {
            animations.push(animation.to_json_value()?);
        }
        insert(&mut object, "animations", Json::Array(animations))?;
        Ok(object)
    }

    /// Parse and validate a native asset from a [`json::Value`] tree.
    pub fn from_json_value(value: &Json) -> Result<Self, NativeAssetError> {
        Self::from_json_value_with_element_limit(value, MAX_NATIVE_JSON_ELEMENTS)
    }

    fn from_json_value_with_element_limit(
        value: &Json,
        max_elements: usize,
    ) -> Result<Self, NativeAssetError> {
        count_json_elements(value, max_elements)?;
        let entries = expect_object(value, "asset")?;
        check_fields(
            entries,
            "asset",
            &[
                "schema_version",
                "id",
                "name",
                "units",
                "axes",
                "metadata",
                "materials",
                "mesh",
                "skeleton",
                "skin",
                "animations",
            ],
        )?;
        let version = read_u64(field(entries, "asset", "schema_version")?, "schema_version")?;
        if version != u64::from(NATIVE_ASSET_VERSION) {
            return Err(NativeAssetError::UnsupportedVersion(version));
        }
        let id = read_string(entries, "asset", "id")?.to_owned();
        let name = read_string(entries, "asset", "name")?.to_owned();
        let units = units_from_json(field(entries, "asset", "units")?, "units")?;
        let axes = axes_from_json(field(entries, "asset", "axes")?, "axes")?;
        let metadata = metadata_from_json(field(entries, "asset", "metadata")?, "metadata")?;
        let materials = parse_array_field(
            entries,
            "",
            "materials",
            "materials",
            MAX_NATIVE_MATERIALS,
            NativeMaterial::from_json_value,
        )?;
        let mesh = match field(entries, "asset", "mesh")? {
            Json::Null => None,
            value => Some(mesh_from_json(value, "mesh")?),
        };
        let skeleton = match field(entries, "asset", "skeleton")? {
            Json::Null => None,
            value => Some(skeleton_from_json(value, "skeleton")?),
        };
        let skin = match field(entries, "asset", "skin")? {
            Json::Null => None,
            value => Some(NativeSkin::from_json_value(value, "skin")?),
        };
        let animations = parse_array_field(
            entries,
            "",
            "animations",
            "animations",
            MAX_NATIVE_ANIMATIONS,
            NativeAnimation::from_json_value,
        )?;
        let asset = Self {
            version: NATIVE_ASSET_VERSION,
            id,
            name,
            units,
            axes,
            metadata,
            materials,
            mesh,
            skeleton,
            skin,
            animations,
        };
        asset.validate()?;
        Ok(asset)
    }

    /// Serialize to deterministic pretty-printed JSON text.
    pub fn to_json_str(&self) -> Result<String, NativeAssetError> {
        let value = self.to_json_value()?;
        json::to_string_pretty(&value).map_err(NativeAssetError::Json)
    }

    /// Parse strict JSON text into a validated native asset.
    pub fn from_json_str(text: &str) -> Result<Self, NativeAssetError> {
        let value = json::parse(text).map_err(NativeAssetError::Json)?;
        Self::from_json_value(&value)
    }

    /// Build a native asset containing a converted [`MeshAsset`].
    pub fn from_mesh(
        mesh: &MeshAsset,
        asset_id: impl Into<String>,
        name: impl Into<String>,
    ) -> Result<Self, NativeAssetError> {
        let mut asset = Self::new(asset_id, name)?;
        asset.mesh = Some(NativeMesh::from_mesh(mesh, "mesh")?);
        asset.validate()?;
        Ok(asset)
    }

    /// Convert the native mesh section into a runtime [`MeshAsset`].
    pub fn to_mesh(&self) -> Result<MeshAsset, NativeAssetError> {
        let mesh = self
            .mesh
            .as_ref()
            .ok_or_else(|| NativeAssetError::MissingField("mesh".into()))?;
        mesh.to_mesh()
    }

    /// Build a native asset containing a converted [`SkeletonAsset`].
    pub fn from_skeleton(
        skeleton: &SkeletonAsset,
        asset_id: impl Into<String>,
        name: impl Into<String>,
    ) -> Result<Self, NativeAssetError> {
        let mut asset = Self::new(asset_id, name)?;
        asset.skeleton = Some(NativeSkeleton::from_skeleton(skeleton, "skeleton")?);
        asset.validate()?;
        Ok(asset)
    }

    /// Convert the native skeleton section into a runtime [`SkeletonAsset`].
    pub fn to_skeleton(&self) -> Result<SkeletonAsset, NativeAssetError> {
        let skeleton = self
            .skeleton
            .as_ref()
            .ok_or_else(|| NativeAssetError::MissingField("skeleton".into()))?;
        skeleton.to_skeleton()
    }

    /// Build a native asset containing a converted [`AnimationClip`].
    pub fn from_animation(
        clip: &AnimationClip,
        asset_id: impl Into<String>,
        name: impl Into<String>,
        loop_mode: LoopMode,
    ) -> Result<Self, NativeAssetError> {
        let mut asset = Self::new(asset_id, name)?;
        asset
            .animations
            .push(NativeAnimation::from_clip(clip.name(), loop_mode, clip)?);
        asset.validate()?;
        Ok(asset)
    }

    /// Convert the animation at `index` into a runtime [`AnimationClip`].
    pub fn to_animation(&self, index: usize) -> Result<AnimationClip, NativeAssetError> {
        let animation =
            self.animations
                .get(index)
                .ok_or_else(|| NativeAssetError::InvalidValue {
                    path: "animations".into(),
                    reason: format!("анимация с индексом {index} отсутствует"),
                })?;
        animation.to_clip()
    }

    /// Import a parsed [`FbxRig`] into a validated native asset.
    ///
    /// Stable IDs inside the asset are `"mesh"`, `"skeleton"`, and `"skin"`.
    pub fn from_fbx_rig(
        rig: &FbxRig,
        asset_id: impl Into<String>,
        name: impl Into<String>,
    ) -> Result<Self, NativeAssetError> {
        let mut asset = Self::new(asset_id, name)?;
        let mesh = NativeMesh::from_mesh(&rig.mesh, "mesh")?;
        let skeleton = NativeSkeleton::from_skeleton(&rig.skeleton, "skeleton")?;
        let skin = NativeSkin::new(
            "skin",
            mesh.id.clone(),
            skeleton.id.clone(),
            NativeSkinningMode::from_skinning_mode(rig.skinning_mode()),
            rig.weights.clone(),
        )?;
        asset.mesh = Some(mesh);
        asset.skeleton = Some(skeleton);
        asset.skin = Some(skin);
        asset.validate()?;
        Ok(asset)
    }

    /// Parse binary FBX bytes with [`parse_fbx_rig`] and convert the rig.
    pub fn from_fbx_rig_bytes(
        data: &[u8],
        options: MeshImportOptions,
        asset_id: impl Into<String>,
        name: impl Into<String>,
    ) -> Result<Self, NativeAssetError> {
        let rig = parse_fbx_rig(data, options)
            .map_err(|error| NativeAssetError::Fbx(error.to_string()))?;
        Self::from_fbx_rig(&rig, asset_id, name)
    }

    /// Complete offline FBX import: rig + hierarchy + animation clips in one
    /// validated native asset. Runtime code must load the resulting native
    /// asset instead of parsing FBX again.
    pub fn from_fbx_bytes(
        data: &[u8],
        options: MeshImportOptions,
        asset_id: impl Into<String>,
        name: impl Into<String>,
        loop_mode: LoopMode,
    ) -> Result<Self, NativeAssetError> {
        let rig = parse_fbx_rig(data, options)
            .map_err(|error| NativeAssetError::Fbx(error.to_string()))?;
        let mut asset = Self::from_fbx_rig(&rig, asset_id, name)?;
        let animation =
            parse_fbx_animation(data).map_err(|error| NativeAssetError::Fbx(error.to_string()))?;
        let hierarchy =
            parse_fbx_hierarchy(data).map_err(|error| NativeAssetError::Fbx(error.to_string()))?;
        asset.animations = animations_from_fbx(&animation, &hierarchy, &rig.skeleton, loop_mode)?;
        asset.validate()?;
        Ok(asset)
    }

    /// Build a native asset from parsed FBX animation and hierarchy data.
    ///
    /// The skeleton is imported alongside the converted animation clips; pass
    /// the same skeleton used to derive the model-to-joint mapping.
    pub fn from_fbx_animation(
        animation: &FbxAnimation,
        hierarchy: &FbxHierarchy,
        skeleton: &SkeletonAsset,
        asset_id: impl Into<String>,
        name: impl Into<String>,
        loop_mode: LoopMode,
    ) -> Result<Self, NativeAssetError> {
        let mut asset = Self::new(asset_id, name)?;
        asset.skeleton = Some(NativeSkeleton::from_skeleton(skeleton, "skeleton")?);
        asset.animations = animations_from_fbx(animation, hierarchy, skeleton, loop_mode)?;
        asset.validate()?;
        Ok(asset)
    }

    // -----------------------------------------------------------------------
    // OGON bridge (NativeAsset <-> OGON)
    // -----------------------------------------------------------------------

    /// Serializes this asset to a deterministic OGON document.
    pub fn to_ogon(&self) -> Result<crate::ogon::OgonDocument, OgonAssetError> {
        self.validate()
            .map_err(|error| OgonAssetError::Asset(error.to_string()))?;
        to_ogon_document(self)
    }

    /// Serializes this asset to a canonical OGON text.
    pub fn to_ogon_string(&self) -> Result<String, OgonAssetError> {
        let doc = self.to_ogon()?;
        doc.to_ogon().map_err(OgonAssetError::from)
    }

    /// Parses a validated asset from an OGON document.
    pub fn from_ogon(doc: &crate::ogon::OgonDocument) -> Result<Self, OgonAssetError> {
        validate_asset_ogon_metadata(doc)?;
        let parts = collect_asset_parts(doc)?;
        build_native_asset_from_parts(parts)
    }

    /// Parses a validated asset from an OGON string.
    pub fn from_ogon_str(source: &str) -> Result<Self, OgonAssetError> {
        let doc = crate::ogon::OgonDocument::parse(source).map_err(OgonAssetError::from)?;
        Self::from_ogon(&doc)
    }
}
/// Format identifier for the OGON representation of a native asset.
pub const ASSET_OGON_FORMAT: &str = "3tone.native_asset.ogon";
/// Schema identifier for the OGON representation of a native asset.
pub const ASSET_OGON_SCHEMA: &str = "3tone.native_asset.ogon";
/// Schema version for the OGON representation of a native asset.
pub const ASSET_OGON_SCHEMA_VERSION: u64 = 1;

/// Typed error for the `NativeAsset` <-> OGON bridge.
#[derive(Clone, Debug, PartialEq)]
pub enum OgonAssetError {
    /// OGON parser/serializer/model error.
    Ogon(String),
    /// Invalid document format or metadata.
    InvalidFormat(String),
    /// Unsupported format or schema version.
    UnsupportedVersion(String),
    /// Missing required node or field.
    MissingField(String),
    /// Wrong value type or shape.
    WrongType(String),
    /// Duplicate identifier.
    DuplicateId(String),
    /// Invalid value.
    InvalidValue(String),
    /// Invalid reference between entities.
    InvalidReference(String),
    /// Asset validation failed.
    Asset(String),
}

impl fmt::Display for OgonAssetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ogon(reason) => write!(f, "ошибка OGON ассета: {reason}"),
            Self::InvalidFormat(reason) => write!(f, "недопустимый формат OGON ассета: {reason}"),
            Self::UnsupportedVersion(reason) => {
                write!(f, "неподдерживаемая версия OGON ассета: {reason}")
            }
            Self::MissingField(reason) => write!(f, "отсутствует поле OGON ассета: {reason}"),
            Self::WrongType(reason) => write!(f, "неверный тип OGON ассета: {reason}"),
            Self::DuplicateId(reason) => {
                write!(f, "повторяющийся идентификатор OGON ассета: {reason}")
            }
            Self::InvalidValue(reason) => write!(f, "недопустимое значение OGON ассета: {reason}"),
            Self::InvalidReference(reason) => write!(f, "битая ссылка OGON ассета: {reason}"),
            Self::Asset(reason) => write!(f, "ошибка валидации ассета OGON: {reason}"),
        }
    }
}

impl std::error::Error for OgonAssetError {}

impl From<crate::ogon::OgonError> for OgonAssetError {
    fn from(error: crate::ogon::OgonError) -> Self {
        Self::Ogon(error.to_string())
    }
}

impl From<NativeAssetError> for OgonAssetError {
    fn from(error: NativeAssetError) -> Self {
        Self::Asset(error.to_string())
    }
}

fn json_to_ogon_value(value: &Json) -> crate::ogon::OgonValue {
    match value {
        Json::Null => crate::ogon::OgonValue::Null,
        Json::Bool(flag) => crate::ogon::OgonValue::Bool(*flag),
        Json::Number(number) => {
            if number.is_finite()
                && *number == (*number as i64) as f64
                && *number >= i64::MIN as f64
                && *number <= i64::MAX as f64
            {
                crate::ogon::OgonValue::Int(*number as i64)
            } else {
                crate::ogon::OgonValue::Float(*number)
            }
        }
        Json::String(text) => crate::ogon::OgonValue::String(text.clone()),
        Json::Array(items) => {
            crate::ogon::OgonValue::Array(items.iter().map(json_to_ogon_value).collect())
        }
        Json::Object(entries) => {
            let mut map = std::collections::BTreeMap::new();
            for (key, item) in entries {
                map.insert(key.clone(), json_to_ogon_value(item));
            }
            crate::ogon::OgonValue::Object(map)
        }
    }
}

fn ogon_value_to_json(value: &crate::ogon::OgonValue) -> Result<Json, OgonAssetError> {
    match value {
        crate::ogon::OgonValue::Null => Ok(Json::Null),
        crate::ogon::OgonValue::Bool(flag) => Ok(Json::Bool(*flag)),
        crate::ogon::OgonValue::Int(number) => Ok(Json::Number(*number as f64)),
        crate::ogon::OgonValue::Float(number) => {
            if !number.is_finite() {
                return Err(OgonAssetError::InvalidValue(
                    "нечисловое значение (NaN/Inf) в OGON".to_owned(),
                ));
            }
            Ok(Json::Number(*number))
        }
        crate::ogon::OgonValue::String(text) => Ok(Json::String(text.clone())),
        crate::ogon::OgonValue::Ref(_) | crate::ogon::OgonValue::Base64(_) => {
            Err(OgonAssetError::WrongType(
                "ссылка/ref или base64 не поддерживается в ассете OGON".to_owned(),
            ))
        }
        crate::ogon::OgonValue::Array(items) => {
            let mut result = Vec::with_capacity(items.len());
            for item in items {
                result.push(ogon_value_to_json(item)?);
            }
            Ok(Json::Array(result))
        }
        crate::ogon::OgonValue::Object(entries) => {
            let mut result = Vec::with_capacity(entries.len());
            for (key, item) in entries {
                result.push((key.clone(), ogon_value_to_json(item)?));
            }
            Ok(Json::Object(result))
        }
    }
}

fn ogon_expect_string(
    value: &crate::ogon::OgonValue,
    path: &str,
) -> Result<String, OgonAssetError> {
    match value {
        crate::ogon::OgonValue::String(text) => Ok(text.clone()),
        _ => Err(OgonAssetError::WrongType(format!(
            "{path}: ожидается строка"
        ))),
    }
}

fn ogon_value_as_i64(value: &crate::ogon::OgonValue) -> Option<i64> {
    match value {
        crate::ogon::OgonValue::Int(number) => Some(*number),
        crate::ogon::OgonValue::Float(number) if number.is_finite() => Some(*number as i64),
        _ => None,
    }
}

/// Convert FBX animation stacks into native animations.
///
/// Each stack becomes one animation whose ID and clip name are the stack name.
/// Model names in `hierarchy` are matched to skeleton joint names; channels
/// for non-skeleton targets are ignored. Stacks must have exactly one layer
/// (multi-layer blending is deferred to EDITOR-010). Constant unit scaling
/// channels (including Blender's baked `Lcl Scaling = 1`) are ignored because
/// rigid [`Motor`] transforms cannot represent scale; non-unit or animated
/// scaling channels are rejected. Rotation channels are sampled with
/// [`FbxAnimationChannel::sample_euler_motor_at`] using each model's rotation
/// order; translation channels are scaled by the hierarchy unit scale and
/// composed after rotation. Key times are converted to stack-local seconds.
/// FBX linear/cubic interpolation is mapped to [`Interpolation::Nlerp`], while
/// segments whose keys are all [`FbxAnimInterpolation::Step`] use
/// [`Interpolation::Step`].
pub fn animations_from_fbx(
    animation: &FbxAnimation,
    hierarchy: &FbxHierarchy,
    skeleton: &SkeletonAsset,
    loop_mode: LoopMode,
) -> Result<Vec<NativeAnimation>, NativeAssetError> {
    hierarchy
        .global
        .validate()
        .map_err(|error| NativeAssetError::Fbx(error.to_string()))?;
    let unit_scale = f64::from(hierarchy.global.canonical_unit_scale());
    let model_map = fbx_model_map(hierarchy, skeleton)?;
    let mut animations = Vec::with_capacity(animation.stacks.len());
    for (stack_index, stack) in animation.stacks.iter().enumerate() {
        if let Some(native) =
            fbx_stack_animation(stack_index, stack, &model_map, unit_scale, loop_mode)?
        {
            animations.push(native);
        }
    }
    Ok(animations)
}

fn fbx_model_map(
    hierarchy: &FbxHierarchy,
    skeleton: &SkeletonAsset,
) -> Result<BTreeMap<i64, (u16, FbxRotationOrder)>, NativeAssetError> {
    let mut model_map: BTreeMap<i64, (u16, FbxRotationOrder)> = BTreeMap::new();
    for model in &hierarchy.models {
        let Some(joint) = skeleton.find_joint(&model.name) else {
            continue;
        };
        let entry = (joint, model.transform.rotation_order);
        if let Some(previous) = model_map.insert(model.id, entry) {
            if previous.0 != joint {
                return Err(NativeAssetError::InvalidValue {
                    path: "fbx.models".into(),
                    reason: format!(
                        "несколько моделей FBX неоднозначно отображаются на сустав {joint}"
                    ),
                });
            }
        }
    }
    Ok(model_map)
}

fn fbx_stack_animation(
    stack_index: usize,
    stack: &FbxAnimationStack,
    model_map: &BTreeMap<i64, (u16, FbxRotationOrder)>,
    unit_scale: f64,
    loop_mode: LoopMode,
) -> Result<Option<NativeAnimation>, NativeAssetError> {
    if stack.layers.len() != 1 {
        return Err(NativeAssetError::InvalidValue {
            path: format!("fbx.stacks[{stack_index}]"),
            reason: "поддерживаются только однослойные анимационные стеки".into(),
        });
    }
    let per_joint = fbx_collect_channels(stack_index, &stack.layers[0].channels, model_map)?;
    let mut tracks = Vec::with_capacity(per_joint.len());
    for (joint, channels) in per_joint {
        tracks.push(fbx_joint_track(
            stack_index,
            joint,
            &channels,
            stack.local_start_seconds,
            unit_scale,
        )?);
    }
    if tracks.is_empty() {
        return Ok(None);
    }
    let clip = AnimationClip::new(
        stack.name.clone(),
        stack.duration_seconds,
        tracks,
        Vec::new(),
    )
    .map_err(NativeAssetError::InvalidAnimation)?;
    Ok(Some(NativeAnimation::new(
        stack.name.clone(),
        loop_mode,
        clip,
    )?))
}

fn fbx_collect_channels<'a>(
    stack_index: usize,
    channels: &'a [FbxAnimationChannel],
    model_map: &BTreeMap<i64, (u16, FbxRotationOrder)>,
) -> Result<BTreeMap<u16, JointChannels<'a>>, NativeAssetError> {
    let mut per_joint: BTreeMap<u16, JointChannels<'a>> = BTreeMap::new();
    for (channel_index, channel) in channels.iter().enumerate() {
        let Some(&(joint, order)) = model_map.get(&channel.target_model_id) else {
            continue;
        };
        let path = format!("fbx.stacks[{stack_index}].channels[{channel_index}]");
        let entry = per_joint.entry(joint).or_insert(JointChannels {
            order,
            rotation: None,
            translation: None,
        });
        match channel.property {
            FbxAnimationProperty::Rotation => {
                if entry.rotation.replace(channel).is_some() {
                    return Err(NativeAssetError::InvalidValue {
                        path,
                        reason: "повторяющийся канал вращения для сустава".into(),
                    });
                }
            }
            FbxAnimationProperty::Translation => {
                if entry.translation.replace(channel).is_some() {
                    return Err(NativeAssetError::InvalidValue {
                        path,
                        reason: "повторяющийся канал перемещения для сустава".into(),
                    });
                }
            }
            FbxAnimationProperty::Scaling => {
                if fbx_scaling_is_constant_unit(channel) {
                    continue;
                }
                return Err(NativeAssetError::InvalidValue {
                    path,
                    reason: "канал масштаба не представим жёстким Motor".into(),
                });
            }
        }
    }
    Ok(per_joint)
}

/// Blender bakes constant `Lcl Scaling = (1,1,1)` channels into FBX even for
/// rigid rigs. A rigid Motor cannot represent scale, so constant unit scaling
/// is ignored; any non-unit or animated scaling stays rejected.
fn fbx_scaling_is_constant_unit(channel: &FbxAnimationChannel) -> bool {
    if channel.curves.iter().all(Option::is_none) {
        return true;
    }
    channel.curves.iter().flatten().all(|curve| {
        !curve.keys.is_empty()
            && curve
                .keys
                .iter()
                .all(|key| key.value.is_finite() && (key.value - 1.0).abs() <= 1.0e-4)
    })
}

fn fbx_joint_track(
    stack_index: usize,
    joint: u16,
    channels: &JointChannels<'_>,
    local_start_seconds: f64,
    unit_scale: f64,
) -> Result<Track, NativeAssetError> {
    let times = joint_union_ticks(channels);
    if times.is_empty() {
        return Err(NativeAssetError::InvalidValue {
            path: format!("fbx.stacks[{stack_index}]"),
            reason: format!("канал сустава {joint} не содержит ключей"),
        });
    }
    let mut keys = Vec::with_capacity(times.len());
    for ticks in times {
        let time = FbxAnimationCurve::ticks_to_seconds(ticks) - local_start_seconds;
        let rotation = match channels.rotation {
            Some(channel) => channel
                .sample_euler_motor_at(ticks, channels.order)
                .map_err(|error| NativeAssetError::Fbx(error.to_string()))?
                .unwrap_or_else(Motor::identity),
            None => Motor::identity(),
        };
        let translation = match channels.translation {
            Some(channel) => {
                let values = channel
                    .sample_values_at(ticks)
                    .map_err(|error| NativeAssetError::Fbx(error.to_string()))?;
                let x = scale_fbx_translation(values[0], unit_scale, "fbx.translation")?;
                let y = scale_fbx_translation(values[1], unit_scale, "fbx.translation")?;
                let z = scale_fbx_translation(values[2], unit_scale, "fbx.translation")?;
                Motor::translation(x, y, z).map_err(|_| NativeAssetError::InvalidMotor {
                    path: "fbx.translation".into(),
                })?
            }
            None => Motor::identity(),
        };
        let value = translation
            .compose(&rotation)
            .map_err(|_| NativeAssetError::InvalidMotor {
                path: format!("fbx.stacks[{stack_index}].joints[{joint}]"),
            })?;
        keys.push(MotorKey {
            time,
            value,
            interpolation: segment_interpolation(channels, ticks),
        });
    }
    Ok(Track::Motor { joint, keys })
}

struct JointChannels<'a> {
    order: FbxRotationOrder,
    rotation: Option<&'a FbxAnimationChannel>,
    translation: Option<&'a FbxAnimationChannel>,
}

fn joint_union_ticks(channels: &JointChannels<'_>) -> BTreeSet<i64> {
    let mut times = BTreeSet::new();
    for channel in [channels.rotation, channels.translation]
        .into_iter()
        .flatten()
    {
        for curve in channel.curves.iter().flatten() {
            for key in &curve.keys {
                times.insert(key.time_ticks);
            }
        }
    }
    times
}

fn segment_interpolation(channels: &JointChannels<'_>, ticks: i64) -> Interpolation {
    let mut seen = false;
    let mut all_step = true;
    for channel in [channels.rotation, channels.translation]
        .into_iter()
        .flatten()
    {
        for curve in channel.curves.iter().flatten() {
            if let Some(key) = curve.keys.iter().find(|key| key.time_ticks == ticks) {
                seen = true;
                if key.interpolation != FbxAnimInterpolation::Step {
                    all_step = false;
                }
            }
        }
    }
    if seen && all_step {
        Interpolation::Step
    } else {
        Interpolation::Nlerp
    }
}

fn scale_fbx_translation(value: f32, unit_scale: f64, path: &str) -> Result<f32, NativeAssetError> {
    let scaled = f64::from(value) * unit_scale;
    if !scaled.is_finite() || scaled.abs() > f64::from(f32::MAX) {
        return Err(NativeAssetError::InvalidValue {
            path: path.into(),
            reason: "перемещение FBX выходит за диапазон f32".into(),
        });
    }
    Ok(scaled as f32)
}

fn mesh_to_json(mesh: &NativeMesh) -> Result<Json, NativeAssetError> {
    mesh.validate()?;
    let mut object = Json::object();
    insert(&mut object, "id", Json::string(&mesh.id))?;
    let vertices = mesh
        .vertices
        .iter()
        .enumerate()
        .map(|(index, vertex)| {
            let path = format!("mesh.vertices[{index}]");
            Ok(Json::Array(vec![
                number_f32(vertex[0], &path)?,
                number_f32(vertex[1], &path)?,
                number_f32(vertex[2], &path)?,
            ]))
        })
        .collect::<Result<Vec<_>, NativeAssetError>>()?;
    insert(&mut object, "vertices", Json::Array(vertices))?;
    let uvs = mesh
        .uvs
        .iter()
        .enumerate()
        .map(|(index, uv)| {
            let path = format!("mesh.uvs[{index}]");
            Ok(Json::Array(vec![
                number_f32(uv[0], &path)?,
                number_f32(uv[1], &path)?,
            ]))
        })
        .collect::<Result<Vec<_>, NativeAssetError>>()?;
    insert(&mut object, "uvs", Json::Array(uvs))?;
    insert(
        &mut object,
        "normals",
        match &mesh.normals {
            Some(normals) => {
                let values = normals
                    .iter()
                    .enumerate()
                    .map(|(index, normal)| {
                        let path = format!("mesh.normals[{index}]");
                        Ok(Json::Array(vec![
                            number_f32(normal[0], &path)?,
                            number_f32(normal[1], &path)?,
                            number_f32(normal[2], &path)?,
                        ]))
                    })
                    .collect::<Result<Vec<_>, NativeAssetError>>()?;
                Json::Array(values)
            }
            None => Json::Null,
        },
    )?;
    let indices = mesh
        .indices
        .iter()
        .map(|index| number_u64(u64::from(*index), "mesh.indices"))
        .collect::<Result<Vec<_>, _>>()?;
    insert(&mut object, "indices", Json::Array(indices))?;
    let mut submeshes = Vec::with_capacity(mesh.submeshes.len());
    for submesh in &mesh.submeshes {
        let mut entry = Json::object();
        insert(&mut entry, "material", Json::string(&submesh.material))?;
        insert(
            &mut entry,
            "index_start",
            number_u64(u64::from(submesh.index_start), "mesh.submeshes")?,
        )?;
        insert(
            &mut entry,
            "index_count",
            number_u64(u64::from(submesh.index_count), "mesh.submeshes")?,
        )?;
        submeshes.push(entry);
    }
    insert(&mut object, "submeshes", Json::Array(submeshes))?;
    Ok(object)
}

fn mesh_from_json(value: &Json, path: &str) -> Result<NativeMesh, NativeAssetError> {
    let entries = expect_object(value, path)?;
    check_fields(
        entries,
        path,
        &["id", "vertices", "uvs", "normals", "indices", "submeshes"],
    )?;
    let id = read_string(entries, path, "id")?.to_owned();
    let vertices_path = join_path(path, "vertices");
    let vertex_values = expect_array(field(entries, path, "vertices")?, &vertices_path)?;
    ensure_limit("mesh vertices", vertex_values.len(), MAX_NATIVE_VERTICES)?;
    let mut vertices = Vec::with_capacity(vertex_values.len());
    for (index, vertex_value) in vertex_values.iter().enumerate() {
        let vector = read_fixed_f32_array(vertex_value, &format!("{vertices_path}[{index}]"), 3)?;
        vertices.push([vector[0], vector[1], vector[2]]);
    }
    let uvs_path = join_path(path, "uvs");
    let uv_values = expect_array(field(entries, path, "uvs")?, &uvs_path)?;
    if uv_values.len() != vertices.len() {
        return Err(NativeAssetError::InvalidValue {
            path: uvs_path,
            reason: format!(
                "число UV {} не совпадает с числом вершин {}",
                uv_values.len(),
                vertices.len()
            ),
        });
    }
    let mut uvs = Vec::with_capacity(uv_values.len());
    for (index, uv_value) in uv_values.iter().enumerate() {
        let vector = read_fixed_f32_array(uv_value, &format!("{uvs_path}[{index}]"), 2)?;
        uvs.push([vector[0], vector[1]]);
    }
    let normals = mesh_normals_from_json(entries, path, vertices.len())?;
    let indices_path = join_path(path, "indices");
    let index_values = expect_array(field(entries, path, "indices")?, &indices_path)?;
    ensure_limit("mesh indices", index_values.len(), MAX_NATIVE_INDICES)?;
    let mut indices = Vec::with_capacity(index_values.len());
    for (index, index_value) in index_values.iter().enumerate() {
        indices.push(read_u32(index_value, &format!("{indices_path}[{index}]"))?);
    }
    let submeshes = mesh_submeshes_from_json(entries, path)?;
    let mesh = NativeMesh {
        id,
        vertices,
        uvs,
        normals,
        indices,
        submeshes,
    };
    mesh.validate()?;
    Ok(mesh)
}

fn mesh_normals_from_json(
    entries: &[(String, Json)],
    path: &str,
    vertex_count: usize,
) -> Result<Option<Vec<[f32; 3]>>, NativeAssetError> {
    let normals_path = join_path(path, "normals");
    let value = match field(entries, path, "normals")? {
        Json::Null => return Ok(None),
        value => value,
    };
    let normal_values = expect_array(value, &normals_path)?;
    if normal_values.len() != vertex_count {
        return Err(NativeAssetError::InvalidValue {
            path: normals_path,
            reason: format!(
                "число нормалей {} не совпадает с числом вершин {vertex_count}",
                normal_values.len()
            ),
        });
    }
    let mut normals = Vec::with_capacity(normal_values.len());
    for (index, normal_value) in normal_values.iter().enumerate() {
        let vector = read_fixed_f32_array(normal_value, &format!("{normals_path}[{index}]"), 3)?;
        normals.push([vector[0], vector[1], vector[2]]);
    }
    Ok(Some(normals))
}

fn mesh_submeshes_from_json(
    entries: &[(String, Json)],
    path: &str,
) -> Result<Vec<NativeSubmesh>, NativeAssetError> {
    let submeshes_path = join_path(path, "submeshes");
    let submesh_values = expect_array(field(entries, path, "submeshes")?, &submeshes_path)?;
    ensure_limit("mesh submeshes", submesh_values.len(), MAX_NATIVE_SUBMESHES)?;
    let mut submeshes = Vec::with_capacity(submesh_values.len());
    for (index, submesh_value) in submesh_values.iter().enumerate() {
        let entry_path = format!("{submeshes_path}[{index}]");
        let submesh_entries = expect_object(submesh_value, &entry_path)?;
        check_fields(
            submesh_entries,
            &entry_path,
            &["material", "index_start", "index_count"],
        )?;
        submeshes.push(NativeSubmesh {
            material: read_string(submesh_entries, &entry_path, "material")?.to_owned(),
            index_start: read_u32(
                field(submesh_entries, &entry_path, "index_start")?,
                &join_path(&entry_path, "index_start"),
            )?,
            index_count: read_u32(
                field(submesh_entries, &entry_path, "index_count")?,
                &join_path(&entry_path, "index_count"),
            )?,
        });
    }
    Ok(submeshes)
}

fn skeleton_to_json(skeleton: &NativeSkeleton) -> Result<Json, NativeAssetError> {
    skeleton.validate()?;
    let mut object = Json::object();
    insert(&mut object, "id", Json::string(&skeleton.id))?;
    let mut joints = Vec::with_capacity(skeleton.joints.len());
    for (index, joint) in skeleton.joints.iter().enumerate() {
        joints.push(joint.to_json_value(&format!("skeleton.joints[{index}]"))?);
    }
    insert(&mut object, "joints", Json::Array(joints))?;
    Ok(object)
}

fn skeleton_from_json(value: &Json, path: &str) -> Result<NativeSkeleton, NativeAssetError> {
    let entries = expect_object(value, path)?;
    check_fields(entries, path, &["id", "joints"])?;
    let id = read_string(entries, path, "id")?.to_owned();
    let joints_path = join_path(path, "joints");
    let joint_values = expect_array(field(entries, path, "joints")?, &joints_path)?;
    ensure_limit("skeleton joints", joint_values.len(), MAX_NATIVE_JOINTS)?;
    let mut joints = Vec::with_capacity(joint_values.len());
    for (index, joint_value) in joint_values.iter().enumerate() {
        joints.push(NativeJoint::from_json_value(
            joint_value,
            &format!("{joints_path}[{index}]"),
        )?);
    }
    let skeleton = NativeSkeleton { id, joints };
    skeleton.validate()?;
    Ok(skeleton)
}

fn units_from_json(value: &Json, path: &str) -> Result<NativeUnits, NativeAssetError> {
    let entries = expect_object(value, path)?;
    check_fields(entries, path, &["meters_per_unit"])?;
    let units = NativeUnits {
        meters_per_unit: read_f64(
            field(entries, path, "meters_per_unit")?,
            &join_path(path, "meters_per_unit"),
        )?,
    };
    units.validate()?;
    Ok(units)
}

fn axes_from_json(value: &Json, path: &str) -> Result<NativeAxes, NativeAssetError> {
    let entries = expect_object(value, path)?;
    check_fields(entries, path, &["up", "right", "forward"])?;
    let parse_axis_field = |name: &str| -> Result<NativeAxis, NativeAssetError> {
        let text = read_string(entries, path, name)?;
        NativeAxis::parse_exact(text).ok_or_else(|| NativeAssetError::InvalidValue {
            path: join_path(path, name),
            reason: format!("неизвестная ось {text:?}"),
        })
    };
    let axes = NativeAxes {
        up: parse_axis_field("up")?,
        right: parse_axis_field("right")?,
        forward: parse_axis_field("forward")?,
    };
    axes.validate()?;
    Ok(axes)
}

fn metadata_from_json(
    value: &Json,
    path: &str,
) -> Result<BTreeMap<String, String>, NativeAssetError> {
    let entries = expect_object(value, path)?;
    check_duplicate_keys(entries, path)?;
    ensure_limit(
        "metadata entries",
        entries.len(),
        MAX_NATIVE_METADATA_ENTRIES,
    )?;
    let mut metadata = BTreeMap::new();
    for (key, entry_value) in entries {
        let entry_path = join_path(path, key);
        validate_identifier(&entry_path, key, MAX_NATIVE_STRING_LEN)?;
        let text = entry_value
            .as_str()
            .ok_or_else(|| NativeAssetError::InvalidType {
                path: entry_path.clone(),
                expected: "string",
            })?;
        validate_free_string(&entry_path, text, MAX_NATIVE_METADATA_VALUE_LEN)?;
        metadata.insert(key.clone(), text.to_owned());
    }
    Ok(metadata)
}

/// Typed errors returned by native asset validation, conversion, and codecs.
#[derive(Clone, Debug, PartialEq)]
pub enum NativeAssetError {
    /// Underlying strict JSON parser/writer error.
    Json(JsonError),
    /// The document schema version is not [`NATIVE_ASSET_VERSION`].
    UnsupportedVersion(u64),
    /// A required field is absent.
    MissingField(String),
    /// An object contains a field outside the schema.
    UnknownField(String),
    /// A value has the wrong JSON type.
    InvalidType {
        /// Path of the offending value.
        path: String,
        /// Expected JSON type description.
        expected: &'static str,
    },
    /// A value failed range, shape, or consistency validation.
    InvalidValue {
        /// Path of the offending value.
        path: String,
        /// Human-readable reason.
        reason: String,
    },
    /// A configured count or JSON element limit was exceeded.
    LimitExceeded {
        /// Limit name.
        what: &'static str,
        /// Supplied value.
        value: usize,
        /// Maximum allowed value.
        limit: usize,
    },
    /// A numeric value is NaN or infinite.
    NonFinite {
        /// Path of the offending value.
        path: String,
    },
    /// Two entities in one ID namespace share an ID.
    DuplicateId {
        /// Entity namespace.
        kind: &'static str,
        /// Duplicated identifier.
        id: String,
    },
    /// A reference does not resolve to an existing entity.
    BrokenReference {
        /// Referencing field path.
        from: String,
        /// Missing or mismatched target identifier.
        to: String,
    },
    /// Underlying skeleton validation failed.
    InvalidSkeleton(SkeletonError),
    /// Underlying skinning weight validation failed.
    InvalidSkin(SkinningError),
    /// Underlying animation clip validation failed.
    InvalidAnimation(AnimationError),
    /// A motor coefficient array is not a finite valid unit motor.
    InvalidMotor {
        /// Path of the offending motor.
        path: String,
    },
    /// An FBX adapter or FBX sampling operation failed.
    Fbx(String),
}

impl fmt::Display for NativeAssetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json(error) => write!(f, "ошибка JSON нативного ассета: {error}"),
            Self::UnsupportedVersion(version) => {
                write!(
                    f,
                    "версия схемы нативного ассета {version} не поддерживается (ожидается {NATIVE_ASSET_VERSION})"
                )
            }
            Self::MissingField(path) => write!(f, "отсутствует обязательное поле {path}"),
            Self::UnknownField(path) => write!(f, "неизвестное поле {path}"),
            Self::InvalidType { path, expected } => {
                write!(f, "поле {path} имеет неверный тип (ожидается {expected})")
            }
            Self::InvalidValue { path, reason } => {
                write!(f, "недопустимое значение поля {path}: {reason}")
            }
            Self::LimitExceeded { what, value, limit } => {
                write!(f, "превышен лимит {what}: {value} при максимуме {limit}")
            }
            Self::NonFinite { path } => {
                write!(f, "нечисловое значение (NaN/Inf) в поле {path}")
            }
            Self::DuplicateId { kind, id } => {
                write!(f, "повторяющийся идентификатор {id:?} в разделе {kind}")
            }
            Self::BrokenReference { from, to } => {
                write!(f, "битая ссылка {from} -> {to:?}")
            }
            Self::InvalidSkeleton(error) => write!(f, "ошибка скелета: {error}"),
            Self::InvalidSkin(error) => write!(f, "ошибка скиннинга: {error}"),
            Self::InvalidAnimation(error) => write!(f, "ошибка анимации: {error}"),
            Self::InvalidMotor { path } => {
                write!(
                    f,
                    "некорректный мотор (не единичный или вырожденный) в {path}"
                )
            }
            Self::Fbx(message) => write!(f, "ошибка FBX-адаптера: {message}"),
        }
    }
}

impl std::error::Error for NativeAssetError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Json(error) => Some(error),
            Self::InvalidSkeleton(error) => Some(error),
            Self::InvalidSkin(error) => Some(error),
            Self::InvalidAnimation(error) => Some(error),
            _ => None,
        }
    }
}

impl From<JsonError> for NativeAssetError {
    fn from(error: JsonError) -> Self {
        Self::Json(error)
    }
}

impl From<SkeletonError> for NativeAssetError {
    fn from(error: SkeletonError) -> Self {
        Self::InvalidSkeleton(error)
    }
}

impl From<SkinningError> for NativeAssetError {
    fn from(error: SkinningError) -> Self {
        Self::InvalidSkin(error)
    }
}

impl From<AnimationError> for NativeAssetError {
    fn from(error: AnimationError) -> Self {
        Self::InvalidAnimation(error)
    }
}

impl From<GaError> for NativeAssetError {
    fn from(_error: GaError) -> Self {
        Self::InvalidMotor {
            path: "motor".into(),
        }
    }
}

impl From<FbxError> for NativeAssetError {
    fn from(error: FbxError) -> Self {
        Self::Fbx(error.to_string())
    }
}

fn map_asset_error(error: AssetError) -> NativeAssetError {
    NativeAssetError::InvalidValue {
        path: "mesh".into(),
        reason: error.to_string(),
    }
}

fn ensure_limit(what: &'static str, value: usize, limit: usize) -> Result<(), NativeAssetError> {
    if value > limit {
        return Err(NativeAssetError::LimitExceeded { what, value, limit });
    }
    Ok(())
}

fn validate_identifier(path: &str, text: &str, max_chars: usize) -> Result<(), NativeAssetError> {
    if text.trim().is_empty() {
        return Err(NativeAssetError::InvalidValue {
            path: path.to_owned(),
            reason: "идентификатор не должен быть пустым".into(),
        });
    }
    validate_free_string(path, text, max_chars)
}

fn validate_name(path: &str, text: &str, max_chars: usize) -> Result<(), NativeAssetError> {
    if text.trim().is_empty() {
        return Err(NativeAssetError::InvalidValue {
            path: path.to_owned(),
            reason: "имя не должно быть пустым".into(),
        });
    }
    validate_free_string(path, text, max_chars)
}

fn validate_free_string(path: &str, text: &str, max_chars: usize) -> Result<(), NativeAssetError> {
    let len = text.chars().count();
    if len > max_chars {
        return Err(NativeAssetError::InvalidValue {
            path: path.to_owned(),
            reason: format!("длина строки {len} превышает максимум {max_chars}"),
        });
    }
    if text.chars().any(char::is_control) {
        return Err(NativeAssetError::InvalidValue {
            path: path.to_owned(),
            reason: "строка содержит управляющие символы".into(),
        });
    }
    Ok(())
}

fn ensure_vec_finite<const N: usize>(
    path: &str,
    index: usize,
    values: &[f32; N],
) -> Result<(), NativeAssetError> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(NativeAssetError::NonFinite {
            path: format!("{path}[{index}]"),
        });
    }
    Ok(())
}

fn join_path(parent: &str, child: &str) -> String {
    if parent.is_empty() {
        child.to_owned()
    } else {
        format!("{parent}.{child}")
    }
}

fn expect_object<'a>(
    value: &'a Json,
    path: &str,
) -> Result<&'a [(String, Json)], NativeAssetError> {
    value
        .as_object()
        .ok_or_else(|| NativeAssetError::InvalidType {
            path: path.to_owned(),
            expected: "object",
        })
}

fn expect_array<'a>(value: &'a Json, path: &str) -> Result<&'a [Json], NativeAssetError> {
    value
        .as_array()
        .ok_or_else(|| NativeAssetError::InvalidType {
            path: path.to_owned(),
            expected: "array",
        })
}

fn check_fields(
    entries: &[(String, Json)],
    path: &str,
    allowed: &[&str],
) -> Result<(), NativeAssetError> {
    check_duplicate_keys(entries, path)?;
    for (key, _) in entries {
        if !allowed.contains(&key.as_str()) {
            return Err(NativeAssetError::UnknownField(join_path(path, key)));
        }
    }
    Ok(())
}

fn check_duplicate_keys(entries: &[(String, Json)], path: &str) -> Result<(), NativeAssetError> {
    for (index, (key, _)) in entries.iter().enumerate() {
        if entries[..index].iter().any(|(existing, _)| existing == key) {
            return Err(NativeAssetError::InvalidValue {
                path: join_path(path, key),
                reason: "повторяющийся ключ объекта".into(),
            });
        }
    }
    Ok(())
}

fn field<'a>(
    entries: &'a [(String, Json)],
    path: &str,
    key: &str,
) -> Result<&'a Json, NativeAssetError> {
    entries
        .iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value)
        .ok_or_else(|| NativeAssetError::MissingField(join_path(path, key)))
}

fn read_string<'a>(
    entries: &'a [(String, Json)],
    path: &str,
    key: &str,
) -> Result<&'a str, NativeAssetError> {
    let value = field(entries, path, key)?;
    value.as_str().ok_or_else(|| NativeAssetError::InvalidType {
        path: join_path(path, key),
        expected: "string",
    })
}

fn read_bool(entries: &[(String, Json)], path: &str, key: &str) -> Result<bool, NativeAssetError> {
    match field(entries, path, key)? {
        Json::Bool(value) => Ok(*value),
        _ => Err(NativeAssetError::InvalidType {
            path: join_path(path, key),
            expected: "boolean",
        }),
    }
}

fn read_f64(value: &Json, path: &str) -> Result<f64, NativeAssetError> {
    match value {
        Json::Number(number) if number.is_finite() => Ok(*number),
        Json::Number(_) => Err(NativeAssetError::NonFinite {
            path: path.to_owned(),
        }),
        _ => Err(NativeAssetError::InvalidType {
            path: path.to_owned(),
            expected: "number",
        }),
    }
}

fn read_f32(value: &Json, path: &str) -> Result<f32, NativeAssetError> {
    let number = read_f64(value, path)?;
    if number.abs() > f64::from(f32::MAX) {
        return Err(NativeAssetError::InvalidValue {
            path: path.to_owned(),
            reason: "число вне диапазона f32".into(),
        });
    }
    let converted = number as f32;
    if !converted.is_finite() {
        return Err(NativeAssetError::NonFinite {
            path: path.to_owned(),
        });
    }
    Ok(converted)
}

fn read_u64(value: &Json, path: &str) -> Result<u64, NativeAssetError> {
    let number = read_f64(value, path)?;
    if number < 0.0 || number.fract() != 0.0 || number > MAX_JSON_SAFE_INTEGER as f64 {
        return Err(NativeAssetError::InvalidValue {
            path: path.to_owned(),
            reason: "ожидается точное неотрицательное целое в диапазоне JSON".into(),
        });
    }
    Ok(number as u64)
}

fn read_u32(value: &Json, path: &str) -> Result<u32, NativeAssetError> {
    let number = read_u64(value, path)?;
    u32::try_from(number).map_err(|_| NativeAssetError::InvalidValue {
        path: path.to_owned(),
        reason: "целое вне диапазона u32".into(),
    })
}

fn read_u16(value: &Json, path: &str) -> Result<u16, NativeAssetError> {
    let number = read_u64(value, path)?;
    u16::try_from(number).map_err(|_| NativeAssetError::InvalidValue {
        path: path.to_owned(),
        reason: "целое вне диапазона u16".into(),
    })
}

fn number_f64(value: f64, path: &str) -> Result<Json, NativeAssetError> {
    if !value.is_finite() {
        return Err(NativeAssetError::NonFinite {
            path: path.to_owned(),
        });
    }
    Json::number(value).map_err(NativeAssetError::Json)
}

fn number_f32(value: f32, path: &str) -> Result<Json, NativeAssetError> {
    if !value.is_finite() {
        return Err(NativeAssetError::NonFinite {
            path: path.to_owned(),
        });
    }
    Json::number(f64::from(value)).map_err(NativeAssetError::Json)
}

fn number_u64(value: u64, path: &str) -> Result<Json, NativeAssetError> {
    if value > MAX_JSON_SAFE_INTEGER {
        return Err(NativeAssetError::InvalidValue {
            path: path.to_owned(),
            reason: "целое превышает точный диапазон JSON".into(),
        });
    }
    Json::number(value as f64).map_err(NativeAssetError::Json)
}

fn insert(object: &mut Json, key: &str, value: Json) -> Result<(), NativeAssetError> {
    object.insert(key, value).map_err(NativeAssetError::Json)
}

fn motor_to_json(motor: &Motor, path: &str) -> Result<Json, NativeAssetError> {
    let mut values = Vec::with_capacity(16);
    for &coefficient in motor.coefficients() {
        values.push(number_f32(coefficient, path)?);
    }
    Ok(Json::Array(values))
}

fn motor_from_json(value: &Json, path: &str) -> Result<Motor, NativeAssetError> {
    let items = expect_array(value, path)?;
    if items.len() != 16 {
        return Err(NativeAssetError::InvalidValue {
            path: path.to_owned(),
            reason: format!(
                "мотор должен содержать 16 коэффициентов, получено {}",
                items.len()
            ),
        });
    }
    let mut coefficients = [0.0_f32; 16];
    for (index, item) in items.iter().enumerate() {
        coefficients[index] = read_f32(item, &format!("{path}[{index}]"))?;
    }
    Motor::from_coefficients(coefficients).map_err(|_| NativeAssetError::InvalidMotor {
        path: path.to_owned(),
    })
}

fn vec3_to_json(values: [f32; 3], path: &str) -> Result<Json, NativeAssetError> {
    Ok(Json::Array(vec![
        number_f32(values[0], path)?,
        number_f32(values[1], path)?,
        number_f32(values[2], path)?,
    ]))
}

fn read_fixed_f32_array(
    value: &Json,
    path: &str,
    expected_len: usize,
) -> Result<Vec<f32>, NativeAssetError> {
    let items = expect_array(value, path)?;
    if items.len() != expected_len {
        return Err(NativeAssetError::InvalidValue {
            path: path.to_owned(),
            reason: format!("ожидается {expected_len} чисел, получено {}", items.len()),
        });
    }
    let mut result = Vec::with_capacity(expected_len);
    for (index, item) in items.iter().enumerate() {
        result.push(read_f32(item, &format!("{path}[{index}]"))?);
    }
    Ok(result)
}

fn read_vec3(
    entries: &[(String, Json)],
    path: &str,
    key: &str,
) -> Result<[f32; 3], NativeAssetError> {
    let key_path = join_path(path, key);
    let values = read_fixed_f32_array(field(entries, path, key)?, &key_path, 3)?;
    Ok([values[0], values[1], values[2]])
}

fn parse_array_field<T>(
    entries: &[(String, Json)],
    object_path: &str,
    key: &str,
    what: &'static str,
    limit: usize,
    mut parse: impl FnMut(&Json, &str) -> Result<T, NativeAssetError>,
) -> Result<Vec<T>, NativeAssetError> {
    let path = join_path(object_path, key);
    let values = expect_array(field(entries, object_path, key)?, &path)?;
    ensure_limit(what, values.len(), limit)?;
    let mut result = Vec::with_capacity(values.len());
    for (index, value) in values.iter().enumerate() {
        result.push(parse(value, &format!("{path}[{index}]"))?);
    }
    Ok(result)
}

fn count_json_elements(value: &Json, limit: usize) -> Result<usize, NativeAssetError> {
    let mut stack = vec![value];
    let mut count = 0_usize;
    while let Some(current) = stack.pop() {
        count = count
            .checked_add(1)
            .ok_or(NativeAssetError::LimitExceeded {
                what: "json elements",
                value: usize::MAX,
                limit,
            })?;
        if count > limit {
            return Err(NativeAssetError::LimitExceeded {
                what: "json elements",
                value: count,
                limit,
            });
        }
        match current {
            Json::Array(items) => stack.extend(items.iter()),
            Json::Object(entries) => stack.extend(entries.iter().map(|(_, value)| value)),
            _ => {}
        }
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::{MeshAsset, Vertex3};
    use crate::fbx::{
        FbxAnimAxis, FbxAnimInterpolation, FbxAnimKey, FbxAnimation, FbxAnimationChannel,
        FbxAnimationCurve, FbxAnimationLayer, FbxAnimationProperty, FbxAnimationStack,
        FbxGlobalSettings, FbxHierarchy, FbxModel, FbxSkinningType, FbxTransform,
        FBX_KTIME_TICKS_PER_SECOND,
    };
    use crate::fbx_rig::{FbxClusterTransformConvention, FbxRig, FbxRigReport};
    use crate::skeleton::{JointLimits, RestJoint, SkeletonAsset};
    use crate::skinning::{SkinWeights, SkinningMode};

    struct FullFixture {
        asset: NativeAsset,
        mesh: MeshAsset,
        skeleton: SkeletonAsset,
        clip: AnimationClip,
    }

    #[test]
    fn updated_limits_boundaries_symbolic() {
        // String/id length: max passes, max+1 fails.
        let max_name = "n".repeat(MAX_NATIVE_STRING_LEN);
        let asset = NativeAsset::new("id-ok", max_name.as_str()).unwrap();
        assert_eq!(asset.name.len(), MAX_NATIVE_STRING_LEN);
        assert!(NativeAsset::new("x".repeat(MAX_NATIVE_STRING_LEN + 1), "name").is_err());

        // Metadata value length: max passes, max+1 fails.
        let mut meta_ok = NativeAsset::new("id", "name").unwrap();
        let max_value = "v".repeat(MAX_NATIVE_METADATA_VALUE_LEN);
        meta_ok.metadata.insert("k".to_owned(), max_value.clone());
        meta_ok.validate().unwrap();
        assert_eq!(
            meta_ok.metadata.get("k").map(String::len),
            Some(MAX_NATIVE_METADATA_VALUE_LEN)
        );
        let mut meta_bad = NativeAsset::new("id", "name").unwrap();
        meta_bad.metadata.insert(
            "k".to_owned(),
            "v".repeat(MAX_NATIVE_METADATA_VALUE_LEN + 1),
        );
        let err = meta_bad.validate().unwrap_err();
        assert!(matches!(
            err,
            NativeAssetError::InvalidValue { ref path, .. } if path == "metadata.k"
        ));

        // Metadata entries limit: max+1 fails.
        let mut meta_many = NativeAsset::new("id", "name").unwrap();
        for i in 0..=MAX_NATIVE_METADATA_ENTRIES {
            meta_many.metadata.insert(format!("k{i}"), "v".to_owned());
        }
        let err = meta_many.validate().unwrap_err();
        assert!(matches!(
            err,
            NativeAssetError::LimitExceeded {
                what: "metadata entries",
                ..
            }
        ));

        // Material params/textures limits.
        let mut mat = NativeMaterial {
            id: "m".to_owned(),
            name: "mat".to_owned(),
            shader: None,
            parameters: BTreeMap::new(),
            textures: BTreeMap::new(),
        };
        for i in 0..MAX_NATIVE_MATERIAL_PARAMETERS {
            mat.parameters.insert(format!("p{i}"), 1.0);
        }
        mat.validate().unwrap();
        mat.parameters.insert("p_over".to_owned(), 1.0);
        assert!(matches!(
            mat.validate().unwrap_err(),
            NativeAssetError::LimitExceeded {
                what: "material parameters",
                ..
            }
        ));
        mat.parameters.remove("p_over");

        for i in 0..MAX_NATIVE_MATERIAL_TEXTURES {
            mat.textures.insert(format!("t{i}"), format!("tex{i}"));
        }
        mat.validate().unwrap();
        mat.textures.insert("t_over".to_owned(), "tex".to_owned());
        assert!(matches!(
            mat.validate().unwrap_err(),
            NativeAssetError::LimitExceeded {
                what: "material textures",
                ..
            }
        ));

        // Constants raised as specified.
        assert_eq!(MAX_NATIVE_ANIMATIONS, 512);
        assert_eq!(MAX_NATIVE_MATERIALS, 1_024);
        assert_eq!(MAX_NATIVE_SUBMESHES, 4_096);
        assert_eq!(MAX_NATIVE_METADATA_ENTRIES, 1_024);
        assert_eq!(MAX_NATIVE_MATERIAL_PARAMETERS, 256);
        assert_eq!(MAX_NATIVE_MATERIAL_TEXTURES, 64);
        assert_eq!(MAX_NATIVE_STRING_LEN, 256);
        assert_eq!(MAX_NATIVE_METADATA_VALUE_LEN, 2_048);
    }

    fn identity_joint(name: &str) -> NativeJoint {
        let motor = Motor::identity();
        NativeJoint {
            name: name.to_owned(),
            parent: None,
            rest_local: motor,
            bind_world: motor,
            inv_bind: motor,
            deform: true,
            socket: false,
            limits: JointLimits::default(),
        }
    }

    fn minimal_mesh() -> MeshAsset {
        MeshAsset::new(
            vec![
                Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0]),
                Vertex3::new([1.0, 0.0, 0.0], [1.0, 0.0]),
                Vertex3::new([0.0, 1.0, 0.0], [0.0, 1.0]),
            ],
            vec![0, 1, 2],
        )
        .expect("minimal mesh")
    }

    fn minimal_asset() -> NativeAsset {
        let mut asset =
            NativeAsset::from_mesh(&minimal_mesh(), "minimal", "Minimal").expect("asset");
        asset.metadata.insert("b".into(), "second".into());
        asset.metadata.insert("a".into(), "first".into());
        asset
    }

    fn full_skeleton() -> SkeletonAsset {
        let limits = JointLimits {
            min_euler: [-45.0, -30.0, -15.0],
            max_euler: [45.0, 30.0, 15.0],
            min_trans: [-1.0, -2.0, -3.0],
            max_trans: [1.0, 2.0, 3.0],
            enabled: true,
        };
        SkeletonAsset::from_rest_pose(vec![
            RestJoint {
                name: "root".into(),
                parent: None,
                rest_local: Motor::identity(),
                deform: false,
                socket: true,
                limits: JointLimits::default(),
            },
            RestJoint {
                name: "spine".into(),
                parent: Some(0),
                rest_local: Motor::rotation([0.0, 1.0, 0.0], 0.5).expect("rotation"),
                deform: true,
                socket: false,
                limits,
            },
            RestJoint {
                name: "hand".into(),
                parent: Some(1),
                rest_local: Motor::translation(0.25, 0.5, -0.75).expect("translation"),
                deform: true,
                socket: false,
                limits: JointLimits::default(),
            },
        ])
        .expect("skeleton")
    }

    fn full_clip() -> AnimationClip {
        AnimationClip::new(
            "Idle",
            1.0,
            vec![
                Track::Motor {
                    joint: 0,
                    keys: vec![
                        MotorKey {
                            time: 0.0,
                            value: Motor::identity(),
                            interpolation: Interpolation::Step,
                        },
                        MotorKey {
                            time: 0.5,
                            value: Motor::translation(0.0, 0.25, 0.0).expect("motor"),
                            interpolation: Interpolation::Nlerp,
                        },
                        MotorKey {
                            time: 1.0,
                            value: Motor::rotation([1.0, 0.0, 0.0], 0.25).expect("motor"),
                            interpolation: Interpolation::Slerp,
                        },
                    ],
                },
                Track::Scalar {
                    target: 1,
                    keys: vec![
                        ScalarKey {
                            time: 0.0,
                            value: 0.0,
                            interpolation: Interpolation::Linear,
                        },
                        ScalarKey {
                            time: 1.0,
                            value: 1.0,
                            interpolation: Interpolation::Linear,
                        },
                    ],
                },
            ],
            vec![
                EventMarker { time: 0.25, id: 7 },
                EventMarker { time: 0.75, id: 8 },
            ],
        )
        .expect("clip")
    }

    fn full_fixture() -> FullFixture {
        let mesh = MeshAsset::new(
            vec![
                Vertex3::new([-1.0, -1.0, 0.0], [0.0, 1.0]),
                Vertex3::new([1.0, -1.0, 0.0], [1.0, 1.0]),
                Vertex3::new([1.0, 1.0, 0.0], [1.0, 0.0]),
                Vertex3::new([-1.0, 1.0, 0.0], [0.0, 0.0]),
            ],
            vec![0, 1, 2, 0, 2, 3],
        )
        .expect("quad mesh")
        .with_normals(vec![[0.0, 0.0, 1.0]; 4])
        .expect("normals");
        let skeleton = full_skeleton();
        let weights = vec![
            SkinWeights::rigid(0),
            SkinWeights::canonicalize(&[(0, 0.5), (1, 0.5)]).expect("weights"),
            SkinWeights::canonicalize(&[(1, 0.75), (2, 0.25)]).expect("weights"),
            SkinWeights::rigid(2),
        ];
        let clip = full_clip();
        let mut asset = NativeAsset::new("cat_rig", "Cat Rig").expect("asset");
        asset.units = NativeUnits {
            meters_per_unit: 0.01,
        };
        asset.metadata.insert("author".into(), "3Tone".into());
        asset.metadata.insert("source".into(), "native".into());

        let mut body = NativeMaterial {
            id: "mat_body".into(),
            name: "Body".into(),
            shader: Some("lit".into()),
            parameters: BTreeMap::new(),
            textures: BTreeMap::new(),
        };
        body.parameters.insert("metallic".into(), 0.1);
        body.parameters.insert("roughness".into(), 0.4);
        body.textures.insert("albedo".into(), "cat_albedo".into());
        let eye = NativeMaterial {
            id: "mat_eye".into(),
            name: "Eye".into(),
            shader: None,
            parameters: BTreeMap::from([("emissive".into(), 2.0_f32)]),
            textures: BTreeMap::new(),
        };
        asset.materials = vec![body, eye];

        let mut native_mesh = NativeMesh::from_mesh(&mesh, "mesh").expect("native mesh");
        native_mesh.submeshes = vec![NativeSubmesh {
            material: "mat_body".into(),
            index_start: 0,
            index_count: 6,
        }];
        asset.mesh = Some(native_mesh);
        asset.skeleton =
            Some(NativeSkeleton::from_skeleton(&skeleton, "skeleton").expect("skeleton"));
        asset.skin = Some(
            NativeSkin::new(
                "skin",
                "mesh",
                "skeleton",
                NativeSkinningMode::DualQuaternion,
                weights,
            )
            .expect("skin"),
        );
        asset
            .animations
            .push(NativeAnimation::from_clip("idle", LoopMode::Loop, &clip).expect("animation"));
        asset.validate().expect("valid full asset");

        FullFixture {
            asset,
            mesh,
            skeleton,
            clip,
        }
    }

    fn object_entries_mut(value: &mut Json) -> &mut Vec<(String, Json)> {
        match value {
            Json::Object(entries) => entries,
            other => panic!("expected object, got {other:?}"),
        }
    }

    fn array_items_mut(value: &mut Json) -> &mut Vec<Json> {
        match value {
            Json::Array(items) => items,
            other => panic!("expected array, got {other:?}"),
        }
    }

    fn field_mut<'a>(value: &'a mut Json, key: &str) -> &'a mut Json {
        object_entries_mut(value)
            .iter_mut()
            .find(|(name, _)| name == key)
            .map_or_else(|| panic!("missing field {key}"), |(_, value)| value)
    }

    fn set_field(value: &mut Json, key: &str, new_value: Json) {
        let entries = object_entries_mut(value);
        let entry = entries
            .iter_mut()
            .find(|(name, _)| name == key)
            .unwrap_or_else(|| panic!("missing field {key}"));
        entry.1 = new_value;
    }

    fn remove_field(value: &mut Json, key: &str) {
        let entries = object_entries_mut(value);
        let index = entries
            .iter()
            .position(|(name, _)| name == key)
            .unwrap_or_else(|| panic!("missing field {key}"));
        entries.remove(index);
    }

    fn add_field(value: &mut Json, key: &str, field_value: Json) {
        object_entries_mut(value).push((key.to_owned(), field_value));
    }

    fn synthetic_rig() -> FbxRig {
        let mesh = minimal_mesh();
        let skeleton = SkeletonAsset::from_rest_pose(vec![
            RestJoint {
                name: "root".into(),
                parent: None,
                rest_local: Motor::identity(),
                deform: true,
                socket: false,
                limits: JointLimits::default(),
            },
            RestJoint {
                name: "spine".into(),
                parent: Some(0),
                rest_local: Motor::translation(0.0, 1.0, 0.0).expect("translation"),
                deform: true,
                socket: false,
                limits: JointLimits::default(),
            },
        ])
        .expect("rig skeleton");
        let weights = vec![
            SkinWeights::rigid(0),
            SkinWeights::canonicalize(&[(0, 0.25), (1, 0.75)]).expect("weights"),
            SkinWeights::rigid(1),
        ];
        let report = FbxRigReport {
            vertices: 3,
            control_points: 3,
            joints: 2,
            clusters: 2,
            weighted_clusters: 2,
            deform_joints: 2,
            influences: 3,
            max_influences: 2,
            covered_vertices: 3,
            bind_check_max_error: 0.0,
            target_bind_max_error: 0.0,
            weight_sum_max_error: 0.0,
            skinning_type: FbxSkinningType::DualQuaternion,
            transform_convention: FbxClusterTransformConvention::BoneSpace,
            cluster_joints: vec![0, 1],
        };
        FbxRig {
            mesh,
            skeleton,
            weights,
            mesh_bind_motor: Motor::identity(),
            skinning_type: FbxSkinningType::DualQuaternion,
            report,
        }
    }

    fn fbx_curve(
        axis: FbxAnimAxis,
        keys: Vec<(i64, f32, FbxAnimInterpolation)>,
    ) -> FbxAnimationCurve {
        FbxAnimationCurve {
            axis,
            default: 0.0,
            keys: keys
                .into_iter()
                .map(|(time_ticks, value, interpolation)| FbxAnimKey {
                    time_ticks,
                    time_seconds: time_ticks as f64 / FBX_KTIME_TICKS_PER_SECOND as f64,
                    value,
                    interpolation,
                })
                .collect(),
        }
    }

    fn synthetic_animation() -> (FbxAnimation, FbxHierarchy, SkeletonAsset) {
        let skeleton = SkeletonAsset::from_rest_pose(vec![
            RestJoint {
                name: "root".into(),
                parent: None,
                rest_local: Motor::identity(),
                deform: true,
                socket: false,
                limits: JointLimits::default(),
            },
            RestJoint {
                name: "spine".into(),
                parent: Some(0),
                rest_local: Motor::translation(0.0, 1.0, 0.0).expect("translation"),
                deform: true,
                socket: false,
                limits: JointLimits::default(),
            },
        ])
        .expect("skeleton");
        let hierarchy = FbxHierarchy {
            global: FbxGlobalSettings::default(),
            models: vec![
                FbxModel {
                    id: 10,
                    name: "root".into(),
                    subtype: "LimbNode".into(),
                    parent: None,
                    transform: FbxTransform::default(),
                },
                FbxModel {
                    id: 11,
                    name: "spine".into(),
                    subtype: "LimbNode".into(),
                    parent: Some(10),
                    transform: FbxTransform::default(),
                },
            ],
        };
        let end = FBX_KTIME_TICKS_PER_SECOND;
        let rotation = FbxAnimationChannel {
            target_model_id: 10,
            property: FbxAnimationProperty::Rotation,
            curves: [
                Some(fbx_curve(
                    FbxAnimAxis::X,
                    vec![
                        (0, 0.0, FbxAnimInterpolation::Linear),
                        (end, 90.0, FbxAnimInterpolation::Linear),
                    ],
                )),
                None,
                None,
            ],
        };
        let translation = FbxAnimationChannel {
            target_model_id: 10,
            property: FbxAnimationProperty::Translation,
            curves: [
                Some(fbx_curve(
                    FbxAnimAxis::X,
                    vec![
                        (0, 0.0, FbxAnimInterpolation::Linear),
                        (end, 2.0, FbxAnimInterpolation::Linear),
                    ],
                )),
                None,
                None,
            ],
        };
        let layer = FbxAnimationLayer {
            name: "Base".into(),
            channels: vec![rotation, translation],
        };
        let stack = FbxAnimationStack {
            name: "Take1".into(),
            layers: vec![layer],
            local_start_seconds: 0.0,
            local_stop_seconds: 1.0,
            duration_seconds: 1.0,
        };
        (
            FbxAnimation {
                stacks: vec![stack],
                warnings: Vec::new(),
            },
            hierarchy,
            skeleton,
        )
    }

    fn json_number_list(values: &[f64]) -> Json {
        Json::Array(values.iter().map(|value| Json::Number(*value)).collect())
    }

    #[test]
    fn round_trip_minimal_asset_is_byte_stable_and_ordered() {
        let asset = minimal_asset();
        let first = asset.to_json_str().expect("serialize");
        let parsed = NativeAsset::from_json_str(&first).expect("parse");
        assert_eq!(parsed, asset);
        assert_eq!(parsed.to_json_str().expect("reserialize"), first);
        assert_eq!(
            NativeAsset::from_json_value(&asset.to_json_value().expect("value"))
                .expect("parse value"),
            asset
        );

        let fields = [
            "\"schema_version\"",
            "\"id\"",
            "\"name\"",
            "\"units\"",
            "\"axes\"",
            "\"metadata\"",
            "\"materials\"",
            "\"mesh\"",
            "\"skeleton\"",
            "\"skin\"",
            "\"animations\"",
        ];
        let positions = fields
            .iter()
            .map(|field| first.find(field).expect("field present"))
            .collect::<Vec<_>>();
        assert!(positions.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(
            first.find("\"a\": \"first\"").expect("metadata a")
                < first.find("\"b\": \"second\"").expect("metadata b")
        );
        assert!(first.contains("\"schema_version\": 1"));
        assert!(first.contains("\"up\": \"+Y\""));
        assert!(first.contains("\"forward\": \"-Z\""));
    }

    #[test]
    fn round_trip_full_asset_preserves_all_sections() {
        let fixture = full_fixture();
        let text = fixture.asset.to_json_str().expect("serialize");
        let restored = NativeAsset::from_json_str(&text).expect("parse");
        assert_eq!(restored, fixture.asset);
        assert_eq!(restored.to_json_str().expect("serialize again"), text);
        assert_eq!(restored.version(), NATIVE_ASSET_VERSION);

        let mesh = restored.to_mesh().expect("to mesh");
        assert_eq!(mesh, fixture.mesh);
        let skeleton = restored.to_skeleton().expect("to skeleton");
        assert_eq!(skeleton, fixture.skeleton);
        let clip = restored.to_animation(0).expect("to clip");
        assert_eq!(clip, fixture.clip);
        assert_eq!(restored.animations[0].loop_mode, LoopMode::Loop);

        let skin = restored.skin.as_ref().expect("skin");
        assert_eq!(skin.mode, NativeSkinningMode::DualQuaternion);
        assert_eq!(skin.mode.to_skinning_mode(), SkinningMode::DualQuaternion);
        let instance = skin
            .to_skin_instance_for_mesh(&mesh, &skeleton)
            .expect("skin instance");
        assert_eq!(instance.joint_count(), skeleton.len());
        assert_eq!(instance.capacity(), mesh.vertices.len());
        assert_eq!(instance.vertex_count(), mesh.vertices.len());
    }

    #[test]
    fn rejects_version_missing_unknown_and_duplicate_fields() {
        let asset = minimal_asset();
        let mut value = asset.to_json_value().expect("value");

        set_field(&mut value, "schema_version", Json::Number(999.0));
        assert_eq!(
            NativeAsset::from_json_value(&value),
            Err(NativeAssetError::UnsupportedVersion(999))
        );

        let mut missing = asset.to_json_value().expect("value");
        remove_field(&mut missing, "schema_version");
        assert_eq!(
            NativeAsset::from_json_value(&missing),
            Err(NativeAssetError::MissingField(
                "asset.schema_version".into()
            ))
        );

        let mut unknown = asset.to_json_value().expect("value");
        add_field(&mut unknown, "extra", Json::Bool(true));
        assert_eq!(
            NativeAsset::from_json_value(&unknown),
            Err(NativeAssetError::UnknownField("asset.extra".into()))
        );

        let mut nested_unknown = asset.to_json_value().expect("value");
        add_field(field_mut(&mut nested_unknown, "mesh"), "extra", Json::Null);
        assert_eq!(
            NativeAsset::from_json_value(&nested_unknown),
            Err(NativeAssetError::UnknownField("mesh.extra".into()))
        );

        let mut duplicate = asset.to_json_value().expect("value");
        add_field(&mut duplicate, "id", Json::string("duplicate"));
        assert!(matches!(
            NativeAsset::from_json_value(&duplicate),
            Err(NativeAssetError::InvalidValue { path, .. }) if path == "asset.id"
        ));

        let raw = asset.to_json_str().expect("text").replacen(
            "\"id\": \"minimal\",",
            "\"id\": \"minimal\",\n    \"id\": \"other\",",
            1,
        );
        assert_eq!(
            NativeAsset::from_json_str(&raw),
            Err(NativeAssetError::Json(JsonError::DuplicateKey))
        );
    }

    #[test]
    fn rejects_wrong_types_shapes_and_invalid_enums() {
        let asset = minimal_asset();

        let mut wrong_id = asset.to_json_value().expect("value");
        set_field(&mut wrong_id, "id", Json::Number(7.0));
        assert_eq!(
            NativeAsset::from_json_value(&wrong_id),
            Err(NativeAssetError::InvalidType {
                path: "asset.id".into(),
                expected: "string",
            })
        );

        let mut wrong_version = asset.to_json_value().expect("value");
        set_field(&mut wrong_version, "schema_version", Json::string("1"));
        assert!(matches!(
            NativeAsset::from_json_value(&wrong_version),
            Err(NativeAssetError::InvalidType { path, expected })
                if path == "schema_version" && expected == "number"
        ));

        let mut wrong_boolean = asset.to_json_value().expect("value");
        set_field(
            field_mut(&mut wrong_boolean, "mesh"),
            "id",
            Json::Bool(true),
        );
        assert!(matches!(
            NativeAsset::from_json_value(&wrong_boolean),
            Err(NativeAssetError::InvalidType { path, expected })
                if path == "mesh.id" && expected == "string"
        ));

        let mut wrong_uv = asset.to_json_value().expect("value");
        array_items_mut(field_mut(field_mut(&mut wrong_uv, "mesh"), "uvs")).pop();
        assert!(matches!(
            NativeAsset::from_json_value(&wrong_uv),
            Err(NativeAssetError::InvalidValue { path, .. }) if path == "mesh.uvs"
        ));

        let mut wrong_index = asset.to_json_value().expect("value");
        array_items_mut(field_mut(field_mut(&mut wrong_index, "mesh"), "indices"))
            .push(Json::Number(99.0));
        assert!(matches!(
            NativeAsset::from_json_value(&wrong_index),
            Err(NativeAssetError::InvalidValue { path, .. })
                if path.starts_with("mesh.indices[")
        ));

        let fixture = full_fixture();
        let mut skeleton_asset = fixture.asset.to_json_value().expect("value");
        let joints = array_items_mut(field_mut(
            field_mut(&mut skeleton_asset, "skeleton"),
            "joints",
        ));
        set_field(&mut joints[0], "rest_local", json_number_list(&[1.0; 15]));
        assert!(matches!(
            NativeAsset::from_json_value(&skeleton_asset),
            Err(NativeAssetError::InvalidValue { path, .. })
                if path == "skeleton.joints[0].rest_local"
        ));

        let mut bad_loop = fixture.asset.to_json_value().expect("value");
        set_field(
            &mut array_items_mut(field_mut(&mut bad_loop, "animations"))[0],
            "loop",
            Json::string("forever"),
        );
        assert!(matches!(
            NativeAsset::from_json_value(&bad_loop),
            Err(NativeAssetError::InvalidValue { path, .. })
                if path == "animations[0].loop"
        ));

        let mut bad_interp = fixture.asset.to_json_value().expect("value");
        let animations = array_items_mut(field_mut(&mut bad_interp, "animations"));
        let tracks = array_items_mut(field_mut(&mut animations[0], "tracks"));
        let keys = array_items_mut(field_mut(&mut tracks[0], "keys"));
        set_field(&mut keys[0], "interpolation", Json::string("cubic"));
        assert!(matches!(
            NativeAsset::from_json_value(&bad_interp),
            Err(NativeAssetError::InvalidValue { path, .. })
                if path == "animations[0].tracks[0].keys[0].interpolation"
        ));

        let mut bad_mode = fixture.asset.to_json_value().expect("value");
        set_field(
            field_mut(&mut bad_mode, "skin"),
            "mode",
            Json::string("rigid"),
        );
        assert!(matches!(
            NativeAsset::from_json_value(&bad_mode),
            Err(NativeAssetError::InvalidValue { path, .. }) if path == "skin.mode"
        ));

        let mut bad_kind = fixture.asset.to_json_value().expect("value");
        let animations = array_items_mut(field_mut(&mut bad_kind, "animations"));
        let tracks = array_items_mut(field_mut(&mut animations[0], "tracks"));
        set_field(&mut tracks[0], "kind", Json::string("morph"));
        assert!(matches!(
            NativeAsset::from_json_value(&bad_kind),
            Err(NativeAssetError::InvalidValue { path, .. })
                if path == "animations[0].tracks[0].kind"
        ));
    }

    #[test]
    fn rejects_bad_axes_units_and_enums() {
        let asset = minimal_asset();

        let mut bad_axis = asset.to_json_value().expect("value");
        set_field(field_mut(&mut bad_axis, "axes"), "up", Json::string("+W"));
        assert!(matches!(
            NativeAsset::from_json_value(&bad_axis),
            Err(NativeAssetError::InvalidValue { path, .. }) if path == "axes.up"
        ));

        let mut bad_axes_frame = asset.to_json_value().expect("value");
        set_field(
            field_mut(&mut bad_axes_frame, "axes"),
            "forward",
            Json::string("+Z"),
        );
        assert!(matches!(
            NativeAsset::from_json_value(&bad_axes_frame),
            Err(NativeAssetError::InvalidValue { path, .. }) if path == "axes"
        ));

        let mut bad_units = asset.to_json_value().expect("value");
        set_field(
            field_mut(&mut bad_units, "units"),
            "meters_per_unit",
            Json::Number(0.0),
        );
        assert!(matches!(
            NativeAsset::from_json_value(&bad_units),
            Err(NativeAssetError::InvalidValue { path, .. })
                if path == "units.meters_per_unit"
        ));

        assert_eq!(NativeAxis::parse("+Y"), Ok(NativeAxis::PosY));
        assert!(NativeAxis::parse("Y").is_err());
        assert_eq!(
            NativeSkinningMode::parse("lbs"),
            Ok(NativeSkinningMode::Lbs)
        );
        assert_eq!(
            NativeSkinningMode::parse("dual_quaternion"),
            Ok(NativeSkinningMode::DualQuaternion)
        );
        assert!(NativeSkinningMode::parse("rigid").is_err());
        assert_eq!(NativeSkinningMode::default(), NativeSkinningMode::Lbs);
        assert_eq!(NativeUnits::default(), NativeUnits::meters());
        assert_eq!(NativeAxes::default(), NativeAxes::engine_canonical());
        assert_eq!(NativeAxis::PosX.to_string(), "+X");
    }

    #[test]
    fn rejects_non_finite_overflow_and_invalid_motors() {
        let asset = minimal_asset();

        let mut nan_vertex = asset.to_json_value().expect("value");
        let vertices = array_items_mut(field_mut(field_mut(&mut nan_vertex, "mesh"), "vertices"));
        let first = array_items_mut(&mut vertices[0]);
        first[0] = Json::Number(f64::NAN);
        assert!(matches!(
            NativeAsset::from_json_value(&nan_vertex),
            Err(NativeAssetError::NonFinite { path })
                if path == "mesh.vertices[0][0]"
        ));

        let mut overflow = asset.to_json_value().expect("value");
        let vertices = array_items_mut(field_mut(field_mut(&mut overflow, "mesh"), "vertices"));
        array_items_mut(&mut vertices[1])[1] = Json::Number(1.0e39);
        assert!(matches!(
            NativeAsset::from_json_value(&overflow),
            Err(NativeAssetError::InvalidValue { path, reason })
                if path == "mesh.vertices[1][1]" && reason.contains("f32")
        ));

        let json_overflow = asset.to_json_str().expect("text").replacen(
            "\"meters_per_unit\": 1",
            "\"meters_per_unit\": 1e400",
            1,
        );
        assert!(matches!(
            NativeAsset::from_json_str(&json_overflow),
            Err(NativeAssetError::Json(JsonError::NonFinite))
        ));

        let mut nan_asset = asset;
        nan_asset.mesh.as_mut().expect("mesh").vertices[0][0] = f32::NAN;
        assert!(matches!(
            nan_asset.to_json_value(),
            Err(NativeAssetError::NonFinite { path }) if path == "mesh.vertices[0]"
        ));
        assert!(matches!(
            nan_asset.validate(),
            Err(NativeAssetError::NonFinite { path }) if path == "mesh.vertices[0]"
        ));

        let fixture = full_fixture();
        let mut scaled_motor = fixture.asset.to_json_value().expect("value");
        let joints = array_items_mut(field_mut(
            field_mut(&mut scaled_motor, "skeleton"),
            "joints",
        ));
        let mut coefficients = vec![0.0_f64; 16];
        coefficients[0] = 2.0;
        set_field(
            &mut joints[0],
            "rest_local",
            json_number_list(&coefficients),
        );
        assert!(matches!(
            NativeAsset::from_json_value(&scaled_motor),
            Err(NativeAssetError::InvalidMotor { path })
                if path == "skeleton.joints[0].rest_local"
        ));

        let mut odd_motor = fixture.asset.to_json_value().expect("value");
        let joints = array_items_mut(field_mut(field_mut(&mut odd_motor, "skeleton"), "joints"));
        let mut coefficients = vec![0.0_f64; 16];
        coefficients[0] = 1.0;
        coefficients[1] = 0.5;
        set_field(
            &mut joints[0],
            "rest_local",
            json_number_list(&coefficients),
        );
        assert!(matches!(
            NativeAsset::from_json_value(&odd_motor),
            Err(NativeAssetError::InvalidMotor { .. })
        ));
    }

    #[test]
    fn rejects_broken_refs_duplicate_ids_and_bad_hierarchy() {
        let fixture = full_fixture();

        let mut broken_mesh = fixture.asset.to_json_value().expect("value");
        set_field(
            field_mut(&mut broken_mesh, "skin"),
            "mesh",
            Json::string("missing_mesh"),
        );
        assert_eq!(
            NativeAsset::from_json_value(&broken_mesh),
            Err(NativeAssetError::BrokenReference {
                from: "skin.mesh".into(),
                to: "missing_mesh".into(),
            })
        );

        let mut broken_skeleton = fixture.asset.to_json_value().expect("value");
        set_field(
            field_mut(&mut broken_skeleton, "skin"),
            "skeleton",
            Json::string("missing_rig"),
        );
        assert_eq!(
            NativeAsset::from_json_value(&broken_skeleton),
            Err(NativeAssetError::BrokenReference {
                from: "skin.skeleton".into(),
                to: "missing_rig".into(),
            })
        );

        let mut broken_material = fixture.asset.to_json_value().expect("value");
        let mesh = field_mut(&mut broken_material, "mesh");
        let submeshes = array_items_mut(field_mut(mesh, "submeshes"));
        set_field(&mut submeshes[0], "material", Json::string("missing_mat"));
        assert_eq!(
            NativeAsset::from_json_value(&broken_material),
            Err(NativeAssetError::BrokenReference {
                from: "mesh.submeshes[0].material".into(),
                to: "missing_mat".into(),
            })
        );

        let mut duplicate_material = fixture.asset.clone();
        let material = duplicate_material.materials[0].clone();
        duplicate_material.materials.push(material);
        assert_eq!(
            duplicate_material.validate(),
            Err(NativeAssetError::DuplicateId {
                kind: "material",
                id: "mat_body".into(),
            })
        );

        let mut duplicate_animation = fixture.asset.clone();
        let animation = duplicate_animation.animations[0].clone();
        duplicate_animation.animations.push(animation);
        assert_eq!(
            duplicate_animation.validate(),
            Err(NativeAssetError::DuplicateId {
                kind: "animation",
                id: "idle".into(),
            })
        );

        let mut self_parent = fixture.asset.to_json_value().expect("value");
        let joints = array_items_mut(field_mut(field_mut(&mut self_parent, "skeleton"), "joints"));
        set_field(&mut joints[1], "parent", Json::Number(1.0));
        assert!(matches!(
            NativeAsset::from_json_value(&self_parent),
            Err(NativeAssetError::InvalidSkeleton(
                SkeletonError::InvalidParent {
                    joint: 1,
                    parent: 1
                }
            ))
        ));

        let mut duplicate_joint = fixture.asset.to_json_value().expect("value");
        let joints = array_items_mut(field_mut(
            field_mut(&mut duplicate_joint, "skeleton"),
            "joints",
        ));
        set_field(&mut joints[1], "name", Json::string("root"));
        assert!(matches!(
            NativeAsset::from_json_value(&duplicate_joint),
            Err(NativeAssetError::InvalidSkeleton(
                SkeletonError::DuplicateName { joint: 1, .. }
            ))
        ));

        let mut missing_mesh_for_skin = fixture.asset.to_json_value().expect("value");
        set_field(&mut missing_mesh_for_skin, "mesh", Json::Null);
        assert_eq!(
            NativeAsset::from_json_value(&missing_mesh_for_skin),
            Err(NativeAssetError::BrokenReference {
                from: "skin.mesh".into(),
                to: "mesh".into(),
            })
        );
    }

    #[test]
    fn validates_skin_weights_normalizes_and_rejects_bad_weights() {
        let fixture = full_fixture();

        let mut unknown_weight_field = fixture.asset.to_json_value().expect("value");
        let skin = field_mut(&mut unknown_weight_field, "skin");
        let weights = array_items_mut(field_mut(skin, "weights"));
        add_field(&mut weights[0], "extra", Json::Null);
        assert!(matches!(
            NativeAsset::from_json_value(&unknown_weight_field),
            Err(NativeAssetError::UnknownField(_))
        ));

        let mut norm_asset = fixture.asset.to_json_value().expect("value");
        let skin = field_mut(&mut norm_asset, "skin");
        let weights = array_items_mut(field_mut(skin, "weights"));
        set_field(
            &mut weights[0],
            "joints",
            json_number_list(&[0.0, 1.0, 0.0, 0.0]),
        );
        set_field(
            &mut weights[0],
            "weights",
            json_number_list(&[2.0, 1.0, 0.0, 0.0]),
        );
        let parsed = NativeAsset::from_json_value(&norm_asset).expect("normalized");
        let parsed_weight = parsed.skin.as_ref().expect("skin").weights[0];
        assert_eq!(parsed_weight.joints[0], 0);
        assert_eq!(parsed_weight.joints[1], 1);
        assert!((parsed_weight.weights[0] - (2.0 / 3.0)).abs() < 1.0e-6);
        assert!((parsed_weight.weights[1] - (1.0 / 3.0)).abs() < 1.0e-6);
        assert_eq!(parsed_weight.sum(), 1.0);

        let mut negative = fixture.asset.to_json_value().expect("value");
        let skin = field_mut(&mut negative, "skin");
        let weights = array_items_mut(field_mut(skin, "weights"));
        set_field(
            &mut weights[0],
            "weights",
            json_number_list(&[-0.5, 0.0, 0.0, 0.0]),
        );
        assert!(matches!(
            NativeAsset::from_json_value(&negative),
            Err(NativeAssetError::InvalidSkin(
                SkinningError::InvalidWeight { vertex: 0 }
            ))
        ));

        let mut zero = fixture.asset.to_json_value().expect("value");
        let skin = field_mut(&mut zero, "skin");
        let weights = array_items_mut(field_mut(skin, "weights"));
        set_field(
            &mut weights[0],
            "weights",
            json_number_list(&[0.0, 0.0, 0.0, 0.0]),
        );
        assert!(matches!(
            NativeAsset::from_json_value(&zero),
            Err(NativeAssetError::InvalidSkin(
                SkinningError::DegenerateWeights { vertex: 0 }
            ))
        ));

        let mut out_of_range_joint = fixture.asset.to_json_value().expect("value");
        let skin = field_mut(&mut out_of_range_joint, "skin");
        let weights = array_items_mut(field_mut(skin, "weights"));
        set_field(
            &mut weights[0],
            "joints",
            json_number_list(&[3.0, 0.0, 0.0, 0.0]),
        );
        set_field(
            &mut weights[0],
            "weights",
            json_number_list(&[1.0, 0.0, 0.0, 0.0]),
        );
        assert!(matches!(
            NativeAsset::from_json_value(&out_of_range_joint),
            Err(NativeAssetError::InvalidSkin(SkinningError::InvalidJoint {
                vertex: 0,
                joint: 3
            }))
        ));

        let mut short_weights = fixture.asset.clone();
        short_weights.skin.as_mut().expect("skin").weights.pop();
        assert!(matches!(
            short_weights.validate(),
            Err(NativeAssetError::InvalidSkin(
                SkinningError::LengthMismatch { .. }
            ))
        ));
    }

    #[test]
    fn skin_weights_round_trip_four_and_eight_slots_and_reject_malformed() {
        let fixture = full_fixture();
        let skeleton = crate::skeleton::SkeletonAsset::from_rest_pose(
            (0..MAX_INFLUENCES)
                .map(|index| crate::skeleton::RestJoint {
                    name: format!("j{index}"),
                    parent: if index == 0 {
                        None
                    } else {
                        Some((index - 1) as u16)
                    },
                    rest_local: Motor::identity(),
                    deform: true,
                    socket: false,
                    limits: JointLimits::default(),
                })
                .collect(),
        )
        .expect("eight joint skeleton");
        let eight = SkinWeights::canonicalize(&[
            (0, 0.125),
            (1, 0.125),
            (2, 0.125),
            (3, 0.125),
            (4, 0.125),
            (5, 0.125),
            (6, 0.125),
            (7, 0.125),
        ])
        .expect("eight influences");
        assert_eq!(eight.active_count(), MAX_INFLUENCES);
        assert!(eight.uses_second_block());
        let legacy = SkinWeights::canonicalize(&[(0, 0.25), (1, 0.25), (2, 0.25), (3, 0.25)])
            .expect("legacy four influences");
        assert!(!legacy.uses_second_block());

        let mut asset = fixture.asset.clone();
        asset.skeleton =
            Some(NativeSkeleton::from_skeleton(&skeleton, "skeleton").expect("native skeleton"));
        let vertex_count = asset.mesh.as_ref().expect("mesh").vertices.len();
        let weights = (0..vertex_count)
            .map(|vertex| if vertex % 2 == 0 { eight } else { legacy })
            .collect();
        asset.skin = Some(
            NativeSkin::new("skin", "mesh", "skeleton", NativeSkinningMode::Lbs, weights)
                .expect("skin"),
        );
        asset.validate().expect("asset valid");

        let text = asset.to_json_str().expect("json");
        let json = json::parse(&text).expect("parse json");
        let skin = json.get("skin").expect("skin object");
        let weight_items = skin
            .get("weights")
            .and_then(Json::as_array)
            .expect("weights array");
        let first = weight_items[0].get("joints").and_then(Json::as_array);
        assert_eq!(first.map(<[Json]>::len), Some(MAX_INFLUENCES));
        let second = weight_items[1].get("joints").and_then(Json::as_array);
        assert_eq!(second.map(<[Json]>::len), Some(LEGACY_INFLUENCES));
        let second_weights = weight_items[1].get("weights").and_then(Json::as_array);
        assert_eq!(second_weights.map(<[Json]>::len), Some(LEGACY_INFLUENCES));

        let restored = NativeAsset::from_json_str(&text).expect("restore");
        assert_eq!(restored, asset);
        assert_eq!(restored.to_json_str().expect("reserialize"), text);
        let ogon = asset.to_ogon_string().expect("ogon");
        let from_ogon = NativeAsset::from_ogon_str(&ogon).expect("ogon restore");
        assert_eq!(from_ogon, asset);

        // Legacy four-slot JSON remains readable and canonical.
        let legacy_asset =
            NativeAsset::from_json_str(&fixture.asset.to_json_str().expect("legacy json"))
                .expect("legacy parse");
        assert_eq!(legacy_asset, fixture.asset);

        let mut too_many = json::parse(&text).expect("parse");
        let skin = field_mut(&mut too_many, "skin");
        let weights = array_items_mut(field_mut(skin, "weights"));
        let first_joints = array_items_mut(field_mut(&mut weights[0], "joints"));
        first_joints.push(Json::Number(0.0));
        let first_weights = array_items_mut(field_mut(&mut weights[0], "weights"));
        first_weights.push(Json::Number(0.0));
        assert!(matches!(
            NativeAsset::from_json_value(&too_many),
            Err(NativeAssetError::InvalidValue { path, .. })
                if path == "skin.weights[0].joints"
        ));

        let mut mismatched = json::parse(&text).expect("parse");
        let skin = field_mut(&mut mismatched, "skin");
        let weights = array_items_mut(field_mut(skin, "weights"));
        array_items_mut(field_mut(&mut weights[0], "weights")).pop();
        assert!(matches!(
            NativeAsset::from_json_value(&mismatched),
            Err(NativeAssetError::InvalidValue { path, .. })
                if path == "skin.weights[0].weights"
        ));

        let mut bad_length = json::parse(&text).expect("parse");
        let skin = field_mut(&mut bad_length, "skin");
        let weights = array_items_mut(field_mut(skin, "weights"));
        array_items_mut(field_mut(&mut weights[1], "joints")).push(Json::Number(0.0));
        array_items_mut(field_mut(&mut weights[1], "weights")).push(Json::Number(0.0));
        assert!(matches!(
            NativeAsset::from_json_value(&bad_length),
            Err(NativeAssetError::InvalidValue { path, .. })
                if path == "skin.weights[1].joints"
        ));
    }

    #[test]
    fn enforces_asset_and_codec_limits() {
        let too_many_vertices = NativeMesh {
            id: "m".into(),
            vertices: vec![[0.0; 3]; MAX_NATIVE_VERTICES + 1],
            uvs: Vec::new(),
            normals: None,
            indices: Vec::new(),
            submeshes: Vec::new(),
        };
        assert_eq!(
            too_many_vertices.validate(),
            Err(NativeAssetError::LimitExceeded {
                what: "mesh vertices",
                value: MAX_NATIVE_VERTICES + 1,
                limit: MAX_NATIVE_VERTICES,
            })
        );

        let too_many_indices = NativeMesh {
            id: "m".into(),
            vertices: Vec::new(),
            uvs: Vec::new(),
            normals: None,
            indices: vec![0; MAX_NATIVE_INDICES + 1],
            submeshes: Vec::new(),
        };
        assert_eq!(
            too_many_indices.validate(),
            Err(NativeAssetError::LimitExceeded {
                what: "mesh indices",
                value: MAX_NATIVE_INDICES + 1,
                limit: MAX_NATIVE_INDICES,
            })
        );

        let too_many_joints = NativeSkeleton {
            id: "s".into(),
            joints: vec![identity_joint("j"); MAX_NATIVE_JOINTS + 1],
        };
        assert_eq!(
            too_many_joints.validate(),
            Err(NativeAssetError::LimitExceeded {
                what: "skeleton joints",
                value: MAX_NATIVE_JOINTS + 1,
                limit: MAX_NATIVE_JOINTS,
            })
        );

        let fixture = full_fixture();
        let mut too_many_animations = fixture.asset.clone();
        let animation = too_many_animations.animations[0].clone();
        too_many_animations.animations = vec![animation; MAX_NATIVE_ANIMATIONS + 1];
        assert_eq!(
            too_many_animations.validate(),
            Err(NativeAssetError::LimitExceeded {
                what: "animations",
                value: MAX_NATIVE_ANIMATIONS + 1,
                limit: MAX_NATIVE_ANIMATIONS,
            })
        );

        let mut value = fixture.asset.to_json_value().expect("value");
        let animations = array_items_mut(field_mut(&mut value, "animations"));
        let tracks = field_mut(&mut animations[0], "tracks");
        *tracks = Json::Array(vec![Json::Null; MAX_NATIVE_TRACKS + 1]);
        assert_eq!(
            NativeAsset::from_json_value(&value),
            Err(NativeAssetError::LimitExceeded {
                what: "animation tracks",
                value: MAX_NATIVE_TRACKS + 1,
                limit: MAX_NATIVE_TRACKS,
            })
        );

        let mut keys_value = fixture.asset.to_json_value().expect("value");
        let animations = array_items_mut(field_mut(&mut keys_value, "animations"));
        let tracks = array_items_mut(field_mut(&mut animations[0], "tracks"));
        let keys = field_mut(&mut tracks[0], "keys");
        *keys = Json::Array(vec![Json::Null; MAX_NATIVE_KEYS_PER_TRACK + 1]);
        assert_eq!(
            NativeAsset::from_json_value(&keys_value),
            Err(NativeAssetError::LimitExceeded {
                what: "animation keys",
                value: MAX_NATIVE_KEYS_PER_TRACK + 1,
                limit: MAX_NATIVE_KEYS_PER_TRACK,
            })
        );

        let minimal_value = minimal_asset().to_json_value().expect("value");
        assert_eq!(
            NativeAsset::from_json_value_with_element_limit(&minimal_value, 2),
            Err(NativeAssetError::LimitExceeded {
                what: "json elements",
                value: 3,
                limit: 2,
            })
        );
        assert_eq!(count_json_elements(&Json::Null, 1).expect("count"), 1);
        assert!(
            count_json_elements(&Json::Array(vec![Json::Null, Json::Null, Json::Null]), 2).is_err()
        );
    }

    #[test]
    fn conversions_round_trip_existing_engine_types() {
        let mesh = minimal_mesh();
        let native_mesh = NativeMesh::from_mesh(&mesh, "mesh").expect("native mesh");
        assert_eq!(native_mesh.to_mesh().expect("mesh"), mesh);
        let asset = NativeAsset::from_mesh(&mesh, "asset", "Mesh").expect("asset");
        assert_eq!(asset.to_mesh().expect("mesh"), mesh);
        assert!(NativeAsset::from_mesh(&mesh, "", "Mesh").is_err());
        assert!(NativeAsset::from_mesh(&mesh, "asset", "  ").is_err());

        let fixture = full_fixture();
        let skeleton = fixture.skeleton.clone();
        let native_skeleton =
            NativeSkeleton::from_skeleton(&skeleton, "skeleton").expect("native skeleton");
        assert_eq!(native_skeleton.to_skeleton().expect("skeleton"), skeleton);
        let skeleton_asset =
            NativeAsset::from_skeleton(&skeleton, "rig_asset", "Rig").expect("asset");
        assert_eq!(skeleton_asset.to_skeleton().expect("skeleton"), skeleton);

        let clip = fixture.clip.clone();
        let animation =
            NativeAnimation::from_clip("idle", LoopMode::PingPong, &clip).expect("animation");
        assert_eq!(animation.to_clip().expect("clip"), clip);
        assert_eq!(animation.loop_mode, LoopMode::PingPong);
        let animation_asset =
            NativeAsset::from_animation(&clip, "clip_asset", "Clip", LoopMode::Clamp)
                .expect("asset");
        assert_eq!(animation_asset.to_animation(0).expect("clip"), clip);
        assert!(animation_asset.to_animation(1).is_err());
        assert!(animation_asset.to_mesh().is_err());
        assert!(animation_asset.to_skeleton().is_err());

        let mut invalid_mesh = fixture.mesh.clone();
        invalid_mesh.indices.push(99);
        assert!(NativeMesh::from_mesh(&invalid_mesh, "mesh").is_err());
        let base_mesh = fixture.mesh.clone();
        let mut normals = base_mesh.normals().expect("normals").to_vec();
        normals[0] = [0.0, 0.0, 0.0];
        let zero_normal = base_mesh.with_normals(normals).expect("finite normals");
        assert!(NativeMesh::from_mesh(&zero_normal, "mesh").is_err());
        assert!(NativeAsset::new("", "name").is_err());
        assert!(NativeAsset::new("id", "  ").is_err());
        assert!(NativeAsset::new("x".repeat(MAX_NATIVE_STRING_LEN + 1), "name").is_err());
    }

    #[test]
    fn skin_instance_conversion_matches_direct_skinning() {
        let fixture = full_fixture();
        let mesh = fixture.mesh.clone();
        let skeleton = fixture.skeleton.clone();
        let skin = fixture.asset.skin.as_ref().expect("skin");
        let weights = skin.weights.clone();
        let mut native_instance = skin
            .to_skin_instance_for_mesh(&mesh, &skeleton)
            .expect("native instance");
        let mut direct_instance = SkinInstance::new(&skeleton, mesh.vertices.len());
        let pose = crate::skeleton::Pose::new(&skeleton);
        native_instance
            .update_palette(&skeleton, &pose)
            .expect("palette");
        direct_instance
            .update_palette(&skeleton, &pose)
            .expect("palette");
        native_instance
            .skin(&mesh, &weights, SkinningMode::DualQuaternion)
            .expect("skin");
        direct_instance
            .skin(&mesh, &weights, SkinningMode::DualQuaternion)
            .expect("skin");
        assert_eq!(native_instance.positions(), direct_instance.positions());
        assert_eq!(native_instance.normals(), direct_instance.normals());
        assert!(skin
            .to_skin_instance(&skeleton, mesh.vertices.len() + 1)
            .is_err());
    }

    #[test]
    fn fbx_rig_adapter_converts_mesh_skeleton_and_skin() {
        let rig = synthetic_rig();
        let asset = NativeAsset::from_fbx_rig(&rig, "cat_rig", "Cat Rig").expect("adapter");
        assert_eq!(asset.mesh.as_ref().expect("mesh").id, "mesh");
        assert_eq!(asset.skeleton.as_ref().expect("skeleton").id, "skeleton");
        let skin = asset.skin.as_ref().expect("skin");
        assert_eq!(skin.id, "skin");
        assert_eq!(skin.mesh, "mesh");
        assert_eq!(skin.skeleton, "skeleton");
        assert_eq!(skin.mode, NativeSkinningMode::DualQuaternion);
        assert_eq!(skin.weights, rig.weights);
        assert_eq!(asset.to_mesh().expect("mesh"), rig.mesh);
        assert_eq!(asset.to_skeleton().expect("skeleton"), rig.skeleton);
        let text = asset.to_json_str().expect("json");
        let restored = NativeAsset::from_json_str(&text).expect("restore");
        assert_eq!(restored, asset);
        assert_eq!(restored.to_json_str().expect("json"), text);

        let mut linear = rig.clone();
        linear.skinning_type = FbxSkinningType::Linear;
        linear.report.skinning_type = FbxSkinningType::Linear;
        let linear_asset = NativeAsset::from_fbx_rig(&linear, "linear", "Linear").expect("linear");
        assert_eq!(
            linear_asset.skin.expect("skin").mode,
            NativeSkinningMode::Lbs
        );

        assert!(matches!(
            NativeAsset::from_fbx_rig_bytes(&[], MeshImportOptions::identity(), "bad", "Bad"),
            Err(NativeAssetError::Fbx(_))
        ));
    }

    #[test]
    fn fbx_animation_adapter_samples_motor_tracks() {
        let (animation, hierarchy, skeleton) = synthetic_animation();
        let clips = animations_from_fbx(&animation, &hierarchy, &skeleton, LoopMode::Loop)
            .expect("adapter");
        assert_eq!(clips.len(), 1);
        let clip = &clips[0];
        assert_eq!(clip.id, "Take1");
        assert_eq!(clip.loop_mode, LoopMode::Loop);
        let engine_clip = clip.to_clip().expect("clip");
        assert_eq!(engine_clip.name(), "Take1");
        assert_eq!(engine_clip.duration(), 1.0);
        assert_eq!(engine_clip.tracks().len(), 1);
        match &engine_clip.tracks()[0] {
            Track::Motor { joint, keys } => {
                assert_eq!(*joint, 0);
                assert_eq!(keys.len(), 2);
                assert_eq!(keys[0].time, 0.0);
                assert_eq!(keys[1].time, 1.0);
                assert_eq!(keys[0].interpolation, Interpolation::Nlerp);
                assert_eq!(keys[1].interpolation, Interpolation::Nlerp);
                let moved = keys[1].value.apply_point([0.0, 1.0, 0.0]).expect("point");
                // Default FBX unit scale is centimetres, so 2 file units map to 0.02 m.
                assert!((moved[0] - 0.02).abs() < 1.0e-5);
                assert!(moved[1].abs() < 1.0e-5);
                assert!((moved[2] - 1.0).abs() < 1.0e-5);
            }
            Track::Scalar { .. } => panic!("expected motor track"),
        }
        let asset = NativeAsset::from_fbx_animation(
            &animation,
            &hierarchy,
            &skeleton,
            "cat_anim",
            "Cat Anim",
            LoopMode::Loop,
        )
        .expect("asset");
        assert_eq!(asset.animations.len(), 1);
        assert!(asset.mesh.is_none());
        assert_eq!(asset.to_skeleton().expect("skeleton"), skeleton);
        let text = asset.to_json_str().expect("json");
        let restored = NativeAsset::from_json_str(&text).expect("restore");
        assert_eq!(restored, asset);
        assert_eq!(restored.to_json_str().expect("json"), text);
    }

    #[test]
    fn fbx_animation_adapter_rejects_scaling_and_layers() {
        let (mut animation, hierarchy, skeleton) = synthetic_animation();
        animation.stacks[0].layers[0]
            .channels
            .push(FbxAnimationChannel {
                target_model_id: 10,
                property: FbxAnimationProperty::Scaling,
                curves: [None, None, None],
            });
        let clips = animations_from_fbx(&animation, &hierarchy, &skeleton, LoopMode::Clamp)
            .expect("empty/unit scaling channel is ignored");
        assert!(!clips.is_empty());

        let (mut non_unit, hierarchy, skeleton) = synthetic_animation();
        non_unit.stacks[0].layers[0]
            .channels
            .push(FbxAnimationChannel {
                target_model_id: 10,
                property: FbxAnimationProperty::Scaling,
                curves: [
                    Some(fbx_curve(
                        FbxAnimAxis::X,
                        vec![(0, 2.0, FbxAnimInterpolation::Linear)],
                    )),
                    None,
                    None,
                ],
            });
        assert!(matches!(
            animations_from_fbx(&non_unit, &hierarchy, &skeleton, LoopMode::Clamp),
            Err(NativeAssetError::InvalidValue { path, .. })
                if path.contains("channels[2]")
        ));

        let (mut multi_layer, hierarchy, skeleton) = synthetic_animation();
        let layer = multi_layer.stacks[0].layers[0].clone();
        multi_layer.stacks[0].layers.push(layer);
        assert!(matches!(
            animations_from_fbx(&multi_layer, &hierarchy, &skeleton, LoopMode::Clamp),
            Err(NativeAssetError::InvalidValue { path, .. })
                if path == "fbx.stacks[0]"
        ));
    }

    #[test]
    fn step_segments_and_unknown_targets_are_handled() {
        let (mut animation, hierarchy, skeleton) = synthetic_animation();
        let end = FBX_KTIME_TICKS_PER_SECOND;
        animation.stacks[0].layers[0].channels[0] = FbxAnimationChannel {
            target_model_id: 999,
            property: FbxAnimationProperty::Rotation,
            curves: [None, None, None],
        };
        animation.stacks[0].layers[0].channels[1].curves[0] = Some(fbx_curve(
            FbxAnimAxis::X,
            vec![
                (0, 0.0, FbxAnimInterpolation::Step),
                (end, 2.0, FbxAnimInterpolation::Step),
            ],
        ));
        let clips = animations_from_fbx(&animation, &hierarchy, &skeleton, LoopMode::Clamp)
            .expect("adapter");
        let clip = clips[0].to_clip().expect("clip");
        match &clip.tracks()[0] {
            Track::Motor { keys, .. } => {
                assert_eq!(keys[0].interpolation, Interpolation::Step);
                assert_eq!(keys[1].interpolation, Interpolation::Step);
            }
            Track::Scalar { .. } => panic!("expected motor track"),
        }
    }

    #[test]
    fn errors_display_in_russian_and_no_partial_mutations() {
        let errors = [
            NativeAssetError::UnsupportedVersion(2),
            NativeAssetError::MissingField("id".into()),
            NativeAssetError::UnknownField("extra".into()),
            NativeAssetError::InvalidType {
                path: "id".into(),
                expected: "string",
            },
            NativeAssetError::InvalidValue {
                path: "mesh.indices[0]".into(),
                reason: "вне диапазона".into(),
            },
            NativeAssetError::LimitExceeded {
                what: "materials",
                value: 257,
                limit: 256,
            },
            NativeAssetError::NonFinite {
                path: "mesh.vertices[0]".into(),
            },
            NativeAssetError::DuplicateId {
                kind: "material",
                id: "mat".into(),
            },
            NativeAssetError::BrokenReference {
                from: "skin.mesh".into(),
                to: "mesh".into(),
            },
            NativeAssetError::InvalidMotor {
                path: "motor".into(),
            },
            NativeAssetError::Fbx("bad fbx".into()),
        ];
        for error in errors {
            let text = error.to_string();
            assert!(!text.is_empty());
            assert!(
                text.chars().any(|ch| ('А'..='я').contains(&ch)),
                "expected Russian message, got {text}"
            );
        }

        let fixture = full_fixture();
        let original = fixture.asset.to_json_str().expect("json");
        let mut broken = fixture.asset.to_json_value().expect("value");
        set_field(&mut broken, "mesh", Json::Null);
        assert!(NativeAsset::from_json_value(&broken).is_err());
        assert_eq!(fixture.asset.to_json_str().expect("json"), original);
    }

    #[test]
    fn benchmark_smoke_native_asset_codec_and_validation_hash() {
        let fixture = full_fixture();
        let json_str = fixture
            .asset
            .to_json_str()
            .expect("serialize for benchmark");
        let mut accum: u64 = 0;
        for _ in 0..100 {
            let parsed = NativeAsset::from_json_str(&json_str).expect("parse benchmark");
            let re_str = parsed.to_json_str().expect("re-serialize benchmark");
            for byte in re_str.bytes() {
                accum = accum.wrapping_mul(31).wrapping_add(u64::from(byte));
            }
        }
        assert_ne!(accum, 0);
    }

    #[test]
    fn benchmark_smoke_fbx_adapters_and_conversions() {
        let rig = synthetic_rig();
        let mut accum: u64 = 0;
        for _ in 0..50 {
            let asset =
                NativeAsset::from_fbx_rig(&rig, "bench_rig", "Bench Rig").expect("rig bench");
            let skeleton = asset.to_skeleton().expect("skeleton bench");
            let mesh = asset.to_mesh().expect("mesh bench");
            accum = accum
                .wrapping_add(skeleton.len() as u64)
                .wrapping_add(mesh.vertices.len() as u64);
        }
        assert_ne!(accum, 0);
    }

    #[test]
    fn fbx_rig_adapter_handles_real_cat_when_available() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("examples")
            .join("3d")
            .join("cat_rigged.fbx");
        if !path.is_file() {
            return;
        }
        let data = std::fs::read(&path).expect("read cat_rigged.fbx");
        let rig = crate::fbx_rig::parse_fbx_rig(&data, MeshImportOptions::identity())
            .expect("parse cat_rigged.fbx");
        let asset =
            NativeAsset::from_fbx_rig(&rig, "cat_rig", "Cat Rig").expect("convert real FBX rig");
        assert_eq!(
            asset.mesh.as_ref().expect("mesh").vertices.len(),
            rig.mesh.vertices.len()
        );
        assert_eq!(
            asset.skeleton.as_ref().expect("skeleton").joints.len(),
            rig.skeleton.len()
        );
        assert_eq!(
            asset.skin.as_ref().expect("skin").weights.len(),
            rig.weights.len()
        );
        assert_eq!(asset.to_skeleton().expect("skeleton"), rig.skeleton);
    }
}
#[derive(Default)]
struct AssetParts {
    asset_found: bool,
    id: Option<String>,
    name: Option<String>,
    units: Option<NativeUnits>,
    axes: Option<NativeAxes>,
    metadata: Option<BTreeMap<String, String>>,
    materials: Vec<NativeMaterial>,
    mesh: Option<NativeMesh>,
    submeshes: Vec<(usize, NativeSubmesh)>,
    skeleton_found: bool,
    skeleton_id: Option<String>,
    joints: Vec<(usize, NativeJoint)>,
    skin: Option<NativeSkin>,
    animations: Vec<(usize, NativeAnimation)>,
}

fn to_ogon_document(asset: &NativeAsset) -> Result<crate::ogon::OgonDocument, OgonAssetError> {
    let mut doc = crate::ogon::OgonDocument::new();
    doc.metadata.version = Some("1.0".to_owned());
    doc.metadata
        .custom
        .insert("format".to_owned(), ASSET_OGON_FORMAT.to_owned());
    doc.metadata
        .custom
        .insert("schema".to_owned(), ASSET_OGON_SCHEMA.to_owned());
    doc.metadata.custom.insert(
        "schema_version".to_owned(),
        ASSET_OGON_SCHEMA_VERSION.to_string(),
    );
    add_native_asset_node(&mut doc, asset)?;
    add_material_nodes(&mut doc, asset)?;
    add_mesh_nodes(&mut doc, asset)?;
    add_skeleton_nodes(&mut doc, asset)?;
    add_skin_node(&mut doc, asset)?;
    add_animation_nodes(&mut doc, asset)?;
    Ok(doc)
}

fn add_native_asset_node(
    doc: &mut crate::ogon::OgonDocument,
    asset: &NativeAsset,
) -> Result<(), OgonAssetError> {
    let mut asset_node = crate::ogon::OgonNode::new("NativeAsset", "asset");
    asset_node.attributes.insert(
        "id".to_owned(),
        crate::ogon::OgonValue::String(asset.id.clone()),
    );
    asset_node.attributes.insert(
        "name".to_owned(),
        crate::ogon::OgonValue::String(asset.name.clone()),
    );
    let mut units_map = BTreeMap::new();
    units_map.insert(
        "meters_per_unit".to_owned(),
        crate::ogon::OgonValue::Float(asset.units.meters_per_unit),
    );
    asset_node.attributes.insert(
        "units".to_owned(),
        crate::ogon::OgonValue::Object(units_map),
    );
    let mut axes_map = BTreeMap::new();
    axes_map.insert(
        "up".to_owned(),
        crate::ogon::OgonValue::String(asset.axes.up.as_str().to_owned()),
    );
    axes_map.insert(
        "right".to_owned(),
        crate::ogon::OgonValue::String(asset.axes.right.as_str().to_owned()),
    );
    axes_map.insert(
        "forward".to_owned(),
        crate::ogon::OgonValue::String(asset.axes.forward.as_str().to_owned()),
    );
    asset_node
        .attributes
        .insert("axes".to_owned(), crate::ogon::OgonValue::Object(axes_map));
    let mut metadata_map = BTreeMap::new();
    for (key, value) in &asset.metadata {
        metadata_map.insert(key.clone(), crate::ogon::OgonValue::String(value.clone()));
    }
    asset_node.attributes.insert(
        "metadata".to_owned(),
        crate::ogon::OgonValue::Object(metadata_map),
    );
    doc.graph
        .add_node(asset_node)
        .map_err(OgonAssetError::from)?;
    Ok(())
}

fn add_material_nodes(
    doc: &mut crate::ogon::OgonDocument,
    asset: &NativeAsset,
) -> Result<(), OgonAssetError> {
    for material in &asset.materials {
        let material_json = material.to_json_value()?;
        let mut node = crate::ogon::OgonNode::new("Material", format!("material__{}", material.id));
        node.attributes
            .insert("material".to_owned(), json_to_ogon_value(&material_json));
        doc.graph.add_node(node).map_err(OgonAssetError::from)?;
    }
    Ok(())
}

fn add_mesh_nodes(
    doc: &mut crate::ogon::OgonDocument,
    asset: &NativeAsset,
) -> Result<(), OgonAssetError> {
    if let Some(mesh) = &asset.mesh {
        let mut mesh_for_node = mesh.clone();
        mesh_for_node.submeshes.clear();
        let mesh_json = mesh_to_json(&mesh_for_node)?;
        let mut node = crate::ogon::OgonNode::new("Mesh", "mesh".to_owned());
        node.attributes
            .insert("mesh".to_owned(), json_to_ogon_value(&mesh_json));
        doc.graph.add_node(node).map_err(OgonAssetError::from)?;

        for (index, submesh) in mesh.submeshes.iter().enumerate() {
            let mut sub_json = Json::object();
            insert(&mut sub_json, "material", Json::string(&submesh.material))?;
            insert(
                &mut sub_json,
                "index_start",
                number_u64(u64::from(submesh.index_start), "mesh.submeshes")?,
            )?;
            insert(
                &mut sub_json,
                "index_count",
                number_u64(u64::from(submesh.index_count), "mesh.submeshes")?,
            )?;
            let mut node = crate::ogon::OgonNode::new("Submesh", format!("submesh__{index}"));
            node.attributes.insert(
                "index".to_owned(),
                crate::ogon::OgonValue::Int(index as i64),
            );
            node.attributes
                .insert("submesh".to_owned(), json_to_ogon_value(&sub_json));
            doc.graph.add_node(node).map_err(OgonAssetError::from)?;
        }
    }
    Ok(())
}

fn add_skeleton_nodes(
    doc: &mut crate::ogon::OgonDocument,
    asset: &NativeAsset,
) -> Result<(), OgonAssetError> {
    if let Some(skeleton) = &asset.skeleton {
        let mut node = crate::ogon::OgonNode::new("Skeleton", "skeleton".to_owned());
        node.attributes.insert(
            "id".to_owned(),
            crate::ogon::OgonValue::String(skeleton.id.clone()),
        );
        doc.graph.add_node(node).map_err(OgonAssetError::from)?;

        for (index, joint) in skeleton.joints.iter().enumerate() {
            let joint_json = joint.to_json_value(&format!("skeleton.joints[{index}]"))?;
            let mut node = crate::ogon::OgonNode::new("Joint", format!("joint__{index}"));
            node.attributes.insert(
                "skeleton".to_owned(),
                crate::ogon::OgonValue::String(skeleton.id.clone()),
            );
            node.attributes.insert(
                "index".to_owned(),
                crate::ogon::OgonValue::Int(index as i64),
            );
            node.attributes
                .insert("joint".to_owned(), json_to_ogon_value(&joint_json));
            doc.graph.add_node(node).map_err(OgonAssetError::from)?;
        }
    }
    Ok(())
}

fn add_skin_node(
    doc: &mut crate::ogon::OgonDocument,
    asset: &NativeAsset,
) -> Result<(), OgonAssetError> {
    if let Some(skin) = &asset.skin {
        let skin_json = skin.to_json_value()?;
        let mut node = crate::ogon::OgonNode::new("Skin", "skin".to_owned());
        node.attributes
            .insert("skin".to_owned(), json_to_ogon_value(&skin_json));
        doc.graph.add_node(node).map_err(OgonAssetError::from)?;
    }
    Ok(())
}

fn add_animation_nodes(
    doc: &mut crate::ogon::OgonDocument,
    asset: &NativeAsset,
) -> Result<(), OgonAssetError> {
    for (index, animation) in asset.animations.iter().enumerate() {
        let animation_json = animation.to_json_value()?;
        let mut node = crate::ogon::OgonNode::new("Animation", format!("animation__{index}"));
        node.attributes.insert(
            "index".to_owned(),
            crate::ogon::OgonValue::Int(index as i64),
        );
        node.attributes
            .insert("animation".to_owned(), json_to_ogon_value(&animation_json));
        doc.graph.add_node(node).map_err(OgonAssetError::from)?;
    }
    Ok(())
}

fn validate_asset_ogon_metadata(doc: &crate::ogon::OgonDocument) -> Result<(), OgonAssetError> {
    match doc.metadata.version.as_deref() {
        Some("1.0") => {}
        Some(other) => {
            return Err(OgonAssetError::UnsupportedVersion(format!(
                "версия OGON '{other}' не поддерживается (ожидается 1.0)"
            )))
        }
        None => {
            return Err(OgonAssetError::MissingField(
                "metadata.version (ожидается 1.0)".to_owned(),
            ))
        }
    }
    let format = doc
        .metadata
        .custom
        .get("format")
        .ok_or_else(|| OgonAssetError::MissingField("metadata.format".to_owned()))?;
    if format != ASSET_OGON_FORMAT {
        return Err(OgonAssetError::InvalidFormat(format!(
            "ожидается '{ASSET_OGON_FORMAT}', получено '{format}'"
        )));
    }
    let schema = doc
        .metadata
        .custom
        .get("schema")
        .ok_or_else(|| OgonAssetError::MissingField("metadata.schema".to_owned()))?;
    if schema != ASSET_OGON_SCHEMA {
        return Err(OgonAssetError::InvalidFormat(format!(
            "ожидается schema '{ASSET_OGON_SCHEMA}', получено '{schema}'"
        )));
    }
    let schema_version = doc
        .metadata
        .custom
        .get("schema_version")
        .ok_or_else(|| OgonAssetError::MissingField("metadata.schema_version".to_owned()))?;
    let expected = ASSET_OGON_SCHEMA_VERSION.to_string();
    if schema_version != &expected {
        return Err(OgonAssetError::UnsupportedVersion(format!(
            "schema_version '{schema_version}' не поддерживается (ожидается '{expected}')"
        )));
    }
    Ok(())
}

fn parse_native_asset_node(
    node: &crate::ogon::OgonNode,
    parts: &mut AssetParts,
) -> Result<(), OgonAssetError> {
    if parts.asset_found {
        return Err(OgonAssetError::DuplicateId(
            "NativeAsset узел повторяется".to_owned(),
        ));
    }
    parts.asset_found = true;
    let id_value = node
        .attributes
        .get("id")
        .ok_or_else(|| OgonAssetError::MissingField("asset.id".to_owned()))?;
    parts.id = Some(ogon_expect_string(id_value, "asset.id")?);
    let name_value = node
        .attributes
        .get("name")
        .ok_or_else(|| OgonAssetError::MissingField("asset.name".to_owned()))?;
    parts.name = Some(ogon_expect_string(name_value, "asset.name")?);
    let units_value = node
        .attributes
        .get("units")
        .ok_or_else(|| OgonAssetError::MissingField("asset.units".to_owned()))?;
    let units_json = ogon_value_to_json(units_value)?;
    parts.units = Some(units_from_json(&units_json, "units")?);
    let axes_value = node
        .attributes
        .get("axes")
        .ok_or_else(|| OgonAssetError::MissingField("asset.axes".to_owned()))?;
    let axes_json = ogon_value_to_json(axes_value)?;
    parts.axes = Some(axes_from_json(&axes_json, "axes")?);
    let metadata_value = node
        .attributes
        .get("metadata")
        .ok_or_else(|| OgonAssetError::MissingField("asset.metadata".to_owned()))?;
    let metadata_json = ogon_value_to_json(metadata_value)?;
    parts.metadata = Some(metadata_from_json(&metadata_json, "metadata")?);
    Ok(())
}

fn collect_asset_parts(doc: &crate::ogon::OgonDocument) -> Result<AssetParts, OgonAssetError> {
    let mut parts = AssetParts::default();
    for node in &doc.graph.nodes {
        match node.type_name.as_str() {
            "NativeAsset" => parse_native_asset_node(node, &mut parts)?,
            "Material" => handle_material_node(node, &mut parts)?,
            "Mesh" => handle_mesh_node(node, &mut parts)?,
            "Submesh" => handle_submesh_node(node, &mut parts)?,
            "Skeleton" => handle_skeleton_node(node, &mut parts)?,
            "Joint" => handle_joint_node(node, &mut parts)?,
            "Skin" => handle_skin_node(node, &mut parts)?,
            "Animation" => handle_animation_node(node, &mut parts)?,
            other => {
                return Err(OgonAssetError::InvalidFormat(format!(
                    "неизвестный тип узла OGON '@{other}'"
                )))
            }
        }
    }
    Ok(parts)
}

fn handle_material_node(
    node: &crate::ogon::OgonNode,
    parts: &mut AssetParts,
) -> Result<(), OgonAssetError> {
    let material_value = node
        .attributes
        .get("material")
        .ok_or_else(|| OgonAssetError::MissingField("material.material".to_owned()))?;
    let material_json = ogon_value_to_json(material_value)?;
    let material = NativeMaterial::from_json_value(&material_json, "material")?;
    parts.materials.push(material);
    Ok(())
}

fn handle_mesh_node(
    node: &crate::ogon::OgonNode,
    parts: &mut AssetParts,
) -> Result<(), OgonAssetError> {
    if parts.mesh.is_some() {
        return Err(OgonAssetError::DuplicateId(
            "Mesh узел повторяется".to_owned(),
        ));
    }
    let mesh_value = node
        .attributes
        .get("mesh")
        .ok_or_else(|| OgonAssetError::MissingField("mesh.mesh".to_owned()))?;
    let mesh_json = ogon_value_to_json(mesh_value)?;
    parts.mesh = Some(mesh_from_json(&mesh_json, "mesh")?);
    Ok(())
}

fn handle_submesh_node(
    node: &crate::ogon::OgonNode,
    parts: &mut AssetParts,
) -> Result<(), OgonAssetError> {
    let submesh_value = node
        .attributes
        .get("submesh")
        .ok_or_else(|| OgonAssetError::MissingField("submesh.submesh".to_owned()))?;
    let submesh_json = ogon_value_to_json(submesh_value)?;
    let entries = expect_object(&submesh_json, "submesh")?;
    check_fields(
        entries,
        "submesh",
        &["material", "index_start", "index_count"],
    )?;
    let submesh = NativeSubmesh {
        material: read_string(entries, "submesh", "material")?.to_owned(),
        index_start: read_u32(
            field(entries, "submesh", "index_start")?,
            &join_path("submesh", "index_start"),
        )?,
        index_count: read_u32(
            field(entries, "submesh", "index_count")?,
            &join_path("submesh", "index_count"),
        )?,
    };
    let index = node
        .attributes
        .get("index")
        .and_then(ogon_value_as_i64)
        .unwrap_or(parts.submeshes.len() as i64) as usize;
    parts.submeshes.push((index, submesh));
    Ok(())
}

fn handle_skeleton_node(
    node: &crate::ogon::OgonNode,
    parts: &mut AssetParts,
) -> Result<(), OgonAssetError> {
    if parts.skeleton_found {
        return Err(OgonAssetError::DuplicateId(
            "Skeleton узел повторяется".to_owned(),
        ));
    }
    parts.skeleton_found = true;
    let id_value = node
        .attributes
        .get("id")
        .ok_or_else(|| OgonAssetError::MissingField("skeleton.id".to_owned()))?;
    parts.skeleton_id = Some(ogon_expect_string(id_value, "skeleton.id")?);
    Ok(())
}

fn handle_joint_node(
    node: &crate::ogon::OgonNode,
    parts: &mut AssetParts,
) -> Result<(), OgonAssetError> {
    let skeleton_value = node
        .attributes
        .get("skeleton")
        .ok_or_else(|| OgonAssetError::MissingField("joint.skeleton".to_owned()))?;
    let joint_skeleton_id = ogon_expect_string(skeleton_value, "joint.skeleton")?;
    if parts.skeleton_id.is_none() {
        parts.skeleton_id = Some(joint_skeleton_id);
    }
    let joint_value = node
        .attributes
        .get("joint")
        .ok_or_else(|| OgonAssetError::MissingField("joint.joint".to_owned()))?;
    let joint_json = ogon_value_to_json(joint_value)?;
    let joint = NativeJoint::from_json_value(&joint_json, "joint")?;
    let index = node
        .attributes
        .get("index")
        .and_then(ogon_value_as_i64)
        .unwrap_or(parts.joints.len() as i64) as usize;
    parts.joints.push((index, joint));
    Ok(())
}

fn handle_skin_node(
    node: &crate::ogon::OgonNode,
    parts: &mut AssetParts,
) -> Result<(), OgonAssetError> {
    if parts.skin.is_some() {
        return Err(OgonAssetError::DuplicateId(
            "Skin узел повторяется".to_owned(),
        ));
    }
    let skin_value = node
        .attributes
        .get("skin")
        .ok_or_else(|| OgonAssetError::MissingField("skin.skin".to_owned()))?;
    let skin_json = ogon_value_to_json(skin_value)?;
    parts.skin = Some(NativeSkin::from_json_value(&skin_json, "skin")?);
    Ok(())
}

fn handle_animation_node(
    node: &crate::ogon::OgonNode,
    parts: &mut AssetParts,
) -> Result<(), OgonAssetError> {
    let animation_value = node
        .attributes
        .get("animation")
        .ok_or_else(|| OgonAssetError::MissingField("animation.animation".to_owned()))?;
    let animation_json = ogon_value_to_json(animation_value)?;
    let animation = NativeAnimation::from_json_value(&animation_json, "animation")?;
    let index = node
        .attributes
        .get("index")
        .and_then(ogon_value_as_i64)
        .unwrap_or(parts.animations.len() as i64) as usize;
    parts.animations.push((index, animation));
    Ok(())
}

fn build_native_asset_from_parts(parts: AssetParts) -> Result<NativeAsset, OgonAssetError> {
    if !parts.asset_found {
        return Err(OgonAssetError::MissingField("@NativeAsset".to_owned()));
    }
    let mut submeshes = parts.submeshes;
    submeshes.sort_by_key(|(index, _)| *index);
    let submesh_list: Vec<NativeSubmesh> = submeshes.into_iter().map(|(_, value)| value).collect();
    let mut mesh = parts.mesh;
    if let Some(existing_mesh) = &mut mesh {
        existing_mesh.submeshes = submesh_list;
    } else if !submesh_list.is_empty() {
        return Err(OgonAssetError::InvalidReference(
            "подмеши без @Mesh".to_owned(),
        ));
    }

    let mut joints = parts.joints;
    joints.sort_by_key(|(index, _)| *index);
    let joint_list: Vec<NativeJoint> = joints.into_iter().map(|(_, value)| value).collect();
    let skeleton = if parts.skeleton_found || !joint_list.is_empty() {
        Some(NativeSkeleton {
            id: parts.skeleton_id.unwrap_or_else(|| "skeleton".to_owned()),
            joints: joint_list,
        })
    } else {
        None
    };

    let mut animations = parts.animations;
    animations.sort_by_key(|(index, _)| *index);
    let animation_list: Vec<NativeAnimation> =
        animations.into_iter().map(|(_, value)| value).collect();

    let asset = NativeAsset {
        version: NATIVE_ASSET_VERSION,
        id: parts
            .id
            .ok_or_else(|| OgonAssetError::MissingField("asset.id".to_owned()))?,
        name: parts
            .name
            .ok_or_else(|| OgonAssetError::MissingField("asset.name".to_owned()))?,
        units: parts
            .units
            .ok_or_else(|| OgonAssetError::MissingField("asset.units".to_owned()))?,
        axes: parts
            .axes
            .ok_or_else(|| OgonAssetError::MissingField("asset.axes".to_owned()))?,
        metadata: parts.metadata.unwrap_or_default(),
        materials: parts.materials,
        mesh,
        skeleton,
        skin: parts.skin,
        animations: animation_list,
    };
    asset
        .validate()
        .map_err(|error| OgonAssetError::Asset(error.to_string()))?;
    Ok(asset)
}
