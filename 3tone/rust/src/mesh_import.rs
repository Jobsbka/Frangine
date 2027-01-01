//! Mesh import axis, unit, handedness, and UV conventions.
//!
//! # Canonical engine conventions
//!
//! 3Tone stores meshes in a right-handed coordinate system with `+Y` up,
//! `+X` to the right, and `-Z` forward (`+Z` toward the viewer), matching the
//! camera/OpenGL conventions. The canonical position unit is metres;
//! [`MeshImportOptions::unit_scale`] converts source units to metres.
//!
//! UV origin is top-left (`v` grows downwards, matching engine textures/UI and
//! top-down `glTexImage2D` uploads). [`MeshImportOptions::flip_v`] maps
//! `[u, v] -> [u, 1 - v]` for sources such as OBJ whose `vt` origin is
//! bottom-left. Front faces use counter-clockwise (CCW) winding when viewed
//! from outside.
//!
//! # Source systems (`source -> engine`)
//!
//! Let `(x, y, z)` be a source point or direction. Up-axis alignment is a
//! right-handed rotation; the handedness flip is a reflection across the
//! canonical plane `z = 0` implemented as the GA sandwich `P * X * P` with
//! `P = Pga3d::plane(0, 0, 1, 0)`. For Z-up sources the rotation is applied
//! first and the canonical Z reflection second, so the source `+Z` up axis
//! always maps to canonical `+Y`:
//!
//! | [`CoordinateSystem`] | GA steps | `(x, y, z) ->` | determinant |
//! | --- | --- | --- | --- |
//! | `RightHandedYUp` | identity | `(x, y, z)` | `+1` |
//! | `RightHandedZUp` | `Motor::rotation(X, -90 deg)` | `(x, z, -y)` | `+1` |
//! | `LeftHandedYUp` | reflect Z | `(x, y, -z)` | `-1` |
//! | `LeftHandedZUp` | `Motor::rotation(X, -90 deg)`, then reflect Z | `(x, z, y)` | `-1` |
//!
//! Positions are converted as PGA3D point trivectors, scaled by `unit_scale`
//! in `f64`, and range-checked into `f32`. Normals, when present, are
//! converted as free directions through the same linear transformation
//! without `unit_scale` and normalised to unit length; zero or non-finite
//! normals are errors.
//!
//! # Winding and UVs
//!
//! Any transformation with determinant `-1` (both left-handed systems)
//! reverses every triangle's winding `[i0, i1, i2] -> [i0, i2, i1]`; trailing
//! indices that do not form a complete triangle are copied unchanged. This
//! keeps front faces CCW and makes the geometric normal of converted triangles
//! agree with the transformed vertex normals. `flip_v` maps
//! `[u, v] -> [u, 1 - v]`.
//!
//! # Errors and immutability
//!
//! Conversion never mutates the source mesh. Invalid options return
//! [`MeshImportError`] wrapped as [`AssetError::MeshImport`]; invalid source
//! mesh data returns [`AssetError::InvalidMesh`], size/allocation failures
//! return [`AssetError::SizeLimit`], and non-finite coordinates, overflow, or
//! degenerate normals return [`AssetError::Ga`].

use crate::assets::{
    normalize_direction, validate_mesh_data, validate_normals, AssetError, MeshAsset, Vertex3,
    MAX_MESH_INDICES, MAX_MESH_VERTICES,
};
use crate::ga::{GaError, Motor, Pga3d, EPSILON as GA_EPSILON};
use std::f32::consts::FRAC_PI_2;
use std::fmt;

/// Smallest accepted [`MeshImportOptions::unit_scale`].
pub const MIN_UNIT_SCALE: f32 = 1e-6;
/// Largest accepted [`MeshImportOptions::unit_scale`].
pub const MAX_UNIT_SCALE: f32 = 1e6;

/// Coordinate system of an imported mesh before conversion to the engine frame.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum CoordinateSystem {
    /// Right-handed, `+Y` up (already matches the canonical engine frame).
    RightHandedYUp,
    /// Right-handed, `+Z` up (e.g. CAD/Blender-style sources).
    RightHandedZUp,
    /// Left-handed, `+Y` up (e.g. DirectX-style sources).
    LeftHandedYUp,
    /// Left-handed, `+Z` up (e.g. Unreal-style sources).
    LeftHandedZUp,
}

impl CoordinateSystem {
    /// Whether the source frame is left-handed and therefore needs a
    /// determinant `-1` handedness reflection (and winding reversal).
    #[must_use]
    pub const fn is_left_handed(self) -> bool {
        match self {
            Self::RightHandedYUp | Self::RightHandedZUp => false,
            Self::LeftHandedYUp | Self::LeftHandedZUp => true,
        }
    }

    /// Source up axis as `'Y'` or `'Z'`.
    #[must_use]
    pub const fn up_axis(self) -> char {
        match self {
            Self::RightHandedYUp | Self::LeftHandedYUp => 'Y',
            Self::RightHandedZUp | Self::LeftHandedZUp => 'Z',
        }
    }

    /// Stable lowercase identifier used by [`Self::parse`] and config files.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RightHandedYUp => "right_handed_y_up",
            Self::RightHandedZUp => "right_handed_z_up",
            Self::LeftHandedYUp => "left_handed_y_up",
            Self::LeftHandedZUp => "left_handed_z_up",
        }
    }

    /// Parse a coordinate system by its exact lowercase [`Self::as_str`] name.
    ///
    /// Uppercase, mixed-case, and unknown names return
    /// [`MeshImportError::UnknownCoordinateSystem`].
    pub fn parse(text: &str) -> Result<Self, MeshImportError> {
        match text {
            "right_handed_y_up" => Ok(Self::RightHandedYUp),
            "right_handed_z_up" => Ok(Self::RightHandedZUp),
            "left_handed_y_up" => Ok(Self::LeftHandedYUp),
            "left_handed_z_up" => Ok(Self::LeftHandedZUp),
            _ => Err(MeshImportError::UnknownCoordinateSystem),
        }
    }

    const fn needs_z_up_rotation(self) -> bool {
        matches!(self, Self::RightHandedZUp | Self::LeftHandedZUp)
    }
}

impl fmt::Display for CoordinateSystem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Typed errors for mesh import options and coordinate-system parsing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MeshImportError {
    /// `unit_scale` is non-finite or outside `1e-6..=1e6`.
    InvalidUnitScale(f32),
    /// A coordinate-system name did not match any [`CoordinateSystem::as_str`].
    UnknownCoordinateSystem,
}

impl fmt::Display for MeshImportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidUnitScale(scale) => write!(
                f,
                "недопустимый масштаб единиц импорта меша {scale}: ожидается конечное значение в диапазоне [{MIN_UNIT_SCALE}, {MAX_UNIT_SCALE}]"
            ),
            Self::UnknownCoordinateSystem => f.write_str("неизвестное имя системы координат меша"),
        }
    }
}

impl std::error::Error for MeshImportError {}

/// Options controlling conversion of an imported mesh into the engine frame.
///
/// See the [module documentation](self) for the canonical conventions and the
/// exact per-system formulas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshImportOptions {
    /// Coordinate system of the source mesh.
    pub source: CoordinateSystem,
    /// Positive finite scale applied only to positions (source units -> metres).
    pub unit_scale: f32,
    /// When true, flips the V texture coordinate `v -> 1 - v`.
    pub flip_v: bool,
}

impl MeshImportOptions {
    /// Identity conversion: right-handed Y-up, scale `1.0`, no V flip.
    ///
    /// This matches the historical [`MeshAsset::from_obj`] convention.
    #[must_use]
    pub const fn identity() -> Self {
        Self {
            source: CoordinateSystem::RightHandedYUp,
            unit_scale: 1.0,
            flip_v: false,
        }
    }

    /// Typical Wavefront OBJ import: right-handed Y-up, scale `1.0`, `flip_v = true`.
    #[must_use]
    pub const fn obj_default() -> Self {
        Self {
            source: CoordinateSystem::RightHandedYUp,
            unit_scale: 1.0,
            flip_v: true,
        }
    }

    /// Whether these options perform no conversion at all.
    ///
    /// Returns `true` only for exact identity options: right-handed `+Y` up,
    /// `unit_scale == 1.0`, and `flip_v == false` (all fields compared
    /// exactly). Callers may use this to skip per-vertex coordinate/UV/index
    /// conversion while still validating and normalizing input data.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        self.source == CoordinateSystem::RightHandedYUp && self.unit_scale == 1.0 && !self.flip_v
    }

    /// Validate `unit_scale` (finite, within `1e-6..=1e6`).
    ///
    /// Returns [`MeshImportError::InvalidUnitScale`] for zero, negative,
    /// `NaN`, infinite, or out-of-range values without panicking.
    pub fn validate(&self) -> Result<(), MeshImportError> {
        if !self.unit_scale.is_finite()
            || self.unit_scale < MIN_UNIT_SCALE
            || self.unit_scale > MAX_UNIT_SCALE
        {
            return Err(MeshImportError::InvalidUnitScale(self.unit_scale));
        }
        Ok(())
    }
}

impl Default for MeshImportOptions {
    fn default() -> Self {
        Self::identity()
    }
}

/// Convert `mesh` from `options.source` into the canonical engine frame.
///
/// The source mesh is never mutated. Positions are transformed through PGA3D
/// point trivectors (rotation and, for left-handed sources, plane reflection),
/// scaled by `options.unit_scale` with checked `f64 -> f32` conversion. Normals
/// are transformed as free directions without scaling and normalised to unit
/// length; a zero or near-zero normal returns [`AssetError::Ga`] with
/// [`GaError::DegenerateNorm`]. Left-handed source systems (determinant `-1`)
/// reverse triangle winding. `options.flip_v` maps UVs `[u, v] -> [u, 1 - v]`.
///
/// See the [module documentation](self) for the formulas and error policy.
pub fn convert_mesh(mesh: &MeshAsset, options: MeshImportOptions) -> Result<MeshAsset, AssetError> {
    options.validate()?;
    if mesh.vertices.len() > MAX_MESH_VERTICES || mesh.indices.len() > MAX_MESH_INDICES {
        return Err(AssetError::SizeLimit);
    }
    validate_mesh_data(&mesh.vertices, &mesh.indices)?;
    if let Some(normals) = mesh.normals() {
        validate_normals(normals, mesh.vertices.len())?;
    }

    let transform = MeshTransform::for_source(options.source)?;

    let mut vertices = Vec::new();
    vertices
        .try_reserve(mesh.vertices.len())
        .map_err(|_| AssetError::SizeLimit)?;
    for vertex in &mesh.vertices {
        let transformed = transform.position(vertex.position)?;
        let position = scale_position(transformed, options.unit_scale)?;
        let uv = flip_uv(vertex.uv, options.flip_v)?;
        vertices.push(Vertex3::new(position, uv));
    }

    let indices = convert_indices(&mesh.indices, options.source.is_left_handed())?;

    let mut converted_normals = None;
    if let Some(normals) = mesh.normals() {
        let mut out = Vec::new();
        out.try_reserve(normals.len())
            .map_err(|_| AssetError::SizeLimit)?;
        for normal in normals {
            let transformed = transform.direction(*normal)?;
            out.push(normalize_direction(transformed)?);
        }
        converted_normals = Some(out);
    }

    let converted = MeshAsset::new(vertices, indices)?;
    match converted_normals {
        Some(normals) => converted.with_normals(normals),
        None => Ok(converted),
    }
}

/// Precomputed GA operators for one source coordinate system.
struct MeshTransform {
    rotation_x: Option<Motor>,
    reflect_z: Option<Pga3d>,
}

impl MeshTransform {
    fn for_source(source: CoordinateSystem) -> Result<Self, AssetError> {
        let rotation_x = if source.needs_z_up_rotation() {
            Some(Motor::rotation([1.0, 0.0, 0.0], -FRAC_PI_2)?)
        } else {
            None
        };
        let reflect_z = if source.is_left_handed() {
            Some(Pga3d::plane(0.0, 0.0, 1.0, 0.0)?)
        } else {
            None
        };
        Ok(Self {
            rotation_x,
            reflect_z,
        })
    }

    fn apply(&self, value: Pga3d) -> Result<Pga3d, AssetError> {
        let mut value = value;
        if let Some(motor) = self.rotation_x {
            value = motor.apply_multivector(&value)?;
        }
        if let Some(plane) = self.reflect_z {
            value = plane.geometric_product(&value)?.geometric_product(&plane)?;
        }
        Ok(value)
    }

    fn position(&self, point: [f32; 3]) -> Result<[f32; 3], AssetError> {
        let point = Pga3d::point_from_array(point)?;
        let transformed = self.apply(point)?;
        Ok(transformed.extract_point(GA_EPSILON)?)
    }

    fn direction(&self, direction: [f32; 3]) -> Result<[f32; 3], AssetError> {
        let ideal = Pga3d::point_homogeneous(direction[0], direction[1], direction[2], 0.0)?;
        let transformed = self.apply(ideal)?;
        extract_ideal_direction(&transformed)
    }
}

fn extract_ideal_direction(value: &Pga3d) -> Result<[f32; 3], AssetError> {
    let coeffs = value.coefficients();
    Ok([
        checked_f64_to_f32(-f64::from(coeffs[14]))?,
        checked_f64_to_f32(f64::from(coeffs[13]))?,
        checked_f64_to_f32(-f64::from(coeffs[11]))?,
    ])
}

fn checked_f64_to_f32(value: f64) -> Result<f32, GaError> {
    if !value.is_finite() || value.abs() > f64::from(f32::MAX) {
        return Err(GaError::NonFinite);
    }
    Ok(value as f32)
}

fn scale_position(position: [f32; 3], unit_scale: f32) -> Result<[f32; 3], AssetError> {
    let mut scaled = [0.0f32; 3];
    for (index, component) in position.into_iter().enumerate() {
        scaled[index] = checked_f64_to_f32(f64::from(component) * f64::from(unit_scale))?;
    }
    Ok(scaled)
}

fn flip_uv(uv: [f32; 2], flip_v: bool) -> Result<[f32; 2], AssetError> {
    let flipped = if flip_v { [uv[0], 1.0 - uv[1]] } else { uv };
    if flipped.iter().any(|component| !component.is_finite()) {
        return Err(AssetError::InvalidMesh);
    }
    Ok(flipped)
}

fn convert_indices(indices: &[u32], reverse_winding: bool) -> Result<Vec<u32>, AssetError> {
    let mut out = Vec::new();
    out.try_reserve(indices.len())
        .map_err(|_| AssetError::SizeLimit)?;
    if reverse_winding {
        for triangle in indices.chunks_exact(3) {
            out.push(triangle[0]);
            out.push(triangle[2]);
            out.push(triangle[1]);
        }
        let remainder_start = indices.len() - indices.len() % 3;
        out.extend_from_slice(&indices[remainder_start..]);
    } else {
        out.extend_from_slice(indices);
    }
    Ok(out)
}

/// Maximum accepted OBJ source size in bytes.
pub const MAX_OBJ_BYTES: usize = 8 * 1024 * 1024;
/// Maximum accepted OBJ source lines.
pub const MAX_OBJ_LINES: usize = 250_000;
/// Maximum accepted OBJ face records.
pub const MAX_OBJ_FACES: usize = 100_000;
/// Maximum accepted OBJ vertex/uv/normal records each.
pub const MAX_OBJ_ATTRIBUTES: usize = 100_000;

/// Limits for strict OBJ import.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ObjImportLimits {
    /// Maximum source text size in bytes.
    pub max_bytes: usize,
    /// Maximum number of lines.
    pub max_lines: usize,
    /// Maximum position records.
    pub max_positions: usize,
    /// Maximum UV records.
    pub max_uvs: usize,
    /// Maximum normal records.
    pub max_normals: usize,
    /// Maximum face records.
    pub max_faces: usize,
    /// Maximum produced indices.
    pub max_indices: usize,
}

impl ObjImportLimits {
    /// Conservative default limits.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_bytes: MAX_OBJ_BYTES,
            max_lines: MAX_OBJ_LINES,
            max_positions: MAX_MESH_VERTICES,
            max_uvs: MAX_MESH_VERTICES,
            max_normals: MAX_MESH_VERTICES,
            max_faces: MAX_OBJ_FACES,
            max_indices: MAX_MESH_INDICES,
        }
    }
}

impl Default for ObjImportLimits {
    fn default() -> Self {
        Self::new()
    }
}

/// Typed errors for strict OBJ import.
#[derive(Debug)]
pub enum ObjImportError {
    /// Input exceeded configured size/count limits.
    LimitExceeded(&'static str),
    /// Line/syntax/semantic OBJ format error.
    InvalidFormat {
        /// One-based source line number.
        line: usize,
        /// Static description of the format error.
        message: &'static str,
    },
    /// Numeric value is NaN/Inf or out of range.
    InvalidNumber {
        /// One-based source line number.
        line: usize,
    },
    /// OBJ index is invalid (zero or out of range).
    InvalidIndex {
        /// One-based source line number.
        line: usize,
    },
    /// A face is degenerate.
    DegenerateFace {
        /// One-based source line number.
        line: usize,
    },
    /// Mesh/options conversion or asset construction error.
    Asset(AssetError),
}

impl fmt::Display for ObjImportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LimitExceeded(what) => write!(f, "превышен лимит OBJ-импорта: {what}"),
            Self::InvalidFormat { line, message } => {
                write!(f, "некорректный OBJ в строке {line}: {message}")
            }
            Self::InvalidNumber { line } => {
                write!(f, "некорректное число (NaN/Inf/формат) в строке {line}")
            }
            Self::InvalidIndex { line } => write!(f, "некорректный индекс OBJ в строке {line}"),
            Self::DegenerateFace { line } => write!(f, "вырожденная грань OBJ в строке {line}"),
            Self::Asset(error) => write!(f, "ошибка данных меша: {error}"),
        }
    }
}

impl std::error::Error for ObjImportError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Asset(error) => Some(error),
            _ => None,
        }
    }
}

impl From<AssetError> for ObjImportError {
    fn from(value: AssetError) -> Self {
        Self::Asset(value)
    }
}

impl From<MeshImportError> for ObjImportError {
    fn from(value: MeshImportError) -> Self {
        Self::Asset(AssetError::MeshImport(value))
    }
}

fn parse_obj_float(token: &str, line: usize) -> Result<f32, ObjImportError> {
    let value: f32 = token
        .parse()
        .map_err(|_| ObjImportError::InvalidNumber { line })?;
    if !value.is_finite() {
        return Err(ObjImportError::InvalidNumber { line });
    }
    Ok(value)
}

fn parse_obj_index_token(token: &str, count: usize, line: usize) -> Result<usize, ObjImportError> {
    if token.is_empty() || count == 0 {
        return Err(ObjImportError::InvalidIndex { line });
    }
    let raw: i64 = token
        .parse()
        .map_err(|_| ObjImportError::InvalidIndex { line })?;
    if raw == 0 {
        return Err(ObjImportError::InvalidIndex { line });
    }
    let resolved = if raw > 0 {
        usize::try_from(raw - 1).map_err(|_| ObjImportError::InvalidIndex { line })?
    } else {
        let abs = usize::try_from(
            raw.checked_abs()
                .ok_or(ObjImportError::InvalidIndex { line })?,
        )
        .map_err(|_| ObjImportError::InvalidIndex { line })?;
        if abs > count {
            return Err(ObjImportError::InvalidIndex { line });
        }
        count - abs
    };
    if resolved >= count {
        return Err(ObjImportError::InvalidIndex { line });
    }
    Ok(resolved)
}

#[derive(Clone, Copy, Debug)]
struct ObjFaceRef {
    position: usize,
    uv: Option<usize>,
    normal: Option<usize>,
}

fn parse_obj_face_ref(
    token: &str,
    position_count: usize,
    uv_count: usize,
    normal_count: usize,
    line: usize,
) -> Result<ObjFaceRef, ObjImportError> {
    let mut parts = token.split('/');
    let p = parts.next().ok_or(ObjImportError::InvalidFormat {
        line,
        message: "пустая ссылка вершины",
    })?;
    let position = parse_obj_index_token(p, position_count, line)?;
    let uv = match parts.next() {
        None | Some("") => None,
        Some(value) => Some(parse_obj_index_token(value, uv_count, line)?),
    };
    let normal = match parts.next() {
        None | Some("") => None,
        Some(value) => Some(parse_obj_index_token(value, normal_count, line)?),
    };
    if parts.next().is_some() {
        return Err(ObjImportError::InvalidFormat {
            line,
            message: "слишком много компонентов в ссылке грани",
        });
    }
    Ok(ObjFaceRef {
        position,
        uv,
        normal,
    })
}

#[derive(Default)]
struct ObjImportState {
    positions: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    normals: Vec<[f32; 3]>,
    vertices: Vec<Vertex3>,
    out_normals: Vec<[f32; 3]>,
    indices: Vec<u32>,
    saw_normal: bool,
    saw_face: bool,
    line_count: usize,
}

impl ObjImportState {
    fn parse_tag(
        &mut self,
        tag: &str,
        parts: std::str::SplitWhitespace<'_>,
        line_no: usize,
        limits: &ObjImportLimits,
    ) -> Result<(), ObjImportError> {
        match tag {
            "v" => {
                let coords: Vec<f32> = parts
                    .map(|t| parse_obj_float(t, line_no))
                    .collect::<Result<_, _>>()?;
                if coords.len() < 3 {
                    return Err(ObjImportError::InvalidFormat {
                        line: line_no,
                        message: "позиция v должна иметь 3 компонента",
                    });
                }
                if self.positions.len() >= limits.max_positions {
                    return Err(ObjImportError::LimitExceeded("число вершин"));
                }
                self.positions.push([coords[0], coords[1], coords[2]]);
            }
            "vt" => {
                let coords: Vec<f32> = parts
                    .map(|t| parse_obj_float(t, line_no))
                    .collect::<Result<_, _>>()?;
                if coords.len() < 2 {
                    return Err(ObjImportError::InvalidFormat {
                        line: line_no,
                        message: "UV vt должна иметь 2 компонента",
                    });
                }
                if self.uvs.len() >= limits.max_uvs {
                    return Err(ObjImportError::LimitExceeded("число UV"));
                }
                self.uvs.push([coords[0], coords[1]]);
            }
            "vn" => {
                let coords: Vec<f32> = parts
                    .map(|t| parse_obj_float(t, line_no))
                    .collect::<Result<_, _>>()?;
                if coords.len() < 3 {
                    return Err(ObjImportError::InvalidFormat {
                        line: line_no,
                        message: "нормаль vn должна иметь 3 компонента",
                    });
                }
                if self.normals.len() >= limits.max_normals {
                    return Err(ObjImportError::LimitExceeded("число нормалей"));
                }
                let n = [coords[0], coords[1], coords[2]];
                // Reject NaN/Inf already done; reject degenerate normals.
                let len = (f64::from(n[0]) * f64::from(n[0])
                    + f64::from(n[1]) * f64::from(n[1])
                    + f64::from(n[2]) * f64::from(n[2]))
                .sqrt();
                if !len.is_finite() || len <= f64::from(GA_EPSILON) {
                    return Err(ObjImportError::InvalidFormat {
                        line: line_no,
                        message: "вырожденная нормаль",
                    });
                }
                self.normals.push(n);
            }
            "f" => self.parse_face(parts, line_no, limits)?,
            // Tags such as "o", "g", "s", "mtllib", "usemtl", "l" and unknown
            // tags are ignored for OBJ compatibility (deterministic).
            _ => {}
        }
        Ok(())
    }

    fn parse_face(
        &mut self,
        parts: std::str::SplitWhitespace<'_>,
        line_no: usize,
        limits: &ObjImportLimits,
    ) -> Result<(), ObjImportError> {
        self.saw_face = true;
        if self.positions.is_empty() {
            return Err(ObjImportError::InvalidFormat {
                line: line_no,
                message: "грань до объявления вершин",
            });
        }
        let refs: Vec<ObjFaceRef> = parts
            .map(|t| {
                parse_obj_face_ref(
                    t,
                    self.positions.len(),
                    self.uvs.len(),
                    self.normals.len(),
                    line_no,
                )
            })
            .collect::<Result<_, _>>()?;
        if refs.len() < 3 {
            return Err(ObjImportError::InvalidFormat {
                line: line_no,
                message: "грань должна иметь минимум 3 вершины",
            });
        }
        // fan triangulation
        for tri in 1..(refs.len() - 1) {
            let tri_refs = [refs[0], refs[tri], refs[tri + 1]];
            let mut tri_indices = [0u32; 3];
            for (slot, r) in tri_refs.iter().enumerate() {
                let uv = r.uv.map_or([0.0, 0.0], |i| self.uvs[i]);
                let pos = self.positions[r.position];
                let normal = r.normal.map(|i| self.normals[i]);
                if normal.is_some() {
                    self.saw_normal = true;
                }
                if self.vertices.len() >= MAX_MESH_VERTICES {
                    return Err(ObjImportError::LimitExceeded("число выходных вершин"));
                }
                let idx = u32::try_from(self.vertices.len())
                    .map_err(|_| ObjImportError::LimitExceeded("число выходных вершин"))?;
                self.vertices.push(Vertex3::new(pos, uv));
                if let Some(n) = normal {
                    // keep out_normals aligned with vertices
                    if self.out_normals.len() != self.vertices.len() - 1 {
                        // fill missing normals if mixed; reject inconsistency
                        return Err(ObjImportError::InvalidFormat {
                            line: line_no,
                            message: "несогласованное использование нормалей",
                        });
                    }
                    self.out_normals.push(n);
                } else if self.saw_normal {
                    return Err(ObjImportError::InvalidFormat {
                        line: line_no,
                        message: "несогласованное использование нормалей",
                    });
                }
                tri_indices[slot] = idx;
            }
            // reject degenerate triangle (all same position index in source)
            if tri_refs[0].position == tri_refs[1].position
                || tri_refs[1].position == tri_refs[2].position
                || tri_refs[0].position == tri_refs[2].position
            {
                return Err(ObjImportError::DegenerateFace { line: line_no });
            }
            if self.indices.len() + 3 > limits.max_indices {
                return Err(ObjImportError::LimitExceeded("число индексов"));
            }
            self.indices.extend_from_slice(&tri_indices);
        }
        Ok(())
    }
}

/// Strict deterministic OBJ import with limits, validation and coordinate conversion.
pub fn import_obj_strict(
    text: &str,
    options: MeshImportOptions,
    limits: ObjImportLimits,
) -> Result<MeshAsset, ObjImportError> {
    options.validate()?;
    if text.len() > limits.max_bytes {
        return Err(ObjImportError::LimitExceeded("размер исходника"));
    }
    let mut state = ObjImportState::default();
    for (line_index, raw_line) in text.lines().enumerate() {
        state.line_count += 1;
        if state.line_count > limits.max_lines {
            return Err(ObjImportError::LimitExceeded("число строк"));
        }
        let line_no = line_index + 1;
        let line = match raw_line.split('#').next() {
            Some(l) => l.trim(),
            None => "",
        };
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(tag) = parts.next() else { continue };
        state.parse_tag(tag, parts, line_no, &limits)?;
        if state.saw_face && (state.indices.len() / 3) > limits.max_faces {
            return Err(ObjImportError::LimitExceeded("число граней"));
        }
    }

    if !state.saw_face || state.vertices.is_empty() || state.indices.is_empty() {
        return Err(ObjImportError::InvalidFormat {
            line: state.line_count.max(1),
            message: "OBJ не содержит валидных граней",
        });
    }
    if state.vertices.len() > MAX_MESH_VERTICES || state.indices.len() > MAX_MESH_INDICES {
        return Err(ObjImportError::LimitExceeded("лимит меша"));
    }

    let mut mesh = MeshAsset::new(state.vertices, state.indices).map_err(ObjImportError::Asset)?;
    if state.saw_normal {
        if state.out_normals.len() != mesh.vertices.len() {
            return Err(ObjImportError::InvalidFormat {
                line: state.line_count.max(1),
                message: "несогласованное число нормалей",
            });
        }
        mesh = mesh
            .with_normals(state.out_normals)
            .map_err(ObjImportError::Asset)?;
    }
    convert_mesh(&mesh, options).map_err(ObjImportError::Asset)
}

#[cfg(test)]
mod tests {
    use super::{
        convert_mesh, CoordinateSystem, MeshImportError, MeshImportOptions, MAX_UNIT_SCALE,
        MIN_UNIT_SCALE,
    };
    use crate::assets::{AssetError, MeshAsset, Vertex3};
    use crate::ga::GaError;

    const TOL: f32 = 1e-5;
    const SQRT_14: f32 = 3.741_657_3;

    fn assert_close(actual: [f32; 3], expected: [f32; 3]) {
        for index in 0..3 {
            assert!(
                (actual[index] - expected[index]).abs() <= TOL,
                "component {index}: actual {actual:?}, expected {expected:?}"
            );
        }
    }

    fn assert_uv_close(actual: [f32; 2], expected: [f32; 2]) {
        assert!((actual[0] - expected[0]).abs() <= TOL);
        assert!((actual[1] - expected[1]).abs() <= TOL);
    }

    fn single_vertex_mesh(position: [f32; 3], uv: [f32; 2], normal: Option<[f32; 3]>) -> MeshAsset {
        let mesh = MeshAsset::new(vec![Vertex3::new(position, uv)], Vec::new()).unwrap();
        match normal {
            Some(normal) => mesh.with_normals(vec![normal]).unwrap(),
            None => mesh,
        }
    }

    fn triangle_mesh(normal: Option<[f32; 3]>) -> MeshAsset {
        let vertices = vec![
            Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0]),
            Vertex3::new([1.0, 0.0, 0.0], [1.0, 0.0]),
            Vertex3::new([0.0, 1.0, 0.0], [0.0, 1.0]),
        ];
        let mesh = MeshAsset::new(vertices, vec![0, 1, 2]).unwrap();
        match normal {
            Some(normal) => mesh.with_normals(vec![normal; 3]).unwrap(),
            None => mesh,
        }
    }

    fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    }

    fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }

    fn normalize(vector: [f32; 3]) -> [f32; 3] {
        let length = (vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]).sqrt();
        [vector[0] / length, vector[1] / length, vector[2] / length]
    }

    fn geometric_normal(mesh: &MeshAsset) -> [f32; 3] {
        let p0 = mesh.vertices[mesh.indices[0] as usize].position;
        let p1 = mesh.vertices[mesh.indices[1] as usize].position;
        let p2 = mesh.vertices[mesh.indices[2] as usize].position;
        normalize(cross(sub(p1, p0), sub(p2, p0)))
    }

    #[test]
    fn coordinate_system_metadata_and_parse_are_strict() {
        let cases = [
            (
                CoordinateSystem::RightHandedYUp,
                false,
                'Y',
                "right_handed_y_up",
            ),
            (
                CoordinateSystem::RightHandedZUp,
                false,
                'Z',
                "right_handed_z_up",
            ),
            (
                CoordinateSystem::LeftHandedYUp,
                true,
                'Y',
                "left_handed_y_up",
            ),
            (
                CoordinateSystem::LeftHandedZUp,
                true,
                'Z',
                "left_handed_z_up",
            ),
        ];
        for (system, left_handed, up_axis, name) in cases {
            assert_eq!(system.is_left_handed(), left_handed);
            assert_eq!(system.up_axis(), up_axis);
            assert_eq!(system.as_str(), name);
            assert_eq!(system.to_string(), name);
            assert_eq!(CoordinateSystem::parse(name), Ok(system));
            assert_eq!(
                CoordinateSystem::parse(&name.to_uppercase()),
                Err(MeshImportError::UnknownCoordinateSystem)
            );
        }
        assert_eq!(
            CoordinateSystem::parse("z_up"),
            Err(MeshImportError::UnknownCoordinateSystem)
        );
        assert_eq!(
            CoordinateSystem::parse(" right_handed_y_up"),
            Err(MeshImportError::UnknownCoordinateSystem)
        );
        assert_eq!(
            CoordinateSystem::parse(""),
            Err(MeshImportError::UnknownCoordinateSystem)
        );
    }

    #[test]
    fn all_systems_convert_known_points_directions_and_normals() {
        let cases = [
            (
                CoordinateSystem::RightHandedYUp,
                [1.0, 2.0, 3.0],
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
                [1.0, 2.0, 3.0],
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
            ),
            (
                CoordinateSystem::RightHandedZUp,
                [1.0, 2.0, 3.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 3.0, -2.0],
                [0.0, 0.0, -1.0],
                [0.0, 1.0, 0.0],
            ),
            (
                CoordinateSystem::LeftHandedYUp,
                [1.0, 2.0, 3.0],
                [0.0, 0.0, -1.0],
                [0.0, 1.0, 0.0],
                [1.0, 2.0, -3.0],
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
            ),
            (
                CoordinateSystem::LeftHandedZUp,
                [1.0, 2.0, 3.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 3.0, 2.0],
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
            ),
        ];

        for (
            system,
            point,
            normal_z,
            direction_y,
            expected_point,
            expected_normal_z,
            expected_direction_y,
        ) in cases
        {
            let options = MeshImportOptions {
                source: system,
                unit_scale: 1.0,
                flip_v: false,
            };
            let mesh = single_vertex_mesh(point, [0.25, 0.75], Some(normal_z));
            let original = mesh.clone();
            let converted = convert_mesh(&mesh, options).unwrap();
            assert_eq!(mesh, original, "source mesh must not be mutated");
            assert_eq!(converted.vertices.len(), 1);
            assert_close(converted.vertices[0].position, expected_point);
            assert_eq!(converted.vertices[0].uv, [0.25, 0.75]);
            let normals = converted.normals().unwrap();
            assert_eq!(normals.len(), 1);
            assert_close(normals[0], expected_normal_z);

            let direction_mesh = single_vertex_mesh([0.0; 3], [0.0; 2], Some(direction_y));
            let converted = convert_mesh(&direction_mesh, options).unwrap();
            assert_close(converted.normals().unwrap()[0], expected_direction_y);
        }
    }

    #[test]
    fn z_up_systems_map_source_up_and_forward_axes() {
        // Right-handed Z-up: source +Z up and +Y forward become +Y up and -Z forward.
        let z_up = MeshAsset::new(
            vec![
                Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0]),
                Vertex3::new([0.0, 0.0, 1.0], [0.0, 0.0]),
                Vertex3::new([0.0, 1.0, 0.0], [0.0, 0.0]),
            ],
            Vec::new(),
        )
        .unwrap();
        let converted = convert_mesh(
            &z_up,
            MeshImportOptions {
                source: CoordinateSystem::RightHandedZUp,
                ..MeshImportOptions::identity()
            },
        )
        .unwrap();
        assert_close(converted.vertices[1].position, [0.0, 1.0, 0.0]);
        assert_close(converted.vertices[2].position, [0.0, 0.0, -1.0]);

        // Left-handed Z-up also keeps the source +Z up axis mapped to +Y up.
        let converted = convert_mesh(
            &z_up,
            MeshImportOptions {
                source: CoordinateSystem::LeftHandedZUp,
                ..MeshImportOptions::identity()
            },
        )
        .unwrap();
        assert_close(converted.vertices[1].position, [0.0, 1.0, 0.0]);
        assert_close(converted.vertices[2].position, [0.0, 0.0, 1.0]);
    }

    #[test]
    fn normals_are_transformed_and_normalized_for_every_system() {
        let source_normal = [1.0, 2.0, 3.0];
        let expected = [
            (
                CoordinateSystem::RightHandedYUp,
                [1.0 / SQRT_14, 2.0 / SQRT_14, 3.0 / SQRT_14],
            ),
            (
                CoordinateSystem::RightHandedZUp,
                [1.0 / SQRT_14, 3.0 / SQRT_14, -2.0 / SQRT_14],
            ),
            (
                CoordinateSystem::LeftHandedYUp,
                [1.0 / SQRT_14, 2.0 / SQRT_14, -3.0 / SQRT_14],
            ),
            (
                CoordinateSystem::LeftHandedZUp,
                [1.0 / SQRT_14, 3.0 / SQRT_14, 2.0 / SQRT_14],
            ),
        ];
        for (system, expected_normal) in expected {
            let mesh = single_vertex_mesh([0.0; 3], [0.0; 2], Some(source_normal));
            let converted = convert_mesh(
                &mesh,
                MeshImportOptions {
                    source: system,
                    ..MeshImportOptions::identity()
                },
            )
            .unwrap();
            let normal = converted.normals().unwrap()[0];
            assert_close(normal, expected_normal);
            let length =
                (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
            assert!((length - 1.0).abs() <= TOL);
        }
    }

    #[test]
    fn left_handed_systems_reverse_winding_and_match_geometric_normals() {
        let source = triangle_mesh(Some([0.0, 0.0, 1.0]));
        for (system, expected_point2, expected_normal, expected_indices) in [
            (
                CoordinateSystem::RightHandedYUp,
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                vec![0, 1, 2],
            ),
            (
                CoordinateSystem::RightHandedZUp,
                [0.0, 0.0, -1.0],
                [0.0, 1.0, 0.0],
                vec![0, 1, 2],
            ),
            (
                CoordinateSystem::LeftHandedYUp,
                [0.0, 1.0, 0.0],
                [0.0, 0.0, -1.0],
                vec![0, 2, 1],
            ),
            (
                CoordinateSystem::LeftHandedZUp,
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
                vec![0, 2, 1],
            ),
        ] {
            let converted = convert_mesh(
                &source,
                MeshImportOptions {
                    source: system,
                    ..MeshImportOptions::identity()
                },
            )
            .unwrap();
            assert_eq!(converted.indices, expected_indices);
            assert_close(converted.vertices[2].position, expected_point2);
            let normal = converted.normals().unwrap()[0];
            assert_close(normal, expected_normal);
            assert_close(geometric_normal(&converted), normal);
            if system.is_left_handed() {
                let p0 = converted.vertices[0].position;
                let p1 = converted.vertices[1].position;
                let p2 = converted.vertices[2].position;
                let unreversed = normalize(cross(sub(p1, p0), sub(p2, p0)));
                assert_close(unreversed, [-normal[0], -normal[1], -normal[2]]);
            }
        }
    }

    #[test]
    fn left_handed_winding_reversal_handles_multiple_triangles_and_remainder() {
        let vertices = vec![
            Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0]),
            Vertex3::new([1.0, 0.0, 0.0], [0.0, 0.0]),
            Vertex3::new([0.0, 1.0, 0.0], [0.0, 0.0]),
            Vertex3::new([1.0, 1.0, 0.0], [0.0, 0.0]),
        ];
        let mesh = MeshAsset::new(vertices, vec![0, 1, 2, 1, 3, 2, 0]).unwrap();
        let converted = convert_mesh(
            &mesh,
            MeshImportOptions {
                source: CoordinateSystem::LeftHandedYUp,
                ..MeshImportOptions::identity()
            },
        )
        .unwrap();
        assert_eq!(converted.indices, vec![0, 2, 1, 1, 2, 3, 0]);
    }

    #[test]
    fn unit_scale_scales_positions_but_not_normals() {
        let mesh = single_vertex_mesh([100.0, -200.0, 50.0], [0.25, 0.75], Some([0.0, 0.0, 2.0]));
        let cm = convert_mesh(
            &mesh,
            MeshImportOptions {
                unit_scale: 0.01,
                ..MeshImportOptions::identity()
            },
        )
        .unwrap();
        assert_close(cm.vertices[0].position, [1.0, -2.0, 0.5]);
        assert_close(cm.normals().unwrap()[0], [0.0, 0.0, 1.0]);
        assert_eq!(cm.vertices[0].uv, [0.25, 0.75]);

        let inch = convert_mesh(
            &mesh,
            MeshImportOptions {
                unit_scale: 2.54,
                ..MeshImportOptions::identity()
            },
        )
        .unwrap();
        assert_close(inch.vertices[0].position, [254.0, -508.0, 127.0]);
        assert_close(inch.normals().unwrap()[0], [0.0, 0.0, 1.0]);

        let lh_scaled = convert_mesh(
            &mesh,
            MeshImportOptions {
                source: CoordinateSystem::LeftHandedZUp,
                unit_scale: 0.01,
                flip_v: false,
            },
        )
        .unwrap();
        // (x, y, z) -> (x, z, y) then scaled by 0.01.
        assert_close(lh_scaled.vertices[0].position, [1.0, 0.5, -2.0]);
        assert_close(lh_scaled.normals().unwrap()[0], [0.0, 1.0, 0.0]);
    }

    #[test]
    fn flip_v_maps_only_v_and_obj_default_flips_v() {
        let mesh = MeshAsset::new(
            vec![
                Vertex3::new([0.0, 0.0, 0.0], [0.25, 0.75]),
                Vertex3::new([1.0, 0.0, 0.0], [0.0, 0.0]),
                Vertex3::new([0.0, 1.0, 0.0], [1.0, 1.0]),
            ],
            vec![0, 1, 2],
        )
        .unwrap();
        let identity = convert_mesh(&mesh, MeshImportOptions::identity()).unwrap();
        assert_uv_close(identity.vertices[0].uv, [0.25, 0.75]);
        assert_eq!(identity.indices, vec![0, 1, 2]);

        let flipped = convert_mesh(&mesh, MeshImportOptions::obj_default()).unwrap();
        assert_uv_close(flipped.vertices[0].uv, [0.25, 0.25]);
        assert_uv_close(flipped.vertices[1].uv, [0.0, 1.0]);
        assert_uv_close(flipped.vertices[2].uv, [1.0, 0.0]);
        assert_eq!(flipped.indices, vec![0, 1, 2]);

        let default = MeshImportOptions::default();
        assert_eq!(default, MeshImportOptions::identity());
        assert_eq!(default.source, CoordinateSystem::RightHandedYUp);
        assert_eq!(default.unit_scale, 1.0);
        assert!(!default.flip_v);
        let obj = MeshImportOptions::obj_default();
        assert_eq!(obj.source, CoordinateSystem::RightHandedYUp);
        assert_eq!(obj.unit_scale, 1.0);
        assert!(obj.flip_v);
    }

    #[test]
    fn options_validate_accepts_bounds_and_rejects_bad_scales() {
        for scale in [MIN_UNIT_SCALE, 0.01, 1.0, 2.54, MAX_UNIT_SCALE] {
            let options = MeshImportOptions {
                unit_scale: scale,
                ..MeshImportOptions::identity()
            };
            assert_eq!(options.validate(), Ok(()));
            assert!(convert_mesh(&triangle_mesh(None), options).is_ok());
        }
        for scale in [
            0.0,
            -0.0,
            -1.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            1e-7,
            -1e-6,
            1.000_001e6,
            f32::MIN_POSITIVE,
            f32::MAX,
        ] {
            let options = MeshImportOptions {
                unit_scale: scale,
                ..MeshImportOptions::identity()
            };
            assert!(matches!(
                options.validate(),
                Err(MeshImportError::InvalidUnitScale(_))
            ));
            assert!(matches!(
                convert_mesh(&triangle_mesh(None), options),
                Err(AssetError::MeshImport(MeshImportError::InvalidUnitScale(_)))
            ));
        }
    }

    #[test]
    fn conversion_rejects_degenerate_normals_and_invalid_mesh_data() {
        for system in [
            CoordinateSystem::RightHandedYUp,
            CoordinateSystem::RightHandedZUp,
            CoordinateSystem::LeftHandedYUp,
            CoordinateSystem::LeftHandedZUp,
        ] {
            let options = MeshImportOptions {
                source: system,
                ..MeshImportOptions::identity()
            };
            for normal in [[0.0, 0.0, 0.0], [0.0, 0.0, 1e-9]] {
                let mesh = single_vertex_mesh([1.0, 2.0, 3.0], [0.0, 0.0], Some(normal));
                assert!(matches!(
                    convert_mesh(&mesh, options),
                    Err(AssetError::Ga(GaError::DegenerateNorm))
                ));
            }

            let mut nan_position = single_vertex_mesh([1.0, 2.0, 3.0], [0.0, 0.0], None);
            nan_position.vertices[0].position[1] = f32::NAN;
            assert!(matches!(
                convert_mesh(&nan_position, options),
                Err(AssetError::InvalidMesh)
            ));

            let mut inf_position = single_vertex_mesh([1.0, 2.0, 3.0], [0.0, 0.0], None);
            inf_position.vertices[0].position[2] = f32::INFINITY;
            assert!(matches!(
                convert_mesh(&inf_position, options),
                Err(AssetError::InvalidMesh)
            ));

            let mut nan_uv = single_vertex_mesh([1.0, 2.0, 3.0], [0.0, 0.0], None);
            nan_uv.vertices[0].uv[0] = f32::NAN;
            assert!(matches!(
                convert_mesh(&nan_uv, options),
                Err(AssetError::InvalidMesh)
            ));

            let mut bad_index = triangle_mesh(None);
            bad_index.indices[0] = 99;
            assert!(matches!(
                convert_mesh(&bad_index, options),
                Err(AssetError::InvalidMesh)
            ));

            let huge = single_vertex_mesh([f32::MAX, 0.0, 0.0], [0.0, 0.0], None);
            let overflow_options = MeshImportOptions {
                source: system,
                unit_scale: 2.0,
                flip_v: false,
            };
            assert!(matches!(
                convert_mesh(&huge, overflow_options),
                Err(AssetError::Ga(GaError::NonFinite))
            ));
        }
    }

    #[test]
    fn mesh_without_normals_and_empty_mesh_convert() {
        for system in [
            CoordinateSystem::RightHandedYUp,
            CoordinateSystem::RightHandedZUp,
            CoordinateSystem::LeftHandedYUp,
            CoordinateSystem::LeftHandedZUp,
        ] {
            let options = MeshImportOptions {
                source: system,
                ..MeshImportOptions::identity()
            };
            let plain = triangle_mesh(None);
            let converted = convert_mesh(&plain, options).unwrap();
            assert!(!converted.has_normals());
            assert_eq!(converted.normals(), None);
            assert_eq!(converted.vertices.len(), 3);
            assert_eq!(converted.indices.len(), 3);

            let empty = MeshAsset::new(Vec::new(), Vec::new()).unwrap();
            let converted = convert_mesh(&empty, options).unwrap();
            assert!(converted.vertices.is_empty());
            assert!(converted.indices.is_empty());
            assert!(!converted.has_normals());

            let empty_with_normals = empty.with_normals(Vec::new()).unwrap();
            let converted = convert_mesh(&empty_with_normals, options).unwrap();
            assert!(converted.vertices.is_empty());
            assert!(converted.has_normals());
            assert!(converted.normals().unwrap().is_empty());
        }
    }

    #[test]
    fn conversion_is_deterministic_and_does_not_mutate_source() {
        let mesh = triangle_mesh(Some([0.0, 0.0, 3.0]));
        let original = mesh.clone();
        for system in [
            CoordinateSystem::RightHandedYUp,
            CoordinateSystem::RightHandedZUp,
            CoordinateSystem::LeftHandedYUp,
            CoordinateSystem::LeftHandedZUp,
        ] {
            let options = MeshImportOptions {
                source: system,
                unit_scale: 0.01,
                flip_v: true,
            };
            let first = convert_mesh(&mesh, options).unwrap();
            let second = convert_mesh(&mesh, options).unwrap();
            assert_eq!(first, second);
            assert_eq!(mesh, original);
        }
    }

    const OPTIONS_OBJ: &str = "\
v 1 0 0
v 0 1 0
v 0 0 1
vt 0.25 0.75
vt 0.5 0.5
vt 1 0
vn 0 0 1
f 1/1/1 2/2/1 3/3/1
";

    #[test]
    fn from_obj_delegates_identity_and_obj_default_flips_v() {
        let obj = OPTIONS_OBJ;
        let old = MeshAsset::from_obj(obj).unwrap();
        let identity =
            MeshAsset::from_obj_with_options(obj, MeshImportOptions::identity()).unwrap();
        assert_eq!(old, identity);
        assert_eq!(old.vertices[0], Vertex3::new([1.0, 0.0, 0.0], [0.25, 0.75]));
        assert_eq!(old.vertices[1], Vertex3::new([0.0, 1.0, 0.0], [0.5, 0.5]));
        assert_eq!(old.vertices[2], Vertex3::new([0.0, 0.0, 1.0], [1.0, 0.0]));
        assert_eq!(old.indices, vec![0, 1, 2]);
        assert!(old
            .normals()
            .unwrap()
            .iter()
            .all(|normal| *normal == [0.0, 0.0, 1.0]));

        let obj_default =
            MeshAsset::from_obj_with_options(obj, MeshImportOptions::obj_default()).unwrap();
        assert_eq!(obj_default.vertices[0].position, [1.0, 0.0, 0.0]);
        assert_uv_close(obj_default.vertices[0].uv, [0.25, 0.25]);
        assert_uv_close(obj_default.vertices[1].uv, [0.5, 0.5]);
        assert_uv_close(obj_default.vertices[2].uv, [1.0, 1.0]);
        assert_eq!(obj_default.indices, vec![0, 1, 2]);
    }

    #[test]
    fn from_obj_with_options_converts_z_up_left_handed_and_plain_meshes() {
        let obj = OPTIONS_OBJ;
        let z_up = MeshAsset::from_obj_with_options(
            obj,
            MeshImportOptions {
                source: CoordinateSystem::RightHandedZUp,
                ..MeshImportOptions::identity()
            },
        )
        .unwrap();
        assert_close(z_up.vertices[0].position, [1.0, 0.0, 0.0]);
        assert_close(z_up.vertices[1].position, [0.0, 0.0, -1.0]);
        assert_close(z_up.vertices[2].position, [0.0, 1.0, 0.0]);
        assert_close(z_up.normals().unwrap()[0], [0.0, 1.0, 0.0]);
        assert_eq!(z_up.indices, vec![0, 1, 2]);

        let lh_y_up = MeshAsset::from_obj_with_options(
            obj,
            MeshImportOptions {
                source: CoordinateSystem::LeftHandedYUp,
                ..MeshImportOptions::identity()
            },
        )
        .unwrap();
        assert_close(lh_y_up.vertices[0].position, [1.0, 0.0, 0.0]);
        assert_close(lh_y_up.vertices[1].position, [0.0, 1.0, 0.0]);
        assert_close(lh_y_up.vertices[2].position, [0.0, 0.0, -1.0]);
        assert_close(lh_y_up.normals().unwrap()[0], [0.0, 0.0, -1.0]);
        assert_eq!(lh_y_up.indices, vec![0, 2, 1]);

        let lh_z_up = MeshAsset::from_obj_with_options(
            obj,
            MeshImportOptions {
                source: CoordinateSystem::LeftHandedZUp,
                unit_scale: 0.01,
                flip_v: true,
            },
        )
        .unwrap();
        assert_close(lh_z_up.vertices[0].position, [0.01, 0.0, 0.0]);
        assert_close(lh_z_up.vertices[1].position, [0.0, 0.0, 0.01]);
        assert_close(lh_z_up.vertices[2].position, [0.0, 0.01, 0.0]);
        assert_close(lh_z_up.normals().unwrap()[0], [0.0, 1.0, 0.0]);
        assert_eq!(lh_z_up.indices, vec![0, 2, 1]);
        assert_uv_close(lh_z_up.vertices[0].uv, [0.25, 0.25]);

        // OBJ without normals stays without normals after conversion.
        let plain_obj = "v 1 2 3\nv 0 1 0\nv 0 0 1\nvt 0 0\nf 1/1 2/1 3/1\n";
        let plain = MeshAsset::from_obj_with_options(
            plain_obj,
            MeshImportOptions {
                source: CoordinateSystem::RightHandedZUp,
                ..MeshImportOptions::identity()
            },
        )
        .unwrap();
        assert!(!plain.has_normals());
        assert_close(plain.vertices[0].position, [1.0, 3.0, -2.0]);
    }

    #[test]
    fn from_obj_with_options_preserves_parse_errors_and_reports_option_errors() {
        let bad_obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 1 2\n";
        assert!(matches!(
            MeshAsset::from_obj(bad_obj),
            Err(AssetError::InvalidMesh)
        ));
        assert!(matches!(
            MeshAsset::from_obj_with_options(bad_obj, MeshImportOptions::identity()),
            Err(AssetError::InvalidMesh)
        ));
        assert!(matches!(
            MeshAsset::from_obj_with_options(
                bad_obj,
                MeshImportOptions {
                    unit_scale: 0.0,
                    ..MeshImportOptions::identity()
                }
            ),
            Err(AssetError::InvalidMesh)
        ));

        let valid_obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n";
        assert!(matches!(
            MeshAsset::from_obj_with_options(
                valid_obj,
                MeshImportOptions {
                    unit_scale: f32::NAN,
                    ..MeshImportOptions::identity()
                }
            ),
            Err(AssetError::MeshImport(MeshImportError::InvalidUnitScale(_)))
        ));

        let zero_normal_obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 0\nf 1//1 2//1 3//1\n";
        assert!(matches!(
            MeshAsset::from_obj_with_options(zero_normal_obj, MeshImportOptions::identity()),
            Err(AssetError::Ga(GaError::DegenerateNorm))
        ));
    }

    #[test]
    fn is_identity_requires_exact_identity_fields() {
        assert!(MeshImportOptions::identity().is_identity());
        assert!(MeshImportOptions::default().is_identity());
        assert!(MeshImportOptions::identity().validate().is_ok());

        assert!(!MeshImportOptions::obj_default().is_identity());
        for source in [
            CoordinateSystem::RightHandedZUp,
            CoordinateSystem::LeftHandedYUp,
            CoordinateSystem::LeftHandedZUp,
        ] {
            assert!(!MeshImportOptions {
                source,
                ..MeshImportOptions::identity()
            }
            .is_identity());
        }
        for unit_scale in [0.5_f32, 2.0, 1.0 + 1e-7, -1.0, 0.0, f32::NAN, f32::INFINITY] {
            assert!(
                !MeshImportOptions {
                    unit_scale,
                    ..MeshImportOptions::identity()
                }
                .is_identity(),
                "unit_scale {unit_scale} must not be identity"
            );
        }
        assert!(!MeshImportOptions {
            flip_v: true,
            ..MeshImportOptions::identity()
        }
        .is_identity());
    }

    #[test]
    fn mesh_import_error_display_and_asset_error_conversion() {
        let scale_error = MeshImportError::InvalidUnitScale(f32::NAN);
        let message = scale_error.to_string();
        assert!(message.contains("масштаб единиц импорта меша"));
        assert!(message.contains("конечное значение"));

        let parse_error = MeshImportError::UnknownCoordinateSystem;
        assert!(parse_error.to_string().contains("системы координат меша"));

        let asset_error = AssetError::from(MeshImportError::InvalidUnitScale(0.0));
        assert!(matches!(
            asset_error,
            AssetError::MeshImport(MeshImportError::InvalidUnitScale(_))
        ));
        let display = asset_error.to_string();
        assert!(display.contains("ошибка импорта меша ассета"));
        assert!(display.contains("масштаб единиц импорта меша"));
        assert!(std::error::Error::source(&asset_error).is_some());
    }

    #[test]
    fn mesh_import_benchmark_smoke_deterministic_fold() {
        let obj = OPTIONS_OBJ;
        let mut hash_accumulator = 0x1234_5678_9ABC_DEF0_u64;
        for i in 0..100 {
            let asset = MeshAsset::from_obj_with_options(
                obj,
                MeshImportOptions {
                    source: CoordinateSystem::RightHandedZUp,
                    unit_scale: 1.0 + (i as f32) * 1e-4,
                    flip_v: true,
                },
            )
            .unwrap();
            for v in &asset.vertices {
                hash_accumulator ^= u64::from(v.position[0].to_bits());
                hash_accumulator ^= u64::from(v.position[1].to_bits());
                hash_accumulator ^= u64::from(v.position[2].to_bits());
                hash_accumulator ^= u64::from(v.uv[0].to_bits());
                hash_accumulator ^= u64::from(v.uv[1].to_bits());
            }
            for &idx in &asset.indices {
                hash_accumulator ^= u64::from(idx);
            }
        }
        assert_ne!(hash_accumulator, 0x1234_5678_9ABC_DEF0_u64);
    }
}
