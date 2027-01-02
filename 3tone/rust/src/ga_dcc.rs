use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

use crate::assets::{AssetError, MeshAsset};
use crate::ga::Motor;
use crate::json::JsonError;
use crate::mesh_edit::{
    CommandHistory, EditableMesh, FaceId, MaterialSlot, MeshEditCommand, MeshEditError, MeshVertex,
    Selection, TopologyReport, VertexId, MAX_EDIT_EDGES, MAX_EDIT_FACES, MAX_EDIT_VERTICES,
    MAX_FACE_VERTICES, MAX_MATERIAL_SLOTS, MAX_STABLE_ID,
};
use crate::ogon::{OgonDocument, OgonError, OgonMetadata, OgonNode, OgonParseOptions, OgonValue};
use crate::skeleton::{Pose, SkeletonAsset, SkeletonError, MAX_JOINTS};
use crate::skinning::{SkinInstance, SkinWeights, SkinningError, SkinningMode, MAX_INFLUENCES};

/// Canonical OGON format identifier for GA DCC mesh documents.
pub const DCC_FORMAT: &str = "3tone.ga.dcc.mesh";
/// Canonical OGON schema version for GA DCC mesh documents.
pub const DCC_SCHEMA: &str = "1";
/// DCC document payload version.
pub const DCC_DOC_VERSION: &str = "1";
/// Maximum UTF-8 byte length of a document name.
pub const MAX_DCC_NAME_BYTES: usize = 256;
/// Maximum UTF-8 byte length of a document id.
pub const MAX_DCC_ID_BYTES: usize = 128;
/// Maximum segment/ring count for primitive generation.
pub const MAX_DCC_PRIMITIVE_SEGMENTS: u32 = 1024;
/// Minimum segment count for circular primitives.
pub const MIN_DCC_CIRCLE_SEGMENTS: u32 = 3;
/// Minimum ring count for UV sphere.
pub const MIN_DCC_SPHERE_RINGS: u32 = 2;
/// Maximum primitive dimension magnitude.
pub const MAX_DCC_DIMENSION: f32 = 1_000_000.0;
/// Minimum positive primitive dimension.
pub const MIN_DCC_DIMENSION: f32 = 0.000_001;

fn ensure_finite_f32(value: f32, what: &str) -> Result<(), DccError> {
    if !value.is_finite() {
        return Err(DccError::InvalidParameter(format!(
            "значение {what} должно быть конечным числом"
        )));
    }
    Ok(())
}

fn ensure_positive_dimension(value: f32, what: &str) -> Result<(), DccError> {
    ensure_finite_f32(value, what)?;
    if value < MIN_DCC_DIMENSION {
        return Err(DccError::InvalidParameter(format!(
            "значение {what} должно быть не меньше {MIN_DCC_DIMENSION}"
        )));
    }
    if value > MAX_DCC_DIMENSION {
        return Err(DccError::InvalidParameter(format!(
            "значение {what} должно быть не больше {MAX_DCC_DIMENSION}"
        )));
    }
    Ok(())
}

fn ensure_segments(value: u32, min: u32, what: &str) -> Result<(), DccError> {
    if value < min {
        return Err(DccError::InvalidParameter(format!(
            "{what} должно быть не меньше {min}"
        )));
    }
    if value > MAX_DCC_PRIMITIVE_SEGMENTS {
        return Err(DccError::InvalidParameter(format!(
            "{what} должно быть не больше {MAX_DCC_PRIMITIVE_SEGMENTS}"
        )));
    }
    Ok(())
}

fn ensure_id_string(value: &str, what: &str, max_bytes: usize) -> Result<String, DccError> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Err(DccError::InvalidParameter(format!(
            "{what} не может быть пустым"
        )));
    }
    if trimmed.len() > max_bytes {
        return Err(DccError::LimitExceeded(format!(
            "{what} превышает лимит {max_bytes} байт (получено {})",
            trimmed.len()
        )));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(DccError::InvalidParameter(format!(
            "{what} не может содержать управляющие символы"
        )));
    }
    Ok(trimmed.to_owned())
}

fn checked_usize_add(a: usize, b: usize, what: &str) -> Result<usize, DccError> {
    a.checked_add(b)
        .ok_or_else(|| DccError::Overflow(format!("переполнение при вычислении {what}")))
}

fn checked_u32_as_usize(value: u32, what: &str) -> Result<usize, DccError> {
    usize::try_from(value).map_err(|_| DccError::Overflow(format!("значение {what} не помещается")))
}

fn make_vertex(position: [f32; 3], uv: [f32; 2], normal: [f32; 3]) -> Result<MeshVertex, DccError> {
    MeshVertex::new(position, uv, Some(normal)).map_err(DccError::Mesh)
}

fn add_vertex(mesh: &mut EditableMesh, vertex: MeshVertex) -> Result<VertexId, DccError> {
    mesh.add_vertex(vertex).map_err(DccError::Mesh)
}

fn add_face(mesh: &mut EditableMesh, vertices: Vec<VertexId>) -> Result<FaceId, DccError> {
    mesh.add_face(vertices).map_err(DccError::Mesh)
}

fn normalize3(v: [f32; 3], what: &str) -> Result<[f32; 3], DccError> {
    let len = (f64::from(v[0]) * f64::from(v[0])
        + f64::from(v[1]) * f64::from(v[1])
        + f64::from(v[2]) * f64::from(v[2]))
    .sqrt();
    if !len.is_finite() || len <= f64::from(f32::EPSILON) {
        return Err(DccError::InvalidParameter(format!(
            "невозможно нормализовать {what}: нулевая длина"
        )));
    }
    let x = (f64::from(v[0]) / len) as f32;
    let y = (f64::from(v[1]) / len) as f32;
    let z = (f64::from(v[2]) / len) as f32;
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return Err(DccError::Overflow(format!("переполнение нормали {what}")));
    }
    Ok([x, y, z])
}

/// Typed DCC document/primitive/codec error.
#[derive(Debug)]
pub enum DccError {
    /// Invalid primitive or document parameter.
    InvalidParameter(String),
    /// Size/count limit exceeded.
    LimitExceeded(String),
    /// Input does not fit requested constraints (for example UV packing atlas).
    DoesNotFit(String),
    /// Arithmetic overflow.
    Overflow(String),
    /// Mesh editing operation failed.
    Mesh(MeshEditError),
    /// OGON parsing/serialization failed.
    Ogon(OgonError),
    /// JSON parsing/serialization failed.
    Json(JsonError),
    /// Document format/schema/version mismatch.
    Format(String),
    /// Missing required field.
    MissingField(String),
    /// Invalid field value.
    InvalidField(String),
}

impl fmt::Display for DccError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter(msg) => {
                write!(f, "недопустимый параметр DCC: {msg}")
            }
            Self::LimitExceeded(msg) => write!(f, "превышен лимит DCC: {msg}"),
            Self::DoesNotFit(msg) => write!(f, "не помещается DCC: {msg}"),
            Self::Overflow(msg) => write!(f, "переполнение DCC: {msg}"),
            Self::Mesh(err) => write!(f, "ошибка mesh-edit: {err}"),
            Self::Ogon(err) => write!(f, "ошибка OGON: {err}"),
            Self::Json(err) => write!(f, "ошибка JSON: {err}"),
            Self::Format(msg) => write!(f, "недопустимый формат DCC: {msg}"),
            Self::MissingField(msg) => write!(f, "отсутствует поле DCC: {msg}"),
            Self::InvalidField(msg) => write!(f, "недопустимое поле DCC: {msg}"),
        }
    }
}

impl Error for DccError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Mesh(err) => Some(err),
            Self::Ogon(err) => Some(err),
            Self::Json(err) => Some(err),
            _ => None,
        }
    }
}

impl From<MeshEditError> for DccError {
    fn from(value: MeshEditError) -> Self {
        Self::Mesh(value)
    }
}

impl From<OgonError> for DccError {
    fn from(value: OgonError) -> Self {
        Self::Ogon(value)
    }
}

impl From<JsonError> for DccError {
    fn from(value: JsonError) -> Self {
        Self::Json(value)
    }
}

/// Primitive generator parameters.
#[derive(Clone, Debug, PartialEq)]
pub enum DccPrimitive {
    /// Axis-aligned box centered at origin.
    Box { size: [f32; 3] },
    /// Plane on XZ centered at origin, facing +Y.
    Plane {
        size: [f32; 2],
        subdivisions_x: u32,
        subdivisions_y: u32,
    },
    /// Cylinder along Y centered at origin.
    Cylinder {
        radius: f32,
        height: f32,
        segments: u32,
        caps: bool,
    },
    /// UV sphere centered at origin.
    UvSphere {
        radius: f32,
        segments: u32,
        rings: u32,
    },
    /// Torus around Y axis centered at origin.
    Torus {
        major_radius: f32,
        minor_radius: f32,
        major_segments: u32,
        minor_segments: u32,
    },
}

impl DccPrimitive {
    /// Validate primitive parameters and limits.
    pub fn validate(&self) -> Result<(), DccError> {
        match *self {
            Self::Box { size } => validate_primitive_box(size),
            Self::Plane {
                size,
                subdivisions_x,
                subdivisions_y,
            } => validate_primitive_plane(size, subdivisions_x, subdivisions_y),
            Self::Cylinder {
                radius,
                height,
                segments,
                caps,
            } => validate_primitive_cylinder(radius, height, segments, caps),
            Self::UvSphere {
                radius,
                segments,
                rings,
            } => validate_primitive_uv_sphere(radius, segments, rings),
            Self::Torus {
                major_radius,
                minor_radius,
                major_segments,
                minor_segments,
            } => {
                validate_primitive_torus(major_radius, minor_radius, major_segments, minor_segments)
            }
        }
    }
}

fn validate_primitive_box(size: [f32; 3]) -> Result<(), DccError> {
    for (axis, value) in size.iter().copied().enumerate() {
        ensure_positive_dimension(value, &format!("размер box по оси {axis}"))?;
    }
    Ok(())
}

fn validate_primitive_plane(
    size: [f32; 2],
    subdivisions_x: u32,
    subdivisions_y: u32,
) -> Result<(), DccError> {
    ensure_positive_dimension(size[0], "размер plane X")?;
    ensure_positive_dimension(size[1], "размер plane Z")?;
    ensure_segments(subdivisions_x, 1, "subdivisions_x plane")?;
    ensure_segments(subdivisions_y, 1, "subdivisions_y plane")?;
    let verts_x = checked_usize_add(
        checked_u32_as_usize(subdivisions_x, "subdivisions_x")?,
        1,
        "verts_x",
    )?;
    let verts_y = checked_usize_add(
        checked_u32_as_usize(subdivisions_y, "subdivisions_y")?,
        1,
        "verts_y",
    )?;
    let vertex_count = verts_x
        .checked_mul(verts_y)
        .ok_or_else(|| DccError::Overflow("переполнение вершин plane".to_owned()))?;
    let face_count = checked_u32_as_usize(subdivisions_x, "subdivisions_x")?
        .checked_mul(checked_u32_as_usize(subdivisions_y, "subdivisions_y")?)
        .ok_or_else(|| DccError::Overflow("переполнение граней plane".to_owned()))?;
    ensure_mesh_capacity(vertex_count, face_count)
}

fn validate_primitive_cylinder(
    radius: f32,
    height: f32,
    segments: u32,
    caps: bool,
) -> Result<(), DccError> {
    ensure_positive_dimension(radius, "радиус cylinder")?;
    ensure_positive_dimension(height, "высота cylinder")?;
    ensure_segments(segments, MIN_DCC_CIRCLE_SEGMENTS, "segments cylinder")?;
    let seg = checked_u32_as_usize(segments, "segments")?;
    let vertex_count = if caps {
        checked_usize_add(
            seg.checked_mul(2)
                .ok_or_else(|| DccError::Overflow("вершины cylinder".to_owned()))?,
            2,
            "вершины cylinder",
        )?
    } else {
        seg.checked_mul(2)
            .ok_or_else(|| DccError::Overflow("вершины cylinder".to_owned()))?
    };
    let face_count = if caps {
        checked_usize_add(
            seg,
            seg.checked_mul(2)
                .ok_or_else(|| DccError::Overflow("грани cylinder".to_owned()))?,
            "грани cylinder",
        )?
    } else {
        seg
    };
    ensure_mesh_capacity(vertex_count, face_count)
}

fn validate_primitive_uv_sphere(radius: f32, segments: u32, rings: u32) -> Result<(), DccError> {
    ensure_positive_dimension(radius, "радиус uv_sphere")?;
    ensure_segments(segments, MIN_DCC_CIRCLE_SEGMENTS, "segments uv_sphere")?;
    ensure_segments(rings, MIN_DCC_SPHERE_RINGS, "rings uv_sphere")?;
    let seg = checked_u32_as_usize(segments, "segments")?;
    let ring = checked_u32_as_usize(rings, "rings")?;
    let middle = (ring - 1)
        .checked_mul(seg)
        .ok_or_else(|| DccError::Overflow("вершины uv_sphere".to_owned()))?;
    let vertex_count = checked_usize_add(middle, 2, "вершины uv_sphere")?;
    let caps_count = seg
        .checked_mul(2)
        .ok_or_else(|| DccError::Overflow("грани uv_sphere".to_owned()))?;
    let middle_faces = if ring > 2 {
        (ring - 2)
            .checked_mul(seg)
            .ok_or_else(|| DccError::Overflow("грани uv_sphere".to_owned()))?
    } else {
        0
    };
    let face_count = checked_usize_add(caps_count, middle_faces, "грани uv_sphere")?;
    ensure_mesh_capacity(vertex_count, face_count)
}

fn validate_primitive_torus(
    major_radius: f32,
    minor_radius: f32,
    major_segments: u32,
    minor_segments: u32,
) -> Result<(), DccError> {
    ensure_positive_dimension(major_radius, "major_radius torus")?;
    ensure_positive_dimension(minor_radius, "minor_radius torus")?;
    if minor_radius >= major_radius {
        return Err(DccError::InvalidParameter(
            "minor_radius torus должен быть меньше major_radius".to_owned(),
        ));
    }
    ensure_segments(
        major_segments,
        MIN_DCC_CIRCLE_SEGMENTS,
        "major_segments torus",
    )?;
    ensure_segments(
        minor_segments,
        MIN_DCC_CIRCLE_SEGMENTS,
        "minor_segments torus",
    )?;
    let major = checked_u32_as_usize(major_segments, "major_segments")?;
    let minor = checked_u32_as_usize(minor_segments, "minor_segments")?;
    let vertex_count = major
        .checked_mul(minor)
        .ok_or_else(|| DccError::Overflow("вершины torus".to_owned()))?;
    let face_count = vertex_count;
    ensure_mesh_capacity(vertex_count, face_count)
}

fn ensure_mesh_capacity(vertex_count: usize, face_count: usize) -> Result<(), DccError> {
    if vertex_count == 0 {
        return Err(DccError::InvalidParameter(
            "примитив должен содержать хотя бы одну вершину".to_owned(),
        ));
    }
    if vertex_count > MAX_EDIT_VERTICES {
        return Err(DccError::LimitExceeded(format!(
            "количество вершин примитива {vertex_count} превышает лимит {MAX_EDIT_VERTICES}"
        )));
    }
    if face_count > MAX_EDIT_FACES {
        return Err(DccError::LimitExceeded(format!(
            "количество граней примитива {face_count} превышает лимит {MAX_EDIT_FACES}"
        )));
    }
    // Conservative edge upper bound: <= 4 * face_count for quads/triangles mix.
    let edge_bound = face_count.saturating_mul(4);
    if edge_bound > MAX_EDIT_EDGES {
        return Err(DccError::LimitExceeded(format!(
            "оценка количества рёбер примитива {edge_bound} превышает лимит {MAX_EDIT_EDGES}"
        )));
    }
    Ok(())
}

/// Build a deterministic editable mesh for a primitive.
///
/// Stable IDs start at 1 and are assigned in a fixed order (vertices first,
/// then faces). The mesh has one default material slot (index 0), finite
/// positions/UVs/normals and passes `validate_invariants`/`validate_topology`.
pub fn build_primitive(primitive: &DccPrimitive) -> Result<EditableMesh, DccError> {
    primitive.validate()?;
    let mut mesh = EditableMesh::new();
    match *primitive {
        DccPrimitive::Box { size } => build_box(&mut mesh, size)?,
        DccPrimitive::Plane {
            size,
            subdivisions_x,
            subdivisions_y,
        } => build_plane(&mut mesh, size, subdivisions_x, subdivisions_y)?,
        DccPrimitive::Cylinder {
            radius,
            height,
            segments,
            caps,
        } => build_cylinder(&mut mesh, radius, height, segments, caps)?,
        DccPrimitive::UvSphere {
            radius,
            segments,
            rings,
        } => build_uv_sphere(&mut mesh, radius, segments, rings)?,
        DccPrimitive::Torus {
            major_radius,
            minor_radius,
            major_segments,
            minor_segments,
        } => build_torus(
            &mut mesh,
            major_radius,
            minor_radius,
            major_segments,
            minor_segments,
        )?,
    }
    mesh.validate_invariants().map_err(DccError::Mesh)?;
    let topo = mesh.validate_topology();
    if let Some(err) = topology_error(&topo) {
        return Err(DccError::InvalidField(format!(
            "примитив сгенерировал невалидную топологию: {err}"
        )));
    }
    Ok(mesh)
}

fn topology_error(report: &TopologyReport) -> Option<String> {
    if !report.non_manifold_edges.is_empty() {
        return Some(format!(
            "non-manifold рёбра: {}",
            report.non_manifold_edges.len()
        ));
    }
    if !report.zero_area_faces.is_empty() {
        return Some(format!(
            "вырожденные грани: {}",
            report.zero_area_faces.len()
        ));
    }
    if !report.duplicate_faces.is_empty() {
        return Some(format!(
            "дублирующиеся грани: {}",
            report.duplicate_faces.len()
        ));
    }
    if !report.inconsistent_winding_edges.is_empty() {
        return Some(format!(
            "несогласованная ориентация: {}",
            report.inconsistent_winding_edges.len()
        ));
    }
    if !report.faces_with_invalid_material.is_empty() {
        return Some(format!(
            "некорректные материалы граней: {}",
            report.faces_with_invalid_material.len()
        ));
    }
    if !report.vertices_without_normals.is_empty() {
        return Some(format!(
            "вершины без нормалей: {}",
            report.vertices_without_normals.len()
        ));
    }
    if !report.isolated_vertices.is_empty() {
        return Some(format!(
            "изолированные вершины: {}",
            report.isolated_vertices.len()
        ));
    }
    None
}

fn build_box(mesh: &mut EditableMesh, size: [f32; 3]) -> Result<(), DccError> {
    let hx = size[0] * 0.5;
    let hy = size[1] * 0.5;
    let hz = size[2] * 0.5;
    // 4 vertices per face, 6 faces = 24 vertices for proper per-face normals/UVs.
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        (
            [0.0, 0.0, 1.0],
            [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]],
        ), // +Z
        (
            [0.0, 0.0, -1.0],
            [
                [hx, -hy, -hz],
                [-hx, -hy, -hz],
                [-hx, hy, -hz],
                [hx, hy, -hz],
            ],
        ), // -Z
        (
            [1.0, 0.0, 0.0],
            [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]],
        ), // +X
        (
            [-1.0, 0.0, 0.0],
            [
                [-hx, -hy, -hz],
                [-hx, -hy, hz],
                [-hx, hy, hz],
                [-hx, hy, -hz],
            ],
        ), // -X
        (
            [0.0, 1.0, 0.0],
            [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]],
        ), // +Y
        (
            [0.0, -1.0, 0.0],
            [
                [-hx, -hy, -hz],
                [hx, -hy, -hz],
                [hx, -hy, hz],
                [-hx, -hy, hz],
            ],
        ), // -Y
    ];
    let uvs = [[0.0f32, 0.0f32], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    for (normal, positions) in faces {
        let mut ids = Vec::with_capacity(4);
        for (index, position) in positions.iter().enumerate() {
            let v = make_vertex(*position, uvs[index], normal)?;
            ids.push(add_vertex(mesh, v)?);
        }
        add_face(mesh, ids)?;
    }
    Ok(())
}

fn build_plane(
    mesh: &mut EditableMesh,
    size: [f32; 2],
    subdivisions_x: u32,
    subdivisions_y: u32,
) -> Result<(), DccError> {
    let sx = subdivisions_x as usize;
    let sy = subdivisions_y as usize;
    let hx = size[0] * 0.5;
    let hz = size[1] * 0.5;
    let mut grid: Vec<Vec<VertexId>> = Vec::with_capacity(sy + 1);
    for iy in 0..=sy {
        let ty = iy as f32 / subdivisions_y as f32;
        let z = -hz + size[1] * ty;
        let mut row = Vec::with_capacity(sx + 1);
        for ix in 0..=sx {
            let tx = ix as f32 / subdivisions_x as f32;
            let x = -hx + size[0] * tx;
            let v = make_vertex([x, 0.0, z], [tx, ty], [0.0, 1.0, 0.0])?;
            row.push(add_vertex(mesh, v)?);
        }
        grid.push(row);
    }
    for iy in 0..sy {
        for ix in 0..sx {
            let v00 = grid[iy][ix];
            let v10 = grid[iy][ix + 1];
            let v11 = grid[iy + 1][ix + 1];
            let v01 = grid[iy + 1][ix];
            add_face(mesh, vec![v00, v10, v11, v01])?;
        }
    }
    Ok(())
}

fn build_cylinder(
    mesh: &mut EditableMesh,
    radius: f32,
    height: f32,
    segments: u32,
    caps: bool,
) -> Result<(), DccError> {
    let seg = segments as usize;
    let hy = height * 0.5;
    let two_pi = std::f32::consts::PI * 2.0;

    // Side vertices: one ring per segment (closed surface). UV seam is a texture jump at wrap.
    let mut side_bottom: Vec<VertexId> = Vec::with_capacity(seg);
    let mut side_top: Vec<VertexId> = Vec::with_capacity(seg);
    for i in 0..seg {
        let t = i as f32 / segments as f32;
        let angle = two_pi * t;
        let (s, c) = angle.sin_cos();
        let nx = c;
        let nz = s;
        let x = radius * c;
        let z = radius * s;
        let uv_u = t;
        let vb = make_vertex([x, -hy, z], [uv_u, 0.0], [nx, 0.0, nz])?;
        let vt = make_vertex([x, hy, z], [uv_u, 1.0], [nx, 0.0, nz])?;
        side_bottom.push(add_vertex(mesh, vb)?);
        side_top.push(add_vertex(mesh, vt)?);
    }
    for i in 0..seg {
        let next = (i + 1) % seg;
        let b0 = side_bottom[i];
        let b1 = side_bottom[next];
        let t1 = side_top[next];
        let t0 = side_top[i];
        add_face(mesh, vec![b0, b1, t1, t0])?;
    }

    if caps {
        // Top cap (normal +Y)
        let top_center = add_vertex(
            mesh,
            make_vertex([0.0, hy, 0.0], [0.5, 0.5], [0.0, 1.0, 0.0])?,
        )?;
        let mut top_ring: Vec<VertexId> = Vec::with_capacity(seg);
        for i in 0..seg {
            let t = i as f32 / segments as f32;
            let angle = two_pi * t;
            let (s, c) = angle.sin_cos();
            let x = radius * c;
            let z = radius * s;
            let uv = [0.5 + 0.5 * c, 0.5 + 0.5 * s];
            top_ring.push(add_vertex(
                mesh,
                make_vertex([x, hy, z], uv, [0.0, 1.0, 0.0])?,
            )?);
        }
        for i in 0..seg {
            let next = (i + 1) % seg;
            // winding so normal points +Y
            add_face(mesh, vec![top_center, top_ring[next], top_ring[i]])?;
        }

        // Bottom cap (normal -Y)
        let bottom_center = add_vertex(
            mesh,
            make_vertex([0.0, -hy, 0.0], [0.5, 0.5], [0.0, -1.0, 0.0])?,
        )?;
        let mut bottom_ring: Vec<VertexId> = Vec::with_capacity(seg);
        for i in 0..seg {
            let t = i as f32 / segments as f32;
            let angle = two_pi * t;
            let (s, c) = angle.sin_cos();
            let x = radius * c;
            let z = radius * s;
            let uv = [0.5 + 0.5 * c, 0.5 - 0.5 * s];
            bottom_ring.push(add_vertex(
                mesh,
                make_vertex([x, -hy, z], uv, [0.0, -1.0, 0.0])?,
            )?);
        }
        for i in 0..seg {
            let next = (i + 1) % seg;
            // winding so normal points -Y
            add_face(mesh, vec![bottom_center, bottom_ring[i], bottom_ring[next]])?;
        }
    }
    Ok(())
}

fn build_uv_sphere(
    mesh: &mut EditableMesh,
    radius: f32,
    segments: u32,
    rings: u32,
) -> Result<(), DccError> {
    let seg = segments as usize;
    let ring_count = rings as usize;
    let pi = std::f32::consts::PI;
    let two_pi = std::f32::consts::PI * 2.0;

    // Top pole
    let top = add_vertex(
        mesh,
        make_vertex([0.0, radius, 0.0], [0.5, 1.0], [0.0, 1.0, 0.0])?,
    )?;
    // Bottom pole
    let bottom = add_vertex(
        mesh,
        make_vertex([0.0, -radius, 0.0], [0.5, 0.0], [0.0, -1.0, 0.0])?,
    )?;

    // Middle rings (rings-1 rings), each with `segments` vertices (closed).
    let mut ring_rows: Vec<Vec<VertexId>> = Vec::with_capacity(ring_count - 1);
    for r in 1..ring_count {
        let v = r as f32 / rings as f32; // 0 at top, 1 at bottom
        let phi = pi * v;
        let (sin_phi, cos_phi) = phi.sin_cos();
        let y = radius * cos_phi;
        let ring_radius = radius * sin_phi;
        let mut row = Vec::with_capacity(seg);
        for i in 0..seg {
            let u = i as f32 / segments as f32;
            let theta = two_pi * u;
            let (sin_t, cos_t) = theta.sin_cos();
            let x = ring_radius * cos_t;
            let z = ring_radius * sin_t;
            let normal = normalize3([x, y, z], "normal uv_sphere")?;
            let uv = [u, 1.0 - v];
            row.push(add_vertex(mesh, make_vertex([x, y, z], uv, normal)?)?);
        }
        ring_rows.push(row);
    }

    // Top cap triangles
    let first_ring = &ring_rows[0];
    for i in 0..seg {
        let next = (i + 1) % seg;
        add_face(mesh, vec![top, first_ring[next], first_ring[i]])?;
    }

    // Middle quads
    for r in 0..(ring_count - 2) {
        let upper = ring_rows[r].clone();
        let lower = ring_rows[r + 1].clone();
        for i in 0..seg {
            let next = (i + 1) % seg;
            let a = upper[i];
            let b = upper[next];
            let c = lower[next];
            let d = lower[i];
            add_face(mesh, vec![a, b, c, d])?;
        }
    }

    // Bottom cap triangles
    let last_ring = &ring_rows[ring_count - 2];
    for i in 0..seg {
        let next = (i + 1) % seg;
        add_face(mesh, vec![bottom, last_ring[i], last_ring[next]])?;
    }

    Ok(())
}

fn build_torus(
    mesh: &mut EditableMesh,
    major_radius: f32,
    minor_radius: f32,
    major_segments: u32,
    minor_segments: u32,
) -> Result<(), DccError> {
    let major_n = major_segments as usize;
    let minor_n = minor_segments as usize;
    let two_pi = std::f32::consts::PI * 2.0;

    let mut rings: Vec<Vec<VertexId>> = Vec::with_capacity(major_n);
    for i in 0..major_n {
        let u = i as f32 / major_segments as f32;
        let theta = two_pi * u;
        let (sin_t, cos_t) = theta.sin_cos();
        let center_x = major_radius * cos_t;
        let center_z = major_radius * sin_t;
        let mut row = Vec::with_capacity(minor_n);
        for j in 0..minor_n {
            let v = j as f32 / minor_segments as f32;
            let phi = two_pi * v;
            let (sin_p, cos_p) = phi.sin_cos();
            let nx = cos_t * cos_p;
            let ny = sin_p;
            let nz = sin_t * cos_p;
            let x = center_x + minor_radius * nx;
            let y = minor_radius * ny;
            let z = center_z + minor_radius * nz;
            let normal = normalize3([nx, ny, nz], "normal torus")?;
            row.push(add_vertex(mesh, make_vertex([x, y, z], [u, v], normal)?)?);
        }
        rings.push(row);
    }

    for i in 0..major_n {
        let ni = (i + 1) % major_n;
        for j in 0..minor_n {
            let nj = (j + 1) % minor_n;
            let a = rings[i][j];
            let b = rings[ni][j];
            let c = rings[ni][nj];
            let d = rings[i][nj];
            add_face(mesh, vec![a, b, c, d])?;
        }
    }
    Ok(())
}

/// Mesh statistics for a DCC document.
#[derive(Clone, Debug, PartialEq)]
pub struct DccStats {
    /// Number of vertices.
    pub vertex_count: usize,
    /// Number of edges.
    pub edge_count: usize,
    /// Number of faces.
    pub face_count: usize,
    /// Axis-aligned bounds minimum, or None when mesh is empty.
    pub bounds_min: Option<[f32; 3]>,
    /// Axis-aligned bounds maximum, or None when mesh is empty.
    pub bounds_max: Option<[f32; 3]>,
    /// Centroid of vertex positions, or None when mesh is empty.
    pub centroid: Option<[f32; 3]>,
}

/// DCC document: editable mesh with identity, selection and command history.
#[derive(Clone, Debug)]
pub struct DccDocument {
    id: String,
    name: String,
    version: u32,
    mesh: EditableMesh,
    selection: Selection,
    history: CommandHistory,
}

impl DccDocument {
    /// Create a new empty document with default material slot.
    pub fn new(id: impl Into<String>, name: impl Into<String>) -> Result<Self, DccError> {
        let id = ensure_id_string(&id.into(), "id документа", MAX_DCC_ID_BYTES)?;
        let name = ensure_id_string(&name.into(), "имя документа", MAX_DCC_NAME_BYTES)?;
        Ok(Self {
            id,
            name,
            version: 1,
            mesh: EditableMesh::new(),
            selection: Selection::new(),
            history: CommandHistory::new(),
        })
    }

    /// Document identifier.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Document name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Document format/payload version.
    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    /// Borrow the editable mesh.
    #[must_use]
    pub fn mesh(&self) -> &EditableMesh {
        &self.mesh
    }

    /// Borrow the mesh mutably (use with care; prefer command wrappers for undoable edits).
    pub fn mesh_mut(&mut self) -> &mut EditableMesh {
        &mut self.mesh
    }

    /// Borrow the selection.
    #[must_use]
    pub fn selection(&self) -> &Selection {
        &self.selection
    }

    /// Borrow the selection mutably.
    pub fn selection_mut(&mut self) -> &mut Selection {
        &mut self.selection
    }

    /// Borrow command history.
    #[must_use]
    pub fn history(&self) -> &CommandHistory {
        &self.history
    }

    /// Set document name after validation.
    pub fn set_name(&mut self, name: impl Into<String>) -> Result<(), DccError> {
        self.name = ensure_id_string(&name.into(), "имя документа", MAX_DCC_NAME_BYTES)?;
        Ok(())
    }

    /// Validate document metadata and mesh invariants.
    pub fn validate(&self) -> Result<(), DccError> {
        let _ = ensure_id_string(&self.id, "id документа", MAX_DCC_ID_BYTES)?;
        let _ = ensure_id_string(&self.name, "имя документа", MAX_DCC_NAME_BYTES)?;
        if self.version == 0 {
            return Err(DccError::InvalidField(
                "версия документа должна быть >= 1".to_owned(),
            ));
        }
        self.mesh.validate_invariants().map_err(DccError::Mesh)?;
        // Selection must reference existing elements.
        let mut sel = self.selection.clone();
        let before = (sel.vertex_count(), sel.edge_count(), sel.face_count());
        sel.retain_existing(&self.mesh);
        let after = (sel.vertex_count(), sel.edge_count(), sel.face_count());
        if before != after {
            return Err(DccError::InvalidField(
                "selection содержит несуществующие элементы".to_owned(),
            ));
        }
        Ok(())
    }

    /// Return topology report.
    #[must_use]
    pub fn topology_report(&self) -> TopologyReport {
        self.mesh.validate_topology()
    }

    /// Compute mesh stats (bounds/centroid/counts).
    pub fn stats(&self) -> Result<DccStats, DccError> {
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        let mut sum = [0.0f64; 3];
        let mut count: usize = 0;
        for (_id, vertex) in self.mesh.vertices() {
            let p = vertex.position;
            for axis in 0..3 {
                let value = p[axis];
                if !value.is_finite() {
                    return Err(DccError::InvalidField(format!(
                        "позиция вершины содержит не конечное значение по оси {axis}"
                    )));
                }
                if value < min[axis] {
                    min[axis] = value;
                }
                if value > max[axis] {
                    max[axis] = value;
                }
                sum[axis] += f64::from(value);
            }
            count = checked_usize_add(count, 1, "количество вершин")?;
        }
        let (bounds_min, bounds_max, centroid) = if count == 0 {
            (None, None, None)
        } else {
            let mut c = [0.0f32; 3];
            for axis in 0..3 {
                let value = sum[axis] / (count as f64);
                if !value.is_finite() || value.abs() > f64::from(f32::MAX) {
                    return Err(DccError::Overflow("центроид документа".to_owned()));
                }
                c[axis] = value as f32;
            }
            (Some(min), Some(max), Some(c))
        };
        Ok(DccStats {
            vertex_count: self.mesh.vertex_count(),
            edge_count: self.mesh.edge_count(),
            face_count: self.mesh.face_count(),
            bounds_min,
            bounds_max,
            centroid,
        })
    }

    /// Add a primitive into the document as a new mesh (replace) or merge?
    ///
    /// This method replaces the current mesh with the generated primitive and
    /// clears selection/history. It is transactional: on error the document is unchanged.
    pub fn set_primitive(&mut self, primitive: &DccPrimitive) -> Result<(), DccError> {
        let mesh = build_primitive(primitive)?;
        let mut next = self.clone();
        next.mesh = mesh;
        next.selection.clear();
        next.history.clear();
        next.validate()?;
        *self = next;
        Ok(())
    }

    /// Append a primitive to the current mesh (vertices/faces are merged with fresh IDs).
    ///
    /// Transactional: on error the document is unchanged.
    pub fn add_primitive(&mut self, primitive: &DccPrimitive) -> Result<(), DccError> {
        let built = build_primitive(primitive)?;
        let mut next = self.clone();
        append_mesh(&mut next.mesh, &built)?;
        next.selection.retain_existing(&next.mesh);
        next.validate()?;
        *self = next;
        Ok(())
    }

    /// Apply a mesh edit command through the command history (supports undo/redo).
    ///
    /// Transactional: on error the document is unchanged.
    pub fn apply_command(&mut self, command: MeshEditCommand) -> Result<(), DccError> {
        let mut next = self.clone();
        next.history
            .apply(&mut next.mesh, command)
            .map_err(DccError::Mesh)?;
        next.selection.retain_existing(&next.mesh);
        next.validate()?;
        *self = next;
        Ok(())
    }

    /// Apply a batch of mesh edit commands as a single undoable operation.
    ///
    /// Transactional: on error the document is unchanged.
    pub fn apply_batch(&mut self, commands: Vec<MeshEditCommand>) -> Result<(), DccError> {
        let command = MeshEditCommand::Batch { commands };
        self.apply_command(command)
    }

    /// Undo last command.
    pub fn undo(&mut self) -> Result<(), DccError> {
        let mut next = self.clone();
        next.history.undo(&mut next.mesh).map_err(DccError::Mesh)?;
        next.selection.retain_existing(&next.mesh);
        next.validate()?;
        *self = next;
        Ok(())
    }

    /// Redo last undone command.
    pub fn redo(&mut self) -> Result<(), DccError> {
        let mut next = self.clone();
        next.history.redo(&mut next.mesh).map_err(DccError::Mesh)?;
        next.selection.retain_existing(&next.mesh);
        next.validate()?;
        *self = next;
        Ok(())
    }

    /// Convert to runtime mesh asset.
    pub fn to_mesh_asset(&self) -> Result<MeshAsset, DccError> {
        self.validate()?;
        self.mesh.to_mesh_asset().map_err(DccError::Mesh)
    }

    /// Build a document from a runtime mesh asset.
    pub fn from_mesh_asset(
        id: impl Into<String>,
        name: impl Into<String>,
        asset: &MeshAsset,
    ) -> Result<Self, DccError> {
        let mesh = EditableMesh::from_mesh_asset(asset).map_err(DccError::Mesh)?;
        let mut doc = Self::new(id, name)?;
        doc.mesh = mesh;
        doc.validate()?;
        Ok(doc)
    }
}

fn append_mesh(target: &mut EditableMesh, source: &EditableMesh) -> Result<(), DccError> {
    let mut next = target.clone();
    let mut id_map: BTreeMap<VertexId, VertexId> = BTreeMap::new();

    let new_vertex_count = next
        .vertex_count()
        .checked_add(source.vertex_count())
        .ok_or_else(|| DccError::Overflow("количество вершин после merge".to_owned()))?;
    if new_vertex_count > MAX_EDIT_VERTICES {
        return Err(DccError::LimitExceeded(format!(
            "количество вершин после merge {new_vertex_count} превышает {MAX_EDIT_VERTICES}"
        )));
    }
    let new_face_count = next
        .face_count()
        .checked_add(source.face_count())
        .ok_or_else(|| DccError::Overflow("количество граней после merge".to_owned()))?;
    if new_face_count > MAX_EDIT_FACES {
        return Err(DccError::LimitExceeded(format!(
            "количество граней после merge {new_face_count} превышает {MAX_EDIT_FACES}"
        )));
    }

    for (old_id, vertex) in source.vertices() {
        let new_id = next.add_vertex(vertex.clone()).map_err(DccError::Mesh)?;
        id_map.insert(old_id, new_id);
    }
    for (_old_face_id, face) in source.faces() {
        let mut mapped: Vec<VertexId> = Vec::with_capacity(face.vertices().len());
        for old in face.vertices() {
            let new_id = id_map.get(old).copied().ok_or_else(|| {
                DccError::InvalidField(format!(
                    "исходная грань ссылается на отсутствующую вершину {old}"
                ))
            })?;
            mapped.push(new_id);
        }
        // Material index 0 is always valid in both meshes.
        if face.material_index() != 0 {
            return Err(DccError::InvalidField(
                "merge поддерживает только material_index=0 у примитива".to_owned(),
            ));
        }
        next.add_face(mapped).map_err(DccError::Mesh)?;
    }
    next.validate_invariants().map_err(DccError::Mesh)?;
    *target = next;
    Ok(())
}

fn observe_next_vertex_id(mesh: &EditableMesh) -> u32 {
    let mut probe = mesh.clone();
    match probe.add_vertex(MeshVertex {
        position: [0.0, 0.0, 0.0],
        uv: [0.0, 0.0],
        normal: None,
    }) {
        Ok(id) => id.get(),
        Err(_) => MAX_STABLE_ID.saturating_add(1),
    }
}

fn observe_next_face_id(mesh: &EditableMesh) -> u32 {
    let mut probe = mesh.clone();
    // Need at least 3 vertices.
    let mut verts: Vec<VertexId> = probe.vertices().map(|(id, _)| id).take(3).collect();
    while verts.len() < 3 {
        let Ok(id) = probe.add_vertex(MeshVertex {
            position: [verts.len() as f32, 0.0, 0.0],
            uv: [0.0, 0.0],
            normal: None,
        }) else {
            return MAX_STABLE_ID.saturating_add(1);
        };
        verts.push(id);
    }
    match probe.add_face(verts) {
        Ok(id) => id.get(),
        Err(_) => MAX_STABLE_ID.saturating_add(1),
    }
}

fn ogon_parse_options() -> OgonParseOptions {
    OgonParseOptions::default()
}

fn ogon_require_string<'a>(node: &'a OgonNode, key: &str) -> Result<&'a str, DccError> {
    let value = node
        .get_attribute(key)
        .ok_or_else(|| DccError::MissingField(format!("{}.{}", node.id, key)))?;
    match value {
        OgonValue::String(s) => Ok(s.as_str()),
        _ => Err(DccError::InvalidField(format!(
            "{}.{} должен быть строкой",
            node.id, key
        ))),
    }
}

fn ogon_require_bool(node: &OgonNode, key: &str) -> Result<bool, DccError> {
    let value = node
        .get_attribute(key)
        .ok_or_else(|| DccError::MissingField(format!("{}.{}", node.id, key)))?;
    match value {
        OgonValue::Bool(v) => Ok(*v),
        _ => Err(DccError::InvalidField(format!(
            "{}.{} должен быть bool",
            node.id, key
        ))),
    }
}

fn ogon_require_u32(node: &OgonNode, key: &str) -> Result<u32, DccError> {
    let value = node
        .get_attribute(key)
        .ok_or_else(|| DccError::MissingField(format!("{}.{}", node.id, key)))?;
    match value {
        OgonValue::Int(v) => {
            if *v < 0 || *v > i64::from(u32::MAX) {
                return Err(DccError::InvalidField(format!(
                    "{}.{} вне диапазона u32: {}",
                    node.id, key, v
                )));
            }
            Ok(*v as u32)
        }
        _ => Err(DccError::InvalidField(format!(
            "{}.{} должен быть целым числом",
            node.id, key
        ))),
    }
}

fn ogon_require_f32(node: &OgonNode, key: &str) -> Result<f32, DccError> {
    let value = node
        .get_attribute(key)
        .ok_or_else(|| DccError::MissingField(format!("{}.{}", node.id, key)))?;
    let number = match value {
        OgonValue::Float(v) => *v,
        OgonValue::Int(v) => *v as f64,
        _ => {
            return Err(DccError::InvalidField(format!(
                "{}.{} должен быть числом",
                node.id, key
            )))
        }
    };
    if !number.is_finite() || number.abs() > f64::from(f32::MAX) {
        return Err(DccError::InvalidField(format!(
            "{}.{} должен быть конечным f32",
            node.id, key
        )));
    }
    let out = number as f32;
    if !out.is_finite() {
        return Err(DccError::InvalidField(format!(
            "{}.{} должен быть конечным f32",
            node.id, key
        )));
    }
    Ok(out)
}

fn ogon_require_u32_array(node: &OgonNode, key: &str) -> Result<Vec<u32>, DccError> {
    let value = node
        .get_attribute(key)
        .ok_or_else(|| DccError::MissingField(format!("{}.{}", node.id, key)))?;
    let OgonValue::Array(items) = value else {
        return Err(DccError::InvalidField(format!(
            "{}.{} должен быть массивом",
            node.id, key
        )));
    };
    let mut out = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        match item {
            OgonValue::Int(v) => {
                if *v < 0 || *v > i64::from(u32::MAX) {
                    return Err(DccError::InvalidField(format!(
                        "{}.{}[{}] вне диапазона u32: {}",
                        node.id, key, index, v
                    )));
                }
                out.push(*v as u32);
            }
            _ => {
                return Err(DccError::InvalidField(format!(
                    "{}.{}[{}] должен быть целым числом",
                    node.id, key, index
                )))
            }
        }
    }
    Ok(out)
}

fn meta_require_string(meta: &OgonMetadata, key: &str) -> Result<String, DccError> {
    meta.custom
        .get(key)
        .cloned()
        .ok_or_else(|| DccError::MissingField(format!("metadata.{key}")))
}

fn meta_require_u32(meta: &OgonMetadata, key: &str) -> Result<u32, DccError> {
    let raw = meta_require_string(meta, key)?;
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return Err(DccError::InvalidField(format!(
            "metadata.{key} должен быть десятичным u32"
        )));
    }
    let value = raw
        .parse::<u64>()
        .map_err(|_| DccError::InvalidField(format!("metadata.{key} вне диапазона u32")))?;
    if value > u64::from(u32::MAX) {
        return Err(DccError::InvalidField(format!(
            "metadata.{key} вне диапазона u32"
        )));
    }
    Ok(value as u32)
}

fn validate_metadata(doc: &OgonDocument) -> Result<(String, String, u32, u32, u32), DccError> {
    if doc.metadata.version.as_deref() != Some("1.0") {
        return Err(DccError::Format(
            "ожидается OGON metadata version \"1.0\"".to_owned(),
        ));
    }
    let format = meta_require_string(&doc.metadata, "format")?;
    if format != DCC_FORMAT {
        return Err(DccError::Format(format!(
            "неподдерживаемый format: {format}"
        )));
    }
    let schema = meta_require_string(&doc.metadata, "schema")?;
    if schema != DCC_SCHEMA {
        return Err(DccError::Format(format!(
            "неподдерживаемая schema: {schema}"
        )));
    }
    let doc_version = meta_require_string(&doc.metadata, "doc_version")?;
    if doc_version != DCC_DOC_VERSION {
        return Err(DccError::Format(format!(
            "неподдерживаемая doc_version: {doc_version}"
        )));
    }
    let id = ensure_id_string(
        &meta_require_string(&doc.metadata, "doc_id")?,
        "doc_id",
        MAX_DCC_ID_BYTES,
    )?;
    let name = ensure_id_string(
        &meta_require_string(&doc.metadata, "doc_name")?,
        "doc_name",
        MAX_DCC_NAME_BYTES,
    )?;
    let next_vertex_id = meta_require_u32(&doc.metadata, "next_vertex_id")?;
    let next_face_id = meta_require_u32(&doc.metadata, "next_face_id")?;
    let version = 1u32;
    Ok((id, name, version, next_vertex_id, next_face_id))
}

impl DccDocument {
    /// Serialize the document to canonical OGON text.
    pub fn to_ogon_string(&self) -> Result<String, DccError> {
        self.validate()?;
        let next_vertex_id = observe_next_vertex_id(&self.mesh);
        let next_face_id = observe_next_face_id(&self.mesh);
        let mut doc = OgonDocument::new();
        doc.metadata = self.build_ogon_metadata(next_vertex_id, next_face_id);
        self.push_dcc_meta_node(&mut doc)?;
        self.push_material_nodes(&mut doc)?;
        self.push_vertex_nodes(&mut doc)?;
        self.push_face_nodes(&mut doc)?;
        doc.to_ogon().map_err(DccError::from)
    }

    fn build_ogon_metadata(&self, next_vertex_id: u32, next_face_id: u32) -> OgonMetadata {
        let mut custom = BTreeMap::new();
        custom.insert("format".to_owned(), DCC_FORMAT.to_owned());
        custom.insert("schema".to_owned(), DCC_SCHEMA.to_owned());
        custom.insert("doc_version".to_owned(), DCC_DOC_VERSION.to_owned());
        custom.insert("doc_id".to_owned(), self.id.clone());
        custom.insert("doc_name".to_owned(), self.name.clone());
        custom.insert("next_vertex_id".to_owned(), next_vertex_id.to_string());
        custom.insert("next_face_id".to_owned(), next_face_id.to_string());
        OgonMetadata {
            version: Some("1.0".to_owned()),
            author: None,
            description: None,
            custom,
        }
    }

    fn push_dcc_meta_node(&self, doc: &mut OgonDocument) -> Result<(), DccError> {
        let mut selected_vertices: Vec<u32> =
            self.selection.vertices().map(VertexId::get).collect();
        selected_vertices.sort_unstable();
        let mut selected_edges: Vec<u32> = self
            .selection
            .edges()
            .map(super::mesh_edit::EdgeId::get)
            .collect();
        selected_edges.sort_unstable();
        let mut selected_faces: Vec<u32> = self.selection.faces().map(FaceId::get).collect();
        selected_faces.sort_unstable();
        let meta_node = OgonNode::new("DccMeta", "meta")
            .with_attribute(
                "selected_vertices",
                OgonValue::Array(
                    selected_vertices
                        .iter()
                        .map(|v| OgonValue::Int(i64::from(*v)))
                        .collect(),
                ),
            )
            .with_attribute(
                "selected_edges",
                OgonValue::Array(
                    selected_edges
                        .iter()
                        .map(|v| OgonValue::Int(i64::from(*v)))
                        .collect(),
                ),
            )
            .with_attribute(
                "selected_faces",
                OgonValue::Array(
                    selected_faces
                        .iter()
                        .map(|v| OgonValue::Int(i64::from(*v)))
                        .collect(),
                ),
            )
            .with_attribute(
                "vertex_count",
                OgonValue::Int(self.mesh.vertex_count() as i64),
            )
            .with_attribute("face_count", OgonValue::Int(self.mesh.face_count() as i64))
            .with_attribute("edge_count", OgonValue::Int(self.mesh.edge_count() as i64));
        doc.graph.add_node(meta_node)?;
        Ok(())
    }

    fn push_material_nodes(&self, doc: &mut OgonDocument) -> Result<(), DccError> {
        for (index, slot) in self.mesh.material_slots().iter().enumerate() {
            let node = OgonNode::new("Material", format!("mat_{index}"))
                .with_attribute("index", OgonValue::Int(index as i64))
                .with_attribute("name", OgonValue::String(slot.name().to_owned()))
                .with_attribute(
                    "ref",
                    OgonValue::String(slot.material_ref().unwrap_or("").to_owned()),
                );
            doc.graph.add_node(node)?;
        }
        Ok(())
    }

    fn push_vertex_nodes(&self, doc: &mut OgonDocument) -> Result<(), DccError> {
        for (id, vertex) in self.mesh.vertices() {
            let normal = vertex.normal;
            let node = OgonNode::new("Vertex", format!("v_{}", id.get()))
                .with_attribute("id", OgonValue::Int(i64::from(id.get())))
                .with_attribute("x", OgonValue::Float(f64::from(vertex.position[0])))
                .with_attribute("y", OgonValue::Float(f64::from(vertex.position[1])))
                .with_attribute("z", OgonValue::Float(f64::from(vertex.position[2])))
                .with_attribute("u", OgonValue::Float(f64::from(vertex.uv[0])))
                .with_attribute("v", OgonValue::Float(f64::from(vertex.uv[1])))
                .with_attribute("has_normal", OgonValue::Bool(normal.is_some()))
                .with_attribute(
                    "nx",
                    OgonValue::Float(f64::from(normal.map_or(0.0, |n| n[0]))),
                )
                .with_attribute(
                    "ny",
                    OgonValue::Float(f64::from(normal.map_or(0.0, |n| n[1]))),
                )
                .with_attribute(
                    "nz",
                    OgonValue::Float(f64::from(normal.map_or(0.0, |n| n[2]))),
                );
            doc.graph.add_node(node)?;
        }
        Ok(())
    }

    fn push_face_nodes(&self, doc: &mut OgonDocument) -> Result<(), DccError> {
        for (id, face) in self.mesh.faces() {
            let verts: Vec<OgonValue> = face
                .vertices()
                .iter()
                .map(|v| OgonValue::Int(i64::from(v.get())))
                .collect();
            let node = OgonNode::new("Face", format!("f_{}", id.get()))
                .with_attribute("id", OgonValue::Int(i64::from(id.get())))
                .with_attribute("material", OgonValue::Int(i64::from(face.material_index())))
                .with_attribute("vertices", OgonValue::Array(verts));
            doc.graph.add_node(node)?;
        }
        Ok(())
    }
}

impl DccDocument {
    /// Parse a DCC mesh document from OGON text.
    /// Parse a DCC mesh document from OGON text.
    pub fn from_ogon_str(text: &str) -> Result<Self, DccError> {
        let trimmed = text.trim_start();
        if trimmed.starts_with('{') || trimmed.starts_with('[') {
            return Err(DccError::Format(
                "ожидался OGON-документ, получен JSON/не-OGON".to_owned(),
            ));
        }

        let ogon = OgonDocument::parse_with_options(text, &ogon_parse_options())?;
        let (doc_id, doc_name, version, next_vertex_id, next_face_id) = validate_metadata(&ogon)?;

        if next_vertex_id == 0 || next_face_id == 0 {
            return Err(DccError::InvalidField(
                "next_vertex_id/next_face_id должны быть >= 1".to_owned(),
            ));
        }
        if next_vertex_id > MAX_STABLE_ID.saturating_add(1)
            || next_face_id > MAX_STABLE_ID.saturating_add(1)
        {
            return Err(DccError::LimitExceeded(
                "next_vertex_id/next_face_id превышают MAX_STABLE_ID".to_owned(),
            ));
        }

        let (meta, material_nodes, vertex_nodes, face_nodes) = collect_dcc_nodes(&ogon)?;
        let materials_by_index = parse_dcc_materials(&material_nodes)?;
        let mat_count = materials_by_index.len() as u32;
        let vertices_by_id = parse_dcc_vertices(&vertex_nodes, next_vertex_id)?;
        let faces_by_id = parse_dcc_faces(&face_nodes, mat_count, &vertices_by_id, next_face_id)?;

        let selected_vertices_raw = ogon_require_u32_array(meta, "selected_vertices")?;
        let selected_edges_raw = ogon_require_u32_array(meta, "selected_edges")?;
        let selected_faces_raw = ogon_require_u32_array(meta, "selected_faces")?;
        validate_dcc_selection(
            &selected_vertices_raw,
            &selected_faces_raw,
            &vertices_by_id,
            &faces_by_id,
        )?;

        let mesh = rebuild_dcc_mesh(
            &materials_by_index,
            &vertices_by_id,
            &faces_by_id,
            next_vertex_id,
            next_face_id,
        )?;
        let selection = rebuild_dcc_selection(
            &mesh,
            &selected_vertices_raw,
            &selected_edges_raw,
            &selected_faces_raw,
        )?;

        let out = DccDocument {
            id: doc_id,
            name: doc_name,
            version,
            mesh,
            selection,
            history: CommandHistory::new(),
        };
        out.validate()?;
        Ok(out)
    }
}

type DccNodeGroups<'a> = (
    &'a OgonNode,
    Vec<&'a OgonNode>,
    Vec<&'a OgonNode>,
    Vec<&'a OgonNode>,
);

fn collect_dcc_nodes(ogon: &OgonDocument) -> Result<DccNodeGroups<'_>, DccError> {
    let mut meta_node: Option<&OgonNode> = None;
    let mut material_nodes: Vec<&OgonNode> = Vec::new();
    let mut vertex_nodes: Vec<&OgonNode> = Vec::new();
    let mut face_nodes: Vec<&OgonNode> = Vec::new();

    for node in &ogon.graph.nodes {
        match node.type_name.as_str() {
            "DccMeta" => {
                if meta_node.is_some() {
                    return Err(DccError::InvalidField(
                        "обнаружено более одного узла DccMeta".to_owned(),
                    ));
                }
                meta_node = Some(node);
            }
            "Material" => material_nodes.push(node),
            "Vertex" => vertex_nodes.push(node),
            "Face" => face_nodes.push(node),
            other => {
                return Err(DccError::InvalidField(format!(
                    "неизвестный тип узла OGON: {other}"
                )))
            }
        }
    }

    let meta = meta_node.ok_or_else(|| DccError::MissingField("узел DccMeta".to_owned()))?;
    if meta.id != "meta" {
        return Err(DccError::InvalidField(
            "узел DccMeta должен иметь id \"meta\"".to_owned(),
        ));
    }
    Ok((meta, material_nodes, vertex_nodes, face_nodes))
}

fn parse_dcc_materials(
    material_nodes: &[&OgonNode],
) -> Result<BTreeMap<u32, (String, Option<String>)>, DccError> {
    let mut materials_by_index: BTreeMap<u32, (String, Option<String>)> = BTreeMap::new();
    for node in material_nodes {
        let index = ogon_require_u32(node, "index")?;
        let name = ogon_require_string(node, "name")?.to_owned();
        let reference_raw = ogon_require_string(node, "ref")?.to_owned();
        let reference = if reference_raw.trim().is_empty() {
            None
        } else {
            Some(reference_raw)
        };
        if materials_by_index
            .insert(index, (name, reference))
            .is_some()
        {
            return Err(DccError::InvalidField(format!(
                "дублирующийся индекс материала: {index}"
            )));
        }
    }
    if materials_by_index.is_empty() {
        return Err(DccError::MissingField(
            "хотя бы один Material слот".to_owned(),
        ));
    }
    if materials_by_index.len() > MAX_MATERIAL_SLOTS {
        return Err(DccError::LimitExceeded(format!(
            "количество material slots {} превышает {MAX_MATERIAL_SLOTS}",
            materials_by_index.len()
        )));
    }
    let mat_count = materials_by_index.len() as u32;
    for index in 0..mat_count {
        if !materials_by_index.contains_key(&index) {
            return Err(DccError::InvalidField(format!(
                "индексы material slots должны быть непрерывными 0..{}, отсутствует {index}",
                mat_count - 1
            )));
        }
    }
    if materials_by_index.len() != material_nodes.len() {
        return Err(DccError::InvalidField(
            "некорректный набор material slots".to_owned(),
        ));
    }
    Ok(materials_by_index)
}

fn parse_dcc_vertices(
    vertex_nodes: &[&OgonNode],
    next_vertex_id: u32,
) -> Result<BTreeMap<u32, MeshVertex>, DccError> {
    let mut vertices_by_id: BTreeMap<u32, MeshVertex> = BTreeMap::new();
    for node in vertex_nodes {
        let id = ogon_require_u32(node, "id")?;
        if id == 0 || id > MAX_STABLE_ID {
            return Err(DccError::InvalidField(format!(
                "id вершины вне диапазона: {id}"
            )));
        }
        let expected_node_id = format!("v_{id}");
        if node.id != expected_node_id {
            return Err(DccError::InvalidField(format!(
                "id узла вершины {} не соответствует полю id={id}",
                node.id
            )));
        }
        let x = ogon_require_f32(node, "x")?;
        let y = ogon_require_f32(node, "y")?;
        let z = ogon_require_f32(node, "z")?;
        let u = ogon_require_f32(node, "u")?;
        let v = ogon_require_f32(node, "v")?;
        let has_normal = ogon_require_bool(node, "has_normal")?;
        let nx = ogon_require_f32(node, "nx")?;
        let ny = ogon_require_f32(node, "ny")?;
        let nz = ogon_require_f32(node, "nz")?;
        let normal = if has_normal { Some([nx, ny, nz]) } else { None };
        let vertex = MeshVertex::new([x, y, z], [u, v], normal).map_err(DccError::Mesh)?;
        if vertices_by_id.insert(id, vertex).is_some() {
            return Err(DccError::InvalidField(format!(
                "дублирующийся id вершины: {id}"
            )));
        }
    }
    if vertices_by_id.len() > MAX_EDIT_VERTICES {
        return Err(DccError::LimitExceeded(format!(
            "количество вершин {} превышает {MAX_EDIT_VERTICES}",
            vertices_by_id.len()
        )));
    }
    let max_vertex_id = vertices_by_id.keys().next_back().copied().unwrap_or(0);
    if next_vertex_id <= max_vertex_id {
        return Err(DccError::InvalidField(format!(
            "next_vertex_id={next_vertex_id} должен быть больше максимального id вершины {max_vertex_id}"
        )));
    }
    if (next_vertex_id - 1) as usize > MAX_EDIT_VERTICES {
        return Err(DccError::LimitExceeded(format!(
            "next_vertex_id={next_vertex_id} превышает допустимый предел восстановления"
        )));
    }
    Ok(vertices_by_id)
}

fn parse_dcc_faces(
    face_nodes: &[&OgonNode],
    mat_count: u32,
    vertices_by_id: &BTreeMap<u32, MeshVertex>,
    next_face_id: u32,
) -> Result<BTreeMap<u32, (u32, Vec<u32>)>, DccError> {
    let mut faces_by_id: BTreeMap<u32, (u32, Vec<u32>)> = BTreeMap::new();
    for node in face_nodes {
        let id = ogon_require_u32(node, "id")?;
        if id == 0 || id > MAX_STABLE_ID {
            return Err(DccError::InvalidField(format!(
                "id грани вне диапазона: {id}"
            )));
        }
        let expected_node_id = format!("f_{id}");
        if node.id != expected_node_id {
            return Err(DccError::InvalidField(format!(
                "id узла грани {} не соответствует полю id={id}",
                node.id
            )));
        }
        let material = ogon_require_u32(node, "material")?;
        if material >= mat_count {
            return Err(DccError::InvalidField(format!(
                "material индекс {material} вне диапазона 0..{}",
                mat_count - 1
            )));
        }
        let verts = ogon_require_u32_array(node, "vertices")?;
        if verts.len() < 3 {
            return Err(DccError::InvalidField(format!(
                "грань f_{id} должна содержать >= 3 вершин"
            )));
        }
        if verts.len() > MAX_FACE_VERTICES {
            return Err(DccError::LimitExceeded(format!(
                "грань f_{id} превышает лимит вершин {MAX_FACE_VERTICES}"
            )));
        }
        let mut seen = BTreeSet::new();
        for vid in &verts {
            if *vid == 0 || *vid > MAX_STABLE_ID {
                return Err(DccError::InvalidField(format!(
                    "грань f_{id} содержит некорректный id вершины {vid}"
                )));
            }
            if !seen.insert(*vid) {
                return Err(DccError::InvalidField(format!(
                    "грань f_{id} содержит дубликат вершины {vid}"
                )));
            }
            if !vertices_by_id.contains_key(vid) {
                return Err(DccError::InvalidField(format!(
                    "грань f_{id} ссылается на отсутствующую вершину {vid}"
                )));
            }
        }
        if faces_by_id.insert(id, (material, verts)).is_some() {
            return Err(DccError::InvalidField(format!(
                "дублирующийся id грани: {id}"
            )));
        }
    }
    if faces_by_id.len() > MAX_EDIT_FACES {
        return Err(DccError::LimitExceeded(format!(
            "количество граней {} превышает {MAX_EDIT_FACES}",
            faces_by_id.len()
        )));
    }
    let max_face_id = faces_by_id.keys().next_back().copied().unwrap_or(0);
    if next_face_id <= max_face_id {
        return Err(DccError::InvalidField(format!(
            "next_face_id={next_face_id} должен быть больше максимального id грани {max_face_id}"
        )));
    }
    if (next_face_id - 1) as usize > MAX_EDIT_FACES {
        return Err(DccError::LimitExceeded(format!(
            "next_face_id={next_face_id} превышает допустимый предел восстановления"
        )));
    }
    Ok(faces_by_id)
}

fn validate_dcc_selection(
    selected_vertices_raw: &[u32],
    selected_faces_raw: &[u32],
    vertices_by_id: &BTreeMap<u32, MeshVertex>,
    faces_by_id: &BTreeMap<u32, (u32, Vec<u32>)>,
) -> Result<(), DccError> {
    for vid in selected_vertices_raw {
        if !vertices_by_id.contains_key(vid) {
            return Err(DccError::InvalidField(format!(
                "selection ссылается на отсутствующую вершину {vid}"
            )));
        }
    }
    for fid in selected_faces_raw {
        if !faces_by_id.contains_key(fid) {
            return Err(DccError::InvalidField(format!(
                "selection ссылается на отсутствующую грань {fid}"
            )));
        }
    }
    Ok(())
}

fn rebuild_dcc_mesh(
    materials_by_index: &BTreeMap<u32, (String, Option<String>)>,
    vertices_by_id: &BTreeMap<u32, MeshVertex>,
    faces_by_id: &BTreeMap<u32, (u32, Vec<u32>)>,
    next_vertex_id: u32,
    next_face_id: u32,
) -> Result<EditableMesh, DccError> {
    let mut mesh = EditableMesh::new();
    let (name0, ref0) = materials_by_index
        .get(&0)
        .cloned()
        .ok_or_else(|| DccError::InvalidField("отсутствует material slot 0".to_owned()))?;
    mesh.update_material_slot(0, &name0, ref0.as_deref())
        .map_err(DccError::Mesh)?;
    let mat_count = materials_by_index.len() as u32;
    for index in 1..mat_count {
        let (name, reference) = materials_by_index
            .get(&index)
            .cloned()
            .ok_or_else(|| DccError::InvalidField(format!("отсутствует material slot {index}")))?;
        let slot = MaterialSlot::new(&name, reference.as_deref()).map_err(DccError::Mesh)?;
        let added = mesh.add_material_slot(slot).map_err(DccError::Mesh)?;
        if added != index {
            return Err(DccError::InvalidField(format!(
                "несогласованный индекс material slot: ожидался {index}, получен {added}"
            )));
        }
    }

    let mut dummy_vertices: Vec<VertexId> = Vec::new();
    for raw_id in 1..next_vertex_id {
        if let Some(vertex) = vertices_by_id.get(&raw_id) {
            let added = mesh.add_vertex(vertex.clone()).map_err(DccError::Mesh)?;
            if added.get() != raw_id {
                return Err(DccError::InvalidField(format!(
                    "несогласованный id вершины при восстановлении: ожидался {raw_id}, получен {}",
                    added.get()
                )));
            }
        } else {
            let dummy =
                MeshVertex::new([0.0, 0.0, 0.0], [0.0, 0.0], None).map_err(DccError::Mesh)?;
            let added = mesh.add_vertex(dummy).map_err(DccError::Mesh)?;
            if added.get() != raw_id {
                return Err(DccError::InvalidField(format!(
                    "несогласованный dummy id вершины: ожидался {raw_id}, получен {}",
                    added.get()
                )));
            }
            dummy_vertices.push(added);
        }
    }

    let mut dummy_faces: Vec<FaceId> = Vec::new();
    let any_three: Vec<VertexId> = vertices_by_id
        .keys()
        .take(3)
        .map(|id| VertexId(*id))
        .collect();
    for raw_id in 1..next_face_id {
        if let Some((material, verts_raw)) = faces_by_id.get(&raw_id) {
            let verts: Vec<VertexId> = verts_raw.iter().map(|v| VertexId(*v)).collect();
            let added = mesh.add_face(verts.clone()).map_err(DccError::Mesh)?;
            if added.get() != raw_id {
                return Err(DccError::InvalidField(format!(
                    "несогласованный id грани при восстановлении: ожидался {raw_id}, получен {}",
                    added.get()
                )));
            }
            if *material != 0 {
                mesh.assign_face_material(&[added], *material)
                    .map_err(DccError::Mesh)?;
            }
        } else {
            if any_three.len() < 3 {
                return Err(DccError::InvalidField(
                    "невозможно восстановить разрывы face id без вершин".to_owned(),
                ));
            }
            let added = mesh.add_face(any_three.clone()).map_err(DccError::Mesh)?;
            if added.get() != raw_id {
                return Err(DccError::InvalidField(format!(
                    "несогласованный dummy id грани: ожидался {raw_id}, получен {}",
                    added.get()
                )));
            }
            dummy_faces.push(added);
        }
    }

    for face_id in dummy_faces {
        if mesh.has_face(face_id) {
            mesh.remove_face(face_id).map_err(DccError::Mesh)?;
        }
    }
    for vertex_id in dummy_vertices {
        if mesh.has_vertex(vertex_id) {
            mesh.remove_vertex(vertex_id).map_err(DccError::Mesh)?;
        }
    }
    mesh.validate_invariants().map_err(DccError::Mesh)?;
    Ok(mesh)
}

fn rebuild_dcc_selection(
    mesh: &EditableMesh,
    selected_vertices_raw: &[u32],
    selected_edges_raw: &[u32],
    selected_faces_raw: &[u32],
) -> Result<Selection, DccError> {
    let mut selection = Selection::new();
    for vid in selected_vertices_raw {
        selection.select_vertex(VertexId(*vid));
    }
    for eid in selected_edges_raw {
        let edge_id = crate::mesh_edit::EdgeId(*eid);
        if !mesh.has_edge(edge_id) {
            return Err(DccError::InvalidField(format!(
                "selection ссылается на отсутствующее ребро e{eid}"
            )));
        }
        selection.select_edge(edge_id);
    }
    for fid in selected_faces_raw {
        selection.select_face(FaceId(*fid));
    }
    Ok(selection)
}

/// Maximum absolute UV scale accepted by projection options.
pub const MAX_UV_SCALE: f32 = 1_000_000.0;
/// Minimum positive UV scale accepted by projection options.
pub const MIN_UV_SCALE: f32 = 0.000_001;
/// Maximum number of rectangles accepted by UV packing.
pub const MAX_UV_PACK_RECTS: usize = 65_536;
/// Maximum atlas dimension in pixels/units accepted by UV packing.
pub const MAX_UV_ATLAS_SIZE: u32 = 16_384;
/// Maximum allowed padding value for UV packing.
pub const MAX_UV_PADDING: f32 = 1_000_000.0;

/// Axis used by UV projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UvAxis {
    /// X axis.
    X,
    /// Y axis.
    Y,
    /// Z axis.
    Z,
}

/// UV projection strategy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum UvProjection {
    /// Planar projection onto a plane perpendicular to `axis`.
    ///
    /// Mapping (position -> raw UV before normalization):
    /// - `X`: `(z, y)`
    /// - `Y`: `(x, z)`
    /// - `Z`: `(x, y)`
    Planar { axis: UvAxis },
    /// Box projection: picks a planar axis per vertex from the dominant normal axis.
    ///
    /// Normal source: vertex normal, then averaged incident-face normal, then +Y fallback.
    /// Tie-break for dominant axis: X, then Y, then Z.
    Box,
    /// Cylindrical projection around `axis` (angle/height).
    ///
    /// Mapping:
    /// - `Y`: `u = atan2(z, x) / (2*pi)`, `v = y`
    /// - `Z`: `u = atan2(x, y) / (2*pi)`, `v = z`
    /// - `X`: `u = atan2(y, z) / (2*pi)`, `v = x`
    Cylindrical { axis: UvAxis },
    /// Spherical projection around `axis` (azimuth/polar).
    ///
    /// Mapping:
    /// - `Y`: `u = atan2(z, x) / (2*pi)`, `v = acos(clamp(y / r, -1, 1)) / pi`
    /// - `Z`: `u = atan2(x, y) / (2*pi)`, `v = acos(clamp(z / r, -1, 1)) / pi`
    /// - `X`: `u = atan2(y, z) / (2*pi)`, `v = acos(clamp(x / r, -1, 1)) / pi`
    Spherical { axis: UvAxis },
}

/// Options for UV projection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UvProjectionOptions {
    /// Uniform scale applied after projection/normalization.
    pub scale: f32,
    /// Offset applied after scaling.
    pub offset: [f32; 2],
    /// Wrap cylindrical/spherical U coordinate into `[0, 1)`.
    ///
    /// Has no effect on planar/box projections (their U comes from position normalization).
    pub wrap: bool,
}

impl UvProjectionOptions {
    /// Validate projection options.
    pub fn validate(&self) -> Result<(), DccError> {
        ensure_finite_f32(self.scale, "UV scale")?;
        if self.scale < MIN_UV_SCALE {
            return Err(DccError::InvalidParameter(format!(
                "UV scale must be >= {MIN_UV_SCALE}"
            )));
        }
        if self.scale > MAX_UV_SCALE {
            return Err(DccError::InvalidParameter(format!(
                "UV scale must be <= {MAX_UV_SCALE}"
            )));
        }
        ensure_finite_f32(self.offset[0], "UV offset U")?;
        ensure_finite_f32(self.offset[1], "UV offset V")?;
        Ok(())
    }
}

/// Report produced by [`DccDocument::project_uvs`].
#[derive(Clone, Debug, PartialEq)]
pub struct UvProjectionReport {
    /// Number of vertices whose UVs were recomputed.
    pub vertex_count: usize,
    /// Minimum UV after projection.
    pub min_uv: [f32; 2],
    /// Maximum UV after projection.
    pub max_uv: [f32; 2],
    /// Number of vertices that used a deterministic degenerate fallback.
    pub degenerate_vertex_count: usize,
    /// Number of faces whose UV area is near zero after projection.
    pub degenerate_face_count: usize,
}

/// Axis-aligned UV rectangle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UvRect {
    /// Minimum corner (inclusive).
    pub min: [f32; 2],
    /// Maximum corner (exclusive/inclusive boundary depending on usage).
    pub max: [f32; 2],
}

impl UvRect {
    /// Validate rectangle coordinates.
    pub fn validate(&self) -> Result<(), DccError> {
        for axis in 0..2 {
            ensure_finite_f32(self.min[axis], "UV rect min")?;
            ensure_finite_f32(self.max[axis], "UV rect max")?;
            if self.min[axis] < 0.0 {
                return Err(DccError::InvalidParameter(
                    "UV rect min must not be negative".to_owned(),
                ));
            }
            if self.max[axis] < 0.0 {
                return Err(DccError::InvalidParameter(
                    "UV rect max must not be negative".to_owned(),
                ));
            }
            if self.max[axis] < self.min[axis] {
                return Err(DccError::InvalidParameter(
                    "UV rect max must be >= min".to_owned(),
                ));
            }
        }
        Ok(())
    }

    fn width(&self) -> f32 {
        self.max[0] - self.min[0]
    }

    fn height(&self) -> f32 {
        self.max[1] - self.min[1]
    }
}

/// Options for deterministic UV rectangle packing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UvPackingOptions {
    /// Atlas size in pixels/units `[width, height]`.
    pub atlas_size: [u32; 2],
    /// Absolute padding added around/ between packed rectangles.
    pub padding: f32,
    /// Maximum number of rectangles accepted.
    pub max_rects: usize,
}

impl UvPackingOptions {
    /// Validate packing options.
    pub fn validate(&self) -> Result<(), DccError> {
        if self.atlas_size[0] == 0 || self.atlas_size[1] == 0 {
            return Err(DccError::InvalidParameter(
                "UV atlas size must be > 0".to_owned(),
            ));
        }
        if self.atlas_size[0] > MAX_UV_ATLAS_SIZE || self.atlas_size[1] > MAX_UV_ATLAS_SIZE {
            return Err(DccError::LimitExceeded(format!(
                "UV atlas size must be <= {MAX_UV_ATLAS_SIZE}"
            )));
        }
        ensure_finite_f32(self.padding, "UV packing padding")?;
        if self.padding < 0.0 {
            return Err(DccError::InvalidParameter(
                "UV packing padding must not be negative".to_owned(),
            ));
        }
        if self.padding > MAX_UV_PADDING {
            return Err(DccError::InvalidParameter(format!(
                "UV packing padding must be <= {MAX_UV_PADDING}"
            )));
        }
        if self.max_rects > MAX_UV_PACK_RECTS {
            return Err(DccError::LimitExceeded(format!(
                "UV packing max_rects must be <= {MAX_UV_PACK_RECTS}"
            )));
        }
        Ok(())
    }
}

/// Placement of one packed UV rectangle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UvRectPlacement {
    /// Original rectangle index from the input slice.
    pub index: usize,
    /// Placed minimum corner in atlas units.
    pub min: [f32; 2],
    /// Placed maximum corner in atlas units.
    pub max: [f32; 2],
}

/// Report produced by [`pack_uv_rects`].
#[derive(Clone, Debug, PartialEq)]
pub struct UvPackingReport {
    /// Deterministic placements in atlas units.
    pub placements: Vec<UvRectPlacement>,
    /// Uniform scale factor applied to source rectangles to fit (1.0 means no scaling).
    pub scale: f32,
    /// Used atlas extent (max occupied corner).
    pub used_size: [f32; 2],
}

/// Report produced by [`validate_uv_document`].
#[derive(Clone, Debug, PartialEq)]
pub struct UvValidationReport {
    /// Number of vertices checked.
    pub vertex_count: usize,
    /// Number of faces checked.
    pub face_count: usize,
    /// Number of vertices with non-finite UV coordinates.
    pub non_finite_uv_count: usize,
    /// Number of vertices with UV outside `[0, 1]` by more than tolerance.
    pub out_of_unit_range_count: usize,
    /// Number of faces with near-zero UV area.
    pub degenerate_face_count: usize,
    /// Number of face UV AABB pairs that overlap with positive area.
    pub overlapping_uv_bounds_count: usize,
    /// Overall validity flag.
    pub ok: bool,
}

fn uv_planar_axes(axis: UvAxis) -> (usize, usize) {
    match axis {
        UvAxis::X => (2, 1),
        UvAxis::Y => (0, 2),
        UvAxis::Z => (0, 1),
    }
}

fn uv_cylindrical_axes(axis: UvAxis) -> (usize, usize, usize) {
    // (radial_a, radial_b, along)
    match axis {
        UvAxis::Y => (0, 2, 1),
        UvAxis::Z => (0, 1, 2),
        UvAxis::X => (1, 2, 0),
    }
}

fn uv_wrap_unit(value: f32) -> f32 {
    let mut v = value % 1.0;
    if v < 0.0 {
        v += 1.0;
    }
    if v >= 1.0 {
        // Guard floating-point edge case like 1.0 % 1.0 == 0.0 already, but keep deterministic.
        v = 0.0;
    }
    v
}

fn compute_bounds3(mesh: &EditableMesh) -> Option<([f32; 3], [f32; 3])> {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    let mut any = false;
    for (_id, v) in mesh.vertices() {
        any = true;
        for axis in 0..3 {
            let p = v.position[axis];
            if p < min[axis] {
                min[axis] = p;
            }
            if p > max[axis] {
                max[axis] = p;
            }
        }
    }
    if any {
        Some((min, max))
    } else {
        None
    }
}

fn normalize_with_extent(value: f32, min: f32, max: f32) -> (f32, bool) {
    let extent = max - min;
    if !extent.is_finite() || extent <= f32::EPSILON {
        (0.0, true)
    } else {
        ((value - min) / extent, false)
    }
}

fn face_normal_positions(positions: &[[f32; 3]]) -> Option<[f32; 3]> {
    if positions.len() < 3 {
        return None;
    }
    let origin = positions[0];
    let mut best: Option<([f32; 3], f64)> = None;
    for i in 1..(positions.len() - 1) {
        let a = positions[i];
        let b = positions[i + 1];
        let ux = f64::from(a[0]) - f64::from(origin[0]);
        let uy = f64::from(a[1]) - f64::from(origin[1]);
        let uz = f64::from(a[2]) - f64::from(origin[2]);
        let vx = f64::from(b[0]) - f64::from(origin[0]);
        let vy = f64::from(b[1]) - f64::from(origin[1]);
        let vz = f64::from(b[2]) - f64::from(origin[2]);
        let cx = uy * vz - uz * vy;
        let cy = uz * vx - ux * vz;
        let cz = ux * vy - uy * vx;
        let len2 = cx * cx + cy * cy + cz * cz;
        if !len2.is_finite() {
            continue;
        }
        match best {
            Some((_, best_len2)) if len2 <= best_len2 => {}
            _ => {
                let len = len2.sqrt();
                if len <= f64::from(f32::EPSILON) || !len.is_finite() {
                    continue;
                }
                let n = [(cx / len) as f32, (cy / len) as f32, (cz / len) as f32];
                if n.iter().all(|v| v.is_finite()) {
                    best = Some((n, len2));
                }
            }
        }
    }
    best.map(|(n, _)| n)
}

fn collect_vertex_normals(mesh: &EditableMesh) -> BTreeMap<VertexId, [f32; 3]> {
    let mut sums: BTreeMap<VertexId, [f64; 3]> = BTreeMap::new();
    for (_face_id, face) in mesh.faces() {
        let mut positions: Vec<[f32; 3]> = Vec::new();
        let mut valid = true;
        for &vid in face.vertices() {
            if let Some(v) = mesh.vertex(vid) {
                positions.push(v.position);
            } else {
                valid = false;
                break;
            }
        }
        if !valid {
            continue;
        }
        if let Some(n) = face_normal_positions(&positions) {
            for &vid in face.vertices() {
                let entry = sums.entry(vid).or_insert([0.0, 0.0, 0.0]);
                entry[0] += f64::from(n[0]);
                entry[1] += f64::from(n[1]);
                entry[2] += f64::from(n[2]);
            }
        }
    }
    let mut out: BTreeMap<VertexId, [f32; 3]> = BTreeMap::new();
    for (vid, sum) in sums {
        let len = (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]).sqrt();
        if len.is_finite() && len > f64::from(f32::EPSILON) {
            let n = [
                (sum[0] / len) as f32,
                (sum[1] / len) as f32,
                (sum[2] / len) as f32,
            ];
            if n.iter().all(|v| v.is_finite()) {
                out.insert(vid, n);
            }
        }
    }
    out
}

fn dominant_axis(normal: [f32; 3]) -> UvAxis {
    let ax = normal[0].abs();
    let ay = normal[1].abs();
    let az = normal[2].abs();
    if ax >= ay && ax >= az {
        UvAxis::X
    } else if ay >= az {
        UvAxis::Y
    } else {
        UvAxis::Z
    }
}

fn uv_projection_for_vertex(
    projection: UvProjection,
    position: [f32; 3],
    normal_hint: [f32; 3],
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
    options: UvProjectionOptions,
) -> ([f32; 2], bool) {
    match projection {
        UvProjection::Planar { axis } => {
            let (u_axis, v_axis) = uv_planar_axes(axis);
            let (u, du) =
                normalize_with_extent(position[u_axis], bounds_min[u_axis], bounds_max[u_axis]);
            let (v, dv) =
                normalize_with_extent(position[v_axis], bounds_min[v_axis], bounds_max[v_axis]);
            (
                [
                    u * options.scale + options.offset[0],
                    v * options.scale + options.offset[1],
                ],
                du || dv,
            )
        }
        UvProjection::Box => {
            let axis = dominant_axis(normal_hint);
            let (u_axis, v_axis) = uv_planar_axes(axis);
            let (u, du) =
                normalize_with_extent(position[u_axis], bounds_min[u_axis], bounds_max[u_axis]);
            let (v, dv) =
                normalize_with_extent(position[v_axis], bounds_min[v_axis], bounds_max[v_axis]);
            (
                [
                    u * options.scale + options.offset[0],
                    v * options.scale + options.offset[1],
                ],
                du || dv,
            )
        }
        UvProjection::Cylindrical { axis } => {
            let (ra, rb, along) = uv_cylindrical_axes(axis);
            let a = f64::from(position[ra]);
            let b = f64::from(position[rb]);
            let radius = (a * a + b * b).sqrt();
            let mut degenerate = false;
            let u = if radius <= f64::from(f32::EPSILON) {
                degenerate = true;
                0.0f32
            } else {
                let angle = b.atan2(a); // [-pi, pi]
                let raw = (angle / (2.0 * std::f64::consts::PI)) as f32;
                if options.wrap {
                    uv_wrap_unit(raw + 0.5)
                } else {
                    raw
                }
            };
            let (v_norm, dv) =
                normalize_with_extent(position[along], bounds_min[along], bounds_max[along]);
            if dv {
                degenerate = true;
            }
            (
                [
                    u * options.scale + options.offset[0],
                    v_norm * options.scale + options.offset[1],
                ],
                degenerate,
            )
        }
        UvProjection::Spherical { axis } => {
            let (ra, rb, along) = uv_cylindrical_axes(axis);
            let a = f64::from(position[ra]);
            let b = f64::from(position[rb]);
            let c = f64::from(position[along]);
            let radius = (a * a + b * b + c * c).sqrt();
            let horizontal = (a * a + b * b).sqrt();
            let mut degenerate = false;
            let u = if horizontal <= f64::from(f32::EPSILON) {
                degenerate = true;
                0.0f32
            } else {
                let angle = b.atan2(a);
                let raw = (angle / (2.0 * std::f64::consts::PI)) as f32;
                if options.wrap {
                    uv_wrap_unit(raw + 0.5)
                } else {
                    raw
                }
            };
            let v = if radius <= f64::from(f32::EPSILON) {
                degenerate = true;
                0.0f32
            } else {
                let cos_polar = (c / radius).clamp(-1.0, 1.0);
                (cos_polar.acos() / std::f64::consts::PI) as f32
            };
            (
                [
                    u * options.scale + options.offset[0],
                    v * options.scale + options.offset[1],
                ],
                degenerate,
            )
        }
    }
}

impl DccDocument {
    /// Project UVs for all mesh vertices using the selected strategy.
    ///
    /// This operation is transactional: on error the document is not modified.
    /// Degenerate projection cases (for example zero extent/radius/normal) use a
    /// deterministic fallback (UV 0.0 on the affected component) and are counted
    /// in the returned report.
    pub fn project_uvs(
        &mut self,
        projection: UvProjection,
        options: UvProjectionOptions,
    ) -> Result<UvProjectionReport, DccError> {
        options.validate()?;
        let mut next = self.clone();
        next.validate()?;

        let bounds = compute_bounds3(&next.mesh);
        let (bounds_min, bounds_max) = bounds.unwrap_or(([0.0; 3], [0.0; 3]));

        let face_normals = collect_vertex_normals(&next.mesh);

        let mut updates: Vec<(VertexId, [f32; 2])> = Vec::new();
        let mut degenerate_vertex_count: usize = 0;
        let mut min_uv = [f32::INFINITY; 2];
        let mut max_uv = [f32::NEG_INFINITY; 2];

        let vertex_ids: Vec<VertexId> = next.mesh.vertices().map(|(id, _)| id).collect();
        for vid in vertex_ids {
            let vertex = next.mesh.vertex(vid).ok_or_else(|| {
                DccError::InvalidField(format!("vertex {vid:?} missing during UV projection"))
            })?;
            let normal_hint = if let Some(n) = vertex.normal {
                let len2 = f64::from(n[0]) * f64::from(n[0])
                    + f64::from(n[1]) * f64::from(n[1])
                    + f64::from(n[2]) * f64::from(n[2]);
                if len2.is_finite() && len2 > f64::from(f32::EPSILON) {
                    n
                } else {
                    face_normals.get(&vid).copied().unwrap_or([0.0, 1.0, 0.0])
                }
            } else {
                face_normals.get(&vid).copied().unwrap_or([0.0, 1.0, 0.0])
            };

            let (uv, degenerate) = uv_projection_for_vertex(
                projection,
                vertex.position,
                normal_hint,
                bounds_min,
                bounds_max,
                options,
            );
            for axis in 0..2 {
                if !uv[axis].is_finite() {
                    return Err(DccError::Overflow(format!(
                        "UV projection produced non-finite value for vertex {vid:?} axis {axis}"
                    )));
                }
            }
            if degenerate {
                degenerate_vertex_count =
                    checked_usize_add(degenerate_vertex_count, 1, "degenerate UV vertex count")?;
            }
            if uv[0] < min_uv[0] {
                min_uv[0] = uv[0];
            }
            if uv[1] < min_uv[1] {
                min_uv[1] = uv[1];
            }
            if uv[0] > max_uv[0] {
                max_uv[0] = uv[0];
            }
            if uv[1] > max_uv[1] {
                max_uv[1] = uv[1];
            }
            updates.push((vid, uv));
        }

        for (vid, uv) in updates {
            next.mesh.set_vertex_uv(vid, uv).map_err(DccError::Mesh)?;
        }

        let degenerate_face_count = count_degenerate_uv_faces(&next.mesh, 1.0e-12f64)?;

        let vertex_count = next.mesh.vertex_count();
        if vertex_count == 0 {
            min_uv = [0.0, 0.0];
            max_uv = [0.0, 0.0];
        }

        next.validate()?;
        *self = next;
        Ok(UvProjectionReport {
            vertex_count,
            min_uv,
            max_uv,
            degenerate_vertex_count,
            degenerate_face_count,
        })
    }
}

fn count_degenerate_uv_faces(mesh: &EditableMesh, area_epsilon: f64) -> Result<usize, DccError> {
    let mut degenerate: usize = 0;
    for (_face_id, face) in mesh.faces() {
        let vids = face.vertices();
        if vids.len() < 3 {
            degenerate = checked_usize_add(degenerate, 1, "degenerate UV face count")?;
            continue;
        }
        let mut positions_uv: Vec<[f32; 2]> = Vec::with_capacity(vids.len());
        let mut missing = false;
        for &vid in vids {
            if let Some(v) = mesh.vertex(vid) {
                positions_uv.push(v.uv);
            } else {
                missing = true;
                break;
            }
        }
        if missing {
            return Err(DccError::InvalidField(
                "face references missing vertex during UV validation".to_owned(),
            ));
        }
        let mut area2 = 0.0f64;
        for i in 1..(positions_uv.len() - 1) {
            let a = positions_uv[0];
            let b = positions_uv[i];
            let c = positions_uv[i + 1];
            let ux = f64::from(b[0]) - f64::from(a[0]);
            let uy = f64::from(b[1]) - f64::from(a[1]);
            let vx = f64::from(c[0]) - f64::from(a[0]);
            let vy = f64::from(c[1]) - f64::from(a[1]);
            let cross = ux * vy - uy * vx;
            if !cross.is_finite() {
                return Err(DccError::InvalidField(
                    "non-finite UV area encountered".to_owned(),
                ));
            }
            area2 += cross.abs() * 0.5;
        }
        if !area2.is_finite() {
            return Err(DccError::Overflow("UV face area overflow".to_owned()));
        }
        if area2 <= area_epsilon {
            degenerate = checked_usize_add(degenerate, 1, "degenerate UV face count")?;
        }
    }
    Ok(degenerate)
}

fn validate_uv_packing_inputs(rects: &[UvRect], options: UvPackingOptions) -> Result<(), DccError> {
    options.validate()?;
    if rects.len() > options.max_rects {
        return Err(DccError::LimitExceeded(format!(
            "UV rect count {} exceeds max_rects {}",
            rects.len(),
            options.max_rects
        )));
    }
    for (index, rect) in rects.iter().enumerate() {
        rect.validate().map_err(|err| match err {
            DccError::InvalidParameter(msg) => {
                DccError::InvalidParameter(format!("UV rect[{index}]: {msg}"))
            }
            other => other,
        })?;
        let width = rect.width();
        let height = rect.height();
        if !width.is_finite() || !height.is_finite() {
            return Err(DccError::InvalidParameter(format!(
                "UV rect[{index}] has non-finite size"
            )));
        }
    }
    Ok(())
}

fn uv_packing_order(rects: &[UvRect]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..rects.len()).collect();
    order.sort_by(|&a, &b| {
        let ra = rects[a];
        let rb = rects[b];
        rb.height()
            .partial_cmp(&ra.height())
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                rb.width()
                    .partial_cmp(&ra.width())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.cmp(&b))
    });
    order
}

fn validate_uv_packing_result(
    placements: &[UvRectPlacement],
    atlas_w: f32,
    atlas_h: f32,
) -> Result<(), DccError> {
    for (i, a) in placements.iter().enumerate() {
        if a.min[0] < -f32::EPSILON
            || a.min[1] < -f32::EPSILON
            || a.max[0] > atlas_w + f32::EPSILON
            || a.max[1] > atlas_h + f32::EPSILON
        {
            return Err(DccError::DoesNotFit(format!(
                "UV packing produced out-of-bounds placement for rect[{}]",
                a.index
            )));
        }
        for b in placements.iter().skip(i + 1) {
            let overlap_x =
                a.min[0] < b.max[0] - f32::EPSILON && a.max[0] > b.min[0] + f32::EPSILON;
            let overlap_y =
                a.min[1] < b.max[1] - f32::EPSILON && a.max[1] > b.min[1] + f32::EPSILON;
            if overlap_x && overlap_y {
                return Err(DccError::Overflow(format!(
                    "UV packing produced overlapping placements for rect[{}] and rect[{}]",
                    a.index, b.index
                )));
            }
        }
    }
    Ok(())
}

/// Deterministically pack UV rectangles into an atlas using a shelf algorithm.
///
/// Rectangles are sorted by descending height, then descending width, then input index.
/// The returned placements contain the original input index and placed bounds in atlas units.
/// `scale` is always `1.0` in this implementation (no automatic downscale); when rectangles
/// do not fit, [`DccError::DoesNotFit`] is returned.
pub fn pack_uv_rects(
    rects: &[UvRect],
    options: UvPackingOptions,
) -> Result<UvPackingReport, DccError> {
    validate_uv_packing_inputs(rects, options)?;

    let atlas_w = options.atlas_size[0] as f32;
    let atlas_h = options.atlas_size[1] as f32;
    if !atlas_w.is_finite() || !atlas_h.is_finite() {
        return Err(DccError::InvalidParameter(
            "UV atlas size is not representable as finite f32".to_owned(),
        ));
    }

    let order = uv_packing_order(rects);
    let pad = options.padding;
    let mut placements: Vec<UvRectPlacement> = Vec::with_capacity(rects.len());
    let mut shelf_y: f32 = pad;
    let mut shelf_h: f32 = 0.0;
    let mut cursor_x: f32 = pad;
    let mut used_w: f32 = 0.0;
    let mut used_h: f32 = 0.0;
    let mut shelf_is_empty = true;

    for index in order {
        let rect = rects[index];
        let w = rect.width();
        let h = rect.height();
        if w + pad * 2.0 > atlas_w + f32::EPSILON || h + pad * 2.0 > atlas_h + f32::EPSILON {
            return Err(DccError::DoesNotFit(format!(
                "UV rect[{index}] size ({w}x{h}) with padding does not fit atlas {}x{}",
                options.atlas_size[0], options.atlas_size[1]
            )));
        }

        let mut x = cursor_x;
        let mut y = shelf_y;
        let mut right = x + w;
        let mut bottom = y + h;

        if !shelf_is_empty && right + pad > atlas_w + f32::EPSILON {
            // Start a new shelf.
            shelf_y = shelf_y + shelf_h + pad;
            cursor_x = pad;
            shelf_h = 0.0;
            x = cursor_x;
            y = shelf_y;
            right = x + w;
            bottom = y + h;
        }

        if right + pad > atlas_w + f32::EPSILON || bottom + pad > atlas_h + f32::EPSILON {
            return Err(DccError::DoesNotFit(format!(
                "UV rect[{index}] does not fit into atlas {}x{}",
                options.atlas_size[0], options.atlas_size[1]
            )));
        }

        placements.push(UvRectPlacement {
            index,
            min: [x, y],
            max: [right, bottom],
        });
        if right > used_w {
            used_w = right;
        }
        if bottom > used_h {
            used_h = bottom;
        }
        cursor_x = right + pad;
        if h > shelf_h {
            shelf_h = h;
        }
        shelf_is_empty = false;
    }

    validate_uv_packing_result(&placements, atlas_w, atlas_h)?;
    Ok(UvPackingReport {
        placements,
        scale: 1.0,
        used_size: [used_w, used_h],
    })
}

fn count_overlapping_uv_face_bounds(mesh: &EditableMesh) -> Result<usize, DccError> {
    let mut bounds: Vec<([f32; 2], [f32; 2])> = Vec::new();
    for (_face_id, face) in mesh.faces() {
        let mut min = [f32::INFINITY; 2];
        let mut max = [f32::NEG_INFINITY; 2];
        let mut any = false;
        for &vid in face.vertices() {
            let vertex = mesh.vertex(vid).ok_or_else(|| {
                DccError::InvalidField(
                    "face references missing vertex during UV validation".to_owned(),
                )
            })?;
            let uv = vertex.uv;
            if !uv[0].is_finite() || !uv[1].is_finite() {
                return Err(DccError::InvalidField(
                    "non-finite UV encountered during overlap check".to_owned(),
                ));
            }
            any = true;
            if uv[0] < min[0] {
                min[0] = uv[0];
            }
            if uv[1] < min[1] {
                min[1] = uv[1];
            }
            if uv[0] > max[0] {
                max[0] = uv[0];
            }
            if uv[1] > max[1] {
                max[1] = uv[1];
            }
        }
        if any {
            bounds.push((min, max));
        }
    }

    let mut overlaps: usize = 0;
    for i in 0..bounds.len() {
        for j in (i + 1)..bounds.len() {
            let a = bounds[i];
            let b = bounds[j];
            let ix = a.1[0].min(b.1[0]) - a.0[0].max(b.0[0]);
            let iy = a.1[1].min(b.1[1]) - a.0[1].max(b.0[1]);
            if ix > f32::EPSILON && iy > f32::EPSILON {
                overlaps = checked_usize_add(overlaps, 1, "overlapping UV bounds count")?;
            }
        }
    }
    Ok(overlaps)
}

/// Validate UVs of a DCC document and return a report.
///
/// Returns an error for invalid `tolerance` (NaN/Inf/negative). Non-finite UVs are
/// reported via counters/flags and also produce `DccError::InvalidField` to make the
/// failure explicit.
pub fn validate_uv_document(
    document: &DccDocument,
    tolerance: f32,
) -> Result<UvValidationReport, DccError> {
    ensure_finite_f32(tolerance, "UV tolerance")?;
    if tolerance < 0.0 {
        return Err(DccError::InvalidParameter(
            "UV tolerance must not be negative".to_owned(),
        ));
    }

    let vertex_count = document.mesh().vertex_count();
    let face_count = document.mesh().face_count();
    let mut non_finite_uv_count: usize = 0;
    let mut out_of_unit_range_count: usize = 0;

    for (_id, vertex) in document.mesh().vertices() {
        let uv = vertex.uv;
        if !uv[0].is_finite() || !uv[1].is_finite() {
            non_finite_uv_count = checked_usize_add(non_finite_uv_count, 1, "non-finite UV count")?;
            continue;
        }
        let min_allowed = -tolerance;
        let max_allowed = 1.0 + tolerance;
        if uv[0] < min_allowed || uv[0] > max_allowed || uv[1] < min_allowed || uv[1] > max_allowed
        {
            out_of_unit_range_count =
                checked_usize_add(out_of_unit_range_count, 1, "out-of-range UV count")?;
        }
    }

    let (degenerate_face_count, overlapping_uv_bounds_count) = if non_finite_uv_count > 0 {
        // Non-finite UVs make geometric checks unreliable; report them via counters.
        (0, 0)
    } else {
        let degenerate =
            count_degenerate_uv_faces(document.mesh(), f64::from(tolerance).max(1.0e-12))?;
        let overlaps = count_overlapping_uv_face_bounds(document.mesh())?;
        (degenerate, overlaps)
    };

    let ok = non_finite_uv_count == 0
        && out_of_unit_range_count == 0
        && degenerate_face_count == 0
        && overlapping_uv_bounds_count == 0;
    Ok(UvValidationReport {
        vertex_count,
        face_count,
        non_finite_uv_count,
        out_of_unit_range_count,
        degenerate_face_count,
        overlapping_uv_bounds_count,
        ok,
    })
}

/// Minimum accepted `radius_scale` for automatic rig weights.
pub const MIN_RIG_RADIUS_SCALE: f32 = 0.000_001;
/// Maximum accepted `radius_scale` for automatic rig weights.
pub const MAX_RIG_RADIUS_SCALE: f32 = 1_000_000.0;
/// Minimum accepted falloff exponent for automatic rig weights.
pub const MIN_RIG_FALLOFF_POWER: f32 = 0.001;
/// Maximum accepted falloff exponent for automatic rig weights.
pub const MAX_RIG_FALLOFF_POWER: f32 = 16.0;
/// Maximum bind mesh vertex count accepted by DCC rig operations.
///
/// This equals [`MAX_EDIT_VERTICES`] and is stricter than the skinning
/// instance limit, so any DCC document accepted by the editor fits.
pub const MAX_RIG_VERTICES: usize = MAX_EDIT_VERTICES;
/// Maximum skeleton joint count accepted by DCC rig operations.
pub const MAX_RIG_JOINTS: usize = MAX_JOINTS;

/// Typed errors returned by DCC rig binding and pose deformation.
#[derive(Debug)]
pub enum DccRigError {
    /// The bind document has no vertices.
    EmptyMesh,
    /// The skeleton has no joints.
    EmptySkeleton,
    /// Pose buffers or the supplied skeleton do not match the skeleton joint count.
    PoseMismatch(String),
    /// A vertex position/normal or skeleton/pose motor is not finite.
    NonFinite(String),
    /// Joint/influence/operation limit exceeded.
    LimitExceeded(String),
    /// Weight generation options are invalid.
    InvalidOptions(String),
    /// Mesh vertex count exceeds the configured vertex limit.
    VertexLimit {
        /// Number of vertices in the mesh.
        count: usize,
        /// Maximum allowed vertex count.
        limit: usize,
    },
    /// Explicit or stored skin weights are invalid at a vertex.
    InvalidWeights {
        /// Zero-based vertex index.
        vertex: usize,
        /// Underlying skinning validation error.
        error: SkinningError,
    },
    /// Weight count does not match mesh vertex count.
    LengthMismatch {
        /// Number of weight entries.
        weights: usize,
        /// Number of mesh vertices.
        vertices: usize,
    },
    /// Rig joint count differs from the supplied skeleton joint count.
    RigMismatch(String),
    /// Bind document geometry differs from the mesh used during binding.
    BindMismatch,
    /// Skeleton validation failed.
    Skeleton(SkeletonError),
    /// Pose palette evaluation or skinning failed.
    Skinning(SkinningError),
    /// DCC document validation failed.
    Document(DccError),
    /// Runtime mesh asset construction failed.
    Asset(AssetError),
}

impl fmt::Display for DccRigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyMesh => f.write_str("rig требует непустой mesh DCC"),
            Self::EmptySkeleton => f.write_str("rig требует непустой скелет"),
            Self::PoseMismatch(msg) => write!(f, "pose не соответствует скелету: {msg}"),
            Self::NonFinite(msg) => write!(f, "неконечное значение в rig: {msg}"),
            Self::LimitExceeded(msg) => write!(f, "превышен лимит rig: {msg}"),
            Self::InvalidOptions(msg) => write!(f, "недопустимые параметры rig: {msg}"),
            Self::VertexLimit { count, limit } => {
                write!(f, "количество вершин rig {count} превышает лимит {limit}")
            }
            Self::InvalidWeights { vertex, error } => {
                write!(f, "недопустимые веса вершины {vertex}: {error}")
            }
            Self::LengthMismatch { weights, vertices } => write!(
                f,
                "несовпадение длин rig: весов {weights}, вершин {vertices}"
            ),
            Self::RigMismatch(msg) => write!(f, "rig не соответствует скелету: {msg}"),
            Self::BindMismatch => {
                f.write_str("bind mesh изменился после привязки rig; требуется перепривязка")
            }
            Self::Skeleton(error) => write!(f, "ошибка скелета rig: {error}"),
            Self::Skinning(error) => write!(f, "ошибка skinning rig: {error}"),
            Self::Document(error) => write!(f, "ошибка документа rig: {error}"),
            Self::Asset(error) => write!(f, "ошибка mesh asset rig: {error}"),
        }
    }
}

impl Error for DccRigError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        if let Self::InvalidWeights { error, .. } = self {
            return Some(error);
        }
        if let Self::Skeleton(error) = self {
            return Some(error);
        }
        if let Self::Skinning(error) = self {
            return Some(error);
        }
        if let Self::Document(error) = self {
            return Some(error);
        }
        if let Self::Asset(error) = self {
            return Some(error);
        }
        None
    }
}

impl From<SkeletonError> for DccRigError {
    fn from(value: SkeletonError) -> Self {
        Self::Skeleton(value)
    }
}

impl From<SkinningError> for DccRigError {
    fn from(value: SkinningError) -> Self {
        Self::Skinning(value)
    }
}

/// Options controlling automatic distance-based skin weight generation.
///
/// For each vertex and skeleton joint, the distance `d` to the joint's bind
/// segment (`joint origin -> parent origin`, or the joint origin for the root)
/// produces the raw kernel `1 / (1 + (d / radius_scale) ^ falloff_power)`.
/// Raw kernels are sorted by descending value with ties broken by ascending
/// joint index, truncated to `max_influences`, normalised to sum `1`, filtered
/// by `min_weight`, and normalised again. If `min_weight` would remove every
/// influence, the single strongest influence is kept with weight `1`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AutoWeightOptions {
    /// Maximum active influences per vertex (`1..=8`).
    pub max_influences: usize,
    /// Characteristic falloff radius scaling (`> 0`).
    pub radius_scale: f32,
    /// Falloff exponent (`> 0`).
    pub falloff_power: f32,
    /// Minimum normalized weight kept per vertex (`0.0..1.0`).
    pub min_weight: f32,
    /// Maximum bind mesh vertex count accepted (`1..=MAX_RIG_VERTICES`).
    pub max_vertices: usize,
    /// Maximum skeleton joint count accepted (`1..=MAX_RIG_JOINTS`).
    pub max_joints: usize,
}

impl Default for AutoWeightOptions {
    fn default() -> Self {
        Self {
            max_influences: MAX_INFLUENCES,
            radius_scale: 1.0,
            falloff_power: 2.0,
            min_weight: 0.0,
            max_vertices: MAX_RIG_VERTICES,
            max_joints: MAX_RIG_JOINTS,
        }
    }
}

impl AutoWeightOptions {
    /// Validate all options and limits.
    pub fn validate(&self) -> Result<(), DccRigError> {
        if self.max_influences == 0 || self.max_influences > MAX_INFLUENCES {
            return Err(DccRigError::InvalidOptions(format!(
                "max_influences должен быть в 1..={MAX_INFLUENCES}, получено {}",
                self.max_influences
            )));
        }
        if !self.radius_scale.is_finite()
            || self.radius_scale < MIN_RIG_RADIUS_SCALE
            || self.radius_scale > MAX_RIG_RADIUS_SCALE
        {
            return Err(DccRigError::InvalidOptions(format!(
                "radius_scale должен быть конечным в [{MIN_RIG_RADIUS_SCALE}, {MAX_RIG_RADIUS_SCALE}], получено {}",
                self.radius_scale
            )));
        }
        if !self.falloff_power.is_finite()
            || self.falloff_power < MIN_RIG_FALLOFF_POWER
            || self.falloff_power > MAX_RIG_FALLOFF_POWER
        {
            return Err(DccRigError::InvalidOptions(format!(
                "falloff_power должен быть конечным в [{MIN_RIG_FALLOFF_POWER}, {MAX_RIG_FALLOFF_POWER}], получено {}",
                self.falloff_power
            )));
        }
        if !self.min_weight.is_finite() || self.min_weight < 0.0 || self.min_weight >= 1.0 {
            return Err(DccRigError::InvalidOptions(format!(
                "min_weight должен быть конечным в [0.0, 1.0), получено {}",
                self.min_weight
            )));
        }
        if self.max_vertices == 0 || self.max_vertices > MAX_RIG_VERTICES {
            return Err(DccRigError::InvalidOptions(format!(
                "max_vertices должен быть в 1..={MAX_RIG_VERTICES}, получено {}",
                self.max_vertices
            )));
        }
        if self.max_joints == 0 || self.max_joints > MAX_RIG_JOINTS {
            return Err(DccRigError::InvalidOptions(format!(
                "max_joints должен быть в 1..={MAX_RIG_JOINTS}, получено {}",
                self.max_joints
            )));
        }
        Ok(())
    }
}

/// Bind pose weights for a DCC mesh and skeleton (bind-space, vertex-ordered).
///
/// Weights are stored in ascending `VertexId` order matching
/// [`EditableMesh::vertices`]. The rig is immutable; construct it with
/// [`Self::auto_bind`] or [`Self::from_explicit`]. A deterministic fingerprint of
/// the bind mesh geometry/topology is stored so deformation rejects stale binds.
#[derive(Clone, Debug, PartialEq)]
pub struct DccRig {
    joint_count: usize,
    weights: Vec<SkinWeights>,
    bind_mesh_fingerprint: u64,
}

impl DccRig {
    /// Build a rig with deterministic distance-based automatic weights.
    ///
    /// Validation happens before any weights are produced, so errors never
    /// return a partial rig. Bone segments use the skeleton's rest bind
    /// transforms (`bind_world`). Distances/kernels are computed in `f64`,
    /// ties are broken by ascending joint index, and repeated calls with the
    /// same inputs are bit-identical.
    pub fn auto_bind(
        doc: &DccDocument,
        skeleton: &SkeletonAsset,
        pose: &Pose,
        options: AutoWeightOptions,
    ) -> Result<Self, DccRigError> {
        options.validate()?;
        validate_rig_skeleton_pose(skeleton, pose, options.max_joints)?;
        let vertex_count = doc.mesh().vertex_count();
        if vertex_count == 0 {
            return Err(DccRigError::EmptyMesh);
        }
        if vertex_count > options.max_vertices {
            return Err(DccRigError::VertexLimit {
                count: vertex_count,
                limit: options.max_vertices,
            });
        }
        let (positions, _normals) = collect_mesh_geometry(doc.mesh())?;
        doc.mesh()
            .validate_invariants()
            .map_err(|error| DccRigError::Document(DccError::Mesh(error)))?;

        let segments = bone_segments(skeleton)?;
        let joint_count = skeleton.len();
        let mut weights = Vec::with_capacity(vertex_count);
        for (vertex_index, position) in positions.iter().enumerate() {
            let entry = auto_weight_vertex(*position, &segments, options, vertex_index)?;
            weights.push(entry);
        }
        let bind_mesh_fingerprint = rig_mesh_fingerprint(doc.mesh());
        Ok(Self {
            joint_count,
            weights,
            bind_mesh_fingerprint,
        })
    }

    /// Build a rig from explicit per-vertex weights.
    ///
    /// `weights.len()` must equal the document vertex count and every entry
    /// must satisfy [`SkinWeights::validate`] for the skeleton joint count.
    /// Errors never produce a partial rig.
    pub fn from_explicit(
        doc: &DccDocument,
        skeleton: &SkeletonAsset,
        pose: &Pose,
        weights: Vec<SkinWeights>,
    ) -> Result<Self, DccRigError> {
        validate_rig_skeleton_pose(skeleton, pose, MAX_RIG_JOINTS)?;
        let vertex_count = doc.mesh().vertex_count();
        if vertex_count == 0 {
            return Err(DccRigError::EmptyMesh);
        }
        if vertex_count > MAX_RIG_VERTICES {
            return Err(DccRigError::VertexLimit {
                count: vertex_count,
                limit: MAX_RIG_VERTICES,
            });
        }
        if weights.len() != vertex_count {
            return Err(DccRigError::LengthMismatch {
                weights: weights.len(),
                vertices: vertex_count,
            });
        }
        let _geometry = collect_mesh_geometry(doc.mesh())?;
        doc.mesh()
            .validate_invariants()
            .map_err(|error| DccRigError::Document(DccError::Mesh(error)))?;
        let joint_count = skeleton.len();
        for (vertex, entry) in weights.iter().enumerate() {
            entry
                .validate(joint_count)
                .map_err(|error| DccRigError::InvalidWeights { vertex, error })?;
        }
        let bind_mesh_fingerprint = rig_mesh_fingerprint(doc.mesh());
        Ok(Self {
            joint_count,
            weights,
            bind_mesh_fingerprint,
        })
    }

    /// Per-vertex weights in ascending `VertexId` order.
    #[must_use]
    pub fn weights(&self) -> &[SkinWeights] {
        &self.weights
    }

    /// Number of vertices covered by the rig.
    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.weights.len()
    }

    /// Number of skeleton joints the weights were validated against.
    #[must_use]
    pub fn joint_count(&self) -> usize {
        self.joint_count
    }

    /// Deterministic fingerprint of the bind mesh geometry/topology.
    #[must_use]
    pub fn bind_mesh_fingerprint(&self) -> u64 {
        self.bind_mesh_fingerprint
    }

    /// Deform bind positions with `pose` and return them in vertex order.
    ///
    /// Uses `skinning::SkinInstance` with a palette evaluated from `pose`
    /// (`world[j] * inv_bind[j]`). `mode` selects LBS or dual-quaternion
    /// skinning. Output is finite and bit-deterministic; stale binds, mismatched
    /// poses, and invalid inputs return typed errors without partial results.
    pub fn deform_positions(
        &self,
        doc: &DccDocument,
        skeleton: &SkeletonAsset,
        pose: &Pose,
        mode: SkinningMode,
    ) -> Result<Vec<[f32; 3]>, DccRigError> {
        let output = self.skin_rig(doc, skeleton, pose, mode)?;
        Ok(output.positions)
    }

    /// Deform a runtime [`MeshAsset`] built from `doc` with `pose`.
    ///
    /// Vertex order, UVs, and triangulated indices match [`DccDocument::to_mesh_asset`].
    /// Normals are transformed when the bind document carries complete per-vertex
    /// normals; otherwise the output mesh has no normals.
    pub fn deform_mesh(
        &self,
        doc: &DccDocument,
        skeleton: &SkeletonAsset,
        pose: &Pose,
        mode: SkinningMode,
    ) -> Result<MeshAsset, DccRigError> {
        let output = self.skin_rig(doc, skeleton, pose, mode)?;
        let bind_asset = doc.to_mesh_asset().map_err(DccRigError::Document)?;
        let mut vertices = bind_asset.vertices.clone();
        if vertices.len() != output.positions.len() {
            return Err(DccRigError::LengthMismatch {
                weights: output.positions.len(),
                vertices: vertices.len(),
            });
        }
        for (vertex, position) in vertices.iter_mut().zip(output.positions.iter()) {
            vertex.position = *position;
        }
        let mut mesh =
            MeshAsset::new(vertices, bind_asset.indices.clone()).map_err(DccRigError::Asset)?;
        if bind_asset.has_normals() {
            let normals = output.normals.ok_or_else(|| {
                DccRigError::NonFinite("отсутствуют деформированные нормали".to_owned())
            })?;
            mesh = mesh.with_normals(normals).map_err(DccRigError::Asset)?;
        }
        Ok(mesh)
    }

    /// Build a deformed preview mesh without mutating the bind document.
    ///
    /// Stable vertex/face IDs, topology, UVs, and material slots are preserved;
    /// only positions and (when the bind mesh has complete normals) normals are
    /// replaced with deformed values.
    pub fn deform_document_preview(
        &self,
        doc: &DccDocument,
        skeleton: &SkeletonAsset,
        pose: &Pose,
        mode: SkinningMode,
    ) -> Result<EditableMesh, DccRigError> {
        let output = self.skin_rig(doc, skeleton, pose, mode)?;
        let mut mesh = doc.mesh().clone();
        let ids: Vec<VertexId> = mesh.vertices().map(|(id, _)| id).collect();
        if ids.len() != output.positions.len() {
            return Err(DccRigError::LengthMismatch {
                weights: output.positions.len(),
                vertices: ids.len(),
            });
        }
        for (index, id) in ids.iter().enumerate() {
            let position = output
                .positions
                .get(index)
                .copied()
                .ok_or(DccRigError::EmptyMesh)?;
            let normal = match output.normals.as_ref() {
                Some(normals) => normals.get(index).copied(),
                None => None,
            };
            let vertex = mesh.vertex_mut(*id).ok_or_else(|| {
                DccRigError::Document(DccError::InvalidField(format!(
                    "вершина {} отсутствует при сборке preview",
                    id.get()
                )))
            })?;
            vertex.position = position;
            if let Some(normal) = normal {
                if vertex.normal.is_some() {
                    vertex.normal = Some(normal);
                }
            }
        }
        mesh.validate_invariants()
            .map_err(|error| DccRigError::Document(DccError::Mesh(error)))?;
        Ok(mesh)
    }

    fn skin_rig(
        &self,
        doc: &DccDocument,
        skeleton: &SkeletonAsset,
        pose: &Pose,
        mode: SkinningMode,
    ) -> Result<SkinnedRigOutput, DccRigError> {
        validate_rig_skeleton_pose(skeleton, pose, MAX_RIG_JOINTS)?;
        if skeleton.len() != self.joint_count {
            return Err(DccRigError::RigMismatch(format!(
                "rig привязан к {} суставам, передан скелет из {}",
                self.joint_count,
                skeleton.len()
            )));
        }
        let vertex_count = doc.mesh().vertex_count();
        if vertex_count == 0 {
            return Err(DccRigError::EmptyMesh);
        }
        if vertex_count > MAX_RIG_VERTICES {
            return Err(DccRigError::VertexLimit {
                count: vertex_count,
                limit: MAX_RIG_VERTICES,
            });
        }
        if self.weights.len() != vertex_count {
            return Err(DccRigError::LengthMismatch {
                weights: self.weights.len(),
                vertices: vertex_count,
            });
        }
        let (positions, normals) = collect_mesh_geometry(doc.mesh())?;
        doc.mesh()
            .validate_invariants()
            .map_err(|error| DccRigError::Document(DccError::Mesh(error)))?;
        if rig_mesh_fingerprint(doc.mesh()) != self.bind_mesh_fingerprint {
            return Err(DccRigError::BindMismatch);
        }

        let mut instance =
            SkinInstance::try_new(skeleton, vertex_count).map_err(DccRigError::Skinning)?;
        instance
            .update_palette(skeleton, pose)
            .map_err(DccRigError::Skinning)?;
        instance
            .skin_morphed(&positions, normals.as_deref(), None, &self.weights, mode)
            .map_err(DccRigError::Skinning)?;

        let output_positions = instance.positions().to_vec();
        if output_positions.len() != vertex_count {
            return Err(DccRigError::LengthMismatch {
                weights: output_positions.len(),
                vertices: vertex_count,
            });
        }
        for (index, position) in output_positions.iter().enumerate() {
            if !position.iter().all(|value| value.is_finite()) {
                return Err(DccRigError::NonFinite(format!(
                    "деформированная позиция вершины {index} не конечна"
                )));
            }
        }
        let output_normals = match normals.as_ref() {
            Some(_) => {
                let skinned = instance.normals();
                if skinned.len() != vertex_count {
                    return Err(DccRigError::LengthMismatch {
                        weights: skinned.len(),
                        vertices: vertex_count,
                    });
                }
                for (index, normal) in skinned.iter().enumerate() {
                    if !normal.iter().all(|value| value.is_finite()) {
                        return Err(DccRigError::NonFinite(format!(
                            "деформированная нормаль вершины {index} не конечна"
                        )));
                    }
                }
                Some(skinned.to_vec())
            }
            None => None,
        };
        Ok(SkinnedRigOutput {
            positions: output_positions,
            normals: output_normals,
        })
    }
}

struct SkinnedRigOutput {
    positions: Vec<[f32; 3]>,
    normals: Option<Vec<[f32; 3]>>,
}

fn validate_rig_skeleton_pose(
    skeleton: &SkeletonAsset,
    pose: &Pose,
    max_joints: usize,
) -> Result<(), DccRigError> {
    if skeleton.is_empty() {
        return Err(DccRigError::EmptySkeleton);
    }
    if skeleton.len() > MAX_RIG_JOINTS || skeleton.len() > max_joints {
        return Err(DccRigError::LimitExceeded(format!(
            "количество суставов {} превышает лимит {}",
            skeleton.len(),
            max_joints.min(MAX_RIG_JOINTS)
        )));
    }
    skeleton.validate()?;
    let joint_count = skeleton.len();
    if pose.local().len() != joint_count || pose.world().len() != joint_count {
        return Err(DccRigError::PoseMismatch(format!(
            "ожидалось {joint_count} суставов, local={}, world={}",
            pose.local().len(),
            pose.world().len()
        )));
    }
    for (index, motor) in pose.local().iter().enumerate() {
        if !motor_is_finite(motor) {
            return Err(DccRigError::NonFinite(format!(
                "local-мотор сустава {index} не конечен"
            )));
        }
    }
    for (index, motor) in pose.world().iter().enumerate() {
        if !motor_is_finite(motor) {
            return Err(DccRigError::NonFinite(format!(
                "world-мотор сустава {index} не конечен"
            )));
        }
    }
    Ok(())
}

fn motor_is_finite(motor: &Motor) -> bool {
    motor.multivector().is_finite()
}

type RigMeshGeometry = (Vec<[f32; 3]>, Option<Vec<[f32; 3]>>);
type RigBoneSegment = ([f64; 3], [f64; 3]);

fn collect_mesh_geometry(mesh: &EditableMesh) -> Result<RigMeshGeometry, DccRigError> {
    let vertex_count = mesh.vertex_count();
    let mut positions = Vec::with_capacity(vertex_count);
    let mut normals = Vec::with_capacity(vertex_count);
    let mut has_normal = false;
    let mut missing_normal = false;
    for (id, vertex) in mesh.vertices() {
        if !vertex.position.iter().all(|value| value.is_finite()) {
            return Err(DccRigError::NonFinite(format!(
                "позиция вершины {} не конечна",
                id.get()
            )));
        }
        match vertex.normal {
            Some(normal) => {
                if !normal.iter().all(|value| value.is_finite()) {
                    return Err(DccRigError::NonFinite(format!(
                        "нормаль вершины {} не конечна",
                        id.get()
                    )));
                }
                has_normal = true;
                normals.push(normal);
            }
            None => missing_normal = true,
        }
        positions.push(vertex.position);
    }
    let complete_normals = if has_normal && !missing_normal {
        Some(normals)
    } else {
        None
    };
    Ok((positions, complete_normals))
}

fn bone_segments(skeleton: &SkeletonAsset) -> Result<Vec<RigBoneSegment>, DccRigError> {
    let mut origins: Vec<[f64; 3]> = Vec::with_capacity(skeleton.len());
    for joint in skeleton.joints() {
        let origin = joint
            .bind_world
            .apply_point([0.0, 0.0, 0.0])
            .map_err(|error| DccRigError::Skeleton(SkeletonError::Ga(error)))?;
        origins.push([
            f64::from(origin[0]),
            f64::from(origin[1]),
            f64::from(origin[2]),
        ]);
    }
    let mut segments = Vec::with_capacity(skeleton.len());
    for (index, joint) in skeleton.joints().iter().enumerate() {
        let start = origins.get(index).copied().ok_or(DccRigError::Skeleton(
            SkeletonError::InvalidParent {
                joint: index,
                parent: 0,
            },
        ))?;
        let end = match joint.parent {
            Some(parent) => origins
                .get(parent as usize)
                .copied()
                .ok_or(DccRigError::Skeleton(SkeletonError::InvalidParent {
                    joint: index,
                    parent,
                }))?,
            None => start,
        };
        segments.push((start, end));
    }
    Ok(segments)
}

fn point_segment_distance_bounds(point: [f64; 3], start: [f64; 3], end: [f64; 3]) -> f64 {
    let ab = [end[0] - start[0], end[1] - start[1], end[2] - start[2]];
    let ap = [
        point[0] - start[0],
        point[1] - start[1],
        point[2] - start[2],
    ];
    let denom = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    let t = if denom <= f64::EPSILON {
        0.0
    } else {
        let raw = (ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / denom;
        raw.clamp(0.0, 1.0)
    };
    let closest = [
        start[0] + ab[0] * t,
        start[1] + ab[1] * t,
        start[2] + ab[2] * t,
    ];
    let dx = point[0] - closest[0];
    let dy = point[1] - closest[1];
    let dz = point[2] - closest[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn auto_weight_vertex(
    position: [f32; 3],
    segments: &[RigBoneSegment],
    options: AutoWeightOptions,
    vertex_index: usize,
) -> Result<SkinWeights, DccRigError> {
    let point = [
        f64::from(position[0]),
        f64::from(position[1]),
        f64::from(position[2]),
    ];
    let radius = f64::from(options.radius_scale);
    let power = f64::from(options.falloff_power);
    let min_weight = f64::from(options.min_weight);

    let mut scored: Vec<(u16, f64)> = Vec::with_capacity(segments.len());
    let mut nearest_joint = 0usize;
    let mut nearest_distance = f64::INFINITY;
    for (joint_index, &(start, end)) in segments.iter().enumerate() {
        let distance = point_segment_distance_bounds(point, start, end);
        if !distance.is_finite() {
            return Err(DccRigError::NonFinite(format!(
                "расстояние до сустава {joint_index} не конечно (вершина {vertex_index})"
            )));
        }
        if distance < nearest_distance {
            nearest_distance = distance;
            nearest_joint = joint_index;
        }
        let scaled = distance / radius;
        let denom = scaled.powf(power) + 1.0;
        let kernel = if denom.is_infinite() {
            0.0
        } else if denom.is_finite() && denom > 0.0 {
            1.0 / denom
        } else {
            return Err(DccRigError::NonFinite(format!(
                "вес сустава {joint_index} не конечен (вершина {vertex_index})"
            )));
        };
        if kernel.is_finite() && kernel > 0.0 {
            let joint = u16::try_from(joint_index).map_err(|_| {
                DccRigError::LimitExceeded("индекс сустава не помещается в u16".to_owned())
            })?;
            scored.push((joint, kernel));
        }
    }
    scored.sort_by(|lhs, rhs| rhs.1.total_cmp(&lhs.1).then_with(|| lhs.0.cmp(&rhs.0)));
    scored.truncate(options.max_influences);
    if scored.is_empty() {
        let joint = u16::try_from(nearest_joint).map_err(|_| {
            DccRigError::LimitExceeded("индекс сустава не помещается в u16".to_owned())
        })?;
        scored.push((joint, 1.0));
    }
    let total: f64 = scored.iter().map(|(_, weight)| *weight).sum();
    if !total.is_finite() || total <= 0.0 {
        return Err(DccRigError::NonFinite(format!(
            "суммарный вес вершины {vertex_index} не конечен"
        )));
    }
    let mut kept: Vec<(u16, f32)> = Vec::with_capacity(scored.len());
    for (joint, weight) in &scored {
        let normalized = *weight / total;
        if normalized >= min_weight {
            kept.push((*joint, normalized as f32));
        }
    }
    if kept.is_empty() {
        let (joint, _) = scored.first().copied().ok_or(DccRigError::EmptySkeleton)?;
        kept.push((joint, 1.0));
    }
    SkinWeights::canonicalize(&kept).map_err(|error| DccRigError::InvalidWeights {
        vertex: vertex_index,
        error,
    })
}

fn fnv1a_mix_bytes(hash: &mut u64, bytes: &[u8]) {
    for &byte in bytes {
        *hash ^= u64::from(byte);
        *hash = hash.wrapping_mul(0x0000_0100_0000_01b3_u64);
    }
}

fn rig_mesh_fingerprint(mesh: &EditableMesh) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    fnv1a_mix_bytes(&mut hash, &(mesh.vertex_count() as u64).to_le_bytes());
    for (id, vertex) in mesh.vertices() {
        fnv1a_mix_bytes(&mut hash, &id.get().to_le_bytes());
        for component in vertex.position {
            fnv1a_mix_bytes(&mut hash, &component.to_bits().to_le_bytes());
        }
    }
    fnv1a_mix_bytes(&mut hash, &(mesh.face_count() as u64).to_le_bytes());
    for (face_id, face) in mesh.faces() {
        fnv1a_mix_bytes(&mut hash, &face_id.get().to_le_bytes());
        for vertex_id in face.vertices() {
            fnv1a_mix_bytes(&mut hash, &vertex_id.get().to_le_bytes());
        }
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh_edit::{MeshEditCommand, VertexId};

    fn assert_mesh_valid(mesh: &EditableMesh) {
        mesh.validate_invariants().expect("invariants");
        let report = mesh.validate_topology();
        assert!(
            report.non_manifold_edges.is_empty(),
            "non-manifold: {:?}",
            report.non_manifold_edges
        );
        assert!(
            report.zero_area_faces.is_empty(),
            "zero area: {:?}",
            report.zero_area_faces
        );
        assert!(
            report.duplicate_faces.is_empty(),
            "duplicates: {:?}",
            report.duplicate_faces
        );
        assert!(
            report.inconsistent_winding_edges.is_empty(),
            "winding: {:?}",
            report.inconsistent_winding_edges
        );
        assert!(
            report.faces_with_invalid_material.is_empty(),
            "bad material: {:?}",
            report.faces_with_invalid_material
        );
        assert!(
            report.vertices_without_normals.is_empty(),
            "missing normals: {:?}",
            report.vertices_without_normals
        );
        assert!(
            report.isolated_vertices.is_empty(),
            "isolated: {:?}",
            report.isolated_vertices
        );
    }

    fn face_vertex_count(mesh: &EditableMesh) -> Vec<usize> {
        mesh.faces().map(|(_, f)| f.vertices().len()).collect()
    }

    #[test]
    fn primitive_box_builds_deterministic_valid_mesh() {
        let p = DccPrimitive::Box {
            size: [2.0, 3.0, 4.0],
        };
        let a = build_primitive(&p).expect("box a");
        let b = build_primitive(&p).expect("box b");
        assert_mesh_valid(&a);
        assert_mesh_valid(&b);
        assert_eq!(a.vertex_count(), 24);
        assert_eq!(a.face_count(), 6);
        assert_eq!(face_vertex_count(&a), vec![4, 4, 4, 4, 4, 4]);
        // deterministic IDs/content
        let da = DccDocument::new("d1", "box").unwrap();
        let mut da = da;
        da.set_primitive(&p).unwrap();
        let db = {
            let mut d = DccDocument::new("d1", "box").unwrap();
            d.set_primitive(&p).unwrap();
            d
        };
        assert_eq!(da.to_ogon_string().unwrap(), db.to_ogon_string().unwrap());
        // normals and UVs present
        for (_id, v) in a.vertices() {
            let n = v.normal.expect("normal");
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-4, "normal len {len}");
            assert!(v.uv[0].is_finite() && v.uv[1].is_finite());
        }
        // bounds
        let mut doc = DccDocument::new("d", "n").unwrap();
        doc.set_primitive(&p).unwrap();
        let stats = doc.stats().unwrap();
        assert_eq!(stats.bounds_min, Some([-1.0, -1.5, -2.0]));
        assert_eq!(stats.bounds_max, Some([1.0, 1.5, 2.0]));
        assert_eq!(stats.vertex_count, 24);
        assert_eq!(stats.face_count, 6);
        assert_eq!(stats.edge_count, 24);
    }

    #[test]
    fn primitive_plane_builds_grid() {
        let p = DccPrimitive::Plane {
            size: [4.0, 2.0],
            subdivisions_x: 2,
            subdivisions_y: 3,
        };
        let mesh = build_primitive(&p).expect("plane");
        assert_mesh_valid(&mesh);
        assert_eq!(mesh.vertex_count(), (2 + 1) * (3 + 1));
        assert_eq!(mesh.face_count(), 2 * 3);
        for (_id, v) in mesh.vertices() {
            assert_eq!(v.position[1], 0.0);
            assert_eq!(v.normal, Some([0.0, 1.0, 0.0]));
            assert!(v.uv[0] >= 0.0 && v.uv[0] <= 1.0);
            assert!(v.uv[1] >= 0.0 && v.uv[1] <= 1.0);
        }
    }

    #[test]
    fn primitive_cylinder_builds_with_caps() {
        let p = DccPrimitive::Cylinder {
            radius: 1.0,
            height: 2.0,
            segments: 8,
            caps: true,
        };
        let mesh = build_primitive(&p).expect("cyl");
        assert_mesh_valid(&mesh);
        // side: 8*2 verts, 8 quads; top cap: 1+8 verts 8 tris; bottom: 1+8 verts 8 tris
        assert_eq!(mesh.vertex_count(), 16 + 9 + 9);
        assert_eq!(mesh.face_count(), 8 + 8 + 8);
        assert!(mesh
            .faces()
            .all(|(_, f)| f.vertices().len() == 3 || f.vertices().len() == 4));
    }

    #[test]
    fn primitive_cylinder_without_caps() {
        let p = DccPrimitive::Cylinder {
            radius: 0.5,
            height: 1.0,
            segments: 6,
            caps: false,
        };
        let mesh = build_primitive(&p).expect("cyl");
        assert_mesh_valid(&mesh);
        assert_eq!(mesh.vertex_count(), 12);
        assert_eq!(mesh.face_count(), 6);
        // open tube has boundary edges
        let report = mesh.validate_topology();
        assert!(!report.boundary_edges.is_empty());
    }

    #[test]
    fn primitive_uv_sphere_builds_closed_mesh() {
        let p = DccPrimitive::UvSphere {
            radius: 2.0,
            segments: 8,
            rings: 4,
        };
        let mesh = build_primitive(&p).expect("sphere");
        assert_mesh_valid(&mesh);
        // top+bottom + (rings-1)*segments
        assert_eq!(mesh.vertex_count(), 2 + (4 - 1) * 8);
        assert_eq!(mesh.face_count(), 8 + 8 + (4 - 2) * 8);
        let report = mesh.validate_topology();
        assert!(report.boundary_edges.is_empty(), "sphere should be closed");
        for (_id, v) in mesh.vertices() {
            let n = v.normal.expect("normal");
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-3);
        }
    }

    #[test]
    fn primitive_torus_builds_closed_mesh() {
        let p = DccPrimitive::Torus {
            major_radius: 2.0,
            minor_radius: 0.5,
            major_segments: 10,
            minor_segments: 6,
        };
        let mesh = build_primitive(&p).expect("torus");
        assert_mesh_valid(&mesh);
        assert_eq!(mesh.vertex_count(), 10 * 6);
        assert_eq!(mesh.face_count(), 10 * 6);
        let report = mesh.validate_topology();
        assert!(report.boundary_edges.is_empty(), "torus should be closed");
    }

    #[test]
    fn primitive_invalid_params_rejected() {
        let bad = [
            DccPrimitive::Box {
                size: [1.0, f32::NAN, 1.0],
            },
            DccPrimitive::Box {
                size: [0.0, 1.0, 1.0],
            },
            DccPrimitive::Box {
                size: [1.0, -1.0, 1.0],
            },
            DccPrimitive::Plane {
                size: [1.0, 1.0],
                subdivisions_x: 0,
                subdivisions_y: 1,
            },
            DccPrimitive::Cylinder {
                radius: 1.0,
                height: 1.0,
                segments: 2,
                caps: true,
            },
            DccPrimitive::Cylinder {
                radius: f32::INFINITY,
                height: 1.0,
                segments: 8,
                caps: true,
            },
            DccPrimitive::UvSphere {
                radius: 1.0,
                segments: 3,
                rings: 1,
            },
            DccPrimitive::Torus {
                major_radius: 1.0,
                minor_radius: 1.0,
                major_segments: 8,
                minor_segments: 8,
            },
            DccPrimitive::Torus {
                major_radius: 1.0,
                minor_radius: 2.0,
                major_segments: 8,
                minor_segments: 8,
            },
        ];
        for p in bad {
            let err = build_primitive(&p).expect_err("must fail");
            let msg = err.to_string();
            assert!(!msg.is_empty());
        }
    }

    #[test]
    fn primitive_limits_rejected() {
        let p = DccPrimitive::Plane {
            size: [1.0, 1.0],
            subdivisions_x: MAX_DCC_PRIMITIVE_SEGMENTS + 1,
            subdivisions_y: 1,
        };
        let err = build_primitive(&p).expect_err("limit");
        assert!(matches!(
            err,
            DccError::InvalidParameter(_) | DccError::LimitExceeded(_)
        ));

        let p2 = DccPrimitive::UvSphere {
            radius: 1.0,
            segments: 2000,
            rings: 2000,
        };
        let err = build_primitive(&p2).expect_err("limit");
        assert!(matches!(
            err,
            DccError::LimitExceeded(_) | DccError::InvalidParameter(_)
        ));
    }

    fn assert_extrude_undo_redo() {
        let mut doc = DccDocument::new("doc1", "Тест").unwrap();
        doc.set_primitive(&DccPrimitive::Box {
            size: [1.0, 1.0, 1.0],
        })
        .unwrap();
        let before = doc.stats().unwrap();

        let face0 = doc.mesh().faces().next().unwrap().0;
        doc.apply_command(MeshEditCommand::ExtrudeFaces {
            face_ids: vec![face0],
            distance: 0.2,
            direction: None,
        })
        .unwrap();
        assert!(doc.stats().unwrap().face_count > before.face_count);
        doc.undo().unwrap();
        let after_undo = doc.stats().unwrap();
        assert_eq!(after_undo.face_count, before.face_count);
        doc.redo().unwrap();
        assert!(doc.stats().unwrap().face_count > before.face_count);
    }

    fn assert_inset_undo_redo() {
        let mut doc2 = DccDocument::new("doc2", "Inset").unwrap();
        doc2.set_primitive(&DccPrimitive::Box {
            size: [1.0, 1.0, 1.0],
        })
        .unwrap();
        let face = doc2.mesh().faces().next().unwrap().0;
        doc2.apply_command(MeshEditCommand::InsetFaces {
            face_ids: vec![face],
            thickness: 0.2,
            depth: 0.0,
        })
        .unwrap();
        doc2.mesh().validate_invariants().unwrap();
        doc2.undo().unwrap();
        doc2.mesh().validate_invariants().unwrap();
    }

    fn assert_bevel_undo_redo() {
        let mut doc3 = DccDocument::new("doc3", "Bevel").unwrap();
        doc3.set_primitive(&DccPrimitive::Plane {
            size: [2.0, 1.0],
            subdivisions_x: 2,
            subdivisions_y: 1,
        })
        .unwrap();
        let f0 = doc3.stats().unwrap().face_count;
        let mut beveled = false;
        let edge_ids: Vec<_> = doc3.mesh().edges().map(|(id, _)| id).collect();
        for edge in edge_ids {
            let mut probe = doc3.clone();
            let res = probe.apply_command(MeshEditCommand::BevelEdges {
                edge_ids: vec![edge],
                width: 0.1,
            });
            if res.is_ok() {
                assert!(probe.stats().unwrap().face_count >= f0);
                probe.undo().unwrap();
                assert_eq!(probe.stats().unwrap().face_count, f0);
                beveled = true;
                break;
            }
        }
        assert!(beveled, "expected at least one bevelable edge");
    }

    fn assert_loop_cut_weld_flip_transactional() {
        let mut doc4 = DccDocument::new("doc4", "LoopCut").unwrap();
        doc4.set_primitive(&DccPrimitive::Box {
            size: [1.0, 1.0, 1.0],
        })
        .unwrap();
        let edge = doc4.mesh().edges().next().unwrap().0;
        let res = doc4.apply_command(MeshEditCommand::LoopCut {
            edge_id: edge,
            t: 0.5,
        });
        // loop cut may fail depending on topology selection; assert no panic and transactional behavior
        if res.is_ok() {
            doc4.mesh().validate_invariants().unwrap();
            doc4.undo().unwrap();
            doc4.mesh().validate_invariants().unwrap();
        } else {
            // error must not mutate
            doc4.mesh().validate_invariants().unwrap();
            assert_eq!(doc4.stats().unwrap().face_count, 6);
        }

        let mut doc5 = DccDocument::new("doc5", "Weld").unwrap();
        doc5.set_primitive(&DccPrimitive::Plane {
            size: [1.0, 1.0],
            subdivisions_x: 1,
            subdivisions_y: 1,
        })
        .unwrap();
        let ids: Vec<VertexId> = doc5.mesh().vertices().map(|(id, _)| id).take(2).collect();
        // welding two vertices of same quad is a real topology change but may be rejected; use safe case by welding a vertex to itself? no, duplicate.
        // Use merge by distance via command as alternative weld-like path
        let vcount = doc5.stats().unwrap().vertex_count;
        let res = doc5.apply_command(MeshEditCommand::WeldVertices {
            vertex_ids: ids.clone(),
            target_position: None,
        });
        if res.is_ok() {
            assert!(doc5.stats().unwrap().vertex_count < vcount);
            doc5.undo().unwrap();
            assert_eq!(doc5.stats().unwrap().vertex_count, vcount);
        } else {
            assert_eq!(doc5.stats().unwrap().vertex_count, vcount);
        }

        let mut doc6 = DccDocument::new("doc6", "Flip").unwrap();
        doc6.set_primitive(&DccPrimitive::Box {
            size: [1.0, 1.0, 1.0],
        })
        .unwrap();
        let faces: Vec<FaceId> = doc6.mesh().faces().map(|(id, _)| id).collect();
        doc6.apply_command(MeshEditCommand::FlipFaces { face_ids: faces })
            .unwrap();
        doc6.mesh().validate_invariants().unwrap();
        doc6.undo().unwrap();
        doc6.mesh().validate_invariants().unwrap();
    }

    #[test]
    fn document_apply_extrude_inset_bevel_loop_cut_weld_flip_and_undo_redo() {
        assert_extrude_undo_redo();
        assert_inset_undo_redo();
        assert_bevel_undo_redo();
        assert_loop_cut_weld_flip_transactional();
    }

    #[test]
    fn loop_cut_on_quad_strip_works_transactionally() {
        let mut doc = DccDocument::new("d", "strip").unwrap();
        doc.set_primitive(&DccPrimitive::Plane {
            size: [3.0, 1.0],
            subdivisions_x: 3,
            subdivisions_y: 1,
        })
        .unwrap();
        // pick an interior edge (not boundary) - find one with 2 adjacent faces
        let edge = doc.mesh().edges().next().unwrap().0;
        let before = doc.stats().unwrap();
        let res = doc.apply_command(MeshEditCommand::LoopCut {
            edge_id: edge,
            t: 0.25,
        });
        if let Ok(()) = res {
            doc.mesh().validate_invariants().unwrap();
            let after = doc.stats().unwrap();
            assert!(after.face_count >= before.face_count);
            assert!(after.vertex_count >= before.vertex_count);
            doc.undo().unwrap();
            assert_eq!(doc.stats().unwrap().face_count, before.face_count);
            doc.redo().unwrap();
            assert!(doc.stats().unwrap().face_count >= before.face_count);
        } else {
            // must not mutate
            assert_eq!(doc.stats().unwrap().face_count, before.face_count);
            doc.mesh().validate_invariants().unwrap();
        }
    }

    #[test]
    fn ogon_round_trip_preserves_stable_ids_and_selection() {
        let mut doc = DccDocument::new("doc-42", "Куб тест").unwrap();
        doc.set_primitive(&DccPrimitive::Box {
            size: [1.0, 2.0, 3.0],
        })
        .unwrap();
        // create a gap by removing one vertex
        let victim = doc.mesh().vertices().next().unwrap().0;
        // remove through mesh command
        doc.apply_command(MeshEditCommand::RemoveVertex { id: victim })
            .unwrap();
        // select some elements
        let v_sel = doc.mesh().vertices().next().unwrap().0;
        let f_sel = doc.mesh().faces().next().unwrap().0;
        let e_sel = doc.mesh().edges().next().unwrap().0;
        doc.selection_mut().select_vertex(v_sel);
        doc.selection_mut().select_face(f_sel);
        doc.selection_mut().select_edge(e_sel);

        let ogon1 = doc.to_ogon_string().unwrap();
        let ogon2 = doc.to_ogon_string().unwrap();
        assert_eq!(ogon1, ogon2, "canonical/deterministic");

        let restored = DccDocument::from_ogon_str(&ogon1).unwrap();
        assert_eq!(restored.id(), "doc-42");
        assert_eq!(restored.name(), "Куб тест");
        assert_eq!(restored.mesh().vertex_count(), doc.mesh().vertex_count());
        assert_eq!(restored.mesh().face_count(), doc.mesh().face_count());
        assert_eq!(restored.mesh().edge_count(), doc.mesh().edge_count());
        assert!(restored.selection().contains_vertex(v_sel));
        assert!(restored.selection().contains_face(f_sel));
        assert!(restored.selection().contains_edge(e_sel));

        // stable IDs preserved
        let orig_ids: Vec<u32> = doc.mesh().vertices().map(|(id, _)| id.get()).collect();
        let rest_ids: Vec<u32> = restored.mesh().vertices().map(|(id, _)| id.get()).collect();
        assert_eq!(orig_ids, rest_ids);
        let orig_fids: Vec<u32> = doc.mesh().faces().map(|(id, _)| id.get()).collect();
        let rest_fids: Vec<u32> = restored.mesh().faces().map(|(id, _)| id.get()).collect();
        assert_eq!(orig_fids, rest_fids);

        // round-trip again
        let ogon3 = restored.to_ogon_string().unwrap();
        assert_eq!(ogon1, ogon3);
    }

    #[test]
    fn ogon_rejects_json_and_bad_format() {
        let err = DccDocument::from_ogon_str("{\"x\":1}").expect_err("json");
        assert!(matches!(err, DccError::Format(_)));

        let mut doc = DccDocument::new("id", "name").unwrap();
        doc.set_primitive(&DccPrimitive::Box {
            size: [1.0, 1.0, 1.0],
        })
        .unwrap();
        let ok = doc.to_ogon_string().unwrap();

        let bad = ok.replace("3tone.ga.dcc.mesh", "3tone.other");
        let err = DccDocument::from_ogon_str(&bad).expect_err("format");
        assert!(matches!(err, DccError::Format(_)));

        let bad = ok.replace("#!schema \"1\"", "#!schema \"2\"");
        let err = DccDocument::from_ogon_str(&bad).expect_err("schema");
        assert!(matches!(err, DccError::Format(_)));

        let bad = ok.replace("#!doc_version \"1\"", "#!doc_version \"2\"");
        let err = DccDocument::from_ogon_str(&bad).expect_err("doc_version");
        assert!(matches!(err, DccError::Format(_)));
    }

    #[test]
    fn ogon_rejects_broken_references_and_duplicates() {
        let mut doc = DccDocument::new("id", "name").unwrap();
        doc.set_primitive(&DccPrimitive::Box {
            size: [1.0, 1.0, 1.0],
        })
        .unwrap();
        let ok = doc.to_ogon_string().unwrap();

        // missing vertex referenced by face: change a face vertex id to 99999
        let bad = ok.replacen("vertices=[1,", "vertices=[99999,", 1);
        if bad != ok {
            let err = DccDocument::from_ogon_str(&bad).expect_err("missing vertex");
            assert!(matches!(err, DccError::InvalidField(_) | DccError::Mesh(_)));
        }

        // duplicate vertex by duplicating a vertex node
        let vline = "@Vertex v_1 (id=1 x=0.0 y=0.0 z=0.0 u=0.0 v=0.0 has_normal=true nx=0.0 ny=0.0 nz=1.0)\n";
        let bad = format!("{ok}{vline}");
        let err = DccDocument::from_ogon_str(&bad).expect_err("dup");
        assert!(matches!(err, DccError::InvalidField(_) | DccError::Ogon(_)));

        // NaN is rejected by OGON parser/value path (float must be finite). We test via broken number token.
        let bad = ok.replace("x=-0.5", "x=NaN");
        assert!(DccDocument::from_ogon_str(&bad).is_err());
    }

    #[test]
    fn mesh_asset_round_trip() {
        let mut doc = DccDocument::new("mesh", "Mesh").unwrap();
        doc.set_primitive(&DccPrimitive::Cylinder {
            radius: 1.0,
            height: 2.0,
            segments: 6,
            caps: true,
        })
        .unwrap();
        let asset = doc.to_mesh_asset().unwrap();
        let doc2 = DccDocument::from_mesh_asset("mesh2", "Mesh2", &asset).unwrap();
        let asset2 = doc2.to_mesh_asset().unwrap();
        assert_eq!(asset.vertices.len(), asset2.vertices.len());
        assert_eq!(asset.indices.len(), asset2.indices.len());
        // positions preserved
        for (a, b) in asset.vertices.iter().zip(asset2.vertices.iter()) {
            assert_eq!(a.position, b.position);
            assert_eq!(a.uv, b.uv);
        }
    }

    #[test]
    fn errors_do_not_mutate_document() {
        let mut doc = DccDocument::new("id", "name").unwrap();
        doc.set_primitive(&DccPrimitive::Box {
            size: [1.0, 1.0, 1.0],
        })
        .unwrap();
        let before = doc.to_ogon_string().unwrap();

        let err = doc
            .set_primitive(&DccPrimitive::Box {
                size: [f32::NAN, 1.0, 1.0],
            })
            .unwrap_err();
        assert!(matches!(err, DccError::InvalidParameter(_)));
        let after = doc.to_ogon_string().unwrap();
        assert_eq!(before, after);

        let err = doc
            .apply_command(MeshEditCommand::RemoveVertex { id: VertexId(9999) })
            .unwrap_err();
        assert!(matches!(err, DccError::Mesh(_)));
        let after2 = doc.to_ogon_string().unwrap();
        assert_eq!(before, after2);
    }

    #[test]
    fn document_name_and_id_validation() {
        assert!(DccDocument::new("", "ok").is_err());
        assert!(DccDocument::new("ok", "").is_err());
        assert!(DccDocument::new("a\0b", "ok").is_err() || DccDocument::new("a\nb", "ok").is_err());
        let long = "a".repeat(MAX_DCC_NAME_BYTES + 1);
        assert!(DccDocument::new("id", long).is_err());
    }

    #[test]
    fn add_primitive_merges_mesh() {
        let mut doc = DccDocument::new("id", "name").unwrap();
        doc.set_primitive(&DccPrimitive::Box {
            size: [1.0, 1.0, 1.0],
        })
        .unwrap();
        let before = doc.stats().unwrap();
        doc.add_primitive(&DccPrimitive::Plane {
            size: [1.0, 1.0],
            subdivisions_x: 1,
            subdivisions_y: 1,
        })
        .unwrap();
        let after = doc.stats().unwrap();
        assert_eq!(after.vertex_count, before.vertex_count + 4);
        assert_eq!(after.face_count, before.face_count + 1);
        doc.mesh().validate_invariants().unwrap();
    }

    fn uv_opts(scale: f32, offset: [f32; 2], wrap: bool) -> UvProjectionOptions {
        UvProjectionOptions {
            scale,
            offset,
            wrap,
        }
    }

    fn assert_uvs_finite(doc: &DccDocument) {
        for (_id, v) in doc.mesh().vertices() {
            assert!(v.uv[0].is_finite() && v.uv[1].is_finite(), "non-finite UV");
        }
    }

    #[test]
    fn uv_projection_planar_box_and_determinism() {
        let mut doc = DccDocument::new("id", "name").unwrap();
        doc.set_primitive(&DccPrimitive::Box {
            size: [2.0, 4.0, 6.0],
        })
        .unwrap();
        let before = doc.to_ogon_string().unwrap();

        let report = doc
            .project_uvs(
                UvProjection::Planar { axis: UvAxis::Z },
                uv_opts(1.0, [0.0, 0.0], false),
            )
            .unwrap();
        assert_eq!(report.vertex_count, doc.mesh().vertex_count());
        assert!(report.min_uv[0] >= -1e-6 && report.max_uv[0] <= 1.0 + 1e-6);
        assert!(report.min_uv[1] >= -1e-6 && report.max_uv[1] <= 1.0 + 1e-6);
        assert_uvs_finite(&doc);

        let snap1 = doc.to_ogon_string().unwrap();
        let mut doc2 = DccDocument::from_ogon_str(&before).unwrap();
        let report2 = doc2
            .project_uvs(
                UvProjection::Planar { axis: UvAxis::Z },
                uv_opts(1.0, [0.0, 0.0], false),
            )
            .unwrap();
        assert_eq!(report, report2);
        assert_eq!(snap1, doc2.to_ogon_string().unwrap());
    }

    #[test]
    fn uv_projection_box_cylindrical_spherical_wrap_and_ranges() {
        let mut box_doc = DccDocument::new("id", "box").unwrap();
        box_doc
            .set_primitive(&DccPrimitive::Box {
                size: [1.0, 2.0, 3.0],
            })
            .unwrap();
        let r = box_doc
            .project_uvs(UvProjection::Box, uv_opts(1.0, [0.0, 0.0], false))
            .unwrap();
        assert_eq!(r.vertex_count, 24);
        assert_uvs_finite(&box_doc);
        assert!(r.min_uv[0] >= -1e-5 && r.max_uv[0] <= 1.0 + 1e-5);
        assert!(r.min_uv[1] >= -1e-5 && r.max_uv[1] <= 1.0 + 1e-5);

        let mut cyl = DccDocument::new("id", "cyl").unwrap();
        cyl.set_primitive(&DccPrimitive::Cylinder {
            radius: 1.0,
            height: 2.0,
            segments: 16,
            caps: true,
        })
        .unwrap();
        let rc = cyl
            .project_uvs(
                UvProjection::Cylindrical { axis: UvAxis::Y },
                uv_opts(1.0, [0.0, 0.0], true),
            )
            .unwrap();
        assert_uvs_finite(&cyl);
        assert!(rc.min_uv[0] >= -1e-5 && rc.max_uv[0] <= 1.0 + 1e-5);
        assert!(rc.min_uv[1] >= -1e-5 && rc.max_uv[1] <= 1.0 + 1e-5);

        let mut sph = DccDocument::new("id", "sph").unwrap();
        sph.set_primitive(&DccPrimitive::UvSphere {
            radius: 1.5,
            segments: 16,
            rings: 8,
        })
        .unwrap();
        let rs = sph
            .project_uvs(
                UvProjection::Spherical { axis: UvAxis::Y },
                uv_opts(1.0, [0.0, 0.0], true),
            )
            .unwrap();
        assert_uvs_finite(&sph);
        assert!(rs.min_uv[0] >= -1e-5 && rs.max_uv[0] <= 1.0 + 1e-5);
        assert!(rs.min_uv[1] >= -1e-5 && rs.max_uv[1] <= 1.0 + 1e-5);
        assert!(rs.degenerate_vertex_count >= 2); // poles use fallback angle
    }

    #[test]
    fn uv_projection_on_plane_and_torus_with_scale_offset() {
        let mut plane = DccDocument::new("id", "plane").unwrap();
        plane
            .set_primitive(&DccPrimitive::Plane {
                size: [10.0, 20.0],
                subdivisions_x: 2,
                subdivisions_y: 3,
            })
            .unwrap();
        let rp = plane
            .project_uvs(
                UvProjection::Planar { axis: UvAxis::Y },
                uv_opts(2.0, [0.5, -1.0], false),
            )
            .unwrap();
        assert_uvs_finite(&plane);
        assert!(rp.min_uv[0] >= 0.5 - 1e-4);
        assert!(rp.min_uv[1] >= -1.0 - 1e-4);
        assert!(rp.max_uv[0] <= 2.5 + 1e-4);
        assert!(rp.max_uv[1] <= 1.0 + 1e-4);

        let mut torus = DccDocument::new("id", "torus").unwrap();
        torus
            .set_primitive(&DccPrimitive::Torus {
                major_radius: 2.0,
                minor_radius: 0.5,
                major_segments: 12,
                minor_segments: 8,
            })
            .unwrap();
        let rt = torus
            .project_uvs(
                UvProjection::Cylindrical { axis: UvAxis::Y },
                uv_opts(1.0, [0.0, 0.0], false),
            )
            .unwrap();
        assert_uvs_finite(&torus);
        assert!(rt.vertex_count > 0);
    }

    #[test]
    fn uv_projection_is_transactional_on_invalid_options() {
        let mut doc = DccDocument::new("id", "name").unwrap();
        doc.set_primitive(&DccPrimitive::Box {
            size: [1.0, 1.0, 1.0],
        })
        .unwrap();
        let before = doc.to_ogon_string().unwrap();

        let err = doc
            .project_uvs(
                UvProjection::Planar { axis: UvAxis::Z },
                uv_opts(f32::NAN, [0.0, 0.0], false),
            )
            .unwrap_err();
        assert!(matches!(err, DccError::InvalidParameter(_)));
        assert_eq!(before, doc.to_ogon_string().unwrap());

        let err = doc
            .project_uvs(
                UvProjection::Planar { axis: UvAxis::Z },
                uv_opts(0.0, [0.0, 0.0], false),
            )
            .unwrap_err();
        assert!(matches!(err, DccError::InvalidParameter(_)));
        assert_eq!(before, doc.to_ogon_string().unwrap());
    }

    #[test]
    fn uv_projection_ogon_round_trip_preserves_projected_uvs() {
        let mut doc = DccDocument::new("id", "name").unwrap();
        doc.set_primitive(&DccPrimitive::UvSphere {
            radius: 1.0,
            segments: 12,
            rings: 6,
        })
        .unwrap();
        doc.project_uvs(
            UvProjection::Spherical { axis: UvAxis::Y },
            uv_opts(1.0, [0.0, 0.0], true),
        )
        .unwrap();
        let ogon = doc.to_ogon_string().unwrap();
        let doc2 = DccDocument::from_ogon_str(&ogon).unwrap();
        let ogon2 = doc2.to_ogon_string().unwrap();
        assert_eq!(ogon, ogon2);
    }

    #[test]
    fn pack_uv_rects_basic_and_deterministic() {
        let rects = vec![
            UvRect {
                min: [0.0, 0.0],
                max: [100.0, 50.0],
            },
            UvRect {
                min: [0.0, 0.0],
                max: [50.0, 50.0],
            },
            UvRect {
                min: [0.0, 0.0],
                max: [200.0, 20.0],
            },
        ];
        let opts = UvPackingOptions {
            atlas_size: [256, 256],
            padding: 2.0,
            max_rects: 100,
        };
        let r1 = pack_uv_rects(&rects, opts).unwrap();
        let r2 = pack_uv_rects(&rects, opts).unwrap();
        assert_eq!(r1, r2);
        assert_eq!(r1.placements.len(), 3);
        assert_eq!(r1.scale, 1.0);
        // sorted by height desc: 100x50(h50), 50x50(h50 tie width desc => 100x50 first? actually 100x50 width 100 > 50), 200x20
        assert_eq!(r1.placements[0].index, 0);
        assert_eq!(r1.placements[1].index, 1);
        assert_eq!(r1.placements[2].index, 2);
        for p in &r1.placements {
            assert!(p.min[0] >= 0.0 && p.min[1] >= 0.0);
            assert!(p.max[0] <= 256.0 + 1e-4 && p.max[1] <= 256.0 + 1e-4);
        }
    }

    #[test]
    fn pack_uv_rects_empty_one_padding_and_does_not_fit() {
        let empty: Vec<UvRect> = Vec::new();
        let opts = UvPackingOptions {
            atlas_size: [64, 64],
            padding: 1.0,
            max_rects: 10,
        };
        let r = pack_uv_rects(&empty, opts).unwrap();
        assert!(r.placements.is_empty());
        assert_eq!(r.used_size, [0.0, 0.0]);

        let one = vec![UvRect {
            min: [0.0, 0.0],
            max: [10.0, 20.0],
        }];
        let r = pack_uv_rects(&one, opts).unwrap();
        assert_eq!(r.placements.len(), 1);
        assert_eq!(r.placements[0].min, [1.0, 1.0]);
        assert_eq!(r.placements[0].max, [11.0, 21.0]);

        let too_big = vec![UvRect {
            min: [0.0, 0.0],
            max: [100.0, 10.0],
        }];
        let err = pack_uv_rects(&too_big, opts).unwrap_err();
        assert!(matches!(err, DccError::DoesNotFit(_)));

        let many = vec![
            UvRect {
                min: [0.0, 0.0],
                max: [30.0, 30.0],
            },
            UvRect {
                min: [0.0, 0.0],
                max: [30.0, 30.0],
            },
            UvRect {
                min: [0.0, 0.0],
                max: [30.0, 30.0],
            },
            UvRect {
                min: [0.0, 0.0],
                max: [30.0, 30.0],
            },
        ];
        let err = pack_uv_rects(
            &many,
            UvPackingOptions {
                atlas_size: [64, 64],
                padding: 2.0,
                max_rects: 10,
            },
        )
        .unwrap_err();
        assert!(matches!(err, DccError::DoesNotFit(_)));
    }

    #[test]
    fn pack_uv_rects_rejects_invalid_inputs_and_limits() {
        let opts = UvPackingOptions {
            atlas_size: [64, 64],
            padding: 0.0,
            max_rects: 1,
        };
        let rects = vec![
            UvRect {
                min: [0.0, 0.0],
                max: [1.0, 1.0],
            },
            UvRect {
                min: [0.0, 0.0],
                max: [1.0, 1.0],
            },
        ];
        let err = pack_uv_rects(&rects, opts).unwrap_err();
        assert!(matches!(err, DccError::LimitExceeded(_)));

        let bad = vec![UvRect {
            min: [0.0, 0.0],
            max: [f32::NAN, 1.0],
        }];
        let err = pack_uv_rects(
            &bad,
            UvPackingOptions {
                atlas_size: [64, 64],
                padding: 0.0,
                max_rects: 10,
            },
        )
        .unwrap_err();
        assert!(matches!(err, DccError::InvalidParameter(_)));

        let bad = vec![UvRect {
            min: [-1.0, 0.0],
            max: [1.0, 1.0],
        }];
        let err = pack_uv_rects(
            &bad,
            UvPackingOptions {
                atlas_size: [64, 64],
                padding: 0.0,
                max_rects: 10,
            },
        )
        .unwrap_err();
        assert!(matches!(err, DccError::InvalidParameter(_)));

        let err = pack_uv_rects(
            &[],
            UvPackingOptions {
                atlas_size: [0, 64],
                padding: 0.0,
                max_rects: 10,
            },
        )
        .unwrap_err();
        assert!(matches!(err, DccError::InvalidParameter(_)));
    }

    #[test]
    fn validate_uv_document_reports_ranges_and_degenerate_faces() {
        let mut doc = DccDocument::new("id", "name").unwrap();
        doc.set_primitive(&DccPrimitive::Plane {
            size: [1.0, 1.0],
            subdivisions_x: 1,
            subdivisions_y: 1,
        })
        .unwrap();
        let report = validate_uv_document(&doc, 0.0).unwrap();
        assert!(report.ok);
        assert_eq!(report.non_finite_uv_count, 0);
        assert_eq!(report.out_of_unit_range_count, 0);
        assert_eq!(report.degenerate_face_count, 0);

        // Move UVs out of range.
        let vids: Vec<VertexId> = doc.mesh().vertices().map(|(id, _)| id).collect();
        doc.mesh_mut().set_vertex_uv(vids[0], [2.0, 0.5]).unwrap();
        let report = validate_uv_document(&doc, 0.0).unwrap();
        assert!(!report.ok);
        assert!(report.out_of_unit_range_count >= 1);

        // Degenerate UV face.
        let mut doc2 = DccDocument::new("id2", "name2").unwrap();
        doc2.set_primitive(&DccPrimitive::Plane {
            size: [1.0, 1.0],
            subdivisions_x: 1,
            subdivisions_y: 1,
        })
        .unwrap();
        let vids2: Vec<VertexId> = doc2.mesh().vertices().map(|(id, _)| id).collect();
        for vid in vids2 {
            doc2.mesh_mut().set_vertex_uv(vid, [0.5, 0.5]).unwrap();
        }
        let report = validate_uv_document(&doc2, 0.0).unwrap();
        assert!(!report.ok);
        assert!(report.degenerate_face_count >= 1);
    }

    #[test]
    fn validate_uv_document_rejects_bad_tolerance() {
        let doc = DccDocument::new("id", "name").unwrap();
        let err = validate_uv_document(&doc, f32::NAN).unwrap_err();
        assert!(matches!(
            err,
            DccError::InvalidParameter(_) | DccError::InvalidField(_)
        ));
        let err = validate_uv_document(&doc, -0.1).unwrap_err();
        assert!(matches!(err, DccError::InvalidParameter(_)));
    }

    use crate::skeleton::{JointLimits, RestJoint};

    fn rig_rest_joint(name: &str, parent: Option<u16>, rest_local: Motor) -> RestJoint {
        RestJoint {
            name: name.to_owned(),
            parent,
            rest_local,
            deform: true,
            socket: false,
            limits: JointLimits::default(),
        }
    }

    fn rig_skeleton_three() -> SkeletonAsset {
        SkeletonAsset::from_rest_pose(vec![
            rig_rest_joint("root", None, Motor::translation(0.0, -1.0, 0.0).unwrap()),
            rig_rest_joint("mid", Some(0), Motor::translation(0.0, 1.0, 0.0).unwrap()),
            rig_rest_joint("tip", Some(1), Motor::translation(0.0, 1.0, 0.0).unwrap()),
        ])
        .unwrap()
    }

    fn rig_skeleton_two() -> SkeletonAsset {
        SkeletonAsset::from_rest_pose(vec![
            rig_rest_joint("root", None, Motor::translation(0.0, -1.0, 0.0).unwrap()),
            rig_rest_joint("mid", Some(0), Motor::translation(0.0, 1.0, 0.0).unwrap()),
        ])
        .unwrap()
    }

    fn rig_document() -> DccDocument {
        let mut doc = DccDocument::new("rig-doc", "Rig Box").unwrap();
        doc.set_primitive(&DccPrimitive::Box {
            size: [1.0, 2.0, 1.0],
        })
        .unwrap();
        doc.project_uvs(
            UvProjection::Box,
            UvProjectionOptions {
                scale: 1.0,
                offset: [0.0, 0.0],
                wrap: false,
            },
        )
        .unwrap();
        doc
    }

    fn rig_pose_tip_angle(skeleton: &SkeletonAsset, angle: f32) -> Pose {
        let mut pose = Pose::new(skeleton);
        let local = Motor::from_axis_angle([1.0, 0.0, 0.0], angle, [0.0, 1.0, 0.0]).unwrap();
        pose.set_local(2, local).unwrap();
        pose.update_world(skeleton).unwrap();
        pose
    }

    fn rig_bind_positions(doc: &DccDocument) -> Vec<[f32; 3]> {
        doc.mesh().vertices().map(|(_, v)| v.position).collect()
    }

    fn rig_assert_point_close(actual: [f32; 3], expected: [f32; 3], tolerance: f32) {
        for axis in 0..3 {
            let delta = (actual[axis] - expected[axis]).abs();
            assert!(
                delta <= tolerance,
                "ось {axis}: ожидалось {expected:?}, получено {actual:?} (delta {delta} > {tolerance})"
            );
        }
    }

    fn rig_active_joints(weights: &SkinWeights) -> Vec<u16> {
        weights
            .joints
            .iter()
            .zip(weights.weights.iter())
            .filter(|(_, weight)| **weight > 0.0)
            .map(|(joint, _)| *joint)
            .collect()
    }

    fn rig_assert_finite_unit(vector: [f32; 3]) {
        assert!(vector.iter().all(|value| value.is_finite()));
        let length = (vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]).sqrt();
        assert!(
            (length - 1.0).abs() <= 1.0e-3,
            "ожидалась единичная длина, получено {length}"
        );
    }

    #[test]
    fn rig_auto_bind_weights_identity_and_determinism() {
        let doc = rig_document();
        let skeleton = rig_skeleton_three();
        let pose = Pose::new(&skeleton);
        let options = AutoWeightOptions::default();
        let rig = DccRig::auto_bind(&doc, &skeleton, &pose, options).unwrap();
        let vertex_count = doc.mesh().vertex_count();
        assert_eq!(rig.vertex_count(), vertex_count);
        assert_eq!(rig.joint_count(), skeleton.len());
        assert_eq!(rig.weights().len(), vertex_count);
        for (index, weights) in rig.weights().iter().enumerate() {
            weights.validate(rig.joint_count()).unwrap();
            assert!(
                weights.active_count() <= options.max_influences,
                "вершина {index}: {} влияний",
                weights.active_count()
            );
            assert!(
                (weights.sum() - 1.0).abs() <= 1.0e-4,
                "вершина {index}: сумма {}",
                weights.sum()
            );
        }

        let repeat = DccRig::auto_bind(&doc, &skeleton, &pose, options).unwrap();
        assert_eq!(rig, repeat);
        assert_eq!(rig.weights(), repeat.weights());
        assert_eq!(rig.bind_mesh_fingerprint(), repeat.bind_mesh_fingerprint());

        let bind = rig_bind_positions(&doc);
        let deformed = rig
            .deform_positions(&doc, &skeleton, &pose, SkinningMode::Lbs)
            .unwrap();
        assert_eq!(deformed.len(), bind.len());
        for (actual, expected) in deformed.iter().zip(bind.iter()) {
            rig_assert_point_close(*actual, *expected, 1.0e-4);
        }
    }

    #[test]
    fn rig_auto_bind_rotates_tip_without_moving_other_joint_vertices() {
        let doc = rig_document();
        let skeleton = rig_skeleton_three();
        let rest_pose = Pose::new(&skeleton);
        let options = AutoWeightOptions {
            radius_scale: 0.25,
            falloff_power: 4.0,
            min_weight: 0.12,
            max_influences: 4,
            ..AutoWeightOptions::default()
        };
        let rig = DccRig::auto_bind(&doc, &skeleton, &rest_pose, options).unwrap();
        let rotated = rig_pose_tip_angle(&skeleton, std::f32::consts::FRAC_PI_2);
        let rest_deformed = rig
            .deform_positions(&doc, &skeleton, &rest_pose, SkinningMode::Lbs)
            .unwrap();
        let moved_deformed = rig
            .deform_positions(&doc, &skeleton, &rotated, SkinningMode::Lbs)
            .unwrap();
        let ids: Vec<VertexId> = doc.mesh().vertices().map(|(id, _)| id).collect();
        let mut bottom_checked = 0usize;
        let mut top_checked = 0usize;
        for (index, id) in ids.iter().enumerate() {
            let position = doc.mesh().vertex(*id).unwrap().position;
            let active = rig_active_joints(&rig.weights()[index]);
            if (position[1] + 1.0).abs() < 1.0e-5 {
                assert!(
                    !active.contains(&2),
                    "нижняя вершина привязана к tip: {active:?}"
                );
                rig_assert_point_close(moved_deformed[index], rest_deformed[index], 1.0e-4);
                bottom_checked += 1;
            }
            if (position[1] - 1.0).abs() < 1.0e-5 {
                assert!(
                    active.contains(&2),
                    "верхняя вершина не привязана к tip: {active:?}"
                );
                let delta = moved_deformed[index][1] - rest_deformed[index][1];
                let delta_z = moved_deformed[index][2] - rest_deformed[index][2];
                assert!(
                    delta.abs() > 0.2 || delta_z.abs() > 0.2,
                    "верхняя вершина слабо сдвинулась: y={delta}, z={delta_z}"
                );
                top_checked += 1;
            }
        }
        assert!(bottom_checked > 0);
        assert!(top_checked > 0);
    }

    #[test]
    fn rig_deform_lbs_dqs_mesh_and_document_preview() {
        let doc = rig_document();
        let skeleton = rig_skeleton_three();
        let rest_pose = Pose::new(&skeleton);
        let rig =
            DccRig::auto_bind(&doc, &skeleton, &rest_pose, AutoWeightOptions::default()).unwrap();
        let bind = rig_bind_positions(&doc);
        let vertex_count = bind.len();

        let rest_mesh = rig
            .deform_mesh(&doc, &skeleton, &rest_pose, SkinningMode::Lbs)
            .unwrap();
        assert_eq!(rest_mesh.vertices.len(), vertex_count);
        assert!(rest_mesh.has_normals());
        for (index, vertex) in rest_mesh.vertices.iter().enumerate() {
            rig_assert_point_close(vertex.position, bind[index], 1.0e-4);
            let source = doc.mesh().vertices().nth(index).map(|(_, v)| v.uv).unwrap();
            assert_eq!(vertex.uv, source);
        }
        for normal in rest_mesh.normals().unwrap() {
            rig_assert_finite_unit(*normal);
        }

        let rotated = rig_pose_tip_angle(&skeleton, 2.0);
        let lbs = rig
            .deform_positions(&doc, &skeleton, &rotated, SkinningMode::Lbs)
            .unwrap();
        let dqs = rig
            .deform_positions(&doc, &skeleton, &rotated, SkinningMode::DualQuaternion)
            .unwrap();
        assert_eq!(lbs.len(), vertex_count);
        assert_eq!(dqs.len(), vertex_count);
        let mut max_difference = 0.0f32;
        for index in 0..vertex_count {
            assert!(lbs[index].iter().all(|value| value.is_finite()));
            assert!(dqs[index].iter().all(|value| value.is_finite()));
            for axis in 0..3 {
                let diff = (lbs[index][axis] - dqs[index][axis]).abs();
                if diff > max_difference {
                    max_difference = diff;
                }
            }
        }
        assert!(
            max_difference > 1.0e-4,
            "LBS и DQS должны различаться на согнутой позе, max_diff={max_difference}"
        );

        let dqs_mesh = rig
            .deform_mesh(&doc, &skeleton, &rotated, SkinningMode::DualQuaternion)
            .unwrap();
        assert_eq!(dqs_mesh.vertices.len(), vertex_count);
        for normal in dqs_mesh.normals().unwrap() {
            rig_assert_finite_unit(*normal);
        }

        let before = doc.to_ogon_string().unwrap();
        let preview = rig
            .deform_document_preview(&doc, &skeleton, &rotated, SkinningMode::Lbs)
            .unwrap();
        assert_eq!(doc.to_ogon_string().unwrap(), before);
        assert_eq!(preview.vertex_count(), doc.mesh().vertex_count());
        assert_eq!(preview.face_count(), doc.mesh().face_count());
        let preview_positions: Vec<[f32; 3]> = preview
            .vertices()
            .map(|(_, vertex)| vertex.position)
            .collect();
        assert_eq!(preview_positions.len(), lbs.len());
        for (actual, expected) in preview_positions.iter().zip(lbs.iter()) {
            rig_assert_point_close(*actual, *expected, 1.0e-6);
        }
        for (_, vertex) in preview.vertices() {
            rig_assert_finite_unit(vertex.normal.unwrap());
        }
    }

    #[test]
    fn rig_from_explicit_validates_length_weights_and_pose() {
        let doc = rig_document();
        let skeleton = rig_skeleton_three();
        let pose = Pose::new(&skeleton);
        let count = doc.mesh().vertex_count();
        let rigid = vec![SkinWeights::rigid(0); count];
        let rig = DccRig::from_explicit(&doc, &skeleton, &pose, rigid).unwrap();
        assert_eq!(rig.vertex_count(), count);
        assert_eq!(rig.joint_count(), 3);
        let bind = rig_bind_positions(&doc);
        let deformed = rig
            .deform_positions(&doc, &skeleton, &pose, SkinningMode::Lbs)
            .unwrap();
        for (actual, expected) in deformed.iter().zip(bind.iter()) {
            rig_assert_point_close(*actual, *expected, 1.0e-4);
        }

        let short = vec![SkinWeights::rigid(0); count - 1];
        let err = DccRig::from_explicit(&doc, &skeleton, &pose, short).unwrap_err();
        assert!(matches!(
            err,
            DccRigError::LengthMismatch {
                weights: 23,
                vertices: 24
            }
        ));

        let bad_joint = vec![SkinWeights::rigid(5); count];
        let err = DccRig::from_explicit(&doc, &skeleton, &pose, bad_joint).unwrap_err();
        assert!(matches!(err, DccRigError::InvalidWeights { vertex: 0, .. }));

        let bad_sum = SkinWeights {
            joints: [0; MAX_INFLUENCES],
            weights: [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        };
        let err = DccRig::from_explicit(&doc, &skeleton, &pose, vec![bad_sum; count]).unwrap_err();
        assert!(matches!(err, DccRigError::InvalidWeights { vertex: 0, .. }));

        let nan_weight = SkinWeights {
            joints: [0; MAX_INFLUENCES],
            weights: [f32::NAN, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        };
        let err =
            DccRig::from_explicit(&doc, &skeleton, &pose, vec![nan_weight; count]).unwrap_err();
        assert!(matches!(err, DccRigError::InvalidWeights { vertex: 0, .. }));

        let degenerate = SkinWeights {
            joints: [0; MAX_INFLUENCES],
            weights: [0.0; MAX_INFLUENCES],
        };
        let err =
            DccRig::from_explicit(&doc, &skeleton, &pose, vec![degenerate; count]).unwrap_err();
        assert!(matches!(err, DccRigError::InvalidWeights { vertex: 0, .. }));

        let empty = DccDocument::new("empty", "Empty").unwrap();
        let err = DccRig::from_explicit(&empty, &skeleton, &pose, Vec::new()).unwrap_err();
        assert!(matches!(err, DccRigError::EmptyMesh));

        let other_skeleton = rig_skeleton_two();
        let other_pose = Pose::new(&other_skeleton);
        let err =
            DccRig::from_explicit(&doc, &skeleton, &other_pose, rigid_vec(count)).unwrap_err();
        assert!(matches!(err, DccRigError::PoseMismatch(_)));
    }

    fn rigid_vec(count: usize) -> Vec<SkinWeights> {
        vec![SkinWeights::rigid(0); count]
    }

    #[test]
    fn rig_auto_bind_rejects_invalid_inputs_options_and_limits() {
        let doc = rig_document();
        let skeleton = rig_skeleton_three();
        let pose = Pose::new(&skeleton);

        let base = AutoWeightOptions::default();
        let invalid = [
            AutoWeightOptions {
                max_influences: 0,
                ..base
            },
            AutoWeightOptions {
                max_influences: MAX_INFLUENCES + 1,
                ..base
            },
            AutoWeightOptions {
                radius_scale: 0.0,
                ..base
            },
            AutoWeightOptions {
                radius_scale: f32::NAN,
                ..base
            },
            AutoWeightOptions {
                falloff_power: 0.0,
                ..base
            },
            AutoWeightOptions {
                falloff_power: f32::INFINITY,
                ..base
            },
            AutoWeightOptions {
                min_weight: -0.1,
                ..base
            },
            AutoWeightOptions {
                min_weight: 1.0,
                ..base
            },
            AutoWeightOptions {
                max_vertices: 0,
                ..base
            },
            AutoWeightOptions {
                max_vertices: MAX_RIG_VERTICES + 1,
                ..base
            },
            AutoWeightOptions {
                max_joints: 0,
                ..base
            },
        ];
        for options in invalid {
            assert!(options.validate().is_err());
            let err = DccRig::auto_bind(&doc, &skeleton, &pose, options).unwrap_err();
            assert!(matches!(err, DccRigError::InvalidOptions(_)));
            assert!(!err.to_string().is_empty());
        }

        let empty = DccDocument::new("empty", "Empty").unwrap();
        let err = DccRig::auto_bind(&empty, &skeleton, &pose, base).unwrap_err();
        assert!(matches!(err, DccRigError::EmptyMesh));

        let other_skeleton = rig_skeleton_two();
        let other_pose = Pose::new(&other_skeleton);
        let err = DccRig::auto_bind(&doc, &skeleton, &other_pose, base).unwrap_err();
        assert!(matches!(err, DccRigError::PoseMismatch(_)));

        let mut nan_doc = rig_document();
        let nan_id = nan_doc.mesh().vertices().next().unwrap().0;
        nan_doc.mesh_mut().vertex_mut(nan_id).unwrap().position = [f32::NAN, 0.0, 0.0];
        let err = DccRig::auto_bind(&nan_doc, &skeleton, &pose, base).unwrap_err();
        assert!(matches!(err, DccRigError::NonFinite(_)));

        let count = doc.mesh().vertex_count();
        let too_small = AutoWeightOptions {
            max_vertices: count - 1,
            ..base
        };
        let err = DccRig::auto_bind(&doc, &skeleton, &pose, too_small).unwrap_err();
        assert!(matches!(
            err,
            DccRigError::VertexLimit {
                count: 24,
                limit: 23
            }
        ));
        let exact = AutoWeightOptions {
            max_vertices: count,
            ..base
        };
        assert!(DccRig::auto_bind(&doc, &skeleton, &pose, exact).is_ok());

        let joint_limit = AutoWeightOptions {
            max_joints: 2,
            ..base
        };
        let err = DccRig::auto_bind(&doc, &skeleton, &pose, joint_limit).unwrap_err();
        assert!(matches!(err, DccRigError::LimitExceeded(_)));
    }

    #[test]
    fn rig_large_mesh_boundary_and_determinism() {
        let mut doc = DccDocument::new("large", "Large Plane").unwrap();
        doc.set_primitive(&DccPrimitive::Plane {
            size: [4.0, 4.0],
            subdivisions_x: 15,
            subdivisions_y: 15,
        })
        .unwrap();
        doc.project_uvs(
            UvProjection::Planar { axis: UvAxis::Y },
            UvProjectionOptions {
                scale: 1.0,
                offset: [0.0, 0.0],
                wrap: false,
            },
        )
        .unwrap();
        let skeleton = rig_skeleton_three();
        let pose = Pose::new(&skeleton);
        let count = doc.mesh().vertex_count();
        assert_eq!(count, 256);
        let exact = AutoWeightOptions {
            max_vertices: count,
            max_influences: 4,
            ..AutoWeightOptions::default()
        };
        let rig = DccRig::auto_bind(&doc, &skeleton, &pose, exact).unwrap();
        assert_eq!(rig.vertex_count(), count);
        for weights in rig.weights() {
            weights.validate(3).unwrap();
            assert!(weights.active_count() <= 4);
            assert!((weights.sum() - 1.0).abs() <= 1.0e-4);
        }
        let repeat = DccRig::auto_bind(&doc, &skeleton, &pose, exact).unwrap();
        assert_eq!(rig, repeat);

        let limited = AutoWeightOptions {
            max_vertices: count - 1,
            ..AutoWeightOptions::default()
        };
        let err = DccRig::auto_bind(&doc, &skeleton, &pose, limited).unwrap_err();
        assert!(matches!(err, DccRigError::VertexLimit { .. }));
    }

    #[test]
    fn rig_deform_rejects_stale_bind_mismatch_and_nonfinite() {
        let doc = rig_document();
        let skeleton = rig_skeleton_three();
        let pose = Pose::new(&skeleton);
        let rig = DccRig::auto_bind(&doc, &skeleton, &pose, AutoWeightOptions::default()).unwrap();

        let two_skeleton = rig_skeleton_two();
        let two_pose = Pose::new(&two_skeleton);
        let err = rig
            .deform_positions(&doc, &skeleton, &two_pose, SkinningMode::Lbs)
            .unwrap_err();
        assert!(matches!(err, DccRigError::PoseMismatch(_)));
        let err = rig
            .deform_positions(&doc, &two_skeleton, &two_pose, SkinningMode::Lbs)
            .unwrap_err();
        assert!(matches!(err, DccRigError::RigMismatch(_)));

        let mut added = doc.clone();
        added
            .add_primitive(&DccPrimitive::Plane {
                size: [1.0, 1.0],
                subdivisions_x: 1,
                subdivisions_y: 1,
            })
            .unwrap();
        let err = rig
            .deform_positions(&added, &skeleton, &pose, SkinningMode::Lbs)
            .unwrap_err();
        assert!(matches!(err, DccRigError::LengthMismatch { .. }));

        let mut moved = doc.clone();
        let id = moved.mesh().vertices().next().unwrap().0;
        moved.mesh_mut().vertex_mut(id).unwrap().position[0] += 0.25;
        let err = rig
            .deform_positions(&moved, &skeleton, &pose, SkinningMode::Lbs)
            .unwrap_err();
        assert!(matches!(err, DccRigError::BindMismatch));
        let err = rig
            .deform_document_preview(&moved, &skeleton, &pose, SkinningMode::Lbs)
            .unwrap_err();
        assert!(matches!(err, DccRigError::BindMismatch));

        let mut nan_doc = doc.clone();
        let nan_id = nan_doc.mesh().vertices().next().unwrap().0;
        nan_doc.mesh_mut().vertex_mut(nan_id).unwrap().position[1] = f32::NAN;
        let err = rig
            .deform_positions(&nan_doc, &skeleton, &pose, SkinningMode::Lbs)
            .unwrap_err();
        assert!(matches!(err, DccRigError::NonFinite(_)));
        let err = rig
            .deform_mesh(&nan_doc, &skeleton, &pose, SkinningMode::Lbs)
            .unwrap_err();
        assert!(matches!(err, DccRigError::NonFinite(_)));
    }
}
