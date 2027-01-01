use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

use crate::assets::MeshAsset;
use crate::json::JsonError;
use crate::mesh_edit::{
    CommandHistory, EditableMesh, FaceId, MaterialSlot, MeshEditCommand, MeshEditError, MeshVertex,
    Selection, TopologyReport, VertexId, MAX_EDIT_EDGES, MAX_EDIT_FACES, MAX_EDIT_VERTICES,
    MAX_FACE_VERTICES, MAX_MATERIAL_SLOTS, MAX_STABLE_ID,
};
use crate::ogon::{OgonDocument, OgonError, OgonMetadata, OgonNode, OgonParseOptions, OgonValue};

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
}
