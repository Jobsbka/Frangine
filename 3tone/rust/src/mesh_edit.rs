use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::assets::{MeshAsset, Vertex3};
use crate::ga::{GaError, Motor};

/// Максимум вершин в редактируемой сетке.
pub const MAX_EDIT_VERTICES: usize = 1_000_000;
/// Максимум граней в редактируемой сетке.
pub const MAX_EDIT_FACES: usize = 4_000_000;
/// Максимум рёбер в редактируемой сетке.
pub const MAX_EDIT_EDGES: usize = 8_000_000;
/// Максимум вершин в одной грани (полигон).
pub const MAX_FACE_VERTICES: usize = 256;
/// Максимум команд в истории undo/redo.
pub const MAX_UNDO_HISTORY: usize = 512;
/// Максимум вершин, затрагиваемых одной командой трансформации.
pub const MAX_COMMAND_VERTICES: usize = MAX_EDIT_VERTICES;
/// Безопасный верхний предел ID (2^53 - 1), чтобы ID стабильно
/// сериализовался в JSON-число без потери точности.
pub const MAX_STABLE_ID: u32 = 0x001F_FFFF;
/// Максимум слотов материала на одну редактируемую сетку.
pub const MAX_MATERIAL_SLOTS: usize = 128;
/// Максимум длины имени слота материала в байтах UTF-8.
pub const MAX_MATERIAL_NAME_BYTES: usize = 128;
/// Максимум длины ссылки на материал/ассет в байтах UTF-8.
pub const MAX_MATERIAL_REF_BYTES: usize = 512;
/// Максимум рёбер в одной команде bevel.
pub const MAX_BEVEL_EDGES: usize = MAX_EDIT_EDGES;
/// Максимум вершин в одной команде snap.
pub const MAX_SNAP_VERTICES: usize = MAX_EDIT_VERTICES;
/// Максимум подкоманд в составной команде (`MeshEditCommand::Batch`).
pub const MAX_BATCH_COMMANDS: usize = 256;
/// Относительный порог вырожденной (нулевой) площади полигона:
/// `2*area <= DEGENERATE_AREA_RATIO * sum(edge_len^2)`.
const DEGENERATE_AREA_RATIO: f64 = 1e-10;
/// Имя слота материала по умолчанию.
const DEFAULT_MATERIAL_NAME: &str = "Материал 0";

fn ensure_finite_f32(value: f32, what: &str) -> Result<(), MeshEditError> {
    if !value.is_finite() {
        return Err(MeshEditError::NonFinite(what.to_owned()));
    }
    Ok(())
}

fn ensure_finite_vec3(value: [f32; 3], what: &str) -> Result<(), MeshEditError> {
    for component in value {
        ensure_finite_f32(component, what)?;
    }
    Ok(())
}

fn ensure_finite_vec2(value: [f32; 2], what: &str) -> Result<(), MeshEditError> {
    for component in value {
        ensure_finite_f32(component, what)?;
    }
    Ok(())
}

fn checked_add_f32(a: f32, b: f32, what: &str) -> Result<f32, MeshEditError> {
    let value = f64::from(a) + f64::from(b);
    if !value.is_finite() || value.abs() > f64::from(f32::MAX) {
        return Err(MeshEditError::Overflow(what.to_owned()));
    }
    Ok(value as f32)
}

fn checked_mul_f32(a: f32, b: f32, what: &str) -> Result<f32, MeshEditError> {
    let value = f64::from(a) * f64::from(b);
    if !value.is_finite() || value.abs() > f64::from(f32::MAX) {
        return Err(MeshEditError::Overflow(what.to_owned()));
    }
    Ok(value as f32)
}

fn next_id(current: u32, what: &str) -> Result<u32, MeshEditError> {
    if current >= MAX_STABLE_ID {
        return Err(MeshEditError::IdExhausted(what.to_owned()));
    }
    Ok(current + 1)
}

fn vec3_add(a: [f32; 3], b: [f32; 3], what: &str) -> Result<[f32; 3], MeshEditError> {
    Ok([
        checked_add_f32(a[0], b[0], what)?,
        checked_add_f32(a[1], b[1], what)?,
        checked_add_f32(a[2], b[2], what)?,
    ])
}

fn vec3_sub(a: [f32; 3], b: [f32; 3], what: &str) -> Result<[f32; 3], MeshEditError> {
    Ok([
        checked_add_f32(a[0], -b[0], what)?,
        checked_add_f32(a[1], -b[1], what)?,
        checked_add_f32(a[2], -b[2], what)?,
    ])
}

fn vec3_scale(v: [f32; 3], s: f32, what: &str) -> Result<[f32; 3], MeshEditError> {
    ensure_finite_f32(s, what)?;
    Ok([
        checked_mul_f32(v[0], s, what)?,
        checked_mul_f32(v[1], s, what)?,
        checked_mul_f32(v[2], s, what)?,
    ])
}

fn vec3_cross_f64(a: [f32; 3], b: [f32; 3]) -> [f64; 3] {
    [
        f64::from(a[1]) * f64::from(b[2]) - f64::from(a[2]) * f64::from(b[1]),
        f64::from(a[2]) * f64::from(b[0]) - f64::from(a[0]) * f64::from(b[2]),
        f64::from(a[0]) * f64::from(b[1]) - f64::from(a[1]) * f64::from(b[0]),
    ]
}

fn vec3_len_f64(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn normalize_vec3_f64(v: [f64; 3], what: &str) -> Result<[f32; 3], MeshEditError> {
    let len = vec3_len_f64(v);
    if !len.is_finite() || len <= f64::from(crate::ga::EPSILON) {
        return Err(MeshEditError::InvalidMesh(format!("degenerate {what}")));
    }
    let mut out = [0.0f32; 3];
    for (index, component) in v.iter().copied().enumerate() {
        let value = component / len;
        if !value.is_finite() || value.abs() > f64::from(f32::MAX) {
            return Err(MeshEditError::Overflow(what.to_owned()));
        }
        out[index] = value as f32;
    }
    Ok(out)
}

fn face_positions(mesh: &EditableMesh, face: &MeshFace) -> Result<Vec<[f32; 3]>, MeshEditError> {
    let mut positions = Vec::new();
    positions
        .try_reserve(face.vertices().len())
        .map_err(|_| MeshEditError::LimitExceeded("face positions buffer".to_owned()))?;
    for &vertex_id in face.vertices() {
        positions.push(mesh.vertex_position(vertex_id)?);
    }
    Ok(positions)
}

fn polygon_normal(positions: &[[f32; 3]], what: &str) -> Result<[f32; 3], MeshEditError> {
    if positions.len() < 3 {
        return Err(MeshEditError::InvalidFace(format!(
            "{what}: face has < 3 vertices"
        )));
    }
    let mut normal = [0.0f64; 3];
    for index in 0..positions.len() {
        let p0 = positions[index];
        let p1 = positions[(index + 1) % positions.len()];
        normal[0] += f64::from(p0[1] - p1[1]) * f64::from(p0[2] + p1[2]);
        normal[1] += f64::from(p0[2] - p1[2]) * f64::from(p0[0] + p1[0]);
        normal[2] += f64::from(p0[0] - p1[0]) * f64::from(p0[1] + p1[1]);
    }
    let len = vec3_len_f64(normal);
    if !len.is_finite() || len <= f64::from(crate::ga::EPSILON) {
        let p0 = positions[0];
        let p1 = positions[1];
        let p2 = positions[2];
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let cross = vec3_cross_f64(e1, e2);
        return normalize_vec3_f64(cross, what);
    }
    normalize_vec3_f64(normal, what)
}

fn face_normal(mesh: &EditableMesh, face: &MeshFace) -> Result<[f32; 3], MeshEditError> {
    let positions = face_positions(mesh, face)?;
    polygon_normal(&positions, "face normal")
}

fn polygon_centroid(positions: &[[f32; 3]]) -> Result<[f32; 3], MeshEditError> {
    if positions.is_empty() {
        return Err(MeshEditError::InvalidFace(
            "centroid of empty face".to_owned(),
        ));
    }
    let mut sum = [0.0f64; 3];
    for position in positions {
        ensure_finite_vec3(*position, "face position")?;
        sum[0] += f64::from(position[0]);
        sum[1] += f64::from(position[1]);
        sum[2] += f64::from(position[2]);
    }
    let count = positions.len() as f64;
    let mut out = [0.0f32; 3];
    for axis in 0..3 {
        let value = sum[axis] / count;
        if !value.is_finite() || value.abs() > f64::from(f32::MAX) {
            return Err(MeshEditError::Overflow("face centroid".to_owned()));
        }
        out[axis] = value as f32;
    }
    Ok(out)
}

fn lerp_vec3(a: [f32; 3], b: [f32; 3], t: f32) -> Result<[f32; 3], MeshEditError> {
    ensure_finite_f32(t, "interpolation t")?;
    let mut out = [0.0f32; 3];
    for axis in 0..3 {
        let value = f64::from(a[axis]) + (f64::from(b[axis]) - f64::from(a[axis])) * f64::from(t);
        if !value.is_finite() || value.abs() > f64::from(f32::MAX) {
            return Err(MeshEditError::Overflow("interpolated position".to_owned()));
        }
        out[axis] = value as f32;
    }
    Ok(out)
}

fn lerp_vec2(a: [f32; 2], b: [f32; 2], t: f32) -> Result<[f32; 2], MeshEditError> {
    ensure_finite_f32(t, "interpolation t")?;
    let mut out = [0.0f32; 2];
    for axis in 0..2 {
        let value = f64::from(a[axis]) + (f64::from(b[axis]) - f64::from(a[axis])) * f64::from(t);
        if !value.is_finite() || value.abs() > f64::from(f32::MAX) {
            return Err(MeshEditError::Overflow("interpolated uv".to_owned()));
        }
        out[axis] = value as f32;
    }
    Ok(out)
}

/// Интерполирует позицию, UV и нормаль между двумя вершинами.
///
/// Нормаль интерполируется линейно и затем нормализуется; если нормали нет
/// у одного из концов, сохраняется имеющаяся (как в исходном `split_edge`).
fn interpolate_vertex_attributes(
    va: &MeshVertex,
    vb: &MeshVertex,
    t: f32,
) -> Result<MeshVertex, MeshEditError> {
    let position = lerp_vec3(va.position, vb.position, t)?;
    let uv = lerp_vec2(va.uv, vb.uv, t)?;
    let normal = match (va.normal, vb.normal) {
        (Some(na), Some(nb)) => {
            let interp = lerp_vec3(na, nb, t)?;
            Some(normalize_vec3_f64(
                [
                    f64::from(interp[0]),
                    f64::from(interp[1]),
                    f64::from(interp[2]),
                ],
                "interpolated normal",
            )?)
        }
        (Some(na), None) => Some(na),
        (None, Some(nb)) => Some(nb),
        (None, None) => None,
    };
    MeshVertex::new(position, uv, normal)
}

fn normalize_optional_normal(normal: Option<[f32; 3]>) -> Result<Option<[f32; 3]>, MeshEditError> {
    let Some(normal) = normal else {
        return Ok(None);
    };
    let value = [
        f64::from(normal[0]),
        f64::from(normal[1]),
        f64::from(normal[2]),
    ];
    let len = vec3_len_f64(value);
    if !len.is_finite() || len <= f64::from(crate::ga::EPSILON) {
        return Err(MeshEditError::InvalidMesh("degenerate normal".to_owned()));
    }
    Ok(Some(normalize_vec3_f64(value, "normal")?))
}

/// Стабильный идентификатор вершины. Не переиспользуется после удаления.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct VertexId(pub u32);

impl VertexId {
    #[must_use]
    /// Return the raw vertex identifier.
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for VertexId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "v{}", self.0)
    }
}

/// Стабильный идентификатор ребра. Не переиспользуется после удаления.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct EdgeId(pub u32);

impl EdgeId {
    #[must_use]
    /// Return the raw edge identifier.
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for EdgeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "e{}", self.0)
    }
}

/// Стабильный идентификатор грани. Не переиспользуется после удаления.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct FaceId(pub u32);

impl FaceId {
    #[must_use]
    /// Return the raw face identifier.
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for FaceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "f{}", self.0)
    }
}

/// Типизируемая ошибка операций редактирования сетки.
#[derive(Debug)]
pub enum MeshEditError {
    /// Identifier string is malformed or zero.
    InvalidId(String),
    /// Identifier string is duplicated.
    DuplicateId(String),
    /// Referenced vertex does not exist.
    MissingVertex(VertexId),
    /// Referenced edge does not exist.
    MissingEdge(EdgeId),
    /// Referenced face does not exist.
    MissingFace(FaceId),
    /// Referenced material slot does not exist.
    MissingMaterialSlot(u32),
    /// Face definition is invalid.
    InvalidFace(String),
    /// Vertex definition is invalid.
    InvalidVertex(String),
    /// Mesh state violates an invariant.
    InvalidMesh(String),
    /// Операция корректна для входных данных, но неподдерживаема для данной
    /// топологии (например, loop-cut на не-квадре или bevel на связанных рёбрах).
    UnsupportedTopology(String),
    /// Value is NaN or infinite.
    NonFinite(String),
    /// Arithmetic overflow while computing geometry.
    Overflow(String),
    /// A configured mesh or operation limit was exceeded.
    LimitExceeded(String),
    /// Identifier allocator is exhausted.
    IdExhausted(String),
    /// Operation requires a non-empty selection.
    EmptySelection,
    /// Undo history is empty.
    EmptyHistory,
    /// Redo history is empty.
    NothingToRedo,
    /// History entry limit would be exceeded.
    HistoryLimit,
    /// Underlying geometric algebra operation failed.
    Ga(GaError),
    /// Mesh asset conversion failed.
    Asset(crate::assets::AssetError),
}

impl fmt::Display for MeshEditError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidId(message) => write!(f, "недопустимый идентификатор: {message}"),
            Self::DuplicateId(message) => write!(f, "дублирующийся идентификатор: {message}"),
            Self::MissingVertex(id) => write!(f, "вершина не найдена: {id}"),
            Self::MissingEdge(id) => write!(f, "ребро не найдено: {id}"),
            Self::MissingFace(id) => write!(f, "грань не найдена: {id}"),
            Self::MissingMaterialSlot(index) => {
                write!(f, "слот материала не найден: {index}")
            }
            Self::InvalidFace(message) => {
                write!(f, "недопустимая грань: {message}")
            }
            Self::InvalidVertex(message) => {
                write!(f, "недопустимая вершина: {message}")
            }
            Self::InvalidMesh(message) => {
                write!(f, "недопустимая сетка: {message}")
            }
            Self::UnsupportedTopology(message) => {
                write!(f, "операция не поддерживается данной топологией: {message}")
            }
            Self::NonFinite(message) => {
                write!(f, "нечисловое значение: {message}")
            }
            Self::Overflow(message) => write!(f, "переполнение: {message}"),
            Self::LimitExceeded(message) => write!(f, "превышен лимит: {message}"),
            Self::IdExhausted(message) => {
                write!(f, "исчерпан диапазон ID: {message}")
            }
            Self::EmptySelection => f.write_str("выделение пусто"),
            Self::EmptyHistory => f.write_str("история undo пуста"),
            Self::NothingToRedo => f.write_str("история redo пуста"),
            Self::HistoryLimit => f.write_str("превышен лимит истории команд"),
            Self::Ga(error) => write!(f, "ошибка геометрии GA: {error}"),
            Self::Asset(error) => write!(f, "ошибка ассета сетки: {error}"),
        }
    }
}

impl std::error::Error for MeshEditError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Ga(error) => Some(error),
            Self::Asset(error) => Some(error),
            _ => None,
        }
    }
}

impl From<GaError> for MeshEditError {
    fn from(value: GaError) -> Self {
        Self::Ga(value)
    }
}

impl From<crate::assets::AssetError> for MeshEditError {
    fn from(value: crate::assets::AssetError) -> Self {
        Self::Asset(value)
    }
}
/// Вершина редактируемой сетки.
#[derive(Clone, Debug, PartialEq)]
pub struct MeshVertex {
    /// Vertex position in mesh space.
    pub position: [f32; 3],
    /// Vertex texture coordinates.
    pub uv: [f32; 2],
    /// Необязательная нормаль вершины. При трансформациях обновляется
    /// (жёсткая: поворот мотора; масштаб: инверсный покомпонентный масштаб
    /// с нормализацией).
    pub normal: Option<[f32; 3]>,
}

impl MeshVertex {
    /// Validate finite position, UV, and optional normal.
    pub fn new(
        position: [f32; 3],
        uv: [f32; 2],
        normal: Option<[f32; 3]>,
    ) -> Result<Self, MeshEditError> {
        ensure_finite_vec3(position, "позиция вершины")?;
        ensure_finite_vec2(uv, "UV вершины")?;
        if let Some(normal) = normal {
            ensure_finite_vec3(normal, "нормаль вершины")?;
        }
        Ok(Self {
            position,
            uv,
            normal,
        })
    }
}

/// Полигональная грань. Хранит упорядоченный список ID вершин (минимум 3).
/// Экспорт в `MeshAsset` триангулирует веером от первой вершины.
///
/// `material_index` — индекс слота материала редактора
/// ([`EditableMesh::material_slots`]); это авторские данные редактора:
/// runtime-`MeshAsset` пока не хранит материалы на грань.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeshFace {
    vertices: Vec<VertexId>,
    material_index: u32,
}

impl MeshFace {
    /// Create a face with validated vertex ring and material slot zero.
    pub fn new(vertices: Vec<VertexId>) -> Result<Self, MeshEditError> {
        validate_face_vertices(&vertices)?;
        Ok(Self {
            vertices,
            material_index: 0,
        })
    }

    /// Создаёт грань с явным индексом слота материала.
    ///
    /// Индекс не проверяется относительно сетки здесь (у грани нет доступа
    /// к слотам); согласованность проверяет [`EditableMesh::validate_invariants`]
    /// и [`EditableMesh::validate_topology`].
    pub fn with_material(
        vertices: Vec<VertexId>,
        material_index: u32,
    ) -> Result<Self, MeshEditError> {
        validate_face_vertices(&vertices)?;
        Ok(Self {
            vertices,
            material_index,
        })
    }

    #[must_use]
    /// Return the face vertex ring in winding order.
    pub fn vertices(&self) -> &[VertexId] {
        &self.vertices
    }

    /// Индекс слота материала грани.
    #[must_use]
    pub const fn material_index(&self) -> u32 {
        self.material_index
    }
}

fn validate_face_vertices(vertices: &[VertexId]) -> Result<(), MeshEditError> {
    if vertices.len() < 3 {
        return Err(MeshEditError::InvalidFace(
            "грань должна содержать не менее 3 вершин".to_owned(),
        ));
    }
    if vertices.len() > MAX_FACE_VERTICES {
        return Err(MeshEditError::LimitExceeded(format!(
            "вершин в грани {} > {MAX_FACE_VERTICES}",
            vertices.len()
        )));
    }
    let mut seen = BTreeSet::new();
    for vertex in vertices {
        if vertex.0 == 0 {
            return Err(MeshEditError::InvalidId(
                "ID вершины в грани не может быть 0".to_owned(),
            ));
        }
        if !seen.insert(*vertex) {
            return Err(MeshEditError::InvalidFace(format!(
                "повтор вершины {vertex} в грани"
            )));
        }
    }
    Ok(())
}

/// Неориентированное ребро, производное от граней. Хранится с инвариантом:
/// `a < b`, оба конца существуют, ребро присутствует хотя бы в одной грани.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct MeshEdge {
    /// First endpoint (lower stable ID).
    pub a: VertexId,
    /// Second endpoint (higher stable ID).
    pub b: VertexId,
}

impl MeshEdge {
    #[must_use]
    /// Create a canonical edge with sorted endpoints.
    pub fn new(a: VertexId, b: VertexId) -> Self {
        if a <= b {
            Self { a, b }
        } else {
            Self { a: b, b: a }
        }
    }

    #[must_use]
    /// Return both endpoints in canonical order.
    pub fn endpoints(self) -> [VertexId; 2] {
        [self.a, self.b]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct EdgeKey {
    a: VertexId,
    b: VertexId,
}

impl EdgeKey {
    fn new(a: VertexId, b: VertexId) -> Self {
        let edge = MeshEdge::new(a, b);
        Self {
            a: edge.a,
            b: edge.b,
        }
    }
}

impl fmt::Display for EdgeKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({}, {})", self.a, self.b)
    }
}
/// Детерминированное выделение элементов сетки по стабильным ID.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Selection {
    vertices: BTreeSet<VertexId>,
    edges: BTreeSet<EdgeId>,
    faces: BTreeSet<FaceId>,
}

impl Selection {
    #[must_use]
    /// Create an empty selection.
    pub fn new() -> Self {
        Self::default()
    }

    /// Iterate selected vertices in ascending ID order.
    pub fn vertices(&self) -> impl Iterator<Item = VertexId> + '_ {
        self.vertices.iter().copied()
    }

    /// Iterate selected edges in ascending ID order.
    pub fn edges(&self) -> impl Iterator<Item = EdgeId> + '_ {
        self.edges.iter().copied()
    }

    /// Iterate selected faces in ascending ID order.
    pub fn faces(&self) -> impl Iterator<Item = FaceId> + '_ {
        self.faces.iter().copied()
    }

    #[must_use]
    /// Number of selected vertices.
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    #[must_use]
    /// Number of selected edges.
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    #[must_use]
    /// Number of selected faces.
    pub fn face_count(&self) -> usize {
        self.faces.len()
    }

    #[must_use]
    /// Whether no element is selected.
    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty() && self.edges.is_empty() && self.faces.is_empty()
    }

    /// Clear all selected vertices, edges, and faces.
    pub fn clear(&mut self) {
        self.vertices.clear();
        self.edges.clear();
        self.faces.clear();
    }

    /// Clear selected vertices.
    pub fn clear_vertices(&mut self) {
        self.vertices.clear();
    }

    /// Clear selected edges.
    pub fn clear_edges(&mut self) {
        self.edges.clear();
    }

    /// Clear selected faces.
    pub fn clear_faces(&mut self) {
        self.faces.clear();
    }

    #[must_use]
    /// Whether the vertex is selected.
    pub fn contains_vertex(&self, id: VertexId) -> bool {
        self.vertices.contains(&id)
    }

    #[must_use]
    /// Whether the edge is selected.
    pub fn contains_edge(&self, id: EdgeId) -> bool {
        self.edges.contains(&id)
    }

    #[must_use]
    /// Whether the face is selected.
    pub fn contains_face(&self, id: FaceId) -> bool {
        self.faces.contains(&id)
    }

    /// Insert a vertex into the selection, returning whether it was newly added.
    pub fn select_vertex(&mut self, id: VertexId) -> bool {
        self.vertices.insert(id)
    }

    /// Remove a vertex from the selection, returning whether it was present.
    pub fn deselect_vertex(&mut self, id: VertexId) -> bool {
        self.vertices.remove(&id)
    }

    /// Insert an edge into the selection, returning whether it was newly added.
    pub fn select_edge(&mut self, id: EdgeId) -> bool {
        self.edges.insert(id)
    }

    /// Remove an edge from the selection, returning whether it was present.
    pub fn deselect_edge(&mut self, id: EdgeId) -> bool {
        self.edges.remove(&id)
    }

    /// Insert a face into the selection, returning whether it was newly added.
    pub fn select_face(&mut self, id: FaceId) -> bool {
        self.faces.insert(id)
    }

    /// Remove a face from the selection, returning whether it was present.
    pub fn deselect_face(&mut self, id: FaceId) -> bool {
        self.faces.remove(&id)
    }

    /// Удаляет из выделения ID, отсутствующие в сетке.
    pub fn retain_existing(&mut self, mesh: &EditableMesh) {
        self.vertices.retain(|id| mesh.vertices.contains_key(id));
        self.edges.retain(|id| mesh.edges.contains_key(id));
        self.faces.retain(|id| mesh.faces.contains_key(id));
    }
}

/// Режим/тип элемента выделения (для будущего hit-testing T-090/T-091).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectionKind {
    /// Vertex selection mode.
    Vertex,
    /// Edge selection mode.
    Edge,
    /// Face selection mode.
    Face,
}

/// Результат выбора элемента (готово для hit-testing/пикинга).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectionItem {
    /// Selected vertex identifier.
    Vertex(VertexId),
    /// Selected edge identifier.
    Edge(EdgeId),
    /// Selected face identifier.
    Face(FaceId),
}

impl SelectionItem {
    #[must_use]
    /// Return the selection kind of this item.
    pub const fn kind(self) -> SelectionKind {
        match self {
            Self::Vertex(_) => SelectionKind::Vertex,
            Self::Edge(_) => SelectionKind::Edge,
            Self::Face(_) => SelectionKind::Face,
        }
    }
}
/// Слот материала редактора.
///
/// Слот: именованная позиция в палитре материалов сетки. `material_ref`
/// может ссылаться на будущий native-материал/ассет (`None`: только имя
/// внутри редактора). Индекс слота в [`EditableMesh::material_slots`]
/// стабилен, пока слот не удалён/переупорядочен; удаление выполняет
/// детерминированный ремап индексов граней.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaterialSlot {
    name: String,
    material_ref: Option<String>,
}

impl MaterialSlot {
    /// Создаёт слот, валидируя имя и ссылку (непустые, лимиты байт UTF-8).
    pub fn new(name: &str, material_ref: Option<&str>) -> Result<Self, MeshEditError> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(MeshEditError::InvalidMesh(
                "имя слота материала не может быть пустым".to_owned(),
            ));
        }
        if trimmed.len() > MAX_MATERIAL_NAME_BYTES {
            return Err(MeshEditError::LimitExceeded(format!(
                "имя слота материала {} байт > {MAX_MATERIAL_NAME_BYTES}",
                trimmed.len()
            )));
        }
        let reference = match material_ref {
            Some(value) => {
                let trimmed_ref = value.trim();
                if trimmed_ref.is_empty() {
                    None
                } else {
                    if trimmed_ref.len() > MAX_MATERIAL_REF_BYTES {
                        return Err(MeshEditError::LimitExceeded(format!(
                            "ссылка материала {} байт > {MAX_MATERIAL_REF_BYTES}",
                            trimmed_ref.len()
                        )));
                    }
                    Some(trimmed_ref.to_owned())
                }
            }
            None => None,
        };
        Ok(Self {
            name: trimmed.to_owned(),
            material_ref: reference,
        })
    }

    #[must_use]
    /// Return the slot display name.
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    /// Return the optional material asset reference.
    pub fn material_ref(&self) -> Option<&str> {
        self.material_ref.as_deref()
    }
}

/// Редактируемая полигональная сетка со стабильными ID.
///
/// Инварианты:
/// - ID вершин/рёбер/граней уникальны, монотонны и не переиспользуются.
/// - Каждая грань ссылается только на существующие вершины, не содержит
///   повторов и имеет длину `3..=MAX_FACE_VERTICES`.
/// - Рёбра: канонические неориентированные пары вершин (`a < b`),
///   присутствуют ровно для рёбер, используемых хотя бы одной гранью.
/// - `edge_lookup` и `edge_refcount` согласованы с `edges` и `faces`.
/// - Все координаты/UV/нормали конечны.
#[derive(Clone, Debug, PartialEq)]
pub struct EditableMesh {
    vertices: BTreeMap<VertexId, MeshVertex>,
    edges: BTreeMap<EdgeId, MeshEdge>,
    edge_lookup: BTreeMap<EdgeKey, EdgeId>,
    edge_refcount: BTreeMap<EdgeId, u32>,
    faces: BTreeMap<FaceId, MeshFace>,
    /// Палитра слотов материала; всегда содержит хотя бы один слот.
    material_slots: Vec<MaterialSlot>,
    /// Рёбра, помеченные как UV-швы (авторская разметка для будущей развёртки).
    uv_seams: BTreeSet<EdgeId>,
    next_vertex_id: u32,
    next_face_id: u32,
    next_edge_id: u32,
}

impl Default for EditableMesh {
    fn default() -> Self {
        Self::new()
    }
}

impl EditableMesh {
    #[must_use]
    /// Create an empty mesh with one default material slot and IDs starting at one.
    pub fn new() -> Self {
        let default_slot = MaterialSlot {
            name: DEFAULT_MATERIAL_NAME.to_owned(),
            material_ref: None,
        };
        Self {
            vertices: BTreeMap::new(),
            edges: BTreeMap::new(),
            edge_lookup: BTreeMap::new(),
            edge_refcount: BTreeMap::new(),
            faces: BTreeMap::new(),
            material_slots: vec![default_slot],
            uv_seams: BTreeSet::new(),
            next_vertex_id: 1,
            next_face_id: 1,
            next_edge_id: 1,
        }
    }

    #[must_use]
    /// Number of vertices in the mesh.
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    #[must_use]
    /// Number of derived edges in the mesh.
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    #[must_use]
    /// Number of faces in the mesh.
    pub fn face_count(&self) -> usize {
        self.faces.len()
    }

    /// Iterate vertices in ascending ID order.
    pub fn vertices(&self) -> impl Iterator<Item = (VertexId, &MeshVertex)> {
        self.vertices.iter().map(|(id, vertex)| (*id, vertex))
    }

    /// Iterate edges in ascending ID order.
    pub fn edges(&self) -> impl Iterator<Item = (EdgeId, &MeshEdge)> {
        self.edges.iter().map(|(id, edge)| (*id, edge))
    }

    /// Iterate faces in ascending ID order.
    pub fn faces(&self) -> impl Iterator<Item = (FaceId, &MeshFace)> {
        self.faces.iter().map(|(id, face)| (*id, face))
    }

    #[must_use]
    /// Look up a vertex by identifier.
    pub fn vertex(&self, id: VertexId) -> Option<&MeshVertex> {
        self.vertices.get(&id)
    }

    #[must_use]
    /// Look up a vertex mutably by identifier.
    pub fn vertex_mut(&mut self, id: VertexId) -> Option<&mut MeshVertex> {
        self.vertices.get_mut(&id)
    }

    #[must_use]
    /// Look up an edge by identifier.
    pub fn edge(&self, id: EdgeId) -> Option<&MeshEdge> {
        self.edges.get(&id)
    }

    #[must_use]
    /// Look up a face by identifier.
    pub fn face(&self, id: FaceId) -> Option<&MeshFace> {
        self.faces.get(&id)
    }

    #[must_use]
    /// Whether the vertex exists.
    pub fn has_vertex(&self, id: VertexId) -> bool {
        self.vertices.contains_key(&id)
    }

    #[must_use]
    /// Whether the edge exists.
    pub fn has_edge(&self, id: EdgeId) -> bool {
        self.edges.contains_key(&id)
    }

    #[must_use]
    /// Whether the face exists.
    pub fn has_face(&self, id: FaceId) -> bool {
        self.faces.contains_key(&id)
    }

    #[must_use]
    /// Find the edge connecting two vertices, if any.
    pub fn edge_id_for_vertices(&self, a: VertexId, b: VertexId) -> Option<EdgeId> {
        self.edge_lookup.get(&EdgeKey::new(a, b)).copied()
    }

    fn allocate_vertex_id(&mut self) -> Result<VertexId, MeshEditError> {
        let id = self.next_vertex_id;
        if id == 0 {
            return Err(MeshEditError::InvalidId(
                "счётчик ID вершин повреждён".to_owned(),
            ));
        }
        self.next_vertex_id = next_id(id, "вершина")?;
        Ok(VertexId(id))
    }

    fn allocate_face_id(&mut self) -> Result<FaceId, MeshEditError> {
        let id = self.next_face_id;
        if id == 0 {
            return Err(MeshEditError::InvalidId(
                "счётчик ID граней повреждён".to_owned(),
            ));
        }
        self.next_face_id = next_id(id, "грань")?;
        Ok(FaceId(id))
    }

    fn allocate_edge_id(&mut self) -> Result<EdgeId, MeshEditError> {
        let id = self.next_edge_id;
        if id == 0 {
            return Err(MeshEditError::InvalidId(
                "счётчик ID рёбер повреждён".to_owned(),
            ));
        }
        self.next_edge_id = next_id(id, "ребро")?;
        Ok(EdgeId(id))
    }
    /// Добавляет вершину и возвращает её стабильный ID.
    pub fn add_vertex(&mut self, vertex: MeshVertex) -> Result<VertexId, MeshEditError> {
        ensure_finite_vec3(vertex.position, "позиция вершины")?;
        ensure_finite_vec2(vertex.uv, "UV вершины")?;
        if let Some(normal) = vertex.normal {
            ensure_finite_vec3(normal, "нормаль вершины")?;
        }
        if self.vertices.len() >= MAX_EDIT_VERTICES {
            return Err(MeshEditError::LimitExceeded(format!(
                "число вершин {} >= {MAX_EDIT_VERTICES}",
                self.vertices.len()
            )));
        }
        let id = self.allocate_vertex_id()?;
        let inserted = self.vertices.insert(id, vertex);
        debug_assert!(inserted.is_none(), "stable vertex ID reused");
        Ok(id)
    }

    /// Устанавливает позицию вершины.
    pub fn set_vertex_position(
        &mut self,
        id: VertexId,
        position: [f32; 3],
    ) -> Result<(), MeshEditError> {
        ensure_finite_vec3(position, "позиция вершины")?;
        let vertex = self
            .vertices
            .get_mut(&id)
            .ok_or(MeshEditError::MissingVertex(id))?;
        vertex.position = position;
        Ok(())
    }

    /// Возвращает позицию вершины.
    pub fn vertex_position(&self, id: VertexId) -> Result<[f32; 3], MeshEditError> {
        Ok(self
            .vertices
            .get(&id)
            .ok_or(MeshEditError::MissingVertex(id))?
            .position)
    }

    /// Перемещает вершину на delta.
    pub fn translate_vertex(&mut self, id: VertexId, delta: [f32; 3]) -> Result<(), MeshEditError> {
        ensure_finite_vec3(delta, "смещение вершины")?;
        let vertex = self
            .vertices
            .get_mut(&id)
            .ok_or(MeshEditError::MissingVertex(id))?;
        let mut position = vertex.position;
        for axis in 0..3 {
            position[axis] = checked_add_f32(position[axis], delta[axis], "позиция вершины")?;
        }
        vertex.position = position;
        Ok(())
    }

    /// Удаляет вершину и все инцидентные грани/осиротевшие рёбра.
    /// Возвращает снимок удалённых данных для команды undo.
    pub fn remove_vertex(&mut self, id: VertexId) -> Result<RemovedVertex, MeshEditError> {
        if !self.vertices.contains_key(&id) {
            return Err(MeshEditError::MissingVertex(id));
        }
        let mut snapshot = self.clone();
        let vertex = snapshot
            .vertices
            .remove(&id)
            .ok_or(MeshEditError::MissingVertex(id))?;
        let face_ids: Vec<FaceId> = snapshot
            .faces
            .iter()
            .filter_map(|(face_id, face)| {
                if face.vertices.contains(&id) {
                    Some(*face_id)
                } else {
                    None
                }
            })
            .collect();
        let mut removed_faces = Vec::new();
        let mut removed_edges: Vec<RemovedEdge> = Vec::new();
        for face_id in face_ids {
            if let Some((face, mut edges)) = snapshot.remove_face_internal(face_id)? {
                removed_faces.push((face_id, face));
                removed_edges.append(&mut edges);
            }
        }
        // commit
        *self = snapshot;
        Ok(RemovedVertex {
            id,
            vertex,
            removed_faces,
            removed_edges,
        })
    }
}

/// Снимок удалённого ребра (для восстановления стабильного ID).
#[derive(Clone, Debug, PartialEq)]
pub struct RemovedEdge {
    /// Stable edge identifier.
    pub id: EdgeId,
    /// Removed edge topology.
    pub edge: MeshEdge,
}

/// Снимок удалённой вершины для обратимой команды.
#[derive(Clone, Debug, PartialEq)]
pub struct RemovedVertex {
    /// Stable vertex identifier.
    pub id: VertexId,
    /// Removed vertex attributes.
    pub vertex: MeshVertex,
    /// Faces removed together with the vertex.
    pub removed_faces: Vec<(FaceId, MeshFace)>,
    /// Edges removed together with the vertex.
    pub removed_edges: Vec<RemovedEdge>,
}

/// Снимок удалённой грани для обратимой команды.
#[derive(Clone, Debug, PartialEq)]
pub struct RemovedFace {
    /// Stable face identifier.
    pub id: FaceId,
    /// Removed face definition.
    pub face: MeshFace,
    /// Edges removed together with the face.
    pub removed_edges: Vec<RemovedEdge>,
}

impl EditableMesh {
    fn ensure_face_references_valid(&self, vertices: &[VertexId]) -> Result<(), MeshEditError> {
        validate_face_vertices(vertices)?;
        for vertex_id in vertices {
            if !self.vertices.contains_key(vertex_id) {
                return Err(MeshEditError::MissingVertex(*vertex_id));
            }
        }
        Ok(())
    }

    fn face_edge_keys(face: &MeshFace) -> Vec<EdgeKey> {
        let verts = &face.vertices;
        let mut keys = Vec::new();
        if verts.len() < 2 {
            return keys;
        }
        for index in 0..verts.len() {
            let a = verts[index];
            let b = verts[(index + 1) % verts.len()];
            keys.push(EdgeKey::new(a, b));
        }
        keys
    }

    fn add_face_edges(&mut self, face: &MeshFace) -> Result<(), MeshEditError> {
        let keys = EditableMesh::face_edge_keys(face);
        // First pass: validate limits and ID capacity without mutating state.
        let mut new_edges = 0usize;
        for key in &keys {
            if let Some(edge_id) = self.edge_lookup.get(key).copied() {
                let count = self.edge_refcount.get(&edge_id).copied().unwrap_or(0);
                count
                    .checked_add(1)
                    .ok_or_else(|| MeshEditError::Overflow("refcount".to_owned()))?;
            } else {
                new_edges += 1;
            }
        }
        if new_edges > 0 {
            let total = self
                .edges
                .len()
                .checked_add(new_edges)
                .ok_or_else(|| MeshEditError::Overflow("edge count".to_owned()))?;
            if total > MAX_EDIT_EDGES {
                return Err(MeshEditError::LimitExceeded(format!(
                    "edge limit {total} > {MAX_EDIT_EDGES}"
                )));
            }
            let max_needed = u64::from(self.next_edge_id) + (new_edges as u64) - 1;
            if self.next_edge_id == 0 || max_needed > u64::from(MAX_STABLE_ID) {
                return Err(MeshEditError::IdExhausted("edge".to_owned()));
            }
        }
        // Second pass: apply (all checks passed).
        for key in keys {
            if let Some(edge_id) = self.edge_lookup.get(&key).copied() {
                let count = self.edge_refcount.entry(edge_id).or_insert(0);
                *count = count
                    .checked_add(1)
                    .ok_or_else(|| MeshEditError::Overflow("refcount".to_owned()))?;
            } else {
                let edge_id = self.allocate_edge_id()?;
                let edge = MeshEdge { a: key.a, b: key.b };
                self.edge_lookup.insert(key, edge_id);
                self.edges.insert(edge_id, edge);
                self.edge_refcount.insert(edge_id, 1);
            }
        }
        Ok(())
    }

    fn remove_face_edges(&mut self, face: &MeshFace) -> Result<Vec<RemovedEdge>, MeshEditError> {
        let keys = EditableMesh::face_edge_keys(face);
        let mut removed_edges = Vec::new();
        for key in keys {
            let Some(edge_id) = self.edge_lookup.get(&key).copied() else {
                return Err(MeshEditError::InvalidMesh(format!(
                    "отсутствует ребро для пары {}-{}",
                    key.a, key.b
                )));
            };
            let count = self.edge_refcount.get(&edge_id).copied().ok_or_else(|| {
                MeshEditError::InvalidMesh("отсутствует счётчик ребра".to_owned())
            })?;
            if count == 0 {
                return Err(MeshEditError::InvalidMesh(
                    "нулевой счётчик ссылок ребра".to_owned(),
                ));
            }
            if count == 1 {
                self.edge_refcount.remove(&edge_id);
                self.edge_lookup.remove(&key);
                self.uv_seams.remove(&edge_id);
                let edge = self.edges.remove(&edge_id).ok_or_else(|| {
                    MeshEditError::InvalidMesh("ребро отсутствует в таблице рёбер".to_owned())
                })?;
                removed_edges.push(RemovedEdge { id: edge_id, edge });
            } else {
                self.edge_refcount.insert(edge_id, count - 1);
            }
        }
        Ok(removed_edges)
    }

    fn remove_face_internal(
        &mut self,
        id: FaceId,
    ) -> Result<Option<(MeshFace, Vec<RemovedEdge>)>, MeshEditError> {
        let Some(face) = self.faces.remove(&id) else {
            return Ok(None);
        };
        let removed_edges = self.remove_face_edges(&face)?;
        Ok(Some((face, removed_edges)))
    }
    /// Добавляет грань (полигон). Вершины должны существовать.
    fn add_face_in_place(&mut self, vertices: Vec<VertexId>) -> Result<FaceId, MeshEditError> {
        self.add_face_in_place_with_material(vertices, 0)
    }

    /// Добавляет грань с указанным индексом слота материала.
    fn add_face_in_place_with_material(
        &mut self,
        vertices: Vec<VertexId>,
        material_index: u32,
    ) -> Result<FaceId, MeshEditError> {
        if material_index as usize >= self.material_slots.len() {
            return Err(MeshEditError::InvalidMesh(format!(
                "индекс материала {material_index} вне диапазона 0..{}",
                self.material_slots.len()
            )));
        }
        let face = MeshFace::with_material(vertices, material_index)?;
        self.ensure_face_references_valid(face.vertices())?;
        if self.faces.len() >= MAX_EDIT_FACES {
            return Err(MeshEditError::LimitExceeded(format!(
                "face limit {} >= {MAX_EDIT_FACES}",
                self.faces.len()
            )));
        }
        let id = self.allocate_face_id()?;
        self.add_face_edges(&face)?;
        self.faces.insert(id, face);
        Ok(id)
    }

    /// Заменяет вершины существующей грани, сохраняя её `FaceId` и материал.
    ///
    /// Рёбра пересчитываются согласованно: старые рёбра декрементируются,
    /// новые добавляются; осиротевшие рёбра и связанные с ними UV-швы
    /// удаляются через общий путь [`Self::remove_face_edges`].
    fn replace_face_vertices(
        &mut self,
        face_id: FaceId,
        vertices: Vec<VertexId>,
    ) -> Result<(), MeshEditError> {
        let mut snapshot = self.clone();
        let old_face = snapshot
            .faces
            .get(&face_id)
            .ok_or(MeshEditError::MissingFace(face_id))?
            .clone();
        validate_face_vertices(&vertices)?;
        snapshot.ensure_face_references_valid(&vertices)?;
        snapshot.remove_face_edges(&old_face)?;
        {
            let face = snapshot
                .faces
                .get_mut(&face_id)
                .ok_or(MeshEditError::MissingFace(face_id))?;
            face.vertices = vertices;
        }
        let new_face = snapshot
            .faces
            .get(&face_id)
            .ok_or(MeshEditError::MissingFace(face_id))?
            .clone();
        snapshot.add_face_edges(&new_face)?;
        *self = snapshot;
        Ok(())
    }

    /// Adds a polygon face. Vertices must exist.
    pub fn add_face(&mut self, vertices: Vec<VertexId>) -> Result<FaceId, MeshEditError> {
        let mut snapshot = self.clone();
        let id = snapshot.add_face_in_place(vertices)?;
        *self = snapshot;
        Ok(id)
    }

    /// Добавляет треугольную грань.
    pub fn add_triangle(
        &mut self,
        a: VertexId,
        b: VertexId,
        c: VertexId,
    ) -> Result<FaceId, MeshEditError> {
        self.add_face(vec![a, b, c])
    }

    /// Добавляет четырёхугольную грань (хранится как один полигон; при
    /// экспорте в `MeshAsset` триангулируется веером).
    pub fn add_quad(
        &mut self,
        a: VertexId,
        b: VertexId,
        c: VertexId,
        d: VertexId,
    ) -> Result<FaceId, MeshEditError> {
        self.add_face(vec![a, b, c, d])
    }

    /// Удаляет грань и осиротевшие рёбра.
    pub fn remove_face(&mut self, id: FaceId) -> Result<RemovedFace, MeshEditError> {
        if !self.faces.contains_key(&id) {
            return Err(MeshEditError::MissingFace(id));
        }
        let mut snapshot = self.clone();
        let (face, removed_edges) = snapshot
            .remove_face_internal(id)?
            .ok_or(MeshEditError::MissingFace(id))?;
        *self = snapshot;
        Ok(RemovedFace {
            id,
            face,
            removed_edges,
        })
    }
}

/// Явные коэффициенты масштаба (включая неравномерный). Не подменяется мотором.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scale3 {
    /// Per-axis scale factors.
    pub factors: [f32; 3],
}

impl Scale3 {
    /// Validate finite non-zero scale factors.
    pub fn new(factors: [f32; 3]) -> Result<Self, MeshEditError> {
        for (axis, value) in factors.iter().copied().enumerate() {
            ensure_finite_f32(value, "коэффициент масштаба")?;
            if value.abs() <= f32::EPSILON {
                return Err(MeshEditError::InvalidVertex(format!(
                    "коэффициент масштаба по оси {axis} слишком близок к нулю"
                )));
            }
        }
        Ok(Self { factors })
    }

    #[must_use]
    /// Create a uniform scale with the same factor on all axes.
    pub const fn uniform(value: f32) -> Self {
        Self {
            factors: [value, value, value],
        }
    }
}

fn rotate_normal_by_motor(motor: &Motor, normal: [f32; 3]) -> Result<[f32; 3], MeshEditError> {
    let rotated = motor.transform_direction(normal)?;
    let len_sq = f64::from(rotated[0]) * f64::from(rotated[0])
        + f64::from(rotated[1]) * f64::from(rotated[1])
        + f64::from(rotated[2]) * f64::from(rotated[2]);
    let len = len_sq.sqrt();
    if !len.is_finite() || len <= f64::from(crate::ga::EPSILON) {
        return Err(MeshEditError::Ga(GaError::DegenerateNorm));
    }
    let mut out = [0.0f32; 3];
    for (index, component) in rotated.into_iter().enumerate() {
        let value = f64::from(component) / len;
        if !value.is_finite() || value.abs() > f64::from(f32::MAX) {
            return Err(MeshEditError::Overflow("нормаль вершины".to_owned()));
        }
        out[index] = value as f32;
    }
    Ok(out)
}

fn scale_normal(normal: [f32; 3], scale: Scale3) -> Result<[f32; 3], MeshEditError> {
    // Inverse-scale for axis-aligned non-uniform scale.
    let mut scaled = [0.0f64; 3];
    for axis in 0..3 {
        let denom = f64::from(scale.factors[axis]);
        if denom.abs() <= f64::from(f32::EPSILON) {
            return Err(MeshEditError::InvalidVertex(
                "коэффициент масштаба слишком близок к нулю".to_owned(),
            ));
        }
        scaled[axis] = f64::from(normal[axis]) / denom;
    }
    let len_sq = scaled[0] * scaled[0] + scaled[1] * scaled[1] + scaled[2] * scaled[2];
    let len = len_sq.sqrt();
    if !len.is_finite() || len <= f64::from(crate::ga::EPSILON) {
        return Err(MeshEditError::Ga(GaError::DegenerateNorm));
    }
    let mut out = [0.0f32; 3];
    for axis in 0..3 {
        let value = scaled[axis] / len;
        if !value.is_finite() || value.abs() > f64::from(f32::MAX) {
            return Err(MeshEditError::Overflow("нормаль вершины".to_owned()));
        }
        out[axis] = value as f32;
    }
    Ok(out)
}

impl EditableMesh {
    /// Применяет жёсткую трансформацию мотора к вершинам.
    pub fn transform_vertices_rigid(
        &mut self,
        vertex_ids: &[VertexId],
        motor: &Motor,
    ) -> Result<(), MeshEditError> {
        self.validate_vertex_ids(vertex_ids)?;
        // Compute first (transactional).
        let mut updates: Vec<(VertexId, [f32; 3], Option<[f32; 3]>)> = Vec::new();
        updates
            .try_reserve(vertex_ids.len())
            .map_err(|_| MeshEditError::LimitExceeded("буфер трансформации".to_owned()))?;
        for &id in vertex_ids {
            let vertex = self
                .vertices
                .get(&id)
                .ok_or(MeshEditError::MissingVertex(id))?;
            let position = motor.apply_point(vertex.position)?;
            let normal = match vertex.normal {
                Some(normal) => Some(rotate_normal_by_motor(motor, normal)?),
                None => None,
            };
            updates.push((id, position, normal));
        }
        // Commit.
        for (id, position, normal) in updates {
            if let Some(vertex) = self.vertices.get_mut(&id) {
                vertex.position = position;
                if let Some(normal) = normal {
                    vertex.normal = Some(normal);
                }
            }
        }
        Ok(())
    }

    /// Перемещает вершины на смещение.
    pub fn translate_vertices(
        &mut self,
        vertex_ids: &[VertexId],
        delta: [f32; 3],
    ) -> Result<(), MeshEditError> {
        ensure_finite_vec3(delta, "смещение")?;
        self.validate_vertex_ids(vertex_ids)?;
        let mut updates: Vec<(VertexId, [f32; 3])> = Vec::new();
        updates
            .try_reserve(vertex_ids.len())
            .map_err(|_| MeshEditError::LimitExceeded("буфер трансформации".to_owned()))?;
        for &id in vertex_ids {
            let vertex = self
                .vertices
                .get(&id)
                .ok_or(MeshEditError::MissingVertex(id))?;
            let mut position = vertex.position;
            for axis in 0..3 {
                position[axis] = checked_add_f32(position[axis], delta[axis], "позиция вершины")?;
            }
            updates.push((id, position));
        }
        for (id, position) in updates {
            if let Some(vertex) = self.vertices.get_mut(&id) {
                vertex.position = position;
            }
        }
        Ok(())
    }

    /// Поворачивает вершины вокруг оси, проходящей через pivot.
    pub fn rotate_vertices(
        &mut self,
        vertex_ids: &[VertexId],
        axis: [f32; 3],
        angle_radians: f32,
        pivot: [f32; 3],
    ) -> Result<(), MeshEditError> {
        ensure_finite_vec3(axis, "ось поворота")?;
        ensure_finite_f32(angle_radians, "угол поворота")?;
        ensure_finite_vec3(pivot, "центр поворота")?;
        self.validate_vertex_ids(vertex_ids)?;
        let to_origin = Motor::translation(-pivot[0], -pivot[1], -pivot[2])?;
        let rotation = Motor::rotation(axis, angle_radians)?;
        let back = Motor::translation(pivot[0], pivot[1], pivot[2])?;
        // compose: back * rotation * to_origin (apply to_origin first)
        let motor = back.compose(&rotation.compose(&to_origin)?)?;
        // Use rigid transform but note: normal rotation should use rotation only, not translation.
        // transform_direction ignores translation anyway (per Motor docs), so using full motor is fine.
        self.transform_vertices_rigid(vertex_ids, &motor)
    }

    /// Масштабирует вершины вокруг pivot с явными коэффициентами (non-uniform).
    pub fn scale_vertices(
        &mut self,
        vertex_ids: &[VertexId],
        scale: Scale3,
        pivot: [f32; 3],
    ) -> Result<(), MeshEditError> {
        ensure_finite_vec3(pivot, "центр масштаба")?;
        // validate scale (Scale3::new already did, but be safe)
        for (axis, value) in scale.factors.iter().copied().enumerate() {
            ensure_finite_f32(value, "коэффициент масштаба")?;
            if value.abs() <= f32::EPSILON {
                return Err(MeshEditError::InvalidVertex(format!(
                    "коэффициент масштаба по оси {axis} слишком близок к нулю"
                )));
            }
        }
        self.validate_vertex_ids(vertex_ids)?;
        let mut updates: Vec<(VertexId, [f32; 3], Option<[f32; 3]>)> = Vec::new();
        updates
            .try_reserve(vertex_ids.len())
            .map_err(|_| MeshEditError::LimitExceeded("буфер трансформации".to_owned()))?;
        for &id in vertex_ids {
            let vertex = self
                .vertices
                .get(&id)
                .ok_or(MeshEditError::MissingVertex(id))?;
            let mut position = [0.0f32; 3];
            for axis in 0..3 {
                let relative = checked_add_f32(
                    vertex.position[axis],
                    -pivot[axis],
                    "позиция вершины относительно центра",
                )?;
                let scaled = checked_mul_f32(relative, scale.factors[axis], "масштаб позиции")?;
                position[axis] = checked_add_f32(pivot[axis], scaled, "позиция вершины")?;
            }
            let normal = match vertex.normal {
                Some(normal) => Some(scale_normal(normal, scale)?),
                None => None,
            };
            updates.push((id, position, normal));
        }
        for (id, position, normal) in updates {
            if let Some(vertex) = self.vertices.get_mut(&id) {
                vertex.position = position;
                if let Some(normal) = normal {
                    vertex.normal = Some(normal);
                }
            }
        }
        Ok(())
    }

    fn validate_vertex_ids(&self, vertex_ids: &[VertexId]) -> Result<(), MeshEditError> {
        if vertex_ids.len() > MAX_COMMAND_VERTICES {
            return Err(MeshEditError::LimitExceeded(format!(
                "число вершин в команде {} > {MAX_COMMAND_VERTICES}",
                vertex_ids.len()
            )));
        }
        let mut seen = BTreeSet::new();
        for &id in vertex_ids {
            if !seen.insert(id) {
                return Err(MeshEditError::DuplicateId(format!(
                    "вершина {id} повторяется в списке"
                )));
            }
            if !self.vertices.contains_key(&id) {
                return Err(MeshEditError::MissingVertex(id));
            }
        }
        Ok(())
    }
    /// Строит редактируемую сетку из `MeshAsset`.
    ///
    /// Вершины получают стабильные ID в порядке исходного массива (1..=N).
    /// Индексы интерпретируются как треугольники (каждые 3 индекса = грань).
    /// Хвост неполного треугольника отклоняется.
    pub fn from_mesh_asset(asset: &MeshAsset) -> Result<Self, MeshEditError> {
        if asset.vertices.len() > MAX_EDIT_VERTICES {
            return Err(MeshEditError::LimitExceeded(format!(
                "число вершин {} > {MAX_EDIT_VERTICES}",
                asset.vertices.len()
            )));
        }
        if asset.indices.len() > crate::assets::MAX_MESH_INDICES {
            return Err(MeshEditError::LimitExceeded(format!(
                "число индексов {} > {}",
                asset.indices.len(),
                crate::assets::MAX_MESH_INDICES
            )));
        }
        if asset.indices.len() % 3 != 0 {
            return Err(MeshEditError::InvalidMesh(
                "индексы MeshAsset должны образовывать полные треугольники".to_owned(),
            ));
        }
        let face_count = asset.indices.len() / 3;
        if face_count > MAX_EDIT_FACES {
            return Err(MeshEditError::LimitExceeded(format!(
                "число граней {face_count} > {MAX_EDIT_FACES}"
            )));
        }
        let normals = asset.normals();
        if let Some(normals) = normals {
            if normals.len() != asset.vertices.len() {
                return Err(MeshEditError::InvalidMesh(
                    "число нормалей не совпадает с числом вершин".to_owned(),
                ));
            }
        }
        // Validate vertex data explicitly (MeshAsset should already be valid).
        for (index, vertex) in asset.vertices.iter().enumerate() {
            ensure_finite_vec3(vertex.position, "позиция вершины")?;
            ensure_finite_vec2(vertex.uv, "UV вершины")?;
            if let Some(normals) = normals {
                ensure_finite_vec3(normals[index], "нормаль вершины")?;
            }
        }

        let mut mesh = Self::new();
        let mut id_map: Vec<VertexId> = Vec::new();
        id_map
            .try_reserve(asset.vertices.len())
            .map_err(|_| MeshEditError::LimitExceeded("карта вершин".to_owned()))?;
        for (index, vertex) in asset.vertices.iter().enumerate() {
            let normal = normals.map(|items| items[index]);
            let vertex = MeshVertex::new(vertex.position, vertex.uv, normal)?;
            let id = mesh.allocate_vertex_id()?;
            mesh.vertices.insert(id, vertex);
            id_map.push(id);
        }

        for triangle in asset.indices.chunks_exact(3) {
            let mut face_vertices = Vec::with_capacity(3);
            for &index in triangle {
                let idx = usize::try_from(index).map_err(|_| {
                    MeshEditError::InvalidMesh("индекс вершины вне диапазона usize".to_owned())
                })?;
                let vertex_id = id_map.get(idx).copied().ok_or_else(|| {
                    MeshEditError::InvalidMesh(format!(
                        "индекс вершины {index} вне диапазона 0..{}",
                        asset.vertices.len()
                    ))
                })?;
                face_vertices.push(vertex_id);
            }
            let face = MeshFace::new(face_vertices)?;
            // Vertices are known-valid; check limits/edges directly.
            if mesh.faces.len() >= MAX_EDIT_FACES {
                return Err(MeshEditError::LimitExceeded(format!(
                    "число граней {} >= {MAX_EDIT_FACES}",
                    mesh.faces.len()
                )));
            }
            let id = mesh.allocate_face_id()?;
            mesh.add_face_edges(&face)?;
            mesh.faces.insert(id, face);
        }

        mesh.validate_invariants()?;
        Ok(mesh)
    }

    /// Экспортирует сетку в `MeshAsset`.
    ///
    /// Грани триангулируются веером от первой вершины. Порядок вершин/граней
    /// детерминирован (по возрастанию стабильных ID). Нормали экспортируются,
    /// только если они заданы у всех вершин; если нормалей нет ни у одной,
    /// экспорт без нормалей; смешанное состояние отклоняется.
    pub fn to_mesh_asset(&self) -> Result<MeshAsset, MeshEditError> {
        self.validate_invariants()?;

        let vertex_count = self.vertices.len();
        if vertex_count > crate::assets::MAX_MESH_VERTICES {
            return Err(MeshEditError::LimitExceeded(format!(
                "число вершин {vertex_count} > {}",
                crate::assets::MAX_MESH_VERTICES
            )));
        }

        let mut vertices: Vec<Vertex3> = Vec::new();
        vertices
            .try_reserve(vertex_count)
            .map_err(|_| MeshEditError::LimitExceeded("буфер вершин".to_owned()))?;
        let mut normals: Vec<[f32; 3]> = Vec::new();
        normals
            .try_reserve(vertex_count)
            .map_err(|_| MeshEditError::LimitExceeded("буфер нормалей".to_owned()))?;
        let mut index_by_id: BTreeMap<VertexId, u32> = BTreeMap::new();

        let mut has_normal = false;
        let mut has_missing_normal = false;
        for (index, (id, vertex)) in self.vertices.iter().enumerate() {
            let idx = u32::try_from(index)
                .map_err(|_| MeshEditError::Overflow("индекс вершины MeshAsset".to_owned()))?;
            index_by_id.insert(*id, idx);
            vertices.push(Vertex3::new(vertex.position, vertex.uv));
            if let Some(normal) = vertex.normal {
                has_normal = true;
                normals.push(normal);
            } else {
                has_missing_normal = true;
                normals.push([0.0, 0.0, 0.0]);
            }
        }
        if has_normal && has_missing_normal {
            return Err(MeshEditError::InvalidMesh(
                "смешанное наличие нормалей: задайте нормали у всех вершин или ни у одной"
                    .to_owned(),
            ));
        }

        let mut indices: Vec<u32> = Vec::new();
        for face in self.faces.values() {
            let verts = face.vertices();
            if verts.len() < 3 {
                return Err(MeshEditError::InvalidFace(
                    "грань содержит менее 3 вершин".to_owned(),
                ));
            }
            // Fan triangulation.
            let first = *index_by_id.get(&verts[0]).ok_or_else(|| {
                MeshEditError::InvalidMesh("грань ссылается на отсутствующую вершину".to_owned())
            })?;
            for i in 1..(verts.len() - 1) {
                let second = *index_by_id.get(&verts[i]).ok_or_else(|| {
                    MeshEditError::InvalidMesh(
                        "грань ссылается на отсутствующую вершину".to_owned(),
                    )
                })?;
                let third = *index_by_id.get(&verts[i + 1]).ok_or_else(|| {
                    MeshEditError::InvalidMesh(
                        "грань ссылается на отсутствующую вершину".to_owned(),
                    )
                })?;
                if indices.len().saturating_add(3) > crate::assets::MAX_MESH_INDICES {
                    return Err(MeshEditError::LimitExceeded(format!(
                        "число индексов превышает {}",
                        crate::assets::MAX_MESH_INDICES
                    )));
                }
                indices.push(first);
                indices.push(second);
                indices.push(third);
            }
        }

        let mut mesh = MeshAsset::new(vertices, indices)?;
        if has_normal && !has_missing_normal {
            mesh = mesh.with_normals(normals)?;
        }
        Ok(mesh)
    }
    fn selected_face_set(&self, face_ids: &[FaceId]) -> Result<BTreeSet<FaceId>, MeshEditError> {
        validate_id_list_faces(face_ids)?;
        let mut selected: BTreeSet<FaceId> = BTreeSet::new();
        for &id in face_ids {
            if !self.faces.contains_key(&id) {
                return Err(MeshEditError::MissingFace(id));
            }
            selected.insert(id);
        }
        Ok(selected)
    }

    fn extrude_offsets(
        &self,
        selected: &BTreeSet<FaceId>,
        distance: f32,
        direction: Option<[f32; 3]>,
    ) -> Result<BTreeMap<VertexId, [f32; 3]>, MeshEditError> {
        let mut vertex_offset: BTreeMap<VertexId, [f32; 3]> = BTreeMap::new();
        if let Some(offset) = direction {
            for &face_id in selected {
                let face = self
                    .faces
                    .get(&face_id)
                    .ok_or(MeshEditError::MissingFace(face_id))?;
                for &vid in face.vertices() {
                    vertex_offset.entry(vid).or_insert(offset);
                }
            }
            return Ok(vertex_offset);
        }
        let mut accum: BTreeMap<VertexId, [f64; 3]> = BTreeMap::new();
        for &face_id in selected {
            let face = self
                .faces
                .get(&face_id)
                .ok_or(MeshEditError::MissingFace(face_id))?
                .clone();
            let normal = face_normal(self, &face)?;
            for &vid in face.vertices() {
                let entry = accum.entry(vid).or_insert([0.0, 0.0, 0.0]);
                entry[0] += f64::from(normal[0]);
                entry[1] += f64::from(normal[1]);
                entry[2] += f64::from(normal[2]);
            }
        }
        for (vid, acc) in accum {
            let normal = normalize_vec3_f64(acc, "extrude vertex normal")?;
            let offset = vec3_scale(normal, distance, "extrude offset")?;
            vertex_offset.insert(vid, offset);
        }
        Ok(vertex_offset)
    }

    fn selected_boundary_edges(
        &self,
        selected: &BTreeSet<FaceId>,
    ) -> Result<Vec<(VertexId, VertexId)>, MeshEditError> {
        let mut edge_use_count: BTreeMap<EdgeKey, u32> = BTreeMap::new();
        for &face_id in selected {
            let face = self
                .faces
                .get(&face_id)
                .ok_or(MeshEditError::MissingFace(face_id))?;
            let verts = face.vertices();
            for index in 0..verts.len() {
                let a = verts[index];
                let b = verts[(index + 1) % verts.len()];
                let key = EdgeKey::new(a, b);
                let count = edge_use_count.entry(key).or_insert(0);
                *count = count
                    .checked_add(1)
                    .ok_or_else(|| MeshEditError::Overflow("edge use count".to_owned()))?;
            }
        }
        let mut boundary_edges: Vec<(VertexId, VertexId)> = Vec::new();
        let mut seen_boundary: BTreeSet<EdgeKey> = BTreeSet::new();
        for &face_id in selected {
            let face = self
                .faces
                .get(&face_id)
                .ok_or(MeshEditError::MissingFace(face_id))?;
            let verts = face.vertices();
            for index in 0..verts.len() {
                let a = verts[index];
                let b = verts[(index + 1) % verts.len()];
                let key = EdgeKey::new(a, b);
                if edge_use_count.get(&key).copied().unwrap_or(0) == 1 && seen_boundary.insert(key)
                {
                    boundary_edges.push((a, b));
                }
            }
        }
        Ok(boundary_edges)
    }

    /// Extrude selected faces as a region. Original faces are replaced by cap faces
    /// offset by normal/direction, and side walls are created only on region boundary.
    pub fn extrude_faces(
        &mut self,
        face_ids: &[FaceId],
        distance: f32,
        direction: Option<[f32; 3]>,
    ) -> Result<(), MeshEditError> {
        validate_id_list_faces(face_ids)?;
        ensure_finite_f32(distance, "extrude distance")?;
        if let Some(dir) = direction {
            ensure_finite_vec3(dir, "extrude direction")?;
        }
        let selected = self.selected_face_set(face_ids)?;
        let vertex_offset = self.extrude_offsets(&selected, distance, direction)?;
        let new_vertex_count = vertex_offset.len();
        let total_vertices = self
            .vertices
            .len()
            .checked_add(new_vertex_count)
            .ok_or_else(|| MeshEditError::Overflow("vertex count".to_owned()))?;
        if total_vertices > MAX_EDIT_VERTICES {
            return Err(MeshEditError::LimitExceeded(format!(
                "extrude would exceed MAX_EDIT_VERTICES: {total_vertices}"
            )));
        }
        let boundary_edges = self.selected_boundary_edges(&selected)?;
        let total_faces = self
            .faces
            .len()
            .checked_add(boundary_edges.len())
            .ok_or_else(|| MeshEditError::Overflow("face count".to_owned()))?;
        if total_faces > MAX_EDIT_FACES {
            return Err(MeshEditError::LimitExceeded(format!(
                "extrude would exceed MAX_EDIT_FACES: {total_faces}"
            )));
        }

        let mut snapshot = self.clone();
        let mut original_faces: Vec<(FaceId, MeshFace)> = Vec::new();
        for &face_id in &selected {
            let (face, _removed_edges) = snapshot
                .remove_face_internal(face_id)?
                .ok_or(MeshEditError::MissingFace(face_id))?;
            original_faces.push((face_id, face));
        }

        let mut cap_vertex: BTreeMap<VertexId, VertexId> = BTreeMap::new();
        for (&old_vid, &offset) in &vertex_offset {
            let old_vertex = snapshot
                .vertices
                .get(&old_vid)
                .ok_or(MeshEditError::MissingVertex(old_vid))?
                .clone();
            let new_pos = vec3_add(old_vertex.position, offset, "extrude vertex position")?;
            let new_normal = normalize_optional_normal(old_vertex.normal)?;
            let new_vertex = MeshVertex::new(new_pos, old_vertex.uv, new_normal)?;
            let new_id = snapshot.add_vertex(new_vertex)?;
            cap_vertex.insert(old_vid, new_id);
        }

        // Material of the selected owner of each region-boundary edge, so side
        // walls inherit the material of the face they grow from.
        let mut boundary_material: BTreeMap<EdgeKey, u32> = BTreeMap::new();
        for &face_id in &selected {
            let face = self
                .faces
                .get(&face_id)
                .ok_or(MeshEditError::MissingFace(face_id))?;
            let material = face.material_index;
            for key in EditableMesh::face_edge_keys(face) {
                boundary_material.entry(key).or_insert(material);
            }
        }

        for (_old_face_id, face) in &original_faces {
            let mut new_verts: Vec<VertexId> = Vec::new();
            new_verts
                .try_reserve(face.vertices().len())
                .map_err(|_| MeshEditError::LimitExceeded("cap face vertices".to_owned()))?;
            for &old_vid in face.vertices() {
                let new_vid = cap_vertex.get(&old_vid).copied().ok_or_else(|| {
                    MeshEditError::InvalidMesh("missing cap vertex mapping".to_owned())
                })?;
                new_verts.push(new_vid);
            }
            snapshot.add_face_in_place_with_material(new_verts, face.material_index)?;
        }

        for (a, b) in &boundary_edges {
            let a2 = cap_vertex
                .get(a)
                .copied()
                .ok_or_else(|| MeshEditError::InvalidMesh("missing cap vertex".to_owned()))?;
            let b2 = cap_vertex
                .get(b)
                .copied()
                .ok_or_else(|| MeshEditError::InvalidMesh("missing cap vertex".to_owned()))?;
            let material = boundary_material
                .get(&EdgeKey::new(*a, *b))
                .copied()
                .unwrap_or(0);
            snapshot.add_face_in_place_with_material(vec![*a, *b, b2, a2], material)?;
        }

        snapshot.validate_invariants()?;
        *self = snapshot;
        Ok(())
    }

    /// Inset selected faces: creates an inner face and side ring faces.
    pub fn inset_faces(
        &mut self,
        face_ids: &[FaceId],
        thickness: f32,
        depth: f32,
    ) -> Result<(), MeshEditError> {
        validate_id_list_faces(face_ids)?;
        ensure_finite_f32(thickness, "inset thickness")?;
        ensure_finite_f32(depth, "inset depth")?;
        if !(0.0..=1.0).contains(&thickness) {
            return Err(MeshEditError::InvalidMesh(
                "inset thickness must be in [0.0, 1.0]".to_owned(),
            ));
        }
        let selected = self.selected_face_set(face_ids)?;

        // Preflight limits: each face adds N vertices and N+1 faces (replace 1 with 1+N).
        let mut new_vertices_total: usize = 0;
        let mut new_faces_total: usize = 0;
        for &face_id in &selected {
            let face = self
                .faces
                .get(&face_id)
                .ok_or(MeshEditError::MissingFace(face_id))?;
            let n = face.vertices().len();
            new_vertices_total = new_vertices_total
                .checked_add(n)
                .ok_or_else(|| MeshEditError::Overflow("inset vertices".to_owned()))?;
            new_faces_total = new_faces_total
                .checked_add(n)
                .ok_or_else(|| MeshEditError::Overflow("inset faces".to_owned()))?;
        }
        let total_vertices = self
            .vertices
            .len()
            .checked_add(new_vertices_total)
            .ok_or_else(|| MeshEditError::Overflow("vertex count".to_owned()))?;
        if total_vertices > MAX_EDIT_VERTICES {
            return Err(MeshEditError::LimitExceeded(format!(
                "inset would exceed MAX_EDIT_VERTICES: {total_vertices}"
            )));
        }
        let total_faces = self
            .faces
            .len()
            .checked_add(new_faces_total)
            .ok_or_else(|| MeshEditError::Overflow("face count".to_owned()))?;
        if total_faces > MAX_EDIT_FACES {
            return Err(MeshEditError::LimitExceeded(format!(
                "inset would exceed MAX_EDIT_FACES: {total_faces}"
            )));
        }

        let mut snapshot = self.clone();
        for &face_id in &selected {
            let (face, _removed_edges) = snapshot
                .remove_face_internal(face_id)?
                .ok_or(MeshEditError::MissingFace(face_id))?;
            let positions = face_positions(&snapshot, &face)?;
            let centroid = polygon_centroid(&positions)?;
            let normal = polygon_normal(&positions, "inset face normal")?;
            let mut inner_ids: Vec<VertexId> = Vec::new();
            inner_ids
                .try_reserve(face.vertices().len())
                .map_err(|_| MeshEditError::LimitExceeded("inset inner vertices".to_owned()))?;
            for (index, &old_vid) in face.vertices().iter().enumerate() {
                let old_vertex = snapshot
                    .vertices
                    .get(&old_vid)
                    .ok_or(MeshEditError::MissingVertex(old_vid))?
                    .clone();
                let p = positions[index];
                // p' = centroid + (p-centroid)*(1-thickness) + normal*depth
                let rel = vec3_sub(p, centroid, "inset relative position")?;
                let scale = 1.0f32 - thickness;
                let scaled = vec3_scale(rel, scale, "inset scale")?;
                let base = vec3_add(centroid, scaled, "inset base position")?;
                let depth_offset = vec3_scale(normal, depth, "inset depth")?;
                let new_pos = vec3_add(base, depth_offset, "inset position")?;
                let new_normal = normalize_optional_normal(old_vertex.normal)?;
                let new_vertex = MeshVertex::new(new_pos, old_vertex.uv, new_normal)?;
                let new_id = snapshot.add_vertex(new_vertex)?;
                inner_ids.push(new_id);
            }
            // Validate no degenerate duplicate positions in inner ring
            for i in 0..inner_ids.len() {
                for j in (i + 1)..inner_ids.len() {
                    let pi = snapshot.vertex_position(inner_ids[i])?;
                    let pj = snapshot.vertex_position(inner_ids[j])?;
                    if pi == pj {
                        return Err(MeshEditError::InvalidFace(
                            "inset produced degenerate duplicate vertex positions".to_owned(),
                        ));
                    }
                }
            }
            // inner face keeps same winding and material
            snapshot.add_face_in_place_with_material(inner_ids.clone(), face.material_index)?;
            // side faces inherit the source material
            let verts = face.vertices();
            for index in 0..verts.len() {
                let a = verts[index];
                let b = verts[(index + 1) % verts.len()];
                let b2 = inner_ids[(index + 1) % verts.len()];
                let a2 = inner_ids[index];
                snapshot
                    .add_face_in_place_with_material(vec![a, b, b2, a2], face.material_index)?;
            }
        }
        snapshot.validate_invariants()?;
        *self = snapshot;
        Ok(())
    }

    /// Split an edge by inserting a vertex at parameter t in (0, 1).
    pub fn split_edge(&mut self, edge_id: EdgeId, t: f32) -> Result<VertexId, MeshEditError> {
        if edge_id.0 == 0 {
            return Err(MeshEditError::InvalidId("edge ID must not be 0".to_owned()));
        }
        ensure_finite_f32(t, "split edge t")?;
        if t <= 0.0 || t >= 1.0 {
            return Err(MeshEditError::InvalidMesh(
                "split edge t must be in (0.0, 1.0)".to_owned(),
            ));
        }
        let edge = *self
            .edges
            .get(&edge_id)
            .ok_or(MeshEditError::MissingEdge(edge_id))?;
        let va = self
            .vertices
            .get(&edge.a)
            .ok_or(MeshEditError::MissingVertex(edge.a))?
            .clone();
        let vb = self
            .vertices
            .get(&edge.b)
            .ok_or(MeshEditError::MissingVertex(edge.b))?
            .clone();
        let new_vertex = interpolate_vertex_attributes(&va, &vb, t)?;
        let was_seam = self.uv_seams.contains(&edge_id);
        if self
            .vertices
            .len()
            .checked_add(1)
            .ok_or_else(|| MeshEditError::Overflow("vertex count".to_owned()))?
            > MAX_EDIT_VERTICES
        {
            return Err(MeshEditError::LimitExceeded(
                "split_edge would exceed MAX_EDIT_VERTICES".to_owned(),
            ));
        }

        let mut snapshot = self.clone();
        let new_id = snapshot.add_vertex(new_vertex)?;

        let affected_faces: Vec<(FaceId, MeshFace)> = snapshot
            .faces
            .iter()
            .filter_map(|(fid, face)| {
                let verts = face.vertices();
                let has = verts.windows(2).any(|w| {
                    (w[0] == edge.a && w[1] == edge.b) || (w[0] == edge.b && w[1] == edge.a)
                }) || (verts.len() >= 2
                    && ((verts[verts.len() - 1] == edge.a && verts[0] == edge.b)
                        || (verts[verts.len() - 1] == edge.b && verts[0] == edge.a)));
                if has {
                    Some((*fid, face.clone()))
                } else {
                    None
                }
            })
            .collect();

        for (face_id, face) in &affected_faces {
            let material = face.material_index;
            snapshot.remove_face_internal(*face_id)?;
            let verts = face.vertices();
            let mut new_verts: Vec<VertexId> = Vec::new();
            new_verts
                .try_reserve(verts.len() + 1)
                .map_err(|_| MeshEditError::LimitExceeded("split_edge face".to_owned()))?;
            let mut index = 0usize;
            while index < verts.len() {
                let a = verts[index];
                let b = verts[(index + 1) % verts.len()];
                new_verts.push(a);
                if (a == edge.a && b == edge.b) || (a == edge.b && b == edge.a) {
                    new_verts.push(new_id);
                }
                index += 1;
            }
            snapshot.add_face_in_place_with_material(new_verts, material)?;
        }

        // A seam on the split edge follows both resulting sub-edges.
        if was_seam {
            for endpoints in [(edge.a, new_id), (new_id, edge.b)] {
                if let Some(sub_id) = snapshot.edge_id_for_vertices(endpoints.0, endpoints.1) {
                    snapshot.uv_seams.insert(sub_id);
                }
            }
        }

        snapshot.validate_invariants()?;
        *self = snapshot;
        Ok(new_id)
    }

    /// Split a face into two faces by connecting two of its vertices.
    pub fn split_face(
        &mut self,
        face_id: FaceId,
        vertex_a: VertexId,
        vertex_b: VertexId,
    ) -> Result<(FaceId, FaceId), MeshEditError> {
        if face_id.0 == 0 || vertex_a.0 == 0 || vertex_b.0 == 0 {
            return Err(MeshEditError::InvalidId(
                "split_face IDs must not be 0".to_owned(),
            ));
        }
        if vertex_a == vertex_b {
            return Err(MeshEditError::InvalidFace(
                "split face vertices must be different".to_owned(),
            ));
        }
        let face = self
            .faces
            .get(&face_id)
            .ok_or(MeshEditError::MissingFace(face_id))?
            .clone();
        let verts = face.vertices();
        let mut index_a: Option<usize> = None;
        let mut index_b: Option<usize> = None;
        for (index, &vid) in verts.iter().enumerate() {
            if vid == vertex_a {
                index_a = Some(index);
            }
            if vid == vertex_b {
                index_b = Some(index);
            }
        }
        let ia = index_a.ok_or_else(|| {
            MeshEditError::InvalidFace(format!("vertex {vertex_a} not in face {face_id}"))
        })?;
        let ib = index_b.ok_or_else(|| {
            MeshEditError::InvalidFace(format!("vertex {vertex_b} not in face {face_id}"))
        })?;
        if ia == ib {
            return Err(MeshEditError::InvalidFace(
                "split vertices resolve to same index".to_owned(),
            ));
        }
        let n = verts.len();
        let adj_forward = (ia + 1) % n == ib;
        let adj_backward = (ib + 1) % n == ia;
        if adj_forward || adj_backward {
            return Err(MeshEditError::InvalidFace(
                "split vertices must not be adjacent in the face".to_owned(),
            ));
        }

        // Build two polygons.
        let mut poly1: Vec<VertexId> = Vec::new();
        let mut i = ia;
        loop {
            poly1.push(verts[i]);
            if i == ib {
                break;
            }
            i = (i + 1) % n;
            if poly1.len() > n + 1 {
                return Err(MeshEditError::InvalidFace(
                    "split_face cycle detected".to_owned(),
                ));
            }
        }
        let mut poly2: Vec<VertexId> = Vec::new();
        let mut j = ib;
        loop {
            poly2.push(verts[j]);
            if j == ia {
                break;
            }
            j = (j + 1) % n;
            if poly2.len() > n + 1 {
                return Err(MeshEditError::InvalidFace(
                    "split_face cycle detected".to_owned(),
                ));
            }
        }
        if poly1.len() < 3 || poly2.len() < 3 {
            return Err(MeshEditError::InvalidFace(
                "split_face would create degenerate face".to_owned(),
            ));
        }
        if self
            .faces
            .len()
            .checked_add(1)
            .ok_or_else(|| MeshEditError::Overflow("face count".to_owned()))?
            > MAX_EDIT_FACES
        {
            return Err(MeshEditError::LimitExceeded(
                "split_face would exceed MAX_EDIT_FACES".to_owned(),
            ));
        }

        let material = face.material_index;
        let mut snapshot = self.clone();
        snapshot.remove_face_internal(face_id)?;
        let f1 = snapshot.add_face_in_place_with_material(poly1, material)?;
        let f2 = snapshot.add_face_in_place_with_material(poly2, material)?;
        snapshot.validate_invariants()?;
        *self = snapshot;
        Ok((f1, f2))
    }

    fn weld_target_position(
        &self,
        vertex_ids: &[VertexId],
        target_position: Option<[f32; 3]>,
    ) -> Result<[f32; 3], MeshEditError> {
        if let Some(position) = target_position {
            return Ok(position);
        }
        let mut sum = [0.0f64; 3];
        for &id in vertex_ids {
            let p = self.vertex_position(id)?;
            sum[0] += f64::from(p[0]);
            sum[1] += f64::from(p[1]);
            sum[2] += f64::from(p[2]);
        }
        let count = vertex_ids.len() as f64;
        let mut out = [0.0f32; 3];
        for axis in 0..3 {
            let value = sum[axis] / count;
            if !value.is_finite() || value.abs() > f64::from(f32::MAX) {
                return Err(MeshEditError::Overflow("weld centroid".to_owned()));
            }
            out[axis] = value as f32;
        }
        Ok(out)
    }

    fn rebuild_faces_after_weld(
        &mut self,
        kept: VertexId,
        removed: &BTreeSet<VertexId>,
    ) -> Result<(), MeshEditError> {
        let face_ids: Vec<FaceId> = self.faces.keys().copied().collect();
        for face_id in face_ids {
            let Some(face) = self.faces.get(&face_id).cloned() else {
                continue;
            };
            let mut changed = false;
            let mut new_verts: Vec<VertexId> = Vec::new();
            new_verts
                .try_reserve(face.vertices().len())
                .map_err(|_| MeshEditError::LimitExceeded("weld face".to_owned()))?;
            for &vid in face.vertices() {
                if removed.contains(&vid) {
                    new_verts.push(kept);
                    changed = true;
                } else {
                    new_verts.push(vid);
                }
            }
            if !changed {
                continue;
            }
            let material = face.material_index;
            self.remove_face_internal(face_id)?;
            let mut dedup: Vec<VertexId> = Vec::new();
            for vid in &new_verts {
                if dedup.last().copied() == Some(*vid) {
                    continue;
                }
                dedup.push(*vid);
            }
            if dedup.len() > 1 && dedup.first().copied() == dedup.last().copied() {
                dedup.pop();
            }
            let mut seen: BTreeSet<VertexId> = BTreeSet::new();
            let mut unique = true;
            for &vid in &dedup {
                if !seen.insert(vid) {
                    unique = false;
                    break;
                }
            }
            if !unique || dedup.len() < 3 {
                continue;
            }
            let is_duplicate = self.faces.values().any(|existing| {
                let ev = existing.vertices();
                if ev.len() != dedup.len() {
                    return false;
                }
                if let Some(pos) = ev.iter().position(|v| *v == dedup[0]) {
                    ev.iter()
                        .cycle()
                        .skip(pos)
                        .take(ev.len())
                        .copied()
                        .eq(dedup.iter().copied())
                } else {
                    false
                }
            });
            if !is_duplicate {
                self.add_face_in_place_with_material(dedup, material)?;
            }
        }
        Ok(())
    }

    /// Weld/merge vertices into the first vertex ID in the list.
    pub fn weld_vertices(
        &mut self,
        vertex_ids: &[VertexId],
        target_position: Option<[f32; 3]>,
    ) -> Result<VertexId, MeshEditError> {
        validate_id_list_vertices(vertex_ids)?;
        if vertex_ids.len() < 2 {
            return Err(MeshEditError::InvalidMesh(
                "weld requires at least 2 vertices".to_owned(),
            ));
        }
        if let Some(position) = target_position {
            ensure_finite_vec3(position, "weld target position")?;
        }
        for &id in vertex_ids {
            if !self.vertices.contains_key(&id) {
                return Err(MeshEditError::MissingVertex(id));
            }
        }
        let kept = vertex_ids[0];
        let mut removed: BTreeSet<VertexId> = BTreeSet::new();
        for &id in &vertex_ids[1..] {
            removed.insert(id);
        }
        if removed.contains(&kept) {
            return Err(MeshEditError::DuplicateId(
                "kept vertex cannot also be removed".to_owned(),
            ));
        }

        let target = self.weld_target_position(vertex_ids, target_position)?;
        let mut snapshot = self.clone();
        snapshot.set_vertex_position(kept, target)?;
        snapshot.rebuild_faces_after_weld(kept, &removed)?;

        for vid in &removed {
            if snapshot
                .faces
                .values()
                .any(|face| face.vertices().contains(vid))
            {
                return Err(MeshEditError::InvalidMesh(format!(
                    "vertex {vid} is still referenced after weld"
                )));
            }
            snapshot
                .vertices
                .remove(vid)
                .ok_or(MeshEditError::MissingVertex(*vid))?;
        }

        snapshot.validate_invariants()?;
        *self = snapshot;
        Ok(kept)
    }

    /// Merge selected vertices that are within `distance` of each other.
    /// Deterministic greedy clustering by vertex ID order.
    pub fn merge_vertices_by_distance(
        &mut self,
        vertex_ids: &[VertexId],
        distance: f32,
    ) -> Result<usize, MeshEditError> {
        validate_id_list_vertices(vertex_ids)?;
        ensure_finite_f32(distance, "merge distance")?;
        if distance < 0.0 {
            return Err(MeshEditError::InvalidMesh(
                "merge distance must be >= 0.0".to_owned(),
            ));
        }
        for &id in vertex_ids {
            if !self.vertices.contains_key(&id) {
                return Err(MeshEditError::MissingVertex(id));
            }
        }
        let mut ids: Vec<VertexId> = vertex_ids.to_vec();
        ids.sort();
        ids.dedup();
        let mut used: BTreeSet<VertexId> = BTreeSet::new();
        let mut merge_count: usize = 0;
        let mut snapshot = self.clone();
        for i in 0..ids.len() {
            let a = ids[i];
            if used.contains(&a) || !snapshot.vertices.contains_key(&a) {
                continue;
            }
            let mut cluster: Vec<VertexId> = vec![a];
            let pa = snapshot.vertex_position(a)?;
            for j in (i + 1)..ids.len() {
                let b = ids[j];
                if used.contains(&b) || !snapshot.vertices.contains_key(&b) {
                    continue;
                }
                let pb = snapshot.vertex_position(b)?;
                let dx = f64::from(pa[0]) - f64::from(pb[0]);
                let dy = f64::from(pa[1]) - f64::from(pb[1]);
                let dz = f64::from(pa[2]) - f64::from(pb[2]);
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                if dist <= f64::from(distance) {
                    cluster.push(b);
                }
            }
            if cluster.len() < 2 {
                continue;
            }
            for &vid in &cluster {
                used.insert(vid);
            }
            snapshot.weld_vertices(&cluster, None)?;
            merge_count = merge_count
                .checked_add(1)
                .ok_or_else(|| MeshEditError::Overflow("merge count".to_owned()))?;
        }
        snapshot.validate_invariants()?;
        *self = snapshot;
        Ok(merge_count)
    }

    /// Recalculate vertex normals from incident face geometry.
    pub fn recalculate_normals(
        &mut self,
        vertex_ids: &[VertexId],
        smoothing_angle_radians: f32,
    ) -> Result<(), MeshEditError> {
        if vertex_ids.len() > MAX_COMMAND_VERTICES {
            return Err(MeshEditError::LimitExceeded(format!(
                "vertex count in command {} > {MAX_COMMAND_VERTICES}",
                vertex_ids.len()
            )));
        }
        ensure_finite_f32(smoothing_angle_radians, "smoothing angle")?;
        if !(0.0..=std::f32::consts::PI).contains(&smoothing_angle_radians) {
            return Err(MeshEditError::InvalidMesh(
                "smoothing angle must be in [0.0, PI]".to_owned(),
            ));
        }
        let mut seen: BTreeSet<VertexId> = BTreeSet::new();
        for &id in vertex_ids {
            if id.0 == 0 {
                return Err(MeshEditError::InvalidId(
                    "vertex ID must not be 0".to_owned(),
                ));
            }
            if !seen.insert(id) {
                return Err(MeshEditError::DuplicateId(format!(
                    "vertex {id} repeated in command"
                )));
            }
            if !self.vertices.contains_key(&id) {
                return Err(MeshEditError::MissingVertex(id));
            }
        }

        let target_vertices: Vec<VertexId> = if vertex_ids.is_empty() {
            self.vertices.keys().copied().collect()
        } else {
            vertex_ids.to_vec()
        };

        // Precompute face normals.
        let mut face_normals: BTreeMap<FaceId, [f32; 3]> = BTreeMap::new();
        for (face_id, face) in &self.faces {
            let normal = face_normal(self, face)?;
            face_normals.insert(*face_id, normal);
        }
        // Build vertex -> incident faces.
        let mut incident: BTreeMap<VertexId, Vec<FaceId>> = BTreeMap::new();
        for (face_id, face) in &self.faces {
            for &vid in face.vertices() {
                incident.entry(vid).or_default().push(*face_id);
            }
        }
        let cos_threshold = f64::from(smoothing_angle_radians.cos());

        let mut snapshot = self.clone();
        for vid in target_vertices {
            let Some(faces) = incident.get(&vid) else {
                // isolated vertex: keep existing normal
                continue;
            };
            if faces.is_empty() {
                continue;
            }
            // Deterministic: faces are in BTreeMap order already.
            let mut accum = [0.0f64; 3];
            let mut used_any = false;
            // Use first face as reference for smoothing group.
            let ref_normal = face_normals
                .get(&faces[0])
                .copied()
                .ok_or_else(|| MeshEditError::InvalidMesh("missing face normal".to_owned()))?;
            for face_id in faces {
                let n = face_normals
                    .get(face_id)
                    .copied()
                    .ok_or_else(|| MeshEditError::InvalidMesh("missing face normal".to_owned()))?;
                let dot = f64::from(ref_normal[0]) * f64::from(n[0])
                    + f64::from(ref_normal[1]) * f64::from(n[1])
                    + f64::from(ref_normal[2]) * f64::from(n[2]);
                // angle <= threshold => dot >= cos(threshold) (for angles in [0,pi])
                if dot >= cos_threshold - 1e-6 {
                    accum[0] += f64::from(n[0]);
                    accum[1] += f64::from(n[1]);
                    accum[2] += f64::from(n[2]);
                    used_any = true;
                }
            }
            if !used_any {
                accum[0] = f64::from(ref_normal[0]);
                accum[1] = f64::from(ref_normal[1]);
                accum[2] = f64::from(ref_normal[2]);
            }
            let normal = normalize_vec3_f64(accum, "recalculated normal")?;
            let vertex = snapshot
                .vertices
                .get_mut(&vid)
                .ok_or(MeshEditError::MissingVertex(vid))?;
            vertex.normal = Some(normal);
        }

        snapshot.validate_invariants()?;
        *self = snapshot;
        Ok(())
    }
    /// Проверяет внутренние инварианты сетки.
    pub fn validate_invariants(&self) -> Result<(), MeshEditError> {
        if self.vertices.len() > MAX_EDIT_VERTICES {
            return Err(MeshEditError::LimitExceeded(
                "слишком много вершин".to_owned(),
            ));
        }
        if self.faces.len() > MAX_EDIT_FACES {
            return Err(MeshEditError::LimitExceeded(
                "слишком много граней".to_owned(),
            ));
        }
        if self.edges.len() > MAX_EDIT_EDGES {
            return Err(MeshEditError::LimitExceeded(
                "слишком много рёбер".to_owned(),
            ));
        }
        for (&id, vertex) in &self.vertices {
            if id.0 == 0 || id.0 >= self.next_vertex_id || id.0 > MAX_STABLE_ID {
                return Err(MeshEditError::InvalidId(format!("вершина {id}")));
            }
            ensure_finite_vec3(vertex.position, "позиция вершины")?;
            ensure_finite_vec2(vertex.uv, "UV вершины")?;
            if let Some(normal) = vertex.normal {
                ensure_finite_vec3(normal, "нормаль вершины")?;
            }
        }
        for (&id, face) in &self.faces {
            if id.0 == 0 || id.0 >= self.next_face_id || id.0 > MAX_STABLE_ID {
                return Err(MeshEditError::InvalidId(format!("грань {id}")));
            }
            self.ensure_face_references_valid(face.vertices())?;
        }
        // Validate edges and refcounts.
        let mut expected_refcounts: BTreeMap<EdgeId, u32> = BTreeMap::new();
        for face in self.faces.values() {
            for key in EditableMesh::face_edge_keys(face) {
                let edge_id = self.edge_lookup.get(&key).copied().ok_or_else(|| {
                    MeshEditError::InvalidMesh(format!(
                        "ребро {}-{} используется гранью, но отсутствует в lookup",
                        key.a, key.b
                    ))
                })?;
                let count = expected_refcounts.entry(edge_id).or_insert(0);
                *count = count
                    .checked_add(1)
                    .ok_or_else(|| MeshEditError::Overflow("счётчик ссылок ребра".to_owned()))?;
            }
        }
        if expected_refcounts.len() != self.edges.len() {
            return Err(MeshEditError::InvalidMesh(
                "число рёбер не совпадает с рёбрами, используемыми гранями".to_owned(),
            ));
        }
        self.validate_edge_invariants(&expected_refcounts)
    }

    fn validate_edge_invariants(
        &self,
        expected_refcounts: &BTreeMap<EdgeId, u32>,
    ) -> Result<(), MeshEditError> {
        for (&edge_id, edge) in &self.edges {
            if edge_id.0 == 0 || edge_id.0 >= self.next_edge_id || edge_id.0 > MAX_STABLE_ID {
                return Err(MeshEditError::InvalidId(format!("ребро {edge_id}")));
            }
            if edge.a >= edge.b {
                return Err(MeshEditError::InvalidMesh(format!(
                    "ребро {edge_id} не канонизировано"
                )));
            }
            if !self.vertices.contains_key(&edge.a) || !self.vertices.contains_key(&edge.b) {
                return Err(MeshEditError::InvalidMesh(format!(
                    "ребро {edge_id} ссылается на отсутствующую вершину"
                )));
            }
            let key = EdgeKey::new(edge.a, edge.b);
            if self.edge_lookup.get(&key).copied() != Some(edge_id) {
                return Err(MeshEditError::InvalidMesh(format!(
                    "edge_lookup не согласован для ребра {edge_id}"
                )));
            }
            let expected = expected_refcounts.get(&edge_id).copied().unwrap_or(0);
            let actual = self.edge_refcount.get(&edge_id).copied().unwrap_or(0);
            if expected == 0 || expected != actual {
                return Err(MeshEditError::InvalidMesh(format!(
                    "неверный счётчик ссылок ребра {edge_id}: ожидалось {expected}, фактически {actual}"
                )));
            }
        }
        for (&key, &edge_id) in &self.edge_lookup {
            let edge = self.edges.get(&edge_id).ok_or_else(|| {
                MeshEditError::InvalidMesh(
                    "edge_lookup указывает на отсутствующее ребро".to_owned(),
                )
            })?;
            let canonical = EdgeKey::new(edge.a, edge.b);
            if canonical != key {
                return Err(MeshEditError::InvalidMesh(
                    "edge_lookup ключ не совпадает с ребром".to_owned(),
                ));
            }
        }
        // UV-seam marks must reference live edges.
        for &edge_id in &self.uv_seams {
            if !self.edges.contains_key(&edge_id) {
                return Err(MeshEditError::InvalidMesh(format!(
                    "UV-шов ссылается на отсутствующее ребро {edge_id}"
                )));
            }
        }
        // Material palette is never empty and every face index is in range.
        if self.material_slots.is_empty() {
            return Err(MeshEditError::InvalidMesh(
                "палитра материалов не может быть пустой".to_owned(),
            ));
        }
        if self.material_slots.len() > MAX_MATERIAL_SLOTS {
            return Err(MeshEditError::LimitExceeded(format!(
                "слотов материала {} > {MAX_MATERIAL_SLOTS}",
                self.material_slots.len()
            )));
        }
        for (&face_id, face) in &self.faces {
            if face.material_index as usize >= self.material_slots.len() {
                return Err(MeshEditError::InvalidMesh(format!(
                    "грань {face_id} ссылается на материал {}, но слотов {}",
                    face.material_index,
                    self.material_slots.len()
                )));
            }
        }
        Ok(())
    }

    /// Проверяет, что все ID выделения существуют в сетке.
    pub fn validate_selection(&self, selection: &Selection) -> Result<(), MeshEditError> {
        for id in selection.vertices() {
            if !self.vertices.contains_key(&id) {
                return Err(MeshEditError::MissingVertex(id));
            }
        }
        for id in selection.edges() {
            if !self.edges.contains_key(&id) {
                return Err(MeshEditError::MissingEdge(id));
            }
        }
        for id in selection.faces() {
            if !self.faces.contains_key(&id) {
                return Err(MeshEditError::MissingFace(id));
            }
        }
        Ok(())
    }
}
/// Цель привязки (snap) вершин.
#[derive(Clone, Debug, PartialEq)]
pub enum SnapTarget {
    /// Привязка к регулярной сетке:
    /// `q = offset + round((p - offset) / spacing) * spacing` покомпонентно.
    Grid {
        /// Шаг сетки по осям; каждый компонент обязан быть конечным и > 0.
        spacing: [f32; 3],
        /// Сдвиг узлов сетки.
        offset: [f32; 3],
    },
    /// Привязка к ближайшей вершине из `candidates`.
    ///
    /// Пустой список означает «все вершины сетки, кроме привязываемых»
    /// (само привязываемое множество исключается, чтобы вершина не «привязывалась
    /// к себе» с нулевым расстоянием).
    Vertices {
        /// Candidate target vertices; empty means all mesh vertices except the snapped set.
        candidates: Vec<VertexId>,
        /// Максимальное расстояние привязки; `None`: без ограничения.
        max_distance: Option<f32>,
    },
    /// Привязка к ближайшей явно заданной точке.
    Points {
        /// Explicit target points to snap to.
        points: Vec<[f32; 3]>,
        /// Максимальное расстояние привязки; `None`: без ограничения.
        max_distance: Option<f32>,
    },
}

/// Ребро: граница материалов: два соседних лица используют разные слоты.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaterialBoundaryEdge {
    /// Edge on the material boundary.
    pub edge: EdgeId,
    /// First adjacent face.
    pub face_a: FaceId,
    /// Second adjacent face.
    pub face_b: FaceId,
    /// Material slot index of the first face.
    pub material_a: u32,
    /// Material slot index of the second face.
    pub material_b: u32,
}

/// Пара совпадающих (дублирующих друг друга) граней.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DuplicateFacePair {
    /// First face of the duplicate pair.
    pub first: FaceId,
    /// Second face of the duplicate pair.
    pub second: FaceId,
}

/// Отчёт о топологии и нормалиях сетки.
///
/// Списки детерминированы (отсортированы по стабильным ID). Поля делятся на
/// ошибки (не-многообразие, вырожденные/дублирующиеся грани, рассогласованная
/// обмотка, неверные материалы) и предупреждения (открытые граничные рёбра,
/// изолированные вершины, отсутствующие нормали).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TopologyReport {
    /// Рёбра, используемые ровно одной гранью (открытая поверхность).
    pub boundary_edges: Vec<EdgeId>,
    /// Рёбра, используемые более чем двумя гранями.
    pub non_manifold_edges: Vec<EdgeId>,
    /// Вершины, не входящие ни в одну грань.
    pub isolated_vertices: Vec<VertexId>,
    /// Грани с нулевой/околонулевой площадью (коллинеарные совпадающие точки).
    pub zero_area_faces: Vec<FaceId>,
    /// Пары граней с одинаковым циклическим набором вершин (с учётом обмотки).
    pub duplicate_faces: Vec<DuplicateFacePair>,
    /// Многообразиевые рёбра (2 грани), которые обе грани проходят в одном
    /// направлении: обмотка одной из граней развёрнута.
    pub inconsistent_winding_edges: Vec<EdgeId>,
    /// Вершины без заданной нормали.
    pub vertices_without_normals: Vec<VertexId>,
    /// Грани с индексом материала вне палитры слотов.
    pub faces_with_invalid_material: Vec<FaceId>,
}

impl TopologyReport {
    /// Есть ли ошибки топологии (не считая предупреждений).
    #[must_use]
    pub fn has_errors(&self) -> bool {
        !self.non_manifold_edges.is_empty()
            || !self.zero_area_faces.is_empty()
            || !self.duplicate_faces.is_empty()
            || !self.inconsistent_winding_edges.is_empty()
            || !self.faces_with_invalid_material.is_empty()
    }

    /// Есть ли предупреждения (открытые границы, изолированные вершины,
    /// отсутствующие нормали).
    #[must_use]
    pub fn has_warnings(&self) -> bool {
        !self.boundary_edges.is_empty()
            || !self.isolated_vertices.is_empty()
            || !self.vertices_without_normals.is_empty()
    }

    /// Полностью чистая сетка: нет ни ошибок, ни предупреждений.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        !self.has_errors() && !self.has_warnings()
    }

    /// Число ошибок топологии.
    #[must_use]
    pub fn error_count(&self) -> usize {
        self.non_manifold_edges.len()
            + self.zero_area_faces.len()
            + self.duplicate_faces.len()
            + self.inconsistent_winding_edges.len()
            + self.faces_with_invalid_material.len()
    }

    /// Число предупреждений.
    #[must_use]
    pub fn warning_count(&self) -> usize {
        self.boundary_edges.len()
            + self.isolated_vertices.len()
            + self.vertices_without_normals.len()
    }
}

impl EditableMesh {
    // ----- Материалы -------------------------------------------------------

    /// Палитра слотов материала (всегда содержит хотя бы один слот).
    #[must_use]
    pub fn material_slots(&self) -> &[MaterialSlot] {
        &self.material_slots
    }

    /// Слот материала по индексу.
    #[must_use]
    pub fn material_slot(&self, index: u32) -> Option<&MaterialSlot> {
        self.material_slots.get(index as usize)
    }

    /// Индекс материала грани.
    pub fn face_material(&self, face_id: FaceId) -> Result<u32, MeshEditError> {
        Ok(self
            .faces
            .get(&face_id)
            .ok_or(MeshEditError::MissingFace(face_id))?
            .material_index)
    }

    /// Добавляет слот материала в конец палитры и возвращает его индекс.
    pub fn add_material_slot(&mut self, slot: MaterialSlot) -> Result<u32, MeshEditError> {
        if self.material_slots.len() >= MAX_MATERIAL_SLOTS {
            return Err(MeshEditError::LimitExceeded(format!(
                "слотов материала {} >= {MAX_MATERIAL_SLOTS}",
                self.material_slots.len()
            )));
        }
        let index = u32::try_from(self.material_slots.len())
            .map_err(|_| MeshEditError::Overflow("индекс слота материала".to_owned()))?;
        self.material_slots.push(slot);
        Ok(index)
    }

    /// Обновляет имя/ссылку существующего слота.
    pub fn update_material_slot(
        &mut self,
        index: u32,
        name: &str,
        material_ref: Option<&str>,
    ) -> Result<(), MeshEditError> {
        let slot = MaterialSlot::new(name, material_ref)?;
        let current = self
            .material_slots
            .get_mut(index as usize)
            .ok_or(MeshEditError::MissingMaterialSlot(index))?;
        *current = slot;
        Ok(())
    }

    /// Удаляет слот с детерминированным ремапом индексов граней.
    ///
    /// Грани, использовавшие удаляемый слот `index`, получают `fallback`
    /// (индекс в палитре до удаления, отличный от `index`); индексы выше
    /// удаляемого сдвигаются на единицу вниз. Последний слот удалить нельзя.
    /// Операция транзакционна: при ошибке сетка не меняется.
    pub fn remove_material_slot(&mut self, index: u32, fallback: u32) -> Result<(), MeshEditError> {
        let len = self.material_slots.len();
        let idx = index as usize;
        if idx >= len {
            return Err(MeshEditError::MissingMaterialSlot(index));
        }
        let fallback_idx = fallback as usize;
        if fallback_idx >= len {
            return Err(MeshEditError::MissingMaterialSlot(fallback));
        }
        if len <= 1 {
            return Err(MeshEditError::InvalidMesh(
                "нельзя удалить единственный слот материала".to_owned(),
            ));
        }
        if fallback_idx == idx {
            return Err(MeshEditError::InvalidMesh(
                "fallback должен отличаться от удаляемого слота".to_owned(),
            ));
        }
        // Индекс fallback после удаления слота.
        let fallback_new = if fallback_idx > idx {
            fallback_idx - 1
        } else {
            fallback_idx
        };
        let mut snapshot = self.clone();
        for face in snapshot.faces.values_mut() {
            let current = face.material_index as usize;
            let remapped = match current.cmp(&idx) {
                std::cmp::Ordering::Equal => fallback_new,
                std::cmp::Ordering::Greater => current - 1,
                std::cmp::Ordering::Less => current,
            };
            face.material_index = remapped as u32;
        }
        snapshot.material_slots.remove(idx);
        snapshot.validate_invariants()?;
        *self = snapshot;
        Ok(())
    }

    /// Назначает материал граням. Все ID граней и индекс слота проверяются
    /// до мутации; при ошибке сетка не изменяется.
    pub fn assign_face_material(
        &mut self,
        face_ids: &[FaceId],
        material_index: u32,
    ) -> Result<(), MeshEditError> {
        validate_id_list_faces(face_ids)?;
        if material_index as usize >= self.material_slots.len() {
            return Err(MeshEditError::MissingMaterialSlot(material_index));
        }
        for &face_id in face_ids {
            if !self.faces.contains_key(&face_id) {
                return Err(MeshEditError::MissingFace(face_id));
            }
        }
        for &face_id in face_ids {
            if let Some(face) = self.faces.get_mut(&face_id) {
                face.material_index = material_index;
            }
        }
        Ok(())
    }

    /// Возвращает рёбра-границы материалов (две грани с разными слотами).
    ///
    /// Не-многообразиевые рёбра (не 2 грани) в результат не включаются;
    /// они диагностируются через [`Self::validate_topology`].
    pub fn material_boundary_edges(&self) -> Result<Vec<MaterialBoundaryEdge>, MeshEditError> {
        let mut users: BTreeMap<EdgeId, Vec<(FaceId, u32)>> = BTreeMap::new();
        for (face_id, face) in &self.faces {
            for key in Self::face_edge_keys(face) {
                let edge_id = self.edge_lookup.get(&key).copied().ok_or_else(|| {
                    MeshEditError::InvalidMesh(format!(
                        "отсутствует ребро для пары {}-{}",
                        key.a, key.b
                    ))
                })?;
                users
                    .entry(edge_id)
                    .or_default()
                    .push((*face_id, face.material_index));
            }
        }
        let mut result = Vec::new();
        for (edge_id, entries) in users {
            if entries.len() == 2 && entries[0].1 != entries[1].1 {
                let (first, second) = if entries[0].0 <= entries[1].0 {
                    (entries[0], entries[1])
                } else {
                    (entries[1], entries[0])
                };
                result.push(MaterialBoundaryEdge {
                    edge: edge_id,
                    face_a: first.0,
                    face_b: second.0,
                    material_a: first.1,
                    material_b: second.1,
                });
            }
        }
        Ok(result)
    }

    // ----- UV --------------------------------------------------------------

    /// Устанавливает UV-координату вершины.
    pub fn set_vertex_uv(
        &mut self,
        vertex_id: VertexId,
        uv: [f32; 2],
    ) -> Result<(), MeshEditError> {
        ensure_finite_vec2(uv, "UV вершины")?;
        let vertex = self
            .vertices
            .get_mut(&vertex_id)
            .ok_or(MeshEditError::MissingVertex(vertex_id))?;
        vertex.uv = uv;
        Ok(())
    }

    /// Аффинно преобразует UV выделенных вершин:
    /// `uv' = pivot + (uv - pivot) * scale + offset`.
    ///
    /// Нулевой масштаб по оси допустим (схлопывание UV-острова в линию/точку);
    /// нечисловые значения и переполнение отклоняются.
    pub fn transform_uvs(
        &mut self,
        vertex_ids: &[VertexId],
        scale: [f32; 2],
        offset: [f32; 2],
        pivot: [f32; 2],
    ) -> Result<(), MeshEditError> {
        validate_id_list_vertices(vertex_ids)?;
        ensure_finite_vec2(scale, "масштаб UV")?;
        ensure_finite_vec2(offset, "сдвиг UV")?;
        ensure_finite_vec2(pivot, "центр UV")?;
        for &id in vertex_ids {
            if !self.vertices.contains_key(&id) {
                return Err(MeshEditError::MissingVertex(id));
            }
        }
        let mut updates: Vec<(VertexId, [f32; 2])> = Vec::new();
        for &id in vertex_ids {
            let uv = self
                .vertices
                .get(&id)
                .ok_or(MeshEditError::MissingVertex(id))?
                .uv;
            let mut next = [0.0f32; 2];
            for axis in 0..2 {
                let relative = checked_add_f32(uv[axis], -pivot[axis], "UV относительно центра")?;
                let scaled = checked_mul_f32(relative, scale[axis], "масштаб UV")?;
                let centered = checked_add_f32(scaled, pivot[axis], "UV после масштаба")?;
                next[axis] = checked_add_f32(centered, offset[axis], "UV со сдвигом")?;
            }
            updates.push((id, next));
        }
        for (id, uv) in updates {
            if let Some(vertex) = self.vertices.get_mut(&id) {
                vertex.uv = uv;
            }
        }
        Ok(())
    }

    /// Помечает/снимает UV-шов на одном ребре.
    pub fn set_uv_seam(&mut self, edge_id: EdgeId, seam: bool) -> Result<(), MeshEditError> {
        if edge_id.0 == 0 {
            return Err(MeshEditError::InvalidId("edge ID must not be 0".to_owned()));
        }
        if !self.edges.contains_key(&edge_id) {
            return Err(MeshEditError::MissingEdge(edge_id));
        }
        if seam {
            self.uv_seams.insert(edge_id);
        } else {
            self.uv_seams.remove(&edge_id);
        }
        Ok(())
    }

    /// Пакетно помечает/снимает UV-швы.
    pub fn set_uv_seams(&mut self, edge_ids: &[EdgeId], seam: bool) -> Result<(), MeshEditError> {
        validate_id_list_edges(edge_ids)?;
        for &edge_id in edge_ids {
            if !self.edges.contains_key(&edge_id) {
                return Err(MeshEditError::MissingEdge(edge_id));
            }
        }
        for &edge_id in edge_ids {
            if seam {
                self.uv_seams.insert(edge_id);
            } else {
                self.uv_seams.remove(&edge_id);
            }
        }
        Ok(())
    }

    /// Все UV-швы (отсортированы по `EdgeId`).
    #[must_use]
    pub fn uv_seam_edges(&self) -> Vec<EdgeId> {
        self.uv_seams.iter().copied().collect()
    }

    /// Является ли ребро UV-швом.
    #[must_use]
    pub fn is_uv_seam(&self, edge_id: EdgeId) -> bool {
        self.uv_seams.contains(&edge_id)
    }
}

fn position_to_f64(p: [f32; 3]) -> [f64; 3] {
    [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]
}

/// Индекс ближайшей точки; при равном расстоянии побеждает меньший индекс
/// (детерминированный тай-брейк).
fn nearest_target_index(
    p: [f64; 3],
    targets: &[[f64; 3]],
    max_distance: Option<f64>,
) -> Option<usize> {
    let mut best_index: Option<usize> = None;
    let mut best_distance_sq = f64::INFINITY;
    for (index, target) in targets.iter().enumerate() {
        let dx = p[0] - target[0];
        let dy = p[1] - target[1];
        let dz = p[2] - target[2];
        let distance_sq = dx * dx + dy * dy + dz * dz;
        if distance_sq < best_distance_sq {
            best_distance_sq = distance_sq;
            best_index = Some(index);
        }
    }
    if let Some(limit) = max_distance {
        if best_distance_sq.sqrt() > limit {
            return None;
        }
    }
    best_index
}

fn validate_snap_max_distance(max_distance: Option<f32>) -> Result<Option<f64>, MeshEditError> {
    match max_distance {
        None => Ok(None),
        Some(distance) => {
            ensure_finite_f32(distance, "snap max_distance")?;
            if distance < 0.0 {
                return Err(MeshEditError::InvalidMesh(
                    "snap max_distance must be >= 0".to_owned(),
                ));
            }
            Ok(Some(f64::from(distance)))
        }
    }
}

impl EditableMesh {
    // ----- Snap ------------------------------------------------------------

    /// Привязывает (снапит) выделенные вершины к сетке, вершинам или точкам.
    ///
    /// Возвращает стабильные ID вершин, чья позиция реально изменилась,
    /// в порядке возрастания ID. Операция транзакционна: все новые позиции
    /// вычисляются и валидируются до первой записи в сетку.
    fn snap_grid_positions(
        &self,
        ordered: &[VertexId],
        spacing: [f32; 3],
        offset: [f32; 3],
        updates: &mut Vec<(VertexId, [f32; 3])>,
    ) -> Result<(), MeshEditError> {
        for axis in 0..3 {
            ensure_finite_f32(spacing[axis], "grid spacing")?;
            if spacing[axis] <= 0.0 {
                return Err(MeshEditError::InvalidMesh(
                    "grid spacing components must be > 0".to_owned(),
                ));
            }
            ensure_finite_f32(offset[axis], "grid offset")?;
        }
        for &id in ordered {
            let position = self.vertex_position(id)?;
            let mut snapped = [0.0f32; 3];
            for axis in 0..3 {
                let step = f64::from(spacing[axis]);
                let origin = f64::from(offset[axis]);
                let value = f64::from(position[axis]);
                let cell = ((value - origin) / step).round();
                let result = origin + cell * step;
                if !result.is_finite() || result.abs() > f64::from(f32::MAX) {
                    return Err(MeshEditError::Overflow("snapped grid position".to_owned()));
                }
                snapped[axis] = result as f32;
            }
            if snapped != position {
                updates.push((id, snapped));
            }
        }
        Ok(())
    }

    /// Snap selected vertices to a grid, other vertices, or explicit points.
    pub fn snap_vertices(
        &mut self,
        vertex_ids: &[VertexId],
        target: &SnapTarget,
    ) -> Result<Vec<VertexId>, MeshEditError> {
        validate_id_list_vertices(vertex_ids)?;
        for &id in vertex_ids {
            if !self.vertices.contains_key(&id) {
                return Err(MeshEditError::MissingVertex(id));
            }
        }
        let mut ordered: Vec<VertexId> = vertex_ids.to_vec();
        ordered.sort();
        ordered.dedup();

        let mut updates: Vec<(VertexId, [f32; 3])> = Vec::new();

        match target {
            SnapTarget::Grid { spacing, offset } => {
                self.snap_grid_positions(&ordered, *spacing, *offset, &mut updates)?;
            }
            SnapTarget::Vertices {
                candidates,
                max_distance,
            } => {
                let limit = validate_snap_max_distance(*max_distance)?;
                let candidate_ids: Vec<VertexId> = if candidates.is_empty() {
                    self.vertices
                        .keys()
                        .copied()
                        .filter(|id| ordered.binary_search(id).is_err())
                        .collect()
                } else {
                    validate_id_list_vertices(candidates)?;
                    for &id in candidates {
                        if !self.vertices.contains_key(&id) {
                            return Err(MeshEditError::MissingVertex(id));
                        }
                    }
                    let mut sorted = candidates.clone();
                    sorted.sort();
                    sorted.dedup();
                    sorted
                };
                let candidate_points: Vec<[f64; 3]> = candidate_ids
                    .iter()
                    .map(|id| self.vertex_position(*id).map(position_to_f64))
                    .collect::<Result<Vec<_>, _>>()?;
                for &id in &ordered {
                    let position = position_to_f64(self.vertex_position(id)?);
                    let Some(index) = nearest_target_index(position, &candidate_points, limit)
                    else {
                        continue;
                    };
                    let target_id = candidate_ids[index];
                    let snapped = self.vertex_position(target_id)?;
                    if snapped != self.vertex_position(id)? {
                        updates.push((id, snapped));
                    }
                }
            }
            SnapTarget::Points {
                points,
                max_distance,
            } => {
                if points.is_empty() {
                    return Err(MeshEditError::EmptySelection);
                }
                for point in points {
                    ensure_finite_vec3(*point, "snap point")?;
                }
                let limit = validate_snap_max_distance(*max_distance)?;
                let target_points: Vec<[f64; 3]> =
                    points.iter().map(|p| position_to_f64(*p)).collect();
                for &id in &ordered {
                    let position = position_to_f64(self.vertex_position(id)?);
                    let Some(index) = nearest_target_index(position, &target_points, limit) else {
                        continue;
                    };
                    let snapped = points[index];
                    if snapped != self.vertex_position(id)? {
                        updates.push((id, snapped));
                    }
                }
            }
        }

        for (id, position) in &updates {
            if let Some(vertex) = self.vertices.get_mut(id) {
                vertex.position = *position;
            }
        }
        Ok(updates.iter().map(|(id, _)| *id).collect())
    }
}

/// Находит ключ противоположного ребра в квадре.
///
/// `edge_key` обязан быть одним из четырёх рёбер грани; для квадра
/// противоположное ребро однозначно.
fn quad_opposite_key(vertices: &[VertexId], edge_key: EdgeKey) -> Result<EdgeKey, MeshEditError> {
    if vertices.len() != 4 {
        return Err(MeshEditError::InvalidFace(
            "opposite edge lookup requires a quad".to_owned(),
        ));
    }
    for index in 0..4 {
        let a = vertices[index];
        let b = vertices[(index + 1) % 4];
        if EdgeKey::new(a, b) == edge_key {
            let c = vertices[(index + 2) % 4];
            let d = vertices[(index + 3) % 4];
            return Ok(EdgeKey::new(c, d));
        }
    }
    Err(MeshEditError::InvalidMesh(
        "loop-cut edge is not an edge of its quad".to_owned(),
    ))
}

impl EditableMesh {
    /// Карта «ключ ребра -> ID граней, использующих ребро» в детерминированном
    /// порядке (грани перебираются по возрастанию `FaceId`).
    fn edge_face_users_map(&self) -> BTreeMap<EdgeKey, Vec<FaceId>> {
        let mut map: BTreeMap<EdgeKey, Vec<FaceId>> = BTreeMap::new();
        for (face_id, face) in &self.faces {
            for key in Self::face_edge_keys(face) {
                map.entry(key).or_default().push(*face_id);
            }
        }
        map
    }

    /// Выполняет loop-cut: разрезает кольцо квадров, проходящее через ребро
    /// `edge_id`, вставляя по одной вершине на каждом ребре кольца в позиции
    /// `t` (0<t<1) и соединяя их внутри квадров.
    ///
    /// Каждый затронутый квадр делится на два квадра. Не-квадровые грани,
    /// инцидентные рёбрам кольца (например, треугольник на границе полосы),
    /// получают только вставку вершины на ребре без продолжения кольца.
    /// Возвращает ID всех вставленных вершин (по возрастанию ID).
    ///
    /// Операция транзакционна: все проверки и построение выполняются на
    /// снимке; при ошибке исходная сетка не меняется.
    pub fn loop_cut(&mut self, edge_id: EdgeId, t: f32) -> Result<Vec<VertexId>, MeshEditError> {
        if edge_id.0 == 0 {
            return Err(MeshEditError::InvalidId("edge ID must not be 0".to_owned()));
        }
        ensure_finite_f32(t, "loop-cut t")?;
        if t <= 0.0 || t >= 1.0 {
            return Err(MeshEditError::InvalidMesh(
                "loop-cut t must be in (0.0, 1.0)".to_owned(),
            ));
        }
        let start_edge = *self
            .edges
            .get(&edge_id)
            .ok_or(MeshEditError::MissingEdge(edge_id))?;
        let start_key = EdgeKey::new(start_edge.a, start_edge.b);
        let edge_faces = self.edge_face_users_map();

        // Traverse the opposite-edge relation across quads.
        let mut loop_keys: BTreeSet<EdgeKey> = BTreeSet::new();
        loop_keys.insert(start_key);
        let mut crossed_quads: BTreeSet<FaceId> = BTreeSet::new();
        let mut extra_faces: BTreeSet<FaceId> = BTreeSet::new();
        let mut queue: Vec<EdgeKey> = vec![start_key];
        while let Some(key) = queue.pop() {
            let users = edge_faces.get(&key).cloned().unwrap_or_default();
            if users.is_empty() {
                return Err(MeshEditError::InvalidMesh(
                    "loop-cut edge has no incident faces".to_owned(),
                ));
            }
            for face_id in users {
                if crossed_quads.contains(&face_id) || extra_faces.contains(&face_id) {
                    continue;
                }
                let face = self
                    .faces
                    .get(&face_id)
                    .ok_or(MeshEditError::MissingFace(face_id))?;
                if face.vertices().len() != 4 {
                    extra_faces.insert(face_id);
                    continue;
                }
                crossed_quads.insert(face_id);
                let opposite = quad_opposite_key(face.vertices(), key)?;
                if loop_keys.insert(opposite) {
                    queue.push(opposite);
                }
            }
        }

        let new_vertex_count = loop_keys.len();
        if self
            .vertices
            .len()
            .checked_add(new_vertex_count)
            .ok_or_else(|| MeshEditError::Overflow("vertex count".to_owned()))?
            > MAX_EDIT_VERTICES
        {
            return Err(MeshEditError::LimitExceeded(
                "loop-cut would exceed MAX_EDIT_VERTICES".to_owned(),
            ));
        }
        let new_face_count = crossed_quads.len();
        if self
            .faces
            .len()
            .checked_add(new_face_count)
            .ok_or_else(|| MeshEditError::Overflow("face count".to_owned()))?
            > MAX_EDIT_FACES
        {
            return Err(MeshEditError::LimitExceeded(
                "loop-cut would exceed MAX_EDIT_FACES".to_owned(),
            ));
        }

        let seam_keys: BTreeSet<EdgeKey> = self
            .uv_seams
            .iter()
            .filter_map(|seam_id| self.edges.get(seam_id).map(|e| EdgeKey::new(e.a, e.b)))
            .collect();

        let mut snapshot = self.clone();
        let split_vertex = Self::loop_cut_split_vertices(&mut snapshot, &loop_keys, t)?;
        Self::loop_cut_rebuild_quads(&mut snapshot, &crossed_quads, &loop_keys, &split_vertex)?;
        Self::loop_cut_update_extra_faces(&mut snapshot, &extra_faces, &loop_keys, &split_vertex)?;
        Self::loop_cut_transfer_seams(&mut snapshot, &loop_keys, &split_vertex, &seam_keys);

        snapshot.validate_invariants()?;
        *self = snapshot;
        let mut inserted: Vec<VertexId> = split_vertex.values().copied().collect();
        inserted.sort();
        Ok(inserted)
    }

    fn loop_cut_split_vertices(
        snapshot: &mut Self,
        loop_keys: &BTreeSet<EdgeKey>,
        t: f32,
    ) -> Result<BTreeMap<EdgeKey, VertexId>, MeshEditError> {
        let mut split_vertex: BTreeMap<EdgeKey, VertexId> = BTreeMap::new();
        for key in loop_keys {
            let edge_id_for_key = snapshot
                .edge_lookup
                .get(key)
                .copied()
                .ok_or_else(|| MeshEditError::InvalidMesh("loop-cut edge lookup".to_owned()))?;
            let edge = *snapshot
                .edges
                .get(&edge_id_for_key)
                .ok_or(MeshEditError::MissingEdge(edge_id_for_key))?;
            let va = snapshot
                .vertices
                .get(&edge.a)
                .ok_or(MeshEditError::MissingVertex(edge.a))?
                .clone();
            let vb = snapshot
                .vertices
                .get(&edge.b)
                .ok_or(MeshEditError::MissingVertex(edge.b))?
                .clone();
            let attributes = interpolate_vertex_attributes(&va, &vb, t)?;
            let new_id = snapshot.add_vertex(attributes)?;
            split_vertex.insert(*key, new_id);
        }
        Ok(split_vertex)
    }

    fn loop_cut_rebuild_quads(
        snapshot: &mut Self,
        crossed_quads: &BTreeSet<FaceId>,
        loop_keys: &BTreeSet<EdgeKey>,
        split_vertex: &BTreeMap<EdgeKey, VertexId>,
    ) -> Result<(), MeshEditError> {
        for face_id in crossed_quads {
            let face = snapshot
                .faces
                .get(face_id)
                .ok_or(MeshEditError::MissingFace(*face_id))?
                .clone();
            let vertices = face.vertices().to_vec();
            let material = face.material_index;
            let mut cut_index: Option<usize> = None;
            for index in 0..4 {
                let key = EdgeKey::new(vertices[index], vertices[(index + 1) % 4]);
                if loop_keys.contains(&key) {
                    cut_index = Some(index);
                    break;
                }
            }
            let index = cut_index.ok_or_else(|| {
                MeshEditError::InvalidMesh("loop-cut quad lost its loop edge".to_owned())
            })?;
            let first_key = EdgeKey::new(vertices[index], vertices[(index + 1) % 4]);
            let second_key = EdgeKey::new(vertices[(index + 2) % 4], vertices[(index + 3) % 4]);
            let x = *split_vertex.get(&first_key).ok_or_else(|| {
                MeshEditError::InvalidMesh("missing loop split vertex".to_owned())
            })?;
            let y = *split_vertex.get(&second_key).ok_or_else(|| {
                MeshEditError::InvalidMesh("missing loop split vertex".to_owned())
            })?;
            let quad_a = vec![vertices[index], x, y, vertices[(index + 3) % 4]];
            let quad_b = vec![x, vertices[(index + 1) % 4], vertices[(index + 2) % 4], y];
            snapshot.replace_face_vertices(*face_id, quad_a)?;
            snapshot.add_face_in_place_with_material(quad_b, material)?;
        }
        Ok(())
    }

    fn loop_cut_update_extra_faces(
        snapshot: &mut Self,
        extra_faces: &BTreeSet<FaceId>,
        loop_keys: &BTreeSet<EdgeKey>,
        split_vertex: &BTreeMap<EdgeKey, VertexId>,
    ) -> Result<(), MeshEditError> {
        for face_id in extra_faces {
            let face = snapshot
                .faces
                .get(face_id)
                .ok_or(MeshEditError::MissingFace(*face_id))?
                .clone();
            let vertices = face.vertices().to_vec();
            let mut expanded: Vec<VertexId> = Vec::new();
            expanded
                .try_reserve(vertices.len() + loop_keys.len())
                .map_err(|_| MeshEditError::LimitExceeded("loop-cut extra face".to_owned()))?;
            for index in 0..vertices.len() {
                let a = vertices[index];
                let b = vertices[(index + 1) % vertices.len()];
                expanded.push(a);
                if let Some(new_vertex) = split_vertex.get(&EdgeKey::new(a, b)) {
                    expanded.push(*new_vertex);
                }
            }
            snapshot.replace_face_vertices(*face_id, expanded)?;
        }
        Ok(())
    }

    fn loop_cut_transfer_seams(
        snapshot: &mut Self,
        loop_keys: &BTreeSet<EdgeKey>,
        split_vertex: &BTreeMap<EdgeKey, VertexId>,
        seam_keys: &BTreeSet<EdgeKey>,
    ) {
        for key in loop_keys {
            if !seam_keys.contains(key) {
                continue;
            }
            let Some(&new_vertex) = split_vertex.get(key) else {
                continue;
            };
            let (a, b) = (key.a, key.b);
            for endpoints in [(a, new_vertex), (new_vertex, b)] {
                if let Some(sub_edge) = snapshot.edge_id_for_vertices(endpoints.0, endpoints.1) {
                    snapshot.uv_seams.insert(sub_edge);
                }
            }
        }
    }
}

/// Созданная bevel-точка на ребре: `near` - заоваленный конец, `far` - второй
/// конец ребра, `id` - новая вершина.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BevelCut {
    near: VertexId,
    far: VertexId,
    id: VertexId,
}

struct BevelSelection {
    selected: Vec<(EdgeId, MeshEdge)>,
    edge_faces: BTreeMap<EdgeKey, Vec<FaceId>>,
    endpoints: BTreeSet<VertexId>,
    neighbors: BTreeMap<VertexId, BTreeSet<VertexId>>,
    selected_keys: BTreeSet<EdgeKey>,
}

struct BevelCutSpec {
    key: EdgeKey,
    near: VertexId,
    far: VertexId,
    attributes: MeshVertex,
}

impl EditableMesh {
    /// Циклический порядок соседей вершины через кольцо граней (link-cycle).
    ///
    /// Для замкнутого многообразиевого узла возвращает соседей по циклу;
    /// для открытой/не-многообразиевой окрестности возвращает ошибку.
    fn vertex_neighbor_cycle(&self, vertex: VertexId) -> Result<Vec<VertexId>, MeshEditError> {
        let mut links: BTreeMap<VertexId, Vec<VertexId>> = BTreeMap::new();
        let mut first_neighbor: Option<VertexId> = None;
        for face in self.faces.values() {
            let vertices = face.vertices();
            for index in 0..vertices.len() {
                if vertices[index] != vertex {
                    continue;
                }
                let previous = vertices[(index + vertices.len() - 1) % vertices.len()];
                let next = vertices[(index + 1) % vertices.len()];
                links.entry(previous).or_default().push(next);
                links.entry(next).or_default().push(previous);
                first_neighbor.get_or_insert(previous);
            }
        }
        let start = first_neighbor.ok_or_else(|| {
            MeshEditError::UnsupportedTopology(format!("vertex {vertex} has no incident faces"))
        })?;
        let mut cycle: Vec<VertexId> = Vec::new();
        let mut previous: Option<VertexId> = None;
        let mut current = start;
        let safety_limit = self.edges.len().saturating_add(1);
        loop {
            if cycle.len() > safety_limit {
                return Err(MeshEditError::InvalidMesh(
                    "vertex neighbor cycle did not close".to_owned(),
                ));
            }
            cycle.push(current);
            let neighbors = links.get(&current).ok_or_else(|| {
                MeshEditError::InvalidMesh("bevel link graph missing neighbor".to_owned())
            })?;
            let next = neighbors
                .iter()
                .copied()
                .find(|candidate| Some(*candidate) != previous)
                .ok_or_else(|| {
                    MeshEditError::UnsupportedTopology(
                        "vertex neighborhood is an open chain, not a closed ring".to_owned(),
                    )
                })?;
            previous = Some(current);
            current = next;
            if current == start {
                break;
            }
        }
        Ok(cycle)
    }

    /// Разворачивает только что созданную грань, если её обмотка совпадает
    /// с обмоткой соседних граней по большинству общих рёбер (для согласованной
    /// многообразиевой обмотки соседние грани проходят общее ребро в разных
    /// направлениях).
    fn orient_new_face(&mut self, new_face_id: FaceId) -> Result<(), MeshEditError> {
        let new_face = self
            .faces
            .get(&new_face_id)
            .ok_or(MeshEditError::MissingFace(new_face_id))?
            .clone();
        let new_vertices = new_face.vertices().to_vec();
        let mut same_direction = 0usize;
        let mut opposite_direction = 0usize;
        for index in 0..new_vertices.len() {
            let a = new_vertices[index];
            let b = new_vertices[(index + 1) % new_vertices.len()];
            let key = EdgeKey::new(a, b);
            let new_forward = a == key.a;
            for (other_id, other_face) in &self.faces {
                if *other_id == new_face_id {
                    continue;
                }
                let other_vertices = other_face.vertices();
                let mut found = false;
                for j in 0..other_vertices.len() {
                    let x = other_vertices[j];
                    let y = other_vertices[(j + 1) % other_vertices.len()];
                    if EdgeKey::new(x, y) == key {
                        let other_forward = x == key.a;
                        if new_forward == other_forward {
                            same_direction += 1;
                        } else {
                            opposite_direction += 1;
                        }
                        found = true;
                        break;
                    }
                }
                if found {
                    break;
                }
            }
        }
        if same_direction > opposite_direction {
            if let Some(face) = self.faces.get_mut(&new_face_id) {
                face.vertices.reverse();
            }
        }
        Ok(())
    }

    /// Перестраивает одну затронутую bevel-грань: заменяет блоки выбранных
    /// рёбер и/или углы bevel-вершин на cut-вершины.
    fn bevel_rebuild_face(
        &mut self,
        face_id: FaceId,
        endpoints: &BTreeSet<VertexId>,
        selected_keys: &BTreeSet<EdgeKey>,
        cuts: &BTreeMap<EdgeKey, BevelCut>,
    ) -> Result<(), MeshEditError> {
        let face = self
            .faces
            .get(&face_id)
            .ok_or(MeshEditError::MissingFace(face_id))?
            .clone();
        let vertices = face.vertices();
        let count = vertices.len();
        // Precompute selected-edge block starts and their second positions so
        // that a block wrapping across the last->first vertex is handled.
        let mut block_start: BTreeSet<usize> = BTreeSet::new();
        let mut block_second: BTreeSet<usize> = BTreeSet::new();
        for index in 0..count {
            let vertex = vertices[index];
            let next = vertices[(index + 1) % count];
            if selected_keys.contains(&EdgeKey::new(vertex, next)) {
                block_start.insert(index);
                block_second.insert((index + 1) % count);
            }
        }
        let mut rebuilt: Vec<VertexId> = Vec::with_capacity(count + 2);
        for index in 0..count {
            let vertex = vertices[index];
            let next = vertices[(index + 1) % count];
            if block_start.contains(&index) {
                let previous = vertices[(index + count - 1) % count];
                let after_next = vertices[(index + 2) % count];
                let first_cut = cuts
                    .get(&EdgeKey::new(vertex, previous))
                    .ok_or_else(|| {
                        MeshEditError::InvalidMesh("bevel: missing cut at edge start".to_owned())
                    })?
                    .id;
                let second_cut = cuts
                    .get(&EdgeKey::new(next, after_next))
                    .ok_or_else(|| {
                        MeshEditError::InvalidMesh("bevel: missing cut at edge end".to_owned())
                    })?
                    .id;
                rebuilt.push(first_cut);
                rebuilt.push(second_cut);
            } else if block_second.contains(&index) {
                // Emitted together with the block start; skip.
            } else if endpoints.contains(&vertex) {
                let previous = vertices[(index + count - 1) % count];
                let previous_cut = cuts
                    .get(&EdgeKey::new(vertex, previous))
                    .ok_or_else(|| {
                        MeshEditError::InvalidMesh("bevel: missing corner cut".to_owned())
                    })?
                    .id;
                let next_cut = cuts
                    .get(&EdgeKey::new(vertex, next))
                    .ok_or_else(|| {
                        MeshEditError::InvalidMesh("bevel: missing corner cut".to_owned())
                    })?
                    .id;
                rebuilt.push(previous_cut);
                rebuilt.push(next_cut);
            } else {
                rebuilt.push(vertex);
            }
        }
        if rebuilt.len() < 3 {
            return Err(MeshEditError::InvalidFace(
                "bevel would collapse a face below 3 vertices".to_owned(),
            ));
        }
        if rebuilt.len() > MAX_FACE_VERTICES {
            return Err(MeshEditError::LimitExceeded(format!(
                "bevel face vertices {} > {MAX_FACE_VERTICES}",
                rebuilt.len()
            )));
        }
        for pair in rebuilt.windows(2) {
            if pair[0] == pair[1] {
                return Err(MeshEditError::InvalidFace(
                    "bevel produced adjacent duplicate vertices".to_owned(),
                ));
            }
        }
        if rebuilt.first() == rebuilt.last() {
            return Err(MeshEditError::InvalidFace(
                "bevel produced a repeated closing vertex".to_owned(),
            ));
        }
        self.replace_face_vertices(face_id, rebuilt)?;
        Ok(())
    }

    /// Снимает фаску (bevel) с выбранных рёбер: строит полосу фаски и
    /// корректно обрабатывает угловые вершины (corner-face для степеней >3).
    ///
    /// Контракт версии v1:
    /// - каждое ребро должно быть многообразиевым (ровно 2 инцидентные грани);
    /// - выбранные рёбра не должны иметь общих вершин и не должны соединяться
    ///   друг с другом через другое ребро (изолированные рёбра/цепочки
    ///   обрабатываются по отдельности);
    /// - `width` обязан быть конечным, > 0 и меньше длины каждого рассекаемого
    ///   прилегающего ребра.
    ///
    /// Возвращает ID новых граней (полосы и угловые заглушки). Операция
    /// транзакционна и полностью откатывается через undo (снимок сетки).
    pub fn bevel_edges(
        &mut self,
        edge_ids: &[EdgeId],
        width: f32,
    ) -> Result<Vec<FaceId>, MeshEditError> {
        validate_id_list_edges(edge_ids)?;
        ensure_finite_f32(width, "bevel width")?;
        if width <= 0.0 {
            return Err(MeshEditError::InvalidMesh(
                "bevel width must be > 0".to_owned(),
            ));
        }
        let selection = self.bevel_validate_selection(edge_ids)?;
        let cut_specs = self.bevel_plan_cuts(&selection, width)?;

        if self
            .vertices
            .len()
            .checked_add(cut_specs.len())
            .ok_or_else(|| MeshEditError::Overflow("vertex count".to_owned()))?
            > MAX_EDIT_VERTICES
        {
            return Err(MeshEditError::LimitExceeded(
                "bevel would exceed MAX_EDIT_VERTICES".to_owned(),
            ));
        }
        if self
            .faces
            .len()
            .checked_add(selection.selected.len())
            .ok_or_else(|| MeshEditError::Overflow("face count".to_owned()))?
            > MAX_EDIT_FACES
        {
            return Err(MeshEditError::LimitExceeded(
                "bevel would exceed MAX_EDIT_FACES".to_owned(),
            ));
        }

        let seam_keys: BTreeSet<EdgeKey> = self
            .uv_seams
            .iter()
            .filter_map(|seam_id| self.edges.get(seam_id).map(|e| EdgeKey::new(e.a, e.b)))
            .collect();

        let mut snapshot = self.clone();
        let mut cuts: BTreeMap<EdgeKey, BevelCut> = BTreeMap::new();
        for spec in cut_specs {
            let id = snapshot.add_vertex(spec.attributes)?;
            cuts.insert(
                spec.key,
                BevelCut {
                    near: spec.near,
                    far: spec.far,
                    id,
                },
            );
        }

        let affected_faces: Vec<FaceId> = self
            .faces
            .iter()
            .filter_map(|(face_id, face)| {
                if face
                    .vertices()
                    .iter()
                    .any(|v| selection.endpoints.contains(v))
                {
                    Some(*face_id)
                } else {
                    None
                }
            })
            .collect();
        for face_id in affected_faces {
            snapshot.bevel_rebuild_face(
                face_id,
                &selection.endpoints,
                &selection.selected_keys,
                &cuts,
            )?;
        }

        let mut new_faces: Vec<FaceId> = Vec::new();
        self.bevel_build_corners(&mut snapshot, &selection, &cuts, &mut new_faces)?;
        self.bevel_build_strips(&mut snapshot, &selection, &cuts, &mut new_faces)?;
        Self::bevel_remove_endpoints(&mut snapshot, &selection.endpoints)?;

        // Seam marks transfer to the surviving far sub-edge of each cut.
        for (key, cut) in &cuts {
            if seam_keys.contains(key) {
                if let Some(sub_edge) = snapshot.edge_id_for_vertices(cut.id, cut.far) {
                    snapshot.uv_seams.insert(sub_edge);
                }
            }
        }

        snapshot.validate_invariants()?;
        *self = snapshot;
        Ok(new_faces)
    }

    fn bevel_validate_selection(
        &self,
        edge_ids: &[EdgeId],
    ) -> Result<BevelSelection, MeshEditError> {
        let mut selected: Vec<(EdgeId, MeshEdge)> = Vec::new();
        for &edge_id in edge_ids {
            let edge = *self
                .edges
                .get(&edge_id)
                .ok_or(MeshEditError::MissingEdge(edge_id))?;
            selected.push((edge_id, edge));
        }
        let edge_faces = self.edge_face_users_map();
        for (edge_id, edge) in &selected {
            let key = EdgeKey::new(edge.a, edge.b);
            let users = edge_faces.get(&key).map_or(0, Vec::len);
            if users != 2 {
                return Err(MeshEditError::UnsupportedTopology(format!(
                    "bevel edge {edge_id} has {users} incident faces; exactly 2 required"
                )));
            }
        }
        let mut endpoints: BTreeSet<VertexId> = BTreeSet::new();
        for (_, edge) in &selected {
            if !endpoints.insert(edge.a) || !endpoints.insert(edge.b) {
                return Err(MeshEditError::UnsupportedTopology(
                    "bevel of connected edge chains (shared vertices) is not supported; \
                     apply bevel to separated edges"
                        .to_owned(),
                ));
            }
        }
        let mut neighbors: BTreeMap<VertexId, BTreeSet<VertexId>> = BTreeMap::new();
        for edge in self.edges.values() {
            neighbors.entry(edge.a).or_default().insert(edge.b);
            neighbors.entry(edge.b).or_default().insert(edge.a);
        }
        let selected_keys: BTreeSet<EdgeKey> = selected
            .iter()
            .map(|(_, edge)| EdgeKey::new(edge.a, edge.b))
            .collect();
        // Isolation: no non-selected edge may join two bevel endpoints.
        for (_, edge) in &selected {
            for vertex in [edge.a, edge.b] {
                if let Some(adjacent) = neighbors.get(&vertex) {
                    for &other in adjacent {
                        if other == edge.a || other == edge.b {
                            continue;
                        }
                        if endpoints.contains(&other) {
                            return Err(MeshEditError::UnsupportedTopology(
                                "selected bevel edges are linked through another edge; \
                                 bevel them separately"
                                    .to_owned(),
                            ));
                        }
                    }
                }
            }
        }
        Ok(BevelSelection {
            selected,
            edge_faces,
            endpoints,
            neighbors,
            selected_keys,
        })
    }

    fn bevel_plan_cuts(
        &self,
        selection: &BevelSelection,
        width: f32,
    ) -> Result<Vec<BevelCutSpec>, MeshEditError> {
        let width_f64 = f64::from(width);
        let mut cut_specs: Vec<BevelCutSpec> = Vec::new();
        let mut planned_keys: BTreeSet<EdgeKey> = BTreeSet::new();
        for (_, edge) in &selection.selected {
            for vertex in [edge.a, edge.b] {
                let counterpart = if vertex == edge.a { edge.b } else { edge.a };
                let adjacent = selection
                    .neighbors
                    .get(&vertex)
                    .cloned()
                    .unwrap_or_default();
                for other in adjacent {
                    if other == counterpart {
                        continue;
                    }
                    let key = EdgeKey::new(vertex, other);
                    if !planned_keys.insert(key) {
                        continue;
                    }
                    let near_vertex = self
                        .vertices
                        .get(&vertex)
                        .ok_or(MeshEditError::MissingVertex(vertex))?;
                    let far_vertex = self
                        .vertices
                        .get(&other)
                        .ok_or(MeshEditError::MissingVertex(other))?;
                    let dx = f64::from(near_vertex.position[0]) - f64::from(far_vertex.position[0]);
                    let dy = f64::from(near_vertex.position[1]) - f64::from(far_vertex.position[1]);
                    let dz = f64::from(near_vertex.position[2]) - f64::from(far_vertex.position[2]);
                    let length = (dx * dx + dy * dy + dz * dz).sqrt();
                    if !length.is_finite() || length <= f64::from(crate::ga::EPSILON) {
                        return Err(MeshEditError::InvalidMesh(format!(
                            "bevel adjacent edge {key} is degenerate"
                        )));
                    }
                    if width_f64 >= length {
                        return Err(MeshEditError::InvalidMesh(format!(
                            "bevel width {width} is not smaller than adjacent edge length \
                             {length:.6} for edge {key}"
                        )));
                    }
                    let t = (width_f64 / length) as f32;
                    let attributes = interpolate_vertex_attributes(near_vertex, far_vertex, t)?;
                    cut_specs.push(BevelCutSpec {
                        key,
                        near: vertex,
                        far: other,
                        attributes,
                    });
                }
            }
        }
        Ok(cut_specs)
    }

    fn bevel_build_corners(
        &self,
        snapshot: &mut Self,
        selection: &BevelSelection,
        cuts: &BTreeMap<EdgeKey, BevelCut>,
        new_faces: &mut Vec<FaceId>,
    ) -> Result<(), MeshEditError> {
        // Corner fill faces for high-degree endpoints (>= 3 cut edges).
        for &endpoint in &selection.endpoints {
            let cut_count = cuts
                .keys()
                .filter(|key| key.a == endpoint || key.b == endpoint)
                .count();
            if cut_count < 3 {
                // Degree-3 endpoint: the strip end edge coincides with the
                // trimmed neighbor face's cut edge, so no corner polygon.
                continue;
            }
            let cycle = self.vertex_neighbor_cycle(endpoint)?;
            let selected_counterpart = selection
                .selected
                .iter()
                .find_map(|(_, edge)| {
                    if edge.a == endpoint {
                        Some(edge.b)
                    } else if edge.b == endpoint {
                        Some(edge.a)
                    } else {
                        None
                    }
                })
                .ok_or_else(|| {
                    MeshEditError::InvalidMesh("bevel endpoint missing counterpart".to_owned())
                })?;
            let mut ordered = cycle;
            if let Some(position) = ordered.iter().position(|v| *v == selected_counterpart) {
                ordered.rotate_left(position);
            }
            // ordered[0] is the selected counterpart; the rest are ring neighbors.
            let corner_vertices: Vec<VertexId> = ordered
                .iter()
                .skip(1)
                .filter_map(|neighbor| {
                    cuts.get(&EdgeKey::new(endpoint, *neighbor))
                        .map(|cut| cut.id)
                })
                .collect();
            if corner_vertices.len() >= 3 {
                if corner_vertices.len() > MAX_FACE_VERTICES {
                    return Err(MeshEditError::LimitExceeded(format!(
                        "bevel corner vertices {} > {MAX_FACE_VERTICES}",
                        corner_vertices.len()
                    )));
                }
                let corner_id = snapshot.add_face_in_place(corner_vertices)?;
                snapshot.orient_new_face(corner_id)?;
                new_faces.push(corner_id);
            }
        }
        Ok(())
    }

    fn bevel_build_strips(
        &self,
        snapshot: &mut Self,
        selection: &BevelSelection,
        cuts: &BTreeMap<EdgeKey, BevelCut>,
        new_faces: &mut Vec<FaceId>,
    ) -> Result<(), MeshEditError> {
        // One strip face per selected edge.
        for (edge_id, edge) in &selection.selected {
            let key = EdgeKey::new(edge.a, edge.b);
            let users = selection
                .edge_faces
                .get(&key)
                .ok_or(MeshEditError::MissingEdge(*edge_id))?;
            if users.len() != 2 {
                return Err(MeshEditError::UnsupportedTopology(
                    "bevel edge lost its two faces during build".to_owned(),
                ));
            }
            let mut strip_vertices: Vec<VertexId> = Vec::with_capacity(4);
            let mut material = 0u32;
            for face_id in users {
                let face = self
                    .faces
                    .get(face_id)
                    .ok_or(MeshEditError::MissingFace(*face_id))?;
                material = face.material_index;
                let vertices = face.vertices();
                let position = (0..vertices.len()).find(|&index| {
                    let x = vertices[index];
                    let y = vertices[(index + 1) % vertices.len()];
                    EdgeKey::new(x, y) == key
                });
                let index = position.ok_or_else(|| {
                    MeshEditError::InvalidMesh("bevel: edge not found in adjacent face".to_owned())
                })?;
                let x = vertices[index];
                let y = vertices[(index + 1) % vertices.len()];
                let previous = vertices[(index + vertices.len() - 1) % vertices.len()];
                let after = vertices[(index + 2) % vertices.len()];
                let cut_x = cuts
                    .get(&EdgeKey::new(x, previous))
                    .ok_or_else(|| {
                        MeshEditError::InvalidMesh("bevel strip missing start cut".to_owned())
                    })?
                    .id;
                let cut_y = cuts
                    .get(&EdgeKey::new(y, after))
                    .ok_or_else(|| {
                        MeshEditError::InvalidMesh("bevel strip missing end cut".to_owned())
                    })?
                    .id;
                strip_vertices.push(cut_x);
                strip_vertices.push(cut_y);
            }
            if strip_vertices.len() != 4 {
                return Err(MeshEditError::InvalidMesh(
                    "bevel strip must have 4 vertices".to_owned(),
                ));
            }
            let strip_id = snapshot.add_face_in_place_with_material(strip_vertices, material)?;
            snapshot.orient_new_face(strip_id)?;
            new_faces.push(strip_id);
        }
        Ok(())
    }

    fn bevel_remove_endpoints(
        snapshot: &mut Self,
        endpoints: &BTreeSet<VertexId>,
    ) -> Result<(), MeshEditError> {
        // Endpoint vertices are now unreferenced: remove them and verify no
        // edge still points at them.
        for &endpoint in endpoints {
            let referenced_by_face = snapshot
                .faces
                .values()
                .any(|face| face.vertices().contains(&endpoint));
            if referenced_by_face {
                return Err(MeshEditError::InvalidMesh(format!(
                    "bevel endpoint {endpoint} is still referenced by a face"
                )));
            }
            let referenced_by_edge = snapshot
                .edges
                .values()
                .any(|edge| edge.a == endpoint || edge.b == endpoint);
            if referenced_by_edge {
                return Err(MeshEditError::InvalidMesh(format!(
                    "bevel endpoint {endpoint} is still referenced by an edge"
                )));
            }
            snapshot
                .vertices
                .remove(&endpoint)
                .ok_or(MeshEditError::MissingVertex(endpoint))?;
        }
        Ok(())
    }
}

/// Шесть раз объёма тетраэдра для веера грани (знак используется для
/// определения ориентации замкнутого компонента).
fn triangle_volume6(p0: [f32; 3], p1: [f32; 3], p2: [f32; 3]) -> f64 {
    let cross = vec3_cross_f64(p1, p2);
    f64::from(p0[0]) * cross[0] + f64::from(p0[1]) * cross[1] + f64::from(p0[2]) * cross[2]
}

/// Каноническая сигнатура цикла вершин грани без учёта точки старта и
/// направления обхода. Две грани с одинаковой сигнатурой совпадают
/// геометрически (в том числе с развёрнутой обмоткой).
fn canonical_face_signature(vertices: &[VertexId]) -> Vec<VertexId> {
    let count = vertices.len();
    if count == 0 {
        return Vec::new();
    }
    let mut min_position = 0usize;
    for index in 1..count {
        if vertices[index] < vertices[min_position] {
            min_position = index;
        }
    }
    let forward: Vec<VertexId> = (0..count)
        .map(|offset| vertices[(min_position + offset) % count])
        .collect();
    let backward: Vec<VertexId> = (0..count)
        .map(|offset| vertices[(min_position + count - offset) % count])
        .collect();
    if backward < forward {
        backward
    } else {
        forward
    }
}

/// Признак вырожденной (нулевой площади) полигональной грани.
fn polygon_is_degenerate(positions: &[[f32; 3]]) -> bool {
    if positions.len() < 3 {
        return true;
    }
    let mut normal = [0.0f64; 3];
    let mut perimeter_sq = 0.0f64;
    for index in 0..positions.len() {
        let p0 = positions[index];
        let p1 = positions[(index + 1) % positions.len()];
        normal[0] += f64::from(p0[1] - p1[1]) * f64::from(p0[2] + p1[2]);
        normal[1] += f64::from(p0[2] - p1[2]) * f64::from(p0[0] + p1[0]);
        normal[2] += f64::from(p0[0] - p1[0]) * f64::from(p0[1] + p1[1]);
        let dx = f64::from(p1[0] - p0[0]);
        let dy = f64::from(p1[1] - p0[1]);
        let dz = f64::from(p1[2] - p0[2]);
        perimeter_sq += dx * dx + dy * dy + dz * dz;
    }
    let area_twice = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
    if !area_twice.is_finite() || !perimeter_sq.is_finite() {
        return true;
    }
    if perimeter_sq <= f64::from(crate::ga::EPSILON) {
        return true;
    }
    area_twice <= DEGENERATE_AREA_RATIO * perimeter_sq
}

struct WindingGraph {
    directions: BTreeMap<FaceId, BTreeMap<EdgeKey, bool>>,
    adjacency: BTreeMap<FaceId, Vec<(FaceId, EdgeKey)>>,
    boundary_keys: BTreeSet<EdgeKey>,
}

struct WindingPropagation {
    flip: BTreeMap<FaceId, bool>,
    components: Vec<Vec<FaceId>>,
}

impl EditableMesh {
    // ----- Нормали и обмотка ------------------------------------------------

    /// Разворачивает обмотку выбранных граней (меняет порядок вершин на
    /// обратный). Рёбра как неориентированные пары не меняются, поэтому
    /// таблица рёбер и счётчики ссылок остаются согласованными.
    ///
    /// Хранящиеся нормали вершин автоматически не инвертируются (они общие
    /// для нескольких граней); после массового разворота вызовите
    /// [`Self::recalculate_normals`].
    pub fn flip_faces(&mut self, face_ids: &[FaceId]) -> Result<(), MeshEditError> {
        let selected = self.selected_face_set(face_ids)?;
        for face_id in selected {
            let face = self
                .faces
                .get_mut(&face_id)
                .ok_or(MeshEditError::MissingFace(face_id))?;
            face.vertices.reverse();
        }
        Ok(())
    }

    /// Делает обмотку всех граней согласованной через распространение по
    /// общим рёбрам (как «Recalculate Outside»).
    ///
    /// Для каждого компонента связности граней ориентация семени (меньший
    /// `FaceId`) сохраняется; внутри замкнутого компонента знак объёма
    /// определяет наружу направленную обмотку (при отрицательном объёме
    /// весь компонент разворачивается). Открытые компоненты сохраняют
    /// ориентацию семени (направление «наружу» для них не определено).
    ///
    /// Возвращает число развёрнутых граней. При противоречивых ограничениях
    /// (неориентируемая поверхность) возвращает
    /// [`MeshEditError::UnsupportedTopology`] без мутации.
    pub fn make_winding_consistent(&mut self) -> Result<usize, MeshEditError> {
        let graph = self.build_winding_graph();
        let WindingPropagation {
            mut flip,
            components,
        } = self.propagate_winding(&graph)?;

        // Orient closed components outward via signed volume.
        for component in &components {
            let is_open = component.iter().any(|face_id| {
                graph
                    .directions
                    .get(face_id)
                    .is_some_and(|map| map.keys().any(|key| graph.boundary_keys.contains(key)))
            });
            if is_open {
                continue;
            }
            let mut signed6 = 0.0f64;
            let mut magnitude6 = 0.0f64;
            for face_id in component {
                let face = self
                    .faces
                    .get(face_id)
                    .ok_or(MeshEditError::MissingFace(*face_id))?;
                let positions = face_positions(self, face)?;
                let do_flip = flip.get(face_id).copied().unwrap_or(false);
                for index in 1..positions.len().saturating_sub(1) {
                    let (p0, p1, p2) = if do_flip {
                        (positions[0], positions[index + 1], positions[index])
                    } else {
                        (positions[0], positions[index], positions[index + 1])
                    };
                    let volume6 = triangle_volume6(p0, p1, p2);
                    signed6 += volume6;
                    magnitude6 += volume6.abs();
                }
            }
            if magnitude6 > 0.0 && signed6 < -1e-12 * magnitude6 {
                for face_id in component {
                    if let Some(value) = flip.get_mut(face_id) {
                        *value = !*value;
                    }
                }
            }
        }

        let flipped_count = flip.values().filter(|value| **value).count();
        let mut snapshot = self.clone();
        for (face_id, should_flip) in &flip {
            if *should_flip {
                let face = snapshot
                    .faces
                    .get_mut(face_id)
                    .ok_or(MeshEditError::MissingFace(*face_id))?;
                face.vertices.reverse();
            }
        }
        snapshot.validate_invariants()?;
        *self = snapshot;
        Ok(flipped_count)
    }

    fn build_winding_graph(&self) -> WindingGraph {
        let edge_faces = self.edge_face_users_map();
        let mut directions: BTreeMap<FaceId, BTreeMap<EdgeKey, bool>> = BTreeMap::new();
        for (face_id, face) in &self.faces {
            let mut map = BTreeMap::new();
            let vertices = face.vertices();
            for index in 0..vertices.len() {
                let a = vertices[index];
                let b = vertices[(index + 1) % vertices.len()];
                let key = EdgeKey::new(a, b);
                map.insert(key, a == key.a);
            }
            directions.insert(*face_id, map);
        }
        let mut adjacency: BTreeMap<FaceId, Vec<(FaceId, EdgeKey)>> = BTreeMap::new();
        let mut boundary_keys: BTreeSet<EdgeKey> = BTreeSet::new();
        for (key, users) in &edge_faces {
            if users.len() == 1 {
                boundary_keys.insert(*key);
            }
            if users.len() == 2 {
                adjacency
                    .entry(users[0])
                    .or_default()
                    .push((users[1], *key));
                adjacency
                    .entry(users[1])
                    .or_default()
                    .push((users[0], *key));
            }
        }
        WindingGraph {
            directions,
            adjacency,
            boundary_keys,
        }
    }

    fn propagate_winding(&self, graph: &WindingGraph) -> Result<WindingPropagation, MeshEditError> {
        let mut flip: BTreeMap<FaceId, bool> = BTreeMap::new();
        let mut components: Vec<Vec<FaceId>> = Vec::new();
        for &seed in self.faces.keys() {
            if flip.contains_key(&seed) {
                continue;
            }
            let mut component: Vec<FaceId> = Vec::new();
            let mut queue: Vec<FaceId> = vec![seed];
            flip.insert(seed, false);
            while let Some(face_id) = queue.pop() {
                component.push(face_id);
                let Some(neighbors) = graph.adjacency.get(&face_id) else {
                    continue;
                };
                for (neighbor_id, key) in neighbors {
                    let face_forward = graph
                        .directions
                        .get(&face_id)
                        .and_then(|map| map.get(key))
                        .copied()
                        .ok_or_else(|| {
                            MeshEditError::InvalidMesh(
                                "winding propagation missing direction".to_owned(),
                            )
                        })?;
                    let neighbor_forward = graph
                        .directions
                        .get(neighbor_id)
                        .and_then(|map| map.get(key))
                        .copied()
                        .ok_or_else(|| {
                            MeshEditError::InvalidMesh(
                                "winding propagation missing neighbor direction".to_owned(),
                            )
                        })?;
                    let face_flip = flip
                        .get(&face_id)
                        .copied()
                        .ok_or_else(|| MeshEditError::InvalidMesh("flip state".to_owned()))?;
                    let effective_face = face_forward ^ face_flip;
                    // Consistent winding traverses a shared edge oppositely.
                    let desired_neighbor_effective = !effective_face;
                    let required_neighbor_flip = neighbor_forward ^ desired_neighbor_effective;
                    if let Some(existing) = flip.get(neighbor_id) {
                        if *existing != required_neighbor_flip {
                            return Err(MeshEditError::UnsupportedTopology(format!(
                                "non-orientable adjacency between {face_id} and {neighbor_id}"
                            )));
                        }
                    } else {
                        flip.insert(*neighbor_id, required_neighbor_flip);
                        queue.push(*neighbor_id);
                    }
                }
            }
            components.push(component);
        }
        Ok(WindingPropagation { flip, components })
    }

    /// Сбрасывает нормали выбранных вершин в `None`. Пустой список означает
    /// «все вершины». Возвращает число реально сброшенных нормалей.
    pub fn clear_normals(&mut self, vertex_ids: &[VertexId]) -> Result<usize, MeshEditError> {
        let targets: Vec<VertexId> = if vertex_ids.is_empty() {
            self.vertices.keys().copied().collect()
        } else {
            validate_id_list_vertices(vertex_ids)?;
            for &id in vertex_ids {
                if !self.vertices.contains_key(&id) {
                    return Err(MeshEditError::MissingVertex(id));
                }
            }
            vertex_ids.to_vec()
        };
        let mut cleared = 0usize;
        for id in targets {
            if let Some(vertex) = self.vertices.get_mut(&id) {
                if vertex.normal.is_some() {
                    vertex.normal = None;
                    cleared = cleared.saturating_add(1);
                }
            }
        }
        Ok(cleared)
    }

    // ----- Валидация топологии ---------------------------------------------

    /// Полный отчёт о топологии/нормалях/материалах. Не изменяет сетку и
    /// не считает открытые границы фатальной ошибкой (это предупреждение).
    #[must_use]
    pub fn validate_topology(&self) -> TopologyReport {
        let mut report = TopologyReport::default();

        for (edge_id, refcount) in &self.edge_refcount {
            match *refcount {
                1 => report.boundary_edges.push(*edge_id),
                2 => {}
                _ => report.non_manifold_edges.push(*edge_id),
            }
        }

        let mut used_vertices: BTreeSet<VertexId> = BTreeSet::new();
        for face in self.faces.values() {
            for vertex_id in face.vertices() {
                used_vertices.insert(*vertex_id);
            }
        }
        for vertex_id in self.vertices.keys() {
            if !used_vertices.contains(vertex_id) {
                report.isolated_vertices.push(*vertex_id);
            }
            let missing_normal = self
                .vertices
                .get(vertex_id)
                .map_or(true, |vertex| vertex.normal.is_none());
            if missing_normal {
                report.vertices_without_normals.push(*vertex_id);
            }
        }

        for (face_id, face) in &self.faces {
            let degenerate = match face_positions(self, face) {
                Ok(positions) => polygon_is_degenerate(&positions),
                Err(_) => true,
            };
            if degenerate {
                report.zero_area_faces.push(*face_id);
            }
            if face.material_index as usize >= self.material_slots.len() {
                report.faces_with_invalid_material.push(*face_id);
            }
        }

        let mut first_signature: BTreeMap<Vec<VertexId>, FaceId> = BTreeMap::new();
        for (face_id, face) in &self.faces {
            let signature = canonical_face_signature(face.vertices());
            if let Some(first_id) = first_signature.get(&signature) {
                report.duplicate_faces.push(DuplicateFacePair {
                    first: *first_id,
                    second: *face_id,
                });
            } else {
                first_signature.insert(signature, *face_id);
            }
        }

        // Winding consistency across manifold edges.
        let mut directed_users: BTreeMap<EdgeId, Vec<bool>> = BTreeMap::new();
        for face in self.faces.values() {
            let vertices = face.vertices();
            for index in 0..vertices.len() {
                let a = vertices[index];
                let b = vertices[(index + 1) % vertices.len()];
                let key = EdgeKey::new(a, b);
                if let Some(edge_id) = self.edge_lookup.get(&key) {
                    directed_users.entry(*edge_id).or_default().push(a == key.a);
                }
            }
        }
        for (edge_id, directions) in directed_users {
            if directions.len() == 2 && directions[0] == directions[1] {
                report.inconsistent_winding_edges.push(edge_id);
            }
        }

        report
    }

    /// Строгая проверка: возвращает типизированную ошибку, если отчёт
    /// содержит ошибки топологии (предупреждения допустимы).
    pub fn ensure_topology_valid(&self) -> Result<(), MeshEditError> {
        let report = self.validate_topology();
        if report.has_errors() {
            return Err(MeshEditError::InvalidMesh(format!(
                "ошибки топологии: non_manifold={}, zero_area={}, duplicates={}, \
                 inconsistent_winding={}, invalid_material={}",
                report.non_manifold_edges.len(),
                report.zero_area_faces.len(),
                report.duplicate_faces.len(),
                report.inconsistent_winding_edges.len(),
                report.faces_with_invalid_material.len()
            )));
        }
        Ok(())
    }
}

/// Снимок состояния вершины для undo.
#[derive(Clone, Debug, PartialEq)]
pub struct VertexState {
    /// Stable vertex identifier.
    pub id: VertexId,
    /// Vertex snapshot restored by undo.
    pub vertex: MeshVertex,
}

#[derive(Clone, Debug, PartialEq)]
/// Reversible mesh edit command with deterministic validation.
pub enum MeshEditCommand {
    /// Добавить вершину. `desired_id` не поддерживается (ID стабильно выделяются).
    AddVertex {
        /// Vertex attributes to insert.
        vertex: MeshVertex,
    },
    /// Удалить вершину (с очисткой инцидентных граней/рёбер).
    RemoveVertex {
        /// Vertex identifier to remove.
        id: VertexId,
    },
    /// Установить позицию вершины.
    SetVertexPosition {
        /// Vertex identifier to update.
        id: VertexId,
        /// New position in mesh space.
        position: [f32; 3],
    },
    /// Переместить выделенные вершины.
    TranslateVertices {
        /// Vertices to translate.
        ids: Vec<VertexId>,
        /// Translation vector in mesh space.
        delta: [f32; 3],
    },
    /// Повернуть выделенные вершины вокруг pivot.
    RotateVertices {
        /// Vertices to rotate.
        ids: Vec<VertexId>,
        /// Rotation axis (normalized on use).
        axis: [f32; 3],
        /// Rotation angle in radians.
        angle_radians: f32,
        /// Pivot point in mesh space.
        pivot: [f32; 3],
    },
    /// Масштабировать выделенные вершины вокруг pivot.
    ScaleVertices {
        /// Vertices to scale.
        ids: Vec<VertexId>,
        /// Per-axis scale factors.
        scale: Scale3,
        /// Pivot point in mesh space.
        pivot: [f32; 3],
    },
    /// Жёсткая трансформация мотора для выделенных вершин.
    TransformVerticesRigid {
        /// Vertices to transform.
        ids: Vec<VertexId>,
        /// Rigid transform motor.
        motor: Motor,
    },
    /// Добавить грань (треугольник/полигон).
    AddFace {
        /// Vertices of the new face in winding order.
        vertices: Vec<VertexId>,
    },
    /// Удалить грань.
    RemoveFace {
        /// Face identifier to remove.
        id: FaceId,
    },
    /// Зарезервировано для ч.2: extrude/bevel/inset/loop-cut.
    /// Extrude selected faces as a region.
    ExtrudeFaces {
        /// Faces to extrude.
        face_ids: Vec<FaceId>,
        /// Extrusion distance along per-face/per-vertex normals when `direction` is None.
        distance: f32,
        /// Optional explicit offset vector applied to all cap vertices.
        direction: Option<[f32; 3]>,
    },
    /// Inset selected faces.
    InsetFaces {
        /// Faces to inset.
        face_ids: Vec<FaceId>,
        /// Inset amount in [0.0, 1.0] relative to centroid-to-vertex distance.
        thickness: f32,
        /// Optional depth offset along face normal.
        depth: f32,
    },
    /// Split an edge by inserting a vertex at parameter t in (0, 1).
    SplitEdge {
        /// Edge to split.
        edge_id: EdgeId,
        /// Split parameter along the edge in `(0, 1)`.
        t: f32,
    },
    /// Split a face by inserting an edge between two non-adjacent vertices of the face.
    SplitFace {
        /// Face to split.
        face_id: FaceId,
        /// First vertex of the new internal edge.
        vertex_a: VertexId,
        /// Second vertex of the new internal edge.
        vertex_b: VertexId,
    },
    /// Weld/merge vertices into one vertex. First vertex is the stable kept ID.
    WeldVertices {
        /// Vertices to merge; the first is the kept stable identifier.
        vertex_ids: Vec<VertexId>,
        /// Optional target position; when None uses centroid of merged vertices.
        target_position: Option<[f32; 3]>,
    },
    /// Merge selected vertices that are within `distance` of each other.
    MergeVerticesByDistance {
        /// Candidate vertices to merge.
        vertex_ids: Vec<VertexId>,
        /// Maximum merge distance in mesh units.
        distance: f32,
    },
    /// Recalculate vertex normals from face geometry.
    RecalculateNormals {
        /// Vertices to update. Empty means all vertices.
        vertex_ids: Vec<VertexId>,
        /// Smoothing angle threshold in radians. Adjacent face normals are averaged
        /// when the angle between them is <= threshold.
        smoothing_angle_radians: f32,
    },
    /// Add a material slot to the palette.
    AddMaterialSlot {
        /// Material slot to append.
        slot: MaterialSlot,
    },
    /// Rename/update a material slot.
    UpdateMaterialSlot {
        /// Index of the slot to update.
        index: u32,
        /// New display name.
        name: String,
        /// New optional material asset reference.
        material_ref: Option<String>,
    },
    /// Remove a material slot, remapping faces to `fallback` (pre-removal index).
    RemoveMaterialSlot {
        /// Index of the slot to remove.
        index: u32,
        /// Replacement slot index (pre-removal).
        fallback: u32,
    },
    /// Assign a material slot to faces.
    AssignFaceMaterial {
        /// Faces to reassign.
        face_ids: Vec<FaceId>,
        /// Target material slot index.
        material_index: u32,
    },
    /// Set one vertex UV.
    SetVertexUv {
        /// Vertex identifier.
        id: VertexId,
        /// New texture coordinates.
        uv: [f32; 2],
    },
    /// Affine UV transform for selected vertices.
    TransformUvs {
        /// Vertices whose UVs are transformed.
        ids: Vec<VertexId>,
        /// Per-axis UV scale factors.
        scale: [f32; 2],
        /// UV translation offset.
        offset: [f32; 2],
        /// UV pivot point.
        pivot: [f32; 2],
    },
    /// Mark/clear UV seams on edges.
    SetUvSeam {
        /// Edges to update.
        edge_ids: Vec<EdgeId>,
        /// Whether the edges are marked as seams.
        seam: bool,
    },
    /// Snap vertices to grid/vertices/points.
    SnapVertices {
        /// Vertices to snap.
        ids: Vec<VertexId>,
        /// Snap target specification.
        target: SnapTarget,
    },
    /// Loop-cut the quad ring through an edge.
    LoopCut {
        /// Edge crossed by the loop cut.
        edge_id: EdgeId,
        /// Position along the edge in `(0, 1)`.
        t: f32,
    },
    /// Bevel (chamfer) selected manifold edges.
    BevelEdges {
        /// Edges to bevel.
        edge_ids: Vec<EdgeId>,
        /// Bevel width in mesh units.
        width: f32,
    },
    /// Reverse face winding.
    FlipFaces {
        /// Faces whose winding is reversed.
        face_ids: Vec<FaceId>,
    },
    /// Propagate consistent winding across the mesh.
    MakeWindingConsistent,
    /// Clear stored normals (empty list = all vertices).
    ClearNormals {
        /// Vertices whose normals are cleared.
        vertex_ids: Vec<VertexId>,
    },
    /// Atomic batch: all sub-commands succeed or none mutate; one undo entry.
    Batch {
        /// Sub-commands executed atomically in order.
        commands: Vec<MeshEditCommand>,
    },
}

impl MeshEditCommand {
    #[must_use]
    /// Return the stable command name used in history metadata.
    pub fn name(&self) -> &'static str {
        match self {
            Self::AddVertex { .. } => "add_vertex",
            Self::RemoveVertex { .. } => "remove_vertex",
            Self::SetVertexPosition { .. } => "set_vertex_position",
            Self::TranslateVertices { .. } => "translate_vertices",
            Self::RotateVertices { .. } => "rotate_vertices",
            Self::ScaleVertices { .. } => "scale_vertices",
            Self::TransformVerticesRigid { .. } => "transform_vertices_rigid",
            Self::AddFace { .. } => "add_face",
            Self::RemoveFace { .. } => "remove_face",
            Self::ExtrudeFaces { .. } => "extrude_faces",
            Self::InsetFaces { .. } => "inset_faces",
            Self::SplitEdge { .. } => "split_edge",
            Self::SplitFace { .. } => "split_face",
            Self::WeldVertices { .. } => "weld_vertices",
            Self::MergeVerticesByDistance { .. } => "merge_vertices_by_distance",
            Self::RecalculateNormals { .. } => "recalculate_normals",
            Self::AddMaterialSlot { .. } => "add_material_slot",
            Self::UpdateMaterialSlot { .. } => "update_material_slot",
            Self::RemoveMaterialSlot { .. } => "remove_material_slot",
            Self::AssignFaceMaterial { .. } => "assign_face_material",
            Self::SetVertexUv { .. } => "set_vertex_uv",
            Self::TransformUvs { .. } => "transform_uvs",
            Self::SetUvSeam { .. } => "set_uv_seam",
            Self::SnapVertices { .. } => "snap_vertices",
            Self::LoopCut { .. } => "loop_cut",
            Self::BevelEdges { .. } => "bevel_edges",
            Self::FlipFaces { .. } => "flip_faces",
            Self::MakeWindingConsistent => "make_winding_consistent",
            Self::ClearNormals { .. } => "clear_normals",
            Self::Batch { .. } => "batch",
        }
    }

    fn validate(&self) -> Result<(), MeshEditError> {
        match self {
            Self::AddVertex { .. }
            | Self::RemoveVertex { .. }
            | Self::SetVertexPosition { .. }
            | Self::TranslateVertices { .. }
            | Self::RotateVertices { .. }
            | Self::ScaleVertices { .. }
            | Self::TransformVerticesRigid { .. } => self.validate_vertex_command(),
            Self::AddFace { .. }
            | Self::RemoveFace { .. }
            | Self::ExtrudeFaces { .. }
            | Self::InsetFaces { .. }
            | Self::SplitEdge { .. }
            | Self::SplitFace { .. } => self.validate_face_command(),
            Self::WeldVertices { .. }
            | Self::MergeVerticesByDistance { .. }
            | Self::RecalculateNormals { .. } => self.validate_weld_normal_command(),
            Self::AddMaterialSlot { .. }
            | Self::UpdateMaterialSlot { .. }
            | Self::RemoveMaterialSlot { .. }
            | Self::AssignFaceMaterial { .. }
            | Self::SetVertexUv { .. }
            | Self::TransformUvs { .. }
            | Self::SetUvSeam { .. }
            | Self::SnapVertices { .. }
            | Self::LoopCut { .. }
            | Self::BevelEdges { .. }
            | Self::FlipFaces { .. }
            | Self::MakeWindingConsistent
            | Self::ClearNormals { .. } => self.validate_extended_command(),
            Self::Batch { commands } => validate_batch_commands(commands),
        }
    }

    fn validate_extended_command(&self) -> Result<(), MeshEditError> {
        match self {
            Self::AddMaterialSlot { slot } => {
                // Construction already validates; re-check defensively.
                MaterialSlot::new(slot.name(), slot.material_ref())?;
                Ok(())
            }
            Self::UpdateMaterialSlot {
                index: _,
                name,
                material_ref,
            } => {
                // The slot index is checked against the live palette at apply.
                MaterialSlot::new(name, material_ref.as_deref())?;
                Ok(())
            }
            Self::RemoveMaterialSlot { index, fallback } => {
                // Indices are checked against the live palette at apply time;
                // here only structural sanity (fallback differs).
                if index == fallback {
                    return Err(MeshEditError::InvalidMesh(
                        "remove_material_slot fallback must differ from index".to_owned(),
                    ));
                }
                Ok(())
            }
            Self::AssignFaceMaterial {
                face_ids,
                material_index,
            } => {
                validate_id_list_faces(face_ids)?;
                // material index range is checked against the mesh at apply.
                let _ = material_index;
                Ok(())
            }
            Self::SetVertexUv { id, uv } => {
                if id.0 == 0 {
                    return Err(MeshEditError::InvalidId(
                        "vertex ID must not be 0".to_owned(),
                    ));
                }
                ensure_finite_vec2(*uv, "UV")
            }
            Self::TransformUvs {
                ids,
                scale,
                offset,
                pivot,
            } => {
                validate_id_list_vertices(ids)?;
                ensure_finite_vec2(*scale, "UV scale")?;
                ensure_finite_vec2(*offset, "UV offset")?;
                ensure_finite_vec2(*pivot, "UV pivot")
            }
            Self::SetUvSeam { edge_ids, .. } => validate_id_list_edges(edge_ids),
            Self::SnapVertices { ids, target } => {
                validate_id_list_vertices(ids)?;
                validate_snap_target(target)
            }
            Self::LoopCut { edge_id, t } => {
                if edge_id.0 == 0 {
                    return Err(MeshEditError::InvalidId("edge ID must not be 0".to_owned()));
                }
                ensure_finite_f32(*t, "loop-cut t")?;
                if *t <= 0.0 || *t >= 1.0 {
                    return Err(MeshEditError::InvalidMesh(
                        "loop-cut t must be in (0.0, 1.0)".to_owned(),
                    ));
                }
                Ok(())
            }
            Self::BevelEdges { edge_ids, width } => {
                validate_id_list_edges(edge_ids)?;
                ensure_finite_f32(*width, "bevel width")?;
                if *width <= 0.0 {
                    return Err(MeshEditError::InvalidMesh(
                        "bevel width must be > 0".to_owned(),
                    ));
                }
                Ok(())
            }
            Self::FlipFaces { face_ids } => validate_id_list_faces(face_ids),
            Self::ClearNormals { vertex_ids } => {
                if vertex_ids.is_empty() {
                    return Ok(());
                }
                validate_id_list_vertices(vertex_ids)
            }
            _ => Ok(()),
        }
    }

    fn validate_vertex_command(&self) -> Result<(), MeshEditError> {
        match self {
            Self::AddVertex { vertex } => {
                ensure_finite_vec3(vertex.position, "позиция вершины")?;
                ensure_finite_vec2(vertex.uv, "UV вершины")?;
                if let Some(normal) = vertex.normal {
                    ensure_finite_vec3(normal, "нормаль вершины")?;
                }
                Ok(())
            }
            Self::RemoveVertex { id } => {
                if id.0 == 0 {
                    return Err(MeshEditError::InvalidId("ID вершины равен 0".to_owned()));
                }
                Ok(())
            }
            Self::SetVertexPosition { id, position } => {
                if id.0 == 0 {
                    return Err(MeshEditError::InvalidId("ID вершины равен 0".to_owned()));
                }
                ensure_finite_vec3(*position, "позиция вершины")
            }
            Self::TranslateVertices { ids, delta } => {
                validate_id_list_vertices(ids)?;
                ensure_finite_vec3(*delta, "смещение")
            }
            Self::RotateVertices {
                ids,
                axis,
                angle_radians,
                pivot,
            } => {
                validate_id_list_vertices(ids)?;
                ensure_finite_vec3(*axis, "ось поворота")?;
                ensure_finite_f32(*angle_radians, "угол поворота")?;
                ensure_finite_vec3(*pivot, "центр поворота")
            }
            Self::ScaleVertices { ids, scale, pivot } => {
                validate_id_list_vertices(ids)?;
                Scale3::new(scale.factors)?;
                ensure_finite_vec3(*pivot, "центр масштаба")
            }
            Self::TransformVerticesRigid { ids, .. } => validate_id_list_vertices(ids),
            _ => Ok(()),
        }
    }

    fn validate_face_command(&self) -> Result<(), MeshEditError> {
        match self {
            Self::AddFace { vertices } => {
                validate_face_vertices(vertices)?;
                Ok(())
            }
            Self::RemoveFace { id } => {
                if id.0 == 0 {
                    return Err(MeshEditError::InvalidId("ID грани равен 0".to_owned()));
                }
                Ok(())
            }
            Self::ExtrudeFaces {
                face_ids,
                distance,
                direction,
            } => {
                validate_id_list_faces(face_ids)?;
                ensure_finite_f32(*distance, "extrude distance")?;
                if let Some(direction) = direction {
                    ensure_finite_vec3(*direction, "extrude direction")?;
                }
                Ok(())
            }
            Self::InsetFaces {
                face_ids,
                thickness,
                depth,
            } => {
                validate_id_list_faces(face_ids)?;
                ensure_finite_f32(*thickness, "inset thickness")?;
                ensure_finite_f32(*depth, "inset depth")?;
                if !(0.0..=1.0).contains(thickness) {
                    return Err(MeshEditError::InvalidMesh(
                        "inset thickness must be in [0.0, 1.0]".to_owned(),
                    ));
                }
                Ok(())
            }
            Self::SplitEdge { edge_id, t } => {
                if edge_id.0 == 0 {
                    return Err(MeshEditError::InvalidId("edge ID must not be 0".to_owned()));
                }
                ensure_finite_f32(*t, "split edge t")?;
                if *t <= 0.0 || *t >= 1.0 {
                    return Err(MeshEditError::InvalidMesh(
                        "split edge t must be in (0.0, 1.0)".to_owned(),
                    ));
                }
                Ok(())
            }
            Self::SplitFace {
                face_id,
                vertex_a,
                vertex_b,
            } => {
                if face_id.0 == 0 {
                    return Err(MeshEditError::InvalidId("face ID must not be 0".to_owned()));
                }
                if vertex_a.0 == 0 || vertex_b.0 == 0 {
                    return Err(MeshEditError::InvalidId(
                        "split face vertex ID must not be 0".to_owned(),
                    ));
                }
                if vertex_a == vertex_b {
                    return Err(MeshEditError::InvalidFace(
                        "split face vertices must be different".to_owned(),
                    ));
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn validate_weld_normal_command(&self) -> Result<(), MeshEditError> {
        match self {
            Self::WeldVertices {
                vertex_ids,
                target_position,
            } => {
                validate_id_list_vertices(vertex_ids)?;
                if vertex_ids.len() < 2 {
                    return Err(MeshEditError::InvalidMesh(
                        "weld requires at least 2 vertices".to_owned(),
                    ));
                }
                if let Some(position) = target_position {
                    ensure_finite_vec3(*position, "weld target position")?;
                }
                Ok(())
            }
            Self::MergeVerticesByDistance {
                vertex_ids,
                distance,
            } => {
                validate_id_list_vertices(vertex_ids)?;
                ensure_finite_f32(*distance, "merge distance")?;
                if *distance < 0.0 {
                    return Err(MeshEditError::InvalidMesh(
                        "merge distance must be >= 0.0".to_owned(),
                    ));
                }
                Ok(())
            }
            Self::RecalculateNormals {
                vertex_ids,
                smoothing_angle_radians,
            } => {
                if vertex_ids.len() > MAX_COMMAND_VERTICES {
                    return Err(MeshEditError::LimitExceeded(format!(
                        "vertex count in command {} > {MAX_COMMAND_VERTICES}",
                        vertex_ids.len()
                    )));
                }
                let mut seen = BTreeSet::new();
                for &id in vertex_ids {
                    if id.0 == 0 {
                        return Err(MeshEditError::InvalidId(
                            "vertex ID must not be 0".to_owned(),
                        ));
                    }
                    if !seen.insert(id) {
                        return Err(MeshEditError::DuplicateId(format!(
                            "vertex {id} repeated in command"
                        )));
                    }
                }
                ensure_finite_f32(*smoothing_angle_radians, "smoothing angle")?;
                if *smoothing_angle_radians < 0.0 || *smoothing_angle_radians > std::f32::consts::PI
                {
                    return Err(MeshEditError::InvalidMesh(
                        "smoothing angle must be in [0.0, PI]".to_owned(),
                    ));
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }
}

fn validate_id_list_vertices(ids: &[VertexId]) -> Result<(), MeshEditError> {
    if ids.is_empty() {
        return Err(MeshEditError::EmptySelection);
    }
    if ids.len() > MAX_COMMAND_VERTICES {
        return Err(MeshEditError::LimitExceeded(format!(
            "число вершин в команде {} > {MAX_COMMAND_VERTICES}",
            ids.len()
        )));
    }
    let mut seen = BTreeSet::new();
    for &id in ids {
        if id.0 == 0 {
            return Err(MeshEditError::InvalidId("ID вершины равен 0".to_owned()));
        }
        if !seen.insert(id) {
            return Err(MeshEditError::DuplicateId(format!(
                "вершина {id} повторяется в команде"
            )));
        }
    }
    Ok(())
}

fn validate_id_list_faces(ids: &[FaceId]) -> Result<(), MeshEditError> {
    if ids.is_empty() {
        return Err(MeshEditError::EmptySelection);
    }
    if ids.len() > MAX_EDIT_FACES {
        return Err(MeshEditError::LimitExceeded(format!(
            "face count in command {} > {MAX_EDIT_FACES}",
            ids.len()
        )));
    }
    let mut seen = BTreeSet::new();
    for &id in ids {
        if id.0 == 0 {
            return Err(MeshEditError::InvalidId("face ID must not be 0".to_owned()));
        }
        if !seen.insert(id) {
            return Err(MeshEditError::DuplicateId(format!(
                "face {id} repeated in command"
            )));
        }
    }
    Ok(())
}

fn validate_id_list_edges(ids: &[EdgeId]) -> Result<(), MeshEditError> {
    if ids.is_empty() {
        return Err(MeshEditError::EmptySelection);
    }
    if ids.len() > MAX_BEVEL_EDGES {
        return Err(MeshEditError::LimitExceeded(format!(
            "edge count in command {} > {MAX_BEVEL_EDGES}",
            ids.len()
        )));
    }
    let mut seen = BTreeSet::new();
    for &id in ids {
        if id.0 == 0 {
            return Err(MeshEditError::InvalidId("edge ID must not be 0".to_owned()));
        }
        if !seen.insert(id) {
            return Err(MeshEditError::DuplicateId(format!(
                "edge {id} repeated in command"
            )));
        }
    }
    Ok(())
}

/// Обратная операция для undo. Содержит только данные, необходимые для
/// восстановления предыдущего состояния.
#[derive(Clone, Debug, PartialEq)]
pub enum MeshEditInverse {
    /// Delete the inserted vertex.
    RemoveVertex {
        /// Vertex identifier to delete.
        id: VertexId,
    },
    /// Restore a previously removed vertex with its stable ID.
    RestoreVertex {
        /// Saved vertex snapshot to restore.
        removed: RemovedVertex,
    },
    /// Restore the previous vertex position.
    SetVertexPosition {
        /// Vertex identifier.
        id: VertexId,
        /// Previous position in mesh space.
        previous: [f32; 3],
    },
    /// Restore saved states of multiple vertices.
    RestoreVertexStates {
        /// Vertex snapshots to restore.
        states: Vec<VertexState>,
    },
    /// Delete the inserted face.
    RemoveFace {
        /// Face identifier to delete.
        id: FaceId,
    },
    /// Restore a previously removed face with its stable ID.
    RestoreFace {
        /// Saved face snapshot to restore.
        removed: RemovedFace,
    },
    /// Full mesh snapshot for complex topology operations.
    RestoreMesh {
        /// Full pre-operation mesh snapshot for complex topology operations.
        mesh: Box<EditableMesh>,
    },
}

#[derive(Clone, Debug, PartialEq)]
/// One undo/redo history entry.
pub struct UndoEntry {
    /// Stable command name.
    pub command_name: &'static str,
    /// Forward command that produced the state.
    pub forward: MeshEditCommand,
    /// Inverse operation that restores the previous state.
    pub inverse: MeshEditInverse,
}

fn capture_vertex_states(
    mesh: &EditableMesh,
    ids: &[VertexId],
) -> Result<Vec<VertexState>, MeshEditError> {
    let mut states = Vec::new();
    states
        .try_reserve(ids.len())
        .map_err(|_| MeshEditError::LimitExceeded("снимок вершин".to_owned()))?;
    for &id in ids {
        let vertex = mesh
            .vertices
            .get(&id)
            .ok_or(MeshEditError::MissingVertex(id))?
            .clone();
        states.push(VertexState { id, vertex });
    }
    Ok(states)
}

fn restore_vertex_states(
    mesh: &mut EditableMesh,
    states: &[VertexState],
) -> Result<(), MeshEditError> {
    for state in states {
        let vertex = mesh
            .vertices
            .get_mut(&state.id)
            .ok_or(MeshEditError::MissingVertex(state.id))?;
        *vertex = state.vertex.clone();
    }
    Ok(())
}
fn validate_snap_target(target: &SnapTarget) -> Result<(), MeshEditError> {
    match target {
        SnapTarget::Grid { spacing, offset } => {
            for axis in 0..3 {
                ensure_finite_f32(spacing[axis], "grid spacing")?;
                if spacing[axis] <= 0.0 {
                    return Err(MeshEditError::InvalidMesh(
                        "grid spacing components must be > 0".to_owned(),
                    ));
                }
                ensure_finite_f32(offset[axis], "grid offset")?;
            }
            Ok(())
        }
        SnapTarget::Vertices {
            candidates,
            max_distance,
        } => {
            if !candidates.is_empty() {
                validate_id_list_vertices(candidates)?;
            }
            validate_snap_max_distance(*max_distance)?;
            Ok(())
        }
        SnapTarget::Points {
            points,
            max_distance,
        } => {
            if points.is_empty() {
                return Err(MeshEditError::EmptySelection);
            }
            for point in points {
                ensure_finite_vec3(*point, "snap point")?;
            }
            validate_snap_max_distance(*max_distance)?;
            Ok(())
        }
    }
}

fn validate_batch_commands(commands: &[MeshEditCommand]) -> Result<(), MeshEditError> {
    if commands.is_empty() {
        return Err(MeshEditError::InvalidMesh(
            "batch must contain at least one command".to_owned(),
        ));
    }
    if commands.len() > MAX_BATCH_COMMANDS {
        return Err(MeshEditError::LimitExceeded(format!(
            "batch commands {} > {MAX_BATCH_COMMANDS}",
            commands.len()
        )));
    }
    for command in commands {
        if matches!(command, MeshEditCommand::Batch { .. }) {
            return Err(MeshEditError::InvalidMesh(
                "nested batch commands are not allowed".to_owned(),
            ));
        }
        command.validate()?;
    }
    Ok(())
}

fn apply_snapshot_forward<F>(
    mesh: &mut EditableMesh,
    action: F,
) -> Result<MeshEditInverse, MeshEditError>
where
    F: FnOnce(&mut EditableMesh) -> Result<(), MeshEditError>,
{
    let before = mesh.clone();
    action(mesh)?;
    Ok(MeshEditInverse::RestoreMesh {
        mesh: Box::new(before),
    })
}

fn apply_direct_command(
    mesh: &mut EditableMesh,
    command: &MeshEditCommand,
) -> Result<Option<MeshEditInverse>, MeshEditError> {
    match command {
        MeshEditCommand::AddVertex { vertex } => {
            let id = mesh.add_vertex(vertex.clone())?;
            Ok(Some(MeshEditInverse::RemoveVertex { id }))
        }
        MeshEditCommand::RemoveVertex { id } => {
            let removed = mesh.remove_vertex(*id)?;
            Ok(Some(MeshEditInverse::RestoreVertex { removed }))
        }
        MeshEditCommand::SetVertexPosition { id, position } => {
            let previous = mesh.vertex_position(*id)?;
            mesh.set_vertex_position(*id, *position)?;
            Ok(Some(MeshEditInverse::SetVertexPosition {
                id: *id,
                previous,
            }))
        }
        MeshEditCommand::TranslateVertices { ids, delta } => {
            let states = capture_vertex_states(mesh, ids)?;
            mesh.translate_vertices(ids, *delta)?;
            Ok(Some(MeshEditInverse::RestoreVertexStates { states }))
        }
        MeshEditCommand::RotateVertices {
            ids,
            axis,
            angle_radians,
            pivot,
        } => {
            let states = capture_vertex_states(mesh, ids)?;
            mesh.rotate_vertices(ids, *axis, *angle_radians, *pivot)?;
            Ok(Some(MeshEditInverse::RestoreVertexStates { states }))
        }
        MeshEditCommand::ScaleVertices { ids, scale, pivot } => {
            let states = capture_vertex_states(mesh, ids)?;
            mesh.scale_vertices(ids, *scale, *pivot)?;
            Ok(Some(MeshEditInverse::RestoreVertexStates { states }))
        }
        MeshEditCommand::TransformVerticesRigid { ids, motor } => {
            let states = capture_vertex_states(mesh, ids)?;
            mesh.transform_vertices_rigid(ids, motor)?;
            Ok(Some(MeshEditInverse::RestoreVertexStates { states }))
        }
        MeshEditCommand::AddFace { vertices } => {
            let id = mesh.add_face(vertices.clone())?;
            Ok(Some(MeshEditInverse::RemoveFace { id }))
        }
        MeshEditCommand::RemoveFace { id } => {
            let removed = mesh.remove_face(*id)?;
            Ok(Some(MeshEditInverse::RestoreFace { removed }))
        }
        _ => Ok(None),
    }
}

fn apply_forward(
    mesh: &mut EditableMesh,
    command: &MeshEditCommand,
) -> Result<MeshEditInverse, MeshEditError> {
    command.validate()?;
    if let Some(inverse) = apply_direct_command(mesh, command)? {
        return Ok(inverse);
    }
    match command {
        MeshEditCommand::ExtrudeFaces {
            face_ids,
            distance,
            direction,
        } => apply_snapshot_forward(mesh, |m| m.extrude_faces(face_ids, *distance, *direction)),
        MeshEditCommand::InsetFaces {
            face_ids,
            thickness,
            depth,
        } => apply_snapshot_forward(mesh, |m| m.inset_faces(face_ids, *thickness, *depth)),
        MeshEditCommand::SplitEdge { edge_id, t } => {
            apply_snapshot_forward(mesh, |m| m.split_edge(*edge_id, *t).map(|_| ()))
        }
        MeshEditCommand::SplitFace {
            face_id,
            vertex_a,
            vertex_b,
        } => apply_snapshot_forward(mesh, |m| {
            m.split_face(*face_id, *vertex_a, *vertex_b).map(|_| ())
        }),
        MeshEditCommand::WeldVertices {
            vertex_ids,
            target_position,
        } => apply_snapshot_forward(mesh, |m| {
            m.weld_vertices(vertex_ids, *target_position).map(|_| ())
        }),
        MeshEditCommand::MergeVerticesByDistance {
            vertex_ids,
            distance,
        } => apply_snapshot_forward(mesh, |m| {
            m.merge_vertices_by_distance(vertex_ids, *distance)
                .map(|_| ())
        }),
        MeshEditCommand::RecalculateNormals {
            vertex_ids,
            smoothing_angle_radians,
        } => apply_snapshot_forward(mesh, |m| {
            m.recalculate_normals(vertex_ids, *smoothing_angle_radians)
        }),
        MeshEditCommand::AddMaterialSlot { slot } => {
            apply_snapshot_forward(mesh, |m| m.add_material_slot(slot.clone()).map(|_| ()))
        }
        MeshEditCommand::UpdateMaterialSlot {
            index,
            name,
            material_ref,
        } => apply_snapshot_forward(mesh, |m| {
            m.update_material_slot(*index, name, material_ref.as_deref())
        }),
        MeshEditCommand::RemoveMaterialSlot { index, fallback } => {
            apply_snapshot_forward(mesh, |m| m.remove_material_slot(*index, *fallback))
        }
        MeshEditCommand::AssignFaceMaterial {
            face_ids,
            material_index,
        } => apply_snapshot_forward(mesh, |m| m.assign_face_material(face_ids, *material_index)),
        MeshEditCommand::SetVertexUv { id, uv } => {
            apply_snapshot_forward(mesh, |m| m.set_vertex_uv(*id, *uv))
        }
        MeshEditCommand::TransformUvs {
            ids,
            scale,
            offset,
            pivot,
        } => apply_snapshot_forward(mesh, |m| m.transform_uvs(ids, *scale, *offset, *pivot)),
        MeshEditCommand::SetUvSeam { edge_ids, seam } => {
            apply_snapshot_forward(mesh, |m| m.set_uv_seams(edge_ids, *seam))
        }
        MeshEditCommand::SnapVertices { ids, target } => {
            apply_snapshot_forward(mesh, |m| m.snap_vertices(ids, target).map(|_| ()))
        }
        MeshEditCommand::LoopCut { edge_id, t } => {
            apply_snapshot_forward(mesh, |m| m.loop_cut(*edge_id, *t).map(|_| ()))
        }
        MeshEditCommand::BevelEdges { edge_ids, width } => {
            apply_snapshot_forward(mesh, |m| m.bevel_edges(edge_ids, *width).map(|_| ()))
        }
        MeshEditCommand::FlipFaces { face_ids } => {
            apply_snapshot_forward(mesh, |m| m.flip_faces(face_ids))
        }
        MeshEditCommand::MakeWindingConsistent => {
            apply_snapshot_forward(mesh, |m| m.make_winding_consistent().map(|_| ()))
        }
        MeshEditCommand::ClearNormals { vertex_ids } => {
            apply_snapshot_forward(mesh, |m| m.clear_normals(vertex_ids).map(|_| ()))
        }
        MeshEditCommand::Batch { commands } => apply_batch_forward(mesh, commands),
        _ => Err(MeshEditError::InvalidMesh(
            "command was not handled by forward dispatch".to_owned(),
        )),
    }
}

fn apply_batch_forward(
    mesh: &mut EditableMesh,
    commands: &[MeshEditCommand],
) -> Result<MeshEditInverse, MeshEditError> {
    apply_snapshot_forward(mesh, |m| {
        for command in commands {
            let _ = apply_forward(m, command)?;
        }
        Ok(())
    })
}

fn restore_face_with_edges(
    mesh: &mut EditableMesh,
    face_id: FaceId,
    face: &MeshFace,
    removed_edges: &[RemovedEdge],
) -> Result<(), MeshEditError> {
    if mesh.faces.contains_key(&face_id) {
        return Err(MeshEditError::DuplicateId(format!(
            "грань {face_id} уже существует"
        )));
    }
    mesh.ensure_face_references_valid(face.vertices())?;
    let keys = EditableMesh::face_edge_keys(face);
    for key in keys {
        if let Some(edge_id) = mesh.edge_lookup.get(&key).copied() {
            let count = mesh.edge_refcount.entry(edge_id).or_insert(0);
            *count = count
                .checked_add(1)
                .ok_or_else(|| MeshEditError::Overflow("счётчик ссылок ребра".to_owned()))?;
        } else {
            // Restore removed edge with original ID.
            let removed = removed_edges
                .iter()
                .find(|entry| EdgeKey::new(entry.edge.a, entry.edge.b) == key)
                .ok_or_else(|| {
                    MeshEditError::InvalidMesh(format!(
                        "нет снимка для восстановления ребра {}-{}",
                        key.a, key.b
                    ))
                })?;
            if mesh.edges.contains_key(&removed.id) {
                return Err(MeshEditError::DuplicateId(format!(
                    "ребро {} уже существует",
                    removed.id
                )));
            }
            mesh.edge_lookup.insert(key, removed.id);
            mesh.edges.insert(removed.id, removed.edge);
            mesh.edge_refcount.insert(removed.id, 1);
        }
    }
    mesh.faces.insert(face_id, face.clone());
    Ok(())
}

fn apply_inverse(mesh: &mut EditableMesh, inverse: &MeshEditInverse) -> Result<(), MeshEditError> {
    match inverse {
        MeshEditInverse::RemoveVertex { id } => {
            // Remove only this vertex; it should have no faces if inverse is consistent.
            if mesh.faces.values().any(|face| face.vertices().contains(id)) {
                return Err(MeshEditError::InvalidMesh(
                    "нельзя отменить добавление вершины: вершина используется гранями".to_owned(),
                ));
            }
            if mesh.vertices.remove(id).is_none() {
                return Err(MeshEditError::MissingVertex(*id));
            }
            Ok(())
        }
        MeshEditInverse::RestoreVertex { removed } => {
            if mesh.vertices.contains_key(&removed.id) {
                return Err(MeshEditError::DuplicateId(format!(
                    "вершина {} уже существует",
                    removed.id
                )));
            }
            mesh.vertices.insert(removed.id, removed.vertex.clone());
            // Restore removed faces in deterministic order.
            for (face_id, face) in &removed.removed_faces {
                restore_face_with_edges(mesh, *face_id, face, &removed.removed_edges)?;
            }
            Ok(())
        }
        MeshEditInverse::SetVertexPosition { id, previous } => {
            mesh.set_vertex_position(*id, *previous)
        }
        MeshEditInverse::RestoreVertexStates { states } => restore_vertex_states(mesh, states),
        MeshEditInverse::RemoveFace { id } => mesh.remove_face(*id).map(|_| ()),
        MeshEditInverse::RestoreFace { removed } => {
            restore_face_with_edges(mesh, removed.id, &removed.face, &removed.removed_edges)
        }
        MeshEditInverse::RestoreMesh { mesh: before } => {
            *mesh = (**before).clone();
            Ok(())
        }
    }
}
/// Детерминированная история команд с undo/redo.
///
/// Ограничение: не более `MAX_UNDO_HISTORY` записей в стеке undo.
/// При переполнении самая старая запись отбрасывается. История redo
/// очищается при выполнении новой команды.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CommandHistory {
    undo_stack: Vec<UndoEntry>,
    redo_stack: Vec<UndoEntry>,
    max_entries: usize,
}

impl CommandHistory {
    #[must_use]
    /// Create an empty history with the default entry limit.
    pub fn new() -> Self {
        Self {
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            max_entries: MAX_UNDO_HISTORY,
        }
    }

    /// Create an empty history with a custom bounded entry limit.
    pub fn with_max_entries(max_entries: usize) -> Result<Self, MeshEditError> {
        if max_entries == 0 || max_entries > MAX_UNDO_HISTORY {
            return Err(MeshEditError::LimitExceeded(format!(
                "лимит истории {max_entries} вне диапазона 1..={MAX_UNDO_HISTORY}"
            )));
        }
        Ok(Self {
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            max_entries,
        })
    }

    #[must_use]
    /// Number of undo entries currently stored.
    pub fn undo_len(&self) -> usize {
        self.undo_stack.len()
    }

    #[must_use]
    /// Number of redo entries currently stored.
    pub fn redo_len(&self) -> usize {
        self.redo_stack.len()
    }

    #[must_use]
    /// Whether an undo entry is available.
    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    #[must_use]
    /// Whether a redo entry is available.
    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    /// Clear both undo and redo stacks.
    pub fn clear(&mut self) {
        self.undo_stack.clear();
        self.redo_stack.clear();
    }

    /// Применяет команду к сетке транзакционно и записывает её в историю.
    pub fn apply(
        &mut self,
        mesh: &mut EditableMesh,
        command: MeshEditCommand,
    ) -> Result<(), MeshEditError> {
        command.validate()?;
        if self.undo_stack.len() >= self.max_entries {
            return Err(MeshEditError::HistoryLimit);
        }
        let mut next = mesh.clone();
        let inverse = apply_forward(&mut next, &command)?;
        next.validate_invariants()?;
        // Commit model + history atomically from caller perspective.
        *mesh = next;
        self.undo_stack.push(UndoEntry {
            command_name: command.name(),
            forward: command,
            inverse,
        });
        self.redo_stack.clear();
        Ok(())
    }

    /// Отменяет последнюю команду.
    pub fn undo(&mut self, mesh: &mut EditableMesh) -> Result<(), MeshEditError> {
        let entry = self
            .undo_stack
            .last()
            .cloned()
            .ok_or(MeshEditError::EmptyHistory)?;
        let mut next = mesh.clone();
        apply_inverse(&mut next, &entry.inverse)?;
        next.validate_invariants()?;
        *mesh = next;
        // commit history
        let entry = self.undo_stack.pop().ok_or(MeshEditError::EmptyHistory)?;
        self.redo_stack.push(entry);
        Ok(())
    }

    /// Повторяет отменённую команду.
    pub fn redo(&mut self, mesh: &mut EditableMesh) -> Result<(), MeshEditError> {
        let entry = self
            .redo_stack
            .last()
            .cloned()
            .ok_or(MeshEditError::NothingToRedo)?;
        let mut next = mesh.clone();
        let inverse = apply_forward(&mut next, &entry.forward)?;
        next.validate_invariants()?;
        *mesh = next;
        let mut entry = self.redo_stack.pop().ok_or(MeshEditError::NothingToRedo)?;
        entry.inverse = inverse;
        self.undo_stack.push(entry);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::Vertex3;
    use crate::ga::Motor;

    fn vtx(x: f32, y: f32, z: f32) -> MeshVertex {
        MeshVertex::new([x, y, z], [0.0, 0.0], None).expect("vertex")
    }

    fn vtx_uv(x: f32, y: f32, z: f32, u: f32, v: f32, n: Option<[f32; 3]>) -> MeshVertex {
        MeshVertex::new([x, y, z], [u, v], n).expect("vertex")
    }

    fn tri_mesh() -> EditableMesh {
        let mut mesh = EditableMesh::new();
        let a = mesh.add_vertex(vtx(0.0, 0.0, 0.0)).unwrap();
        let b = mesh.add_vertex(vtx(1.0, 0.0, 0.0)).unwrap();
        let c = mesh.add_vertex(vtx(0.0, 1.0, 0.0)).unwrap();
        mesh.add_triangle(a, b, c).unwrap();
        mesh
    }

    #[test]
    fn stable_ids_survive_delete_and_insert() {
        let mut mesh = EditableMesh::new();
        let v1 = mesh.add_vertex(vtx(0.0, 0.0, 0.0)).unwrap();
        let v2 = mesh.add_vertex(vtx(1.0, 0.0, 0.0)).unwrap();
        let v3 = mesh.add_vertex(vtx(0.0, 1.0, 0.0)).unwrap();
        let face = mesh.add_triangle(v1, v2, v3).unwrap();
        mesh.remove_vertex(v2).unwrap();
        assert!(!mesh.has_vertex(v2));
        assert!(mesh.has_vertex(v1));
        assert!(mesh.has_vertex(v3));
        assert!(!mesh.has_face(face)); // face referenced v2
        let v4 = mesh.add_vertex(vtx(2.0, 0.0, 0.0)).unwrap();
        assert_eq!(v4, VertexId(4));
        assert_ne!(v4, v2);
        // old IDs are not reused
        let ids: Vec<_> = mesh.vertices().map(|(id, _)| id).collect();
        assert_eq!(ids, vec![v1, v3, v4]);
    }

    #[test]
    fn round_trip_mesh_asset_preserves_data() {
        let asset = MeshAsset::new(
            vec![
                Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0]),
                Vertex3::new([1.0, 0.0, 0.0], [1.0, 0.0]),
                Vertex3::new([0.0, 1.0, 0.0], [0.0, 1.0]),
            ],
            vec![0, 1, 2],
        )
        .unwrap()
        .with_normals(vec![[0.0, 0.0, 1.0]; 3])
        .unwrap();
        let mesh = EditableMesh::from_mesh_asset(&asset).unwrap();
        let out = mesh.to_mesh_asset().unwrap();
        assert_eq!(out.vertices, asset.vertices);
        assert_eq!(out.indices, asset.indices);
        assert_eq!(out.normals(), asset.normals());
    }

    #[test]
    fn round_trip_mesh_asset_without_normals() {
        let asset = MeshAsset::new(
            vec![
                Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0]),
                Vertex3::new([1.0, 0.0, 0.0], [1.0, 0.0]),
                Vertex3::new([0.0, 1.0, 0.0], [0.0, 1.0]),
            ],
            vec![0, 1, 2],
        )
        .unwrap();
        let mesh = EditableMesh::from_mesh_asset(&asset).unwrap();
        let out = mesh.to_mesh_asset().unwrap();
        assert_eq!(out.vertices, asset.vertices);
        assert_eq!(out.indices, asset.indices);
        assert!(out.normals().is_none());
    }

    #[test]
    fn selection_operations_and_validation() {
        let mut mesh = tri_mesh();
        let v1 = VertexId(1);
        let f1 = FaceId(1);
        let mut sel = Selection::new();
        assert!(sel.is_empty());
        assert!(sel.select_vertex(v1));
        assert!(!sel.select_vertex(v1)); // already selected
        assert!(sel.contains_vertex(v1));
        assert!(sel.select_face(f1));
        mesh.validate_selection(&sel).unwrap();

        sel.select_vertex(VertexId(999));
        let err = mesh.validate_selection(&sel).unwrap_err();
        assert!(matches!(err, MeshEditError::MissingVertex(_)));
        sel.deselect_vertex(VertexId(999));
        mesh.validate_selection(&sel).unwrap();

        mesh.remove_vertex(VertexId(2)).unwrap();
        sel.retain_existing(&mesh);
        assert!(sel.contains_vertex(v1));
        assert!(!sel.contains_face(f1)); // face was removed
        mesh.validate_selection(&sel).unwrap();
    }

    #[test]
    fn invalid_id_rejected() {
        let mut mesh = tri_mesh();
        let err = mesh
            .set_vertex_position(VertexId(99), [0.0, 0.0, 0.0])
            .unwrap_err();
        assert!(matches!(err, MeshEditError::MissingVertex(_)));
        let err = mesh.remove_face(FaceId(77)).unwrap_err();
        assert!(matches!(err, MeshEditError::MissingFace(_)));
        let err = mesh
            .add_triangle(VertexId(1), VertexId(2), VertexId(99))
            .unwrap_err();
        assert!(matches!(err, MeshEditError::MissingVertex(_)));
    }

    #[test]
    fn rigid_transform_uses_motor_and_non_uniform_scale_is_explicit() {
        let mut mesh = EditableMesh::new();
        let v = mesh
            .add_vertex(vtx_uv(1.0, 2.0, 3.0, 0.1, 0.2, Some([0.0, 0.0, 1.0])))
            .unwrap();
        let ids = vec![v];
        let motor = Motor::translation(10.0, -2.0, 0.5).unwrap();
        mesh.transform_vertices_rigid(&ids, &motor).unwrap();
        let pos = mesh.vertex(v).unwrap().position;
        assert!((pos[0] - 11.0).abs() < 1e-5);
        assert!((pos[1] - 0.0).abs() < 1e-5);
        assert!((pos[2] - 3.5).abs() < 1e-5);

        // Non-uniform scale around origin.
        let scale = Scale3::new([2.0, 3.0, 4.0]).unwrap();
        mesh.scale_vertices(&ids, scale, [0.0, 0.0, 0.0]).unwrap();
        let pos = mesh.vertex(v).unwrap().position;
        assert!((pos[0] - 22.0).abs() < 1e-4);
        assert!((pos[1] - 0.0).abs() < 1e-4);
        assert!((pos[2] - 14.0).abs() < 1e-4);
        // Normal should remain normalized and follow inverse-scale (z axis here).
        let n = mesh.vertex(v).unwrap().normal.unwrap();
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-5);
        assert!((n[2] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn transform_rejects_nan_inf_and_overflow() {
        let mut mesh = tri_mesh();
        let ids = vec![VertexId(1)];
        let err = mesh
            .translate_vertices(&ids, [f32::NAN, 0.0, 0.0])
            .unwrap_err();
        assert!(matches!(err, MeshEditError::NonFinite(_)));
        let err = mesh
            .translate_vertices(&ids, [f32::INFINITY, 0.0, 0.0])
            .unwrap_err();
        assert!(matches!(err, MeshEditError::NonFinite(_)));

        let mut mesh2 = EditableMesh::new();
        let id = mesh2.add_vertex(vtx(f32::MAX, 0.0, 0.0)).unwrap();
        let err = mesh2
            .translate_vertices(&[id], [f32::MAX, 0.0, 0.0])
            .unwrap_err();
        assert!(matches!(err, MeshEditError::Overflow(_)));

        let err = Scale3::new([0.0, 1.0, 1.0]).unwrap_err();
        assert!(matches!(err, MeshEditError::InvalidVertex(_)));
        let err = Scale3::new([f32::NAN, 1.0, 1.0]).unwrap_err();
        assert!(matches!(err, MeshEditError::NonFinite(_)));
    }

    #[test]
    fn remove_vertex_cleans_incident_faces_and_edges_without_dangling() {
        let mut mesh = EditableMesh::new();
        let a = mesh.add_vertex(vtx(0.0, 0.0, 0.0)).unwrap();
        let b = mesh.add_vertex(vtx(1.0, 0.0, 0.0)).unwrap();
        let c = mesh.add_vertex(vtx(0.0, 1.0, 0.0)).unwrap();
        let d = mesh.add_vertex(vtx(0.0, 0.0, 1.0)).unwrap();
        let f1 = mesh.add_triangle(a, b, c).unwrap();
        let f2 = mesh.add_triangle(a, c, d).unwrap();
        assert!(mesh.edge_count() > 0);
        mesh.remove_vertex(a).unwrap();
        assert!(!mesh.has_vertex(a));
        assert!(!mesh.has_face(f1));
        assert!(!mesh.has_face(f2));
        // no edges referencing missing vertex
        for (_id, edge) in mesh.edges() {
            assert!(mesh.has_vertex(edge.a));
            assert!(mesh.has_vertex(edge.b));
        }
        mesh.validate_invariants().unwrap();
        // remaining vertices still there
        assert!(mesh.has_vertex(b));
        assert!(mesh.has_vertex(c));
        assert!(mesh.has_vertex(d));
    }

    #[test]
    fn add_remove_face_cleans_orphan_edges() {
        let mut mesh = EditableMesh::new();
        let a = mesh.add_vertex(vtx(0.0, 0.0, 0.0)).unwrap();
        let b = mesh.add_vertex(vtx(1.0, 0.0, 0.0)).unwrap();
        let c = mesh.add_vertex(vtx(0.0, 1.0, 0.0)).unwrap();
        let f = mesh.add_triangle(a, b, c).unwrap();
        assert_eq!(mesh.face_count(), 1);
        assert_eq!(mesh.edge_count(), 3);
        mesh.remove_face(f).unwrap();
        assert_eq!(mesh.face_count(), 0);
        assert_eq!(mesh.edge_count(), 0);
        mesh.validate_invariants().unwrap();
    }

    #[test]
    fn undo_redo_multistep_and_error_does_not_mutate() {
        let mut mesh = EditableMesh::new();
        let mut history = CommandHistory::new();
        let v1 = mesh.add_vertex(vtx(0.0, 0.0, 0.0)).unwrap(); // manual setup
        let _v2 = mesh.add_vertex(vtx(1.0, 0.0, 0.0)).unwrap();
        let _v3 = mesh.add_vertex(vtx(0.0, 1.0, 0.0)).unwrap();
        // Use command for set position.
        history
            .apply(
                &mut mesh,
                MeshEditCommand::SetVertexPosition {
                    id: v1,
                    position: [9.0, 9.0, 9.0],
                },
            )
            .unwrap();
        history
            .apply(
                &mut mesh,
                MeshEditCommand::TranslateVertices {
                    ids: vec![v1],
                    delta: [1.0, 0.0, 0.0],
                },
            )
            .unwrap();
        assert_eq!(mesh.vertex(v1).unwrap().position, [10.0, 9.0, 9.0]);

        // failing command must not mutate mesh or history
        let before = mesh.clone();
        let undo_len = history.undo_len();
        let redo_len = history.redo_len();
        let err = history
            .apply(
                &mut mesh,
                MeshEditCommand::TranslateVertices {
                    ids: vec![VertexId(999)],
                    delta: [1.0, 0.0, 0.0],
                },
            )
            .unwrap_err();
        assert!(matches!(err, MeshEditError::MissingVertex(_)));
        assert_eq!(mesh, before);
        assert_eq!(history.undo_len(), undo_len);
        assert_eq!(history.redo_len(), redo_len);

        history.undo(&mut mesh).unwrap();
        assert_eq!(mesh.vertex(v1).unwrap().position, [9.0, 9.0, 9.0]);
        history.undo(&mut mesh).unwrap();
        assert_eq!(mesh.vertex(v1).unwrap().position, [0.0, 0.0, 0.0]);
        assert!(!history.can_undo());

        history.redo(&mut mesh).unwrap();
        assert_eq!(mesh.vertex(v1).unwrap().position, [9.0, 9.0, 9.0]);
        history.redo(&mut mesh).unwrap();
        assert_eq!(mesh.vertex(v1).unwrap().position, [10.0, 9.0, 9.0]);
        assert!(!history.can_redo());

        // empty undo/redo errors
        let err = history.redo(&mut mesh).unwrap_err();
        assert!(matches!(err, MeshEditError::NothingToRedo));
        history.clear();
        let err = history.undo(&mut mesh).unwrap_err();
        assert!(matches!(err, MeshEditError::EmptyHistory));
    }

    #[test]
    fn history_limit_enforced() {
        let mut mesh = tri_mesh();
        let mut history = CommandHistory::with_max_entries(2).unwrap();
        let ids = vec![VertexId(1)];
        history
            .apply(
                &mut mesh,
                MeshEditCommand::TranslateVertices {
                    ids: ids.clone(),
                    delta: [1.0, 0.0, 0.0],
                },
            )
            .unwrap();
        history
            .apply(
                &mut mesh,
                MeshEditCommand::TranslateVertices {
                    ids: ids.clone(),
                    delta: [1.0, 0.0, 0.0],
                },
            )
            .unwrap();
        let before = mesh.clone();
        let err = history
            .apply(
                &mut mesh,
                MeshEditCommand::TranslateVertices {
                    ids,
                    delta: [1.0, 0.0, 0.0],
                },
            )
            .unwrap_err();
        assert!(matches!(err, MeshEditError::HistoryLimit));
        assert_eq!(mesh, before);
        assert_eq!(history.undo_len(), 2);
    }

    #[test]
    fn deterministic_order_of_iteration() {
        let mut mesh = EditableMesh::new();
        let v3 = mesh.add_vertex(vtx(3.0, 0.0, 0.0)).unwrap();
        let v1 = mesh.add_vertex(vtx(1.0, 0.0, 0.0)).unwrap();
        let v2 = mesh.add_vertex(vtx(2.0, 0.0, 0.0)).unwrap();
        // IDs are monotonic by creation, not by position.
        let ids: Vec<_> = mesh.vertices().map(|(id, _)| id.get()).collect();
        assert_eq!(ids, vec![v3.get(), v1.get(), v2.get()]);
        let mut sel = Selection::new();
        sel.select_vertex(v2);
        sel.select_vertex(v3);
        sel.select_vertex(v1);
        let sel_ids: Vec<_> = sel.vertices().map(VertexId::get).collect();
        assert_eq!(sel_ids, vec![v3.get(), v1.get(), v2.get()]);
    }

    #[test]
    fn empty_mesh_one_vertex_and_degenerate_face() {
        let mesh = EditableMesh::new();
        assert_eq!(mesh.vertex_count(), 0);
        assert_eq!(mesh.face_count(), 0);
        mesh.validate_invariants().unwrap();
        let out = mesh.to_mesh_asset().unwrap();
        assert!(out.vertices.is_empty());
        assert!(out.indices.is_empty());

        let mut one = EditableMesh::new();
        let v = one.add_vertex(vtx(1.0, 2.0, 3.0)).unwrap();
        assert_eq!(one.vertex_count(), 1);
        one.validate_invariants().unwrap();

        let mut bad = EditableMesh::new();
        let a = bad.add_vertex(vtx(0.0, 0.0, 0.0)).unwrap();
        let b = bad.add_vertex(vtx(1.0, 0.0, 0.0)).unwrap();
        let err = bad.add_face(vec![a, b]).unwrap_err();
        assert!(matches!(err, MeshEditError::InvalidFace(_)));
        let err = bad.add_face(vec![a, a, b]).unwrap_err();
        assert!(matches!(err, MeshEditError::InvalidFace(_)));
        let err = bad.add_face(vec![a, b, VertexId(999)]).unwrap_err();
        assert!(matches!(err, MeshEditError::MissingVertex(_)));
        let _ = v;
    }

    #[test]
    fn limits_enforced() {
        let mut mesh = EditableMesh::new();
        let a = mesh.add_vertex(vtx(0.0, 0.0, 0.0)).unwrap();
        let b = mesh.add_vertex(vtx(1.0, 0.0, 0.0)).unwrap();
        let c = mesh.add_vertex(vtx(0.0, 1.0, 0.0)).unwrap();
        let d = mesh.add_vertex(vtx(1.0, 1.0, 0.0)).unwrap();
        // quad works
        let q = mesh.add_quad(a, b, d, c).unwrap();
        assert!(mesh.has_face(q));
        assert_eq!(mesh.face(q).unwrap().vertices().len(), 4);

        // too many vertices in face
        let verts: Vec<VertexId> = (0..=MAX_FACE_VERTICES)
            .map(|i| VertexId(i as u32 + 1))
            .collect();
        let err = MeshFace::new(verts).unwrap_err();
        assert!(matches!(err, MeshEditError::LimitExceeded(_)));

        // invalid scale
        let err = Scale3::new([1.0, f32::INFINITY, 1.0]).unwrap_err();
        assert!(matches!(err, MeshEditError::NonFinite(_)));
    }

    #[test]
    fn add_vertex_command_and_undo_restores_stable_id() {
        let mut mesh = EditableMesh::new();
        let mut history = CommandHistory::new();
        history
            .apply(
                &mut mesh,
                MeshEditCommand::AddVertex {
                    vertex: vtx(1.0, 2.0, 3.0),
                },
            )
            .unwrap();
        let id = mesh.vertices().next().unwrap().0;
        assert_eq!(id, VertexId(1));
        history.undo(&mut mesh).unwrap();
        assert!(!mesh.has_vertex(id));
        // Next add gets new ID (no reuse) because mesh counter was advanced.
        history
            .apply(
                &mut mesh,
                MeshEditCommand::AddVertex {
                    vertex: vtx(4.0, 5.0, 6.0),
                },
            )
            .unwrap();
        let id2 = mesh.vertices().next().unwrap().0;
        assert_eq!(id2, VertexId(2));
    }

    #[test]
    fn remove_face_undo_restores_edges() {
        let mut mesh = tri_mesh();
        let mut history = CommandHistory::new();
        let face_id = mesh.faces().next().unwrap().0;
        let edges_before: Vec<_> = mesh.edges().map(|(id, e)| (id, *e)).collect();
        history
            .apply(&mut mesh, MeshEditCommand::RemoveFace { id: face_id })
            .unwrap();
        assert_eq!(mesh.face_count(), 0);
        assert_eq!(mesh.edge_count(), 0);
        history.undo(&mut mesh).unwrap();
        assert_eq!(mesh.face_count(), 1);
        let edges_after: Vec<_> = mesh.edges().map(|(id, e)| (id, *e)).collect();
        assert_eq!(edges_before, edges_after);
        mesh.validate_invariants().unwrap();
    }

    #[test]
    fn remove_vertex_undo_restores_vertex_faces_edges() {
        let mut mesh = EditableMesh::new();
        let a = mesh.add_vertex(vtx(0.0, 0.0, 0.0)).unwrap();
        let b = mesh.add_vertex(vtx(1.0, 0.0, 0.0)).unwrap();
        let c = mesh.add_vertex(vtx(0.0, 1.0, 0.0)).unwrap();
        let _f = mesh.add_triangle(a, b, c).unwrap();
        let snapshot = mesh.clone();
        let mut history = CommandHistory::new();
        history
            .apply(&mut mesh, MeshEditCommand::RemoveVertex { id: a })
            .unwrap();
        assert!(!mesh.has_vertex(a));
        history.undo(&mut mesh).unwrap();
        // Vertex and face/edges restored with same IDs.
        assert!(mesh.has_vertex(a));
        assert_eq!(mesh.vertex(a).unwrap().position, [0.0, 0.0, 0.0]);
        let before_edges: Vec<_> = snapshot.edges().map(|(id, e)| (id, *e)).collect();
        let after_edges: Vec<_> = mesh.edges().map(|(id, e)| (id, *e)).collect();
        assert_eq!(before_edges, after_edges);
        let before_faces: Vec<_> = snapshot.faces().map(|(id, f)| (id, f.clone())).collect();
        let after_faces: Vec<_> = mesh.faces().map(|(id, f)| (id, f.clone())).collect();
        assert_eq!(before_faces, after_faces);
        mesh.validate_invariants().unwrap();
    }

    #[test]
    fn non_uniform_scale_rejects_zero_factor() {
        let mut mesh = tri_mesh();
        let ids = vec![VertexId(1)];
        let err = mesh
            .scale_vertices(
                &ids,
                Scale3 {
                    factors: [1.0, 0.0, 1.0],
                },
                [0.0, 0.0, 0.0],
            )
            .unwrap_err();
        assert!(matches!(err, MeshEditError::InvalidVertex(_)));
    }

    fn quad_mesh() -> (EditableMesh, VertexId, VertexId, VertexId, VertexId, FaceId) {
        let mut mesh = EditableMesh::new();
        let a = mesh.add_vertex(vtx(0.0, 0.0, 0.0)).unwrap();
        let b = mesh.add_vertex(vtx(1.0, 0.0, 0.0)).unwrap();
        let c = mesh.add_vertex(vtx(1.0, 1.0, 0.0)).unwrap();
        let d = mesh.add_vertex(vtx(0.0, 1.0, 0.0)).unwrap();
        let f = mesh.add_quad(a, b, c, d).unwrap();
        (mesh, a, b, c, d, f)
    }

    #[test]
    fn extrude_single_face_topology_and_undo() {
        let (mut mesh, a, b, c, d, f) = quad_mesh();
        let mut history = CommandHistory::new();
        let before = mesh.clone();
        history
            .apply(
                &mut mesh,
                MeshEditCommand::ExtrudeFaces {
                    face_ids: vec![f],
                    distance: 1.0,
                    direction: None,
                },
            )
            .unwrap();
        // original 4 vertices + 4 cap vertices
        assert_eq!(mesh.vertex_count(), 8);
        // original face replaced by cap + 4 side walls
        assert_eq!(mesh.face_count(), 5);
        mesh.validate_invariants().unwrap();
        // original vertices kept at same position
        assert_eq!(mesh.vertex(a).unwrap().position, [0.0, 0.0, 0.0]);
        assert_eq!(mesh.vertex(b).unwrap().position, [1.0, 0.0, 0.0]);
        assert_eq!(mesh.vertex(c).unwrap().position, [1.0, 1.0, 0.0]);
        assert_eq!(mesh.vertex(d).unwrap().position, [0.0, 1.0, 0.0]);
        // cap vertices moved along normal (0,0,1) for this winding
        let mut cap_positions: Vec<[f32; 3]> = mesh
            .vertices()
            .filter(|(id, _)| ![a, b, c, d].contains(id))
            .map(|(_, v)| v.position)
            .collect();
        cap_positions.sort_by(|p, q| p.partial_cmp(q).unwrap());
        assert_eq!(cap_positions.len(), 4);
        for p in &cap_positions {
            assert!((p[2] - 1.0).abs() < 1e-5);
        }
        // undo restores exact mesh
        history.undo(&mut mesh).unwrap();
        assert_eq!(mesh, before);
        history.redo(&mut mesh).unwrap();
        assert_eq!(mesh.vertex_count(), 8);
        assert_eq!(mesh.face_count(), 5);
    }

    #[test]
    fn extrude_adjacent_faces_no_internal_walls() {
        // two quads sharing edge b-c
        let mut mesh = EditableMesh::new();
        let a = mesh.add_vertex(vtx(0.0, 0.0, 0.0)).unwrap();
        let b = mesh.add_vertex(vtx(1.0, 0.0, 0.0)).unwrap();
        let c = mesh.add_vertex(vtx(1.0, 1.0, 0.0)).unwrap();
        let d = mesh.add_vertex(vtx(0.0, 1.0, 0.0)).unwrap();
        let e = mesh.add_vertex(vtx(2.0, 0.0, 0.0)).unwrap();
        let f = mesh.add_vertex(vtx(2.0, 1.0, 0.0)).unwrap();
        let f1 = mesh.add_quad(a, b, c, d).unwrap();
        let f2 = mesh.add_quad(b, e, f, c).unwrap();
        let mut history = CommandHistory::new();
        history
            .apply(
                &mut mesh,
                MeshEditCommand::ExtrudeFaces {
                    face_ids: vec![f1, f2],
                    distance: 0.5,
                    direction: None,
                },
            )
            .unwrap();
        mesh.validate_invariants().unwrap();
        // 6 original + 6 cap vertices (shared b,c get one cap each)
        assert_eq!(mesh.vertex_count(), 12);
        // 2 caps + 6 boundary side walls (perimeter has 6 edges)
        assert_eq!(mesh.face_count(), 8);
        // no face references only cap vertices in a way that creates internal wall: ensure no duplicate faces
        let mut face_sigs: Vec<Vec<u32>> = mesh
            .faces()
            .map(|(_, face)| {
                let mut v: Vec<u32> = face.vertices().iter().map(|id| id.get()).collect();
                v.sort_unstable();
                v
            })
            .collect();
        let before_len = face_sigs.len();
        face_sigs.sort();
        face_sigs.dedup();
        assert_eq!(before_len, face_sigs.len());
        history.undo(&mut mesh).unwrap();
        assert_eq!(mesh.vertex_count(), 6);
        assert_eq!(mesh.face_count(), 2);
    }

    #[test]
    fn extrude_non_adjacent_faces() {
        let mut mesh = EditableMesh::new();
        let a = mesh.add_vertex(vtx(0.0, 0.0, 0.0)).unwrap();
        let b = mesh.add_vertex(vtx(1.0, 0.0, 0.0)).unwrap();
        let c = mesh.add_vertex(vtx(0.0, 1.0, 0.0)).unwrap();
        let d = mesh.add_vertex(vtx(10.0, 0.0, 0.0)).unwrap();
        let e = mesh.add_vertex(vtx(11.0, 0.0, 0.0)).unwrap();
        let f = mesh.add_vertex(vtx(10.0, 1.0, 0.0)).unwrap();
        let f1 = mesh.add_triangle(a, b, c).unwrap();
        let f2 = mesh.add_triangle(d, e, f).unwrap();
        mesh.extrude_faces(&[f1, f2], 1.0, Some([0.0, 0.0, 1.0]))
            .unwrap();
        assert_eq!(mesh.vertex_count(), 12);
        assert_eq!(mesh.face_count(), 8); // 2 caps + 3+3 side walls
        mesh.validate_invariants().unwrap();
    }

    #[test]
    fn extrude_invalid_direction_and_rollback() {
        let (mut mesh, _, _, _, _, f) = quad_mesh();
        let before = mesh.clone();
        let err = mesh.extrude_faces(&[f], f32::NAN, None).unwrap_err();
        assert!(matches!(err, MeshEditError::NonFinite(_)));
        assert_eq!(mesh, before);
        let err = mesh
            .extrude_faces(&[f], 1.0, Some([f32::INFINITY, 0.0, 0.0]))
            .unwrap_err();
        assert!(matches!(err, MeshEditError::NonFinite(_)));
        assert_eq!(mesh, before);
        let err = mesh.extrude_faces(&[FaceId(999)], 1.0, None).unwrap_err();
        assert!(matches!(err, MeshEditError::MissingFace(_)));
        assert_eq!(mesh, before);
    }

    #[test]
    fn inset_face_basic_and_undo() {
        let (mut mesh, a, b, c, d, f) = quad_mesh();
        let mut history = CommandHistory::new();
        let before = mesh.clone();
        history
            .apply(
                &mut mesh,
                MeshEditCommand::InsetFaces {
                    face_ids: vec![f],
                    thickness: 0.25,
                    depth: 0.0,
                },
            )
            .unwrap();
        mesh.validate_invariants().unwrap();
        // 4 original + 4 inner
        assert_eq!(mesh.vertex_count(), 8);
        // inner face + 4 side quads
        assert_eq!(mesh.face_count(), 5);
        // original positions preserved
        assert_eq!(mesh.vertex(a).unwrap().position, [0.0, 0.0, 0.0]);
        // inner vertices are closer to centroid (0.5,0.5,0)
        let inner: Vec<[f32; 3]> = mesh
            .vertices()
            .filter(|(id, _)| ![a, b, c, d].contains(id))
            .map(|(_, v)| v.position)
            .collect();
        assert_eq!(inner.len(), 4);
        for p in inner {
            assert!(p[0] > 0.0 && p[0] < 1.0);
            assert!(p[1] > 0.0 && p[1] < 1.0);
            assert!(p[2].abs() < 1e-5);
        }
        history.undo(&mut mesh).unwrap();
        assert_eq!(mesh, before);
    }

    #[test]
    fn inset_invalid_thickness_and_degenerate() {
        let (mut mesh, _, _, _, _, f) = quad_mesh();
        let before = mesh.clone();
        let err = mesh.inset_faces(&[f], -0.1, 0.0).unwrap_err();
        assert!(matches!(err, MeshEditError::InvalidMesh(_)));
        let err = mesh.inset_faces(&[f], 1.1, 0.0).unwrap_err();
        assert!(matches!(err, MeshEditError::InvalidMesh(_)));
        let err = mesh.inset_faces(&[f], f32::NAN, 0.0).unwrap_err();
        assert!(matches!(err, MeshEditError::NonFinite(_)));
        // thickness 1.0 collapses to centroid -> degenerate duplicate positions
        let err = mesh.inset_faces(&[f], 1.0, 0.0).unwrap_err();
        assert!(matches!(err, MeshEditError::InvalidFace(_)));
        assert_eq!(mesh, before);
    }

    #[test]
    fn split_edge_updates_faces_and_is_undoable() {
        let mut mesh = tri_mesh();
        let mut history = CommandHistory::new();
        let edge_id = mesh.edges().next().unwrap().0;
        let before = mesh.clone();
        history
            .apply(&mut mesh, MeshEditCommand::SplitEdge { edge_id, t: 0.5 })
            .unwrap();
        mesh.validate_invariants().unwrap();
        assert_eq!(mesh.vertex_count(), 4);
        // triangle becomes quad
        assert_eq!(mesh.face_count(), 1);
        let face = mesh.faces().next().unwrap().1;
        assert_eq!(face.vertices().len(), 4);
        history.undo(&mut mesh).unwrap();
        assert_eq!(mesh, before);
    }

    #[test]
    fn split_edge_invalid_t_rolls_back() {
        let mut mesh = tri_mesh();
        let edge_id = mesh.edges().next().unwrap().0;
        let before = mesh.clone();
        let err = mesh.split_edge(edge_id, 0.0).unwrap_err();
        assert!(matches!(err, MeshEditError::InvalidMesh(_)));
        let err = mesh.split_edge(edge_id, 1.0).unwrap_err();
        assert!(matches!(err, MeshEditError::InvalidMesh(_)));
        let err = mesh.split_edge(edge_id, f32::NAN).unwrap_err();
        assert!(matches!(err, MeshEditError::NonFinite(_)));
        assert_eq!(mesh, before);
    }

    #[test]
    fn split_face_creates_two_faces_and_undoes() {
        let (mut mesh, a, _b, c, _d, f) = quad_mesh();
        let mut history = CommandHistory::new();
        let before = mesh.clone();
        history
            .apply(
                &mut mesh,
                MeshEditCommand::SplitFace {
                    face_id: f,
                    vertex_a: a,
                    vertex_b: c,
                },
            )
            .unwrap();
        mesh.validate_invariants().unwrap();
        assert_eq!(mesh.face_count(), 2);
        assert_eq!(mesh.vertex_count(), 4);
        for (_id, face) in mesh.faces() {
            assert_eq!(face.vertices().len(), 3);
        }
        history.undo(&mut mesh).unwrap();
        assert_eq!(mesh, before);
    }

    #[test]
    fn split_face_rejects_adjacent_vertices() {
        let (mut mesh, a, b, _c, _d, f) = quad_mesh();
        let before = mesh.clone();
        let err = mesh.split_face(f, a, b).unwrap_err();
        assert!(matches!(err, MeshEditError::InvalidFace(_)));
        assert_eq!(mesh, before);
    }

    #[test]
    fn weld_vertices_merges_and_removes_degenerate_faces() {
        let mut mesh = EditableMesh::new();
        let a = mesh.add_vertex(vtx(0.0, 0.0, 0.0)).unwrap();
        let b = mesh.add_vertex(vtx(1.0, 0.0, 0.0)).unwrap();
        let c = mesh.add_vertex(vtx(0.0, 1.0, 0.0)).unwrap();
        let d = mesh.add_vertex(vtx(0.0, 0.0, 0.0)).unwrap(); // duplicate of a
        let _f = mesh.add_triangle(a, b, c).unwrap();
        let _f2 = mesh.add_triangle(d, b, c).unwrap();
        let mut history = CommandHistory::new();
        let before = mesh.clone();
        history
            .apply(
                &mut mesh,
                MeshEditCommand::WeldVertices {
                    vertex_ids: vec![a, d],
                    target_position: None,
                },
            )
            .unwrap();
        mesh.validate_invariants().unwrap();
        assert!(mesh.has_vertex(a));
        assert!(!mesh.has_vertex(d));
        // duplicate triangle becomes degenerate and is removed
        assert_eq!(mesh.face_count(), 1);
        history.undo(&mut mesh).unwrap();
        assert_eq!(mesh, before);
    }

    #[test]
    fn weld_vertices_rejects_invalid_and_rolls_back() {
        let mut mesh = tri_mesh();
        let before = mesh.clone();
        let err = mesh.weld_vertices(&[VertexId(1)], None).unwrap_err();
        assert!(matches!(err, MeshEditError::InvalidMesh(_)));
        let err = mesh
            .weld_vertices(&[VertexId(1), VertexId(999)], None)
            .unwrap_err();
        assert!(matches!(err, MeshEditError::MissingVertex(_)));
        let err = mesh
            .weld_vertices(&[VertexId(1), VertexId(2)], Some([f32::NAN, 0.0, 0.0]))
            .unwrap_err();
        assert!(matches!(err, MeshEditError::NonFinite(_)));
        assert_eq!(mesh, before);
    }

    #[test]
    fn merge_vertices_by_distance_clusters() {
        let mut mesh = EditableMesh::new();
        let a = mesh.add_vertex(vtx(0.0, 0.0, 0.0)).unwrap();
        let b = mesh.add_vertex(vtx(0.001, 0.0, 0.0)).unwrap();
        let c = mesh.add_vertex(vtx(1.0, 0.0, 0.0)).unwrap();
        let mut history = CommandHistory::new();
        history
            .apply(
                &mut mesh,
                MeshEditCommand::MergeVerticesByDistance {
                    vertex_ids: vec![a, b, c],
                    distance: 0.01,
                },
            )
            .unwrap();
        mesh.validate_invariants().unwrap();
        assert!(mesh.has_vertex(a));
        assert!(!mesh.has_vertex(b));
        assert!(mesh.has_vertex(c));
        history.undo(&mut mesh).unwrap();
        assert!(mesh.has_vertex(b));
    }

    #[test]
    fn recalculate_normals_flat_and_smoothing() {
        let mut mesh = EditableMesh::new();
        let a = mesh.add_vertex(vtx(0.0, 0.0, 0.0)).unwrap();
        let b = mesh.add_vertex(vtx(1.0, 0.0, 0.0)).unwrap();
        let c = mesh.add_vertex(vtx(0.0, 1.0, 0.0)).unwrap();
        mesh.add_triangle(a, b, c).unwrap();
        mesh.recalculate_normals(&[], std::f32::consts::PI).unwrap();
        for (_id, v) in mesh.vertices() {
            let n = v.normal.unwrap();
            assert!((n[0]).abs() < 1e-5);
            assert!((n[1]).abs() < 1e-5);
            assert!((n[2] - 1.0).abs() < 1e-5);
        }
        // smoothing angle 0 keeps reference face only (same here)
        mesh.recalculate_normals(&[a], 0.0).unwrap();
        let n = mesh.vertex(a).unwrap().normal.unwrap();
        assert!((n[2] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn recalculate_normals_invalid_angle_rolls_back() {
        let mut mesh = tri_mesh();
        let before = mesh.clone();
        let err = mesh.recalculate_normals(&[], -0.1).unwrap_err();
        assert!(matches!(err, MeshEditError::InvalidMesh(_)));
        let err = mesh.recalculate_normals(&[], f32::NAN).unwrap_err();
        assert!(matches!(err, MeshEditError::NonFinite(_)));
        let err = mesh.recalculate_normals(&[VertexId(999)], 0.0).unwrap_err();
        assert!(matches!(err, MeshEditError::MissingVertex(_)));
        assert_eq!(mesh, before);
    }

    #[test]
    fn extrude_then_inset_export_round_trip() {
        let (mut mesh, _, _, _, _, f) = quad_mesh();
        mesh.extrude_faces(&[f], 0.5, None).unwrap();
        let cap_face = mesh.faces().map(|(id, _)| id).max().unwrap();
        // inset the cap face (last added is one of sides/cap; find a face whose vertices are all z=0.5)
        let cap = mesh
            .faces()
            .find(|(_, face)| {
                face.vertices()
                    .iter()
                    .all(|vid| (mesh.vertex(*vid).unwrap().position[2] - 0.5).abs() < 1e-4)
            })
            .unwrap()
            .0;
        mesh.inset_faces(&[cap], 0.2, 0.0).unwrap();
        mesh.validate_invariants().unwrap();
        let asset = mesh.to_mesh_asset().unwrap();
        assert!(!asset.vertices.is_empty());
        assert!(!asset.indices.is_empty());
        assert_eq!(asset.indices.len() % 3, 0);
        let round = EditableMesh::from_mesh_asset(&asset).unwrap();
        round.validate_invariants().unwrap();
        let _ = cap_face;
    }

    #[test]
    fn command_history_undo_redo_new_commands_full_chain() {
        let (mut mesh, _a, _b, _c, _d, f) = quad_mesh();
        let mut history = CommandHistory::new();
        let start = mesh.clone();
        history
            .apply(
                &mut mesh,
                MeshEditCommand::ExtrudeFaces {
                    face_ids: vec![f],
                    distance: 1.0,
                    direction: Some([0.0, 0.0, 1.0]),
                },
            )
            .unwrap();
        let after_extrude = mesh.clone();
        let top = mesh
            .faces()
            .find(|(_, face)| {
                face.vertices()
                    .iter()
                    .all(|vid| (mesh.vertex(*vid).unwrap().position[2] - 1.0).abs() < 1e-4)
            })
            .unwrap()
            .0;
        history
            .apply(
                &mut mesh,
                MeshEditCommand::InsetFaces {
                    face_ids: vec![top],
                    thickness: 0.2,
                    depth: 0.0,
                },
            )
            .unwrap();
        let after_inset = mesh.clone();
        history.undo(&mut mesh).unwrap();
        assert_eq!(mesh, after_extrude);
        history.undo(&mut mesh).unwrap();
        assert_eq!(mesh, start);
        history.redo(&mut mesh).unwrap();
        assert_eq!(mesh, after_extrude);
        history.redo(&mut mesh).unwrap();
        assert_eq!(mesh, after_inset);
    }

    #[test]
    fn deterministic_extrude_results() {
        let build = || {
            let (mut mesh, _, _, _, _, f) = quad_mesh();
            mesh.extrude_faces(&[f], 0.3, None).unwrap();
            let verts: Vec<_> = mesh
                .vertices()
                .map(|(id, v)| (id.get(), v.position, v.uv))
                .collect();
            let faces: Vec<_> = mesh
                .faces()
                .map(|(id, f)| (id.get(), f.vertices().to_vec()))
                .collect();
            (verts, faces)
        };
        assert_eq!(build(), build());
    }

    // ----- T-118 helpers ---------------------------------------------------

    /// Builds a `cols x rows` quad grid at z=0; ids indexed `[row][column]`.
    fn grid_mesh(cols: usize, rows: usize) -> (EditableMesh, Vec<Vec<VertexId>>) {
        let mut mesh = EditableMesh::new();
        let mut ids: Vec<Vec<VertexId>> = Vec::new();
        for row in 0..=rows {
            let mut line = Vec::new();
            for col in 0..=cols {
                let id = mesh.add_vertex(vtx(col as f32, row as f32, 0.0)).unwrap();
                line.push(id);
            }
            ids.push(line);
        }
        for row in 0..rows {
            for col in 0..cols {
                let a = ids[row][col];
                let b = ids[row][col + 1];
                let c = ids[row + 1][col + 1];
                let d = ids[row + 1][col];
                mesh.add_quad(a, b, c, d).unwrap();
            }
        }
        (mesh, ids)
    }

    /// Builds an outward-wound unit cube `[0,1]^3`.
    fn cube_mesh() -> (EditableMesh, [VertexId; 8], [FaceId; 6]) {
        let mut mesh = EditableMesh::new();
        let coords: [[f32; 3]; 8] = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        let mut vertices = [VertexId(0); 8];
        for (index, position) in coords.iter().enumerate() {
            vertices[index] = mesh
                .add_vertex(vtx(position[0], position[1], position[2]))
                .unwrap();
        }
        let index = |i: usize| vertices[i];
        let face_specs: [[usize; 4]; 6] = [
            [0, 3, 2, 1], // bottom -Z
            [4, 5, 6, 7], // top +Z
            [0, 1, 5, 4], // front -Y
            [3, 7, 6, 2], // back +Y
            [0, 4, 7, 3], // left -X
            [1, 2, 6, 5], // right +X
        ];
        let mut faces = [FaceId(0); 6];
        for (slot, spec) in face_specs.iter().enumerate() {
            faces[slot] = mesh
                .add_quad(
                    index(spec[0]),
                    index(spec[1]),
                    index(spec[2]),
                    index(spec[3]),
                )
                .unwrap();
        }
        (mesh, vertices, faces)
    }

    // ----- Materials -------------------------------------------------------

    #[test]
    fn material_default_slot_assign_and_boundary() {
        let (mut mesh, _a, _b, _c, _d, f1) = quad_mesh();
        // quad_mesh has one face; add a second adjacent quad.
        let e = mesh.add_vertex(vtx(2.0, 0.0, 0.0)).unwrap();
        let f = mesh.add_vertex(vtx(2.0, 1.0, 0.0)).unwrap();
        let b = VertexId(2);
        let c = VertexId(3);
        let f2 = mesh.add_quad(b, e, f, c).unwrap();

        assert_eq!(mesh.material_slots().len(), 1);
        assert_eq!(mesh.material_slots()[0].name(), DEFAULT_MATERIAL_NAME);
        assert_eq!(mesh.face_material(f1).unwrap(), 0);

        let slot = mesh
            .add_material_slot(MaterialSlot::new("Mat B", Some("mat://b")).unwrap())
            .unwrap();
        assert_eq!(slot, 1);
        mesh.assign_face_material(&[f2], 1).unwrap();
        assert_eq!(mesh.face_material(f2).unwrap(), 1);

        let boundaries = mesh.material_boundary_edges().unwrap();
        assert_eq!(boundaries.len(), 1);
        let boundary = boundaries[0];
        assert_eq!(boundary.edge, mesh.edge_id_for_vertices(b, c).unwrap());
        assert_eq!(boundary.material_a.min(boundary.material_b), 0);
        assert_eq!(boundary.material_a.max(boundary.material_b), 1);
        assert!(boundary.face_a == f1 || boundary.face_a == f2);

        // Invalid assignment is rejected and does not mutate.
        let before = mesh.clone();
        let err = mesh.assign_face_material(&[f1], 99).unwrap_err();
        assert!(matches!(err, MeshEditError::MissingMaterialSlot(99)));
        assert_eq!(mesh, before);
        let err = mesh.assign_face_material(&[FaceId(999)], 0).unwrap_err();
        assert!(matches!(err, MeshEditError::MissingFace(_)));
    }

    #[test]
    fn material_slot_remove_remaps_faces_and_validates() {
        let (mut mesh, _ids) = grid_mesh(1, 2);
        let faces: Vec<FaceId> = mesh.faces().map(|(id, _)| id).collect();
        assert_eq!(faces.len(), 2);
        let m1 = mesh
            .add_material_slot(MaterialSlot::new("m1", None).unwrap())
            .unwrap();
        let m2 = mesh
            .add_material_slot(MaterialSlot::new("m2", None).unwrap())
            .unwrap();
        assert_eq!((m1, m2), (1, 2));
        mesh.assign_face_material(&[faces[0]], 1).unwrap();
        mesh.assign_face_material(&[faces[1]], 2).unwrap();

        // Remove middle slot 1, faces using it fall back to 0; index 2 shifts to 1.
        mesh.remove_material_slot(1, 0).unwrap();
        assert_eq!(mesh.material_slots().len(), 2);
        assert_eq!(mesh.face_material(faces[0]).unwrap(), 0);
        assert_eq!(mesh.face_material(faces[1]).unwrap(), 1);
        mesh.validate_invariants().unwrap();

        // Cannot remove the only remaining slot.
        mesh.remove_material_slot(1, 0).unwrap();
        let err = mesh.remove_material_slot(0, 0).unwrap_err();
        assert!(matches!(err, MeshEditError::InvalidMesh(_)));

        // Bad indices / fallback.
        let mut mesh2 = EditableMesh::new();
        let err = mesh2.remove_material_slot(5, 0).unwrap_err();
        assert!(matches!(err, MeshEditError::MissingMaterialSlot(5)));
        let _ = mesh2
            .add_material_slot(MaterialSlot::new("x", None).unwrap())
            .unwrap();
        let err = mesh2.remove_material_slot(0, 0).unwrap_err();
        assert!(matches!(err, MeshEditError::InvalidMesh(_)));
        let err = mesh2.remove_material_slot(0, 7).unwrap_err();
        assert!(matches!(err, MeshEditError::MissingMaterialSlot(7)));
    }

    #[test]
    fn material_commands_undo_redo_as_one_history_entry_each() {
        let (mut mesh, _, _, _, _, face) = quad_mesh();
        let mut history = CommandHistory::new();
        history
            .apply(
                &mut mesh,
                MeshEditCommand::AddMaterialSlot {
                    slot: MaterialSlot::new("Red", None).unwrap(),
                },
            )
            .unwrap();
        history
            .apply(
                &mut mesh,
                MeshEditCommand::AssignFaceMaterial {
                    face_ids: vec![face],
                    material_index: 1,
                },
            )
            .unwrap();
        assert_eq!(mesh.face_material(face).unwrap(), 1);
        history.undo(&mut mesh).unwrap();
        assert_eq!(mesh.face_material(face).unwrap(), 0);
        history.undo(&mut mesh).unwrap();
        assert_eq!(mesh.material_slots().len(), 1);
        history.redo(&mut mesh).unwrap();
        assert_eq!(mesh.material_slots().len(), 2);
        history.redo(&mut mesh).unwrap();
        assert_eq!(mesh.face_material(face).unwrap(), 1);

        // Failing material command leaves history untouched.
        let before = mesh.clone();
        let undo_len = history.undo_len();
        let err = history
            .apply(
                &mut mesh,
                MeshEditCommand::AssignFaceMaterial {
                    face_ids: vec![face],
                    material_index: 42,
                },
            )
            .unwrap_err();
        assert!(matches!(err, MeshEditError::MissingMaterialSlot(42)));
        assert_eq!(mesh, before);
        assert_eq!(history.undo_len(), undo_len);
    }

    // ----- UV --------------------------------------------------------------

    #[test]
    fn uv_set_and_transform_oracle() {
        let mut mesh = tri_mesh();
        let v = VertexId(1);
        mesh.set_vertex_uv(v, [0.25, 0.25]).unwrap();
        assert_eq!(mesh.vertex(v).unwrap().uv, [0.25, 0.25]);

        mesh.transform_uvs(&[v], [2.0, 4.0], [0.1, 0.0], [0.0, 0.0])
            .unwrap();
        let uv = mesh.vertex(v).unwrap().uv;
        assert!((uv[0] - 0.6).abs() < 1e-6, "u={}", uv[0]);
        assert!((uv[1] - 1.0).abs() < 1e-6, "v={}", uv[1]);

        // Pivot scaling keeps pivot fixed: pivot (1,1), uv (2,2), scale 0.5 -> 1.5.
        mesh.set_vertex_uv(v, [2.0, 2.0]).unwrap();
        mesh.transform_uvs(&[v], [0.5, 0.5], [0.0, 0.0], [1.0, 1.0])
            .unwrap();
        let uv = mesh.vertex(v).unwrap().uv;
        assert!((uv[0] - 1.5).abs() < 1e-6);
        assert!((uv[1] - 1.5).abs() < 1e-6);

        let err = mesh.set_vertex_uv(v, [f32::NAN, 0.0]).unwrap_err();
        assert!(matches!(err, MeshEditError::NonFinite(_)));
        let err = mesh
            .transform_uvs(&[v], [f32::INFINITY, 1.0], [0.0, 0.0], [0.0, 0.0])
            .unwrap_err();
        assert!(matches!(err, MeshEditError::NonFinite(_)));
        let err = mesh
            .transform_uvs(&[VertexId(999)], [1.0, 1.0], [0.0, 0.0], [0.0, 0.0])
            .unwrap_err();
        assert!(matches!(err, MeshEditError::MissingVertex(_)));
    }

    #[test]
    fn uv_transform_command_undo_restores_uvs() {
        let mut mesh = tri_mesh();
        let v = VertexId(1);
        mesh.set_vertex_uv(v, [0.2, 0.3]).unwrap();
        let before = mesh.clone();
        let mut history = CommandHistory::new();
        history
            .apply(
                &mut mesh,
                MeshEditCommand::TransformUvs {
                    ids: vec![v],
                    scale: [3.0, 2.0],
                    offset: [0.1, -0.2],
                    pivot: [0.0, 0.0],
                },
            )
            .unwrap();
        assert_ne!(mesh.vertex(v).unwrap().uv, [0.2, 0.3]);
        history.undo(&mut mesh).unwrap();
        assert_eq!(mesh, before);
    }

    #[test]
    fn uv_seams_mark_query_split_propagate_and_undo() {
        let (mut mesh, _a, _b, _c, _d, _f) = quad_mesh();
        let edge = mesh.edges().next().unwrap().0;
        assert!(mesh.uv_seam_edges().is_empty());
        mesh.set_uv_seam(edge, true).unwrap();
        assert!(mesh.is_uv_seam(edge));
        assert_eq!(mesh.uv_seam_edges(), vec![edge]);
        // Missing edge / zero id rejected.
        assert!(matches!(
            mesh.set_uv_seam(EdgeId(999), true).unwrap_err(),
            MeshEditError::MissingEdge(_)
        ));
        assert!(matches!(
            mesh.set_uv_seam(EdgeId(0), true).unwrap_err(),
            MeshEditError::InvalidId(_)
        ));

        let before = mesh.clone();
        let mut history = CommandHistory::new();
        history
            .apply(
                &mut mesh,
                MeshEditCommand::SplitEdge {
                    edge_id: edge,
                    t: 0.5,
                },
            )
            .unwrap();
        mesh.validate_invariants().unwrap();
        // The seam follows both sub-edges.
        let seams = mesh.uv_seam_edges();
        assert_eq!(seams.len(), 2, "seams={seams:?}");
        for seam in &seams {
            let e = mesh.edge(*seam).unwrap();
            assert!(mesh.has_vertex(e.a) && mesh.has_vertex(e.b));
        }
        history.undo(&mut mesh).unwrap();
        assert_eq!(mesh, before);
        assert_eq!(mesh.uv_seam_edges(), vec![edge]);

        // Batch seam command.
        let other = mesh.edges().nth(1).unwrap().0;
        mesh.set_uv_seams(&[edge, other], true).unwrap();
        assert_eq!(mesh.uv_seam_edges().len(), 2);
        mesh.set_uv_seams(&[edge], false).unwrap();
        assert_eq!(mesh.uv_seam_edges(), vec![other]);
        assert!(matches!(
            mesh.set_uv_seams(&[], true).unwrap_err(),
            MeshEditError::EmptySelection
        ));
    }

    // ----- Snap ------------------------------------------------------------

    #[test]
    fn snap_grid_rounds_and_validates_spacing() {
        let mut mesh = EditableMesh::new();
        let v = mesh.add_vertex(vtx(0.1, 0.2, 0.9)).unwrap();
        let moved = mesh
            .snap_vertices(
                &[v],
                &SnapTarget::Grid {
                    spacing: [0.5, 0.5, 0.5],
                    offset: [0.0, 0.0, 0.0],
                },
            )
            .unwrap();
        assert_eq!(moved, vec![v]);
        assert_eq!(mesh.vertex(v).unwrap().position, [0.0, 0.0, 1.0]);

        // Offset grid: spacing 2, offset 1 -> 0.1 snaps to 1.0.
        mesh.set_vertex_position(v, [0.1, 3.0, -0.9]).unwrap();
        mesh.snap_vertices(
            &[v],
            &SnapTarget::Grid {
                spacing: [2.0, 2.0, 2.0],
                offset: [1.0, 1.0, 1.0],
            },
        )
        .unwrap();
        assert_eq!(mesh.vertex(v).unwrap().position, [1.0, 3.0, -1.0]);

        let before = mesh.clone();
        let err = mesh
            .snap_vertices(
                &[v],
                &SnapTarget::Grid {
                    spacing: [0.0, 1.0, 1.0],
                    offset: [0.0; 3],
                },
            )
            .unwrap_err();
        assert!(matches!(err, MeshEditError::InvalidMesh(_)));
        let err = mesh
            .snap_vertices(
                &[v],
                &SnapTarget::Grid {
                    spacing: [f32::NAN, 1.0, 1.0],
                    offset: [0.0; 3],
                },
            )
            .unwrap_err();
        assert!(matches!(err, MeshEditError::NonFinite(_)));
        assert_eq!(mesh, before);
    }

    #[test]
    fn snap_to_vertices_nearest_tie_and_distance_limit() {
        let mut mesh = EditableMesh::new();
        let source = mesh.add_vertex(vtx(0.0, 0.0, 0.0)).unwrap();
        let near_pos = mesh.add_vertex(vtx(1.0, 0.0, 0.0)).unwrap();
        let far_pos = mesh.add_vertex(vtx(-1.0, 0.0, 0.0)).unwrap();

        // Equal distance tie resolves to the lower stable ID (near_pos id).
        let moved = mesh
            .snap_vertices(
                &[source],
                &SnapTarget::Vertices {
                    candidates: vec![far_pos, near_pos],
                    max_distance: None,
                },
            )
            .unwrap();
        assert_eq!(moved, vec![source]);
        assert_eq!(mesh.vertex(source).unwrap().position, [1.0, 0.0, 0.0]);

        // Distance limit prevents the move.
        mesh.set_vertex_position(source, [0.0, 0.0, 0.0]).unwrap();
        let moved = mesh
            .snap_vertices(
                &[source],
                &SnapTarget::Vertices {
                    candidates: vec![near_pos],
                    max_distance: Some(0.5),
                },
            )
            .unwrap();
        assert!(moved.is_empty());
        assert_eq!(mesh.vertex(source).unwrap().position, [0.0, 0.0, 0.0]);

        // Empty candidate list means all other vertices.
        let moved = mesh
            .snap_vertices(
                &[source],
                &SnapTarget::Vertices {
                    candidates: Vec::new(),
                    max_distance: None,
                },
            )
            .unwrap();
        assert_eq!(moved, vec![source]);

        // Missing candidate / NaN limit rejected.
        let err = mesh
            .snap_vertices(
                &[source],
                &SnapTarget::Vertices {
                    candidates: vec![VertexId(999)],
                    max_distance: None,
                },
            )
            .unwrap_err();
        assert!(matches!(err, MeshEditError::MissingVertex(_)));
        let err = mesh
            .snap_vertices(
                &[source],
                &SnapTarget::Vertices {
                    candidates: vec![near_pos],
                    max_distance: Some(f32::NAN),
                },
            )
            .unwrap_err();
        assert!(matches!(err, MeshEditError::NonFinite(_)));
    }

    #[test]
    fn snap_to_points_and_history_undo() {
        let mut mesh = EditableMesh::new();
        let v = mesh.add_vertex(vtx(0.0, 0.0, 0.0)).unwrap();
        let mut history = CommandHistory::new();
        history
            .apply(
                &mut mesh,
                MeshEditCommand::SnapVertices {
                    ids: vec![v],
                    target: SnapTarget::Points {
                        points: vec![[0.0, 2.0, 0.0], [0.0, 1.0, 0.0]],
                        max_distance: None,
                    },
                },
            )
            .unwrap();
        assert_eq!(mesh.vertex(v).unwrap().position, [0.0, 1.0, 0.0]);
        history.undo(&mut mesh).unwrap();
        assert_eq!(mesh.vertex(v).unwrap().position, [0.0, 0.0, 0.0]);

        // Empty point list is a typed error.
        let err = mesh
            .snap_vertices(
                &[v],
                &SnapTarget::Points {
                    points: Vec::new(),
                    max_distance: None,
                },
            )
            .unwrap_err();
        assert!(matches!(err, MeshEditError::EmptySelection));
    }

    // ----- Loop cut --------------------------------------------------------

    #[test]
    fn loop_cut_single_quad_splits_into_two_quads() {
        let (mut mesh, a, b, _c, _d, _f) = quad_mesh();
        let edge_ab = mesh.edge_id_for_vertices(a, b).unwrap();
        let inserted = mesh.loop_cut(edge_ab, 0.5).unwrap();
        assert_eq!(inserted.len(), 2);
        mesh.validate_invariants().unwrap();
        assert_eq!(mesh.vertex_count(), 6);
        assert_eq!(mesh.face_count(), 2);
        for (_id, face) in mesh.faces() {
            assert_eq!(face.vertices().len(), 4);
        }
        // New vertices lie at the midpoints of ab and cd.
        let positions: Vec<[f32; 3]> = inserted
            .iter()
            .map(|id| mesh.vertex(*id).unwrap().position)
            .collect();
        assert!(positions.contains(&[0.5, 0.0, 0.0]));
        assert!(positions.contains(&[0.5, 1.0, 0.0]));
    }

    #[test]
    fn loop_cut_command_undo_restores_exact_mesh() {
        let (mut mesh, a, b, _c, _d, _f) = quad_mesh();
        let edge_ab = mesh.edge_id_for_vertices(a, b).unwrap();
        let before = mesh.clone();
        let mut history = CommandHistory::new();
        history
            .apply(
                &mut mesh,
                MeshEditCommand::LoopCut {
                    edge_id: edge_ab,
                    t: 0.3,
                },
            )
            .unwrap();
        assert_eq!(mesh.face_count(), 2);
        assert_eq!(mesh.vertex_count(), 6);
        history.undo(&mut mesh).unwrap();
        assert_eq!(mesh, before);
        history.redo(&mut mesh).unwrap();
        assert_eq!(mesh.face_count(), 2);
    }

    #[test]
    fn loop_cut_quad_strip_continues_through_opposite_edges() {
        let (mut mesh, ids) = grid_mesh(2, 1);
        // Left vertical edge between row0/col0 and row1/col0.
        let left = mesh.edge_id_for_vertices(ids[0][0], ids[1][0]).unwrap();
        let inserted = mesh.loop_cut(left, 0.5).unwrap();
        assert_eq!(inserted.len(), 3, "one split per vertical loop edge");
        mesh.validate_invariants().unwrap();
        assert_eq!(mesh.vertex_count(), 9); // 6 + 3
        assert_eq!(mesh.face_count(), 4); // 2 quads -> 4 quads
        for (_id, face) in mesh.faces() {
            assert_eq!(face.vertices().len(), 4);
        }
        let report = mesh.validate_topology();
        assert!(!report.has_errors(), "report={report:?}");

        // Exact undo through the command history on a fresh strip.
        let (mut mesh2, ids2) = grid_mesh(2, 1);
        let left2 = mesh2.edge_id_for_vertices(ids2[0][0], ids2[1][0]).unwrap();
        let before = mesh2.clone();
        let mut history = CommandHistory::new();
        history
            .apply(
                &mut mesh2,
                MeshEditCommand::LoopCut {
                    edge_id: left2,
                    t: 0.25,
                },
            )
            .unwrap();
        assert_eq!(mesh2.face_count(), 4);
        history.undo(&mut mesh2).unwrap();
        assert_eq!(mesh2, before);
    }

    #[test]
    fn loop_cut_transactional_rollback_and_triangle_fallback() {
        let mut mesh = tri_mesh();
        let edge = mesh.edges().next().unwrap().0;
        let before = mesh.clone();
        for bad_t in [0.0f32, 1.0, f32::NAN] {
            let result = mesh.loop_cut(edge, bad_t);
            assert!(result.is_err());
            assert_eq!(mesh, before, "mesh mutated for t={bad_t}");
        }
        assert!(matches!(
            mesh.loop_cut(EdgeId(999), 0.5).unwrap_err(),
            MeshEditError::MissingEdge(_)
        ));

        // A triangle incident to the loop edge degrades to a plain edge split.
        let inserted = mesh.loop_cut(edge, 0.5).unwrap();
        assert_eq!(inserted.len(), 1);
        mesh.validate_invariants().unwrap();
        assert_eq!(mesh.face_count(), 1);
        assert_eq!(mesh.faces().next().unwrap().1.vertices().len(), 4);
    }

    // ----- Bevel -----------------------------------------------------------

    #[test]
    fn bevel_manifold_edge_builds_strip_and_undoes_exactly() {
        let (mut mesh, ids) = grid_mesh(2, 1);
        let edge = mesh.edge_id_for_vertices(ids[0][1], ids[1][1]).unwrap();
        let before = mesh.clone();
        let mut history = CommandHistory::new();
        history
            .apply(
                &mut mesh,
                MeshEditCommand::BevelEdges {
                    edge_ids: vec![edge],
                    width: 0.1,
                },
            )
            .unwrap();
        mesh.validate_invariants().unwrap();
        assert_eq!(mesh.vertex_count(), 8, "6 - 2 endpoints + 4 cuts");
        assert_eq!(mesh.face_count(), 3, "2 rebuilt faces + strip");
        assert!(!mesh.has_vertex(ids[0][1]));
        assert!(!mesh.has_vertex(ids[1][1]));
        let report = mesh.validate_topology();
        assert!(!report.has_errors(), "report={report:?}");
        // The open strip legitimately has boundary edges, but no defects.
        assert!(!report.boundary_edges.is_empty());
        history.undo(&mut mesh).unwrap();
        assert_eq!(mesh, before);
        history.redo(&mut mesh).unwrap();
        assert_eq!(mesh.face_count(), 3);
    }

    #[test]
    fn bevel_interior_grid_edge_creates_corner_faces() {
        let (mut mesh, ids) = grid_mesh(3, 3);
        // Horizontal edge between two interior vertices (row 1, cols 1-2).
        let edge = mesh.edge_id_for_vertices(ids[1][1], ids[1][2]).unwrap();
        let outer_boundary_edges = mesh.validate_topology().boundary_edges.len();
        assert_eq!(outer_boundary_edges, 12);
        let new_faces = mesh.bevel_edges(&[edge], 0.1).unwrap();
        // 1 strip + 2 corner triangles (both endpoints have degree 4).
        assert_eq!(new_faces.len(), 3);
        mesh.validate_invariants().unwrap();
        assert_eq!(mesh.vertex_count(), 20, "16 - 2 + 6 cuts");
        assert_eq!(mesh.face_count(), 12, "9 + strip + 2 corners");
        let report = mesh.validate_topology();
        assert!(!report.has_errors(), "report={report:?}");
        assert_eq!(
            report.boundary_edges.len(),
            outer_boundary_edges,
            "interior bevel must not add boundary edges: {report:?}"
        );
    }

    #[test]
    fn bevel_rejects_connected_edges_bad_width_and_rolls_back() {
        // Two edges sharing a vertex.
        let (mut mesh, ids) = grid_mesh(2, 1);
        let e1 = mesh.edge_id_for_vertices(ids[0][0], ids[0][1]).unwrap();
        let e2 = mesh.edge_id_for_vertices(ids[0][1], ids[0][2]).unwrap();
        let before = mesh.clone();
        let err = mesh.bevel_edges(&[e1, e2], 0.1).unwrap_err();
        assert!(matches!(err, MeshEditError::UnsupportedTopology(_)));
        assert_eq!(mesh, before);

        // Two manifold vertical edges linked by a horizontal edge.
        let (mut grid, gids) = grid_mesh(3, 1);
        let v1 = grid.edge_id_for_vertices(gids[0][1], gids[1][1]).unwrap();
        let v2 = grid.edge_id_for_vertices(gids[0][2], gids[1][2]).unwrap();
        let err = grid.bevel_edges(&[v1, v2], 0.1).unwrap_err();
        assert!(matches!(err, MeshEditError::UnsupportedTopology(_)));

        // Width validation and missing edge.
        let (mut single, sids) = grid_mesh(2, 1);
        let edge = single.edge_id_for_vertices(sids[0][1], sids[1][1]).unwrap();
        let snapshot = single.clone();
        assert!(matches!(
            single.bevel_edges(&[edge], 0.0).unwrap_err(),
            MeshEditError::InvalidMesh(_)
        ));
        assert!(matches!(
            single.bevel_edges(&[edge], f32::NAN).unwrap_err(),
            MeshEditError::NonFinite(_)
        ));
        assert!(matches!(
            single.bevel_edges(&[edge], 1.0).unwrap_err(),
            MeshEditError::InvalidMesh(_)
        ));
        assert!(matches!(
            single.bevel_edges(&[EdgeId(999)], 0.1).unwrap_err(),
            MeshEditError::MissingEdge(_)
        ));
        assert_eq!(single, snapshot);
    }

    // ----- Winding / normals -----------------------------------------------

    #[test]
    fn flip_faces_and_winding_consistency_on_cube() {
        let (mut mesh, _vertices, faces) = cube_mesh();
        let report = mesh.validate_topology();
        assert!(!report.has_errors(), "clean cube: {report:?}");
        assert!(report.boundary_edges.is_empty());

        // Flip the top face: its four shared edges become same-direction.
        mesh.flip_faces(&[faces[1]]).unwrap();
        let report = mesh.validate_topology();
        assert_eq!(report.inconsistent_winding_edges.len(), 4);

        // Recalculate winding repairs exactly that face.
        let flipped = mesh.make_winding_consistent().unwrap();
        assert_eq!(flipped, 1);
        let report = mesh.validate_topology();
        assert!(!report.has_errors(), "after fix: {report:?}");

        // Flip every face (global inversion): relative winding stays
        // consistent but signed volume is negative, so the volume rule flips
        // the whole component back.
        let all: Vec<FaceId> = mesh.faces().map(|(id, _)| id).collect();
        mesh.flip_faces(&all).unwrap();
        assert!(mesh
            .validate_topology()
            .inconsistent_winding_edges
            .is_empty());
        let flipped = mesh.make_winding_consistent().unwrap();
        assert_eq!(flipped, 6);
        let report = mesh.validate_topology();
        assert!(!report.has_errors());
        assert!(report.boundary_edges.is_empty());
    }

    #[test]
    fn flip_faces_command_undo_restores_winding() {
        let (mut mesh, _v, faces) = cube_mesh();
        let before = mesh.clone();
        let mut history = CommandHistory::new();
        history
            .apply(
                &mut mesh,
                MeshEditCommand::FlipFaces {
                    face_ids: vec![faces[0]],
                },
            )
            .unwrap();
        assert_eq!(mesh.validate_topology().inconsistent_winding_edges.len(), 4);
        history.undo(&mut mesh).unwrap();
        assert_eq!(mesh, before);
    }

    #[test]
    fn clear_normals_resets_and_restores_exportability() {
        let mut mesh = tri_mesh();
        mesh.recalculate_normals(&[], 0.0).unwrap();
        assert!(mesh.vertices().all(|(_, vertex)| vertex.normal.is_some()));
        // Clearing one vertex creates the mixed state that export rejects.
        let cleared = mesh.clear_normals(&[VertexId(1)]).unwrap();
        assert_eq!(cleared, 1);
        assert!(matches!(
            mesh.to_mesh_asset().unwrap_err(),
            MeshEditError::InvalidMesh(_)
        ));
        // Clearing all removes normals entirely -> export succeeds.
        let cleared = mesh.clear_normals(&[]).unwrap();
        assert_eq!(cleared, 2);
        assert!(mesh.vertices().all(|(_, vertex)| vertex.normal.is_none()));
        mesh.to_mesh_asset().unwrap();

        // Command path + undo.
        mesh.recalculate_normals(&[], 0.0).unwrap();
        let before = mesh.clone();
        let mut history = CommandHistory::new();
        history
            .apply(
                &mut mesh,
                MeshEditCommand::ClearNormals {
                    vertex_ids: Vec::new(),
                },
            )
            .unwrap();
        assert!(mesh.vertices().all(|(_, vertex)| vertex.normal.is_none()));
        history.undo(&mut mesh).unwrap();
        assert_eq!(mesh, before);
    }

    // ----- Topology validation report --------------------------------------

    #[test]
    fn topology_report_detects_non_manifold_duplicate_degenerate_isolated() {
        // Non-manifold edge used by three faces.
        let mut non_manifold = EditableMesh::new();
        let a = non_manifold.add_vertex(vtx(0.0, 0.0, 0.0)).unwrap();
        let b = non_manifold.add_vertex(vtx(1.0, 0.0, 0.0)).unwrap();
        let c = non_manifold.add_vertex(vtx(0.0, 1.0, 0.0)).unwrap();
        let d = non_manifold.add_vertex(vtx(0.0, 0.0, 1.0)).unwrap();
        let e = non_manifold.add_vertex(vtx(1.0, 1.0, 1.0)).unwrap();
        non_manifold.add_triangle(a, b, c).unwrap();
        non_manifold.add_triangle(a, b, d).unwrap();
        non_manifold.add_triangle(a, b, e).unwrap();
        let ab = non_manifold.edge_id_for_vertices(a, b).unwrap();
        let report = non_manifold.validate_topology();
        assert!(report.non_manifold_edges.contains(&ab));
        assert!(non_manifold.ensure_topology_valid().is_err());

        // Duplicate coincident faces.
        let mut duplicates = EditableMesh::new();
        let a = duplicates.add_vertex(vtx(0.0, 0.0, 0.0)).unwrap();
        let b = duplicates.add_vertex(vtx(1.0, 0.0, 0.0)).unwrap();
        let c = duplicates.add_vertex(vtx(0.0, 1.0, 0.0)).unwrap();
        let f1 = duplicates.add_triangle(a, b, c).unwrap();
        let f2 = duplicates.add_triangle(a, b, c).unwrap();
        let report = duplicates.validate_topology();
        assert_eq!(report.duplicate_faces.len(), 1);
        assert_eq!(report.duplicate_faces[0].first, f1);
        assert_eq!(report.duplicate_faces[0].second, f2);
        assert!(duplicates.ensure_topology_valid().is_err());

        // Zero-area collinear face.
        let mut degenerate = EditableMesh::new();
        let a = degenerate.add_vertex(vtx(0.0, 0.0, 0.0)).unwrap();
        let b = degenerate.add_vertex(vtx(1.0, 0.0, 0.0)).unwrap();
        let c = degenerate.add_vertex(vtx(2.0, 0.0, 0.0)).unwrap();
        let f = degenerate.add_triangle(a, b, c).unwrap();
        let report = degenerate.validate_topology();
        assert!(report.zero_area_faces.contains(&f));
        assert!(degenerate.ensure_topology_valid().is_err());

        // Isolated vertex is a warning, not a topology error.
        let mut isolated = tri_mesh();
        let lonely = isolated.add_vertex(vtx(5.0, 5.0, 5.0)).unwrap();
        let report = isolated.validate_topology();
        assert!(report.isolated_vertices.contains(&lonely));
        assert!(!report.has_errors());
        assert!(report.has_warnings());

        // Empty mesh is fully clean.
        assert!(EditableMesh::new().validate_topology().is_clean());
    }

    #[test]
    fn topology_report_clean_for_normalled_closed_cube() {
        let (mut mesh, _v, _f) = cube_mesh();
        mesh.recalculate_normals(&[], std::f32::consts::PI).unwrap();
        let report = mesh.validate_topology();
        assert!(!report.has_errors(), "{report:?}");
        assert!(!report.has_warnings(), "{report:?}");
        assert!(report.is_clean());
        mesh.ensure_topology_valid().unwrap();
    }

    // ----- Batch atomicity -------------------------------------------------

    #[test]
    fn batch_applies_all_and_undoes_as_single_entry() {
        let (mut mesh, a, _b, _c, _d, face) = quad_mesh();
        mesh.add_material_slot(MaterialSlot::new("M", None).unwrap())
            .unwrap();
        let before = mesh.clone();
        let mut history = CommandHistory::new();
        let batch = MeshEditCommand::Batch {
            commands: vec![
                MeshEditCommand::TranslateVertices {
                    ids: vec![a],
                    delta: [1.0, 0.0, 0.0],
                },
                MeshEditCommand::SetVertexUv {
                    id: a,
                    uv: [0.25, 0.75],
                },
                MeshEditCommand::AssignFaceMaterial {
                    face_ids: vec![face],
                    material_index: 1,
                },
            ],
        };
        assert_eq!(batch.name(), "batch");
        history.apply(&mut mesh, batch).unwrap();
        assert_eq!(mesh.vertex(a).unwrap().position[0], 1.0);
        assert_eq!(mesh.vertex(a).unwrap().uv, [0.25, 0.75]);
        assert_eq!(mesh.face_material(face).unwrap(), 1);
        assert_eq!(history.undo_len(), 1);
        history.undo(&mut mesh).unwrap();
        assert_eq!(mesh, before);
        assert_eq!(history.redo_len(), 1);
        history.redo(&mut mesh).unwrap();
        assert_eq!(mesh.face_material(face).unwrap(), 1);
    }

    #[test]
    fn batch_failure_leaves_mesh_and_history_untouched() {
        let (mut mesh, a, _b, _c, _d, _face) = quad_mesh();
        let mut history = CommandHistory::new();
        // One successful command first.
        history
            .apply(
                &mut mesh,
                MeshEditCommand::TranslateVertices {
                    ids: vec![a],
                    delta: [0.5, 0.0, 0.0],
                },
            )
            .unwrap();
        let before = mesh.clone();
        let undo_len = history.undo_len();
        let result = history.apply(
            &mut mesh,
            MeshEditCommand::Batch {
                commands: vec![
                    MeshEditCommand::TranslateVertices {
                        ids: vec![a],
                        delta: [1.0, 0.0, 0.0],
                    },
                    MeshEditCommand::RemoveFace { id: FaceId(999) },
                ],
            },
        );
        assert!(matches!(result.unwrap_err(), MeshEditError::MissingFace(_)));
        // The first sub-command of the failed batch must not persist.
        assert_eq!(mesh, before);
        assert_eq!(history.undo_len(), undo_len);
        assert_eq!(history.redo_len(), 0);
    }

    #[test]
    fn batch_rejects_empty_nested_and_oversize() {
        let mut mesh = tri_mesh();
        let mut history = CommandHistory::new();
        let empty = history.apply(
            &mut mesh,
            MeshEditCommand::Batch {
                commands: Vec::new(),
            },
        );
        assert!(empty.is_err());

        let nested = history.apply(
            &mut mesh,
            MeshEditCommand::Batch {
                commands: vec![MeshEditCommand::Batch {
                    commands: Vec::new(),
                }],
            },
        );
        assert!(nested.is_err());

        let many: Vec<MeshEditCommand> = (0..=MAX_BATCH_COMMANDS)
            .map(|_| MeshEditCommand::MakeWindingConsistent)
            .collect();
        let oversize = history.apply(&mut mesh, MeshEditCommand::Batch { commands: many });
        assert!(matches!(
            oversize.unwrap_err(),
            MeshEditError::LimitExceeded(_)
        ));
    }

    #[test]
    fn new_commands_expose_stable_names() {
        let commands: Vec<MeshEditCommand> = vec![
            MeshEditCommand::AddMaterialSlot {
                slot: MaterialSlot::new("n", None).unwrap(),
            },
            MeshEditCommand::UpdateMaterialSlot {
                index: 0,
                name: "n".to_owned(),
                material_ref: None,
            },
            MeshEditCommand::RemoveMaterialSlot {
                index: 1,
                fallback: 0,
            },
            MeshEditCommand::AssignFaceMaterial {
                face_ids: vec![FaceId(1)],
                material_index: 0,
            },
            MeshEditCommand::SetVertexUv {
                id: VertexId(1),
                uv: [0.0, 0.0],
            },
            MeshEditCommand::TransformUvs {
                ids: vec![VertexId(1)],
                scale: [1.0, 1.0],
                offset: [0.0, 0.0],
                pivot: [0.0, 0.0],
            },
            MeshEditCommand::SetUvSeam {
                edge_ids: vec![EdgeId(1)],
                seam: true,
            },
            MeshEditCommand::SnapVertices {
                ids: vec![VertexId(1)],
                target: SnapTarget::Grid {
                    spacing: [1.0; 3],
                    offset: [0.0; 3],
                },
            },
            MeshEditCommand::LoopCut {
                edge_id: EdgeId(1),
                t: 0.5,
            },
            MeshEditCommand::BevelEdges {
                edge_ids: vec![EdgeId(1)],
                width: 0.1,
            },
            MeshEditCommand::FlipFaces {
                face_ids: vec![FaceId(1)],
            },
            MeshEditCommand::MakeWindingConsistent,
            MeshEditCommand::ClearNormals {
                vertex_ids: Vec::new(),
            },
        ];
        let names: Vec<&'static str> = commands.iter().map(MeshEditCommand::name).collect();
        assert_eq!(
            names,
            vec![
                "add_material_slot",
                "update_material_slot",
                "remove_material_slot",
                "assign_face_material",
                "set_vertex_uv",
                "transform_uvs",
                "set_uv_seam",
                "snap_vertices",
                "loop_cut",
                "bevel_edges",
                "flip_faces",
                "make_winding_consistent",
                "clear_normals",
            ]
        );
        for command in &commands {
            command.validate().unwrap();
        }
    }

    // __T118_INSERT__

    #[test]
    fn benchmark_smoke_mesh_edit_deterministic_checksum() {
        // Deterministic smoke workload (no wall-clock time): build, edit, report, export.
        fn checksum(mesh: &EditableMesh) -> u64 {
            fn mix(acc: &mut u64, bytes: &[u8]) {
                for &b in bytes {
                    *acc ^= u64::from(b);
                    *acc = acc.wrapping_mul(1_099_511_628_211u64);
                }
            }
            let mut acc: u64 = 14_695_981_039_346_656_037u64; // FNV-1a offset
            mix(&mut acc, &mesh.vertex_count().to_le_bytes());
            mix(&mut acc, &mesh.face_count().to_le_bytes());
            mix(&mut acc, &mesh.edge_count().to_le_bytes());
            for (id, v) in mesh.vertices() {
                mix(&mut acc, &id.0.to_le_bytes());
                for c in v.position {
                    mix(&mut acc, &c.to_bits().to_le_bytes());
                }
                for c in v.uv {
                    mix(&mut acc, &c.to_bits().to_le_bytes());
                }
                let has_n = u8::from(v.normal.is_some());
                mix(&mut acc, &[has_n]);
                if let Some(n) = v.normal {
                    for c in n {
                        mix(&mut acc, &c.to_bits().to_le_bytes());
                    }
                }
            }
            for (id, f) in mesh.faces() {
                mix(&mut acc, &id.0.to_le_bytes());
                mix(&mut acc, &f.material_index.to_le_bytes());
                mix(&mut acc, &(f.vertices().len() as u32).to_le_bytes());
                for vid in f.vertices() {
                    mix(&mut acc, &vid.0.to_le_bytes());
                }
            }
            acc
        }

        let mut mesh = EditableMesh::new();
        let a = mesh.add_vertex(vtx(0.0, 0.0, 0.0)).unwrap();
        let b = mesh.add_vertex(vtx(2.0, 0.0, 0.0)).unwrap();
        let c = mesh.add_vertex(vtx(2.0, 2.0, 0.0)).unwrap();
        let d = mesh.add_vertex(vtx(0.0, 2.0, 0.0)).unwrap();
        let f = mesh.add_face(vec![a, b, c, d]).unwrap();

        let mut history = CommandHistory::new();
        history
            .apply(
                &mut mesh,
                MeshEditCommand::ExtrudeFaces {
                    face_ids: vec![f],
                    distance: 1.0,
                    direction: Some([0.0, 0.0, 1.0]),
                },
            )
            .unwrap();
        history
            .apply(
                &mut mesh,
                MeshEditCommand::RecalculateNormals {
                    vertex_ids: Vec::new(),
                    smoothing_angle_radians: std::f32::consts::FRAC_PI_4,
                },
            )
            .unwrap();
        let report = mesh.validate_topology();
        assert!(report.non_manifold_edges.is_empty());
        assert!(report.duplicate_faces.is_empty());
        assert!(report.zero_area_faces.is_empty());

        let snap_ids: Vec<VertexId> = mesh.vertices().map(|(id, _)| id).take(4).collect();
        history
            .apply(
                &mut mesh,
                MeshEditCommand::SnapVertices {
                    ids: snap_ids,
                    target: SnapTarget::Grid {
                        spacing: [0.5, 0.5, 0.5],
                        offset: [0.0, 0.0, 0.0],
                    },
                },
            )
            .unwrap();

        let c1 = checksum(&mesh);
        let export = mesh.to_mesh_asset().unwrap();
        let roundtrip = EditableMesh::from_mesh_asset(&export).unwrap();
        let c2 = checksum(&roundtrip);
        let report2 = roundtrip.validate_topology();
        assert!(report2.zero_area_faces.is_empty());
        assert!(roundtrip.validate_invariants().is_ok());
        let c1b = checksum(&mesh);
        assert_eq!(c1, c1b);
        assert!(export.vertices.len() >= 8);
        assert!(export.indices.len() >= 24);
        assert_ne!(c2, 0);
    }
}
