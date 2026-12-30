use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::assets::{MeshAsset, Vertex3};
use crate::ga::{GaError, Motor};

/// Максимум вершин в редактируемой сетке.
pub const MAX_EDIT_VERTICES: usize = 65_536;
/// Максимум граней в редактируемой сетке.
pub const MAX_EDIT_FACES: usize = 131_072;
/// Максимум рёбер в редактируемой сетке.
pub const MAX_EDIT_EDGES: usize = 262_144;
/// Максимум вершин в одной грани (полигон).
pub const MAX_FACE_VERTICES: usize = 64;
/// Максимум команд в истории undo/redo.
pub const MAX_UNDO_HISTORY: usize = 256;
/// Максимум вершин, затрагиваемых одной командой трансформации.
pub const MAX_COMMAND_VERTICES: usize = MAX_EDIT_VERTICES;
/// Безопасный верхний предел ID (2^53 - 1), чтобы ID стабильно
/// сериализовался в JSON-число без потери точности.
pub const MAX_STABLE_ID: u32 = 0x001F_FFFF;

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
    InvalidId(String),
    DuplicateId(String),
    MissingVertex(VertexId),
    MissingEdge(EdgeId),
    MissingFace(FaceId),
    InvalidFace(String),
    InvalidVertex(String),
    InvalidMesh(String),
    NonFinite(String),
    Overflow(String),
    LimitExceeded(String),
    IdExhausted(String),
    EmptySelection,
    EmptyHistory,
    NothingToRedo,
    HistoryLimit,
    Ga(GaError),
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
            Self::InvalidFace(message) => write!(f, "недопустимая грань: {message}"),
            Self::InvalidVertex(message) => write!(f, "недопустимая вершина: {message}"),
            Self::InvalidMesh(message) => write!(f, "недопустимая сетка: {message}"),
            Self::NonFinite(message) => write!(f, "нечисловое значение: {message}"),
            Self::Overflow(message) => write!(f, "переполнение: {message}"),
            Self::LimitExceeded(message) => write!(f, "превышен лимит: {message}"),
            Self::IdExhausted(message) => write!(f, "исчерпан диапазон ID: {message}"),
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
    pub position: [f32; 3],
    pub uv: [f32; 2],
    /// Необязательная нормаль вершины. При трансформациях обновляется
    /// (жёсткая: поворот мотора; масштаб: инверсный покомпонентный масштаб
    /// с нормализацией).
    pub normal: Option<[f32; 3]>,
}

impl MeshVertex {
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
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeshFace {
    vertices: Vec<VertexId>,
}

impl MeshFace {
    pub fn new(vertices: Vec<VertexId>) -> Result<Self, MeshEditError> {
        validate_face_vertices(&vertices)?;
        Ok(Self { vertices })
    }

    #[must_use]
    pub fn vertices(&self) -> &[VertexId] {
        &self.vertices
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
    pub a: VertexId,
    pub b: VertexId,
}

impl MeshEdge {
    #[must_use]
    pub fn new(a: VertexId, b: VertexId) -> Self {
        if a <= b {
            Self { a, b }
        } else {
            Self { a: b, b: a }
        }
    }

    #[must_use]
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
/// Детерминированное выделение элементов сетки по стабильным ID.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Selection {
    vertices: BTreeSet<VertexId>,
    edges: BTreeSet<EdgeId>,
    faces: BTreeSet<FaceId>,
}

impl Selection {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn vertices(&self) -> impl Iterator<Item = VertexId> + '_ {
        self.vertices.iter().copied()
    }

    pub fn edges(&self) -> impl Iterator<Item = EdgeId> + '_ {
        self.edges.iter().copied()
    }

    pub fn faces(&self) -> impl Iterator<Item = FaceId> + '_ {
        self.faces.iter().copied()
    }

    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    #[must_use]
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    #[must_use]
    pub fn face_count(&self) -> usize {
        self.faces.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty() && self.edges.is_empty() && self.faces.is_empty()
    }

    pub fn clear(&mut self) {
        self.vertices.clear();
        self.edges.clear();
        self.faces.clear();
    }

    pub fn clear_vertices(&mut self) {
        self.vertices.clear();
    }

    pub fn clear_edges(&mut self) {
        self.edges.clear();
    }

    pub fn clear_faces(&mut self) {
        self.faces.clear();
    }

    #[must_use]
    pub fn contains_vertex(&self, id: VertexId) -> bool {
        self.vertices.contains(&id)
    }

    #[must_use]
    pub fn contains_edge(&self, id: EdgeId) -> bool {
        self.edges.contains(&id)
    }

    #[must_use]
    pub fn contains_face(&self, id: FaceId) -> bool {
        self.faces.contains(&id)
    }

    pub fn select_vertex(&mut self, id: VertexId) -> bool {
        self.vertices.insert(id)
    }

    pub fn deselect_vertex(&mut self, id: VertexId) -> bool {
        self.vertices.remove(&id)
    }

    pub fn select_edge(&mut self, id: EdgeId) -> bool {
        self.edges.insert(id)
    }

    pub fn deselect_edge(&mut self, id: EdgeId) -> bool {
        self.edges.remove(&id)
    }

    pub fn select_face(&mut self, id: FaceId) -> bool {
        self.faces.insert(id)
    }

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
    Vertex,
    Edge,
    Face,
}

/// Результат выбора элемента (готово для hit-testing/пикинга).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectionItem {
    Vertex(VertexId),
    Edge(EdgeId),
    Face(FaceId),
}

impl SelectionItem {
    #[must_use]
    pub const fn kind(self) -> SelectionKind {
        match self {
            Self::Vertex(_) => SelectionKind::Vertex,
            Self::Edge(_) => SelectionKind::Edge,
            Self::Face(_) => SelectionKind::Face,
        }
    }
}
/// Редактируемая полигональная сетка со стабильными ID.
///
/// Инварианты:
/// - ID вершин/рёбер/граней уникальны, монотонны и не переиспользуются.
/// - Каждая грань ссылается только на существующие вершины, не содержит
///   повторов и имеет длину `3..=MAX_FACE_VERTICES`.
/// - Рёбра — канонические неориентированные пары вершин (`a < b`),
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
    pub fn new() -> Self {
        Self {
            vertices: BTreeMap::new(),
            edges: BTreeMap::new(),
            edge_lookup: BTreeMap::new(),
            edge_refcount: BTreeMap::new(),
            faces: BTreeMap::new(),
            next_vertex_id: 1,
            next_face_id: 1,
            next_edge_id: 1,
        }
    }

    #[must_use]
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    #[must_use]
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    #[must_use]
    pub fn face_count(&self) -> usize {
        self.faces.len()
    }

    pub fn vertices(&self) -> impl Iterator<Item = (VertexId, &MeshVertex)> {
        self.vertices.iter().map(|(id, vertex)| (*id, vertex))
    }

    pub fn edges(&self) -> impl Iterator<Item = (EdgeId, &MeshEdge)> {
        self.edges.iter().map(|(id, edge)| (*id, edge))
    }

    pub fn faces(&self) -> impl Iterator<Item = (FaceId, &MeshFace)> {
        self.faces.iter().map(|(id, face)| (*id, face))
    }

    #[must_use]
    pub fn vertex(&self, id: VertexId) -> Option<&MeshVertex> {
        self.vertices.get(&id)
    }

    #[must_use]
    pub fn vertex_mut(&mut self, id: VertexId) -> Option<&mut MeshVertex> {
        self.vertices.get_mut(&id)
    }

    #[must_use]
    pub fn edge(&self, id: EdgeId) -> Option<&MeshEdge> {
        self.edges.get(&id)
    }

    #[must_use]
    pub fn face(&self, id: FaceId) -> Option<&MeshFace> {
        self.faces.get(&id)
    }

    #[must_use]
    pub fn has_vertex(&self, id: VertexId) -> bool {
        self.vertices.contains_key(&id)
    }

    #[must_use]
    pub fn has_edge(&self, id: EdgeId) -> bool {
        self.edges.contains_key(&id)
    }

    #[must_use]
    pub fn has_face(&self, id: FaceId) -> bool {
        self.faces.contains_key(&id)
    }

    #[must_use]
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
    pub id: EdgeId,
    pub edge: MeshEdge,
}

/// Снимок удалённой вершины для обратимой команды.
#[derive(Clone, Debug, PartialEq)]
pub struct RemovedVertex {
    pub id: VertexId,
    pub vertex: MeshVertex,
    pub removed_faces: Vec<(FaceId, MeshFace)>,
    pub removed_edges: Vec<RemovedEdge>,
}

/// Снимок удалённой грани для обратимой команды.
#[derive(Clone, Debug, PartialEq)]
pub struct RemovedFace {
    pub id: FaceId,
    pub face: MeshFace,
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
        // First pass: count how many new edges are needed.
        let mut new_edges = 0usize;
        for key in &keys {
            if !self.edge_lookup.contains_key(key) {
                new_edges += 1;
            }
        }
        if new_edges > 0 {
            let total = self
                .edges
                .len()
                .checked_add(new_edges)
                .ok_or_else(|| MeshEditError::Overflow("число рёбер".to_owned()))?;
            if total > MAX_EDIT_EDGES {
                return Err(MeshEditError::LimitExceeded(format!(
                    "число рёбер {total} > {MAX_EDIT_EDGES}"
                )));
            }
        }
        for key in keys {
            if let Some(edge_id) = self.edge_lookup.get(&key).copied() {
                let count = self.edge_refcount.entry(edge_id).or_insert(0);
                *count = count
                    .checked_add(1)
                    .ok_or_else(|| MeshEditError::Overflow("счётчик ссылок ребра".to_owned()))?;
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
        let face = MeshFace::new(vertices)?;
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
    pub factors: [f32; 3],
}

impl Scale3 {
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
    /// только если они заданы у всех вершин; если нормалей нет ни у одной —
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
            snapshot.add_face_in_place(new_verts)?;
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
            snapshot.add_face_in_place(vec![*a, *b, b2, a2])?;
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
            // inner face keeps same winding
            snapshot.add_face_in_place(inner_ids.clone())?;
            // side faces
            let verts = face.vertices();
            for index in 0..verts.len() {
                let a = verts[index];
                let b = verts[(index + 1) % verts.len()];
                let b2 = inner_ids[(index + 1) % verts.len()];
                let a2 = inner_ids[index];
                snapshot.add_face_in_place(vec![a, b, b2, a2])?;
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
                    "split edge normal",
                )?)
            }
            (Some(na), None) => Some(na),
            (None, Some(nb)) => Some(nb),
            (None, None) => None,
        };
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
        let new_vertex = MeshVertex::new(position, uv, normal)?;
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
            snapshot.add_face_in_place(new_verts)?;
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

        let mut snapshot = self.clone();
        snapshot.remove_face_internal(face_id)?;
        let f1 = snapshot.add_face_in_place(poly1)?;
        let f2 = snapshot.add_face_in_place(poly2)?;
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
                self.add_face_in_place(dedup)?;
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
/// Снимок состояния вершины для undo.
#[derive(Clone, Debug, PartialEq)]
pub struct VertexState {
    pub id: VertexId,
    pub vertex: MeshVertex,
}

#[derive(Clone, Debug, PartialEq)]
pub enum MeshEditCommand {
    /// Добавить вершину. `desired_id` не поддерживается (ID стабильно выделяются).
    AddVertex { vertex: MeshVertex },
    /// Удалить вершину (с очисткой инцидентных граней/рёбер).
    RemoveVertex { id: VertexId },
    /// Установить позицию вершины.
    SetVertexPosition { id: VertexId, position: [f32; 3] },
    /// Переместить выделенные вершины.
    TranslateVertices { ids: Vec<VertexId>, delta: [f32; 3] },
    /// Повернуть выделенные вершины вокруг pivot.
    RotateVertices {
        ids: Vec<VertexId>,
        axis: [f32; 3],
        angle_radians: f32,
        pivot: [f32; 3],
    },
    /// Масштабировать выделенные вершины вокруг pivot.
    ScaleVertices {
        ids: Vec<VertexId>,
        scale: Scale3,
        pivot: [f32; 3],
    },
    /// Жёсткая трансформация мотора для выделенных вершин.
    TransformVerticesRigid { ids: Vec<VertexId>, motor: Motor },
    /// Добавить грань (треугольник/полигон).
    AddFace { vertices: Vec<VertexId> },
    /// Удалить грань.
    RemoveFace { id: FaceId },
    /// Зарезервировано для ч.2: extrude/bevel/inset/loop-cut.
    /// Extrude selected faces as a region.
    ExtrudeFaces {
        face_ids: Vec<FaceId>,
        /// Extrusion distance along per-face/per-vertex normals when `direction` is None.
        distance: f32,
        /// Optional explicit offset vector applied to all cap vertices.
        direction: Option<[f32; 3]>,
    },
    /// Inset selected faces.
    InsetFaces {
        face_ids: Vec<FaceId>,
        /// Inset amount in [0.0, 1.0] relative to centroid-to-vertex distance.
        thickness: f32,
        /// Optional depth offset along face normal.
        depth: f32,
    },
    /// Split an edge by inserting a vertex at parameter t in (0, 1).
    SplitEdge { edge_id: EdgeId, t: f32 },
    /// Split a face by inserting an edge between two non-adjacent vertices of the face.
    SplitFace {
        face_id: FaceId,
        vertex_a: VertexId,
        vertex_b: VertexId,
    },
    /// Weld/merge vertices into one vertex. First vertex is the stable kept ID.
    WeldVertices {
        vertex_ids: Vec<VertexId>,
        /// Optional target position; when None uses centroid of merged vertices.
        target_position: Option<[f32; 3]>,
    },
    /// Merge selected vertices that are within `distance` of each other.
    MergeVerticesByDistance {
        vertex_ids: Vec<VertexId>,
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
}

impl MeshEditCommand {
    #[must_use]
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

/// Обратная операция для undo. Содержит только данные, необходимые для
/// восстановления предыдущего состояния.
#[derive(Clone, Debug, PartialEq)]
pub enum MeshEditInverse {
    RemoveVertex {
        id: VertexId,
    },
    RestoreVertex {
        removed: RemovedVertex,
    },
    SetVertexPosition {
        id: VertexId,
        previous: [f32; 3],
    },
    RestoreVertexStates {
        states: Vec<VertexState>,
    },
    RemoveFace {
        id: FaceId,
    },
    RestoreFace {
        removed: RemovedFace,
    },
    /// Full mesh snapshot for complex topology operations.
    RestoreMesh {
        mesh: Box<EditableMesh>,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct UndoEntry {
    pub command_name: &'static str,
    pub forward: MeshEditCommand,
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

fn apply_forward(
    mesh: &mut EditableMesh,
    command: &MeshEditCommand,
) -> Result<MeshEditInverse, MeshEditError> {
    command.validate()?;
    match command {
        MeshEditCommand::AddVertex { vertex } => {
            let id = mesh.add_vertex(vertex.clone())?;
            Ok(MeshEditInverse::RemoveVertex { id })
        }
        MeshEditCommand::RemoveVertex { id } => {
            let removed = mesh.remove_vertex(*id)?;
            Ok(MeshEditInverse::RestoreVertex { removed })
        }
        MeshEditCommand::SetVertexPosition { id, position } => {
            let previous = mesh.vertex_position(*id)?;
            mesh.set_vertex_position(*id, *position)?;
            Ok(MeshEditInverse::SetVertexPosition { id: *id, previous })
        }
        MeshEditCommand::TranslateVertices { ids, delta } => {
            let states = capture_vertex_states(mesh, ids)?;
            mesh.translate_vertices(ids, *delta)?;
            Ok(MeshEditInverse::RestoreVertexStates { states })
        }
        MeshEditCommand::RotateVertices {
            ids,
            axis,
            angle_radians,
            pivot,
        } => {
            let states = capture_vertex_states(mesh, ids)?;
            mesh.rotate_vertices(ids, *axis, *angle_radians, *pivot)?;
            Ok(MeshEditInverse::RestoreVertexStates { states })
        }
        MeshEditCommand::ScaleVertices { ids, scale, pivot } => {
            let states = capture_vertex_states(mesh, ids)?;
            mesh.scale_vertices(ids, *scale, *pivot)?;
            Ok(MeshEditInverse::RestoreVertexStates { states })
        }
        MeshEditCommand::TransformVerticesRigid { ids, motor } => {
            let states = capture_vertex_states(mesh, ids)?;
            mesh.transform_vertices_rigid(ids, motor)?;
            Ok(MeshEditInverse::RestoreVertexStates { states })
        }
        MeshEditCommand::AddFace { vertices } => {
            let id = mesh.add_face(vertices.clone())?;
            Ok(MeshEditInverse::RemoveFace { id })
        }
        MeshEditCommand::RemoveFace { id } => {
            let removed = mesh.remove_face(*id)?;
            Ok(MeshEditInverse::RestoreFace { removed })
        }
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
    }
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
    pub fn new() -> Self {
        Self {
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            max_entries: MAX_UNDO_HISTORY,
        }
    }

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
    pub fn undo_len(&self) -> usize {
        self.undo_stack.len()
    }

    #[must_use]
    pub fn redo_len(&self) -> usize {
        self.redo_stack.len()
    }

    #[must_use]
    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    #[must_use]
    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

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
}
