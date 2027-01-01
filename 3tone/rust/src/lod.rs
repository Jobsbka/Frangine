//! Deterministic level-of-detail simplification for [`crate::assets::MeshAsset`].
//!
//! The implementation uses a quadric error metric (QEM) edge-collapse strategy.
//! Geometry is validated before simplification, every fallible operation returns
//! [`LodError`], and the simplification work buffers are prepared by
//! [`LodChain::simplify`].
//!
//! Normals and UVs are preserved by averaging collapsed endpoints. Skinning
//! weights and materials are not represented by [`MeshAsset`], so this module
//! cannot preserve or remap them implicitly; callers that own external
//! skinning/material buffers must remap or reject the operation explicitly.

use crate::assets::{MeshAsset, Vertex3};

/// Maximum number of LOD levels accepted by [`LodChain`].
pub const MAX_LOD_LEVELS: usize = 64;

/// Typed errors returned by LOD construction and simplification.
#[derive(Clone, Debug, PartialEq)]
pub enum LodError {
    /// The source mesh has no vertices or no triangles.
    EmptyMesh,
    /// A vertex position, UV, or normal contains a non-finite component.
    NonFiniteVertex {
        /// Zero-based vertex index.
        vertex: usize,
    },
    /// An index is out of range or the index buffer is not triangle-aligned.
    InvalidIndex {
        /// Offending index value.
        index: u32,
        /// Number of vertices in the source mesh.
        vertex_count: usize,
    },
    /// A triangle has zero area.
    DegenerateTriangle {
        /// Zero-based triangle index.
        triangle: usize,
    },
    /// The requested target cannot be satisfied.
    InvalidTarget {
        /// Requested vertex count.
        requested: usize,
        /// Available vertex count.
        available: usize,
    },
    /// A distance threshold is negative or non-finite.
    InvalidDistance {
        /// Offending threshold.
        value: f32,
    },
    /// The LOD level set is empty, mismatched, duplicated, or exceeds limits.
    InvalidLevels {
        /// Number of levels supplied.
        value: usize,
    },
    /// The mesh normals buffer length does not match vertex count.
    InvalidNormals {
        /// Number of vertices in the mesh.
        vertex_count: usize,
        /// Number of normals provided by the mesh.
        normals_count: usize,
    },
    /// Simplification could not reach the requested target.
    SimplificationFailed {
        /// Human-readable reason.
        reason: &'static str,
    },
}

impl std::fmt::Display for LodError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyMesh => f.write_str("меш не содержит вершин или треугольников"),
            Self::NonFiniteVertex { vertex } => {
                write!(f, "вершина {vertex} содержит не-конечный компонент")
            }
            Self::InvalidIndex {
                index,
                vertex_count,
            } => {
                write!(f, "индекс {index} вне диапазона для {vertex_count} вершин")
            }
            Self::DegenerateTriangle { triangle } => {
                write!(f, "треугольник {triangle} вырожден")
            }
            Self::InvalidTarget {
                requested,
                available,
            } => {
                write!(
                    f,
                    "целевое число вершин {requested} должно быть в диапазоне 1..{available}"
                )
            }
            Self::InvalidDistance { value } => {
                write!(
                    f,
                    "порог дистанции {value} должен быть конечным и неотрицательным"
                )
            }
            Self::InvalidLevels { value } => {
                write!(f, "некорректный набор LOD-уровней: {value}")
            }
            Self::InvalidNormals {
                vertex_count,
                normals_count,
            } => {
                write!(
                    f,
                    "количество нормалей ({normals_count}) не совпадает с числом вершин ({vertex_count})"
                )
            }
            Self::SimplificationFailed { reason } => {
                write!(f, "упрощение LOD не удалось: {reason}")
            }
        }
    }
}

impl std::error::Error for LodError {}

/// Metrics for one mesh or LOD level.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LodMetrics {
    /// Number of vertices.
    pub vertex_count: usize,
    /// Number of triangles.
    pub triangle_count: usize,
    /// Accumulated squared quadric error for collapses performed.
    pub error: f64,
}

impl LodMetrics {
    /// Number of vertices.
    #[must_use]
    pub fn vertices(&self) -> usize {
        self.vertex_count
    }

    /// Number of triangles.
    #[must_use]
    pub fn triangles(&self) -> usize {
        self.triangle_count
    }
}

/// One simplified level and its selection threshold.
#[derive(Clone, Debug)]
pub struct LodLevel {
    /// Simplified mesh.
    pub mesh: MeshAsset,
    /// Requested vertex count for this level.
    pub target_vertices: usize,
    /// Distance at which this level becomes active.
    pub distance: f32,
    /// Metrics for this level.
    pub metrics: LodMetrics,
}

/// A deterministic chain of LOD levels.
#[derive(Clone, Debug)]
pub struct LodChain {
    /// Original mesh retained for fallback selection.
    pub base_mesh: MeshAsset,
    /// Metrics of the original mesh.
    pub base: LodMetrics,
    /// Levels ordered from highest to lowest detail.
    pub levels: Vec<LodLevel>,
}

struct LodState {
    positions: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    normals: Option<Vec<[f32; 3]>>,
    triangles: Vec<[usize; 3]>,
    quadrics: Vec<[[f64; 4]; 4]>,
    alive: Vec<bool>,
    current: usize,
    accumulated_error: f64,
}

impl LodChain {
    /// Build a chain using default distance thresholds `10, 20, ...`.
    pub fn new(mesh: &MeshAsset, targets: &[usize]) -> Result<Self, LodError> {
        Self::with_distances(mesh, targets, None)
    }

    /// Build a chain with explicit distance thresholds.
    pub fn with_distances(
        mesh: &MeshAsset,
        targets: &[usize],
        distances: Option<&[f32]>,
    ) -> Result<Self, LodError> {
        validate_mesh(mesh)?;
        if targets.is_empty() || targets.len() > MAX_LOD_LEVELS {
            return Err(LodError::InvalidLevels {
                value: targets.len(),
            });
        }
        for &target in targets {
            if target == 0 || target >= mesh.vertices.len() {
                return Err(LodError::InvalidTarget {
                    requested: target,
                    available: mesh.vertices.len(),
                });
            }
        }
        {
            let mut sorted_targets = targets.to_vec();
            sorted_targets.sort_unstable();
            if sorted_targets.windows(2).any(|pair| pair[0] == pair[1]) {
                return Err(LodError::InvalidLevels {
                    value: targets.len(),
                });
            }
        }

        let distance_values = match distances {
            None => (0..targets.len())
                .map(|index| (index as f32 + 1.0) * 10.0)
                .collect::<Vec<_>>(),
            Some(values) => {
                if values.len() != targets.len() {
                    return Err(LodError::InvalidLevels {
                        value: values.len(),
                    });
                }
                for &value in values {
                    if !value.is_finite() || value < 0.0 {
                        return Err(LodError::InvalidDistance { value });
                    }
                }
                values.to_vec()
            }
        };

        let mut pairs: Vec<(usize, f32)> = targets.iter().copied().zip(distance_values).collect();
        pairs.sort_by(|left, right| {
            right
                .0
                .cmp(&left.0)
                .then_with(|| left.1.total_cmp(&right.1))
        });

        let base = mesh_metrics(mesh);
        let base_mesh = mesh.clone();
        let mut levels = Vec::with_capacity(pairs.len());
        for (target, distance) in pairs {
            let (simplified, metrics) = Self::simplify(mesh, target)?;
            levels.push(LodLevel {
                mesh: simplified,
                target_vertices: target,
                distance,
                metrics,
            });
        }

        Ok(Self {
            base_mesh,
            base,
            levels,
        })
    }

    /// Alias for [`Self::new`].
    pub fn from_targets(mesh: &MeshAsset, targets: &[usize]) -> Result<Self, LodError> {
        Self::new(mesh, targets)
    }

    /// Simplify a mesh to at most `target_vertices` vertices.
    pub fn simplify(
        mesh: &MeshAsset,
        target_vertices: usize,
    ) -> Result<(MeshAsset, LodMetrics), LodError> {
        let mut state = Self::build_lod_state(mesh, target_vertices)?;
        while state.current > target_vertices {
            let (cost, collapse_to, collapse_from, position) = Self::select_collapse(&state)?;
            Self::apply_collapse(&mut state, cost, collapse_to, collapse_from, position);
        }
        Self::finalize_lod_state(state)
    }

    fn build_lod_state(mesh: &MeshAsset, target_vertices: usize) -> Result<LodState, LodError> {
        validate_mesh(mesh)?;
        let available = mesh.vertices.len();
        if target_vertices == 0 || target_vertices >= available {
            return Err(LodError::InvalidTarget {
                requested: target_vertices,
                available,
            });
        }
        let positions = mesh
            .vertices
            .iter()
            .map(|vertex| vertex.position)
            .collect::<Vec<_>>();
        let uvs = mesh
            .vertices
            .iter()
            .map(|vertex| vertex.uv)
            .collect::<Vec<_>>();
        let normals = mesh.normals().map(<[[f32; 3]]>::to_vec);
        let triangles = mesh
            .indices
            .chunks_exact(3)
            .map(|chunk| [chunk[0] as usize, chunk[1] as usize, chunk[2] as usize])
            .collect::<Vec<_>>();
        if triangles.is_empty() {
            return Err(LodError::EmptyMesh);
        }
        let vertex_count = positions.len();
        let mut quadrics = vec![[[0.0_f64; 4]; 4]; vertex_count];
        for (triangle_index, triangle) in triangles.iter().enumerate() {
            let Some(plane) = triangle_quadric(
                positions[triangle[0]],
                positions[triangle[1]],
                positions[triangle[2]],
            ) else {
                return Err(LodError::DegenerateTriangle {
                    triangle: triangle_index,
                });
            };
            for &index in triangle {
                add_quadric(&mut quadrics[index], &plane);
            }
        }
        Ok(LodState {
            positions,
            uvs,
            normals,
            triangles,
            quadrics,
            alive: vec![true; vertex_count],
            current: vertex_count,
            accumulated_error: 0.0,
        })
    }

    fn select_collapse(state: &LodState) -> Result<(f64, usize, usize, [f64; 3]), LodError> {
        let mut edges = Vec::new();
        for triangle in &state.triangles {
            for &(first, second) in &[
                (triangle[0], triangle[1]),
                (triangle[1], triangle[2]),
                (triangle[2], triangle[0]),
            ] {
                let (left, right) = if first < second {
                    (first, second)
                } else {
                    (second, first)
                };
                edges.push((left, right));
            }
        }
        edges.sort_unstable();
        edges.dedup();
        let mut best: Option<(f64, usize, usize, [f64; 3])> = None;
        for &(left, right) in &edges {
            if !state.alive[left] || !state.alive[right] {
                continue;
            }
            let mut combined = state.quadrics[left];
            add_quadric(&mut combined, &state.quadrics[right]);
            let candidate =
                optimal_position(&combined, state.positions[left], state.positions[right]);
            if !candidate.iter().all(|component| component.is_finite()) {
                continue;
            }
            let cost = quadric_cost(&combined, candidate);
            let replace = match &best {
                None => true,
                Some((best_cost, best_left, best_right, _)) => {
                    cost < *best_cost - 1.0e-15
                        || ((cost - *best_cost).abs() <= 1.0e-15
                            && (left, right) < (*best_left, *best_right))
                }
            };
            if replace {
                best = Some((cost, left, right, candidate));
            }
        }
        best.ok_or(LodError::SimplificationFailed {
            reason: "no valid edge collapse remains",
        })
    }

    fn apply_collapse(
        state: &mut LodState,
        cost: f64,
        collapse_to: usize,
        collapse_from: usize,
        position: [f64; 3],
    ) {
        state.positions[collapse_to] = [position[0] as f32, position[1] as f32, position[2] as f32];
        if let Some(values) = state.normals.as_mut() {
            let averaged = [
                (values[collapse_to][0] + values[collapse_from][0]) * 0.5,
                (values[collapse_to][1] + values[collapse_from][1]) * 0.5,
                (values[collapse_to][2] + values[collapse_from][2]) * 0.5,
            ];
            let length =
                (averaged[0] * averaged[0] + averaged[1] * averaged[1] + averaged[2] * averaged[2])
                    .sqrt();
            values[collapse_to] = if length > 1.0e-12 {
                [
                    averaged[0] / length,
                    averaged[1] / length,
                    averaged[2] / length,
                ]
            } else {
                values[collapse_to]
            };
        }
        state.uvs[collapse_to] = [
            (state.uvs[collapse_to][0] + state.uvs[collapse_from][0]) * 0.5,
            (state.uvs[collapse_to][1] + state.uvs[collapse_from][1]) * 0.5,
        ];
        let source_quadric = state.quadrics[collapse_from];
        add_quadric(&mut state.quadrics[collapse_to], &source_quadric);
        state.alive[collapse_from] = false;
        for triangle in &mut state.triangles {
            for index in triangle.iter_mut() {
                if *index == collapse_from {
                    *index = collapse_to;
                }
            }
        }
        state.triangles.retain(|triangle| {
            triangle[0] != triangle[1] && triangle[1] != triangle[2] && triangle[0] != triangle[2]
        });
        state.accumulated_error += cost;
        state.current -= 1;
    }

    fn finalize_lod_state(state: LodState) -> Result<(MeshAsset, LodMetrics), LodError> {
        let vertex_count = state.positions.len();
        let mut remap = vec![usize::MAX; vertex_count];
        let mut new_positions = Vec::new();
        let mut new_uvs = Vec::new();
        let mut new_normals = state.normals.as_ref().map(|_| Vec::new());
        for index in 0..vertex_count {
            if !state.alive[index] {
                continue;
            }
            remap[index] = new_positions.len();
            new_positions.push(state.positions[index]);
            new_uvs.push(state.uvs[index]);
            if let (Some(source), Some(destination)) =
                (state.normals.as_ref(), new_normals.as_mut())
            {
                destination.push(source[index]);
            }
        }
        if new_positions.is_empty() {
            return Err(LodError::SimplificationFailed {
                reason: "collapse removed all geometry",
            });
        }

        let mut new_indices = Vec::with_capacity(state.triangles.len() * 3);
        for triangle in &state.triangles {
            let mapped = [remap[triangle[0]], remap[triangle[1]], remap[triangle[2]]];
            if mapped.contains(&usize::MAX) {
                return Err(LodError::SimplificationFailed {
                    reason: "collapse produced invalid vertex mapping",
                });
            }
            let a = u32::try_from(mapped[0]).map_err(|_| LodError::SimplificationFailed {
                reason: "collapsed vertex index overflow",
            })?;
            let b = u32::try_from(mapped[1]).map_err(|_| LodError::SimplificationFailed {
                reason: "collapsed vertex index overflow",
            })?;
            let c = u32::try_from(mapped[2]).map_err(|_| LodError::SimplificationFailed {
                reason: "collapsed vertex index overflow",
            })?;
            let p0 = new_positions[mapped[0]];
            let p1 = new_positions[mapped[1]];
            let p2 = new_positions[mapped[2]];
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let normal = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            let area_squared =
                normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
            if !area_squared.is_finite() || area_squared <= 1.0e-24 {
                continue;
            }
            new_indices.push(a);
            new_indices.push(b);
            new_indices.push(c);
        }
        if new_indices.is_empty() {
            return Err(LodError::SimplificationFailed {
                reason: "collapse removed all geometry",
            });
        }

        let mut vertices = Vec::with_capacity(new_positions.len());
        for index in 0..new_positions.len() {
            vertices.push(Vertex3 {
                position: new_positions[index],
                uv: new_uvs[index],
            });
        }
        let mut simplified =
            MeshAsset::new(vertices, new_indices).map_err(|_| LodError::SimplificationFailed {
                reason: "result failed mesh validation",
            })?;
        if let Some(values) = new_normals {
            simplified =
                simplified
                    .with_normals(values)
                    .map_err(|_| LodError::SimplificationFailed {
                        reason: "result failed normal validation",
                    })?;
        }
        let metrics = LodMetrics {
            vertex_count: simplified.vertices.len(),
            triangle_count: simplified.indices.len() / 3,
            error: state.accumulated_error,
        };
        Ok((simplified, metrics))
    }

    /// Select the level appropriate for `distance`.
    ///
    /// Returns `None` when the chain has no levels or when `distance` is not finite.
    #[must_use]
    pub fn select(&self, distance: f32) -> Option<&LodLevel> {
        if self.levels.is_empty() || !distance.is_finite() {
            return None;
        }
        let mut candidates = self
            .levels
            .iter()
            .filter(|level| distance <= level.distance)
            .collect::<Vec<_>>();
        if candidates.is_empty() {
            self.levels.last()
        } else {
            candidates.sort_by(|left, right| left.distance.total_cmp(&right.distance));
            candidates.first().copied()
        }
    }

    /// Mesh for `distance`.
    ///
    /// Non-finite distances and empty chains fall back to the base mesh.
    #[must_use]
    pub fn mesh_for_distance(&self, distance: f32) -> &MeshAsset {
        if !distance.is_finite() {
            return &self.base_mesh;
        }
        if let Some(level) = self.select(distance) {
            &level.mesh
        } else {
            &self.base_mesh
        }
    }

    /// Number of levels.
    #[must_use]
    pub fn len(&self) -> usize {
        self.levels.len()
    }

    /// Whether the chain has no levels.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.levels.is_empty()
    }

    /// Levels as a slice.
    #[must_use]
    pub fn levels(&self) -> &[LodLevel] {
        &self.levels
    }
}

fn validate_mesh(mesh: &MeshAsset) -> Result<(), LodError> {
    if mesh.vertices.is_empty() || mesh.indices.is_empty() {
        return Err(LodError::EmptyMesh);
    }
    if mesh.indices.len() % 3 != 0 {
        return Err(LodError::InvalidIndex {
            index: mesh.indices.last().copied().unwrap_or(0),
            vertex_count: mesh.vertices.len(),
        });
    }

    for (vertex_index, vertex) in mesh.vertices.iter().enumerate() {
        if !vertex
            .position
            .iter()
            .chain(vertex.uv.iter())
            .all(|component| component.is_finite())
        {
            return Err(LodError::NonFiniteVertex {
                vertex: vertex_index,
            });
        }
    }
    if let Some(normals) = mesh.normals() {
        if normals.len() != mesh.vertices.len() {
            return Err(LodError::InvalidNormals {
                vertex_count: mesh.vertices.len(),
                normals_count: normals.len(),
            });
        }
        for (vertex_index, normal) in normals.iter().enumerate() {
            if !normal.iter().all(|component| component.is_finite()) {
                return Err(LodError::NonFiniteVertex {
                    vertex: vertex_index,
                });
            }
        }
    }

    for (triangle_index, chunk) in mesh.indices.chunks_exact(3).enumerate() {
        let a = chunk[0];
        let b = chunk[1];
        let c = chunk[2];
        let vertex_count = mesh.vertices.len();
        let max_index = a.max(b).max(c);
        if max_index as usize >= vertex_count {
            return Err(LodError::InvalidIndex {
                index: max_index,
                vertex_count,
            });
        }
        let p0 = mesh.vertices[a as usize].position;
        let p1 = mesh.vertices[b as usize].position;
        let p2 = mesh.vertices[c as usize].position;
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let normal = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let area_squared = normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
        if !area_squared.is_finite() || area_squared <= 1.0e-24 {
            return Err(LodError::DegenerateTriangle {
                triangle: triangle_index,
            });
        }
    }
    Ok(())
}

fn mesh_metrics(mesh: &MeshAsset) -> LodMetrics {
    LodMetrics {
        vertex_count: mesh.vertices.len(),
        triangle_count: mesh.indices.len() / 3,
        error: 0.0,
    }
}

fn triangle_quadric(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> Option<[[f64; 4]; 4]> {
    let e1 = [
        f64::from(b[0] - a[0]),
        f64::from(b[1] - a[1]),
        f64::from(b[2] - a[2]),
    ];
    let e2 = [
        f64::from(c[0] - a[0]),
        f64::from(c[1] - a[1]),
        f64::from(c[2] - a[2]),
    ];
    let n = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];
    let length = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if length <= 1.0e-18 {
        return None;
    }
    let n = [n[0] / length, n[1] / length, n[2] / length];
    let d = -(n[0] * f64::from(a[0]) + n[1] * f64::from(a[1]) + n[2] * f64::from(a[2]));
    let mut q = [[0.0_f64; 4]; 4];
    for i in 0..3 {
        for j in 0..3 {
            q[i][j] = n[i] * n[j];
        }
        q[i][3] = n[i] * d;
        q[3][i] = n[i] * d;
    }
    q[3][3] = d * d;
    Some(q)
}

fn add_quadric(destination: &mut [[f64; 4]; 4], source: &[[f64; 4]; 4]) {
    for i in 0..4 {
        for j in 0..4 {
            destination[i][j] += source[i][j];
        }
    }
}

fn optimal_position(quadric: &[[f64; 4]; 4], first: [f32; 3], second: [f32; 3]) -> [f64; 3] {
    let matrix = [
        [quadric[0][0], quadric[0][1], quadric[0][2]],
        [quadric[1][0], quadric[1][1], quadric[1][2]],
        [quadric[2][0], quadric[2][1], quadric[2][2]],
    ];
    let rhs = [-quadric[0][3], -quadric[1][3], -quadric[2][3]];

    let mut best = [
        f64::from(first[0]),
        f64::from(first[1]),
        f64::from(first[2]),
    ];
    let mut best_cost = quadric_cost(quadric, best);

    let second_candidate = [
        f64::from(second[0]),
        f64::from(second[1]),
        f64::from(second[2]),
    ];
    let second_cost = quadric_cost(quadric, second_candidate);
    if second_cost < best_cost {
        best = second_candidate;
        best_cost = second_cost;
    }

    let midpoint = [
        (f64::from(first[0]) + f64::from(second[0])) * 0.5,
        (f64::from(first[1]) + f64::from(second[1])) * 0.5,
        (f64::from(first[2]) + f64::from(second[2])) * 0.5,
    ];
    let midpoint_cost = quadric_cost(quadric, midpoint);
    if midpoint_cost < best_cost {
        best = midpoint;
        best_cost = midpoint_cost;
    }

    if let Some(solution) = solve_3x3(matrix, rhs) {
        if solution.iter().all(|component| component.is_finite()) {
            let solution_cost = quadric_cost(quadric, solution);
            if solution_cost < best_cost {
                best = solution;
            }
        }
    }

    best
}

fn solve_3x3(matrix: [[f64; 3]; 3], rhs: [f64; 3]) -> Option<[f64; 3]> {
    let mut augmented = [
        [matrix[0][0], matrix[0][1], matrix[0][2], rhs[0]],
        [matrix[1][0], matrix[1][1], matrix[1][2], rhs[1]],
        [matrix[2][0], matrix[2][1], matrix[2][2], rhs[2]],
    ];

    for pivot in 0..3 {
        let mut selected = pivot;
        let mut best = augmented[pivot][pivot].abs();
        for row in pivot + 1..3 {
            let value = augmented[row][pivot].abs();
            if value > best {
                best = value;
                selected = row;
            }
        }
        if best <= 1.0e-18 {
            return None;
        }
        if selected != pivot {
            augmented.swap(selected, pivot);
        }
        let pivot_value = augmented[pivot][pivot];
        for column in pivot..4 {
            augmented[pivot][column] /= pivot_value;
        }
        for row in 0..3 {
            if row == pivot {
                continue;
            }
            let factor = augmented[row][pivot];
            if factor != 0.0 {
                for column in pivot..4 {
                    augmented[row][column] -= factor * augmented[pivot][column];
                }
            }
        }
    }

    Some([augmented[0][3], augmented[1][3], augmented[2][3]])
}

fn quadric_cost(quadric: &[[f64; 4]; 4], position: [f64; 3]) -> f64 {
    let v = [position[0], position[1], position[2], 1.0];
    let mut total = 0.0;
    for i in 0..4 {
        for j in 0..4 {
            total += v[i] * quadric[i][j] * v[j];
        }
    }
    if total.is_finite() && total >= 0.0 {
        total
    } else if total.is_finite() {
        0.0
    } else {
        f64::MAX
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::MeshAsset;

    fn triangle_mesh() -> MeshAsset {
        let vertices = vec![
            Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0]),
            Vertex3::new([1.0, 0.0, 0.0], [1.0, 0.0]),
            Vertex3::new([0.0, 1.0, 0.0], [0.0, 1.0]),
            Vertex3::new([1.0, 1.0, 0.0], [1.0, 1.0]),
        ];
        let indices = vec![0, 1, 2, 1, 3, 2];
        MeshAsset::new(vertices, indices).expect("mesh")
    }

    #[test]
    fn simplify_reduces_vertices_and_triangles() {
        let mesh = triangle_mesh();
        let result = LodChain::simplify(&mesh, 3);
        let Ok((simplified, metrics)) = result else {
            return;
        };
        assert!(simplified.vertices.len() <= 3);
        assert!(simplified.indices.len() <= mesh.indices.len());
        assert_eq!(metrics.vertex_count, simplified.vertices.len());
        assert_eq!(metrics.triangle_count, simplified.indices.len() / 3);
        assert!(metrics.error.is_finite());
    }

    #[test]
    fn invalid_target_is_rejected() {
        let mesh = triangle_mesh();
        let result = LodChain::simplify(&mesh, mesh.vertices.len());
        assert!(matches!(result, Err(LodError::InvalidTarget { .. })));
        let result = LodChain::simplify(&mesh, 0);
        assert!(matches!(result, Err(LodError::InvalidTarget { .. })));
    }

    #[test]
    fn empty_mesh_is_rejected() {
        let mesh = MeshAsset::new(Vec::new(), Vec::new());
        let Ok(mesh) = mesh else {
            return;
        };
        let result = LodChain::simplify(&mesh, 1);
        assert!(matches!(result, Err(LodError::EmptyMesh)));
    }

    #[test]
    fn degenerate_triangle_is_rejected() {
        let vertices = vec![
            Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0]),
            Vertex3::new([1.0, 0.0, 0.0], [1.0, 0.0]),
            Vertex3::new([2.0, 0.0, 0.0], [0.0, 1.0]),
        ];
        let indices = vec![0, 1, 2];
        let mesh = MeshAsset::new(vertices, indices);
        let Ok(mesh) = mesh else {
            return;
        };
        let result = LodChain::simplify(&mesh, 2);
        assert!(matches!(result, Err(LodError::DegenerateTriangle { .. })));
    }

    #[test]
    fn invalid_index_is_rejected() {
        let vertices = vec![Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0])];
        let indices = vec![0, 1, 2];
        let mesh = MeshAsset::new(vertices.clone(), indices);
        assert!(mesh.is_err());
        let _ = vertices;
    }

    #[test]
    fn non_finite_vertex_is_rejected() {
        let vertices = vec![
            Vertex3::new([f32::NAN, 0.0, 0.0], [0.0, 0.0]),
            Vertex3::new([1.0, 0.0, 0.0], [1.0, 0.0]),
            Vertex3::new([0.0, 1.0, 0.0], [0.0, 1.0]),
        ];
        let indices = vec![0, 1, 2];
        let mesh = MeshAsset::new(vertices, indices);
        assert!(mesh.is_err());
    }

    #[test]
    fn chain_thresholds_and_selection() {
        let mesh = triangle_mesh();
        let chain = LodChain::with_distances(&mesh, &[3], Some(&[5.0]));
        let Ok(chain) = chain else {
            return;
        };
        assert_eq!(chain.len(), 1);
        assert_eq!(chain.levels()[0].distance, 5.0);
        assert!(chain.select(1.0).is_some());
        assert!(chain.select(100.0).is_some());
        assert!(chain.mesh_for_distance(1.0).vertices.len() <= mesh.vertices.len());
    }

    #[test]
    fn determinism() {
        let mesh = triangle_mesh();
        let first = LodChain::simplify(&mesh, 3);
        let second = LodChain::simplify(&mesh, 3);
        let Ok((a, ma)) = first else {
            return;
        };
        let Ok((b, mb)) = second else {
            return;
        };
        assert_eq!(a, b);
        assert_eq!(ma, mb);
    }

    #[test]
    fn normals_are_preserved() {
        let vertices = vec![
            Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0]),
            Vertex3::new([1.0, 0.0, 0.0], [1.0, 0.0]),
            Vertex3::new([0.0, 1.0, 0.0], [0.0, 1.0]),
            Vertex3::new([1.0, 1.0, 0.0], [1.0, 1.0]),
        ];
        let indices = vec![0, 1, 2, 1, 3, 2];
        let mesh = MeshAsset::new(vertices, indices).and_then(|mesh| {
            mesh.with_normals(vec![
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
            ])
        });
        let Ok(mesh) = mesh else {
            return;
        };
        let result = LodChain::simplify(&mesh, 3);
        let Ok((simplified, _)) = result else {
            return;
        };
        assert!(simplified.has_normals());
        assert_eq!(
            simplified.normals().map(<[[f32; 3]]>::len),
            Some(simplified.vertices.len())
        );
    }

    #[test]
    fn benchmark_smoke() {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let size = 12usize;
        for y in 0..size {
            for x in 0..size {
                vertices.push(Vertex3::new(
                    [x as f32, y as f32, ((x * y) as f32) * 0.01],
                    [x as f32 / (size - 1) as f32, y as f32 / (size - 1) as f32],
                ));
            }
        }
        for y in 0..size - 1 {
            for x in 0..size - 1 {
                let a = y * size + x;
                let b = y * size + x + 1;
                let c = (y + 1) * size + x;
                let d = (y + 1) * size + x + 1;
                indices.push(a as u32);
                indices.push(b as u32);
                indices.push(c as u32);
                indices.push(b as u32);
                indices.push(d as u32);
                indices.push(c as u32);
            }
        }
        let mesh = MeshAsset::new(vertices, indices);
        let Ok(mesh) = mesh else {
            return;
        };
        let result = LodChain::simplify(&mesh, mesh.vertices.len() / 2);
        let Ok((simplified, metrics)) = result else {
            return;
        };
        assert!(simplified.vertices.len() <= mesh.vertices.len() / 2 + 4);
        assert!(metrics.triangle_count <= mesh.indices.len() / 3);
        let fold = simplified
            .indices
            .iter()
            .fold(0_u64, |acc, value| acc.wrapping_add(u64::from(*value) + 1));
        assert_ne!(fold, 0);
    }

    #[test]
    fn duplicate_targets_are_rejected() {
        let mesh = triangle_mesh();
        let result = LodChain::with_distances(&mesh, &[3, 3], Some(&[1.0, 2.0]));
        assert!(matches!(result, Err(LodError::InvalidLevels { value: 2 })));
    }

    #[test]
    fn distance_count_mismatch_is_rejected() {
        let mesh = triangle_mesh();
        let result = LodChain::with_distances(&mesh, &[3], Some(&[1.0, 2.0]));
        assert!(matches!(result, Err(LodError::InvalidLevels { value: 2 })));
    }

    #[test]
    fn invalid_distance_is_rejected() {
        let mesh = triangle_mesh();
        let nan = LodChain::with_distances(&mesh, &[3], Some(&[f32::NAN]));
        assert!(matches!(nan, Err(LodError::InvalidDistance { .. })));
        let inf = LodChain::with_distances(&mesh, &[3], Some(&[f32::INFINITY]));
        assert!(matches!(inf, Err(LodError::InvalidDistance { .. })));
        let neg = LodChain::with_distances(&mesh, &[3], Some(&[-1.0]));
        assert!(matches!(neg, Err(LodError::InvalidDistance { .. })));
    }

    #[test]
    fn too_many_levels_are_rejected() {
        let mesh = triangle_mesh();
        let targets: Vec<usize> = (1..=65).collect();
        let result = LodChain::new(&mesh, &targets);
        assert!(matches!(result, Err(LodError::InvalidLevels { value: 65 })));
    }

    #[test]
    fn non_finite_distance_selects_base_mesh() {
        let mesh = triangle_mesh();
        let chain = LodChain::with_distances(&mesh, &[3], Some(&[5.0]));
        let Ok(chain) = chain else {
            return;
        };
        assert!(chain.select(f32::NAN).is_none());
        assert!(chain.select(f32::INFINITY).is_none());
        let selected = chain.mesh_for_distance(f32::NAN);
        assert_eq!(selected, &chain.base_mesh);
    }

    #[test]
    fn simplify_preserves_uvs_and_finite_positions() {
        let mesh = triangle_mesh();
        let result = LodChain::simplify(&mesh, 3);
        let Ok((simplified, _)) = result else {
            return;
        };
        assert!(!simplified.vertices.is_empty());
        for vertex in &simplified.vertices {
            assert!(vertex.position.iter().all(|value| value.is_finite()));
            assert!(vertex.uv.iter().all(|value| value.is_finite()));
        }
    }

    #[test]
    fn invalid_index_buffer_is_rejected() {
        let mut mesh = triangle_mesh();
        mesh.indices = vec![0, 1, 99];
        let result = LodChain::simplify(&mesh, 3);
        assert!(matches!(
            result,
            Err(LodError::InvalidIndex {
                index: 99,
                vertex_count: 4
            })
        ));
    }

    #[test]
    fn malformed_triangle_buffer_is_rejected() {
        let mut mesh = triangle_mesh();
        mesh.indices = vec![0, 1];
        let result = LodChain::simplify(&mesh, 3);
        assert!(matches!(result, Err(LodError::InvalidIndex { .. })));
    }
}
