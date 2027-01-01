//! CGA-assisted deformable mesh / cloth prototype (T-088 R&D spike).
//!
//! Scope:
//! - deterministic, bounded soft-body/cloth simulation (position-based / Verlet)
//! - plane cut that splits intersected triangles and duplicates seam vertices
//! - optional local CGA deform influence helpers (sphere/versor based)
//!
//! Non-goals (this spike): integration into render/physics pipelines, robust
//! manifold boolean surgery for arbitrary meshes, GPU acceleration.
//!
//! # Validation, transactionality and determinism contract (T-171)
//!
//! - Every public entry point validates finite inputs (NaN/Inf), degenerate
//!   geometry and the fixed capacity limits below; failures return a typed
//!   [`DeformError`].
//! - Mutating operations are transactional: [`DeformableMesh::step`] and
//!   [`DeformableMesh::apply_cga_sphere_deformer`] compute the full result in
//!   local buffers and commit it only after every value is validated. An
//!   error therefore never leaves a mesh half-updated.
//! - Simulation order is fixed (vertex/index order, then edge insertion
//!   order, then constraint iterations), so two identically constructed
//!   meshes stepped with the same parameters produce bit-identical positions.
//! - The module is `std`-only, uses no `unsafe`, and has no JSON layer of its
//!   own (serialization is handled elsewhere, when a caller needs it). Mesh
//!   state is self-contained (`Clone` + `PartialEq`) and its integrity is
//!   covered by state round-trip tests.

use crate::cga;
use crate::ga::Cga3d;
use std::collections::BTreeSet;
use std::fmt;

/// Maximum number of vertices in a deformable mesh.
pub const MAX_DEFORM_VERTICES: usize = 65_536;
/// Maximum number of triangles in a deformable mesh.
pub const MAX_DEFORM_TRIANGLES: usize = 131_072;
/// Maximum number of derived edges in a deformable mesh.
pub const MAX_DEFORM_EDGES: usize = 262_144;
/// Maximum supported constraint solver iterations.
pub const MAX_CONSTRAINT_ITERATIONS: u32 = 256;
/// Default constraint solver iteration count.
pub const DEFAULT_CONSTRAINT_ITERATIONS: u32 = 4;
/// Minimum distance epsilon used by plane cutting.
pub const CUT_EPSILON: f32 = 1e-5;
/// Largest accepted fixed step `dt` (seconds). The cloth solver is intended
/// for small fixed steps; an unbounded `dt` only causes integration overflow.
pub const MAX_SIMULATION_DT: f32 = 1.0;
/// Relative squared-area threshold below which a triangle with distinct
/// indices is treated as degenerate (`sin(angle)^2` of its two edge vectors).
/// The value is deliberately conservative so near-degenerate sliver triangles
/// produced by plane clipping are still accepted.
pub const DEGENERATE_TRIANGLE_REL_EPS: f64 = 1e-18;

/// Typed errors returned by deformable mesh construction, simulation, and cutting.
#[derive(Clone, Debug, PartialEq)]
pub enum DeformError {
    /// Mesh topology is invalid or empty.
    InvalidMesh(&'static str),
    /// Input contains NaN or infinity.
    NonFinite(&'static str),
    /// Triangle vertex index is out of range.
    IndexOutOfRange {
        /// Invalid vertex index.
        index: u32,
        /// Number of vertices in the mesh.
        vertex_count: usize,
    },
    /// Vertex count exceeds the fixed capacity.
    TooManyVertices {
        /// Requested vertex count.
        count: usize,
        /// Maximum supported vertex count.
        limit: usize,
    },
    /// Triangle count exceeds the fixed capacity.
    TooManyTriangles {
        /// Requested triangle count.
        count: usize,
        /// Maximum supported triangle count.
        limit: usize,
    },
    /// Derived edge count exceeds the fixed capacity.
    TooManyEdges {
        /// Requested edge count.
        count: usize,
        /// Maximum supported edge count.
        limit: usize,
    },
    /// Simulation parameter is invalid.
    InvalidParameter(&'static str),
    /// Triangle at the given index is degenerate.
    DegenerateTriangle(usize),
    /// Underlying CGA operation failed.
    Cga(cga::CgaError),
}

impl fmt::Display for DeformError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMesh(msg) => write!(f, "недопустимая деформируемая сетка: {msg}"),
            Self::NonFinite(ctx) => write!(f, "не конечное значение в деформируемой сетке ({ctx})"),
            Self::IndexOutOfRange {
                index,
                vertex_count,
            } => write!(
                f,
                "индекс вершины {index} вне диапазона (вершин: {vertex_count})"
            ),
            Self::TooManyVertices { count, limit } => {
                write!(f, "слишком много вершин деформации: {count} > {limit}")
            }
            Self::TooManyTriangles { count, limit } => {
                write!(
                    f,
                    "слишком много треугольников деформации: {count} > {limit}"
                )
            }
            Self::TooManyEdges { count, limit } => {
                write!(f, "слишком много рёбер деформации: {count} > {limit}")
            }
            Self::InvalidParameter(msg) => write!(f, "недопустимый параметр деформации: {msg}"),
            Self::DegenerateTriangle(i) => write!(f, "вырожденный треугольник в деформации: {i}"),
            Self::Cga(e) => write!(f, "ошибка CGA в деформации: {e}"),
        }
    }
}

impl std::error::Error for DeformError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Cga(e) => Some(e),
            _ => None,
        }
    }
}

impl From<cga::CgaError> for DeformError {
    fn from(value: cga::CgaError) -> Self {
        Self::Cga(value)
    }
}

fn ensure_finite3(v: [f32; 3], ctx: &'static str) -> Result<[f32; 3], DeformError> {
    if v[0].is_finite() && v[1].is_finite() && v[2].is_finite() {
        Ok(v)
    } else {
        Err(DeformError::NonFinite(ctx))
    }
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn len3(a: [f32; 3]) -> f32 {
    dot3(a, a).sqrt()
}

fn sub3_f64(a: [f32; 3], b: [f32; 3]) -> [f64; 3] {
    [
        f64::from(a[0]) - f64::from(b[0]),
        f64::from(a[1]) - f64::from(b[1]),
        f64::from(a[2]) - f64::from(b[2]),
    ]
}

fn norm3_f64(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// Converts an f64 accumulator back to a finite f32, rejecting overflow.
fn checked_f32(value: f64, context: &'static str) -> Result<f32, DeformError> {
    if value.is_finite() && value.abs() <= f64::from(f32::MAX) {
        Ok(value as f32)
    } else {
        Err(DeformError::NonFinite(context))
    }
}

/// Euclidean distance computed in f64 and checked for f32 representability.
fn distance_checked(a: [f32; 3], b: [f32; 3], context: &'static str) -> Result<f32, DeformError> {
    checked_f32(norm3_f64(sub3_f64(b, a)), context)
}

/// Relative squared area metric `|u x v|^2 / (|u|^2 |v|^2) = sin(angle)^2`.
/// Returns `None` when an edge collapses to zero length.
fn triangle_sin2(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> Option<f64> {
    let u = sub3_f64(b, a);
    let v = sub3_f64(c, a);
    let uu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    let vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if uu <= 0.0 || vv <= 0.0 {
        return None;
    }
    let cross = [
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ];
    let cross_sq = cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2];
    Some(cross_sq / (uu * vv))
}

#[derive(Clone, Copy, Debug, PartialEq)]
/// Simulation parameters for the deformable mesh solver.
pub struct DeformParams {
    /// Gravity acceleration vector in metres per second squared.
    pub gravity: [f32; 3],
    /// Velocity damping factor in `0..=1`.
    pub damping: f32,
    /// Constraint solver iterations per step.
    pub constraint_iterations: u32,
}

impl Default for DeformParams {
    fn default() -> Self {
        Self {
            gravity: [0.0, -9.81, 0.0],
            damping: 0.98,
            constraint_iterations: DEFAULT_CONSTRAINT_ITERATIONS,
        }
    }
}

impl DeformParams {
    /// Validate finite gravity, damping range, and iteration limit.
    pub fn validate(&self) -> Result<(), DeformError> {
        ensure_finite3(self.gravity, "gravity")?;
        if !self.damping.is_finite() || !(0.0..=1.0).contains(&self.damping) {
            return Err(DeformError::InvalidParameter(
                "damping должен быть finite в [0,1]",
            ));
        }
        if self.constraint_iterations > MAX_CONSTRAINT_ITERATIONS {
            return Err(DeformError::InvalidParameter(
                "constraint_iterations превышает лимит",
            ));
        }
        Ok(())
    }
}

/// Deterministic deformable triangle mesh for soft-body and cloth simulation.
#[derive(Clone, Debug, PartialEq)]
pub struct DeformableMesh {
    positions: Vec<[f32; 3]>,
    prev_positions: Vec<[f32; 3]>,
    velocities: Vec<[f32; 3]>,
    rest_positions: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
    edges: Vec<[u32; 2]>,
    rest_lengths: Vec<f32>,
    pinned: Vec<bool>,
}

impl DeformableMesh {
    /// Validate positions and triangles, build derived edges, and create the mesh.
    ///
    /// Rejects empty position/triangle lists, non-finite positions, out-of-range
    /// indices, degenerate triangles, unrepresentable edge lengths, and meshes
    /// above the fixed vertex/triangle/edge limits.
    pub fn new(positions: Vec<[f32; 3]>, triangles: Vec<[u32; 3]>) -> Result<Self, DeformError> {
        if positions.is_empty() {
            return Err(DeformError::InvalidMesh("нет вершин"));
        }
        if positions.len() > MAX_DEFORM_VERTICES {
            return Err(DeformError::TooManyVertices {
                count: positions.len(),
                limit: MAX_DEFORM_VERTICES,
            });
        }
        if triangles.len() > MAX_DEFORM_TRIANGLES {
            return Err(DeformError::TooManyTriangles {
                count: triangles.len(),
                limit: MAX_DEFORM_TRIANGLES,
            });
        }
        if triangles.is_empty() {
            return Err(DeformError::InvalidMesh("нет треугольников"));
        }
        for p in positions.iter().copied() {
            ensure_finite3(p, "position")?;
        }
        for (ti, tri) in triangles.iter().copied().enumerate() {
            for idx in tri {
                if idx as usize >= positions.len() {
                    return Err(DeformError::IndexOutOfRange {
                        index: idx,
                        vertex_count: positions.len(),
                    });
                }
            }
            if tri[0] == tri[1] || tri[1] == tri[2] || tri[0] == tri[2] {
                return Err(DeformError::DegenerateTriangle(ti));
            }
            // Distinct indices can still describe a collapsed triangle:
            // coincident positions or three collinear points.
            let degenerate = match triangle_sin2(
                positions[tri[0] as usize],
                positions[tri[1] as usize],
                positions[tri[2] as usize],
            ) {
                None => true,
                Some(sin2) => !sin2.is_finite() || sin2 <= DEGENERATE_TRIANGLE_REL_EPS,
            };
            if degenerate {
                return Err(DeformError::DegenerateTriangle(ti));
            }
        }
        // Preserve first-seen edge order (which fixes constraint iteration
        // order and therefore determinism), but use a set for membership so
        // construction stays O(E log E) instead of O(E^2).
        let mut edges: Vec<[u32; 2]> = Vec::new();
        let mut edge_seen: BTreeSet<[u32; 2]> = BTreeSet::new();
        for tri in &triangles {
            let pairs = [[tri[0], tri[1]], [tri[1], tri[2]], [tri[2], tri[0]]];
            for mut e in pairs {
                if e[0] > e[1] {
                    e.swap(0, 1);
                }
                if edge_seen.insert(e) {
                    edges.push(e);
                }
            }
        }
        if edges.len() > MAX_DEFORM_EDGES {
            return Err(DeformError::TooManyEdges {
                count: edges.len(),
                limit: MAX_DEFORM_EDGES,
            });
        }
        let mut rest_lengths = Vec::with_capacity(edges.len());
        for e in &edges {
            let a = positions[e[0] as usize];
            let b = positions[e[1] as usize];
            let length = distance_checked(a, b, "rest_length")?;
            if length <= 0.0 {
                return Err(DeformError::InvalidMesh("нулевая длина ребра"));
            }
            rest_lengths.push(length);
        }
        let n = positions.len();
        Ok(Self {
            prev_positions: positions.clone(),
            velocities: vec![[0.0; 3]; n],
            rest_positions: positions.clone(),
            positions,
            triangles,
            edges,
            rest_lengths,
            pinned: vec![false; n],
        })
    }

    /// Return current vertex positions.
    pub fn positions(&self) -> &[[f32; 3]] {
        &self.positions
    }
    /// Return triangle vertex indices.
    pub fn triangles(&self) -> &[[u32; 3]] {
        &self.triangles
    }
    /// Return unique derived edge endpoint pairs.
    pub fn edges(&self) -> &[[u32; 2]] {
        &self.edges
    }
    /// Return per-vertex pinned flags.
    pub fn pinned(&self) -> &[bool] {
        &self.pinned
    }
    /// Number of vertices.
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }
    /// Number of triangles.
    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    /// Pin or unpin a vertex by index.
    pub fn set_pinned(&mut self, index: usize, pinned: bool) -> Result<(), DeformError> {
        let slot = self
            .pinned
            .get_mut(index)
            .ok_or(DeformError::InvalidMesh("индекс закрепления вне диапазона"))?;
        *slot = pinned;
        if pinned {
            self.velocities[index] = [0.0; 3];
            self.prev_positions[index] = self.positions[index];
        }
        Ok(())
    }

    /// Pin or unpin every vertex.
    pub fn pin_all(&mut self, pinned: bool) {
        for i in 0..self.pinned.len() {
            self.pinned[i] = pinned;
            if pinned {
                self.velocities[i] = [0.0; 3];
                self.prev_positions[i] = self.positions[i];
            }
        }
    }

    /// Deterministic fixed-step Verlet + PBD simulation.
    ///
    /// # Transactionality
    ///
    /// Integration and constraint projection run into local buffers; the
    /// mesh state is committed only after every produced position is finite.
    /// An error therefore leaves `positions`, `prev_positions` and
    /// `velocities` exactly as they were before the call.
    ///
    /// The call allocates bounded scratch buffers (at most
    /// [`MAX_DEFORM_VERTICES`] entries); this is a CPU prototype, not the
    /// real-time audio callback.
    ///
    /// # Errors
    ///
    /// [`DeformError::InvalidParameter`] for an invalid `dt`/params and
    /// [`DeformError::NonFinite`] when integration or constraints overflow.
    pub fn step(&mut self, dt: f32, params: &DeformParams) -> Result<(), DeformError> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(DeformError::InvalidParameter("dt должен быть finite и > 0"));
        }
        if dt > MAX_SIMULATION_DT {
            return Err(DeformError::InvalidParameter(
                "dt превышает MAX_SIMULATION_DT",
            ));
        }
        params.validate()?;
        let dt2 = dt * dt;
        let vertex_count = self.positions.len();

        // Local next-state buffers. Nothing in `self` is mutated until the
        // whole step has succeeded.
        let mut next_positions: Vec<[f32; 3]> = Vec::with_capacity(vertex_count);
        let mut next_velocities: Vec<[f32; 3]> = Vec::with_capacity(vertex_count);

        // Integration (Verlet).
        for i in 0..vertex_count {
            if self.pinned[i] {
                next_positions.push(self.positions[i]);
                next_velocities.push([0.0; 3]);
                continue;
            }
            let pos = self.positions[i];
            let prev = self.prev_positions[i];
            let mut vel = scale3(sub3(pos, prev), params.damping);
            vel = add3(vel, scale3(params.gravity, dt2));
            let integrated = add3(pos, vel);
            ensure_finite3(integrated, "step.integration")?;
            // Preserve the original velocity convention: integrated position
            // minus the previous position (before constraint correction).
            let velocity = ensure_finite3(sub3(integrated, pos), "step.velocity")?;
            next_velocities.push(velocity);
            next_positions.push(integrated);
        }

        // Constraints (PBD distance), operating on the local buffer.
        let iters = params.constraint_iterations.max(1);
        for _ in 0..iters {
            for ei in 0..self.edges.len() {
                let e = self.edges[ei];
                let a = e[0] as usize;
                let b = e[1] as usize;
                let pa = next_positions[a];
                let pb = next_positions[b];
                let delta = sub3(pb, pa);
                let len = len3(delta);
                if !len.is_finite() {
                    return Err(DeformError::NonFinite("constraint.length"));
                }
                if len <= 1e-8 {
                    continue;
                }
                let rest = self.rest_lengths[ei];
                let diff = (len - rest) / len;
                let corr = scale3(delta, 0.5 * diff);
                let pa_pinned = self.pinned[a];
                let pb_pinned = self.pinned[b];
                if !pa_pinned && !pb_pinned {
                    next_positions[a] = add3(pa, corr);
                    next_positions[b] = sub3(pb, corr);
                } else if !pa_pinned && pb_pinned {
                    next_positions[a] = add3(pa, scale3(corr, 2.0));
                } else if pa_pinned && !pb_pinned {
                    next_positions[b] = sub3(pb, scale3(corr, 2.0));
                }
            }
        }

        // Validate the complete candidate state before committing.
        for p in &next_positions {
            ensure_finite3(*p, "step.position")?;
        }

        // Commit atomically: old positions become the new previous frame.
        let old_positions = std::mem::replace(&mut self.positions, next_positions);
        self.prev_positions = old_positions;
        self.velocities = next_velocities;
        Ok(())
    }

    /// Apply a local CGA sphere influence: moves vertices inside sphere toward
    /// `transform` (versor) with linear falloff by distance to center.
    ///
    /// # Transactionality
    ///
    /// All transformed positions are computed into a local update list and
    /// committed only after every affected vertex succeeds. If the sphere,
    /// versor or any transform fails, the mesh is left completely unchanged.
    /// Committed vertices keep `prev_positions == positions` and have their
    /// stored velocity cleared.
    ///
    /// The update list allocates at most one entry per vertex; distances are
    /// accumulated in `f64` so far-away huge coordinates are cleanly skipped.
    pub fn apply_cga_sphere_deformer(
        &mut self,
        sphere: &Cga3d,
        versor: &Cga3d,
        strength: f32,
    ) -> Result<usize, DeformError> {
        if !strength.is_finite() || !(0.0..=1.0).contains(&strength) {
            return Err(DeformError::InvalidParameter(
                "strength должен быть finite в [0,1]",
            ));
        }
        let info = cga::extract_sphere(sphere)?;
        // Reject a non-finite versor before touching any vertex. A finite but
        // degenerate versor still fails per-point below, before commit.
        for coefficient in versor.coefficients() {
            if !coefficient.is_finite() {
                return Err(DeformError::NonFinite("deformer.versor"));
            }
        }
        // (vertex index, validated new position); committed only on full success.
        let mut updates: Vec<(usize, [f32; 3])> = Vec::new();
        let radius = f64::from(info.radius);
        for i in 0..self.positions.len() {
            if self.pinned[i] {
                continue;
            }
            let p = self.positions[i];
            // Distance is accumulated in f64 so huge-but-finite meshes outside
            // a small influence sphere can never overflow the radius test.
            let d = norm3_f64(sub3_f64(p, info.center));
            if !d.is_finite() {
                return Err(DeformError::NonFinite("deformer.distance"));
            }
            if d > radius {
                continue;
            }
            let w = if radius <= 1e-6 {
                1.0
            } else {
                (1.0 - d / radius) as f32
            };
            let t = (strength * w).clamp(0.0, 1.0);
            if t <= 0.0 {
                continue;
            }
            let cp = cga::point(p[0], p[1], p[2])?;
            let tp = cga::transform_point(versor, &cp)?;
            let np = cga::extract_point(&tp)?;
            let mixed = add3(scale3(p, 1.0 - t), scale3(np, t));
            let mixed = ensure_finite3(mixed, "deformer.position")?;
            updates.push((i, mixed));
        }
        let affected = updates.len();
        for (i, position) in updates {
            self.positions[i] = position;
            self.prev_positions[i] = position;
            self.velocities[i] = [0.0; 3];
        }
        Ok(affected)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    Neg,
    On,
    Pos,
}

/// Signed plane distance `normal . p - d` accumulated in `f64` so large but
/// finite coordinates cannot overflow to infinity or NaN.
fn signed_distance_f64(p: [f32; 3], normal: [f32; 3], d: f32) -> f64 {
    f64::from(normal[0]) * f64::from(p[0])
        + f64::from(normal[1]) * f64::from(p[1])
        + f64::from(normal[2]) * f64::from(p[2])
        - f64::from(d)
}

fn classify_point(p: [f32; 3], normal: [f32; 3], d: f32) -> Side {
    let s = signed_distance_f64(p, normal, d);
    let eps = f64::from(CUT_EPSILON);
    if s < -eps {
        Side::Neg
    } else if s > eps {
        Side::Pos
    } else {
        Side::On
    }
}

fn intersect_edge(
    a: [f32; 3],
    b: [f32; 3],
    normal: [f32; 3],
    d: f32,
) -> Result<[f32; 3], DeformError> {
    let da = signed_distance_f64(a, normal, d);
    let db = signed_distance_f64(b, normal, d);
    let denom = da - db;
    let t = if denom.abs() <= 1e-8 {
        0.5
    } else {
        (da / denom).clamp(0.0, 1.0)
    };
    let mut out = [0.0f32; 3];
    for axis in 0..3 {
        let ai = f64::from(a[axis]);
        let bi = f64::from(b[axis]);
        out[axis] = checked_f32(ai + (bi - ai) * t, "cut.intersection")?;
    }
    Ok(out)
}

#[derive(Clone, Debug, PartialEq)]
/// Result of cutting the mesh with a plane.
pub struct CutResult {
    /// The cut mesh with split triangles and seam vertices.
    pub mesh: DeformableMesh,
    /// Number of vertices inserted by the cut.
    pub cut_vertex_count: usize,
}

fn push_cut_vertex(out_positions: &mut Vec<[f32; 3]>, p: [f32; 3]) -> Result<u32, DeformError> {
    let p = ensure_finite3(p, "cut.vertex")?;
    if out_positions.len() >= MAX_DEFORM_VERTICES {
        return Err(DeformError::TooManyVertices {
            count: out_positions.len() + 1,
            limit: MAX_DEFORM_VERTICES,
        });
    }
    let idx = out_positions.len() as u32;
    out_positions.push(p);
    Ok(idx)
}

fn push_cut_tri(
    tris: &mut Vec<[u32; 3]>,
    positions: &[[f32; 3]],
    a: u32,
    b: u32,
    c: u32,
) -> Result<(), DeformError> {
    if a == b || b == c || a == c {
        return Ok(());
    }
    let pa = positions[a as usize];
    let pb = positions[b as usize];
    let pc = positions[c as usize];
    let ab = sub3_f64(pb, pa);
    let ac = sub3_f64(pc, pa);
    let cr = [
        ab[1] * ac[2] - ab[2] * ac[1],
        ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0],
    ];
    let area = norm3_f64(cr);
    if !area.is_finite() {
        return Err(DeformError::NonFinite("cut.triangle_area"));
    }
    if area <= 1e-7 {
        return Ok(());
    }
    if tris.len() >= MAX_DEFORM_TRIANGLES {
        return Err(DeformError::TooManyTriangles {
            count: tris.len() + 1,
            limit: MAX_DEFORM_TRIANGLES,
        });
    }
    tris.push([a, b, c]);
    Ok(())
}

fn emit_cut_poly(
    out_positions: &mut Vec<[f32; 3]>,
    out_tris: &mut Vec<[u32; 3]>,
    poly: &[[f32; 3]],
) -> Result<(), DeformError> {
    if poly.len() < 3 {
        return Ok(());
    }
    let base = push_cut_vertex(out_positions, poly[0])?;
    let mut prev = push_cut_vertex(out_positions, poly[1])?;
    let mut k = 2usize;
    while k < poly.len() {
        let cur = push_cut_vertex(out_positions, poly[k])?;
        push_cut_tri(out_tris, out_positions.as_slice(), base, prev, cur)?;
        prev = cur;
        k += 1;
    }
    Ok(())
}

fn clip_polygon_side(
    pts: &[[f32; 3]; 3],
    sides: [Side; 3],
    side_target: Side,
    n: [f32; 3],
    d: f32,
) -> Result<Vec<[f32; 3]>, DeformError> {
    let mut out: Vec<[f32; 3]> = Vec::new();
    for i in 0..3 {
        let j = (i + 1) % 3;
        let a = pts[i];
        let b = pts[j];
        let sa = sides[i];
        let sb = sides[j];
        let a_in = sa == side_target || sa == Side::On;
        let crosses = (sa == Side::Neg && sb == Side::Pos) || (sa == Side::Pos && sb == Side::Neg);
        if a_in {
            out.push(a);
        }
        if crosses {
            out.push(intersect_edge(a, b, n, d)?);
        }
    }
    let mut dedup: Vec<[f32; 3]> = Vec::new();
    for p in out {
        let far_enough = match dedup.last() {
            None => true,
            Some(q) => norm3_f64(sub3_f64(*q, p)) > 1e-6,
        };
        if far_enough {
            dedup.push(p);
        }
    }
    if dedup.len() > 1 {
        let first = dedup[0];
        let last = dedup[dedup.len() - 1];
        if norm3_f64(sub3_f64(first, last)) <= 1e-6 {
            dedup.pop();
        }
    }
    Ok(dedup)
}

/// Cut mesh by plane `n.x = d`.
///
/// Triangles intersecting the plane are split; intersection vertices are
/// duplicated per-triangle-side (no shared seam vertex) so the mesh becomes
/// disconnected across the cut and halves can move apart in simulation.
/// Degenerate/zero-area results are skipped. Deterministic order.
pub fn cut_mesh_by_plane(
    mesh: &DeformableMesh,
    normal: [f32; 3],
    d: f32,
) -> Result<CutResult, DeformError> {
    ensure_finite3(normal, "plane.normal")?;
    if !d.is_finite() {
        return Err(DeformError::NonFinite("plane.d"));
    }
    // Normalize in f64: huge finite normals stay valid and a huge offset with
    // a tiny normal still fails the representability check on `d`.
    let n64 = [
        f64::from(normal[0]),
        f64::from(normal[1]),
        f64::from(normal[2]),
    ];
    let nlen = norm3_f64(n64);
    if !nlen.is_finite() || nlen <= 1e-6 {
        return Err(DeformError::InvalidParameter(
            "нормаль плоскости разреза вырождена",
        ));
    }
    let inv = 1.0 / nlen;
    let n = [
        checked_f32(n64[0] * inv, "plane.normal_normalized")?,
        checked_f32(n64[1] * inv, "plane.normal_normalized")?,
        checked_f32(n64[2] * inv, "plane.normal_normalized")?,
    ];
    let d = checked_f32(f64::from(d) * inv, "plane.d_normalized")?;

    let mut out_positions: Vec<[f32; 3]> = Vec::new();
    let mut out_tris: Vec<[u32; 3]> = Vec::new();
    let mut cut_vertex_count = 0usize;

    for tri in &mesh.triangles {
        let pts = [
            mesh.positions[tri[0] as usize],
            mesh.positions[tri[1] as usize],
            mesh.positions[tri[2] as usize],
        ];
        let sides = [
            classify_point(pts[0], n, d),
            classify_point(pts[1], n, d),
            classify_point(pts[2], n, d),
        ];
        let neg = clip_polygon_side(&pts, sides, Side::Neg, n, d)?;
        let pos = clip_polygon_side(&pts, sides, Side::Pos, n, d)?;

        let was_split = neg.len() >= 3
            && pos.len() >= 3
            && (sides.contains(&Side::Neg) && sides.contains(&Side::Pos));
        if was_split {
            for p in &neg {
                if matches!(classify_point(*p, n, d), Side::On) {
                    cut_vertex_count += 1;
                }
            }
            for p in &pos {
                if matches!(classify_point(*p, n, d), Side::On) {
                    cut_vertex_count += 1;
                }
            }
        }
        emit_cut_poly(&mut out_positions, &mut out_tris, &neg)?;
        emit_cut_poly(&mut out_positions, &mut out_tris, &pos)?;
    }

    if out_positions.is_empty() || out_tris.is_empty() {
        return Err(DeformError::InvalidMesh("разрез не дал валидной сетки"));
    }
    let mesh_out = DeformableMesh::new(out_positions, out_tris)?;
    Ok(CutResult {
        mesh: mesh_out,
        cut_vertex_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plane_grid(nx: usize, ny: usize) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let mut pos = Vec::new();
        for y in 0..ny {
            for x in 0..nx {
                pos.push([x as f32, y as f32, 0.0]);
            }
        }
        let mut tris = Vec::new();
        for y in 0..(ny - 1) {
            for x in 0..(nx - 1) {
                let i0 = (y * nx + x) as u32;
                let i1 = (y * nx + x + 1) as u32;
                let i2 = ((y + 1) * nx + x) as u32;
                let i3 = ((y + 1) * nx + x + 1) as u32;
                tris.push([i0, i1, i2]);
                tris.push([i1, i3, i2]);
            }
        }
        (pos, tris)
    }

    #[test]
    fn step_is_deterministic_and_stable() {
        let (pos, tris) = plane_grid(4, 4);
        let mut a = DeformableMesh::new(pos.clone(), tris.clone()).expect("mesh");
        let mut b = DeformableMesh::new(pos, tris).expect("mesh");
        a.set_pinned(0, true).unwrap();
        a.set_pinned(3, true).unwrap();
        b.set_pinned(0, true).unwrap();
        b.set_pinned(3, true).unwrap();
        let params = DeformParams {
            gravity: [0.0, -1.0, 0.0],
            damping: 0.99,
            constraint_iterations: 4,
        };
        for _ in 0..1000 {
            a.step(1.0 / 60.0, &params).unwrap();
            b.step(1.0 / 60.0, &params).unwrap();
        }
        assert_eq!(a.positions(), b.positions());
        assert!(a
            .positions()
            .iter()
            .all(|p| p.iter().all(|v| v.is_finite())));
    }

    #[test]
    fn gravity_and_pins() {
        let (pos, tris) = plane_grid(3, 3);
        let mut m = DeformableMesh::new(pos, tris).expect("mesh");
        m.set_pinned(0, true).unwrap();
        let params = DeformParams {
            gravity: [0.0, -9.8, 0.0],
            damping: 0.99,
            constraint_iterations: 4,
        };
        for _ in 0..120 {
            m.step(1.0 / 60.0, &params).unwrap();
        }
        assert_eq!(m.positions()[0][1], 0.0);
        let avg_y: f32 =
            m.positions().iter().map(|p| p[1]).sum::<f32>() / m.positions().len() as f32;
        assert!(avg_y < 0.0);
    }

    #[test]
    fn invalid_inputs() {
        assert!(DeformableMesh::new(vec![], vec![]).is_err());
        let (pos, tris) = plane_grid(2, 2);
        let mut m = DeformableMesh::new(pos, tris).expect("mesh");
        let bad = DeformParams {
            damping: 2.0,
            ..DeformParams::default()
        };
        assert!(m.step(1.0 / 60.0, &bad).is_err());
        assert!(m.step(f32::NAN, &DeformParams::default()).is_err());
    }

    #[test]
    fn cut_plane_splits_grid() {
        let (pos, tris) = plane_grid(4, 4);
        let m = DeformableMesh::new(pos, tris).expect("mesh");
        let res = cut_mesh_by_plane(&m, [1.0, 0.0, 0.0], 1.5).expect("cut");
        assert!(res.mesh.triangle_count() >= m.triangle_count());
        assert!(res.mesh.vertex_count() > m.vertex_count());
        assert!(res
            .mesh
            .positions()
            .iter()
            .all(|p| p.iter().all(|v| v.is_finite())));
    }

    #[test]
    fn cga_sphere_deformer_affects_vertices() {
        let (pos, tris) = plane_grid(3, 3);
        let mut m = DeformableMesh::new(pos, tris).expect("mesh");
        let sphere = cga::sphere([1.0, 1.0, 0.0], 2.0).expect("sphere");
        let versor = cga::translator(0.0, 0.0, 1.0).expect("translator");
        let affected = m
            .apply_cga_sphere_deformer(&sphere, &versor, 1.0)
            .expect("deform");
        assert!(affected > 0);
        assert!(m.positions().iter().any(|p| p[2] > 0.1));
    }

    // ------------------------------------------------------------------
    // T-171: construction validation, limits and edge deduplication
    // ------------------------------------------------------------------

    #[test]
    fn t171_new_rejects_degenerate_triangles_and_bad_indices() {
        // Three distinct but collinear vertices.
        let collinear = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        assert!(matches!(
            DeformableMesh::new(collinear, vec![[0, 1, 2]]),
            Err(DeformError::DegenerateTriangle(0))
        ));

        // Distinct indices, coincident positions -> collapsed edge.
        let coincident = vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        assert!(matches!(
            DeformableMesh::new(coincident, vec![[0, 1, 2]]),
            Err(DeformError::DegenerateTriangle(0))
        ));

        // Repeated indices.
        let repeated = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        assert!(matches!(
            DeformableMesh::new(repeated.clone(), vec![[0, 0, 1]]),
            Err(DeformError::DegenerateTriangle(0))
        ));

        // Index out of range.
        assert!(matches!(
            DeformableMesh::new(repeated.clone(), vec![[0, 1, 9]]),
            Err(DeformError::IndexOutOfRange { index: 9, .. })
        ));

        // NaN position.
        let nan_pos = vec![[f32::NAN, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        assert!(matches!(
            DeformableMesh::new(nan_pos, vec![[0, 1, 2]]),
            Err(DeformError::NonFinite("position"))
        ));

        // A healthy triangle is accepted.
        let healthy = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        assert!(DeformableMesh::new(healthy, vec![[0, 1, 2]]).is_ok());
    }

    #[test]
    fn t171_new_enforces_vertex_and_triangle_limits() {
        let too_many_vertices = vec![[0.0f32, 0.0, 0.0]; MAX_DEFORM_VERTICES + 1];
        assert!(matches!(
            DeformableMesh::new(too_many_vertices, Vec::new()),
            Err(DeformError::TooManyVertices {
                limit: MAX_DEFORM_VERTICES,
                ..
            })
        ));

        let three = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let too_many_tris = vec![[0u32, 1, 2]; MAX_DEFORM_TRIANGLES + 1];
        assert!(matches!(
            DeformableMesh::new(three, too_many_tris),
            Err(DeformError::TooManyTriangles {
                limit: MAX_DEFORM_TRIANGLES,
                ..
            })
        ));
    }

    #[test]
    fn t171_edges_are_deduplicated_in_first_seen_order() {
        // Quad with a shared diagonal-free edge layout: two triangles.
        let positions = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let triangles = vec![[0, 1, 2], [0, 2, 3]];
        let mesh = DeformableMesh::new(positions, triangles).expect("quad mesh");
        // 3 + 3 edges minus the shared [0,2] diagonal = 5 unique edges.
        assert_eq!(mesh.edges().len(), 5);
        assert_eq!(mesh.edges(), &[[0, 1], [1, 2], [0, 2], [2, 3], [0, 3]]);
        let expected_lengths = [1.0f32, 1.0, core::f32::consts::SQRT_2, 1.0, 1.0];
        assert_eq!(mesh.rest_lengths.len(), 5);
        for (actual, expected) in mesh.rest_lengths.iter().zip(expected_lengths) {
            assert!((actual - expected).abs() < 1e-5, "{actual} vs {expected}");
        }
    }

    #[test]
    fn t171_params_validate_boundaries() {
        assert!(DeformParams::default().validate().is_ok());
        let edge_damping_zero = DeformParams {
            damping: 0.0,
            ..DeformParams::default()
        };
        let edge_damping_one = DeformParams {
            damping: 1.0,
            ..DeformParams::default()
        };
        assert!(edge_damping_zero.validate().is_ok());
        assert!(edge_damping_one.validate().is_ok());
        for bad in [-0.1f32, 1.1, f32::NAN, f32::INFINITY] {
            let params = DeformParams {
                damping: bad,
                ..DeformParams::default()
            };
            assert!(params.validate().is_err(), "damping {bad} must be rejected");
        }
        let max_iters = DeformParams {
            constraint_iterations: MAX_CONSTRAINT_ITERATIONS,
            ..DeformParams::default()
        };
        assert!(max_iters.validate().is_ok());
        let too_many_iters = DeformParams {
            constraint_iterations: MAX_CONSTRAINT_ITERATIONS + 1,
            ..DeformParams::default()
        };
        assert!(too_many_iters.validate().is_err());
        let bad_gravity = DeformParams {
            gravity: [f32::NAN, 0.0, 0.0],
            ..DeformParams::default()
        };
        assert!(bad_gravity.validate().is_err());
    }

    // ------------------------------------------------------------------
    // T-171: step validation and transactionality
    // ------------------------------------------------------------------

    #[test]
    fn t171_step_rejects_invalid_dt_and_params_without_mutation() {
        let (pos, tris) = plane_grid(2, 2);
        let mut mesh = DeformableMesh::new(pos, tris).expect("mesh");
        let snapshot = mesh.positions().to_vec();

        for bad_dt in [
            0.0f32,
            -0.5,
            f32::NAN,
            f32::INFINITY,
            MAX_SIMULATION_DT + 0.5,
        ] {
            assert!(
                mesh.step(bad_dt, &DeformParams::default()).is_err(),
                "dt {bad_dt} must be rejected"
            );
            assert_eq!(mesh.positions(), snapshot.as_slice());
        }

        let bad_params = DeformParams {
            damping: 5.0,
            ..DeformParams::default()
        };
        assert!(mesh.step(1.0 / 60.0, &bad_params).is_err());
        assert_eq!(mesh.positions(), snapshot.as_slice());
    }

    #[test]
    fn t171_step_overflow_is_transactional() {
        // Huge but finite coordinates + huge gravity make the integrated
        // position overflow to +inf in a single step.
        let positions = vec![[3.0e38, 0.0, 0.0], [3.0e38, 1.0, 0.0], [3.0e38, 0.0, 1.0]];
        let mut mesh = DeformableMesh::new(positions.clone(), vec![[0, 1, 2]]).expect("huge mesh");
        let prev_snapshot = mesh.prev_positions.clone();
        let velocity_snapshot = mesh.velocities.clone();

        let params = DeformParams {
            gravity: [3.0e38, 0.0, 0.0],
            damping: 0.0,
            constraint_iterations: 1,
        };
        let result = mesh.step(1.0, &params);
        assert!(
            matches!(result, Err(DeformError::NonFinite("step.integration"))),
            "expected integration overflow, got {result:?}"
        );

        // No partial mutation may survive the failed step.
        assert_eq!(mesh.positions(), positions.as_slice());
        assert_eq!(mesh.prev_positions, prev_snapshot);
        assert_eq!(mesh.velocities, velocity_snapshot);
    }

    #[test]
    fn t171_step_zero_iterations_clamped_and_max_dt_accepted() {
        let (pos, tris) = plane_grid(2, 2);
        let mut mesh = DeformableMesh::new(pos, tris).expect("mesh");
        let params = DeformParams {
            gravity: [0.0, 0.0, 0.0],
            damping: 0.5,
            constraint_iterations: 0,
        };
        // Zero iterations are clamped to one; dt at the documented cap is valid.
        mesh.step(MAX_SIMULATION_DT, &params).expect("clamped step");
        assert!(mesh
            .positions()
            .iter()
            .all(|p| p.iter().all(|v| v.is_finite())));
    }

    // ------------------------------------------------------------------
    // T-171: CGA deformer validation and transactionality
    // ------------------------------------------------------------------

    #[test]
    fn t171_deformer_rejects_bad_strength_versor_and_sphere_without_mutation() {
        let (pos, tris) = plane_grid(3, 3);
        let mut mesh = DeformableMesh::new(pos, tris).expect("mesh");
        let snapshot = mesh.positions().to_vec();
        let sphere = cga::sphere([1.0, 1.0, 0.0], 10.0).expect("sphere");
        let translator = cga::translator(0.0, 0.0, 1.0).expect("translator");

        for bad_strength in [f32::NAN, -0.1f32, 1.1] {
            assert!(mesh
                .apply_cga_sphere_deformer(&sphere, &translator, bad_strength)
                .is_err());
            assert_eq!(mesh.positions(), snapshot.as_slice());
        }

        // Degenerate (zero) versor fails per-point before the deferred commit.
        let zero_versor = Cga3d::zero();
        let result = mesh.apply_cga_sphere_deformer(&sphere, &zero_versor, 1.0);
        assert!(result.is_err(), "zero versor must fail, got {result:?}");
        assert_eq!(mesh.positions(), snapshot.as_slice());

        // Degenerate sphere multivector fails extraction.
        let zero_sphere = Cga3d::zero();
        assert!(mesh
            .apply_cga_sphere_deformer(&zero_sphere, &translator, 1.0)
            .is_err());
        assert_eq!(mesh.positions(), snapshot.as_slice());

        // A sphere containing no vertices never invokes the versor, so even a
        // degenerate versor yields a clean zero result.
        let far_sphere = cga::sphere([1000.0, 1000.0, 0.0], 0.5).expect("far sphere");
        let affected = mesh
            .apply_cga_sphere_deformer(&far_sphere, &zero_versor, 1.0)
            .expect("no vertices inside");
        assert_eq!(affected, 0);
        assert_eq!(mesh.positions(), snapshot.as_slice());
    }

    #[test]
    fn t171_deformer_zero_and_partial_strength() {
        let (pos, tris) = plane_grid(3, 3);

        let mut untouched = DeformableMesh::new(pos.clone(), tris.clone()).expect("mesh");
        let sphere = cga::sphere([1.0, 1.0, 0.0], 3.0).expect("sphere");
        let versor = cga::translator(0.0, 0.0, 2.0).expect("versor");
        let affected_zero = untouched
            .apply_cga_sphere_deformer(&sphere, &versor, 0.0)
            .expect("zero strength");
        assert_eq!(affected_zero, 0);
        assert!(untouched.positions().iter().all(|p| p[2].abs() < 1e-6));

        let mut half = DeformableMesh::new(pos, tris).expect("mesh");
        let affected_half = half
            .apply_cga_sphere_deformer(&sphere, &versor, 0.5)
            .expect("half strength");
        assert!(affected_half > 0);
        assert!(half
            .positions()
            .iter()
            .all(|p| p.iter().all(|v| v.is_finite())));
        // Half strength toward a +2 translation cannot move a vertex by the
        // full 2 units; at least one vertex moves along +Z.
        assert!(half.positions().iter().any(|p| p[2] > 0.05));
        assert!(half.positions().iter().all(|p| p[2] <= 1.0 + 1e-4));
    }

    // ------------------------------------------------------------------
    // T-171: cut boundaries, determinism and post-cut simulation
    // ------------------------------------------------------------------

    #[test]
    fn t171_cut_far_plane_keeps_all_triangles() {
        let (pos, tris) = plane_grid(4, 4);
        let mesh = DeformableMesh::new(pos, tris).expect("mesh");
        let result = cut_mesh_by_plane(&mesh, [0.0, 0.0, 1.0], 100.0).expect("far cut");
        assert_eq!(result.mesh.triangle_count(), mesh.triangle_count());
        assert!(result
            .mesh
            .positions()
            .iter()
            .all(|p| p.iter().all(|v| v.is_finite())));
    }

    #[test]
    fn t171_cut_through_grid_line_is_valid_and_deterministic() {
        let (pos, tris) = plane_grid(4, 4);
        let mesh = DeformableMesh::new(pos, tris).expect("mesh");

        // Plane x = 1 passes exactly through a grid column.
        let first = cut_mesh_by_plane(&mesh, [1.0, 0.0, 0.0], 1.0).expect("cut on line");
        assert!(first.mesh.triangle_count() >= mesh.triangle_count());
        assert!(first
            .mesh
            .positions()
            .iter()
            .all(|p| p.iter().all(|v| v.is_finite())));

        // Repeated cuts are deterministic.
        let second = cut_mesh_by_plane(&mesh, [1.0, 0.0, 0.0], 1.0).expect("cut again");
        assert_eq!(first.mesh.positions(), second.mesh.positions());
        assert_eq!(first.mesh.triangles(), second.mesh.triangles());
        assert_eq!(first.cut_vertex_count, second.cut_vertex_count);

        // Invalid planes.
        assert!(cut_mesh_by_plane(&mesh, [0.0, 0.0, 0.0], 1.0).is_err());
        assert!(cut_mesh_by_plane(&mesh, [f32::NAN, 0.0, 0.0], 1.0).is_err());
        assert!(cut_mesh_by_plane(&mesh, [1.0, 0.0, 0.0], f32::NAN).is_err());
        // Tiny-but-above-threshold normal and huge offset overflow normalization.
        assert!(cut_mesh_by_plane(&mesh, [2.0e-6, 0.0, 0.0], f32::MAX).is_err());
    }

    #[test]
    fn t171_cut_mesh_survives_simulation_steps() {
        let (pos, tris) = plane_grid(6, 6);
        let mesh = DeformableMesh::new(pos, tris).expect("mesh");
        let cut = cut_mesh_by_plane(&mesh, [1.0, 0.0, 0.0], 2.5).expect("cut");
        let mut simulated = cut.mesh;
        let params = DeformParams::default();
        for _ in 0..30 {
            simulated.step(1.0 / 60.0, &params).expect("post-cut step");
        }
        assert!(simulated
            .positions()
            .iter()
            .all(|p| p.iter().all(|v| v.is_finite())));
    }

    // ------------------------------------------------------------------
    // T-171: deterministic benchmark smoke (fixed workload, no thresholds)
    // ------------------------------------------------------------------

    #[test]
    fn raised_limits_accept_reasonable_deform_config() {
        let (pos, tris) = plane_grid(16, 16);
        let mut a = DeformableMesh::new(pos.clone(), tris.clone()).expect("mesh a");
        let mut b = DeformableMesh::new(pos, tris).expect("mesh b");
        let params = DeformParams {
            constraint_iterations: 128,
            ..DeformParams::default()
        };
        assert!(params.validate().is_ok());
        for _ in 0..10 {
            a.step(1.0 / 120.0, &params).expect("step a");
            b.step(1.0 / 120.0, &params).expect("step b");
        }
        assert_eq!(a.positions(), b.positions());
        assert!(a
            .positions()
            .iter()
            .all(|p| p.iter().all(|v| v.is_finite())));
    }

    #[test]
    fn t171_benchmark_smoke_fixed_workload_is_deterministic() {
        // Fixed workload only: no wall-clock assertions, so the test is stable
        // on coarse clocks and loaded CI machines.
        let (pos, tris) = plane_grid(32, 32);
        let mut a = DeformableMesh::new(pos.clone(), tris.clone()).expect("mesh a");
        let mut b = DeformableMesh::new(pos, tris).expect("mesh b");
        let params = DeformParams::default();
        for _ in 0..60 {
            a.step(1.0 / 60.0, &params).expect("step a");
            b.step(1.0 / 60.0, &params).expect("step b");
        }
        assert_eq!(a.positions(), b.positions());
        assert!(a
            .positions()
            .iter()
            .all(|p| p.iter().all(|v| v.is_finite())));

        // Cut workload on a fresh dense grid is repeatable bit-for-bit.
        let (cut_pos, cut_tris) = plane_grid(32, 32);
        let cut_mesh = DeformableMesh::new(cut_pos, cut_tris).expect("cut mesh");
        let cut_a = cut_mesh_by_plane(&cut_mesh, [1.0, 0.0, 0.0], 15.5).expect("dense cut a");
        let cut_b = cut_mesh_by_plane(&cut_mesh, [1.0, 0.0, 0.0], 15.5).expect("dense cut b");
        assert_eq!(cut_a, cut_b);
        assert!(cut_a.mesh.triangle_count() > cut_mesh.triangle_count());
        assert!(cut_a
            .mesh
            .positions()
            .iter()
            .all(|p| p.iter().all(|v| v.is_finite())));

        // Deformer workload is deterministic and finite.
        let (def_pos, def_tris) = plane_grid(32, 32);
        let mut deformed_a = DeformableMesh::new(def_pos.clone(), def_tris.clone()).expect("def a");
        let mut deformed_b = DeformableMesh::new(def_pos, def_tris).expect("def b");
        let sphere = cga::sphere([15.0, 15.0, 0.0], 9.0).expect("sphere");
        let versor = cga::translator(0.0, 0.0, 2.0).expect("versor");
        let affected_a = deformed_a
            .apply_cga_sphere_deformer(&sphere, &versor, 0.8)
            .expect("deform a");
        let affected_b = deformed_b
            .apply_cga_sphere_deformer(&sphere, &versor, 0.8)
            .expect("deform b");
        assert!(affected_a > 0);
        assert_eq!(affected_a, affected_b);
        assert_eq!(deformed_a.positions(), deformed_b.positions());
        assert!(deformed_a
            .positions()
            .iter()
            .all(|p| p.iter().all(|v| v.is_finite())));
    }

    // ------------------------------------------------------------------
    // T-171: error contract, extra boundaries and state round-trip
    // ------------------------------------------------------------------

    #[test]
    fn t171_error_display_and_source_contract() {
        let errors = [
            DeformError::InvalidMesh("x"),
            DeformError::NonFinite("x"),
            DeformError::IndexOutOfRange {
                index: 1,
                vertex_count: 0,
            },
            DeformError::TooManyVertices { count: 2, limit: 1 },
            DeformError::TooManyTriangles { count: 2, limit: 1 },
            DeformError::TooManyEdges { count: 2, limit: 1 },
            DeformError::InvalidParameter("x"),
            DeformError::DegenerateTriangle(0),
        ];
        for error in &errors {
            assert!(!error.to_string().is_empty());
            assert!(std::error::Error::source(error).is_none());
        }
        let wrapped = DeformError::Cga(cga::CgaError::DegeneratePoint);
        assert!(wrapped.to_string().contains("CGA"));
        assert!(std::error::Error::source(&wrapped).is_some());
    }

    #[test]
    fn t171_new_rejects_empty_topology_and_unrepresentable_edges() {
        let healthy = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        assert!(matches!(
            DeformableMesh::new(healthy.clone(), Vec::new()),
            Err(DeformError::InvalidMesh(_))
        ));

        let inf_pos = vec![[f32::INFINITY, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        assert!(matches!(
            DeformableMesh::new(inf_pos, vec![[0, 1, 2]]),
            Err(DeformError::NonFinite("position"))
        ));

        // Edges of 6e38 cannot be represented as a finite f32 rest length.
        let huge = vec![
            [-3.0e38, -3.0e38, 0.0],
            [3.0e38, -3.0e38, 0.0],
            [0.0, 3.0e38, 0.0],
        ];
        let result = DeformableMesh::new(huge, vec![[0, 1, 2]]);
        assert!(
            matches!(result, Err(DeformError::NonFinite("rest_length"))),
            "expected rest length overflow, got {result:?}"
        );
    }

    #[test]
    fn t171_pin_api_validates_index_and_resets_state() {
        let (pos, tris) = plane_grid(3, 3);
        let mut mesh = DeformableMesh::new(pos, tris).expect("mesh");
        assert!(matches!(
            mesh.set_pinned(99, true),
            Err(DeformError::InvalidMesh(_))
        ));

        let params = DeformParams {
            gravity: [0.0, -9.8, 0.0],
            damping: 1.0,
            constraint_iterations: 2,
        };
        mesh.step(1.0 / 60.0, &params).expect("step");
        let pinned_position = mesh.positions()[4];
        mesh.set_pinned(4, true).expect("pin");
        assert!(mesh.pinned()[4]);
        assert_eq!(mesh.prev_positions[4], pinned_position);
        assert_eq!(mesh.velocities[4], [0.0; 3]);
        mesh.step(1.0 / 60.0, &params).expect("pinned step");
        assert_eq!(mesh.positions()[4], pinned_position);

        mesh.pin_all(true);
        assert!(mesh.pinned().iter().all(|&flag| flag));
        let frozen = mesh.positions().to_vec();
        mesh.step(1.0 / 60.0, &params).expect("all pinned step");
        assert_eq!(mesh.positions(), frozen.as_slice());

        mesh.pin_all(false);
        assert!(mesh.pinned().iter().all(|&flag| !flag));
        assert_eq!(mesh.positions(), frozen.as_slice());
    }

    #[test]
    fn t171_state_clone_round_trip_and_deformer_determinism() {
        let (pos, tris) = plane_grid(4, 4);
        let baseline = DeformableMesh::new(pos, tris).expect("mesh");
        let clone = baseline.clone();
        assert_eq!(baseline, clone);

        let mut a = baseline;
        let mut b = a.clone();
        let sphere = cga::sphere([1.5, 1.5, 0.0], 2.5).expect("sphere");
        let versor = cga::translator(0.0, 0.0, 1.5).expect("versor");
        let affected_a = a
            .apply_cga_sphere_deformer(&sphere, &versor, 0.75)
            .expect("deform a");
        let affected_b = b
            .apply_cga_sphere_deformer(&sphere, &versor, 0.75)
            .expect("deform b");
        assert_eq!(affected_a, affected_b);
        assert!(affected_a > 0);
        assert_eq!(a, b);

        // A diverging clone must not alias or mutate its source.
        let before = a.clone();
        let mut diverged = a.clone();
        diverged.pin_all(true);
        assert_eq!(a, before);
        assert_ne!(a, diverged);
        assert_eq!(diverged.vertex_count(), a.vertex_count());
    }

    #[test]
    fn t171_deformer_skips_huge_far_mesh_and_rolls_back_cga_failure() {
        // Huge but finite triangle far from the influence sphere: distance is
        // evaluated in f64, so vertices are cleanly skipped instead of failing.
        let huge = vec![
            [1.0e38, 1.0e38, 1.0e38],
            [1.0e38 + 1.0e34, 1.0e38, 1.0e38],
            [1.0e38, 1.0e38 + 1.0e34, 1.0e38],
        ];
        let mut far_mesh = DeformableMesh::new(huge, vec![[0, 1, 2]]).expect("huge mesh");
        let far_snapshot = far_mesh.clone();
        let small_sphere = cga::sphere([0.0, 0.0, 0.0], 1.0).expect("sphere");
        let translator = cga::translator(0.0, 0.0, 1.0).expect("translator");
        let affected = far_mesh
            .apply_cga_sphere_deformer(&small_sphere, &translator, 1.0)
            .expect("far deform");
        assert_eq!(affected, 0);
        assert_eq!(far_mesh, far_snapshot);

        // A finite but numerically overflowing versor fails inside a per-point
        // CGA transform after earlier vertices were evaluated; deferred commit
        // must leave the mesh completely unchanged.
        let (pos, tris) = plane_grid(3, 3);
        let mut mesh = DeformableMesh::new(pos, tris).expect("mesh");
        let snapshot = mesh.clone();
        let sphere = cga::sphere([2.0, 2.0, 0.0], 0.5).expect("sphere");
        let huge_versor = Cga3d::from_coefficients([3.0e38; 32]).expect("all-finite multivector");
        let result = mesh.apply_cga_sphere_deformer(&sphere, &huge_versor, 1.0);
        assert!(
            matches!(result, Err(DeformError::Cga(_))),
            "expected CGA overflow, got {result:?}"
        );
        assert_eq!(mesh, snapshot);
    }

    #[test]
    fn t171_cut_validates_plane_and_normalizes_huge_values() {
        let (pos, tris) = plane_grid(3, 3);
        let mesh = DeformableMesh::new(pos, tris).expect("mesh");
        assert!(matches!(
            cut_mesh_by_plane(&mesh, [f32::NAN, 0.0, 0.0], 0.0),
            Err(DeformError::NonFinite("plane.normal"))
        ));
        assert!(matches!(
            cut_mesh_by_plane(&mesh, [f32::INFINITY, 0.0, 0.0], 0.0),
            Err(DeformError::NonFinite("plane.normal"))
        ));
        assert!(matches!(
            cut_mesh_by_plane(&mesh, [0.0, 0.0, 0.0], 0.0),
            Err(DeformError::InvalidParameter(_))
        ));
        assert!(matches!(
            cut_mesh_by_plane(&mesh, [1.0, 0.0, 0.0], f32::INFINITY),
            Err(DeformError::NonFinite("plane.d"))
        ));
        assert!(matches!(
            cut_mesh_by_plane(&mesh, [2.0e-6, 0.0, 0.0], f32::MAX),
            Err(DeformError::NonFinite("plane.d_normalized"))
        ));

        let cut = cut_mesh_by_plane(&mesh, [3.0e38, 0.0, 0.0], 0.0).expect("huge normal cut");
        assert!(cut.mesh.triangle_count() >= mesh.triangle_count());
        assert!(cut
            .mesh
            .positions()
            .iter()
            .all(|p| p.iter().all(|v| v.is_finite())));
    }

    #[test]
    fn t171_cut_large_coordinate_split_is_finite_and_deterministic() {
        // Coordinates near f32 capacity make the naive f32 dot product
        // overflow during classification/intersection; f64 accumulation keeps
        // the split well-defined.
        let positions = vec![
            [2.5e38, 2.5e38, 2.5e38],
            [0.6e38, 0.6e38, 0.6e38],
            [0.6e38, 0.6e38 + 1.0e32, 0.6e38],
        ];
        let mesh = DeformableMesh::new(positions, vec![[0, 1, 2]]).expect("huge mesh");
        let first = cut_mesh_by_plane(&mesh, [1.0, 1.0, 1.0], 3.0e38).expect("huge cut");
        let second = cut_mesh_by_plane(&mesh, [1.0, 1.0, 1.0], 3.0e38).expect("huge cut again");
        assert_eq!(first.mesh.positions(), second.mesh.positions());
        assert_eq!(first.mesh.triangles(), second.mesh.triangles());
        assert!(first.mesh.triangle_count() >= 1);
        assert!(first
            .mesh
            .positions()
            .iter()
            .all(|p| p.iter().all(|v| v.is_finite())));
    }
}
