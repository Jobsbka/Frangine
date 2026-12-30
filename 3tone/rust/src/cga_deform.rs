//! CGA-assisted deformable mesh / cloth prototype (T-088 R&D spike).
//!
//! Scope:
//! - deterministic, bounded soft-body/cloth simulation (position-based / Verlet)
//! - plane cut that splits intersected triangles and duplicates seam vertices
//! - optional local CGA deform influence helpers (sphere/versor based)
//!
//! Non-goals (this spike): integration into render/physics pipelines, robust
//! manifold boolean surgery for arbitrary meshes, GPU acceleration.

use crate::cga;
use crate::ga::Cga3d;
use std::fmt;

pub const MAX_DEFORM_VERTICES: usize = 16_384;
pub const MAX_DEFORM_TRIANGLES: usize = 32_768;
pub const MAX_DEFORM_EDGES: usize = 65_536;
pub const MAX_CONSTRAINT_ITERATIONS: u32 = 64;
pub const DEFAULT_CONSTRAINT_ITERATIONS: u32 = 4;
pub const CUT_EPSILON: f32 = 1e-5;

#[derive(Clone, Debug, PartialEq)]
pub enum DeformError {
    InvalidMesh(&'static str),
    NonFinite(&'static str),
    IndexOutOfRange { index: u32, vertex_count: usize },
    TooManyVertices { count: usize, limit: usize },
    TooManyTriangles { count: usize, limit: usize },
    TooManyEdges { count: usize, limit: usize },
    InvalidParameter(&'static str),
    DegenerateTriangle(usize),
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

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeformParams {
    pub gravity: [f32; 3],
    pub damping: f32,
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

/// Deterministic deformable triangle mesh (soft-body/cloth prototype).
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
        for (i, p) in positions.iter().copied().enumerate() {
            ensure_finite3(p, "position").map_err(|_| DeformError::NonFinite("position"))?;
            let _ = i;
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
        }
        let mut edges: Vec<[u32; 2]> = Vec::new();
        for tri in &triangles {
            let pairs = [[tri[0], tri[1]], [tri[1], tri[2]], [tri[2], tri[0]]];
            for mut e in pairs {
                if e[0] > e[1] {
                    e.swap(0, 1);
                }
                if !edges.iter().any(|x| *x == e) {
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
            let l = len3(sub3(b, a));
            if !l.is_finite() {
                return Err(DeformError::NonFinite("rest_length"));
            }
            rest_lengths.push(l);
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

    pub fn positions(&self) -> &[[f32; 3]] {
        &self.positions
    }
    pub fn triangles(&self) -> &[[u32; 3]] {
        &self.triangles
    }
    pub fn edges(&self) -> &[[u32; 2]] {
        &self.edges
    }
    pub fn pinned(&self) -> &[bool] {
        &self.pinned
    }
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }
    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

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

    pub fn pin_all(&mut self, pinned: bool) {
        for i in 0..self.pinned.len() {
            self.pinned[i] = pinned;
            if pinned {
                self.velocities[i] = [0.0; 3];
                self.prev_positions[i] = self.positions[i];
            }
        }
    }

    /// Deterministic fixed-step simulation. No allocations.
    pub fn step(&mut self, dt: f32, params: &DeformParams) -> Result<(), DeformError> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(DeformError::InvalidParameter("dt должен быть finite и > 0"));
        }
        params.validate()?;
        let dt2 = dt * dt;
        // integration
        for i in 0..self.positions.len() {
            if self.pinned[i] {
                self.prev_positions[i] = self.positions[i];
                self.velocities[i] = [0.0; 3];
                continue;
            }
            let pos = self.positions[i];
            let prev = self.prev_positions[i];
            let mut vel = scale3(sub3(pos, prev), params.damping);
            vel = add3(vel, scale3(params.gravity, dt2));
            let next = add3(pos, vel);
            ensure_finite3(next, "step.next")?;
            self.prev_positions[i] = pos;
            self.positions[i] = next;
            self.velocities[i] = sub3(self.positions[i], self.prev_positions[i]);
        }
        // constraints (PBD distance)
        let iters = params.constraint_iterations.max(1);
        for _ in 0..iters {
            for ei in 0..self.edges.len() {
                let e = self.edges[ei];
                let a = e[0] as usize;
                let b = e[1] as usize;
                let pa = self.positions[a];
                let pb = self.positions[b];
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
                    self.positions[a] = add3(pa, corr);
                    self.positions[b] = sub3(pb, corr);
                } else if !pa_pinned && pb_pinned {
                    self.positions[a] = add3(pa, scale3(corr, 2.0));
                } else if pa_pinned && !pb_pinned {
                    self.positions[b] = sub3(pb, scale3(corr, 2.0));
                }
            }
        }
        // validate
        for p in &self.positions {
            ensure_finite3(*p, "step.position")?;
        }
        Ok(())
    }

    /// Apply a local CGA sphere influence: moves vertices inside sphere toward
    /// `transform` (versor) with linear falloff by distance to center.
    /// No allocations.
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
        let mut affected = 0usize;
        for i in 0..self.positions.len() {
            if self.pinned[i] {
                continue;
            }
            let p = self.positions[i];
            let d = len3(sub3(p, info.center));
            if d > info.radius {
                continue;
            }
            let w = if info.radius <= 1e-6 {
                1.0
            } else {
                1.0 - (d / info.radius)
            };
            let t = (strength * w).clamp(0.0, 1.0);
            if t <= 0.0 {
                continue;
            }
            let cp = cga::point(p[0], p[1], p[2])?;
            let tp = cga::transform_point(versor, &cp)?;
            let np = cga::extract_point(&tp)?;
            let mixed = add3(scale3(p, 1.0 - t), scale3(np, t));
            self.positions[i] = ensure_finite3(mixed, "deformer.position")?;
            self.prev_positions[i] = self.positions[i];
            affected += 1;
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

fn classify_point(p: [f32; 3], normal: [f32; 3], d: f32) -> Side {
    let s = dot3(normal, p) - d;
    if s < -CUT_EPSILON {
        Side::Neg
    } else if s > CUT_EPSILON {
        Side::Pos
    } else {
        Side::On
    }
}

fn intersect_edge(a: [f32; 3], b: [f32; 3], normal: [f32; 3], d: f32) -> [f32; 3] {
    let da = dot3(normal, a) - d;
    let db = dot3(normal, b) - d;
    let denom = da - db;
    let t = if denom.abs() <= 1e-8 { 0.5 } else { da / denom };
    let t = t.clamp(0.0, 1.0);
    add3(scale3(a, 1.0 - t), scale3(b, t))
}

#[derive(Clone, Debug, PartialEq)]
pub struct CutResult {
    pub mesh: DeformableMesh,
    pub cut_vertex_count: usize,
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
    let nlen = len3(normal);
    if !nlen.is_finite() || nlen <= 1e-6 {
        return Err(DeformError::InvalidParameter(
            "нормаль плоскости разреза вырождена",
        ));
    }
    if !d.is_finite() {
        return Err(DeformError::NonFinite("plane.d"));
    }
    let n = scale3(normal, 1.0 / nlen);
    let d = d / nlen;

    let mut out_positions: Vec<[f32; 3]> = Vec::new();
    let mut out_tris: Vec<[u32; 3]> = Vec::new();
    let mut cut_vertex_count = 0usize;

    fn push_vertex(out_positions: &mut Vec<[f32; 3]>, p: [f32; 3]) -> Result<u32, DeformError> {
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

    fn push_tri(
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
        let ab = sub3(pb, pa);
        let ac = sub3(pc, pa);
        let cr = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        if len3(cr) <= 1e-7 {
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

    fn emit_poly(
        out_positions: &mut Vec<[f32; 3]>,
        out_tris: &mut Vec<[u32; 3]>,
        poly: &[[f32; 3]],
    ) -> Result<(), DeformError> {
        if poly.len() < 3 {
            return Ok(());
        }
        let base = push_vertex(out_positions, poly[0])?;
        let mut prev = push_vertex(out_positions, poly[1])?;
        let mut k = 2usize;
        while k < poly.len() {
            let cur = push_vertex(out_positions, poly[k])?;
            push_tri(out_tris, out_positions.as_slice(), base, prev, cur)?;
            prev = cur;
            k += 1;
        }
        Ok(())
    }

    for tri in &mesh.triangles {
        let p0 = mesh.positions[tri[0] as usize];
        let p1 = mesh.positions[tri[1] as usize];
        let p2 = mesh.positions[tri[2] as usize];
        let s0 = classify_point(p0, n, d);
        let s1 = classify_point(p1, n, d);
        let s2 = classify_point(p2, n, d);

        let mut neg: Vec<[f32; 3]> = Vec::new();
        let mut pos: Vec<[f32; 3]> = Vec::new();
        let pts = [p0, p1, p2];
        let sides = [s0, s1, s2];
        for side_target in [Side::Neg, Side::Pos] {
            let mut out: Vec<[f32; 3]> = Vec::new();
            for i in 0..3 {
                let j = (i + 1) % 3;
                let a = pts[i];
                let b = pts[j];
                let sa = sides[i];
                let sb = sides[j];
                let a_in = sa == side_target || sa == Side::On;
                let crosses =
                    (sa == Side::Neg && sb == Side::Pos) || (sa == Side::Pos && sb == Side::Neg);
                if a_in {
                    out.push(a);
                }
                if crosses {
                    let ip = intersect_edge(a, b, n, d);
                    out.push(ip);
                }
            }
            let mut dedup: Vec<[f32; 3]> = Vec::new();
            for p in out {
                if dedup
                    .last()
                    .map_or(true, |q: &[f32; 3]| len3(sub3(*q, p)) > 1e-6)
                {
                    dedup.push(p);
                }
            }
            if dedup.len() > 1 {
                let first = dedup[0];
                let last = dedup[dedup.len() - 1];
                if len3(sub3(first, last)) <= 1e-6 {
                    dedup.pop();
                }
            }
            if side_target == Side::Neg {
                neg = dedup;
            } else {
                pos = dedup;
            }
        }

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
        emit_poly(&mut out_positions, &mut out_tris, &neg)?;
        emit_poly(&mut out_positions, &mut out_tris, &pos)?;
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
        assert!(m.positions()[0][1] == 0.0);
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
}
