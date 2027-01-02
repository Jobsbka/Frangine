//! Deterministic CPU sculpt brush core for editable meshes.
//!
//! This module provides a small, production-grade brush/deformer kernel for DCC
//! sculpt workflows. It operates on [`crate::mesh_edit::EditableMesh`] without
//! changing topology, indices, UVs, or material assignments.
//!
//! Contract:
//! - Inputs are validated (finite values, radius/strength/falloff ranges, limits).
//! - Operations are transactional: on error the mesh is not mutated.
//! - Vertex influence is evaluated by a linear scan (`O(V * mirror_centers)`),
//!   deterministic for the same mesh and brush parameters.
//! - Symmetry mirrors brush centers across origin planes (X/Y/Z).
//! - After a successful brush, normals are recomputed for affected incident-face
//!   vertices.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

use crate::mesh_edit::{EditableMesh, MeshEditError, VertexId, MAX_COMMAND_VERTICES};

/// Maximum brush radius (mesh-space units) accepted by the sculpt core.
pub const MAX_SCULPT_RADIUS: f32 = 1_000_000.0;
/// Maximum absolute brush strength accepted by validation.
pub const MAX_SCULPT_STRENGTH: f32 = 1_000_000.0;
/// Maximum Smooth iterations per brush application.
pub const MAX_SMOOTH_ITERATIONS: u32 = 64;
/// Maximum number of vertices that can be affected by one brush application.
pub const MAX_SCULPT_AFFECTED_VERTICES: usize = MAX_COMMAND_VERTICES;
/// Default smoothing angle used when recomputing normals after sculpting.
pub const DEFAULT_SCULPT_NORMAL_SMOOTHING_RADIANS: f32 = std::f32::consts::PI;

/// Sculpt brush operation kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SculptBrushKind {
    /// Displace vertices along the brush direction or vertex normal.
    Draw,
    /// Displace vertices along their normals.
    Inflate,
    /// Translate affected vertices by a constant direction offset.
    Grab,
    /// Laplacian relax toward neighbor average.
    Smooth,
    /// Project vertices toward a plane.
    Flatten,
    /// Pull vertices toward the brush center.
    Pinch,
}

/// Mirror symmetry axes (planes through origin: X means mirror over YZ plane).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SculptSymmetry {
    /// Mirror across the YZ plane (`x -> -x`).
    pub x: bool,
    /// Mirror across the XZ plane (`y -> -y`).
    pub y: bool,
    /// Mirror across the XY plane (`z -> -z`).
    pub z: bool,
}

impl SculptSymmetry {
    /// No symmetry.
    #[must_use]
    pub const fn none() -> Self {
        Self {
            x: false,
            y: false,
            z: false,
        }
    }

    /// Mirror across X only.
    #[must_use]
    pub const fn mirror_x() -> Self {
        Self {
            x: true,
            y: false,
            z: false,
        }
    }

    fn mirror_count(self) -> usize {
        let mut count = 1usize;
        if self.x {
            count *= 2;
        }
        if self.y {
            count *= 2;
        }
        if self.z {
            count *= 2;
        }
        count
    }
}

impl Default for SculptSymmetry {
    fn default() -> Self {
        Self::none()
    }
}

/// Sculpt brush parameters.
///
/// Contract:
/// - `center`, `direction` (when present), `radius`, `strength`, `falloff` must be finite.
/// - `radius` must be in `(0, MAX_SCULPT_RADIUS]`.
/// - `strength` must be in `[-MAX_SCULPT_STRENGTH, MAX_SCULPT_STRENGTH]`.
/// - `falloff` must be in `[0.0, 1.0]` (0 = softer/linear edge, 1 = sharper center).
/// - `iterations` is used by [`SculptBrushKind::Smooth`] (1..=`MAX_SMOOTH_ITERATIONS`).
///
/// Symmetry is applied by evaluating the brush at the primary center and at mirrored
/// centers reflected across selected origin planes. This is deterministic and uses a
/// linear `O(V * mirror_centers)` vertex scan (no `O(V^2)` pair search).
#[derive(Clone, Debug, PartialEq)]
pub struct SculptBrush {
    /// Brush operation.
    pub kind: SculptBrushKind,
    /// Brush center in mesh space.
    pub center: [f32; 3],
    /// Sphere radius.
    pub radius: f32,
    /// Signed strength/magnitude.
    pub strength: f32,
    /// Optional direction. Used by Draw (fallback when set) and Grab/Flatten plane normal.
    pub direction: Option<[f32; 3]>,
    /// Falloff sharpness in `[0, 1]`.
    pub falloff: f32,
    /// Mirror symmetry.
    pub symmetry: SculptSymmetry,
    /// Iteration count for Smooth (ignored by other kinds but still validated).
    pub iterations: u32,
}

impl SculptBrush {
    /// Create a brush with defaults (no direction, no symmetry, falloff 0.5, 1 iteration).
    #[must_use]
    pub fn new(kind: SculptBrushKind, center: [f32; 3], radius: f32, strength: f32) -> Self {
        Self {
            kind,
            center,
            radius,
            strength,
            direction: None,
            falloff: 0.5,
            symmetry: SculptSymmetry::none(),
            iterations: 1,
        }
    }

    /// Validate brush parameters.
    pub fn validate(&self) -> Result<(), SculptError> {
        ensure_finite_vec3(self.center, "center")?;
        ensure_finite_positive_radius(self.radius)?;
        ensure_finite_f32(self.strength, "strength")?;
        if self.strength.abs() > MAX_SCULPT_STRENGTH {
            return Err(SculptError::InvalidParameter(format!(
                "strength must be within [-{MAX_SCULPT_STRENGTH}, {MAX_SCULPT_STRENGTH}]"
            )));
        }
        ensure_finite_f32(self.falloff, "falloff")?;
        if !(0.0..=1.0).contains(&self.falloff) {
            return Err(SculptError::InvalidParameter(
                "falloff must be in [0.0, 1.0]".to_owned(),
            ));
        }
        if let Some(direction) = self.direction {
            ensure_finite_vec3(direction, "direction")?;
            let len = vec3_len(direction);
            if !len.is_finite() || len <= f32::EPSILON {
                return Err(SculptError::InvalidParameter(
                    "direction must not be a zero vector".to_owned(),
                ));
            }
        }
        if self.iterations == 0 || self.iterations > MAX_SMOOTH_ITERATIONS {
            return Err(SculptError::InvalidParameter(format!(
                "iterations must be in 1..={MAX_SMOOTH_ITERATIONS}"
            )));
        }
        Ok(())
    }
}

/// Result report for one brush application.
#[derive(Clone, Debug, PartialEq)]
pub struct SculptReport {
    /// Number of vertices inside any evaluated brush influence (including symmetry centers).
    pub affected_vertices: usize,
    /// Number of vertices whose position actually changed.
    pub moved_vertices: usize,
    /// Maximum displacement magnitude applied to any vertex.
    pub max_displacement: f32,
    /// Average displacement magnitude over moved vertices (0 when none moved).
    pub average_displacement: f32,
}

/// Typed sculpt operation error.
#[derive(Debug)]
pub enum SculptError {
    /// Invalid brush parameter.
    InvalidParameter(String),
    /// Configured limit exceeded.
    LimitExceeded(String),
    /// Arithmetic overflow / non-finite result.
    Overflow(String),
    /// Underlying mesh edit error.
    Mesh(MeshEditError),
}

impl fmt::Display for SculptError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter(msg) => write!(f, "invalid sculpt parameter: {msg}"),
            Self::LimitExceeded(msg) => write!(f, "sculpt limit exceeded: {msg}"),
            Self::Overflow(msg) => write!(f, "sculpt overflow: {msg}"),
            Self::Mesh(err) => write!(f, "sculpt mesh error: {err}"),
        }
    }
}

impl Error for SculptError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Mesh(err) => Some(err),
            _ => None,
        }
    }
}

impl From<MeshEditError> for SculptError {
    fn from(value: MeshEditError) -> Self {
        Self::Mesh(value)
    }
}

fn ensure_finite_f32(value: f32, what: &str) -> Result<(), SculptError> {
    if !value.is_finite() {
        return Err(SculptError::InvalidParameter(format!(
            "{what} must be finite"
        )));
    }
    Ok(())
}

fn ensure_finite_vec3(value: [f32; 3], what: &str) -> Result<(), SculptError> {
    for component in value {
        ensure_finite_f32(component, what)?;
    }
    Ok(())
}

fn ensure_finite_positive_radius(radius: f32) -> Result<(), SculptError> {
    ensure_finite_f32(radius, "radius")?;
    if radius <= 0.0 {
        return Err(SculptError::InvalidParameter(
            "radius must be > 0".to_owned(),
        ));
    }
    if radius > MAX_SCULPT_RADIUS {
        return Err(SculptError::LimitExceeded(format!(
            "radius {radius} exceeds MAX_SCULPT_RADIUS {MAX_SCULPT_RADIUS}"
        )));
    }
    Ok(())
}

fn vec3_add(a: [f32; 3], b: [f32; 3]) -> Result<[f32; 3], SculptError> {
    let x = f64::from(a[0]) + f64::from(b[0]);
    let y = f64::from(a[1]) + f64::from(b[1]);
    let z = f64::from(a[2]) + f64::from(b[2]);
    checked_vec3_from_f64([x, y, z], "vector addition")
}

fn vec3_sub(a: [f32; 3], b: [f32; 3]) -> [f64; 3] {
    [
        f64::from(a[0]) - f64::from(b[0]),
        f64::from(a[1]) - f64::from(b[1]),
        f64::from(a[2]) - f64::from(b[2]),
    ]
}

fn vec3_scale(a: [f32; 3], s: f64) -> Result<[f32; 3], SculptError> {
    let x = f64::from(a[0]) * s;
    let y = f64::from(a[1]) * s;
    let z = f64::from(a[2]) * s;
    checked_vec3_from_f64([x, y, z], "vector scale")
}

fn vec3_len(v: [f32; 3]) -> f32 {
    ((f64::from(v[0]) * f64::from(v[0]))
        + (f64::from(v[1]) * f64::from(v[1]))
        + (f64::from(v[2]) * f64::from(v[2])))
    .sqrt() as f32
}

fn vec3_len_f64(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn normalize_vec3(v: [f32; 3], what: &str) -> Result<[f32; 3], SculptError> {
    ensure_finite_vec3(v, what)?;
    let vf = [f64::from(v[0]), f64::from(v[1]), f64::from(v[2])];
    let len = vec3_len_f64(vf);
    if !len.is_finite() || len <= f64::from(f32::EPSILON) {
        return Err(SculptError::InvalidParameter(format!(
            "{what} must not be a zero vector"
        )));
    }
    checked_vec3_from_f64([vf[0] / len, vf[1] / len, vf[2] / len], what)
}

fn checked_vec3_from_f64(v: [f64; 3], what: &str) -> Result<[f32; 3], SculptError> {
    let mut out = [0.0f32; 3];
    for (index, component) in v.into_iter().enumerate() {
        if !component.is_finite() || component.abs() > f64::from(f32::MAX) {
            return Err(SculptError::Overflow(format!("{what} component {index}")));
        }
        out[index] = component as f32;
    }
    Ok(out)
}

fn checked_f32_from_f64(value: f64, what: &str) -> Result<f32, SculptError> {
    if !value.is_finite() || value.abs() > f64::from(f32::MAX) {
        return Err(SculptError::Overflow(what.to_owned()));
    }
    Ok(value as f32)
}

fn mirror_centers(center: [f32; 3], symmetry: SculptSymmetry) -> Vec<[f32; 3]> {
    let mut centers = Vec::with_capacity(symmetry.mirror_count());
    centers.push(center);
    if symmetry.x {
        let n = centers.len();
        for i in 0..n {
            let mut c = centers[i];
            c[0] = -c[0];
            centers.push(c);
        }
    }
    if symmetry.y {
        let n = centers.len();
        for i in 0..n {
            let mut c = centers[i];
            c[1] = -c[1];
            centers.push(c);
        }
    }
    if symmetry.z {
        let n = centers.len();
        for i in 0..n {
            let mut c = centers[i];
            c[2] = -c[2];
            centers.push(c);
        }
    }
    centers
}

fn falloff_weight(distance: f64, radius: f64, sharpness: f64) -> f64 {
    if distance >= radius {
        return 0.0;
    }
    let t = (distance / radius).clamp(0.0, 1.0);
    let linear = 1.0 - t;
    // Smoothstep base gives C1 continuity at edge; sharpness biases toward center.
    let smooth = linear * linear * (3.0 - 2.0 * linear);
    let exponent = 1.0 + sharpness * 3.0;
    smooth.powf(exponent)
}

fn brush_weight(position: [f32; 3], centers: &[[f32; 3]], radius: f32, sharpness: f32) -> f64 {
    let radius64 = f64::from(radius);
    let sharp64 = f64::from(sharpness);
    let mut best = 0.0f64;
    for center in centers {
        let d = vec3_len_f64(vec3_sub(position, *center));
        if d.is_finite() {
            let w = falloff_weight(d, radius64, sharp64);
            if w > best {
                best = w;
            }
        }
    }
    best
}

fn build_adjacency(mesh: &EditableMesh) -> BTreeMap<VertexId, BTreeSet<VertexId>> {
    let mut adjacency: BTreeMap<VertexId, BTreeSet<VertexId>> = BTreeMap::new();
    for (_edge_id, edge) in mesh.edges() {
        adjacency.entry(edge.a).or_default().insert(edge.b);
        adjacency.entry(edge.b).or_default().insert(edge.a);
    }
    adjacency
}

fn collect_normals_for_faces(
    mesh: &EditableMesh,
    face_ids: &BTreeSet<crate::mesh_edit::FaceId>,
) -> BTreeSet<VertexId> {
    let mut out = BTreeSet::new();
    for face_id in face_ids {
        if let Some(face) = mesh.face(*face_id) {
            for vid in face.vertices() {
                out.insert(*vid);
            }
        }
    }
    out
}

fn faces_incident_to_vertices(
    mesh: &EditableMesh,
    vertices: &BTreeSet<VertexId>,
) -> BTreeSet<crate::mesh_edit::FaceId> {
    let mut out = BTreeSet::new();
    for (face_id, face) in mesh.faces() {
        let mut hit = false;
        for vid in face.vertices() {
            if vertices.contains(vid) {
                hit = true;
                break;
            }
        }
        if hit {
            out.insert(face_id);
        }
    }
    out
}

#[derive(Clone, Copy, Debug)]
struct DisplacementInput {
    kind: SculptBrushKind,
    position: [f32; 3],
    normal: Option<[f32; 3]>,
    center: [f32; 3],
    direction: Option<[f32; 3]>,
    strength: f32,
    weight: f64,
    plane_point: [f32; 3],
    plane_normal: Option<[f32; 3]>,
    neighbor_avg: Option<[f32; 3]>,
}

fn displacement_delta(input: DisplacementInput) -> Result<Option<[f32; 3]>, SculptError> {
    let amount = f64::from(input.strength) * input.weight;
    if !amount.is_finite() {
        return Err(SculptError::Overflow(
            "brush displacement amount".to_owned(),
        ));
    }
    match input.kind {
        SculptBrushKind::Draw => {
            let dir = if let Some(dir) = input.direction {
                dir
            } else if let Some(n) = input.normal {
                n
            } else {
                return Ok(None);
            };
            let dir = normalize_vec3(dir, "draw direction/normal")?;
            Ok(Some(vec3_scale(dir, amount)?))
        }
        SculptBrushKind::Inflate => {
            let Some(n) = input.normal else {
                return Ok(None);
            };
            let n = normalize_vec3(n, "vertex normal")?;
            Ok(Some(vec3_scale(n, amount)?))
        }
        SculptBrushKind::Grab => {
            let Some(dir) = input.direction else {
                return Err(SculptError::InvalidParameter(
                    "Grab brush requires direction".to_owned(),
                ));
            };
            let dir = normalize_vec3(dir, "grab direction")?;
            Ok(Some(vec3_scale(dir, amount)?))
        }
        SculptBrushKind::Smooth => {
            let Some(avg) = input.neighbor_avg else {
                return Ok(None);
            };
            let delta = vec3_sub(avg, input.position);
            let scaled = [delta[0] * amount, delta[1] * amount, delta[2] * amount];
            // Clamp overshoot: do not move past the average.
            let mut out = [0.0f32; 3];
            for axis in 0..3 {
                let d = delta[axis];
                let mut s = scaled[axis];
                if d.abs() <= f64::from(f32::EPSILON) {
                    s = 0.0;
                } else if d > 0.0 {
                    if s > d {
                        s = d;
                    }
                    if s < 0.0 {
                        s = 0.0;
                    }
                } else {
                    if s < d {
                        s = d;
                    }
                    if s > 0.0 {
                        s = 0.0;
                    }
                }
                out[axis] = checked_f32_from_f64(s, "smooth displacement")?;
            }
            Ok(Some(out))
        }
        SculptBrushKind::Flatten => {
            let Some(n) = input.plane_normal else {
                return Ok(None);
            };
            let n = normalize_vec3(n, "flatten plane normal")?;
            let rel = vec3_sub(input.position, input.plane_point);
            let dist =
                rel[0] * f64::from(n[0]) + rel[1] * f64::from(n[1]) + rel[2] * f64::from(n[2]);
            let move_amount = -dist * amount;
            if !move_amount.is_finite() {
                return Err(SculptError::Overflow("flatten displacement".to_owned()));
            }
            Ok(Some(vec3_scale(n, move_amount)?))
        }
        SculptBrushKind::Pinch => {
            let to_center = vec3_sub(input.center, input.position);
            let scaled = [
                to_center[0] * amount,
                to_center[1] * amount,
                to_center[2] * amount,
            ];
            Ok(Some(checked_vec3_from_f64(scaled, "pinch displacement")?))
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct AffectedVertex {
    id: VertexId,
    position: [f32; 3],
    normal: Option<[f32; 3]>,
    weight: f64,
}

struct SculptStats {
    moved_vertices: usize,
    max_displacement: f64,
    sum_displacement: f64,
    changed_ids: BTreeSet<VertexId>,
}

fn collect_affected_vertices(
    mesh: &EditableMesh,
    brush: &SculptBrush,
) -> Result<Vec<AffectedVertex>, SculptError> {
    let centers = mirror_centers(brush.center, brush.symmetry);
    let mut affected = Vec::new();
    for (id, vertex) in mesh.vertices() {
        let w = brush_weight(vertex.position, &centers, brush.radius, brush.falloff);
        if w > 0.0 {
            affected.push(AffectedVertex {
                id,
                position: vertex.position,
                normal: vertex.normal,
                weight: w,
            });
        }
    }
    if affected.len() > MAX_SCULPT_AFFECTED_VERTICES {
        return Err(SculptError::LimitExceeded(format!(
            "affected vertex count {} exceeds MAX_SCULPT_AFFECTED_VERTICES {MAX_SCULPT_AFFECTED_VERTICES}",
            affected.len()
        )));
    }
    Ok(affected)
}

fn compute_flatten_plane_normal(
    brush: &SculptBrush,
    affected: &[AffectedVertex],
) -> Result<Option<[f32; 3]>, SculptError> {
    if brush.kind != SculptBrushKind::Flatten {
        return Ok(None);
    }
    if let Some(dir) = brush.direction {
        return Ok(Some(normalize_vec3(dir, "flatten direction")?));
    }
    let mut sum = [0.0f64; 3];
    let mut count = 0usize;
    for v in affected {
        if let Some(n) = v.normal {
            if n.iter().all(|x| x.is_finite()) {
                sum[0] += f64::from(n[0]);
                sum[1] += f64::from(n[1]);
                sum[2] += f64::from(n[2]);
                count += 1;
            }
        }
    }
    if count == 0 {
        return Ok(Some([0.0, 1.0, 0.0]));
    }
    Ok(Some(normalize_vec3(
        checked_vec3_from_f64(sum, "flatten average normal")?,
        "flatten average normal",
    )?))
}

fn smooth_iteration(
    positions: &mut BTreeMap<VertexId, [f32; 3]>,
    affected: &[AffectedVertex],
    adjacency: &BTreeMap<VertexId, BTreeSet<VertexId>>,
    brush: &SculptBrush,
) -> Result<(), SculptError> {
    let mut updates: Vec<(VertexId, [f32; 3])> = Vec::new();
    for v in affected {
        let Some(current) = positions.get(&v.id).copied() else {
            return Err(SculptError::Mesh(MeshEditError::MissingVertex(v.id)));
        };
        let Some(neighbors) = adjacency.get(&v.id) else {
            continue;
        };
        let mut sum = [0.0f64; 3];
        let mut count = 0usize;
        for nid in neighbors {
            if let Some(np) = positions.get(nid) {
                sum[0] += f64::from(np[0]);
                sum[1] += f64::from(np[1]);
                sum[2] += f64::from(np[2]);
                count += 1;
            }
        }
        if count == 0 {
            continue;
        }
        let avg = checked_vec3_from_f64(
            [
                sum[0] / (count as f64),
                sum[1] / (count as f64),
                sum[2] / (count as f64),
            ],
            "smooth average",
        )?;
        let delta = displacement_delta(DisplacementInput {
            kind: SculptBrushKind::Smooth,
            position: current,
            normal: None,
            center: brush.center,
            direction: brush.direction,
            strength: brush.strength,
            weight: v.weight,
            plane_point: brush.center,
            plane_normal: None,
            neighbor_avg: Some(avg),
        })?;
        if let Some(d) = delta {
            updates.push((v.id, vec3_add(current, d)?));
        }
    }
    for (id, pos) in updates {
        positions.insert(id, pos);
    }
    Ok(())
}

fn apply_smooth_pass(
    next: &mut EditableMesh,
    brush: &SculptBrush,
    affected: &[AffectedVertex],
) -> Result<SculptStats, SculptError> {
    let iterations = brush.iterations.max(1);
    let adjacency = build_adjacency(next);
    let mut positions: BTreeMap<VertexId, [f32; 3]> = BTreeMap::new();
    for (id, vertex) in next.vertices() {
        positions.insert(id, vertex.position);
    }
    let original_positions: BTreeMap<VertexId, [f32; 3]> =
        affected.iter().map(|v| (v.id, v.position)).collect();
    for _ in 0..iterations {
        smooth_iteration(&mut positions, affected, &adjacency, brush)?;
    }

    let mut stats = SculptStats {
        moved_vertices: 0,
        max_displacement: 0.0,
        sum_displacement: 0.0,
        changed_ids: BTreeSet::new(),
    };
    for (id, original) in &original_positions {
        let Some(new_pos) = positions.get(id).copied() else {
            continue;
        };
        let delta = vec3_sub(new_pos, *original);
        let dist = vec3_len_f64(delta);
        if dist > 1e-7 {
            let vertex = next
                .vertex_mut(*id)
                .ok_or(SculptError::Mesh(MeshEditError::MissingVertex(*id)))?;
            vertex.position = new_pos;
            stats.moved_vertices += 1;
            stats.sum_displacement += dist;
            if dist > stats.max_displacement {
                stats.max_displacement = dist;
            }
            stats.changed_ids.insert(*id);
        }
    }
    Ok(stats)
}

fn apply_direct_pass(
    next: &mut EditableMesh,
    brush: &SculptBrush,
    affected: &[AffectedVertex],
    flatten_plane_normal: Option<[f32; 3]>,
) -> Result<SculptStats, SculptError> {
    let mut stats = SculptStats {
        moved_vertices: 0,
        max_displacement: 0.0,
        sum_displacement: 0.0,
        changed_ids: BTreeSet::new(),
    };
    for v in affected {
        let delta = displacement_delta(DisplacementInput {
            kind: brush.kind,
            position: v.position,
            normal: v.normal,
            center: brush.center,
            direction: brush.direction,
            strength: brush.strength,
            weight: v.weight,
            plane_point: brush.center,
            plane_normal: flatten_plane_normal,
            neighbor_avg: None,
        })?;
        let Some(delta) = delta else {
            continue;
        };
        let dist = vec3_len_f64([
            f64::from(delta[0]),
            f64::from(delta[1]),
            f64::from(delta[2]),
        ]);
        if dist <= 1e-12 {
            continue;
        }
        let new_pos = vec3_add(v.position, delta)?;
        let vertex = next
            .vertex_mut(v.id)
            .ok_or(SculptError::Mesh(MeshEditError::MissingVertex(v.id)))?;
        vertex.position = new_pos;
        stats.moved_vertices += 1;
        stats.sum_displacement += dist;
        if dist > stats.max_displacement {
            stats.max_displacement = dist;
        }
        stats.changed_ids.insert(v.id);
    }
    Ok(stats)
}

fn finalize_sculpt_normals(
    next: &mut EditableMesh,
    changed_ids: &BTreeSet<VertexId>,
) -> Result<(), SculptError> {
    if changed_ids.is_empty() {
        return Ok(());
    }
    let incident_faces = faces_incident_to_vertices(next, changed_ids);
    let mut normal_targets = collect_normals_for_faces(next, &incident_faces);
    for id in changed_ids {
        normal_targets.insert(*id);
    }
    let normal_ids: Vec<VertexId> = normal_targets.into_iter().collect();
    next.recalculate_normals(&normal_ids, DEFAULT_SCULPT_NORMAL_SMOOTHING_RADIANS)
        .map_err(SculptError::from)?;
    next.validate_invariants().map_err(SculptError::from)?;
    Ok(())
}

/// Apply a sculpt brush to a mesh.
///
/// The operation is transactional: the mesh is cloned, validated, mutated, normals are
/// recomputed for affected vertices and their incident-face neighbors, then committed.
/// On any error the original mesh is not modified.
///
/// Vertex selection is a linear scan over mesh vertices (`O(V * mirror_centers)`), which
/// is deterministic and avoids O(V^2) mirror-pair search. Mirror symmetry evaluates the
/// brush at reflected centers across origin planes.
///
/// Topology/indices/UVs are not changed. Normals are recomputed (smooth angle = PI).
pub fn apply_sculpt_brush(
    mesh: &mut EditableMesh,
    brush: &SculptBrush,
) -> Result<SculptReport, SculptError> {
    brush.validate()?;
    let vertex_count = mesh.vertex_count();
    if vertex_count == 0 {
        return Ok(SculptReport {
            affected_vertices: 0,
            moved_vertices: 0,
            max_displacement: 0.0,
            average_displacement: 0.0,
        });
    }
    if vertex_count > MAX_SCULPT_AFFECTED_VERTICES {
        return Err(SculptError::LimitExceeded(format!(
            "mesh vertex count {vertex_count} exceeds MAX_SCULPT_AFFECTED_VERTICES {MAX_SCULPT_AFFECTED_VERTICES}"
        )));
    }

    let affected = collect_affected_vertices(mesh, brush)?;
    if affected.is_empty() {
        return Ok(SculptReport {
            affected_vertices: 0,
            moved_vertices: 0,
            max_displacement: 0.0,
            average_displacement: 0.0,
        });
    }

    let flatten_plane_normal = compute_flatten_plane_normal(brush, &affected)?;
    let mut next = mesh.clone();
    let stats = match brush.kind {
        SculptBrushKind::Smooth => apply_smooth_pass(&mut next, brush, &affected)?,
        _ => apply_direct_pass(&mut next, brush, &affected, flatten_plane_normal)?,
    };

    finalize_sculpt_normals(&mut next, &stats.changed_ids)?;
    // Commit only after everything succeeded.
    *mesh = next;

    let avg = if stats.moved_vertices == 0 {
        0.0
    } else {
        checked_f32_from_f64(
            stats.sum_displacement / (stats.moved_vertices as f64),
            "average displacement",
        )?
    };
    let max_disp = checked_f32_from_f64(stats.max_displacement, "max displacement")?;

    Ok(SculptReport {
        affected_vertices: affected.len(),
        moved_vertices: stats.moved_vertices,
        max_displacement: max_disp,
        average_displacement: avg,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh_edit::{EditableMesh, MeshVertex};

    fn vertex(position: [f32; 3], normal: [f32; 3]) -> MeshVertex {
        MeshVertex::new(position, [0.0, 0.0], Some(normal)).expect("vertex")
    }

    fn make_grid_mesh() -> (EditableMesh, Vec<VertexId>) {
        // 3x1 grid on Z=0 plane, normals +Z
        let mut mesh = EditableMesh::new();
        let mut ids = Vec::new();
        for y in 0..2 {
            for x in 0..3 {
                let id = mesh
                    .add_vertex(vertex([x as f32, y as f32, 0.0], [0.0, 0.0, 1.0]))
                    .expect("add vertex");
                ids.push(id);
            }
        }
        // faces: (0,1,4,3) and (1,2,5,4)
        mesh.add_face(vec![ids[0], ids[1], ids[4], ids[3]])
            .expect("face 0");
        mesh.add_face(vec![ids[1], ids[2], ids[5], ids[4]])
            .expect("face 1");
        (mesh, ids)
    }

    fn positions(mesh: &EditableMesh, ids: &[VertexId]) -> Vec<[f32; 3]> {
        ids.iter()
            .map(|id| mesh.vertex(*id).expect("vertex").position)
            .collect()
    }

    #[test]
    fn brush_validation_rejects_invalid_values() {
        let mut b = SculptBrush::new(SculptBrushKind::Draw, [0.0; 3], 1.0, 1.0);
        b.center[0] = f32::NAN;
        assert!(matches!(
            b.validate(),
            Err(SculptError::InvalidParameter(_))
        ));

        let b = SculptBrush::new(SculptBrushKind::Draw, [0.0; 3], 0.0, 1.0);
        assert!(matches!(
            b.validate(),
            Err(SculptError::InvalidParameter(_))
        ));

        let b = SculptBrush::new(SculptBrushKind::Draw, [0.0; 3], -1.0, 1.0);
        assert!(matches!(
            b.validate(),
            Err(SculptError::InvalidParameter(_))
        ));

        let b = SculptBrush::new(SculptBrushKind::Draw, [0.0; 3], f32::INFINITY, 1.0);
        assert!(matches!(
            b.validate(),
            Err(SculptError::InvalidParameter(_))
        ));

        let b = SculptBrush::new(SculptBrushKind::Draw, [0.0; 3], 1.0, f32::NAN);
        assert!(matches!(
            b.validate(),
            Err(SculptError::InvalidParameter(_))
        ));

        let mut b = SculptBrush::new(SculptBrushKind::Draw, [0.0; 3], 1.0, 1.0);
        b.falloff = 2.0;
        assert!(matches!(
            b.validate(),
            Err(SculptError::InvalidParameter(_))
        ));

        let mut b = SculptBrush::new(SculptBrushKind::Draw, [0.0; 3], 1.0, 1.0);
        b.direction = Some([0.0, 0.0, 0.0]);
        assert!(matches!(
            b.validate(),
            Err(SculptError::InvalidParameter(_))
        ));

        let mut b = SculptBrush::new(SculptBrushKind::Smooth, [0.0; 3], 1.0, 1.0);
        b.iterations = 0;
        assert!(matches!(
            b.validate(),
            Err(SculptError::InvalidParameter(_))
        ));

        let b = SculptBrush::new(
            SculptBrushKind::Draw,
            [0.0; 3],
            MAX_SCULPT_RADIUS + 1.0,
            1.0,
        );
        assert!(matches!(b.validate(), Err(SculptError::LimitExceeded(_))));
    }

    #[test]
    fn draw_moves_vertices_inside_radius_and_respects_falloff() {
        let (mut mesh, ids) = make_grid_mesh();
        let before = positions(&mesh, &ids);
        let mut brush = SculptBrush::new(SculptBrushKind::Draw, [0.0, 0.0, 0.0], 1.5, 1.0);
        brush.direction = Some([0.0, 0.0, 1.0]);
        brush.falloff = 1.0;
        let report = apply_sculpt_brush(&mut mesh, &brush).expect("draw");
        assert!(report.affected_vertices > 0);
        assert!(report.moved_vertices > 0);

        let after = positions(&mesh, &ids);
        // vertex at center moved most
        let dz_center = after[0][2] - before[0][2];
        let dz_near = after[1][2] - before[1][2]; // distance 1
        let dz_far = after[2][2] - before[2][2]; // distance 2, outside radius 1.5
        assert!(
            dz_center > dz_near,
            "center should move more than near: {dz_center} {dz_near}"
        );
        assert!(dz_near > 0.0);
        assert!(dz_far.abs() < 1e-6, "far vertex should not move: {dz_far}");
        // untouched vertex stays same in x/y
        assert!((after[5][0] - before[5][0]).abs() < 1e-6);
    }

    #[test]
    fn inflate_uses_vertex_normal() {
        let (mut mesh, ids) = make_grid_mesh();
        let before = positions(&mesh, &ids);
        let brush = SculptBrush::new(SculptBrushKind::Inflate, [1.0, 0.0, 0.0], 1.2, 0.5);
        let report = apply_sculpt_brush(&mut mesh, &brush).expect("inflate");
        assert!(report.moved_vertices > 0);
        let after = positions(&mesh, &ids);
        assert!(after[1][2] > before[1][2]);
        assert!((after[1][0] - before[1][0]).abs() < 1e-6);
        assert!((after[1][1] - before[1][1]).abs() < 1e-6);
    }

    #[test]
    fn grab_moves_group_by_direction() {
        let (mut mesh, ids) = make_grid_mesh();
        let before = positions(&mesh, &ids);
        let mut brush = SculptBrush::new(SculptBrushKind::Grab, [0.0, 0.0, 0.0], 1.1, 0.25);
        brush.direction = Some([1.0, 0.0, 0.0]);
        brush.falloff = 0.0;
        let report = apply_sculpt_brush(&mut mesh, &brush).expect("grab");
        assert!(report.moved_vertices >= 2);
        let after = positions(&mesh, &ids);
        // vertices at distance 0 and 1 move in +X, vertex at distance 2 does not
        assert!(after[0][0] > before[0][0]);
        assert!(after[1][0] > before[1][0]);
        assert!((after[2][0] - before[2][0]).abs() < 1e-6);
        // same direction, falloff 0 means linear but both move
        assert!((after[0][1] - before[0][1]).abs() < 1e-6);
    }

    #[test]
    fn smooth_reduces_spike() {
        let (mut mesh, ids) = make_grid_mesh();
        // create a spike at center-ish vertex id 1 ([1,0,0])
        mesh.vertex_mut(ids[1]).expect("v").position = [1.0, 0.0, 1.0];
        let before = positions(&mesh, &ids);
        let mut brush = SculptBrush::new(SculptBrushKind::Smooth, [1.0, 0.0, 0.5], 1.5, 1.0);
        brush.iterations = 2;
        let report = apply_sculpt_brush(&mut mesh, &brush).expect("smooth");
        assert!(report.moved_vertices > 0);
        let after = positions(&mesh, &ids);
        // spike vertex should move down toward neighbors average
        assert!(after[1][2] < before[1][2]);
        assert!(after[1][2] > -0.1);
    }

    #[test]
    fn flatten_projects_toward_plane() {
        let (mut mesh, ids) = make_grid_mesh();
        mesh.vertex_mut(ids[1]).expect("v").position = [1.0, 0.0, 0.8];
        mesh.vertex_mut(ids[4]).expect("v").position = [1.0, 1.0, -0.4];
        let before = positions(&mesh, &ids);
        // Plane passes through center with given normal (z=0 plane).
        let mut brush = SculptBrush::new(SculptBrushKind::Flatten, [1.0, 0.5, 0.0], 3.0, 1.0);
        brush.direction = Some([0.0, 0.0, 1.0]);
        brush.falloff = 0.0;
        let report = apply_sculpt_brush(&mut mesh, &brush).expect("flatten");
        assert!(report.moved_vertices > 0);
        let after = positions(&mesh, &ids);
        // Both displaced vertices move closer to z=0 plane.
        assert!(
            after[1][2].abs() < before[1][2].abs(),
            "vertex 1 should move toward plane: before={} after={}",
            before[1][2],
            after[1][2]
        );
        assert!(
            after[4][2].abs() < before[4][2].abs(),
            "vertex 4 should move toward plane: before={} after={}",
            before[4][2],
            after[4][2]
        );
    }

    #[test]
    fn pinch_pulls_toward_center() {
        let (mut mesh, ids) = make_grid_mesh();
        let before = positions(&mesh, &ids);
        let brush = SculptBrush::new(SculptBrushKind::Pinch, [1.0, 0.5, 0.0], 2.0, 0.5);
        let report = apply_sculpt_brush(&mut mesh, &brush).expect("pinch");
        assert!(report.moved_vertices > 0);
        let after = positions(&mesh, &ids);
        // vertex [0,0,0] should move toward [1,0.5,0]
        assert!(after[0][0] > before[0][0]);
        assert!(after[0][1] > before[0][1]);
        // center vertex [1,0,0] moves toward [1,0.5,0] in y
        assert!(after[1][1] > before[1][1]);
    }

    #[test]
    fn symmetry_x_mirrors_effect() {
        // Symmetric mesh around x=0.
        let mut m = EditableMesh::new();
        let l = m
            .add_vertex(vertex([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]))
            .unwrap();
        let c = m
            .add_vertex(vertex([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]))
            .unwrap();
        let r = m
            .add_vertex(vertex([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]))
            .unwrap();
        let t = m
            .add_vertex(vertex([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]))
            .unwrap();
        m.add_face(vec![l, c, t]).unwrap();
        m.add_face(vec![c, r, t]).unwrap();

        let mut brush = SculptBrush::new(SculptBrushKind::Inflate, [1.0, 0.0, 0.0], 0.8, 1.0);
        brush.symmetry = SculptSymmetry::mirror_x();
        let report = apply_sculpt_brush(&mut m, &brush).expect("symmetry");
        assert!(report.moved_vertices >= 2);
        let lp = m.vertex(l).unwrap().position;
        let rp = m.vertex(r).unwrap().position;
        assert!(
            (lp[2] - rp[2]).abs() < 1e-5,
            "mirror z should match: {lp:?} {rp:?}"
        );
        assert!((lp[0] + rp[0]).abs() < 1e-5, "x should remain mirrored");
    }

    #[test]
    fn topology_and_indices_unchanged_and_normals_finite() {
        let (mut mesh, ids) = make_grid_mesh();
        let before_faces: Vec<_> = mesh
            .faces()
            .map(|(id, f)| (id, f.vertices().to_vec(), f.material_index()))
            .collect();
        let before_edge_count = mesh.edge_count();
        let mut brush = SculptBrush::new(SculptBrushKind::Draw, [0.5, 0.5, 0.0], 2.0, 0.3);
        brush.direction = Some([0.0, 0.0, 1.0]);
        apply_sculpt_brush(&mut mesh, &brush).expect("draw");
        let after_faces: Vec<_> = mesh
            .faces()
            .map(|(id, f)| (id, f.vertices().to_vec(), f.material_index()))
            .collect();
        assert_eq!(before_faces, after_faces);
        assert_eq!(before_edge_count, mesh.edge_count());
        assert_eq!(mesh.vertex_count(), ids.len());
        for (id, v) in mesh.vertices() {
            assert!(v.position.iter().all(|x| x.is_finite()), "pos finite {id}");
            if let Some(n) = v.normal {
                assert!(n.iter().all(|x| x.is_finite()), "normal finite {id}");
                let len = f64::from(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                assert!(len > 0.5, "normal length {len}");
            }
        }
    }

    #[test]
    fn deterministic_and_error_does_not_mutate() {
        let (mut mesh_a, _) = make_grid_mesh();
        let mut mesh_b = mesh_a.clone();
        let brush = SculptBrush::new(SculptBrushKind::Pinch, [0.5, 0.5, 0.0], 1.2, 0.4);
        let r1 = apply_sculpt_brush(&mut mesh_a, &brush).expect("a");
        let r2 = apply_sculpt_brush(&mut mesh_b, &brush).expect("b");
        assert_eq!(r1, r2);
        let pa: Vec<_> = mesh_a
            .vertices()
            .map(|(id, v)| (id, v.position, v.normal))
            .collect();
        let pb: Vec<_> = mesh_b
            .vertices()
            .map(|(id, v)| (id, v.position, v.normal))
            .collect();
        assert_eq!(pa, pb);

        // error path: invalid brush
        let snapshot = mesh_a.clone();
        let mut bad = brush.clone();
        bad.radius = f32::NAN;
        let err = apply_sculpt_brush(&mut mesh_a, &bad).unwrap_err();
        assert!(matches!(err, SculptError::InvalidParameter(_)));
        let pa2: Vec<_> = mesh_a
            .vertices()
            .map(|(id, v)| (id, v.position, v.normal))
            .collect();
        let ps: Vec<_> = snapshot
            .vertices()
            .map(|(id, v)| (id, v.position, v.normal))
            .collect();
        assert_eq!(pa2, ps);
    }

    #[test]
    fn empty_mesh_and_grab_requires_direction() {
        let mut empty = EditableMesh::new();
        let brush = SculptBrush::new(SculptBrushKind::Draw, [0.0; 3], 1.0, 1.0);
        let report = apply_sculpt_brush(&mut empty, &brush).expect("empty");
        assert_eq!(report.affected_vertices, 0);

        let (mut mesh, _) = make_grid_mesh();
        let grab = SculptBrush::new(SculptBrushKind::Grab, [0.0; 3], 1.0, 1.0);
        let err = apply_sculpt_brush(&mut mesh, &grab).unwrap_err();
        assert!(matches!(err, SculptError::InvalidParameter(_)));
    }
}
