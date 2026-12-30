//! Unified PGA-pose / CGA-geometry scene and query layer (T-090).
//!
//! Design (`ADR-016`, `GA_DIRECTIONS.md` §3.8):
//! - [`Motor`] (PGA3D) is the only source of truth for object pose.
//! - CGA3D is the geometry/query layer: shapes are embedded from local shape + pose on demand.
//! - No duplicated CGA pose is stored in scene objects.
//!
//! Hot-path contract: query methods do not allocate internally; callers may
//! provide reusable buffers. Ordering is deterministic (by `t`, then `GeometryId`).

use crate::cga::{
    embed_plane, embed_point, embed_sphere, extract_plane, ray_plane_intersection,
    ray_sphere_intersection, segment_plane_intersection, segment_sphere_intersection, CgaError,
    CgaRay, CgaSegment, RayPlaneHit, RaySphereHit, SegmentPlaneHit, SegmentSphereHit, CGA_EPSILON,
    CGA_RAY_T_EPSILON,
};
use crate::ga::{FrustumContainment, GaError, Motor, Pga3d, PgaFrustum};
use std::fmt;

/// Stable scene object identifier.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct GeometryId(pub u32);

/// Local (object-space) shape. World-space CGA geometry is derived on demand from pose + shape.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SceneShape {
    /// Local point at the origin (world position is `pose.apply_point([0,0,0])`).
    Point,
    /// Local sphere centered at the origin with `radius >= 0`.
    Sphere { radius: f32 },
    /// Local plane `normal . x = offset` in object space.
    Plane { normal: [f32; 3], offset: f32 },
}

/// Scene object with a single pose source of truth.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneObject {
    pub id: GeometryId,
    pub pose: Motor,
    pub shape: SceneShape,
}

/// Typed scene/query errors.
#[derive(Clone, Debug, PartialEq)]
pub enum SceneError {
    /// Duplicate object id.
    DuplicateId(GeometryId),
    /// Unknown object id.
    UnknownId(GeometryId),
    /// Pose is invalid/non-finite.
    InvalidPose,
    /// Shape is invalid (radius/normal/offset/non-finite).
    InvalidShape(&'static str),
    /// Query parameter is invalid (epsilon/radius/etc.).
    InvalidQuery(&'static str),
    /// CGA/GA computation failed.
    Geometry(String),
}

impl fmt::Display for SceneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateId(id) => write!(f, "дублирующийся GeometryId: {}", id.0),
            Self::UnknownId(id) => write!(f, "неизвестный GeometryId: {}", id.0),
            Self::InvalidPose => {
                f.write_str("некорректная поза Motor (ожидалась конечная SE(3)-поза)")
            }
            Self::InvalidShape(ctx) => write!(f, "некорректная локальная форма сцены: {ctx}"),
            Self::InvalidQuery(ctx) => write!(f, "некорректный параметр запроса: {ctx}"),
            Self::Geometry(msg) => write!(f, "ошибка геометрии CGA/GA: {msg}"),
        }
    }
}

impl std::error::Error for SceneError {}

impl From<CgaError> for SceneError {
    fn from(value: CgaError) -> Self {
        Self::Geometry(value.to_string())
    }
}

impl From<GaError> for SceneError {
    fn from(value: GaError) -> Self {
        Self::Geometry(value.to_string())
    }
}

fn ensure_finite(value: f32, _ctx: &'static str) -> Option<f32> {
    if value.is_finite() {
        Some(value)
    } else {
        None
    }
}

fn ensure_finite3(v: [f32; 3]) -> Option<[f32; 3]> {
    if v[0].is_finite() && v[1].is_finite() && v[2].is_finite() {
        Some(v)
    } else {
        None
    }
}

fn norm3(v: [f32; 3]) -> f32 {
    (f64::from(v[0]) * f64::from(v[0])
        + f64::from(v[1]) * f64::from(v[1])
        + f64::from(v[2]) * f64::from(v[2]))
    .sqrt() as f32
}

fn normalize3(v: [f32; 3], eps: f32) -> Option<[f32; 3]> {
    let n = norm3(v);
    if !n.is_finite() || n <= eps {
        None
    } else {
        Some([v[0] / n, v[1] / n, v[2] / n])
    }
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    (f64::from(a[0]) * f64::from(b[0])
        + f64::from(a[1]) * f64::from(b[1])
        + f64::from(a[2]) * f64::from(b[2])) as f32
}

fn validate_pose(pose: &Motor) -> Result<(), SceneError> {
    for &c in pose.coefficients() {
        if !c.is_finite() {
            return Err(SceneError::InvalidPose);
        }
    }
    // Ensure pose is usable as SE(3) source of truth.
    pose.apply_point([0.0, 0.0, 0.0])
        .map_err(|_| SceneError::InvalidPose)?;
    Ok(())
}

fn validate_shape(shape: &SceneShape) -> Result<(), SceneError> {
    match *shape {
        SceneShape::Point => Ok(()),
        SceneShape::Sphere { radius } => {
            if !radius.is_finite() || radius < 0.0 {
                return Err(SceneError::InvalidShape(
                    "радиус сферы должен быть конечным и >= 0",
                ));
            }
            Ok(())
        }
        SceneShape::Plane { normal, offset } => {
            ensure_finite3(normal)
                .ok_or(SceneError::InvalidShape("нормаль плоскости не конечна"))?;
            ensure_finite(offset, "offset")
                .ok_or(SceneError::InvalidShape("offset плоскости не конечен"))?;
            normalize3(normal, CGA_EPSILON)
                .ok_or(SceneError::InvalidShape("нормаль плоскости вырождена"))?;
            Ok(())
        }
    }
}

fn validate_epsilon(epsilon: f32) -> Result<(), SceneError> {
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(SceneError::InvalidQuery(
            "epsilon должен быть конечным и > 0",
        ));
    }
    Ok(())
}

/// Deterministic scene container. Insertion order is preserved.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Scene {
    objects: Vec<SceneObject>,
}

impl Scene {
    #[must_use]
    pub fn new() -> Self {
        Self {
            objects: Vec::new(),
        }
    }

    #[must_use]
    pub fn objects(&self) -> &[SceneObject] {
        &self.objects
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.objects.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.objects.is_empty()
    }

    pub fn get(&self, id: GeometryId) -> Option<&SceneObject> {
        self.objects.iter().find(|o| o.id == id)
    }

    fn ensure_unique_id(&self, id: GeometryId) -> Result<(), SceneError> {
        if self.objects.iter().any(|o| o.id == id) {
            return Err(SceneError::DuplicateId(id));
        }
        Ok(())
    }

    fn insert_validated(&mut self, object: SceneObject) -> Result<(), SceneError> {
        validate_pose(&object.pose)?;
        validate_shape(&object.shape)?;
        self.ensure_unique_id(object.id)?;
        // Mutate only after all checks pass.
        self.objects.push(object);
        Ok(())
    }

    pub fn add_point(&mut self, id: GeometryId, pose: Motor) -> Result<(), SceneError> {
        self.insert_validated(SceneObject {
            id,
            pose,
            shape: SceneShape::Point,
        })
    }

    pub fn add_sphere(
        &mut self,
        id: GeometryId,
        pose: Motor,
        radius: f32,
    ) -> Result<(), SceneError> {
        self.insert_validated(SceneObject {
            id,
            pose,
            shape: SceneShape::Sphere { radius },
        })
    }

    pub fn add_plane(
        &mut self,
        id: GeometryId,
        pose: Motor,
        normal: [f32; 3],
        offset: f32,
    ) -> Result<(), SceneError> {
        self.insert_validated(SceneObject {
            id,
            pose,
            shape: SceneShape::Plane { normal, offset },
        })
    }

    pub fn update_pose(&mut self, id: GeometryId, pose: Motor) -> Result<(), SceneError> {
        validate_pose(&pose)?;
        let Some(obj) = self.objects.iter_mut().find(|o| o.id == id) else {
            return Err(SceneError::UnknownId(id));
        };
        // Mutate only after validation.
        obj.pose = pose;
        Ok(())
    }

    pub fn remove(&mut self, id: GeometryId) -> Result<SceneObject, SceneError> {
        let Some(index) = self.objects.iter().position(|o| o.id == id) else {
            return Err(SceneError::UnknownId(id));
        };
        Ok(self.objects.remove(index))
    }

    /// Embeds an object into a CGA point (only for Point shape). Useful for tests/debug.
    pub fn embed_object_point(&self, id: GeometryId) -> Result<crate::ga::Cga3d, SceneError> {
        let obj = self.get(id).ok_or(SceneError::UnknownId(id))?;
        match obj.shape {
            SceneShape::Point => embed_point(&obj.pose, [0.0, 0.0, 0.0]).map_err(SceneError::from),
            _ => Err(SceneError::InvalidShape("объект не является точкой")),
        }
    }
}
// ---------- CgaFrustum ----------

#[derive(Clone, Copy, Debug, PartialEq)]
struct FrustumPlane {
    normal: [f32; 3], // unit inward normal
    d: f32,           // PGA convention: n.x + d >= -eps is inside
}

fn pga_plane_to_normal_d(plane: &Pga3d) -> Result<FrustumPlane, SceneError> {
    let c = plane.coefficients();
    let normal = [c[1], c[2], c[4]];
    let d = c[8];
    if !normal[0].is_finite() || !normal[1].is_finite() || !normal[2].is_finite() || !d.is_finite()
    {
        return Err(SceneError::InvalidShape("плоскость фрустума не конечна"));
    }
    let n = normalize3(normal, CGA_EPSILON).ok_or(SceneError::InvalidShape(
        "нормаль плоскости фрустума вырождена",
    ))?;
    let len = norm3(normal);
    Ok(FrustumPlane {
        normal: n,
        d: d / len,
    })
}

fn cga_plane_to_normal_d(plane: &crate::ga::Cga3d) -> Result<FrustumPlane, SceneError> {
    let (normal, offset) = extract_plane(plane).map_err(SceneError::from)?; // n.x = offset
    let n = normalize3(normal, CGA_EPSILON).ok_or(SceneError::InvalidShape(
        "нормаль CGA-плоскости фрустума вырождена",
    ))?;
    let offset = ensure_finite(offset, "offset").ok_or(SceneError::InvalidShape(
        "offset CGA-плоскости фрустума не конечен",
    ))?;
    // n.x = offset  <=> n.x + (-offset) = 0 (PGA convention)
    Ok(FrustumPlane {
        normal: n,
        d: -offset,
    })
}

/// CGA-backed frustum with PGA-equivalent containment semantics.
///
/// Planes are stored as inward unit normals in PGA signed-distance convention
/// (`n . p + d >= -epsilon` means inside). This keeps parity with
/// [`PgaFrustum`].
#[derive(Clone, Debug, PartialEq)]
pub struct CgaFrustum {
    planes: [FrustumPlane; 6],
}

impl CgaFrustum {
    /// Builds a frustum from 6 CGA plane multivectors in canonical order
    /// `[near, far, left, right, bottom, top]`.
    pub fn from_cga_planes(planes: [crate::ga::Cga3d; 6]) -> Result<Self, SceneError> {
        let mut out = [FrustumPlane {
            normal: [0.0, 0.0, 1.0],
            d: 0.0,
        }; 6];
        let mut i = 0usize;
        while i < 6 {
            out[i] = cga_plane_to_normal_d(&planes[i])?;
            i += 1;
        }
        Ok(Self { planes: out })
    }

    /// Builds a frustum from 6 pose-transformed local planes (Motor-pose + local plane).
    /// Each entry is `(pose, local_normal, local_offset)` with local equation
    /// `local_normal . x = local_offset`. The transformed world plane is used.
    pub fn from_motor_planes(specs: [(Motor, [f32; 3], f32); 6]) -> Result<Self, SceneError> {
        let mut out = [FrustumPlane {
            normal: [0.0, 0.0, 1.0],
            d: 0.0,
        }; 6];
        let mut i = 0usize;
        while i < 6 {
            let (pose, normal, offset) = specs[i];
            validate_pose(&pose)?;
            let pl = embed_plane(&pose, normal, offset).map_err(SceneError::from)?;
            out[i] = cga_plane_to_normal_d(&pl)?;
            i += 1;
        }
        Ok(Self { planes: out })
    }

    /// Builds a frustum from an existing [`PgaFrustum`], preserving semantics.
    pub fn from_pga_frustum(frustum: &PgaFrustum) -> Result<Self, SceneError> {
        let src = frustum.planes();
        let mut out = [FrustumPlane {
            normal: [0.0, 0.0, 1.0],
            d: 0.0,
        }; 6];
        let mut i = 0usize;
        while i < 6 {
            out[i] = pga_plane_to_normal_d(&src[i])?;
            i += 1;
        }
        Ok(Self { planes: out })
    }

    fn signed_distance(&self, plane_index: usize, point: [f32; 3]) -> f32 {
        let p = self.planes[plane_index];
        dot3(p.normal, point) + p.d
    }

    /// Classifies a point against the frustum (same semantics as `PgaFrustum::contains_point`).
    pub fn classify_point(
        &self,
        point: [f32; 3],
        epsilon: f32,
    ) -> Result<FrustumContainment, SceneError> {
        validate_epsilon(epsilon)?;
        ensure_finite3(point).ok_or(SceneError::InvalidQuery("точка не конечна"))?;
        let mut i = 0usize;
        while i < 6 {
            let d = self.signed_distance(i, point);
            if !d.is_finite() {
                return Err(SceneError::InvalidQuery(
                    "не удалось вычислить расстояние до плоскости",
                ));
            }
            if d < -epsilon {
                return Ok(FrustumContainment::Outside);
            }
            i += 1;
        }
        Ok(FrustumContainment::Inside)
    }

    /// Classifies a sphere against the frustum (same semantics as `PgaFrustum::classify_sphere`).
    pub fn classify_sphere(
        &self,
        center: [f32; 3],
        radius: f32,
        epsilon: f32,
    ) -> Result<FrustumContainment, SceneError> {
        validate_epsilon(epsilon)?;
        ensure_finite3(center).ok_or(SceneError::InvalidQuery("центр сферы не конечен"))?;
        if !radius.is_finite() || radius < 0.0 {
            return Err(SceneError::InvalidQuery(
                "радиус сферы должен быть конечным и >= 0",
            ));
        }
        let mut fully_inside = true;
        let mut i = 0usize;
        while i < 6 {
            let d = self.signed_distance(i, center);
            if !d.is_finite() {
                return Err(SceneError::InvalidQuery(
                    "не удалось вычислить расстояние до плоскости",
                ));
            }
            if d < -radius - epsilon {
                return Ok(FrustumContainment::Outside);
            }
            if d < radius - epsilon {
                fully_inside = false;
            }
            i += 1;
        }
        Ok(if fully_inside {
            FrustumContainment::Inside
        } else {
            FrustumContainment::Intersecting
        })
    }

    /// Returns `true` when a sphere is not fully outside the frustum.
    pub fn intersects(
        &self,
        center: [f32; 3],
        radius: f32,
        epsilon: f32,
    ) -> Result<bool, SceneError> {
        Ok(self.classify_sphere(center, radius, epsilon)? != FrustumContainment::Outside)
    }
}

// ---------- SceneQuery ----------

/// A deterministic intersection hit in world space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneHit {
    pub id: GeometryId,
    pub t: f32,
    pub point: [f32; 3],
    pub normal: [f32; 3],
}

fn push_hit_best(best: &mut Option<SceneHit>, candidate: SceneHit) {
    let replace = match best {
        None => true,
        Some(cur) => {
            candidate.t < cur.t - CGA_RAY_T_EPSILON
                || ((candidate.t - cur.t).abs() <= CGA_RAY_T_EPSILON && candidate.id < cur.id)
        }
    };
    if replace {
        *best = Some(candidate);
    }
}

fn sort_hits(hits: &mut [SceneHit]) {
    hits.sort_by(|a, b| {
        let ta = if a.t.is_finite() { a.t } else { f32::INFINITY };
        let tb = if b.t.is_finite() { b.t } else { f32::INFINITY };
        ta.partial_cmp(&tb)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.id.cmp(&b.id))
    });
}

fn ray_hits_sphere(
    id: GeometryId,
    pose: &Motor,
    radius: f32,
    ray: &CgaRay,
    out: &mut Vec<SceneHit>,
) -> Result<(), SceneError> {
    let world_sphere = embed_sphere(pose, [0.0, 0.0, 0.0], radius).map_err(SceneError::from)?;
    match ray_sphere_intersection(ray, &world_sphere).map_err(SceneError::from)? {
        RaySphereHit::Miss => {}
        RaySphereHit::Tangent(h) | RaySphereHit::Hit(h) => out.push(SceneHit {
            id,
            t: h.t,
            point: h.point,
            normal: h.normal,
        }),
        RaySphereHit::Secant { near, far } => {
            out.push(SceneHit {
                id,
                t: near.t,
                point: near.point,
                normal: near.normal,
            });
            out.push(SceneHit {
                id,
                t: far.t,
                point: far.point,
                normal: far.normal,
            });
        }
    }
    Ok(())
}

fn ray_hit_plane(
    id: GeometryId,
    pose: &Motor,
    normal: [f32; 3],
    offset: f32,
    ray: &CgaRay,
) -> Result<Option<SceneHit>, SceneError> {
    let world_plane = embed_plane(pose, normal, offset).map_err(SceneError::from)?;
    let hit: Option<RayPlaneHit> =
        ray_plane_intersection(ray, &world_plane).map_err(SceneError::from)?;
    Ok(hit.map(|h| SceneHit {
        id,
        t: h.t,
        point: h.point,
        normal: h.normal,
    }))
}

fn segment_hits_sphere(
    id: GeometryId,
    pose: &Motor,
    radius: f32,
    segment: &CgaSegment,
    out: &mut Vec<SceneHit>,
) -> Result<(), SceneError> {
    let world_sphere = embed_sphere(pose, [0.0, 0.0, 0.0], radius).map_err(SceneError::from)?;
    match segment_sphere_intersection(segment, &world_sphere).map_err(SceneError::from)? {
        SegmentSphereHit::Miss => {}
        SegmentSphereHit::Tangent(h) | SegmentSphereHit::Hit(h) => out.push(SceneHit {
            id,
            t: h.t,
            point: h.point,
            normal: h.normal,
        }),
        SegmentSphereHit::Secant { near, far } => {
            out.push(SceneHit {
                id,
                t: near.t,
                point: near.point,
                normal: near.normal,
            });
            out.push(SceneHit {
                id,
                t: far.t,
                point: far.point,
                normal: far.normal,
            });
        }
    }
    Ok(())
}

fn segment_hit_plane(
    id: GeometryId,
    pose: &Motor,
    normal: [f32; 3],
    offset: f32,
    segment: &CgaSegment,
) -> Result<Option<SceneHit>, SceneError> {
    let world_plane = embed_plane(pose, normal, offset).map_err(SceneError::from)?;
    let hit: Option<SegmentPlaneHit> =
        segment_plane_intersection(segment, &world_plane).map_err(SceneError::from)?;
    Ok(hit.map(|h| SceneHit {
        id,
        t: h.t,
        point: h.point,
        normal: h.normal,
    }))
}

fn point_in_world_sphere(pose: &Motor, radius: f32, point: [f32; 3]) -> Result<bool, SceneError> {
    let center = pose
        .apply_point([0.0, 0.0, 0.0])
        .map_err(SceneError::from)?;
    let d2 = {
        let dx = f64::from(point[0]) - f64::from(center[0]);
        let dy = f64::from(point[1]) - f64::from(center[1]);
        let dz = f64::from(point[2]) - f64::from(center[2]);
        dx * dx + dy * dy + dz * dz
    };
    let r = f64::from(radius);
    Ok(d2 <= r * r + f64::from(CGA_EPSILON))
}

/// Read-only query facade over a [`Scene`].
///
/// Methods are deterministic and do not mutate the scene. `nearest_hit`/`any_hit`/
/// `occluded` scan without allocating result vectors.
#[derive(Clone, Copy, Debug)]
pub struct SceneQuery<'a> {
    scene: &'a Scene,
}

impl<'a> SceneQuery<'a> {
    #[must_use]
    pub fn new(scene: &'a Scene) -> Self {
        Self { scene }
    }

    /// Collects all forward ray hits and sorts them by `(t, GeometryId)`.
    pub fn ray_intersect(&self, ray: &CgaRay) -> Result<Vec<SceneHit>, SceneError> {
        let mut hits = Vec::new();
        self.ray_intersect_into(ray, &mut hits)?;
        Ok(hits)
    }

    /// Collects all forward ray hits into `out` (cleared first), sorted by `(t, GeometryId)`.
    pub fn ray_intersect_into(
        &self,
        ray: &CgaRay,
        out: &mut Vec<SceneHit>,
    ) -> Result<(), SceneError> {
        out.clear();
        for obj in self.scene.objects() {
            match obj.shape {
                SceneShape::Point => {
                    // Points have no surface volume; no ray-surface intersection.
                }
                SceneShape::Sphere { radius } => {
                    ray_hits_sphere(obj.id, &obj.pose, radius, ray, out)?;
                }
                SceneShape::Plane { normal, offset } => {
                    if let Some(hit) = ray_hit_plane(obj.id, &obj.pose, normal, offset, ray)? {
                        out.push(hit);
                    }
                }
            }
        }
        sort_hits(out);
        Ok(())
    }

    /// Collects all segment hits (`t in [0,1]`) and sorts them by `(t, GeometryId)`.
    pub fn segment_intersect(&self, segment: &CgaSegment) -> Result<Vec<SceneHit>, SceneError> {
        let mut hits = Vec::new();
        self.segment_intersect_into(segment, &mut hits)?;
        Ok(hits)
    }

    /// Collects all segment hits into `out` (cleared first), sorted by `(t, GeometryId)`.
    pub fn segment_intersect_into(
        &self,
        segment: &CgaSegment,
        out: &mut Vec<SceneHit>,
    ) -> Result<(), SceneError> {
        out.clear();
        for obj in self.scene.objects() {
            match obj.shape {
                SceneShape::Point => {}
                SceneShape::Sphere { radius } => {
                    segment_hits_sphere(obj.id, &obj.pose, radius, segment, out)?;
                }
                SceneShape::Plane { normal, offset } => {
                    if let Some(hit) =
                        segment_hit_plane(obj.id, &obj.pose, normal, offset, segment)?
                    {
                        out.push(hit);
                    }
                }
            }
        }
        sort_hits(out);
        Ok(())
    }

    /// Nearest forward ray hit, or `None`.
    pub fn nearest_hit(&self, ray: &CgaRay) -> Result<Option<SceneHit>, SceneError> {
        let mut best: Option<SceneHit> = None;
        for obj in self.scene.objects() {
            match obj.shape {
                SceneShape::Point => {}
                SceneShape::Sphere { radius } => {
                    let world_sphere = embed_sphere(&obj.pose, [0.0, 0.0, 0.0], radius)
                        .map_err(SceneError::from)?;
                    match ray_sphere_intersection(ray, &world_sphere).map_err(SceneError::from)? {
                        RaySphereHit::Miss => {}
                        RaySphereHit::Tangent(h) | RaySphereHit::Hit(h) => {
                            push_hit_best(
                                &mut best,
                                SceneHit {
                                    id: obj.id,
                                    t: h.t,
                                    point: h.point,
                                    normal: h.normal,
                                },
                            );
                        }
                        RaySphereHit::Secant { near, far } => {
                            push_hit_best(
                                &mut best,
                                SceneHit {
                                    id: obj.id,
                                    t: near.t,
                                    point: near.point,
                                    normal: near.normal,
                                },
                            );
                            push_hit_best(
                                &mut best,
                                SceneHit {
                                    id: obj.id,
                                    t: far.t,
                                    point: far.point,
                                    normal: far.normal,
                                },
                            );
                        }
                    }
                }
                SceneShape::Plane { normal, offset } => {
                    if let Some(h) = ray_hit_plane(obj.id, &obj.pose, normal, offset, ray)? {
                        push_hit_best(&mut best, h);
                    }
                }
            }
        }
        Ok(best)
    }

    /// Any forward ray hit (first found by deterministic scan; does not allocate).
    pub fn any_hit(&self, ray: &CgaRay) -> Result<Option<SceneHit>, SceneError> {
        for obj in self.scene.objects() {
            match obj.shape {
                SceneShape::Point => {}
                SceneShape::Sphere { radius } => {
                    let world_sphere = embed_sphere(&obj.pose, [0.0, 0.0, 0.0], radius)
                        .map_err(SceneError::from)?;
                    match ray_sphere_intersection(ray, &world_sphere).map_err(SceneError::from)? {
                        RaySphereHit::Miss => {}
                        RaySphereHit::Tangent(h) | RaySphereHit::Hit(h) => {
                            return Ok(Some(SceneHit {
                                id: obj.id,
                                t: h.t,
                                point: h.point,
                                normal: h.normal,
                            }));
                        }
                        RaySphereHit::Secant { near, .. } => {
                            return Ok(Some(SceneHit {
                                id: obj.id,
                                t: near.t,
                                point: near.point,
                                normal: near.normal,
                            }));
                        }
                    }
                }
                SceneShape::Plane { normal, offset } => {
                    if let Some(h) = ray_hit_plane(obj.id, &obj.pose, normal, offset, ray)? {
                        return Ok(Some(h));
                    }
                }
            }
        }
        Ok(None)
    }

    /// Returns `true` if any forward ray hit exists (occlusion query).
    pub fn occluded(&self, ray: &CgaRay) -> Result<bool, SceneError> {
        Ok(self.any_hit(ray)?.is_some())
    }

    /// Segment occlusion: `true` if any hit exists in [0,1].
    pub fn occluded_segment(&self, segment: &CgaSegment) -> Result<bool, SceneError> {
        for obj in self.scene.objects() {
            match obj.shape {
                SceneShape::Point => {}
                SceneShape::Sphere { radius } => {
                    let world_sphere = embed_sphere(&obj.pose, [0.0, 0.0, 0.0], radius)
                        .map_err(SceneError::from)?;
                    let hit = segment_sphere_intersection(segment, &world_sphere)
                        .map_err(SceneError::from)?;
                    if !matches!(hit, SegmentSphereHit::Miss) {
                        return Ok(true);
                    }
                }
                SceneShape::Plane { normal, offset } => {
                    if segment_hit_plane(obj.id, &obj.pose, normal, offset, segment)?.is_some() {
                        return Ok(true);
                    }
                }
            }
        }
        Ok(false)
    }

    /// Frustum query: returns ids of objects not classified as Outside.
    /// Points/spheres are classified precisely; planes are conservatively included
    /// (infinite extent) unless fully outside cannot be proven by a bounded proxy,
    /// so planes are reported as Intersecting/Inside by conservative policy.
    pub fn query_frustum(
        &self,
        frustum: &CgaFrustum,
        epsilon: f32,
    ) -> Result<Vec<(GeometryId, FrustumContainment)>, SceneError> {
        validate_epsilon(epsilon)?;
        let mut out = Vec::new();
        for obj in self.scene.objects() {
            let containment = match obj.shape {
                SceneShape::Point => {
                    let world = obj
                        .pose
                        .apply_point([0.0, 0.0, 0.0])
                        .map_err(SceneError::from)?;
                    frustum.classify_point(world, epsilon)?
                }
                SceneShape::Sphere { radius } => {
                    let center = obj
                        .pose
                        .apply_point([0.0, 0.0, 0.0])
                        .map_err(SceneError::from)?;
                    frustum.classify_sphere(center, radius, epsilon)?
                }
                SceneShape::Plane { .. } => {
                    // Infinite plane: conservative classification (may intersect frustum).
                    // A more precise test would clip; this keeps deterministic/no false Outside.
                    FrustumContainment::Intersecting
                }
            };
            if containment != FrustumContainment::Outside {
                out.push((obj.id, containment));
            }
        }
        Ok(out)
    }

    /// Sphere overlap test against scene sphere objects (world-space). Returns ids.
    pub fn sphere_overlap(
        &self,
        center: [f32; 3],
        radius: f32,
    ) -> Result<Vec<GeometryId>, SceneError> {
        ensure_finite3(center).ok_or(SceneError::InvalidQuery("центр запроса не конечен"))?;
        if !radius.is_finite() || radius < 0.0 {
            return Err(SceneError::InvalidQuery(
                "радиус запроса должен быть конечным и >= 0",
            ));
        }
        let mut out = Vec::new();
        for obj in self.scene.objects() {
            if let SceneShape::Sphere { radius: r } = obj.shape {
                let c = obj
                    .pose
                    .apply_point([0.0, 0.0, 0.0])
                    .map_err(SceneError::from)?;
                let d2 = {
                    let dx = f64::from(center[0]) - f64::from(c[0]);
                    let dy = f64::from(center[1]) - f64::from(c[1]);
                    let dz = f64::from(center[2]) - f64::from(c[2]);
                    dx * dx + dy * dy + dz * dz
                };
                let rr = f64::from(radius) + f64::from(r);
                if d2 <= rr * rr + f64::from(CGA_EPSILON) {
                    out.push(obj.id);
                }
            }
        }
        Ok(out)
    }

    /// Point-in-sphere test against scene sphere objects (world-space). Returns ids.
    pub fn point_in_sphere(&self, point: [f32; 3]) -> Result<Vec<GeometryId>, SceneError> {
        ensure_finite3(point).ok_or(SceneError::InvalidQuery("точка запроса не конечна"))?;
        let mut out = Vec::new();
        for obj in self.scene.objects() {
            if let SceneShape::Sphere { radius } = obj.shape {
                if point_in_world_sphere(&obj.pose, radius, point)? {
                    out.push(obj.id);
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cga::{CgaRay, CgaSegment};
    use crate::ga::{FrustumContainment, Motor, Pga3d, PgaFrustum};

    fn assert_vec3_close(actual: [f32; 3], expected: [f32; 3], eps: f32) {
        for i in 0..3 {
            assert!(
                (actual[i] - expected[i]).abs() <= eps,
                "idx={i} actual={actual:?} expected={expected:?}"
            );
        }
    }

    fn pga_plane(a: f32, b: f32, c: f32, d: f32) -> Pga3d {
        // plane a*x+b*y+c*z+d = 0 => a*e1+b*e2+c*e3+d*e0
        let mut coeffs = [0.0f32; 16];
        coeffs[1] = a;
        coeffs[2] = b;
        coeffs[4] = c;
        coeffs[8] = d;
        Pga3d::from_coefficients(coeffs).expect("plane coeffs")
    }

    fn unit_box_frustum() -> PgaFrustum {
        // Inside: -1 <= x <= 1, -1 <= y <= 1, -1 <= z <= 1
        // normals inward
        let left = pga_plane(1.0, 0.0, 0.0, 1.0); // x + 1 >= 0
        let right = pga_plane(-1.0, 0.0, 0.0, 1.0); // -x + 1 >= 0
        let bottom = pga_plane(0.0, 1.0, 0.0, 1.0); // y + 1 >= 0
        let top = pga_plane(0.0, -1.0, 0.0, 1.0); // -y + 1 >= 0
        let near = pga_plane(0.0, 0.0, 1.0, 1.0); // z + 1 >= 0
        let far = pga_plane(0.0, 0.0, -1.0, 1.0); // -z + 1 >= 0
        PgaFrustum::from_planes([near, far, left, right, bottom, top])
    }

    #[test]
    fn scene_add_update_remove_and_duplicates() {
        let mut scene = Scene::new();
        let pose = Motor::identity();
        scene.add_point(GeometryId(1), pose).expect("add point");
        scene
            .add_sphere(GeometryId(2), pose, 1.0)
            .expect("add sphere");
        scene
            .add_plane(GeometryId(3), pose, [0.0, 1.0, 0.0], 0.0)
            .expect("add plane");
        assert_eq!(scene.len(), 3);
        assert_eq!(scene.objects()[0].id, GeometryId(1));
        assert_eq!(scene.objects()[1].id, GeometryId(2));
        assert_eq!(scene.objects()[2].id, GeometryId(3));

        let dup = scene.add_point(GeometryId(2), pose);
        assert!(matches!(dup, Err(SceneError::DuplicateId(GeometryId(2)))));
        assert_eq!(scene.len(), 3); // no partial mutation

        let bad = scene.add_sphere(GeometryId(4), pose, -1.0);
        assert!(matches!(bad, Err(SceneError::InvalidShape(_))));
        assert_eq!(scene.len(), 3);

        let new_pose = Motor::translation(1.0, 2.0, 3.0).expect("tr");
        scene.update_pose(GeometryId(2), new_pose).expect("update");
        let obj = scene.get(GeometryId(2)).expect("get");
        let p = obj.pose.apply_point([0.0, 0.0, 0.0]).expect("apply");
        assert_vec3_close(p, [1.0, 2.0, 3.0], 1e-5);

        let unknown = scene.update_pose(GeometryId(99), pose);
        assert!(matches!(
            unknown,
            Err(SceneError::UnknownId(GeometryId(99)))
        ));

        let removed = scene.remove(GeometryId(1)).expect("remove");
        assert_eq!(removed.id, GeometryId(1));
        assert_eq!(scene.len(), 2);
        assert!(scene.get(GeometryId(1)).is_none());
        assert!(matches!(
            scene.remove(GeometryId(1)),
            Err(SceneError::UnknownId(_))
        ));
    }

    #[test]
    fn scene_rejects_invalid_pose_and_plane() {
        let mut scene = Scene::new();
        let bad_pose = Motor::from_coefficients([f32::NAN; 16]);
        assert!(bad_pose.is_err());
        // A valid motor is required; use identity for shape validation tests.
        let pose = Motor::identity();
        assert!(matches!(
            scene.add_plane(GeometryId(1), pose, [0.0, 0.0, 0.0], 0.0),
            Err(SceneError::InvalidShape(_))
        ));
        assert!(matches!(
            scene.add_plane(GeometryId(1), pose, [f32::NAN, 0.0, 0.0], 0.0),
            Err(SceneError::InvalidShape(_))
        ));
        assert!(scene.is_empty());
    }

    #[test]
    fn ray_hits_sphere_transformed_pose_and_miss() {
        let mut scene = Scene::new();
        let pose = Motor::translation(5.0, 0.0, 0.0).expect("pose");
        scene.add_sphere(GeometryId(10), pose, 1.0).expect("add");
        let q = SceneQuery::new(&scene);

        let ray = CgaRay::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]).expect("ray");
        let hits = q.ray_intersect(&ray).expect("hits");
        assert_eq!(hits.len(), 2); // secant: near and far
        assert_eq!(hits[0].id, GeometryId(10));
        assert!((hits[0].t - 4.0).abs() <= 1e-4);
        assert!((hits[1].t - 6.0).abs() <= 1e-4);
        assert_vec3_close(hits[0].point, [4.0, 0.0, 0.0], 1e-4);
        assert_vec3_close(hits[1].point, [6.0, 0.0, 0.0], 1e-4);

        let miss_ray = CgaRay::new([0.0, 2.0, 0.0], [1.0, 0.0, 0.0]).expect("ray");
        let miss = q.ray_intersect(&miss_ray).expect("miss");
        assert!(miss.is_empty());
        assert!(!q.occluded(&miss_ray).expect("occluded"));
    }

    #[test]
    fn ray_tangent_and_inside_sphere() {
        let mut scene = Scene::new();
        scene
            .add_sphere(GeometryId(1), Motor::identity(), 1.0)
            .expect("add");
        let q = SceneQuery::new(&scene);

        // Tangent at (0,1,0) moving along +X.
        let tangent = CgaRay::new([-1.0, 1.0, 0.0], [1.0, 0.0, 0.0]).expect("ray");
        let hits = q.ray_intersect(&tangent).expect("hits");
        assert_eq!(hits.len(), 1);
        assert!((hits[0].t - 1.0).abs() <= 1e-3);
        assert_vec3_close(hits[0].point, [0.0, 1.0, 0.0], 1e-3);

        // Origin inside sphere: forward hit is exit.
        let inside = CgaRay::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]).expect("ray");
        let hits = q.ray_intersect(&inside).expect("hits");
        assert_eq!(hits.len(), 1);
        assert!((hits[0].t - 1.0).abs() <= 1e-4);
        assert_vec3_close(hits[0].point, [1.0, 0.0, 0.0], 1e-4);
    }

    #[test]
    fn ray_plane_parallel_and_transformed_pose() {
        let mut scene = Scene::new();
        // Plane y = 0 in local space, moved up by 2.
        let pose = Motor::translation(0.0, 2.0, 0.0).expect("pose");
        scene
            .add_plane(GeometryId(7), pose, [0.0, 1.0, 0.0], 0.0)
            .expect("add");
        let q = SceneQuery::new(&scene);

        let parallel = CgaRay::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]).expect("ray");
        assert!(q.ray_intersect(&parallel).expect("hits").is_empty());

        let down = CgaRay::new([0.0, 5.0, 0.0], [0.0, -1.0, 0.0]).expect("ray");
        let hits = q.ray_intersect(&down).expect("hits");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, GeometryId(7));
        assert!((hits[0].t - 3.0).abs() <= 1e-4);
        assert_vec3_close(hits[0].point, [0.0, 2.0, 0.0], 1e-4);
        assert_vec3_close(hits[0].normal, [0.0, 1.0, 0.0], 1e-3);
    }

    #[test]
    fn segment_boundary_and_occluded() {
        let mut scene = Scene::new();
        scene
            .add_sphere(GeometryId(1), Motor::identity(), 1.0)
            .expect("add");
        let q = SceneQuery::new(&scene);

        let seg = CgaSegment::new([-2.0, 0.0, 0.0], [2.0, 0.0, 0.0]).expect("seg");
        let hits = q.segment_intersect(&seg).expect("hits");
        assert_eq!(hits.len(), 2);
        assert!((hits[0].t - 0.25).abs() <= 1e-4); // -1
        assert!((hits[1].t - 0.75).abs() <= 1e-4); // +1
        assert!(q.occluded_segment(&seg).expect("occ"));

        // Boundary: starts exactly on surface and goes outward.
        let boundary = CgaSegment::new([1.0, 0.0, 0.0], [2.0, 0.0, 0.0]).expect("seg");
        let bhits = q.segment_intersect(&boundary).expect("hits");
        assert!(!bhits.is_empty());
        assert!(bhits[0].t.abs() <= 1e-3 || (bhits[0].t - 0.0).abs() <= 1e-3);

        let miss = CgaSegment::new([2.0, 2.0, 0.0], [3.0, 2.0, 0.0]).expect("seg");
        assert!(q.segment_intersect(&miss).expect("hits").is_empty());
        assert!(!q.occluded_segment(&miss).expect("occ"));
    }

    #[test]
    fn deterministic_sort_ties_by_id() {
        let mut scene = Scene::new();
        // Two spheres at same position/radius -> same hit t; ids differ.
        scene
            .add_sphere(GeometryId(20), Motor::identity(), 1.0)
            .expect("add");
        scene
            .add_sphere(GeometryId(10), Motor::identity(), 1.0)
            .expect("add");
        let q = SceneQuery::new(&scene);
        let ray = CgaRay::new([-2.0, 0.0, 0.0], [1.0, 0.0, 0.0]).expect("ray");
        let hits = q.ray_intersect(&ray).expect("hits");
        assert!(hits.len() >= 2);
        // Same t => smaller id first
        assert!(hits[0].id <= hits[1].id);
        // Repeatability
        let hits2 = q.ray_intersect(&ray).expect("hits2");
        assert_eq!(hits, hits2);
    }

    #[test]
    fn frustum_parity_with_pga_frustum() {
        let pga = unit_box_frustum();
        let cga = CgaFrustum::from_pga_frustum(&pga).expect("cga frustum");
        let eps = 1e-5f32;
        let points = [
            [0.0, 0.0, 0.0],     // inside
            [1.0, 0.0, 0.0],     // on boundary
            [1.00001, 0.0, 0.0], // just outside
            [-1.0, -1.0, -1.0],  // corner on boundary
            [2.0, 0.0, 0.0],     // outside
        ];
        for pnt in points {
            let pga_inside = pga.contains_point(pnt, eps).expect("pga contains");
            let cga_class = cga.classify_point(pnt, eps).expect("cga classify");
            let cga_inside = cga_class != FrustumContainment::Outside;
            assert_eq!(pga_inside, cga_inside, "point {pnt:?}");
            // full class parity where PGA gives boolean-inside: if PGA says inside/on, CGA must be Inside.
            if pga_inside {
                assert_eq!(cga_class, FrustumContainment::Inside, "point {pnt:?}");
            }
        }

        let spheres = [
            ([0.0, 0.0, 0.0], 0.2f32),
            ([0.9, 0.0, 0.0], 0.2f32), // intersects boundary
            ([2.0, 0.0, 0.0], 0.2f32), // outside
            ([0.0, 0.0, 0.0], 2.0f32), // intersects all
        ];
        for (center, radius) in spheres {
            let pga_c = pga.classify_sphere(center, radius, eps).expect("pga");
            let cga_c = cga.classify_sphere(center, radius, eps).expect("cga");
            assert_eq!(pga_c, cga_c, "sphere center={center:?} r={radius}");
            assert_eq!(
                pga.intersects_sphere(center, radius, eps)
                    .expect("pga intersects"),
                cga.intersects(center, radius, eps).expect("cga intersects")
            );
        }
    }

    #[test]
    fn query_frustum_point_and_sphere() {
        let pga = unit_box_frustum();
        let frustum = CgaFrustum::from_pga_frustum(&pga).expect("frustum");
        let mut scene = Scene::new();
        scene
            .add_point(GeometryId(1), Motor::translation(0.0, 0.0, 0.0).expect("t"))
            .expect("add");
        scene
            .add_point(GeometryId(2), Motor::translation(5.0, 0.0, 0.0).expect("t"))
            .expect("add");
        scene
            .add_sphere(
                GeometryId(3),
                Motor::translation(0.5, 0.0, 0.0).expect("t"),
                0.2,
            )
            .expect("add");
        scene
            .add_sphere(
                GeometryId(4),
                Motor::translation(3.0, 0.0, 0.0).expect("t"),
                0.2,
            )
            .expect("add");
        let q = SceneQuery::new(&scene);
        let res = q.query_frustum(&frustum, 1e-5).expect("query");
        let ids: Vec<GeometryId> = res.iter().map(|(id, _)| *id).collect();
        assert!(ids.contains(&GeometryId(1)));
        assert!(ids.contains(&GeometryId(3)));
        assert!(!ids.contains(&GeometryId(2)));
        assert!(!ids.contains(&GeometryId(4)));
    }

    #[test]
    fn sphere_overlap_and_point_in_sphere_queries() {
        let mut scene = Scene::new();
        scene
            .add_sphere(
                GeometryId(1),
                Motor::translation(0.0, 0.0, 0.0).expect("t"),
                1.0,
            )
            .expect("add");
        scene
            .add_sphere(
                GeometryId(2),
                Motor::translation(5.0, 0.0, 0.0).expect("t"),
                1.0,
            )
            .expect("add");
        let q = SceneQuery::new(&scene);
        let overlaps = q.sphere_overlap([0.5, 0.0, 0.0], 0.1).expect("overlap");
        assert_eq!(overlaps, vec![GeometryId(1)]);
        let inside = q.point_in_sphere([0.2, 0.0, 0.0]).expect("inside");
        assert_eq!(inside, vec![GeometryId(1)]);
        let outside = q.point_in_sphere([3.0, 0.0, 0.0]).expect("outside");
        assert!(outside.is_empty());
    }
}
