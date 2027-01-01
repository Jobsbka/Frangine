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
    Sphere {
        /// Sphere radius in metres (non-negative).
        radius: f32,
    },
    /// Local plane `normal . x = offset` in object space.
    Plane {
        /// Plane normal (normalized on validation).
        normal: [f32; 3],
        /// Signed plane offset.
        offset: f32,
    },
}

/// Scene object with a single pose source of truth.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneObject {
    /// Unique object identifier within the scene.
    pub id: GeometryId,
    /// Object-to-world rigid pose motor.
    pub pose: Motor,
    /// Local shape placed by the pose.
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

fn dot3_f64(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3_f64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn to_f64_triple(value: [f32; 3]) -> [f64; 3] {
    [
        f64::from(value[0]),
        f64::from(value[1]),
        f64::from(value[2]),
    ]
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
    /// Create an empty scene.
    pub fn new() -> Self {
        Self {
            objects: Vec::new(),
        }
    }

    #[must_use]
    /// Return all scene objects in insertion order.
    pub fn objects(&self) -> &[SceneObject] {
        &self.objects
    }

    #[must_use]
    /// Number of scene objects.
    pub fn len(&self) -> usize {
        self.objects.len()
    }

    #[must_use]
    /// Whether the scene has no objects.
    pub fn is_empty(&self) -> bool {
        self.objects.is_empty()
    }

    /// Look up a scene object by identifier.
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

    /// Insert a validated point object with a unique identifier.
    pub fn add_point(&mut self, id: GeometryId, pose: Motor) -> Result<(), SceneError> {
        self.insert_validated(SceneObject {
            id,
            pose,
            shape: SceneShape::Point,
        })
    }

    /// Insert a validated sphere object with a unique identifier.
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

    /// Insert a validated plane object with a unique identifier.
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

    /// Replace an object's pose after validation.
    pub fn update_pose(&mut self, id: GeometryId, pose: Motor) -> Result<(), SceneError> {
        validate_pose(&pose)?;
        let Some(obj) = self.objects.iter_mut().find(|o| o.id == id) else {
            return Err(SceneError::UnknownId(id));
        };
        // Mutate only after validation.
        obj.pose = pose;
        Ok(())
    }

    /// Remove an object by identifier and return it.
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

/// Maximum number of vertices of a convex frustum bounded by six planes.
pub const MAX_FRUSTUM_CORNERS: usize = 8;

/// World-space tolerance (scaled by the vertex magnitude) used when deciding
/// whether a three-plane intersection is a real frustum vertex and when
/// de-duplicating vertices.
const FRUSTUM_VERTEX_TOLERANCE: f32 = 1e-3;

/// Determinant threshold below which a three-plane system is treated as
/// degenerate (no unique vertex).
const FRUSTUM_DETERMINANT_EPSILON: f64 = 1e-9;

/// Analytic frustum vertices, see [`CgaFrustum::corners`].
///
/// A convex frustum bounded by six planes has at most
/// [`MAX_FRUSTUM_CORNERS`] vertices; the vertex set lives in a fixed array, so
/// building it never allocates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrustumCorners {
    points: [[f32; 3]; MAX_FRUSTUM_CORNERS],
    len: usize,
}

impl FrustumCorners {
    /// Vertices in deterministic (three-plane scan) order.
    #[must_use]
    pub fn as_slice(&self) -> &[[f32; 3]] {
        &self.points[..self.len]
    }

    /// Number of finite vertices (`0` for an unbounded/degenerate frustum).
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when no finite vertex was found.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn push(&mut self, point: [f32; 3]) -> Result<(), SceneError> {
        let tolerance_squared = FRUSTUM_VERTEX_TOLERANCE * FRUSTUM_VERTEX_TOLERANCE;
        for existing in self.as_slice() {
            let dx = existing[0] - point[0];
            let dy = existing[1] - point[1];
            let dz = existing[2] - point[2];
            if dx * dx + dy * dy + dz * dz <= tolerance_squared {
                return Ok(());
            }
        }
        if self.len >= MAX_FRUSTUM_CORNERS {
            return Err(SceneError::Geometry(
                "у фрустума больше вершин, чем допускает лимит".to_string(),
            ));
        }
        self.points[self.len] = point;
        self.len += 1;
        Ok(())
    }
}

/// Solves `n_i . x = -d_i` (inside is `n . x + d >= 0`) for three planes.
///
/// The system is solved with Cramer's rule in `f64`; a near-singular triple
/// (planes with a common direction) has no unique vertex and yields `None`.
fn plane_triple_vertex(
    first: FrustumPlane,
    second: FrustumPlane,
    third: FrustumPlane,
) -> Option<[f32; 3]> {
    let normal_first = to_f64_triple(first.normal);
    let normal_second = to_f64_triple(second.normal);
    let normal_third = to_f64_triple(third.normal);
    let cross23 = cross3_f64(normal_second, normal_third);
    let determinant = dot3_f64(normal_first, cross23);
    if !determinant.is_finite() || determinant.abs() <= FRUSTUM_DETERMINANT_EPSILON {
        return None;
    }
    let cross31 = cross3_f64(normal_third, normal_first);
    let cross12 = cross3_f64(normal_first, normal_second);
    let mut point = [0.0f64; 3];
    for axis in 0..3 {
        let numerator = -f64::from(first.d) * cross23[axis]
            - f64::from(second.d) * cross31[axis]
            - f64::from(third.d) * cross12[axis];
        point[axis] = numerator / determinant;
    }
    if point
        .iter()
        .any(|value| !value.is_finite() || value.abs() > f64::from(f32::MAX))
    {
        return None;
    }
    Some([point[0] as f32, point[1] as f32, point[2] as f32])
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

    /// Computes the analytic frustum vertices.
    ///
    /// Every combination of three planes is solved exactly (Cramer's rule in
    /// `f64`) and kept only when it satisfies all six inward half-spaces within
    /// the vertex tolerance (scaled by the vertex magnitude), so the
    /// result is the vertex set of the convex frustum. Unbounded or degenerate
    /// frusta yield fewer vertices, possibly none. Duplicate candidates are
    /// merged, which keeps the result deterministic across repeated calls.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::Geometry`] when more than
    /// [`MAX_FRUSTUM_CORNERS`] distinct vertices would be produced.
    pub fn corners(&self) -> Result<FrustumCorners, SceneError> {
        let mut corners = FrustumCorners {
            points: [[0.0; 3]; MAX_FRUSTUM_CORNERS],
            len: 0,
        };
        let mut first = 0usize;
        while first < 6 {
            let mut second = first + 1;
            while second < 6 {
                let mut third = second + 1;
                while third < 6 {
                    let point = plane_triple_vertex(
                        self.planes[first],
                        self.planes[second],
                        self.planes[third],
                    );
                    if let Some(point) = point {
                        if self.contains_vertex(point) {
                            corners.push(point)?;
                        }
                    }
                    third += 1;
                }
                second += 1;
            }
            first += 1;
        }
        Ok(corners)
    }

    /// Returns `true` when `point` satisfies every inward half-space.
    fn contains_vertex(&self, point: [f32; 3]) -> bool {
        let magnitude = point
            .iter()
            .fold(0.0f32, |accumulator, value| accumulator.max(value.abs()));
        let tolerance = FRUSTUM_VERTEX_TOLERANCE * (1.0 + magnitude);
        let mut index = 0usize;
        while index < 6 {
            if self.signed_distance(index, point) < -tolerance {
                return false;
            }
            index += 1;
        }
        true
    }

    /// Classifies an infinite plane `normal . x = offset` against the frustum.
    ///
    /// The normal is normalized and the offset is divided by `|normal|` along
    /// with it, so `(scale * normal, scale * offset)` describes the same plane
    /// for every `scale > 0`.
    ///
    /// The frustum is convex, so a plane is [`FrustumContainment::Outside`] when
    /// every frustum vertex lies strictly farther than `epsilon` on the same
    /// side of the plane; otherwise the plane touches or crosses the frustum
    /// volume and the result is [`FrustumContainment::Intersecting`]. An
    /// infinite plane is never [`FrustumContainment::Inside`] a bounded frustum.
    /// Frusta without finite vertices (unbounded/degenerate) are reported
    /// conservatively as `Intersecting`.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::InvalidQuery`] for a non-finite or degenerate
    /// normal, a non-finite offset (before or after rescaling), or an invalid
    /// `epsilon`.
    pub fn classify_plane(
        &self,
        normal: [f32; 3],
        offset: f32,
        epsilon: f32,
    ) -> Result<FrustumContainment, SceneError> {
        validate_epsilon(epsilon)?;
        ensure_finite3(normal).ok_or(SceneError::InvalidQuery(
            "нормаль плоскости запроса не конечна",
        ))?;
        ensure_finite(offset, "offset").ok_or(SceneError::InvalidQuery(
            "offset плоскости запроса не конечен",
        ))?;
        let length = norm3(normal);
        let unit = normalize3(normal, CGA_EPSILON).ok_or(SceneError::InvalidQuery(
            "нормаль плоскости запроса вырождена",
        ))?;
        // `normal . x = offset` and `(normal / |normal|) . x = offset / |normal|`
        // describe the same plane: the offset must be rescaled with the normal,
        // otherwise non-unit normals silently move the plane.
        let scaled_offset = f64::from(offset) / f64::from(length);
        if !scaled_offset.is_finite() || scaled_offset.abs() > f64::from(f32::MAX) {
            return Err(SceneError::InvalidQuery(
                "offset плоскости запроса не конечен",
            ));
        }
        let scaled_offset = scaled_offset as f32;
        let corners = self.corners()?;
        if corners.is_empty() {
            return Ok(FrustumContainment::Intersecting);
        }
        let mut minimum = f32::INFINITY;
        let mut maximum = f32::NEG_INFINITY;
        for &corner in corners.as_slice() {
            let distance = dot3(unit, corner) - scaled_offset;
            if !distance.is_finite() {
                return Err(SceneError::InvalidQuery(
                    "не удалось вычислить расстояние до плоскости",
                ));
            }
            minimum = minimum.min(distance);
            maximum = maximum.max(distance);
        }
        Ok(if minimum > epsilon || maximum < -epsilon {
            FrustumContainment::Outside
        } else {
            FrustumContainment::Intersecting
        })
    }
}

// ---------- Visibility selection ----------

/// Shape family selector for frustum visibility queries.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ShapeFilter {
    /// Every scene shape.
    All,
    /// Only [`SceneShape::Point`] objects.
    Points,
    /// Only [`SceneShape::Sphere`] objects.
    Spheres,
    /// Only [`SceneShape::Plane`] objects.
    Planes,
}

impl ShapeFilter {
    /// Returns `true` when `shape` belongs to this family.
    #[must_use]
    pub fn matches(self, shape: SceneShape) -> bool {
        matches!(
            (self, shape),
            (Self::All, _)
                | (Self::Points, SceneShape::Point)
                | (Self::Spheres, SceneShape::Sphere { .. })
                | (Self::Planes, SceneShape::Plane { .. })
        )
    }
}

/// Classifies one scene object against a frustum.
///
/// Points and spheres use the analytic [`CgaFrustum::classify_point`] /
/// [`CgaFrustum::classify_sphere`] queries; planes are embedded from the pose
/// and classified through the frustum vertices
/// ([`CgaFrustum::classify_plane`]).
fn object_containment(
    object: &SceneObject,
    frustum: &CgaFrustum,
    epsilon: f32,
) -> Result<FrustumContainment, SceneError> {
    match object.shape {
        SceneShape::Point => {
            let world = object
                .pose
                .apply_point([0.0, 0.0, 0.0])
                .map_err(SceneError::from)?;
            frustum.classify_point(world, epsilon)
        }
        SceneShape::Sphere { radius } => {
            let center = object
                .pose
                .apply_point([0.0, 0.0, 0.0])
                .map_err(SceneError::from)?;
            frustum.classify_sphere(center, radius, epsilon)
        }
        SceneShape::Plane { normal, offset } => {
            let world = embed_plane(&object.pose, normal, offset).map_err(SceneError::from)?;
            let (world_normal, world_offset) = extract_plane(&world).map_err(SceneError::from)?;
            frustum.classify_plane(world_normal, world_offset, epsilon)
        }
    }
}

// ---------- SceneQuery ----------

/// A deterministic intersection hit in world space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneHit {
    /// Identifier of the hit object.
    pub id: GeometryId,
    /// Ray or segment parameter at the hit point.
    pub t: f32,
    /// World-space hit point in metres.
    pub point: [f32; 3],
    /// Surface normal at the hit point.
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

#[derive(Clone, Copy, Debug, PartialEq)]
struct Aabb3 {
    min: [f32; 3],
    max: [f32; 3],
}

impl Aabb3 {
    fn from_point(p: [f32; 3]) -> Option<Self> {
        let p = ensure_finite3(p)?;
        Some(Self { min: p, max: p })
    }

    fn from_sphere(center: [f32; 3], radius: f32) -> Option<Self> {
        let center = ensure_finite3(center)?;
        let radius = ensure_finite(radius, "radius")?;
        if radius < 0.0 {
            return None;
        }
        Some(Self {
            min: [center[0] - radius, center[1] - radius, center[2] - radius],
            max: [center[0] + radius, center[1] + radius, center[2] + radius],
        })
    }

    fn intersects_ray(&self, origin: [f32; 3], dir: [f32; 3]) -> bool {
        let mut tmin = 0.0f64;
        let mut tmax = f64::INFINITY;
        for axis in 0..3 {
            let o = f64::from(origin[axis]);
            let d = f64::from(dir[axis]);
            let min = f64::from(self.min[axis]);
            let max = f64::from(self.max[axis]);
            if d.abs() <= f64::from(CGA_EPSILON) {
                if o < min || o > max {
                    return false;
                }
            } else {
                let inv = 1.0 / d;
                let mut t1 = (min - o) * inv;
                let mut t2 = (max - o) * inv;
                if t1 > t2 {
                    core::mem::swap(&mut t1, &mut t2);
                }
                if t1 > tmin {
                    tmin = t1;
                }
                if t2 < tmax {
                    tmax = t2;
                }
                if tmin > tmax {
                    return false;
                }
            }
        }
        tmax >= 0.0
    }

    fn intersects_segment(&self, a: [f32; 3], b: [f32; 3]) -> bool {
        let dir = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let mut tmin = 0.0f64;
        let mut tmax = 1.0f64;
        for axis in 0..3 {
            let o = f64::from(a[axis]);
            let d = f64::from(dir[axis]);
            let min = f64::from(self.min[axis]);
            let max = f64::from(self.max[axis]);
            if d.abs() <= f64::from(CGA_EPSILON) {
                if o < min || o > max {
                    return false;
                }
            } else {
                let inv = 1.0 / d;
                let mut t1 = (min - o) * inv;
                let mut t2 = (max - o) * inv;
                if t1 > t2 {
                    core::mem::swap(&mut t1, &mut t2);
                }
                if t1 > tmin {
                    tmin = t1;
                }
                if t2 < tmax {
                    tmax = t2;
                }
                if tmin > tmax {
                    return false;
                }
            }
        }
        tmax >= 0.0 && tmin <= 1.0
    }
}

#[derive(Clone, Debug)]
struct IndexedObject {
    index: usize,
    aabb: Option<Aabb3>, // None => infinite/unbounded (plane)
}

/// Deterministic spatial index over scene object bounds.
///
/// Uses a uniform grid for finite AABBs and a separate list for infinite objects
/// (planes). Results are always filtered by exact tests by query methods.
#[derive(Clone, Debug)]
pub struct SceneIndex {
    cell_size: f32,
    finite: Vec<IndexedObject>,
    infinite: Vec<usize>,
    // Deterministic map: cell key -> sorted object indices.
    cells: std::collections::BTreeMap<(i32, i32, i32), Vec<usize>>,
}

impl SceneIndex {
    /// Build a deterministic index. `cell_size` must be finite and > 0.
    pub fn build(scene: &Scene, cell_size: f32) -> Result<Self, SceneError> {
        validate_epsilon(cell_size)?;
        let mut finite = Vec::new();
        let mut infinite = Vec::new();
        let mut cells: std::collections::BTreeMap<(i32, i32, i32), Vec<usize>> =
            std::collections::BTreeMap::new();
        for (index, obj) in scene.objects().iter().enumerate() {
            let aabb = object_world_aabb(obj)?;
            match aabb {
                None => {
                    infinite.push(index);
                    finite.push(IndexedObject { index, aabb: None });
                }
                Some(aabb) => {
                    let min_cell = cell_coord(aabb.min, cell_size);
                    let max_cell = cell_coord(aabb.max, cell_size);
                    let mut inserted = false;
                    for x in min_cell[0]..=max_cell[0] {
                        for y in min_cell[1]..=max_cell[1] {
                            for z in min_cell[2]..=max_cell[2] {
                                let entry = cells.entry((x, y, z)).or_default();
                                if entry.last().copied() != Some(index) {
                                    entry.push(index);
                                }
                                inserted = true;
                            }
                        }
                    }
                    // Degenerate huge range guard: if range is absurd, keep object as global candidate.
                    if !inserted {
                        infinite.push(index);
                    }
                    finite.push(IndexedObject {
                        index,
                        aabb: Some(aabb),
                    });
                }
            }
        }
        for list in cells.values_mut() {
            list.sort_unstable();
            list.dedup();
        }
        infinite.sort_unstable();
        infinite.dedup();
        Ok(Self {
            cell_size,
            finite,
            infinite,
            cells,
        })
    }

    /// Conservative AABB query candidates (object indices). Deterministic sorted.
    pub fn query_aabb_candidates(&self, min: [f32; 3], max: [f32; 3], out: &mut Vec<usize>) {
        out.clear();
        out.extend_from_slice(&self.infinite);
        let min_cell = cell_coord(min, self.cell_size);
        let max_cell = cell_coord(max, self.cell_size);
        for x in min_cell[0]..=max_cell[0] {
            for y in min_cell[1]..=max_cell[1] {
                for z in min_cell[2]..=max_cell[2] {
                    if let Some(list) = self.cells.get(&(x, y, z)) {
                        out.extend_from_slice(list);
                    }
                }
            }
        }
        out.sort_unstable();
        out.dedup();
    }

    /// Conservative ray candidates (object indices). Deterministic sorted.
    #[must_use]
    pub fn ray_candidates(&self, origin: [f32; 3], dir: [f32; 3]) -> Vec<usize> {
        // Conservative: gather all finite objects whose AABB intersects ray + all infinite.
        let mut out = self.infinite.clone();
        for item in &self.finite {
            if let Some(aabb) = item.aabb {
                if aabb.intersects_ray(origin, dir) {
                    out.push(item.index);
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Conservative segment candidates (object indices). Deterministic sorted.
    #[must_use]
    pub fn segment_candidates(&self, a: [f32; 3], b: [f32; 3]) -> Vec<usize> {
        let mut out = self.infinite.clone();
        for item in &self.finite {
            if let Some(aabb) = item.aabb {
                if aabb.intersects_segment(a, b) {
                    out.push(item.index);
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }
}

impl Scene {
    /// Build a deterministic spatial index for this scene.
    pub fn build_spatial_index(&self, cell_size: f32) -> Result<SceneIndex, SceneError> {
        SceneIndex::build(self, cell_size)
    }
}

fn cell_coord(p: [f32; 3], cell_size: f32) -> [i32; 3] {
    let cs = f64::from(cell_size);
    let mut out = [0i32; 3];
    for axis in 0..3 {
        let v = (f64::from(p[axis]) / cs).floor();
        let clamped = v.clamp(f64::from(i32::MIN + 1), f64::from(i32::MAX - 1));
        out[axis] = clamped as i32;
    }
    out
}

fn object_world_aabb(obj: &SceneObject) -> Result<Option<Aabb3>, SceneError> {
    match obj.shape {
        SceneShape::Point => {
            let p = obj
                .pose
                .apply_point([0.0, 0.0, 0.0])
                .map_err(SceneError::from)?;
            Aabb3::from_point(p)
                .ok_or(SceneError::InvalidQuery("���ਠ� �窪 ����"))
                .map(Some)
        }
        SceneShape::Sphere { radius } => {
            let c = obj
                .pose
                .apply_point([0.0, 0.0, 0.0])
                .map_err(SceneError::from)?;
            Aabb3::from_sphere(c, radius)
                .ok_or(SceneError::InvalidQuery("���ਠ�� ��� ����"))
                .map(Some)
        }
        SceneShape::Plane { .. } => Ok(None),
    }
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
    /// Create a query facade borrowing the scene.
    pub fn new(scene: &'a Scene) -> Self {
        Self { scene }
    }

    /// Ray intersection using a prebuilt spatial index for candidate pruning.
    /// Results are exact and sorted by (t, `GeometryId`), equivalent to `ray_intersect`.
    pub fn ray_intersect_indexed(
        &self,
        ray: &CgaRay,
        index: &SceneIndex,
    ) -> Result<Vec<SceneHit>, SceneError> {
        let mut hits = Vec::new();
        let candidates = index.ray_candidates(ray.origin(), ray.direction());
        for idx in candidates {
            let Some(obj) = self.scene.objects().get(idx) else {
                continue;
            };
            match obj.shape {
                SceneShape::Point => {}
                SceneShape::Sphere { radius } => {
                    ray_hits_sphere(obj.id, &obj.pose, radius, ray, &mut hits)?;
                }
                SceneShape::Plane { normal, offset } => {
                    if let Some(hit) = ray_hit_plane(obj.id, &obj.pose, normal, offset, ray)? {
                        hits.push(hit);
                    }
                }
            }
        }
        sort_hits(&mut hits);
        Ok(hits)
    }

    /// Nearest exact ray hit using a prebuilt spatial index. Equivalent to `nearest_hit`.
    pub fn nearest_hit_indexed(
        &self,
        ray: &CgaRay,
        index: &SceneIndex,
    ) -> Result<Option<SceneHit>, SceneError> {
        let mut best: Option<SceneHit> = None;
        let candidates = index.ray_candidates(ray.origin(), ray.direction());
        for idx in candidates {
            let Some(obj) = self.scene.objects().get(idx) else {
                continue;
            };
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

    /// Segment occlusion: `true` if any hit exists in `[0, 1]`.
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

    /// Frustum query: returns ids of objects not classified as `Outside`.
    ///
    /// Points and spheres are classified analytically against the frustum
    /// planes; planes are classified exactly through the frustum vertices
    /// ([`CgaFrustum::classify_plane`]), so a plane that misses the frustum is
    /// rejected instead of being reported conservatively. Results follow scene
    /// (insertion) order; use [`SceneQuery::visible`] when an ascending
    /// [`GeometryId`] order is required.
    pub fn query_frustum(
        &self,
        frustum: &CgaFrustum,
        epsilon: f32,
    ) -> Result<Vec<(GeometryId, FrustumContainment)>, SceneError> {
        validate_epsilon(epsilon)?;
        let mut out = Vec::new();
        for obj in self.scene.objects() {
            let containment = object_containment(obj, frustum, epsilon)?;
            if containment != FrustumContainment::Outside {
                out.push((obj.id, containment));
            }
        }
        Ok(out)
    }

    /// Collects the ids of objects that are not outside `frustum` into `out`
    /// (cleared first) in ascending [`GeometryId`] order.
    ///
    /// Rectangular culling query: no allocation happens beyond the storage that
    /// `out` already owns, and the identifier order does not depend on insertion
    /// order, so repeated runs are bit-identical.
    ///
    /// # Errors
    ///
    /// Returns [`SceneError::InvalidQuery`] for an invalid `epsilon` and the
    /// pose/shape classification errors of the shared object classifier.
    pub fn visible_into(
        &self,
        frustum: &CgaFrustum,
        epsilon: f32,
        filter: ShapeFilter,
        out: &mut Vec<GeometryId>,
    ) -> Result<(), SceneError> {
        validate_epsilon(epsilon)?;
        out.clear();
        for obj in self.scene.objects() {
            if !filter.matches(obj.shape) {
                continue;
            }
            if object_containment(obj, frustum, epsilon)? != FrustumContainment::Outside {
                out.push(obj.id);
            }
        }
        out.sort_unstable();
        Ok(())
    }

    /// Visible object ids (all shapes) in ascending [`GeometryId`] order.
    pub fn visible(
        &self,
        frustum: &CgaFrustum,
        epsilon: f32,
    ) -> Result<Vec<GeometryId>, SceneError> {
        self.visible_filtered(frustum, epsilon, ShapeFilter::All)
    }

    /// Visible [`SceneShape::Point`] ids in ascending [`GeometryId`] order.
    pub fn visible_points(
        &self,
        frustum: &CgaFrustum,
        epsilon: f32,
    ) -> Result<Vec<GeometryId>, SceneError> {
        self.visible_filtered(frustum, epsilon, ShapeFilter::Points)
    }

    /// Visible [`SceneShape::Sphere`] ids in ascending [`GeometryId`] order.
    pub fn visible_spheres(
        &self,
        frustum: &CgaFrustum,
        epsilon: f32,
    ) -> Result<Vec<GeometryId>, SceneError> {
        self.visible_filtered(frustum, epsilon, ShapeFilter::Spheres)
    }

    /// Visible [`SceneShape::Plane`] ids in ascending [`GeometryId`] order.
    pub fn visible_planes(
        &self,
        frustum: &CgaFrustum,
        epsilon: f32,
    ) -> Result<Vec<GeometryId>, SceneError> {
        self.visible_filtered(frustum, epsilon, ShapeFilter::Planes)
    }

    fn visible_filtered(
        self,
        frustum: &CgaFrustum,
        epsilon: f32,
        filter: ShapeFilter,
    ) -> Result<Vec<GeometryId>, SceneError> {
        let mut out = Vec::new();
        self.visible_into(frustum, epsilon, filter, &mut out)?;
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
    fn cga_box_frustum() -> CgaFrustum {
        CgaFrustum::from_pga_frustum(&unit_box_frustum()).expect("cga frustum")
    }

    #[test]
    fn frustum_corners_of_unit_box() {
        let frustum = cga_box_frustum();
        let corners = frustum.corners().expect("corners");
        assert_eq!(corners.len(), MAX_FRUSTUM_CORNERS);
        assert!(!corners.is_empty());
        let points = corners.as_slice();
        for point in points {
            for axis in 0..3 {
                let magnitude = point[axis].abs();
                assert!((magnitude - 1.0).abs() <= 1e-4, "corner={point:?}");
            }
        }
        // Every vertex is distinct.
        for i in 0..points.len() {
            for j in (i + 1)..points.len() {
                let delta = (points[i][0] - points[j][0]).abs()
                    + (points[i][1] - points[j][1]).abs()
                    + (points[i][2] - points[j][2]).abs();
                assert!(delta > 1e-3, "duplicate corners {i} and {j}");
            }
        }
        // Deterministic across repeated calls.
        assert_eq!(corners, frustum.corners().expect("again"));
    }

    #[test]
    fn frustum_plane_classification() {
        let frustum = cga_box_frustum();
        let eps = 1e-5f32;
        let crossing = frustum.classify_plane([0.0, 0.0, 1.0], 0.0, eps);
        assert_eq!(
            crossing.expect("crossing"),
            FrustumContainment::Intersecting
        );
        // A plane touching the box boundary is intersecting, not outside.
        let touching = frustum.classify_plane([0.0, 0.0, 1.0], 1.0, eps);
        assert_eq!(
            touching.expect("touching"),
            FrustumContainment::Intersecting
        );
        let above = frustum.classify_plane([0.0, 0.0, 1.0], 5.0, eps);
        assert_eq!(above.expect("above"), FrustumContainment::Outside);
        let below = frustum.classify_plane([0.0, -1.0, 0.0], 4.0, eps);
        assert_eq!(below.expect("below"), FrustumContainment::Outside);
        // Non-unit normals are normalized together with the offset.
        let scaled = frustum.classify_plane([0.0, 0.0, 4.0], 20.0, eps);
        assert_eq!(scaled.expect("scaled"), FrustumContainment::Outside);
        // Non-finite and degenerate inputs are rejected with typed errors.
        assert!(matches!(
            frustum.classify_plane([0.0, 0.0, 0.0], 0.0, eps),
            Err(SceneError::InvalidQuery(_))
        ));
        assert!(matches!(
            frustum.classify_plane([f32::NAN, 0.0, 0.0], 0.0, eps),
            Err(SceneError::InvalidQuery(_))
        ));
        assert!(matches!(
            frustum.classify_plane([0.0, 0.0, 1.0], f32::INFINITY, eps),
            Err(SceneError::InvalidQuery(_))
        ));
        assert!(matches!(
            frustum.classify_plane([0.0, 0.0, 1.0], 0.0, 0.0),
            Err(SceneError::InvalidQuery(_))
        ));
    }

    #[test]
    fn frustum_plane_classification_rescales_offset() {
        let frustum = cga_box_frustum();
        let eps = 1e-5f32;
        // Scaling normal and offset together describes the same plane, so the
        // offset must be divided by `|normal|` exactly like the normal.
        // `[0, 0, 4] . x = 4` is the plane `z = 1`, tangent to the box.
        let tangent = frustum.classify_plane([0.0, 0.0, 4.0], 4.0, eps);
        assert_eq!(tangent.expect("tangent"), FrustumContainment::Intersecting);
        // `[0, 0, 4] . x = 0` is the plane `z = 0`, cutting the box in half.
        let crossing = frustum.classify_plane([0.0, 0.0, 4.0], 0.0, eps);
        assert_eq!(
            crossing.expect("crossing"),
            FrustumContainment::Intersecting
        );
        // `[0, 0, 4] . x = -8` is the plane `z = -2`, entirely below the box.
        let below = frustum.classify_plane([0.0, 0.0, 4.0], -8.0, eps);
        assert_eq!(below.expect("below"), FrustumContainment::Outside);
        // Slanted non-unit normal: `[3, 3, 0] . x = 3` is the plane `x + y = 1`,
        // which crosses the box; without offset rescaling it was `Outside`.
        let slanted = frustum.classify_plane([3.0, 3.0, 0.0], 3.0, eps);
        assert_eq!(slanted.expect("slanted"), FrustumContainment::Intersecting);
        // The same slanted plane pushed away from the box is `Outside`.
        let slanted_far = frustum.classify_plane([3.0, 3.0, 0.0], 9.0, eps);
        assert_eq!(
            slanted_far.expect("slanted far"),
            FrustumContainment::Outside
        );
        // Uniformly scaling the pair keeps the classification stable.
        for scale in [0.25f32, 0.5, 2.0, 8.0] {
            let scaled = frustum
                .classify_plane([3.0 * scale, 3.0 * scale, 0.0], 3.0 * scale, eps)
                .expect("scaled slanted");
            assert_eq!(
                scaled,
                FrustumContainment::Intersecting,
                "scale {scale} changed the plane"
            );
        }
        // A finite offset that overflows once rescaled is rejected instead of
        // being silently clamped to an infinite distance.
        assert!(matches!(
            frustum.classify_plane([2e-5, 0.0, 0.0], f32::MAX, eps),
            Err(SceneError::InvalidQuery(_))
        ));
    }

    #[test]
    fn frustum_boundary_and_sphere_tangency_classes() {
        let frustum = cga_box_frustum();
        let eps = 1e-5f32;
        assert_eq!(
            frustum
                .classify_point([0.0, 0.0, 0.0], eps)
                .expect("inside"),
            FrustumContainment::Inside
        );
        assert_eq!(
            frustum
                .classify_point([1.0, 1.0, 1.0], eps)
                .expect("corner"),
            FrustumContainment::Inside
        );
        assert_eq!(
            frustum
                .classify_point([1.0001, 0.0, 0.0], eps)
                .expect("outside"),
            FrustumContainment::Outside
        );

        // A sphere resting on the inner side of a plane is still inside.
        let resting = frustum.classify_sphere([0.8, 0.0, 0.0], 0.2, eps);
        assert_eq!(resting.expect("resting"), FrustumContainment::Inside);
        // Crossing the plane is intersecting ...
        let crossing = frustum.classify_sphere([1.1, 0.0, 0.0], 0.2, eps);
        assert_eq!(
            crossing.expect("crossing"),
            FrustumContainment::Intersecting
        );
        // ... and fully past it is outside.
        let past = frustum.classify_sphere([1.3, 0.0, 0.0], 0.2, eps);
        assert_eq!(past.expect("past"), FrustumContainment::Outside);
        assert!(frustum
            .intersects([1.3, 0.0, 0.0], 0.5, eps)
            .expect("intersects"));
        assert!(!frustum
            .intersects([5.0, 0.0, 0.0], 0.5, eps)
            .expect("misses"));

        // Non-finite queries are rejected.
        assert!(matches!(
            frustum.classify_point([f32::NAN, 0.0, 0.0], eps),
            Err(SceneError::InvalidQuery(_))
        ));
        assert!(matches!(
            frustum.classify_sphere([0.0, 0.0, 0.0], f32::INFINITY, eps),
            Err(SceneError::InvalidQuery(_))
        ));
        assert!(matches!(
            frustum.classify_sphere([0.0, f32::INFINITY, 0.0], 1.0, eps),
            Err(SceneError::InvalidQuery(_))
        ));
    }

    #[test]
    fn visible_ids_sorted_and_filtered_by_shape() {
        let frustum = cga_box_frustum();
        let eps = 1e-5f32;
        let mut scene = Scene::new();
        let pose = Motor::translation(0.5, 0.0, 0.0).expect("pose");
        scene.add_sphere(GeometryId(30), pose, 0.2).expect("add");
        scene
            .add_point(GeometryId(10), Motor::identity())
            .expect("add");
        scene
            .add_point(
                GeometryId(20),
                Motor::translation(5.0, 0.0, 0.0).expect("pose"),
            )
            .expect("add");
        scene
            .add_sphere(
                GeometryId(40),
                Motor::translation(9.0, 0.0, 0.0).expect("pose"),
                0.2,
            )
            .expect("add");
        scene
            .add_plane(GeometryId(50), Motor::identity(), [0.0, 0.0, 1.0], 0.0)
            .expect("add");
        scene
            .add_plane(GeometryId(60), Motor::identity(), [0.0, 0.0, 1.0], 7.0)
            .expect("add");
        let query = SceneQuery::new(&scene);

        let all = query.visible(&frustum, eps).expect("visible");
        assert_eq!(all, vec![GeometryId(10), GeometryId(30), GeometryId(50)]);
        let points = query.visible_points(&frustum, eps).expect("points");
        assert_eq!(points, vec![GeometryId(10)]);
        let spheres = query.visible_spheres(&frustum, eps).expect("spheres");
        assert_eq!(spheres, vec![GeometryId(30)]);
        let planes = query.visible_planes(&frustum, eps).expect("planes");
        assert_eq!(planes, vec![GeometryId(50)]);

        // Reusable buffers are cleared and refilled with the same order.
        let mut buffer = vec![GeometryId(99)];
        query
            .visible_into(&frustum, eps, ShapeFilter::All, &mut buffer)
            .expect("into");
        assert_eq!(buffer, all);
        assert_eq!(query.visible(&frustum, eps).expect("again"), all);
        // Insertion-order query keeps the same membership.
        let listed = query.query_frustum(&frustum, eps).expect("query_frustum");
        let ids: Vec<GeometryId> = listed.iter().map(|(id, _)| *id).collect();
        assert_eq!(ids, vec![GeometryId(30), GeometryId(10), GeometryId(50)]);

        // Filter helper agreed with the shape families.
        assert!(ShapeFilter::All.matches(SceneShape::Point));
        assert!(ShapeFilter::Points.matches(SceneShape::Point));
        assert!(!ShapeFilter::Points.matches(SceneShape::Sphere { radius: 1.0 }));
        assert!(ShapeFilter::Spheres.matches(SceneShape::Sphere { radius: 0.5 }));

        // Empty scene and invalid epsilon.
        let empty = Scene::new();
        let empty_query = SceneQuery::new(&empty);
        assert!(empty_query
            .visible(&frustum, eps)
            .expect("empty")
            .is_empty());
        assert!(empty_query
            .query_frustum(&frustum, eps)
            .expect("empty query")
            .is_empty());
        assert!(matches!(
            query.visible(&frustum, f32::NAN),
            Err(SceneError::InvalidQuery(_))
        ));
        assert!(matches!(
            query.visible_into(&frustum, 0.0, ShapeFilter::All, &mut buffer),
            Err(SceneError::InvalidQuery(_))
        ));
    }

    #[test]
    fn occluded_segment_planes_points_and_endpoints() {
        let mut scene = Scene::new();
        scene
            .add_plane(GeometryId(1), Motor::identity(), [0.0, 0.0, 1.0], 0.0)
            .expect("plane");
        scene
            .add_sphere(
                GeometryId(2),
                Motor::translation(0.0, 3.0, 0.0).expect("pose"),
                1.0,
            )
            .expect("sphere");
        scene
            .add_point(
                GeometryId(3),
                Motor::translation(0.0, 0.0, 5.0).expect("pose"),
            )
            .expect("point");
        let query = SceneQuery::new(&scene);

        // Crossing the plane occludes the segment.
        let crossing = CgaSegment::new([0.0, 0.0, 1.0], [0.0, 0.0, -1.0]).expect("seg");
        assert!(query.occluded_segment(&crossing).expect("crossing"));
        // A segment lying inside the plane is parallel: not occluded.
        let parallel = CgaSegment::new([-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]).expect("seg");
        assert!(!query.occluded_segment(&parallel).expect("parallel"));
        // Points never occlude (they carry no surface volume).
        let through_point = CgaSegment::new([0.0, 0.0, 4.0], [0.0, 0.0, 6.0]).expect("seg");
        assert!(!query.occluded_segment(&through_point).expect("point"));
        // Contact at the segment endpoint counts for plain segment queries.
        let endpoint = CgaSegment::new([0.0, 1.0, 0.0], [0.0, 2.0, 0.0]).expect("seg");
        assert!(query.occluded_segment(&endpoint).expect("endpoint"));
        // A segment stopping before the sphere does not occlude.
        let early = CgaSegment::new([0.0, 1.0, 0.0], [0.0, 1.5, 0.0]).expect("seg");
        assert!(!query.occluded_segment(&early).expect("early"));
        // Deterministic repeatability.
        assert_eq!(
            query.occluded_segment(&crossing).expect("again"),
            query.occluded_segment(&crossing).expect("more")
        );

        let empty = Scene::new();
        let empty_query = SceneQuery::new(&empty);
        let any = CgaSegment::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]).expect("seg");
        assert!(!empty_query.occluded_segment(&any).expect("empty"));
    }

    #[test]
    fn spatial_index_equivalent_to_bruteforce_and_deterministic() {
        let mut scene = Scene::new();
        for i in 0..20u32 {
            let x = (i as f32) * 2.0 - 10.0;
            scene
                .add_sphere(
                    GeometryId(i + 1),
                    Motor::translation(x, 0.0, 0.0).expect("motor"),
                    0.5,
                )
                .expect("add sphere");
        }
        scene
            .add_point(
                GeometryId(100),
                Motor::translation(0.0, 0.0, 0.0).expect("motor"),
            )
            .expect("add point");
        scene
            .add_plane(GeometryId(200), Motor::identity(), [0.0, 1.0, 0.0], 0.0)
            .expect("add plane");

        let index = SceneIndex::build(&scene, 1.0).expect("index");
        let index2 = SceneIndex::build(&scene, 1.0).expect("index2");
        // Deterministic build: same candidate sets for same query.
        let mut a = Vec::new();
        let mut b = Vec::new();
        index.query_aabb_candidates([-2.0, -1.0, -1.0], [2.0, 1.0, 1.0], &mut a);
        index2.query_aabb_candidates([-2.0, -1.0, -1.0], [2.0, 1.0, 1.0], &mut b);
        assert_eq!(a, b);
        assert!(a.contains(&5)); // sphere near origin (i=5 => x=0, index 5)

        let query = SceneQuery::new(&scene);
        let ray = CgaRay::new([-20.0, 0.0, 0.0], [1.0, 0.0, 0.0]).expect("ray");
        let brute = query.ray_intersect(&ray).expect("brute");
        let candidates = index.ray_candidates([-20.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
        // Ensure every brute-force hit id is present in conservative candidates.
        for hit in &brute {
            let obj_index = scene
                .objects()
                .iter()
                .position(|o| o.id == hit.id)
                .expect("obj index");
            assert!(candidates.contains(&obj_index));
        }
        // Nearest hit equivalence.
        let nearest = query.nearest_hit(&ray).expect("nearest").expect("some");
        assert_eq!(nearest.id, brute[0].id);
    }

    #[test]
    fn spatial_index_rejects_invalid_cell_size_and_handles_empty() {
        let scene = Scene::new();
        assert!(matches!(
            SceneIndex::build(&scene, 0.0),
            Err(SceneError::InvalidQuery(_))
        ));
        assert!(matches!(
            SceneIndex::build(&scene, f32::NAN),
            Err(SceneError::InvalidQuery(_))
        ));
        let index = SceneIndex::build(&scene, 1.0).expect("empty index");
        let mut out = Vec::new();
        index.query_aabb_candidates([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn spatial_index_bench_smoke() {
        let mut scene = Scene::new();
        for i in 0..128u32 {
            let x = (i % 16) as f32 * 2.0;
            let y = (i / 16) as f32 * 2.0;
            scene
                .add_sphere(
                    GeometryId(i + 1),
                    Motor::translation(x, y, 0.0).expect("motor"),
                    0.4,
                )
                .expect("add");
        }
        let started = std::time::Instant::now();
        let index = SceneIndex::build(&scene, 2.0).expect("index");
        let mut acc = 0usize;
        let query = SceneQuery::new(&scene);
        for i in 0..64u32 {
            let x = (i % 16) as f32 * 2.0;
            let ray = CgaRay::new([x, -10.0, 0.0], [0.0, 1.0, 0.0]).expect("ray");
            let hits = query.ray_intersect(&ray).expect("hits");
            acc += hits.len();
            let candidates = index.ray_candidates([x, -10.0, 0.0], [0.0, 20.0, 0.0]);
            acc += candidates.len();
        }
        let _elapsed = started.elapsed();
        assert!(acc > 0);
    }
}
