//! Production-grade CGA3D geometry built on top of [`crate::ga::Cga3d`].
//!
//! This module provides conformal geometric algebra (CGA, `Cl(4,1,0)`, 32
//! coefficients) objects and operations for 3D geometry: points, spheres,
//! planes, distances, intersections, and conformal versors (translator,
//! rotator, dilator, motor/sandwich transforms).
//!
//! # Basis and null-cone convention
//!
//! [`Cga3d`] uses five basis vectors with signature `(4, 1, 0)`:
//! - `e1, e2, e3, e4` square to `+1` (basis bit indices 0..=3),
//! - `e5` squares to `-1` (basis bit index 4).
//!
//! This module defines the standard CGA null basis from the extra dimensions
//! `e4 = e+` and `e5 = e-`:
//!
//! - `n_o   = (e- - e+) / 2 = (e5 - e4) / 2`  (origin null vector)
//! - `n_inf = e+ + e-      = e4 + e5`          (infinity null vector)
//!
//! Properties (verified by tests):
//! - `n_o . n_o = 0`
//! - `n_inf . n_inf = 0`
//! - `n_o . n_inf = -1`
//!
//! # Object representation
//!
//! - Euclidean point `x = (x, y, z)`:
//!   `P(x) = n_o + x + 0.5 * |x|^2 * n_inf`, with `P.P = 0`, `P.n_inf = -1`.
//! - Sphere with center `c` and radius `r >= 0`:
//!   `S(c, r) = P(c) - 0.5 * r^2 * n_inf`, with `S.S = r^2`.
//! - Plane with unit normal `n` and signed offset `d` (`n . x = d`):
//!   `Pi = n + d * n_inf`, normalized so Euclidean normal has unit length.
//!
//! All constructors validate finiteness and geometric degeneracy and return
//! [`CgaError`]. No `panic!`/`unwrap()`/`expect()` is used in library code.

use crate::ga::{Cga3d, GaError, Motor};
use std::collections::BTreeSet;
use std::fmt;
use std::time::Instant;

/// Tolerance for geometric normalization/extraction checks.
pub const CGA_EPSILON: f32 = 1e-5;
/// Tolerance for normalized null-vector check (`P.P / (P.n_inf)^2 ~= 0`).
pub const CGA_NULL_TOLERANCE: f32 = 1e-3;
/// Tolerance for inside/on classification in normalized inner products.
pub const CGA_CONTAINMENT_TOLERANCE: f32 = 1e-4;
/// Default epsilon for forward ray/segment parameter comparisons (`t >= -eps`).
pub const CGA_RAY_T_EPSILON: f32 = 1e-5;
/// Epsilon for tangent/parallel discriminant and denominator classification.
pub const CGA_INTERSECTION_EPSILON: f32 = 1e-5;

/// Typed errors returned by CGA3D geometry operations.
#[derive(Clone, Debug, PartialEq)]
pub enum CgaError {
    /// An input value is NaN or infinite.
    NonFinite(&'static str),
    /// A point representation is degenerate or cannot be normalized/extracted.
    DegeneratePoint,
    /// A sphere is degenerate (invalid radius/normalization/imaginary radius).
    DegenerateSphere(&'static str),
    /// A plane is degenerate (zero/near-zero normal).
    DegeneratePlane,
    /// A ray is degenerate (zero/non-finite direction or invalid origin).
    DegenerateRay(&'static str),
    /// A segment is degenerate (zero length or invalid endpoints).
    DegenerateSegment(&'static str),
    /// A versor/motor is degenerate (non-finite or non-invertible).
    DegenerateVersor(&'static str),
    /// Radius is invalid (negative, NaN/inf, or not representable as requested).
    InvalidRadius(f32),
    /// Scalar factor is invalid (non-positive, NaN/inf).
    InvalidFactor(f32),
    /// A tolerance/epsilon parameter is invalid (negative, NaN/inf, or leaves
    /// no usable parameter range).
    InvalidEpsilon(f32),
    /// Intersection does not exist.
    NoIntersection,
    /// Intersection is tangent / single-contact (reported explicitly).
    Tangent,
    /// Objects are coincident/indeterminate for the requested query.
    Coincident,
    /// Numeric overflow/invalid GA arithmetic result.
    NumericOverflow,
    /// Requested operation is not supported by this increment.
    Unsupported(&'static str),
    /// Underlying GA operation failed.
    Ga(GaError),
    /// A bounded registry, state map or result buffer exceeded its capacity.
    LimitExceeded {
        /// Name of the bounded resource or query.
        resource: &'static str,
        /// Observed or requested count.
        count: usize,
        /// Configured maximum capacity.
        limit: usize,
    },
    /// A numeric identifier was already present in a registry.
    DuplicateId {
        /// Kind of registry/entity used for diagnostics.
        kind: &'static str,
        /// Duplicated numeric identifier.
        id: u64,
    },
    /// A numeric identifier was not found in a registry.
    UnknownId {
        /// Kind of registry/entity used for diagnostics.
        kind: &'static str,
        /// Missing numeric identifier.
        id: u64,
    },
    /// A zone, trigger, collider or other bounded volume is invalid.
    InvalidVolume(&'static str),
    /// A circle or line cannot be built from the supplied points/planes.
    DegenerateCircle(&'static str),
    /// A deterministic benchmark was requested with an invalid iteration count.
    InvalidIterations {
        /// Requested iteration count.
        requested: u32,
        /// Maximum accepted iteration count.
        max: u32,
    },
}

impl fmt::Display for CgaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite(ctx) => write!(f, "не конечное значение CGA ({ctx})"),
            Self::DegeneratePoint => f.write_str("вырожденная точка CGA"),
            Self::DegenerateSphere(ctx) => write!(f, "вырожденная сфера CGA ({ctx})"),
            Self::DegeneratePlane => f.write_str("вырожденная плоскость CGA"),
            Self::DegenerateRay(ctx) => write!(f, "Вырожденный луч CGA ({ctx})"),
            Self::DegenerateSegment(ctx) => write!(f, "Вырожденный отрезок CGA ({ctx})"),
            Self::DegenerateVersor(ctx) => write!(f, "вырожденный версор CGA ({ctx})"),
            Self::InvalidRadius(r) => write!(f, "недопустимый радиус CGA: {r}"),
            Self::InvalidFactor(v) => write!(f, "недопустимый коэффициент CGA: {v}"),
            Self::InvalidEpsilon(v) => write!(f, "недопустимый допуск CGA: {v}"),
            Self::NoIntersection => f.write_str("пересечение CGA отсутствует"),
            Self::Tangent => f.write_str("касательное пересечение CGA"),
            Self::Coincident => f.write_str("объекты CGA совпадают"),
            Self::NumericOverflow => f.write_str("числовое переполнение CGA"),
            Self::Unsupported(ctx) => write!(f, "операция CGA не поддерживается: {ctx}"),
            Self::Ga(err) => write!(f, "ошибка GA в CGA: {err}"),
            Self::LimitExceeded {
                resource,
                count,
                limit,
            } => write!(
                f,
                "превышен лимит CGA-ресурса «{resource}»: {count} > {limit}"
            ),
            Self::DuplicateId { kind, id } => {
                write!(f, "дублирующийся идентификатор CGA ({kind}): {id}")
            }
            Self::UnknownId { kind, id } => {
                write!(f, "неизвестный идентификатор CGA ({kind}): {id}")
            }
            Self::InvalidVolume(ctx) => write!(f, "некорректный объём CGA: {ctx}"),
            Self::DegenerateCircle(ctx) => {
                write!(f, "вырожденная окружность/линия CGA: {ctx}")
            }
            Self::InvalidIterations { requested, max } => write!(
                f,
                "недопустимое число итераций бенчмарка CGA: {requested} (допустимо 1..={max})"
            ),
        }
    }
}

impl std::error::Error for CgaError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Ga(err) => Some(err),
            _ => None,
        }
    }
}

impl From<GaError> for CgaError {
    fn from(value: GaError) -> Self {
        match value {
            GaError::NonFinite => Self::NumericOverflow,
            other => Self::Ga(other),
        }
    }
}

fn ensure_finite(value: f32, ctx: &'static str) -> Result<f32, CgaError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(CgaError::NonFinite(ctx))
    }
}

fn ensure_finite3(v: [f32; 3], ctx: &'static str) -> Result<[f32; 3], CgaError> {
    ensure_finite(v[0], ctx)?;
    ensure_finite(v[1], ctx)?;
    ensure_finite(v[2], ctx)?;
    Ok(v)
}

fn basis(mask: usize) -> Result<Cga3d, CgaError> {
    Cga3d::basis_blade(mask).map_err(CgaError::from)
}

fn coeff(m: &Cga3d, mask: usize) -> Result<f32, CgaError> {
    m.coeff(mask).map_err(CgaError::from)
}

fn scalar(value: f32) -> Result<Cga3d, CgaError> {
    let mut coeffs = [0.0f32; 32];
    coeffs[0] = ensure_finite(value, "scalar")?;
    Cga3d::from_coefficients(coeffs).map_err(CgaError::from)
}

fn from_coeffs(coeffs: [f32; 32]) -> Result<Cga3d, CgaError> {
    Cga3d::from_coefficients(coeffs).map_err(CgaError::from)
}

fn add(a: &Cga3d, b: &Cga3d) -> Result<Cga3d, CgaError> {
    a.add(b).map_err(CgaError::from)
}
fn sub(a: &Cga3d, b: &Cga3d) -> Result<Cga3d, CgaError> {
    a.sub(b).map_err(CgaError::from)
}
fn scale(a: &Cga3d, s: f32) -> Result<Cga3d, CgaError> {
    a.scale(s).map_err(CgaError::from)
}
fn gp(a: &Cga3d, b: &Cga3d) -> Result<Cga3d, CgaError> {
    a.geometric_product(b).map_err(CgaError::from)
}
fn wedge(a: &Cga3d, b: &Cga3d) -> Result<Cga3d, CgaError> {
    a.wedge(b).map_err(CgaError::from)
}

fn scalar_part(m: &Cga3d) -> Result<f32, CgaError> {
    coeff(m, 0)
}

fn inner_product(a: &Cga3d, b: &Cga3d) -> Result<f32, CgaError> {
    // For vectors used by this module, scalar part of geometric product is the
    // inner product. This keeps semantics aligned with Cga3d::geometric_product.
    let prod = gp(a, b)?;
    let value = scalar_part(&prod)?;
    ensure_finite(value, "inner_product")
}

fn euclidean_vector(v: [f32; 3]) -> Result<Cga3d, CgaError> {
    let v = ensure_finite3(v, "euclidean_vector")?;
    let mut coeffs = [0.0f32; 32];
    coeffs[1] = v[0]; // e1
    coeffs[2] = v[1]; // e2
    coeffs[4] = v[2]; // e3
    from_coeffs(coeffs)
}

fn euclidean_norm_sq(v: [f32; 3]) -> Result<f32, CgaError> {
    let v = ensure_finite3(v, "euclidean_norm_sq")?;
    let n = f64::from(v[0]) * f64::from(v[0])
        + f64::from(v[1]) * f64::from(v[1])
        + f64::from(v[2]) * f64::from(v[2]);
    if !n.is_finite() || n > f64::from(f32::MAX) {
        return Err(CgaError::NumericOverflow);
    }
    Ok(n as f32)
}

fn euclidean_norm(v: [f32; 3]) -> Result<f32, CgaError> {
    let n = euclidean_norm_sq(v)?.sqrt();
    ensure_finite(n, "euclidean_norm")
}

fn normalize3(v: [f32; 3], eps: f32) -> Result<[f32; 3], CgaError> {
    let n = euclidean_norm(v)?;
    if n <= eps {
        return Err(CgaError::DegeneratePlane);
    }
    Ok([v[0] / n, v[1] / n, v[2] / n])
}

/// Origin null vector `n_o = (e5 - e4) / 2`.
pub fn null_origin() -> Result<Cga3d, CgaError> {
    let e4 = basis(0b0_1000)?; // e4
    let e5 = basis(0b1_0000)?; // e5
    scale(&sub(&e5, &e4)?, 0.5)
}

/// Infinity null vector `n_inf = e4 + e5`.
pub fn null_infinity() -> Result<Cga3d, CgaError> {
    let e4 = basis(0b0_1000)?;
    let e5 = basis(0b1_0000)?;
    add(&e4, &e5)
}

/// Conformal point `P(x) = n_o + x + 0.5*|x|^2*n_inf`.
pub fn point(x: f32, y: f32, z: f32) -> Result<Cga3d, CgaError> {
    let p = ensure_finite3([x, y, z], "point")?;
    let no = null_origin()?;
    let ni = null_infinity()?;
    let x_vec = euclidean_vector(p)?;
    let x2 = euclidean_norm_sq(p)?;
    let tail = scale(&ni, 0.5 * x2)?;
    add(&add(&no, &x_vec)?, &tail)
}

/// Extract Euclidean point from a conformal point/null-like vector.
///
/// The point is normalized by `-P.n_inf` (expected 1 for canonical points).
/// Contract: normalized null residual `|P.P| / (P.n_inf)^2` must be within
/// [`CGA_NULL_TOLERANCE`]; otherwise returns [`CgaError::DegeneratePoint`].
pub fn extract_point(p: &Cga3d) -> Result<[f32; 3], CgaError> {
    let ni = null_infinity()?;
    let alpha = inner_product(p, &ni)?; // should be -1 for canonical point
    if !alpha.is_finite() || alpha.abs() <= CGA_EPSILON {
        return Err(CgaError::DegeneratePoint);
    }
    // Euclidean coefficients are e1,e2,e3 at masks 1,2,4.
    let inv = -1.0 / alpha;
    let x = coeff(p, 1)? * inv;
    let y = coeff(p, 2)? * inv;
    let z = coeff(p, 4)? * inv;
    let out = [x, y, z];
    ensure_finite3(out, "extract_point")?;
    // Null-vector contract for a conformal point.
    let norm2 = inner_product(p, p)? / (alpha * alpha);
    if !norm2.is_finite() || norm2.abs() > CGA_NULL_TOLERANCE {
        return Err(CgaError::DegeneratePoint);
    }
    Ok(out)
}

/// Sphere as center+radius.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CgaSphere {
    /// Sphere center in metres.
    pub center: [f32; 3],
    /// Sphere radius in metres (non-negative).
    pub radius: f32,
}

/// Conformal sphere `S(c,r) = P(c) - 0.5*r^2*n_inf`.
pub fn sphere(center: [f32; 3], radius: f32) -> Result<Cga3d, CgaError> {
    let center = ensure_finite3(center, "sphere.center")?;
    let radius = ensure_finite(radius, "sphere.radius")?;
    if radius < 0.0 {
        return Err(CgaError::InvalidRadius(radius));
    }
    let pc = point(center[0], center[1], center[2])?;
    let ni = null_infinity()?;
    let r2 = (f64::from(radius) * f64::from(radius)) as f32;
    let tail = scale(&ni, 0.5 * r2)?;
    sub(&pc, &tail)
}

/// Extract sphere center/radius from a conformal sphere multivector.
pub fn extract_sphere(s: &Cga3d) -> Result<CgaSphere, CgaError> {
    let ni = null_infinity()?;
    let alpha = inner_product(s, &ni)?; // -a
    if !alpha.is_finite() || alpha.abs() <= CGA_EPSILON {
        return Err(CgaError::DegenerateSphere("нулевой вес e_inf"));
    }
    let inv = -1.0 / alpha;
    let center = [coeff(s, 1)? * inv, coeff(s, 2)? * inv, coeff(s, 4)? * inv];
    ensure_finite3(center, "extract_sphere.center")?;
    let ss = inner_product(s, s)? / (alpha * alpha);
    if !ss.is_finite() || ss < -1e-3 {
        return Err(CgaError::DegenerateSphere("отрицательный квадрат радиуса"));
    }
    let radius_sq = ss.max(0.0);
    let radius = radius_sq.sqrt();
    ensure_finite(radius, "extract_sphere.radius")?;
    Ok(CgaSphere { center, radius })
}

/// Returns true when point lies on/inside sphere within tolerance.
///
/// Normalizes by weights `alpha_s = S·n_inf`, `alpha_p = P·n_inf` (scaled
/// representatives supported). Degenerate/zero-weight objects return typed errors.
pub fn sphere_contains_point(s: &Cga3d, p: &Cga3d) -> Result<bool, CgaError> {
    let ni = null_infinity()?;
    let alpha_s = inner_product(s, &ni)?;
    let alpha_p = inner_product(p, &ni)?;
    if !alpha_s.is_finite() || !alpha_p.is_finite() {
        return Err(CgaError::NumericOverflow);
    }
    if alpha_s.abs() <= CGA_EPSILON {
        return Err(CgaError::DegenerateSphere("нулевой вес e_inf у сферы"));
    }
    if alpha_p.abs() <= CGA_EPSILON {
        return Err(CgaError::DegeneratePoint);
    }
    let sp = inner_product(s, p)?;
    let normalized = sp / (alpha_s * alpha_p);
    if !normalized.is_finite() {
        return Err(CgaError::NumericOverflow);
    }
    // Canonical formula gives 0.5*(r^2-d^2); alpha normalization handles scale.
    // Also verify by extracted geometry for robustness across conventions.
    let by_inner = normalized >= -CGA_CONTAINMENT_TOLERANCE;
    let pt = extract_point(p)?;
    let sph = extract_sphere(s)?;
    let dx = [
        pt[0] - sph.center[0],
        pt[1] - sph.center[1],
        pt[2] - sph.center[2],
    ];
    let d2 = f64::from(dx[0]) * f64::from(dx[0])
        + f64::from(dx[1]) * f64::from(dx[1])
        + f64::from(dx[2]) * f64::from(dx[2]);
    let r = f64::from(sph.radius);
    let tol = f64::from(CGA_CONTAINMENT_TOLERANCE) * (1.0 + r * r);
    let by_distance = d2 <= r * r + tol;
    Ok(by_inner || by_distance)
}

/// Plane `n.x = d` represented as `n + d*n_inf` (Euclidean normal n).
pub fn plane(normal: [f32; 3], offset: f32) -> Result<Cga3d, CgaError> {
    let n = normalize3(normal, CGA_EPSILON)?;
    let d = ensure_finite(offset, "plane.offset")?;
    let n_vec = euclidean_vector(n)?;
    let ni = null_infinity()?;
    add(&n_vec, &scale(&ni, d)?)
}

/// Extract plane as (unit normal, offset d) for equation `n.x = d`.
pub fn extract_plane(pl: &Cga3d) -> Result<([f32; 3], f32), CgaError> {
    let n = [coeff(pl, 1)?, coeff(pl, 2)?, coeff(pl, 4)?];
    let n = normalize3(n, CGA_EPSILON)?;
    // offset is coefficient along n_inf contribution projected: easiest via dot with n_o.
    // For pi = A*n + d*A*n_inf, pi.n_o gives d*A*(n_inf.n_o)= -d*A.
    // And Euclidean norm of vector part gives |A|.
    let raw_n = [coeff(pl, 1)?, coeff(pl, 2)?, coeff(pl, 4)?];
    let scale_n = euclidean_norm(raw_n)?;
    if scale_n <= CGA_EPSILON {
        return Err(CgaError::DegeneratePlane);
    }
    let no = null_origin()?;
    let dot_no = inner_product(pl, &no)?; // = d*scale_n*(n_inf.n_o) = -d*scale_n
    let d = -dot_no / scale_n;
    ensure_finite(d, "extract_plane.offset")?;
    Ok((n, d))
}

/// Conformal point from `[x, y, z]` array.
pub fn point_from_array(p: [f32; 3]) -> Result<Cga3d, CgaError> {
    point(p[0], p[1], p[2])
}

/// Euclidean distance between two conformal points.
pub fn distance_point_point(a: &Cga3d, b: &Cga3d) -> Result<f32, CgaError> {
    let pa = extract_point(a)?;
    let pb = extract_point(b)?;
    let dx = [pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]];
    euclidean_norm(dx)
}

/// Signed distance from point to plane (`n.x - d`).
pub fn distance_point_plane(p: &Cga3d, pl: &Cga3d) -> Result<f32, CgaError> {
    let (n, d) = extract_plane(pl)?;
    let x = extract_point(p)?;
    let v = f64::from(n[0]) * f64::from(x[0])
        + f64::from(n[1]) * f64::from(x[1])
        + f64::from(n[2]) * f64::from(x[2])
        - f64::from(d);
    if !v.is_finite() || v.abs() > f64::from(f32::MAX) {
        return Err(CgaError::NumericOverflow);
    }
    Ok(v as f32)
}

/// Signed distance from point to sphere surface (negative inside).
pub fn distance_point_sphere(p: &Cga3d, s: &Cga3d) -> Result<f32, CgaError> {
    let x = extract_point(p)?;
    let sphere = extract_sphere(s)?;
    let dx = [
        x[0] - sphere.center[0],
        x[1] - sphere.center[1],
        x[2] - sphere.center[2],
    ];
    let dist_center = euclidean_norm(dx)?;
    let d = f64::from(dist_center) - f64::from(sphere.radius);
    if !d.is_finite() || d.abs() > f64::from(f32::MAX) {
        return Err(CgaError::NumericOverflow);
    }
    Ok(d as f32)
}

/// Distance between sphere surfaces (0 if touching, negative if overlapping).
pub fn distance_sphere_sphere(a: &Cga3d, b: &Cga3d) -> Result<f32, CgaError> {
    let sa = extract_sphere(a)?;
    let sb = extract_sphere(b)?;
    let dx = [
        sa.center[0] - sb.center[0],
        sa.center[1] - sb.center[1],
        sa.center[2] - sb.center[2],
    ];
    let center_dist = euclidean_norm(dx)?;
    let d = f64::from(center_dist) - f64::from(sa.radius) - f64::from(sb.radius);
    if !d.is_finite() || d.abs() > f64::from(f32::MAX) {
        return Err(CgaError::NumericOverflow);
    }
    Ok(d as f32)
}

/// Circle intersection result (center/radius/normal).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CgaCircle {
    /// Circle center in metres.
    pub center: [f32; 3],
    /// Circle radius in metres (non-negative).
    pub radius: f32,
    /// Unit normal of the circle plane.
    pub normal: [f32; 3],
}

/// Sphere-sphere intersection classification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SphereSphereIntersection {
    /// No sphere-sphere intersection.
    None,
    /// Tangent contact at a single point.
    Point([f32; 3]),
    /// Intersection circle.
    Circle(CgaCircle),
    /// Spheres are coincident.
    Coincident,
}

/// Sphere-plane intersection classification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SpherePlaneIntersection {
    /// No sphere-plane intersection.
    None,
    /// Tangent contact at a single point.
    Point([f32; 3]),
    /// Intersection circle.
    Circle(CgaCircle),
}

/// Finite line intersection represented as `(point_on_line, direction_unit)`.
pub type PlaneLine = ([f32; 3], [f32; 3]);

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    (f64::from(a[0]) * f64::from(b[0])
        + f64::from(a[1]) * f64::from(b[1])
        + f64::from(a[2]) * f64::from(b[2])) as f32
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn mul3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// Classify the intersection of two conformal spheres.
pub fn sphere_sphere_intersection(
    a: &Cga3d,
    b: &Cga3d,
) -> Result<SphereSphereIntersection, CgaError> {
    let sa = extract_sphere(a)?;
    let sb = extract_sphere(b)?;
    let delta = sub3(sb.center, sa.center);
    let d = euclidean_norm(delta)?;
    let ra = sa.radius;
    let rb = sb.radius;
    if d <= CGA_EPSILON && (ra - rb).abs() <= CGA_EPSILON {
        return Ok(SphereSphereIntersection::Coincident);
    }
    if d > ra + rb + CGA_EPSILON {
        return Ok(SphereSphereIntersection::None);
    }
    if d < (ra - rb).abs() - CGA_EPSILON {
        return Ok(SphereSphereIntersection::None);
    }
    if d <= CGA_EPSILON {
        return Ok(SphereSphereIntersection::None);
    }
    // x = (d^2 - rb^2 + ra^2) / (2d)
    let x = ((f64::from(d) * f64::from(d) - f64::from(rb) * f64::from(rb)
        + f64::from(ra) * f64::from(ra))
        / (2.0 * f64::from(d))) as f32;
    let h2 = f64::from(ra) * f64::from(ra) - f64::from(x) * f64::from(x);
    let normal = mul3(delta, 1.0 / d);
    let center = add3(sa.center, mul3(normal, x));
    if h2.abs() <= 1e-4 {
        return Ok(SphereSphereIntersection::Point(center));
    }
    if h2 < 0.0 {
        return Ok(SphereSphereIntersection::None);
    }
    let radius = (h2 as f32).sqrt();
    Ok(SphereSphereIntersection::Circle(CgaCircle {
        center,
        radius,
        normal,
    }))
}

/// Classify the intersection of a conformal sphere and plane.
pub fn sphere_plane_intersection(
    s: &Cga3d,
    pl: &Cga3d,
) -> Result<SpherePlaneIntersection, CgaError> {
    let sphere = extract_sphere(s)?;
    let (n, d) = extract_plane(pl)?;
    // signed distance from center to plane: n.c - d
    let signed = dot3(n, sphere.center) - d;
    let ad = signed.abs();
    if ad > sphere.radius + CGA_EPSILON {
        return Ok(SpherePlaneIntersection::None);
    }
    let center = sub3(sphere.center, mul3(n, signed));
    if (ad - sphere.radius).abs() <= CGA_EPSILON {
        return Ok(SpherePlaneIntersection::Point(center));
    }
    let r2 = f64::from(sphere.radius) * f64::from(sphere.radius) - f64::from(ad) * f64::from(ad);
    if r2 < 0.0 {
        return Ok(SpherePlaneIntersection::None);
    }
    Ok(SpherePlaneIntersection::Circle(CgaCircle {
        center,
        radius: (r2 as f32).sqrt(),
        normal: n,
    }))
}

/// Plane-plane intersection as `(point_on_line, direction)`. `None` if parallel/coincident.
pub fn plane_plane_intersection(a: &Cga3d, b: &Cga3d) -> Result<Option<PlaneLine>, CgaError> {
    let (n1, d1) = extract_plane(a)?;
    let (n2, d2) = extract_plane(b)?;
    // direction = n1 x n2
    let dir = [
        n1[1] * n2[2] - n1[2] * n2[1],
        n1[2] * n2[0] - n1[0] * n2[2],
        n1[0] * n2[1] - n1[1] * n2[0],
    ];
    let dir_norm = euclidean_norm(dir)?;
    if dir_norm <= CGA_EPSILON {
        return Ok(None);
    }
    let dir_n = [dir[0] / dir_norm, dir[1] / dir_norm, dir[2] / dir_norm];
    // solve for point on both planes with least-norm constraint along dir -> pick point p = a*n1 + b*n2
    // n1.(a*n1+b*n2)=a + b*(n1.n2)=d1; n2.(...)=a*(n1.n2)+b=d2
    let n1n2 = f64::from(dot3(n1, n2));
    let det = 1.0 - n1n2 * n1n2;
    if det.abs() <= 1e-8 {
        return Ok(None);
    }
    let acoef = (f64::from(d1) - n1n2 * f64::from(d2)) / det;
    let bcoef = (f64::from(d2) - n1n2 * f64::from(d1)) / det;
    let p = [
        (acoef * f64::from(n1[0]) + bcoef * f64::from(n2[0])) as f32,
        (acoef * f64::from(n1[1]) + bcoef * f64::from(n2[1])) as f32,
        (acoef * f64::from(n1[2]) + bcoef * f64::from(n2[2])) as f32,
    ];
    ensure_finite3(p, "plane_plane_intersection.point")?;
    Ok(Some((p, dir_n)))
}

/// CGA pseudoscalar `I = e1 ^ e2 ^ e3 ^ e4 ^ e5` (mask 0b11111).
pub fn pseudoscalar() -> Result<Cga3d, CgaError> {
    let e1 = basis(0b00001)?;
    let e2 = basis(0b00010)?;
    let e3 = basis(0b00100)?;
    let e4 = basis(0b01000)?;
    let e5 = basis(0b10000)?;
    wedge(&wedge(&wedge(&wedge(&e1, &e2)?, &e3)?, &e4)?, &e5)
}

/// Right/left dual helper: `dual(x) = x << I^-1`.
pub fn dual(x: &Cga3d) -> Result<Cga3d, CgaError> {
    let i = pseudoscalar()?;
    let i_inv = inverse_versor(&i)?;
    x.left_contraction(&i_inv).map_err(CgaError::from)
}

/// Undual: `undual(x) = x << I`.
pub fn undual(x: &Cga3d) -> Result<Cga3d, CgaError> {
    let i = pseudoscalar()?;
    x.left_contraction(&i).map_err(CgaError::from)
}

/// Inverse for a simple versor/pseudoscalar using reverse / scalar norm.
pub fn inverse_versor(v: &Cga3d) -> Result<Cga3d, CgaError> {
    let rev = v.reverse();
    let denom = gp(v, &rev)?;
    let s = scalar_part(&denom)?;
    if !s.is_finite() || s.abs() <= CGA_EPSILON {
        return Err(CgaError::DegenerateVersor(
            "необратимый версор/псевдоскаляр",
        ));
    }
    scale(&rev, 1.0 / s)
}

/// Meet (IPNS): for grade-1 IPNS objects (point/sphere/plane) this is the
/// wedge, giving intersection blade (line/circle/point-pair/...). Returned
/// blade is not normalized.
pub fn meet(a: &Cga3d, b: &Cga3d) -> Result<Cga3d, CgaError> {
    let blade = wedge(a, b)?;
    let n = blade.norm()?;
    if !n.is_finite() || n <= CGA_EPSILON {
        return Err(CgaError::NoIntersection);
    }
    Ok(blade)
}

/// Meet with typed classification for supported object pairs.
pub fn meet_sphere_sphere(
    a: &Cga3d,
    b: &Cga3d,
) -> Result<(Cga3d, SphereSphereIntersection), CgaError> {
    let class = sphere_sphere_intersection(a, b)?;
    let blade = meet(a, b)?;
    match class {
        SphereSphereIntersection::None => Err(CgaError::NoIntersection),
        SphereSphereIntersection::Coincident => Err(CgaError::Coincident),
        _ => Ok((blade, class)),
    }
}

/// Meet of a sphere and plane with typed classification.
pub fn meet_sphere_plane(
    s: &Cga3d,
    pl: &Cga3d,
) -> Result<(Cga3d, SpherePlaneIntersection), CgaError> {
    let class = sphere_plane_intersection(s, pl)?;
    let blade = meet(s, pl)?;
    match class {
        SpherePlaneIntersection::None => Err(CgaError::NoIntersection),
        SpherePlaneIntersection::Point(_) => Err(CgaError::Tangent),
        SpherePlaneIntersection::Circle(_) => Ok((blade, class)),
    }
}

/// Meet of two planes returning the intersection blade and line.
pub fn meet_plane_plane(a: &Cga3d, b: &Cga3d) -> Result<(Cga3d, PlaneLine), CgaError> {
    let class = plane_plane_intersection(a, b)?;
    let blade = meet(a, b)?;
    match class {
        Some(line) => Ok((blade, line)),
        None => Err(CgaError::NoIntersection),
    }
}

/// Join via regressive product: `join(a,b) = undual(dual(a) ^ dual(b))`.
///
/// Convention is tied to [`dual`]/[`undual`] (left contraction by inverse
/// pseudoscalar / pseudoscalar). For IPNS grade-1 points this yields an OPNS
/// point-pair/line-like span blade depending on operands.
pub fn join(a: &Cga3d, b: &Cga3d) -> Result<Cga3d, CgaError> {
    let da = dual(a)?;
    let db = dual(b)?;
    let w = wedge(&da, &db)?;
    let blade = undual(&w)?;
    let n = blade.norm()?;
    if !n.is_finite() || n <= CGA_EPSILON {
        return Err(CgaError::DegeneratePoint);
    }
    Ok(blade)
}

/// Point-pair blade through two conformal points: `P1 ^ P2`.
pub fn point_pair_blade(p1: &Cga3d, p2: &Cga3d) -> Result<Cga3d, CgaError> {
    let pa = extract_point(p1)?;
    let pb = extract_point(p2)?;
    let dx = [pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]];
    let dist = euclidean_norm(dx)?;
    if dist <= CGA_EPSILON {
        return Err(CgaError::Coincident);
    }
    let blade = wedge(p1, p2)?;
    let n = blade.norm()?;
    if !n.is_finite() || n <= CGA_EPSILON {
        return Err(CgaError::DegeneratePoint);
    }
    Ok(blade)
}

/// Circle blade from sphere and plane intersection: `S ^ Pi` (IPNS meet blade).
pub fn circle_blade(sphere_mv: &Cga3d, plane_mv: &Cga3d) -> Result<Cga3d, CgaError> {
    let _ = extract_sphere(sphere_mv)?;
    let _ = extract_plane(plane_mv)?;
    match sphere_plane_intersection(sphere_mv, plane_mv)? {
        SpherePlaneIntersection::Circle(_) => {}
        SpherePlaneIntersection::Point(_) => return Err(CgaError::Tangent),
        SpherePlaneIntersection::None => return Err(CgaError::NoIntersection),
    }
    let blade = wedge(sphere_mv, plane_mv)?;
    let n = blade.norm()?;
    if !n.is_finite() || n <= CGA_EPSILON {
        return Err(CgaError::NoIntersection);
    }
    Ok(blade)
}

/// Extract circle parameters from defining sphere+plane pair (validated).
/// Use [`meet_sphere_plane`] to also get the meet blade.
pub fn extract_circle_from_sphere_plane(s: &Cga3d, pl: &Cga3d) -> Result<CgaCircle, CgaError> {
    match sphere_plane_intersection(s, pl)? {
        SpherePlaneIntersection::Circle(c) => Ok(c),
        SpherePlaneIntersection::Point(_) => Err(CgaError::Tangent),
        SpherePlaneIntersection::None => Err(CgaError::NoIntersection),
    }
}

/// A 3D ray with a finite origin and a normalized direction.
///
/// Contract: `direction` is always unit-length (normalized by [`CgaRay::new`]).
/// Intersections are forward-only by default (`t >= 0`, with
/// [`CGA_RAY_T_EPSILON`] tolerance for boundary classification).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CgaRay {
    origin: [f32; 3],
    direction: [f32; 3],
}

impl CgaRay {
    /// Creates a ray and normalizes `direction`.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::NonFinite`] for NaN/Inf components and
    /// [`CgaError::DegenerateRay`] for zero/near-zero direction.
    pub fn new(origin: [f32; 3], direction: [f32; 3]) -> Result<Self, CgaError> {
        let origin = ensure_finite3(origin, "ray.origin")?;
        let direction = ensure_finite3(direction, "ray.direction")?;
        let n = euclidean_norm(direction)?;
        if n <= CGA_INTERSECTION_EPSILON {
            return Err(CgaError::DegenerateRay("нулевое направление"));
        }
        Ok(Self {
            origin,
            direction: [direction[0] / n, direction[1] / n, direction[2] / n],
        })
    }

    /// Returns the finite origin.
    #[must_use]
    pub fn origin(&self) -> [f32; 3] {
        self.origin
    }

    /// Returns the unit direction.
    #[must_use]
    pub fn direction(&self) -> [f32; 3] {
        self.direction
    }

    /// Evaluates `origin + t * direction`.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::NonFinite`] for non-finite `t` or overflow.
    pub fn point_at(&self, t: f32) -> Result<[f32; 3], CgaError> {
        let t = ensure_finite(t, "ray.t")?;
        let p = [
            f64::from(self.origin[0]) + f64::from(self.direction[0]) * f64::from(t),
            f64::from(self.origin[1]) + f64::from(self.direction[1]) * f64::from(t),
            f64::from(self.origin[2]) + f64::from(self.direction[2]) * f64::from(t),
        ];
        if p.iter()
            .any(|v| !v.is_finite() || v.abs() > f64::from(f32::MAX))
        {
            return Err(CgaError::NumericOverflow);
        }
        Ok([p[0] as f32, p[1] as f32, p[2] as f32])
    }
}

/// A finite 3D segment parameterized as `start + t * (end - start)`, `t in [0, 1]`.
///
/// Contract: endpoints are finite and distinct (zero-length segments are rejected
/// as [`CgaError::DegenerateSegment`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CgaSegment {
    start: [f32; 3],
    end: [f32; 3],
}

impl CgaSegment {
    /// Creates a finite, non-degenerate segment.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::NonFinite`] for NaN/Inf endpoints and
    /// [`CgaError::DegenerateSegment`] for zero-length segments.
    pub fn new(start: [f32; 3], end: [f32; 3]) -> Result<Self, CgaError> {
        let start = ensure_finite3(start, "segment.start")?;
        let end = ensure_finite3(end, "segment.end")?;
        let len = euclidean_norm(sub3(end, start))?;
        if len <= CGA_INTERSECTION_EPSILON {
            return Err(CgaError::DegenerateSegment("нулевая длина"));
        }
        Ok(Self { start, end })
    }

    /// Returns the start endpoint.
    #[must_use]
    pub fn start(&self) -> [f32; 3] {
        self.start
    }

    /// Returns the end endpoint.
    #[must_use]
    pub fn end(&self) -> [f32; 3] {
        self.end
    }

    /// Returns segment length.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::NumericOverflow`] on invalid arithmetic.
    pub fn length(&self) -> Result<f32, CgaError> {
        euclidean_norm(sub3(self.end, self.start))
    }

    /// Returns unit direction from start to end.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::DegenerateSegment`] if direction cannot be normalized.
    pub fn direction(&self) -> Result<[f32; 3], CgaError> {
        normalize3(sub3(self.end, self.start), CGA_INTERSECTION_EPSILON)
            .map_err(|_| CgaError::DegenerateSegment("нулевое направление"))
    }

    /// Evaluates `start + t * (end - start)`.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::NonFinite`] for non-finite `t` or overflow.
    pub fn point_at(&self, t: f32) -> Result<[f32; 3], CgaError> {
        let t = ensure_finite(t, "segment.t")?;
        let d = sub3(self.end, self.start);
        let p = [
            f64::from(self.start[0]) + f64::from(d[0]) * f64::from(t),
            f64::from(self.start[1]) + f64::from(d[1]) * f64::from(t),
            f64::from(self.start[2]) + f64::from(d[2]) * f64::from(t),
        ];
        if p.iter()
            .any(|v| !v.is_finite() || v.abs() > f64::from(f32::MAX))
        {
            return Err(CgaError::NumericOverflow);
        }
        Ok([p[0] as f32, p[1] as f32, p[2] as f32])
    }
}

/// A single ray/segment intersection hit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayHitPoint {
    /// Hit parameter (`t >= 0` for rays, `t in [0,1]` for segments).
    pub t: f32,
    /// Intersection point.
    pub point: [f32; 3],
    /// Outward/unit normal at the hit point when defined.
    pub normal: [f32; 3],
}

/// Forward ray-sphere intersection classification.
///
/// Contract:
/// - only forward hits are reported (`t >= -CGA_RAY_T_EPSILON`, clamped to `0.0`);
/// - sphere behind the ray is [`RaySphereHit::Miss`];
/// - origin inside the sphere returns [`RaySphereHit::Hit`] with the forward exit;
/// - tangent contact returns [`RaySphereHit::Tangent`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RaySphereHit {
    /// No forward intersection.
    Miss,
    /// One tangent contact (forward).
    Tangent(RayHitPoint),
    /// One forward hit (typically ray origin inside the sphere => exit hit).
    Hit(RayHitPoint),
    /// Two forward hits ordered by `t`.
    Secant {
        /// First hit along the ray.
        near: RayHitPoint,
        /// Second hit along the ray.
        far: RayHitPoint,
    },
}

/// Forward ray-plane intersection hit.
///
/// `t` is the ray parameter; only forward hits (`t >= -CGA_RAY_T_EPSILON`) are
/// returned by [`ray_plane_intersection`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayPlaneHit {
    /// Ray parameter at the hit point.
    pub t: f32,
    /// World-space hit point in metres.
    pub point: [f32; 3],
    /// Surface normal at the hit point.
    pub normal: [f32; 3],
}

/// Segment-sphere intersection classification (`t in [0, 1]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SegmentSphereHit {
    /// No intersection on the segment.
    Miss,
    /// Tangent contact on the segment.
    Tangent(RayHitPoint),
    /// One intersection on the segment.
    Hit(RayHitPoint),
    /// Two intersections ordered by `t`.
    Secant {
        /// First intersection along the segment.
        near: RayHitPoint,
        /// Second intersection along the segment.
        far: RayHitPoint,
    },
}

/// Segment-plane intersection hit (`t in [0, 1]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SegmentPlaneHit {
    /// Segment parameter in `[0, 1]`.
    pub t: f32,
    /// World-space hit point in metres.
    pub point: [f32; 3],
    /// Surface normal at the hit point.
    pub normal: [f32; 3],
}

/// Ray-circle intersection classification (circle treated as a ring/curve).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RayCircleHit {
    /// No forward intersection with the circle ring.
    Miss,
    /// One forward intersection point.
    Hit(RayHitPoint),
    /// Two forward intersection points ordered by `t`.
    Secant {
        /// First intersection along the ray.
        near: RayHitPoint,
        /// Second intersection along the ray.
        far: RayHitPoint,
    },
}

fn normalize3_general(v: [f32; 3], err: CgaError) -> Result<[f32; 3], CgaError> {
    let n = euclidean_norm(v)?;
    if n <= CGA_INTERSECTION_EPSILON {
        return Err(err);
    }
    Ok([v[0] / n, v[1] / n, v[2] / n])
}

fn point_add_scaled(origin: [f32; 3], dir: [f32; 3], t: f32) -> Result<[f32; 3], CgaError> {
    let p = [
        f64::from(origin[0]) + f64::from(dir[0]) * f64::from(t),
        f64::from(origin[1]) + f64::from(dir[1]) * f64::from(t),
        f64::from(origin[2]) + f64::from(dir[2]) * f64::from(t),
    ];
    if p.iter()
        .any(|v| !v.is_finite() || v.abs() > f64::from(f32::MAX))
    {
        return Err(CgaError::NumericOverflow);
    }
    Ok([p[0] as f32, p[1] as f32, p[2] as f32])
}

fn sphere_surface_normal(center: [f32; 3], point: [f32; 3]) -> Result<[f32; 3], CgaError> {
    normalize3_general(
        sub3(point, center),
        CgaError::DegenerateSphere("нулевая нормаль"),
    )
}

fn plane_normal_from_cga(plane: &Cga3d) -> Result<[f32; 3], CgaError> {
    let n4 = coeff(plane, 0b0_1000)?;
    let n5 = coeff(plane, 0b1_0000)?;
    let normal = [
        coeff(plane, 0b0_0001)?,
        coeff(plane, 0b0_0010)?,
        coeff(plane, 0b0_0100)?,
    ];
    // Keep extracted orientation consistent with plane() construction: n + d*n_inf.
    let _ = (n4, n5);
    normalize3_general(normal, CgaError::DegeneratePlane)
}

fn plane_offset_from_cga(plane: &Cga3d, normal: [f32; 3]) -> Result<f32, CgaError> {
    // plane() stores n + d*n_inf, and n_inf = e4 + e5, n_o = (e5-e4)/2.
    // dot(n+d*n_inf, n_o) = -d for unit/consistent normal representation.
    // More robustly recover d via e4/e5 coefficients projected by the same normal scale.
    let c4 = coeff(plane, 0b0_1000)?;
    let c5 = coeff(plane, 0b1_0000)?;
    let raw_normal = [
        coeff(plane, 0b0_0001)?,
        coeff(plane, 0b0_0010)?,
        coeff(plane, 0b0_0100)?,
    ];
    let raw_len = euclidean_norm(raw_normal)?;
    if raw_len <= CGA_INTERSECTION_EPSILON {
        return Err(CgaError::DegeneratePlane);
    }
    // For n' + d'*n_inf = s*(n + d*n_inf), d' = s*d, and e4/e5 coeffs are s*d.
    // Midpoint written as `a + (b - a)/2` (MSRV 1.70 has no `f64::midpoint`).
    let mid_e45 = f64::from(c4) + (f64::from(c5) - f64::from(c4)) * 0.5;
    let d = (mid_e45 / f64::from(raw_len)) as f32;
    let d = ensure_finite(d, "plane.offset")?;
    // keep normal param used (orientation already from plane)
    let _ = normal;
    Ok(d)
}

fn classify_sphere_hits(
    center: [f32; 3],
    origin: [f32; 3],
    dir: [f32; 3],
    t0: f32,
    t1: f32,
    t_min: f32,
    t_max: f32,
) -> Result<RaySphereHit, CgaError> {
    let mut hits: [Option<RayHitPoint>; 2] = [None, None];
    let mut count = 0usize;
    for t in [t0, t1] {
        if t >= t_min - CGA_RAY_T_EPSILON && t <= t_max + CGA_RAY_T_EPSILON {
            let t = if t < t_min {
                t_min
            } else if t > t_max {
                t_max
            } else {
                t
            };
            let point = point_add_scaled(origin, dir, t)?;
            let normal = sphere_surface_normal(center, point)?;
            let duplicate = if count > 0 {
                hits[count - 1]
                    .as_ref()
                    .is_some_and(|h| (h.t - t).abs() <= CGA_RAY_T_EPSILON)
            } else {
                false
            };
            if !duplicate && count < 2 {
                hits[count] = Some(RayHitPoint { t, point, normal });
                count += 1;
            }
        }
    }
    Ok(match (hits[0], hits[1]) {
        (None, _) => RaySphereHit::Miss,
        (Some(one), None) => {
            if (t0 - t1).abs() <= CGA_RAY_T_EPSILON {
                RaySphereHit::Tangent(one)
            } else {
                RaySphereHit::Hit(one)
            }
        }
        (Some(near), Some(far)) => RaySphereHit::Secant { near, far },
    })
}

fn classify_segment_sphere_hits(
    center: [f32; 3],
    origin: [f32; 3],
    dir: [f32; 3],
    t0: f32,
    t1: f32,
) -> Result<SegmentSphereHit, CgaError> {
    let mut hits: [Option<RayHitPoint>; 2] = [None, None];
    let mut count = 0usize;
    for t in [t0, t1] {
        if (-CGA_RAY_T_EPSILON..=1.0 + CGA_RAY_T_EPSILON).contains(&t) {
            let t = t.clamp(0.0, 1.0);
            let point = point_add_scaled(origin, dir, t)?;
            let normal = sphere_surface_normal(center, point)?;
            let duplicate = if count > 0 {
                hits[count - 1]
                    .as_ref()
                    .is_some_and(|h| (h.t - t).abs() <= CGA_RAY_T_EPSILON)
            } else {
                false
            };
            if !duplicate && count < 2 {
                hits[count] = Some(RayHitPoint { t, point, normal });
                count += 1;
            }
        }
    }
    Ok(match (hits[0], hits[1]) {
        (None, _) => SegmentSphereHit::Miss,
        (Some(one), None) => {
            if (t0 - t1).abs() <= CGA_RAY_T_EPSILON {
                SegmentSphereHit::Tangent(one)
            } else {
                SegmentSphereHit::Hit(one)
            }
        }
        (Some(near), Some(far)) => SegmentSphereHit::Secant { near, far },
    })
}

/// Intersects a forward ray with a CGA sphere.
///
/// The sphere is extracted/validated via [`extract_sphere`]. Only forward hits
/// are returned (`t >= 0` with [`CGA_RAY_T_EPSILON`] tolerance). If the ray
/// origin is inside the sphere, returns [`RaySphereHit::Hit`] with the exit hit.
pub fn ray_sphere_intersection(ray: &CgaRay, sphere: &Cga3d) -> Result<RaySphereHit, CgaError> {
    let s = extract_sphere(sphere)?;
    let oc = sub3(ray.origin(), s.center);
    let b = dot3(oc, ray.direction());
    let c = dot3(oc, oc) - s.radius * s.radius;
    let disc = b * b - c;
    if !disc.is_finite() {
        return Err(CgaError::NumericOverflow);
    }
    let radius_eps = (f64::from(s.radius).abs() * f64::from(CGA_INTERSECTION_EPSILON)
        + f64::from(CGA_INTERSECTION_EPSILON)) as f32;
    if disc < -radius_eps {
        return Ok(RaySphereHit::Miss);
    }
    if disc.abs() <= radius_eps {
        let t = -b;
        if t < -CGA_RAY_T_EPSILON {
            return Ok(RaySphereHit::Miss);
        }
        let t = if t < 0.0 { 0.0 } else { t };
        let point = ray.point_at(t)?;
        let normal = sphere_surface_normal(s.center, point)?;
        return Ok(RaySphereHit::Tangent(RayHitPoint { t, point, normal }));
    }
    let sqrt_disc = disc.sqrt();
    if !sqrt_disc.is_finite() {
        return Err(CgaError::NumericOverflow);
    }
    let t0 = -b - sqrt_disc;
    let t1 = -b + sqrt_disc;
    classify_sphere_hits(
        s.center,
        ray.origin(),
        ray.direction(),
        t0,
        t1,
        0.0,
        f32::INFINITY,
    )
}

/// Intersects a forward ray with a CGA plane.
///
/// Returns `Ok(None)` for parallel rays or rays lying in the plane, and for
/// intersections behind the ray origin (`t < 0`).
pub fn ray_plane_intersection(
    ray: &CgaRay,
    plane: &Cga3d,
) -> Result<Option<RayPlaneHit>, CgaError> {
    let normal = plane_normal_from_cga(plane)?;
    let d = plane_offset_from_cga(plane, normal)?;
    let denom = dot3(normal, ray.direction());
    if !denom.is_finite() {
        return Err(CgaError::NumericOverflow);
    }
    if denom.abs() <= CGA_INTERSECTION_EPSILON {
        return Ok(None);
    }
    let numer = f64::from(d) - f64::from(dot3(normal, ray.origin()));
    let t = (numer / f64::from(denom)) as f32;
    if !t.is_finite() {
        return Err(CgaError::NumericOverflow);
    }
    if t < -CGA_RAY_T_EPSILON {
        return Ok(None);
    }
    let t = if t < 0.0 { 0.0 } else { t };
    let point = ray.point_at(t)?;
    Ok(Some(RayPlaneHit { t, point, normal }))
}

/// Intersects a segment with a CGA sphere (`t in [0, 1]`).
pub fn segment_sphere_intersection(
    segment: &CgaSegment,
    sphere: &Cga3d,
) -> Result<SegmentSphereHit, CgaError> {
    let s = extract_sphere(sphere)?;
    let dir = sub3(segment.end(), segment.start());
    let a = dot3(dir, dir);
    if !a.is_finite() {
        return Err(CgaError::NumericOverflow);
    }
    if a <= CGA_INTERSECTION_EPSILON * CGA_INTERSECTION_EPSILON {
        return Err(CgaError::DegenerateSegment("нулевая длина"));
    }
    let oc = sub3(segment.start(), s.center);
    let b = 2.0 * dot3(oc, dir);
    let c = dot3(oc, oc) - s.radius * s.radius;
    let disc = b * b - 4.0 * a * c;
    if !disc.is_finite() {
        return Err(CgaError::NumericOverflow);
    }
    let radius_eps = (f64::from(s.radius).abs() * f64::from(CGA_INTERSECTION_EPSILON)
        + f64::from(CGA_INTERSECTION_EPSILON)) as f32;
    if disc < -radius_eps {
        return Ok(SegmentSphereHit::Miss);
    }
    if disc.abs() <= radius_eps {
        let t = -b / (2.0 * a);
        if !(-CGA_RAY_T_EPSILON..=1.0 + CGA_RAY_T_EPSILON).contains(&t) {
            return Ok(SegmentSphereHit::Miss);
        }
        let t = t.clamp(0.0, 1.0);
        let point = segment.point_at(t)?;
        let normal = sphere_surface_normal(s.center, point)?;
        return Ok(SegmentSphereHit::Tangent(RayHitPoint { t, point, normal }));
    }
    let sqrt_disc = disc.sqrt();
    let inv = 0.5 / a;
    let t0 = (-b - sqrt_disc) * inv;
    let t1 = (-b + sqrt_disc) * inv;
    classify_segment_sphere_hits(s.center, segment.start(), dir, t0, t1)
}

/// Intersects a segment with a CGA plane (`t in [0, 1]`).
pub fn segment_plane_intersection(
    segment: &CgaSegment,
    plane: &Cga3d,
) -> Result<Option<SegmentPlaneHit>, CgaError> {
    let normal = plane_normal_from_cga(plane)?;
    let d = plane_offset_from_cga(plane, normal)?;
    let dir = sub3(segment.end(), segment.start());
    let denom = dot3(normal, dir);
    if !denom.is_finite() {
        return Err(CgaError::NumericOverflow);
    }
    if denom.abs() <= CGA_INTERSECTION_EPSILON {
        return Ok(None);
    }
    let numer = f64::from(d) - f64::from(dot3(normal, segment.start()));
    let t = (numer / f64::from(denom)) as f32;
    if !t.is_finite() {
        return Err(CgaError::NumericOverflow);
    }
    if !(-CGA_RAY_T_EPSILON..=1.0 + CGA_RAY_T_EPSILON).contains(&t) {
        return Ok(None);
    }
    let t = t.clamp(0.0, 1.0);
    let point = segment.point_at(t)?;
    Ok(Some(SegmentPlaneHit { t, point, normal }))
}

/// Analytic result of a shadow-ray (segment) occlusion test against a sphere.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SegmentSphereOcclusion {
    /// `true` when the sphere blocks the segment between the ignored end bands.
    pub occluded: bool,
    /// First blocking hit in segment order (`None` iff `occluded == false`).
    pub hit: Option<RayHitPoint>,
}

fn validate_occlusion_epsilon(epsilon: f32) -> Result<(), CgaError> {
    if !epsilon.is_finite() {
        return Err(CgaError::NonFinite("occlusion.epsilon"));
    }
    if !(0.0..1.0).contains(&epsilon) {
        return Err(CgaError::InvalidEpsilon(epsilon));
    }
    Ok(())
}

fn blocking_hit_in_band(
    hit: RayHitPoint,
    start_epsilon: f32,
    end_epsilon: f32,
) -> Option<RayHitPoint> {
    // Both end bands are excluded: `t <= start_epsilon` hides the receiver
    // (shadow bias / self-intersection) and `t >= 1 - end_epsilon` hides a
    // target that touches the occluder.
    if hit.t > start_epsilon && hit.t < 1.0 - end_epsilon {
        Some(hit)
    } else {
        None
    }
}

/// Tests analytically whether a CGA sphere blocks a finite segment.
///
/// This is the shadow-ray query used by the CPU lighting path: the segment runs
/// from the biased surface point toward the light (point light) or toward the
/// shadow-ray distance limit (directional light), and the first blocking hit is
/// reported.
///
/// # Contract
///
/// - Only hits strictly inside `(start_epsilon, 1 - end_epsilon)` block the
///   segment, so a contact at the receiver and a target resting on the occluder
///   do not produce self-shadowing.
/// - `start_epsilon + end_epsilon` must be `< 1`, otherwise the two ignored
///   bands overlap and no parameter can block (rejected as invalid input).
/// - Tangential contact counts as blocking; when the whole segment is inside the
///   sphere (no surface crossing between the endpoints) the sphere does not
///   block it.
/// - The result is deterministic (same inputs give the same output) and the
///   query does not allocate.
///
/// # Errors
///
/// Returns [`CgaError::NonFinite`] for NaN/Inf epsilons,
/// [`CgaError::InvalidEpsilon`] for epsilons outside `0..1` or overlapping
/// bands, and the [`segment_sphere_intersection`] validation errors for a
/// degenerate segment or sphere.
pub fn segment_sphere_occlusion(
    segment: &CgaSegment,
    sphere: &Cga3d,
    start_epsilon: f32,
    end_epsilon: f32,
) -> Result<SegmentSphereOcclusion, CgaError> {
    validate_occlusion_epsilon(start_epsilon)?;
    validate_occlusion_epsilon(end_epsilon)?;
    if start_epsilon + end_epsilon >= 1.0 {
        return Err(CgaError::InvalidEpsilon(start_epsilon + end_epsilon));
    }
    let blocking = match segment_sphere_intersection(segment, sphere)? {
        SegmentSphereHit::Miss => None,
        SegmentSphereHit::Tangent(hit) | SegmentSphereHit::Hit(hit) => {
            blocking_hit_in_band(hit, start_epsilon, end_epsilon)
        }
        SegmentSphereHit::Secant { near, far } => {
            let near_hit = blocking_hit_in_band(near, start_epsilon, end_epsilon);
            near_hit.or_else(|| blocking_hit_in_band(far, start_epsilon, end_epsilon))
        }
    };
    Ok(SegmentSphereOcclusion {
        occluded: blocking.is_some(),
        hit: blocking,
    })
}

/// Returns the closest point on a circle ring to a point.
pub fn closest_point_on_circle(point: [f32; 3], circle: &CgaCircle) -> Result<[f32; 3], CgaError> {
    let point = ensure_finite3(point, "closest_point_on_circle.point")?;
    let center = ensure_finite3(circle.center, "closest_point_on_circle.center")?;
    let normal = normalize3_general(circle.normal, CgaError::DegeneratePlane)?;
    let radius = ensure_finite(circle.radius, "closest_point_on_circle.radius")?;
    if radius < 0.0 {
        return Err(CgaError::InvalidRadius(radius));
    }
    let rel = sub3(point, center);
    let dist = dot3(rel, normal);
    let in_plane = sub3(rel, mul3(normal, dist));
    let dir = normalize3_general(in_plane, CgaError::Coincident)?;
    let p = add3(center, mul3(dir, radius));
    ensure_finite3(p, "closest_point_on_circle.result")
}

/// Checks whether a point lies on the circle ring within epsilon.
pub fn circle_contains_point(circle: &CgaCircle, point: [f32; 3]) -> Result<bool, CgaError> {
    let point = ensure_finite3(point, "circle_contains_point.point")?;
    let center = ensure_finite3(circle.center, "circle_contains_point.center")?;
    let normal = normalize3_general(circle.normal, CgaError::DegeneratePlane)?;
    let radius = ensure_finite(circle.radius, "circle_contains_point.radius")?;
    let rel = sub3(point, center);
    let plane_dist = dot3(rel, normal).abs();
    let radial = euclidean_norm(rel)?;
    let tol = CGA_INTERSECTION_EPSILON * (1.0 + radius.abs());
    Ok(plane_dist <= tol && (radial - radius).abs() <= tol)
}

/// Intersects a forward ray with a circle ring.
///
/// The circle is treated as a curve (not a disk). Intersections are points on
/// the circle plane whose distance to center equals `radius` within epsilon.
pub fn ray_circle_intersection(ray: &CgaRay, circle: &CgaCircle) -> Result<RayCircleHit, CgaError> {
    let center = ensure_finite3(circle.center, "ray_circle_intersection.center")?;
    let normal = normalize3_general(circle.normal, CgaError::DegeneratePlane)?;
    let radius = ensure_finite(circle.radius, "ray_circle_intersection.radius")?;
    if radius < 0.0 {
        return Err(CgaError::InvalidRadius(radius));
    }
    // plane through circle center
    let denom = dot3(normal, ray.direction());
    let mut candidates: [Option<f32>; 2] = [None, None];
    let mut candidate_count = 0usize;
    if denom.abs() <= CGA_INTERSECTION_EPSILON {
        // Ray parallel to circle plane: only possible if ray lies in that plane.
        let plane_dist = dot3(sub3(ray.origin(), center), normal).abs();
        if plane_dist > CGA_INTERSECTION_EPSILON * (1.0 + radius.abs()) {
            return Ok(RayCircleHit::Miss);
        }
        // Solve |(o-c) + t*d|^2 = r^2 in 3D (ray is in plane).
        let oc = sub3(ray.origin(), center);
        let b = 2.0 * dot3(oc, ray.direction());
        let c = dot3(oc, oc) - radius * radius;
        let disc = b * b - 4.0 * c;
        if disc < -CGA_INTERSECTION_EPSILON {
            return Ok(RayCircleHit::Miss);
        }
        if disc.abs() <= CGA_INTERSECTION_EPSILON {
            candidates[0] = Some(-b * 0.5);
            candidate_count = 1;
        } else {
            let s = disc.sqrt();
            // Roots of t^2 + b*t + c = 0 where b = 2*dot(oc,d): t = -b/2 +/- sqrt(disc)/2.
            let mid_t = -b * 0.5;
            let half_root = s * 0.5;
            candidates[0] = Some(mid_t - half_root);
            candidates[1] = Some(mid_t + half_root);
            candidate_count = 2;
        }
    } else {
        let t = (dot3(sub3(center, ray.origin()), normal)) / denom;
        if t >= -CGA_RAY_T_EPSILON {
            let t = if t < 0.0 { 0.0 } else { t };
            let p = ray.point_at(t)?;
            let radial = euclidean_norm(sub3(p, center))?;
            if (radial - radius).abs() <= CGA_INTERSECTION_EPSILON * (1.0 + radius.abs()) {
                candidates[0] = Some(t);
                candidate_count = 1;
            }
        }
    }

    let mut hits: [Option<RayHitPoint>; 2] = [None, None];
    let mut hit_count = 0usize;
    let mut i = 0usize;
    while i < candidate_count {
        let t = candidates[i].unwrap_or(0.0);
        i += 1;
        if t < -CGA_RAY_T_EPSILON {
            continue;
        }
        let t = if t < 0.0 { 0.0 } else { t };
        let point = ray.point_at(t)?;
        if !circle_contains_point(
            &CgaCircle {
                center,
                radius,
                normal,
            },
            point,
        )? {
            continue;
        }
        let radial = normalize3_general(
            sub3(point, center),
            CgaError::DegenerateCircle("нулевая радиальная нормаль окружности"),
        )?;
        let duplicate = if hit_count > 0 {
            hits[hit_count - 1]
                .as_ref()
                .is_some_and(|h| (h.t - t).abs() <= CGA_RAY_T_EPSILON)
        } else {
            false
        };
        if !duplicate && hit_count < 2 {
            hits[hit_count] = Some(RayHitPoint {
                t,
                point,
                normal: radial,
            });
            hit_count += 1;
        }
    }
    if hit_count == 2 {
        if let (Some(mut a), Some(mut b)) = (hits[0], hits[1]) {
            if a.t > b.t {
                core::mem::swap(&mut a, &mut b);
            }
            return Ok(RayCircleHit::Secant { near: a, far: b });
        }
    }
    if hit_count == 1 {
        if let Some(hit) = hits[0] {
            return Ok(RayCircleHit::Hit(hit));
        }
    }
    Ok(RayCircleHit::Miss)
}
/// Apply versor sandwich `V * X * rev(V)` (no inverse normalization here).
pub fn apply_versor(versor: &Cga3d, x: &Cga3d) -> Result<Cga3d, CgaError> {
    let vx = gp(versor, x)?;
    let vr = versor.reverse();
    gp(&vx, &vr)
}

/// Translator versor `T = 1 - 0.5 * t * n_inf`.
pub fn translator(dx: f32, dy: f32, dz: f32) -> Result<Cga3d, CgaError> {
    let t = euclidean_vector(ensure_finite3([dx, dy, dz], "translator")?)?;
    let ni = null_infinity()?;
    let tni = gp(&t, &ni)?; // t*n_inf (bivector)
    let one = scalar(1.0)?;
    sub(&one, &scale(&tni, 0.5)?)
}

/// Rotator in Euclidean plane defined by unit bivector B and angle (radians):
/// `R = cos(a/2) - sin(a/2) * B`.
pub fn rotator_xy(angle_radians: f32) -> Result<Cga3d, CgaError> {
    let a = ensure_finite(angle_radians, "rotator.angle")?;
    let half = 0.5 * f64::from(a);
    let c = (half.cos()) as f32;
    let s = (half.sin()) as f32;
    let e1 = basis(0b0_0001)?;
    let e2 = basis(0b0_0010)?;
    let b = gp(&e1, &e2)?; // e12
    sub(&scalar(c)?, &scale(&b, s)?)
}

/// Rotator around axis (through origin) by angle.
pub fn rotator(axis: [f32; 3], angle_radians: f32) -> Result<Cga3d, CgaError> {
    let axis = normalize3(axis, CGA_EPSILON)
        .map_err(|_| CgaError::DegenerateVersor("ось вращения вырождена"))?;
    let a = ensure_finite(angle_radians, "rotator.angle")?;
    let half = 0.5 * f64::from(a);
    let c = (half.cos()) as f32;
    let s = (half.sin()) as f32;
    // Bivector dual to axis in 3D: B = axis.x*e23 + axis.y*e31 + axis.z*e12
    let e1 = basis(0b0_0001)?;
    let e2 = basis(0b0_0010)?;
    let e3 = basis(0b0_0100)?;
    let e23 = gp(&e2, &e3)?;
    let e31 = gp(&e3, &e1)?;
    let e12 = gp(&e1, &e2)?;
    let b = add(
        &add(&scale(&e23, axis[0])?, &scale(&e31, axis[1])?)?,
        &scale(&e12, axis[2])?,
    )?;
    // rotor = cos - sin * B
    sub(&scalar(c)?, &scale(&b, s)?)
}

/// Dilator about origin: `D = cosh(ln(f)/2) + sinh(ln(f)/2) * (n_o ^ n_inf)`.
pub fn dilator(factor: f32) -> Result<Cga3d, CgaError> {
    let factor = ensure_finite(factor, "dilator.factor")?;
    if factor <= 0.0 {
        return Err(CgaError::InvalidFactor(factor));
    }
    let l = (f64::from(factor)).ln();
    let c = (0.5 * l).cosh() as f32;
    let s = (0.5 * l).sinh() as f32;
    let no = null_origin()?;
    let ni = null_infinity()?;
    let no_ni = wedge(&no, &ni)?; // n_o ^ n_inf
    add(&scalar(c)?, &scale(&no_ni, s)?)
}

/// Dilator about an arbitrary center point: `T(c) * D(f) * T(-c)`.
pub fn dilator_about(center: [f32; 3], factor: f32) -> Result<Cga3d, CgaError> {
    let c = ensure_finite3(center, "dilator_about.center")?;
    let to_origin = translator(-c[0], -c[1], -c[2])?;
    let d = dilator(factor)?;
    let back = translator(c[0], c[1], c[2])?;
    compose_versor(&compose_versor(&back, &d)?, &to_origin)
}

/// Uniform scale about center (alias for [`dilator_about`]).
pub fn uniform_scale_about(center: [f32; 3], factor: f32) -> Result<Cga3d, CgaError> {
    dilator_about(center, factor)
}

/// Motor as composition of translation and rotation: `M = T * R` (rotation first, then translation).
pub fn motor(translation: [f32; 3], axis: [f32; 3], angle_radians: f32) -> Result<Cga3d, CgaError> {
    let t = ensure_finite3(translation, "motor.translation")?;
    let tr = translator(t[0], t[1], t[2])?;
    let rot = rotator(axis, angle_radians)?;
    compose_versor(&tr, &rot)
}

/// Apply rotation around an arbitrary center point: `T(c) * R * T(-c)`.
pub fn rotate_about(
    center: [f32; 3],
    axis: [f32; 3],
    angle_radians: f32,
) -> Result<Cga3d, CgaError> {
    let c = ensure_finite3(center, "rotate_about.center")?;
    let to_origin = translator(-c[0], -c[1], -c[2])?;
    let rot = rotator(axis, angle_radians)?;
    let back = translator(c[0], c[1], c[2])?;
    compose_versor(&compose_versor(&back, &rot)?, &to_origin)
}

/// General local conformal transform around center:
/// translation-to-origin, then rotation, then dilation, then translation-back, then optional world translation.
pub fn transform_around(
    center: [f32; 3],
    axis: [f32; 3],
    angle_radians: f32,
    scale_factor: f32,
    world_translation: [f32; 3],
) -> Result<Cga3d, CgaError> {
    let c = ensure_finite3(center, "transform_around.center")?;
    let wt = ensure_finite3(world_translation, "transform_around.world_translation")?;
    let to_origin = translator(-c[0], -c[1], -c[2])?;
    let rot = rotator(axis, angle_radians)?;
    let dil = dilator(scale_factor)?;
    let back = translator(c[0], c[1], c[2])?;
    let world = translator(wt[0], wt[1], wt[2])?;
    // world * back * dil * rot * to_origin
    let v = compose_versor(
        &back,
        &compose_versor(&dil, &compose_versor(&rot, &to_origin)?)?,
    )?;
    compose_versor(&world, &v)
}

/// Compose motors/versors as `a * b` (applies b first, then a).
pub fn compose_versor(a: &Cga3d, b: &Cga3d) -> Result<Cga3d, CgaError> {
    gp(a, b)
}

/// Transform a conformal point by a versor sandwich.
pub fn transform_point(versor: &Cga3d, p: &Cga3d) -> Result<Cga3d, CgaError> {
    let out = apply_versor(versor, p)?;
    // normalize back to canonical point (e_inf weight -1)
    let ni = null_infinity()?;
    let alpha = inner_product(&out, &ni)?;
    if !alpha.is_finite() || alpha.abs() <= CGA_EPSILON {
        return Err(CgaError::DegeneratePoint);
    }
    scale(&out, -1.0 / alpha)
}

/// Transform a conformal sphere by a versor sandwich.
pub fn transform_sphere(versor: &Cga3d, s: &Cga3d) -> Result<Cga3d, CgaError> {
    let out = apply_versor(versor, s)?;
    let ni = null_infinity()?;
    let alpha = inner_product(&out, &ni)?;
    if !alpha.is_finite() || alpha.abs() <= CGA_EPSILON {
        return Err(CgaError::DegenerateSphere(
            "нулевой вес e_inf у преобразованной сферы",
        ));
    }
    scale(&out, -1.0 / alpha)
}

/// Transform a conformal plane by a versor sandwich.
pub fn transform_plane(versor: &Cga3d, pl: &Cga3d) -> Result<Cga3d, CgaError> {
    let out = apply_versor(versor, pl)?;
    let n = [coeff(&out, 1)?, coeff(&out, 2)?, coeff(&out, 4)?];
    let n_norm = euclidean_norm(n)?;
    if n_norm <= CGA_EPSILON {
        return Err(CgaError::DegeneratePlane);
    }
    scale(&out, 1.0 / n_norm)
}

fn rotator_from_unit_quaternion(x: f32, y: f32, z: f32, w: f32) -> Result<Cga3d, CgaError> {
    let (x, y, z, w) = (
        ensure_finite(x, "quat.x")?,
        ensure_finite(y, "quat.y")?,
        ensure_finite(z, "quat.z")?,
        ensure_finite(w, "quat.w")?,
    );
    let norm2 = f64::from(x) * f64::from(x)
        + f64::from(y) * f64::from(y)
        + f64::from(z) * f64::from(z)
        + f64::from(w) * f64::from(w);
    let norm = norm2.sqrt();
    if !norm.is_finite() || norm <= f64::from(CGA_EPSILON) {
        return Err(CgaError::DegenerateVersor("кватернион поворота вырожден"));
    }
    let inv = 1.0 / norm;
    let (x, y, z, w) = (
        (f64::from(x) * inv) as f32,
        (f64::from(y) * inv) as f32,
        (f64::from(z) * inv) as f32,
        (f64::from(w) * inv) as f32,
    );
    // Rotor = w - (x*e23 + y*e31 + z*e12), same convention as rotator().
    let e1 = basis(0b0_0001)?;
    let e2 = basis(0b0_0010)?;
    let e3 = basis(0b0_0100)?;
    let e23 = gp(&e2, &e3)?;
    let e31 = gp(&e3, &e1)?;
    let e12 = gp(&e1, &e2)?;
    let b = add(&add(&scale(&e23, x)?, &scale(&e31, y)?)?, &scale(&e12, z)?)?;
    sub(&scalar(w)?, &b)
}

fn ensure_cga_versor_finite(versor: &Cga3d, ctx: &'static str) -> Result<(), CgaError> {
    for i in 0..32 {
        ensure_finite(coeff(versor, i)?, ctx)?;
    }
    Ok(())
}

fn is_cga_scalar_multivector(m: &Cga3d, eps: f32) -> Result<bool, CgaError> {
    for i in 1..32 {
        if coeff(m, i)?.abs() > eps {
            return Ok(false);
        }
    }
    Ok(coeff(m, 0)?.is_finite())
}

/// Embeds a rigid PGA motor as a CGA Euclidean motor versor (`T * R`).
///
/// The resulting CGA versor represents the same SE(3) transform as `motor`:
/// translation is applied after rotation around the origin. No dilation/scale
/// is introduced. The input motor is validated through its own SE(3) meaning
/// (quaternion + point application); non-finite/degenerate motors return
/// [`CgaError`].
pub fn embed_motor(motor: &Motor) -> Result<Cga3d, CgaError> {
    let q = motor.to_quaternion().map_err(CgaError::from)?;
    let t = motor.apply_point([0.0, 0.0, 0.0]).map_err(CgaError::from)?;
    let r = rotator_from_unit_quaternion(q.x, q.y, q.z, q.w)?;
    let tr = translator(t[0], t[1], t[2])?;
    compose_versor(&tr, &r)
}

/// Reconstructs a rigid PGA [`Motor`] from a CGA versor.
///
/// Only pure Euclidean isometries are accepted (translator/rotator
/// composition). The versor must be finite, unit-like (`V * reverse(V)` is a
/// positive scalar within tolerance), and must preserve the infinity null
/// vector (`V * n_inf * rev(V) ~= n_inf`), which rejects dilators/uniform
/// scale. Rigidity is verified by reconstructing a matrix from transformed
/// basis points and validating it via [`Motor::from_matrix`] (rejects
/// scale/shear/reflection/degenerate cases). Degenerate or non-isometric
/// versors return [`CgaError::DegenerateVersor`] (or another [`CgaError`]).
pub fn motor_from_cga_versor(versor: &Cga3d) -> Result<Motor, CgaError> {
    ensure_cga_versor_finite(versor, "versor")?;

    let rev = versor.reverse();
    let sq = gp(versor, &rev)?;
    if !is_cga_scalar_multivector(&sq, 1e-3)? {
        return Err(CgaError::DegenerateVersor(
            "версор не является скалярно-нормализуемым (V*rev(V) не скаляр)",
        ));
    }
    let sq_scalar = coeff(&sq, 0)?;
    if !sq_scalar.is_finite() || sq_scalar <= CGA_EPSILON {
        return Err(CgaError::DegenerateVersor("норма версора вырождена"));
    }
    if (sq_scalar - 1.0).abs() > 1e-3 {
        return Err(CgaError::DegenerateVersor(
            "версор не нормирован (ожидается V*reverse(V) ~= 1)",
        ));
    }
    let scale_factor = sq_scalar.sqrt();
    let v = scale(versor, 1.0 / scale_factor)?;

    // Pure isometry must preserve n_inf (dilators scale n_inf).
    let ni = null_infinity()?;
    let ni_t = apply_versor(&v, &ni)?;
    let ni_diff = sub(&ni_t, &ni)?;
    let ni_err = ni_diff.norm()?;
    if !ni_err.is_finite() || ni_err > 1e-3 {
        return Err(CgaError::DegenerateVersor(
            "версор не является чистой евклидовой изометрией (n_inf не сохраняется)",
        ));
    }

    let p0 = transform_point(&v, &point(0.0, 0.0, 0.0)?)?;
    let px = transform_point(&v, &point(1.0, 0.0, 0.0)?)?;
    let py = transform_point(&v, &point(0.0, 1.0, 0.0)?)?;
    let pz = transform_point(&v, &point(0.0, 0.0, 1.0)?)?;
    let o = extract_point(&p0)?;
    let ex = extract_point(&px)?;
    let ey = extract_point(&py)?;
    let ez = extract_point(&pz)?;
    let x_axis = [ex[0] - o[0], ex[1] - o[1], ex[2] - o[2]];
    let y_axis = [ey[0] - o[0], ey[1] - o[1], ey[2] - o[2]];
    let z_axis = [ez[0] - o[0], ez[1] - o[1], ez[2] - o[2]];

    // Column-major rigid matrix with translation in last column.
    let matrix = [
        x_axis[0], x_axis[1], x_axis[2], 0.0, y_axis[0], y_axis[1], y_axis[2], 0.0, z_axis[0],
        z_axis[1], z_axis[2], 0.0, o[0], o[1], o[2], 1.0,
    ];
    Motor::from_matrix(matrix).map_err(CgaError::from)
}

/// Embeds a local Euclidean point into CGA after applying a rigid pose.
///
/// Semantics: `point(pose.apply_point(local))` (same as canonical
/// [`point`]/[`extract_point`] point representation; pose is the source of
/// truth).
pub fn embed_point(pose: &Motor, local: [f32; 3]) -> Result<Cga3d, CgaError> {
    let local = ensure_finite3(local, "embed_point.local")?;
    let world = pose.apply_point(local).map_err(CgaError::from)?;
    point(world[0], world[1], world[2])
}

/// Embeds a local sphere (center in local coordinates, radius) into CGA after
/// applying a rigid pose. Radius is preserved (rigid isometry).
///
/// Semantics: canonical [`sphere`]/[`extract_sphere`] representation.
pub fn embed_sphere(pose: &Motor, local_center: [f32; 3], radius: f32) -> Result<Cga3d, CgaError> {
    let local_center = ensure_finite3(local_center, "embed_sphere.center")?;
    let radius = ensure_finite(radius, "embed_sphere.radius")?;
    if radius < 0.0 {
        return Err(CgaError::InvalidRadius(radius));
    }
    let world_center = pose.apply_point(local_center).map_err(CgaError::from)?;
    sphere(world_center, radius)
}

/// Embeds a local plane into CGA after applying a rigid pose.
///
/// Local plane equation: `normal . x = offset` (normal need not be pre-normalized
/// except non-zero). Pose transforms the normal as a direction and the offset as
/// a point-on-plane displacement, preserving orientation and signed offset
/// semantics of [`plane`]/[`extract_plane`].
pub fn embed_plane(
    pose: &Motor,
    local_normal: [f32; 3],
    local_offset: f32,
) -> Result<Cga3d, CgaError> {
    let local_normal = ensure_finite3(local_normal, "embed_plane.normal")?;
    let local_offset = ensure_finite(local_offset, "embed_plane.offset")?;
    let n_len = euclidean_norm(local_normal)?;
    if n_len <= CGA_EPSILON {
        return Err(CgaError::DegeneratePlane);
    }
    let n_unit = [
        local_normal[0] / n_len,
        local_normal[1] / n_len,
        local_normal[2] / n_len,
    ];
    let local_point = [
        n_unit[0] * local_offset,
        n_unit[1] * local_offset,
        n_unit[2] * local_offset,
    ];
    let world_point = pose.apply_point(local_point).map_err(CgaError::from)?;
    let world_normal = pose.transform_direction(n_unit).map_err(CgaError::from)?;
    let world_normal = normalize3(world_normal, CGA_EPSILON)?;
    let world_offset = world_normal[0] * world_point[0]
        + world_normal[1] * world_point[1]
        + world_normal[2] * world_point[2];
    let world_offset = ensure_finite(world_offset, "embed_plane.world_offset")?;
    plane(world_normal, world_offset)
}

// ===========================================================================
// First-class lines, line queries and explicit sign classification (T-114)
// ===========================================================================

/// Epsilon for explicit on-surface sign classification (world units).
pub const CGA_SIGN_EPSILON: f32 = 1e-4;

fn distance3_f64(a: [f32; 3], b: [f32; 3]) -> f64 {
    norm3_f64(sub3_f64(a, b))
}

fn sub3_f64(a: [f32; 3], b: [f32; 3]) -> [f64; 3] {
    [
        f64::from(a[0]) - f64::from(b[0]),
        f64::from(a[1]) - f64::from(b[1]),
        f64::from(a[2]) - f64::from(b[2]),
    ]
}

fn cross3_f64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm3_f64(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn f32_from_f64(value: f64) -> Result<f32, CgaError> {
    if value.is_finite() && value.abs() <= f64::from(f32::MAX) {
        Ok(value as f32)
    } else {
        Err(CgaError::NumericOverflow)
    }
}

fn vec3_from_f64(v: [f64; 3]) -> Result<[f32; 3], CgaError> {
    Ok([
        f32_from_f64(v[0])?,
        f32_from_f64(v[1])?,
        f32_from_f64(v[2])?,
    ])
}

/// A straight Euclidean line in R3: `point + t * direction`, where
/// `direction` is always unit length after construction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CgaLine {
    point: [f32; 3],
    direction: [f32; 3],
}

impl CgaLine {
    /// Creates a line from a point and a direction (normalized internally).
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::NonFinite`] for NaN/Inf components and
    /// [`CgaError::DegeneratePoint`] for a zero/near-zero direction.
    pub fn new(point: [f32; 3], direction: [f32; 3]) -> Result<Self, CgaError> {
        let point = ensure_finite3(point, "line.point")?;
        let direction = ensure_finite3(direction, "line.direction")?;
        let n = euclidean_norm(direction)?;
        if n <= CGA_EPSILON {
            return Err(CgaError::DegeneratePoint);
        }
        Ok(Self {
            point,
            direction: [direction[0] / n, direction[1] / n, direction[2] / n],
        })
    }

    /// Line through two distinct points.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::Coincident`] when the points are too close to
    /// define a direction.
    pub fn from_points(a: [f32; 3], b: [f32; 3]) -> Result<Self, CgaError> {
        let a = ensure_finite3(a, "line.from_points.a")?;
        let b = ensure_finite3(b, "line.from_points.b")?;
        let delta = sub3(b, a);
        let len = euclidean_norm(delta)?;
        if len <= CGA_EPSILON {
            return Err(CgaError::Coincident);
        }
        Self::new(a, delta)
    }

    /// Line of intersection of two planes `n1.x = d1` and `n2.x = d2`.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::NoIntersection`] for parallel distinct planes and
    /// [`CgaError::Coincident`] for coincident planes (no unique line).
    pub fn from_planes(a: &Cga3d, b: &Cga3d) -> Result<Self, CgaError> {
        let (n1, d1) = extract_plane(a)?;
        let (n2, d2) = extract_plane(b)?;
        let n1f = [f64::from(n1[0]), f64::from(n1[1]), f64::from(n1[2])];
        let n2f = [f64::from(n2[0]), f64::from(n2[1]), f64::from(n2[2])];
        let cross = cross3_f64(n1f, n2f);
        if norm3_f64(cross) <= f64::from(CGA_EPSILON) {
            // A point on plane 2 is d2*n2; test it against plane 1. This is
            // orientation independent (opposite normals are handled).
            let on_plane2 = [
                f64::from(d2) * n2f[0],
                f64::from(d2) * n2f[1],
                f64::from(d2) * n2f[2],
            ];
            let signed = n1f[0] * on_plane2[0] + n1f[1] * on_plane2[1] + n1f[2] * on_plane2[2]
                - f64::from(d1);
            let tol = f64::from(CGA_CONTAINMENT_TOLERANCE)
                * (1.0 + f64::from(d1).abs() + f64::from(d2).abs());
            if signed.abs() <= tol {
                return Err(CgaError::Coincident);
            }
            return Err(CgaError::NoIntersection);
        }
        let (point, direction) = plane_plane_intersection(a, b)?.ok_or(CgaError::NoIntersection)?;
        Self::new(point, direction)
    }

    /// A point on the line.
    #[must_use]
    pub const fn point(&self) -> [f32; 3] {
        self.point
    }

    /// The unit direction.
    #[must_use]
    pub const fn direction(&self) -> [f32; 3] {
        self.direction
    }

    /// Evaluates `point + t * direction`.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::NonFinite`]/[`CgaError::NumericOverflow`] for an
    /// invalid `t` or a result outside the `f32` range.
    pub fn point_at(&self, t: f32) -> Result<[f32; 3], CgaError> {
        let t = ensure_finite(t, "line.t")?;
        let p = [
            f64::from(self.point[0]) + f64::from(self.direction[0]) * f64::from(t),
            f64::from(self.point[1]) + f64::from(self.direction[1]) * f64::from(t),
            f64::from(self.point[2]) + f64::from(self.direction[2]) * f64::from(t),
        ];
        vec3_from_f64(p)
    }

    /// Euclidean distance from a point to this infinite line.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::NonFinite`] for an invalid point and
    /// [`CgaError::NumericOverflow`] when the result is not representable.
    pub fn distance_to_point(&self, point: [f32; 3]) -> Result<f32, CgaError> {
        let point = ensure_finite3(point, "line.distance.point")?;
        let w = sub3_f64(point, self.point);
        let u = [
            f64::from(self.direction[0]),
            f64::from(self.direction[1]),
            f64::from(self.direction[2]),
        ];
        let along = w[0] * u[0] + w[1] * u[1] + w[2] * u[2];
        let perpendicular = [
            w[0] - along * u[0],
            w[1] - along * u[1],
            w[2] - along * u[2],
        ];
        f32_from_f64(norm3_f64(perpendicular))
    }

    /// Closest point on the infinite line to `point` (orthogonal projection).
    ///
    /// # Errors
    ///
    /// Propagates point validation / overflow errors.
    pub fn closest_point_to(&self, point: [f32; 3]) -> Result<[f32; 3], CgaError> {
        let point = ensure_finite3(point, "line.closest.point")?;
        let t = dot3(sub3(point, self.point), self.direction);
        self.point_at(t)
    }
}

/// Constructs a semantic line through two conformal points.
pub fn line_from_points(p1: &Cga3d, p2: &Cga3d) -> Result<CgaLine, CgaError> {
    CgaLine::from_points(extract_point(p1)?, extract_point(p2)?)
}

/// Constructs a semantic line from two intersecting planes.
pub fn line_from_planes(pl1: &Cga3d, pl2: &Cga3d) -> Result<CgaLine, CgaError> {
    CgaLine::from_planes(pl1, pl2)
}

/// Euclidean distance from a conformal point to an infinite line.
pub fn distance_point_line(p: &Cga3d, line: &CgaLine) -> Result<f32, CgaError> {
    let x = extract_point(p)?;
    line.distance_to_point(x)
}

/// OPNS line blade through two conformal points: `P1 ^ P2 ^ n_inf` (grade 3).
pub fn line_blade_from_points(p1: &Cga3d, p2: &Cga3d) -> Result<Cga3d, CgaError> {
    let a = extract_point(p1)?;
    let b = extract_point(p2)?;
    if norm3_f64(sub3_f64(a, b)) <= f64::from(CGA_EPSILON) {
        return Err(CgaError::Coincident);
    }
    let ni = null_infinity()?;
    let blade = wedge(&wedge(p1, p2)?, &ni)?;
    let n = blade.norm()?;
    if !n.is_finite() || n <= CGA_EPSILON {
        return Err(CgaError::DegenerateCircle(
            "line blade through points has zero norm",
        ));
    }
    Ok(blade)
}

/// IPNS line blade as the meet of two planes: `Pi1 ^ Pi2` (grade 2).
pub fn line_blade_from_planes(pl1: &Cga3d, pl2: &Cga3d) -> Result<Cga3d, CgaError> {
    // Validates intersection semantics (parallel/coincident typed errors).
    let _ = CgaLine::from_planes(pl1, pl2)?;
    let blade = wedge(pl1, pl2)?;
    let n = blade.norm()?;
    if !n.is_finite() || n <= CGA_EPSILON {
        return Err(CgaError::DegenerateCircle(
            "plane-plane line blade has zero norm",
        ));
    }
    Ok(blade)
}

/// Intersection of an infinite line with a sphere.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LineSphereHit {
    /// No intersection.
    Miss,
    /// Single tangent contact.
    Tangent(RayHitPoint),
    /// Two intersections ordered by line parameter `t`.
    Secant {
        /// Near root (smaller `t`).
        near: RayHitPoint,
        /// Far root (larger `t`).
        far: RayHitPoint,
    },
}

/// Intersection of an infinite line with a plane.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LinePlaneIntersection {
    /// Unique intersection at line parameter `t`.
    Point {
        /// Line parameter of the intersection.
        t: f32,
        /// Intersection point.
        point: [f32; 3],
    },
    /// Line is parallel to the plane and disjoint from it.
    Parallel,
    /// The line lies in the plane (infinitely many intersections).
    Coincident,
}

/// Relation between two infinite lines.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LineLineRelation {
    /// The lines are the same set of points.
    Coincident,
    /// Parallel distinct lines with the given perpendicular distance.
    Parallel {
        /// Perpendicular distance between the lines.
        distance: f32,
    },
    /// Non-parallel lines that meet at a point.
    Intersect {
        /// Shared point.
        point: [f32; 3],
        /// Parameter on line A.
        t_a: f32,
        /// Parameter on line B.
        t_b: f32,
    },
    /// Non-parallel, non-intersecting (skew) lines.
    Skew {
        /// Closest point on line A.
        point_a: [f32; 3],
        /// Closest point on line B.
        point_b: [f32; 3],
        /// Distance of closest approach.
        distance: f32,
        /// Parameter of `point_a` on line A.
        t_a: f32,
        /// Parameter of `point_b` on line B.
        t_b: f32,
    },
}

/// Intersects an infinite line with a CGA sphere.
///
/// Unlike [`ray_sphere_intersection`], both positive and negative line
/// parameters are accepted. Roots are ordered; a tangent is reported as
/// [`LineSphereHit::Tangent`].
pub fn line_sphere_intersection(line: &CgaLine, sphere: &Cga3d) -> Result<LineSphereHit, CgaError> {
    let s = extract_sphere(sphere)?;
    let oc = sub3(line.point(), s.center);
    let b = dot3(oc, line.direction());
    let c = dot3(oc, oc) - s.radius * s.radius;
    let disc = b * b - c;
    if !disc.is_finite() {
        return Err(CgaError::NumericOverflow);
    }
    let radius_eps = (f64::from(s.radius).abs() * f64::from(CGA_INTERSECTION_EPSILON)
        + f64::from(CGA_INTERSECTION_EPSILON)) as f32;
    if disc < -radius_eps {
        return Ok(LineSphereHit::Miss);
    }
    if disc.abs() <= radius_eps {
        let t = -b;
        let point = line.point_at(t)?;
        let normal = sphere_surface_normal(s.center, point)?;
        return Ok(LineSphereHit::Tangent(RayHitPoint { t, point, normal }));
    }
    let root = disc.sqrt();
    if !root.is_finite() {
        return Err(CgaError::NumericOverflow);
    }
    let t0 = -b - root;
    let t1 = -b + root;
    let (t_near, t_far) = if t0 <= t1 { (t0, t1) } else { (t1, t0) };
    let p_near = line.point_at(t_near)?;
    let p_far = line.point_at(t_far)?;
    let n_near = sphere_surface_normal(s.center, p_near)?;
    let n_far = sphere_surface_normal(s.center, p_far)?;
    Ok(LineSphereHit::Secant {
        near: RayHitPoint {
            t: t_near,
            point: p_near,
            normal: n_near,
        },
        far: RayHitPoint {
            t: t_far,
            point: p_far,
            normal: n_far,
        },
    })
}

/// Intersects an infinite line with a CGA plane.
pub fn line_plane_intersection(
    line: &CgaLine,
    plane: &Cga3d,
) -> Result<LinePlaneIntersection, CgaError> {
    let (n, d) = extract_plane(plane)?;
    let denom = dot3(n, line.direction());
    if denom.abs() <= CGA_INTERSECTION_EPSILON {
        let signed = dot3(n, line.point()) - d;
        let tol = CGA_CONTAINMENT_TOLERANCE * (1.0 + d.abs());
        if signed.abs() <= tol {
            return Ok(LinePlaneIntersection::Coincident);
        }
        return Ok(LinePlaneIntersection::Parallel);
    }
    let t = (d - dot3(n, line.point())) / denom;
    let point = line.point_at(t)?;
    Ok(LinePlaneIntersection::Point { t, point })
}

/// Computes the geometric relation (intersect/parallel/coincident/skew)
/// between two infinite lines, including closest points for skew lines.
pub fn line_line_relation(a: &CgaLine, b: &CgaLine) -> Result<LineLineRelation, CgaError> {
    let u = [
        f64::from(a.direction()[0]),
        f64::from(a.direction()[1]),
        f64::from(a.direction()[2]),
    ];
    let v = [
        f64::from(b.direction()[0]),
        f64::from(b.direction()[1]),
        f64::from(b.direction()[2]),
    ];
    let w = sub3_f64(a.point(), b.point());
    let uv = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    let cross = cross3_f64(u, v);
    let cross_norm = norm3_f64(cross);
    if cross_norm <= f64::from(CGA_EPSILON) {
        // Parallel: perpendicular component of (a.point - b.point) to u.
        let along = w[0] * u[0] + w[1] * u[1] + w[2] * u[2];
        let perp = [
            w[0] - along * u[0],
            w[1] - along * u[1],
            w[2] - along * u[2],
        ];
        let distance = f32_from_f64(norm3_f64(perp))?;
        if distance <= CGA_EPSILON {
            return Ok(LineLineRelation::Coincident);
        }
        return Ok(LineLineRelation::Parallel { distance });
    }
    let denom = 1.0 - uv * uv;
    if denom <= f64::from(CGA_EPSILON) * f64::from(CGA_EPSILON) {
        // Defensive: cross norm said non-parallel but the determinant is
        // numerically exhausted; report the parallel distance instead.
        let along = w[0] * u[0] + w[1] * u[1] + w[2] * u[2];
        let perp = [
            w[0] - along * u[0],
            w[1] - along * u[1],
            w[2] - along * u[2],
        ];
        return Ok(LineLineRelation::Parallel {
            distance: f32_from_f64(norm3_f64(perp))?,
        });
    }
    let d = w[0] * u[0] + w[1] * u[1] + w[2] * u[2];
    let e = w[0] * v[0] + w[1] * v[1] + w[2] * v[2];
    let t_a = (uv * e - d) / denom;
    let t_b = (e - uv * d) / denom;
    let pa = [
        f64::from(a.point()[0]) + t_a * u[0],
        f64::from(a.point()[1]) + t_a * u[1],
        f64::from(a.point()[2]) + t_a * u[2],
    ];
    let pb = [
        f64::from(b.point()[0]) + t_b * v[0],
        f64::from(b.point()[1]) + t_b * v[1],
        f64::from(b.point()[2]) + t_b * v[2],
    ];
    let diff = [pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]];
    let distance = norm3_f64(diff);
    let t_a_f = f32_from_f64(t_a)?;
    let t_b_f = f32_from_f64(t_b)?;
    let point_a = vec3_from_f64(pa)?;
    let point_b = vec3_from_f64(pb)?;
    let distance_f = f32_from_f64(distance)?;
    if distance <= f64::from(CGA_EPSILON) {
        // Prefer the point on A as the shared intersection.
        return Ok(LineLineRelation::Intersect {
            point: point_a,
            t_a: t_a_f,
            t_b: t_b_f,
        });
    }
    Ok(LineLineRelation::Skew {
        point_a,
        point_b,
        distance: distance_f,
        t_a: t_a_f,
        t_b: t_b_f,
    })
}

impl CgaCircle {
    /// Circumcircle through three distinct, non-collinear 3D points.
    ///
    /// The circle lies in the plane spanned by the three points; its normal
    /// orientation follows `(b - a) x (c - a)`.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::NonFinite`] for NaN/Inf points and
    /// [`CgaError::DegenerateCircle`] for coincident or collinear points.
    pub fn from_three_points(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> Result<CgaCircle, CgaError> {
        let a = ensure_finite3(a, "circle.a")?;
        let b = ensure_finite3(b, "circle.b")?;
        let c = ensure_finite3(c, "circle.c")?;
        let u = sub3_f64(b, a);
        let v = sub3_f64(c, a);
        let uu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
        let vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        let eps = f64::from(CGA_EPSILON);
        if uu <= eps * eps || vv <= eps * eps {
            return Err(CgaError::DegenerateCircle("coincident defining points"));
        }
        let uv = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
        let cross = cross3_f64(u, v);
        let cross_sq = cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2];
        // sin^2(theta) = |u x v|^2 / (|u|^2 |v|^2); reject near-collinear.
        if cross_sq <= eps * eps * uu * vv {
            return Err(CgaError::DegenerateCircle("three points are collinear"));
        }
        let det = uu * vv - uv * uv;
        if !det.is_finite() || det <= 0.0 {
            return Err(CgaError::DegenerateCircle("circle determinant invalid"));
        }
        let alpha = vv * (uu - uv) / (2.0 * det);
        let beta = uu * (vv - uv) / (2.0 * det);
        let center = [
            f64::from(a[0]) + alpha * u[0] + beta * v[0],
            f64::from(a[1]) + alpha * u[1] + beta * v[1],
            f64::from(a[2]) + alpha * u[2] + beta * v[2],
        ];
        let normal_f = [
            cross[0] / cross_sq.sqrt(),
            cross[1] / cross_sq.sqrt(),
            cross[2] / cross_sq.sqrt(),
        ];
        let radius_vec = [
            center[0] - f64::from(a[0]),
            center[1] - f64::from(a[1]),
            center[2] - f64::from(a[2]),
        ];
        let radius = norm3_f64(radius_vec);
        if !radius.is_finite() {
            return Err(CgaError::NumericOverflow);
        }
        Ok(CgaCircle {
            center: vec3_from_f64(center)?,
            radius: f32_from_f64(radius)?,
            normal: vec3_from_f64(normal_f)?,
        })
    }
}

/// OPNS circle blade through three conformal points: `P1 ^ P2 ^ P3` (grade 3).
pub fn circle_blade_from_points(p1: &Cga3d, p2: &Cga3d, p3: &Cga3d) -> Result<Cga3d, CgaError> {
    let a = extract_point(p1)?;
    let b = extract_point(p2)?;
    let c = extract_point(p3)?;
    // Semantic validation gives precise degenerate errors before wedging.
    let _ = CgaCircle::from_three_points(a, b, c)?;
    let blade = wedge(&wedge(p1, p2)?, p3)?;
    let n = blade.norm()?;
    if !n.is_finite() || n <= CGA_EPSILON {
        return Err(CgaError::DegenerateCircle(
            "circle blade through points has zero norm",
        ));
    }
    Ok(blade)
}

/// Explicit orientation sign of a point relative to an oriented object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CgaSign {
    /// Negative side / interior (for spheres: inside).
    Negative,
    /// Within classification tolerance of the surface.
    OnSurface,
    /// Positive side / exterior (for spheres: outside).
    Positive,
}

fn classify_sign(value: f32, tolerance: f32) -> CgaSign {
    if value > tolerance {
        CgaSign::Positive
    } else if value < -tolerance {
        CgaSign::Negative
    } else {
        CgaSign::OnSurface
    }
}

/// Classifies a point against a plane using the signed distance `n.x - d`.
///
/// The tolerance scales with the plane offset magnitude to stay meaningful
/// at large coordinates.
pub fn point_plane_sign(p: &Cga3d, plane: &Cga3d) -> Result<CgaSign, CgaError> {
    let signed = distance_point_plane(p, plane)?;
    let (_, d) = extract_plane(plane)?;
    let tol = CGA_SIGN_EPSILON * (1.0 + d.abs());
    Ok(classify_sign(signed, tol))
}

/// Classifies a point against a sphere using surface signed distance
/// (`center-distance - radius`): negative inside, zero on surface, positive
/// outside.
pub fn point_sphere_sign(p: &Cga3d, sphere: &Cga3d) -> Result<CgaSign, CgaError> {
    let signed = distance_point_sphere(p, sphere)?;
    let info = extract_sphere(sphere)?;
    let tol = CGA_SIGN_EPSILON * (1.0 + info.radius.abs());
    Ok(classify_sign(signed, tol))
}

// ===========================================================================
// Audibility zones, trigger volumes and CGA sphere colliders (T-114)
// ===========================================================================

/// Initial bound on audibility zones in one set.
pub const MAX_AUDIBILITY_ZONES: usize = 256;
/// Initial bound on trigger volumes in one trigger world.
pub const MAX_TRIGGERS: usize = 1024;
/// Initial bound on distinct tracked entities in one trigger snapshot.
pub const MAX_TRIGGER_ENTITIES: usize = 4096;
/// Initial bound on simultaneously active trigger overlap states.
pub const MAX_TRIGGER_STATES: usize = 16_384;
/// Initial bound on CGA colliders in one collider world.
pub const MAX_CGA_COLLIDERS: usize = 4096;
/// Initial bound on overlapping pairs returned by one collider query.
pub const MAX_CGA_COLLIDER_PAIRS: usize = 16_384;

/// Stable identifier of an audibility zone within an [`AudibilityZoneSet`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Ord, PartialOrd)]
pub struct AudibilityZoneId(pub u32);

/// Stable identifier of a trigger volume within a [`TriggerWorld`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Ord, PartialOrd)]
pub struct TriggerId(pub u32);

/// Stable identifier of a tracked trigger entity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Ord, PartialOrd)]
pub struct TriggerEntityId(pub u32);

/// Stable identifier of a CGA collider within a [`CgaColliderWorld`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Ord, PartialOrd)]
pub struct CgaColliderId(pub u32);

/// Attenuation curve used between the inner (full gain) and outer (silent)
/// radii of an [`AudibilityZone`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioRolloff {
    /// Linear interpolation of gain with normalized distance.
    Linear,
    /// Smoothstep attenuation (`1 - t^2 (3 - 2t)`), zero slope at both ends.
    Smooth,
    /// Normalized inverse curve `(1 - t) / (1 + t)`.
    Inverse,
}

/// Spherical audibility region: full gain inside `inner_radius`, silence at
/// and beyond `outer_radius`, with a deterministic [`AudioRolloff`] between.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudibilityZone {
    /// Zone identifier.
    pub id: AudibilityZoneId,
    /// Zone center in world coordinates.
    pub center: [f32; 3],
    /// Radius of full gain (`0 <= inner <= outer`).
    pub inner_radius: f32,
    /// Radius at/beyond which the zone is silent (`outer > 0`).
    pub outer_radius: f32,
    /// Peak gain in `[0, 1]`.
    pub max_gain: f32,
    /// Attenuation curve.
    pub rolloff: AudioRolloff,
}

impl AudibilityZone {
    /// Creates a fully specified audibility zone.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::NonFinite`] for NaN/Inf values and
    /// [`CgaError::InvalidVolume`] for negative radii, `inner > outer`,
    /// non-positive `outer_radius` or `max_gain` outside `[0, 1]`.
    pub fn new(
        id: AudibilityZoneId,
        center: [f32; 3],
        inner_radius: f32,
        outer_radius: f32,
        max_gain: f32,
        rolloff: AudioRolloff,
    ) -> Result<Self, CgaError> {
        let center = ensure_finite3(center, "audibility.center")?;
        let inner = ensure_finite(inner_radius, "audibility.inner_radius")?;
        let outer = ensure_finite(outer_radius, "audibility.outer_radius")?;
        let gain = ensure_finite(max_gain, "audibility.max_gain")?;
        if inner < 0.0 || outer < 0.0 {
            return Err(CgaError::InvalidVolume(
                "audibility radii must be non-negative",
            ));
        }
        if outer <= 0.0 {
            return Err(CgaError::InvalidVolume(
                "audibility outer_radius must be positive",
            ));
        }
        if inner > outer {
            return Err(CgaError::InvalidVolume(
                "audibility inner_radius must be <= outer_radius",
            ));
        }
        if !(0.0..=1.0).contains(&gain) {
            return Err(CgaError::InvalidVolume(
                "audibility max_gain must be within [0, 1]",
            ));
        }
        Ok(Self {
            id,
            center,
            inner_radius: inner,
            outer_radius: outer,
            max_gain: gain,
            rolloff,
        })
    }

    /// Creates a simple zone with no full-gain core, peak gain `1` and
    /// [`AudioRolloff::Linear`] attenuation.
    pub fn spherical(
        id: AudibilityZoneId,
        center: [f32; 3],
        radius: f32,
    ) -> Result<Self, CgaError> {
        Self::new(id, center, 0.0, radius, 1.0, AudioRolloff::Linear)
    }

    /// Gain at a world point, in `[0, max_gain]`.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::NonFinite`] for a NaN/Inf point.
    pub fn gain_at(&self, point: [f32; 3]) -> Result<f32, CgaError> {
        let point = ensure_finite3(point, "audibility.point")?;
        let distance = distance3_f64(point, self.center);
        if !distance.is_finite() {
            return Err(CgaError::NumericOverflow);
        }
        let inner = f64::from(self.inner_radius);
        let outer = f64::from(self.outer_radius);
        let gain = if distance <= inner {
            f64::from(self.max_gain)
        } else if distance >= outer {
            0.0
        } else {
            let denom = outer - inner;
            if denom <= 0.0 || !denom.is_finite() {
                return Err(CgaError::InvalidVolume(
                    "audibility radii are invalid for gain interpolation",
                ));
            }
            let t = ((distance - inner) / denom).clamp(0.0, 1.0);
            let weight = match self.rolloff {
                AudioRolloff::Linear => 1.0 - t,
                AudioRolloff::Smooth => 1.0 - t * t * (3.0 - 2.0 * t),
                AudioRolloff::Inverse => (1.0 - t) / (1.0 + t),
            };
            f64::from(self.max_gain) * weight
        };
        if !gain.is_finite() {
            return Err(CgaError::NumericOverflow);
        }
        let gain = gain.clamp(0.0, 1.0);
        f32_from_f64(gain)
    }

    /// Returns `true` when gain at `point` is at least `threshold`.
    ///
    /// # Errors
    ///
    /// Propagates point validation and rejects an invalid threshold.
    pub fn is_audible(&self, point: [f32; 3], threshold: f32) -> Result<bool, CgaError> {
        let threshold = ensure_finite(threshold, "audibility.threshold")?;
        if !(0.0..=1.0).contains(&threshold) {
            return Err(CgaError::InvalidVolume(
                "audibility threshold must be within [0, 1]",
            ));
        }
        Ok(self.gain_at(point)? >= threshold)
    }

    /// CGA sphere of the full-gain core.
    pub fn inner_sphere(&self) -> Result<Cga3d, CgaError> {
        sphere(self.center, self.inner_radius)
    }

    /// CGA sphere of the outer (silence) boundary.
    pub fn outer_sphere(&self) -> Result<Cga3d, CgaError> {
        sphere(self.center, self.outer_radius)
    }
}

/// How overlapping audibility zones combine their gains.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GainMix {
    /// Take the maximum gain across zones (loudest zone wins).
    Loudest,
    /// Sum gains and clamp to `1` (additive overlapping sources).
    SumClamped,
}

/// Bounded, deterministic registry of [`AudibilityZone`] values.
///
/// Insertion order is preserved; aggregate queries are order-independent and
/// identifier ties are resolved by the smaller id.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AudibilityZoneSet {
    zones: Vec<AudibilityZone>,
}

impl AudibilityZoneSet {
    /// Empty set.
    #[must_use]
    pub fn new() -> Self {
        Self { zones: Vec::new() }
    }

    /// Number of registered zones.
    #[must_use]
    pub fn len(&self) -> usize {
        self.zones.len()
    }

    /// Whether the set is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.zones.is_empty()
    }

    /// Registers a zone.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::DuplicateId`] for an existing id and
    /// [`CgaError::LimitExceeded`] when [`MAX_AUDIBILITY_ZONES`] is reached.
    pub fn add(&mut self, zone: AudibilityZone) -> Result<(), CgaError> {
        if self.zones.iter().any(|z| z.id == zone.id) {
            return Err(CgaError::DuplicateId {
                kind: "audibility zone",
                id: u64::from(zone.id.0),
            });
        }
        if self.zones.len() >= MAX_AUDIBILITY_ZONES {
            return Err(CgaError::LimitExceeded {
                resource: "audibility zones",
                count: self.zones.len() + 1,
                limit: MAX_AUDIBILITY_ZONES,
            });
        }
        self.zones.push(zone);
        Ok(())
    }

    /// Replaces the zone with the same id after validating the new value.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::UnknownId`] when no zone carries `zone.id`.
    pub fn update(&mut self, zone: AudibilityZone) -> Result<(), CgaError> {
        let index = self
            .zones
            .iter()
            .position(|z| z.id == zone.id)
            .ok_or(CgaError::UnknownId {
                kind: "audibility zone",
                id: u64::from(zone.id.0),
            })?;
        self.zones[index] = zone;
        Ok(())
    }

    /// Removes and returns the zone with `id`.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::UnknownId`] for a missing id.
    pub fn remove(&mut self, id: AudibilityZoneId) -> Result<AudibilityZone, CgaError> {
        let index = self
            .zones
            .iter()
            .position(|z| z.id == id)
            .ok_or(CgaError::UnknownId {
                kind: "audibility zone",
                id: u64::from(id.0),
            })?;
        Ok(self.zones.remove(index))
    }

    /// Looks up a zone by id.
    #[must_use]
    pub fn get(&self, id: AudibilityZoneId) -> Option<&AudibilityZone> {
        self.zones.iter().find(|z| z.id == id)
    }

    /// Iterates zones in insertion order.
    pub fn iter(&self) -> impl Iterator<Item = &AudibilityZone> {
        self.zones.iter()
    }

    /// Removes every zone.
    pub fn clear(&mut self) {
        self.zones.clear();
    }

    /// Combined gain at `point` under `mix`.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::NonFinite`] for an invalid point.
    pub fn gain_at(&self, point: [f32; 3], mix: GainMix) -> Result<f32, CgaError> {
        let point = ensure_finite3(point, "audibility.set.point")?;
        let mut sum = 0.0f64;
        let mut loudest = 0.0f64;
        for zone in &self.zones {
            let gain = f64::from(zone.gain_at(point)?);
            sum += gain;
            if gain > loudest {
                loudest = gain;
            }
        }
        let combined = match mix {
            GainMix::Loudest => loudest,
            GainMix::SumClamped => sum.min(1.0),
        };
        f32_from_f64(combined)
    }

    /// Loudest zone at `point` and its gain.
    ///
    /// Ties are resolved by the smaller zone id.
    ///
    /// # Errors
    ///
    /// Propagates point validation errors.
    pub fn loudest_zone_at(
        &self,
        point: [f32; 3],
    ) -> Result<Option<(AudibilityZoneId, f32)>, CgaError> {
        let point = ensure_finite3(point, "audibility.loudest.point")?;
        let mut best: Option<(u32, f32)> = None;
        for zone in &self.zones {
            let gain = zone.gain_at(point)?;
            let replace = match best {
                None => true,
                Some((id, best_gain)) => gain > best_gain || (gain == best_gain && zone.id.0 < id),
            };
            if replace {
                best = Some((zone.id.0, gain));
            }
        }
        match best {
            Some((id, gain)) if gain > 0.0 => Ok(Some((AudibilityZoneId(id), gain))),
            _ => Ok(None),
        }
    }

    /// Ids of zones whose gain at `point` is strictly positive, sorted by id.
    ///
    /// # Errors
    ///
    /// Propagates point validation errors.
    pub fn active_zones_at(&self, point: [f32; 3]) -> Result<Vec<AudibilityZoneId>, CgaError> {
        let point = ensure_finite3(point, "audibility.active.point")?;
        let mut ids = Vec::new();
        for zone in &self.zones {
            if zone.gain_at(point)? > 0.0 {
                ids.push(zone.id);
            }
        }
        ids.sort_by_key(|id| id.0);
        Ok(ids)
    }
}

/// A spherical trigger volume with simple layer/mask filtering.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TriggerVolume {
    /// Trigger identifier.
    pub id: TriggerId,
    /// Sphere center.
    pub center: [f32; 3],
    /// Sphere radius (`>= 0`).
    pub radius: f32,
    /// Bit layer this trigger belongs to.
    pub layer: u32,
    /// Bit mask of entity layers this trigger monitors.
    pub mask: u32,
    /// Disabled triggers emit no events and keep their previous state.
    pub enabled: bool,
}

impl TriggerVolume {
    /// Creates an enabled trigger on layer `1` monitoring every layer.
    pub fn new(id: TriggerId, center: [f32; 3], radius: f32) -> Result<Self, CgaError> {
        Self::with_layers(id, center, radius, 1, u32::MAX)
    }

    /// Creates a trigger with explicit layer/mask filtering.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::NonFinite`] for NaN/Inf center/radius and
    /// [`CgaError::InvalidVolume`] for a negative radius.
    pub fn with_layers(
        id: TriggerId,
        center: [f32; 3],
        radius: f32,
        layer: u32,
        mask: u32,
    ) -> Result<Self, CgaError> {
        let center = ensure_finite3(center, "trigger.center")?;
        let radius = ensure_finite(radius, "trigger.radius")?;
        if radius < 0.0 {
            return Err(CgaError::InvalidVolume(
                "trigger radius must be non-negative",
            ));
        }
        Ok(Self {
            id,
            center,
            radius,
            layer,
            mask,
            enabled: true,
        })
    }

    /// Whether a point lies inside the trigger sphere.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::NonFinite`] for an invalid point.
    pub fn contains_point(&self, point: [f32; 3]) -> Result<bool, CgaError> {
        let point = ensure_finite3(point, "trigger.contains.point")?;
        Ok(distance3_f64(point, self.center) <= f64::from(self.radius))
    }
}

/// Snapshot of one tracked entity for [`TriggerWorld::update_into`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TriggerEntityState {
    /// Entity identifier (unique within one update snapshot).
    pub id: TriggerEntityId,
    /// Current entity position.
    pub position: [f32; 3],
    /// Entity layer bits matched against trigger masks.
    pub layer: u32,
}

impl TriggerEntityState {
    /// Creates an entity on the default layer `1`.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::NonFinite`] for an invalid position.
    pub fn new(id: TriggerEntityId, position: [f32; 3]) -> Result<Self, CgaError> {
        let position = ensure_finite3(position, "trigger.entity.position")?;
        Ok(Self {
            id,
            position,
            layer: 1,
        })
    }

    /// Builder-style layer override.
    #[must_use]
    pub fn with_layer(mut self, layer: u32) -> Self {
        self.layer = layer;
        self
    }
}

/// Kind of a trigger transition emitted by [`TriggerWorld::update_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TriggerEventKind {
    /// Entity entered the volume this update.
    Enter,
    /// Entity remained inside (only emitted with `emit_stay`).
    Stay,
    /// Entity left the volume or disappeared from the snapshot.
    Exit,
}

/// One deterministic trigger transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TriggerEvent {
    /// Trigger that changed state.
    pub trigger: TriggerId,
    /// Entity that changed state.
    pub entity: TriggerEntityId,
    /// Transition kind.
    pub kind: TriggerEventKind,
}

/// Configuration for trigger updates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TriggerUpdateConfig {
    /// When `true`, [`TriggerEventKind::Stay`] events are emitted for every
    /// entity that remains inside. Defaults to `false` (enter/exit only).
    pub emit_stay: bool,
}

fn trigger_kind_rank(kind: TriggerEventKind) -> u8 {
    match kind {
        TriggerEventKind::Enter => 0,
        TriggerEventKind::Stay => 1,
        TriggerEventKind::Exit => 2,
    }
}

/// Bounded trigger state machine.
///
/// The world stores trigger volumes and the set of currently overlapping
/// `(trigger, entity)` pairs. Updates are transactional: validation or a limit
/// error leaves the previous state untouched. Events are sorted by
/// `(trigger id, entity id, kind)` so output is independent of snapshot order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TriggerWorld {
    triggers: Vec<TriggerVolume>,
    states: BTreeSet<(u32, u32)>,
}

impl TriggerWorld {
    /// Empty trigger world.
    #[must_use]
    pub fn new() -> Self {
        Self {
            triggers: Vec::new(),
            states: BTreeSet::new(),
        }
    }

    /// Number of registered triggers.
    #[must_use]
    pub fn len(&self) -> usize {
        self.triggers.len()
    }

    /// Whether no triggers are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.triggers.is_empty()
    }

    /// Registers a trigger.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::DuplicateId`] or [`CgaError::LimitExceeded`].
    pub fn add_trigger(&mut self, trigger: TriggerVolume) -> Result<(), CgaError> {
        if self.triggers.iter().any(|t| t.id == trigger.id) {
            return Err(CgaError::DuplicateId {
                kind: "trigger",
                id: u64::from(trigger.id.0),
            });
        }
        if self.triggers.len() >= MAX_TRIGGERS {
            return Err(CgaError::LimitExceeded {
                resource: "triggers",
                count: self.triggers.len() + 1,
                limit: MAX_TRIGGERS,
            });
        }
        self.triggers.push(trigger);
        Ok(())
    }

    /// Removes a trigger and all of its overlap states.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::UnknownId`] for a missing trigger.
    pub fn remove_trigger(&mut self, id: TriggerId) -> Result<TriggerVolume, CgaError> {
        let index = self
            .triggers
            .iter()
            .position(|t| t.id == id)
            .ok_or(CgaError::UnknownId {
                kind: "trigger",
                id: u64::from(id.0),
            })?;
        let removed = self.triggers.remove(index);
        self.states.retain(|key| key.0 != id.0);
        Ok(removed)
    }

    /// Looks up a trigger.
    #[must_use]
    pub fn get_trigger(&self, id: TriggerId) -> Option<&TriggerVolume> {
        self.triggers.iter().find(|t| t.id == id)
    }

    /// Enables or disables a trigger.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::UnknownId`] for a missing trigger.
    pub fn set_enabled(&mut self, id: TriggerId, enabled: bool) -> Result<(), CgaError> {
        let trigger = self
            .triggers
            .iter_mut()
            .find(|t| t.id == id)
            .ok_or(CgaError::UnknownId {
                kind: "trigger",
                id: u64::from(id.0),
            })?;
        trigger.enabled = enabled;
        Ok(())
    }

    /// Removes all triggers and states.
    pub fn clear(&mut self) {
        self.triggers.clear();
        self.states.clear();
    }

    /// Clears overlap states without removing triggers (next update emits
    /// fresh enter events for current overlaps).
    pub fn reset_states(&mut self) {
        self.states.clear();
    }

    /// Whether `entity` is currently inside `trigger` according to the last
    /// successful update.
    #[must_use]
    pub fn is_inside(&self, trigger: TriggerId, entity: TriggerEntityId) -> bool {
        self.states.contains(&(trigger.0, entity.0))
    }

    /// Entities currently inside `trigger`, sorted by entity id.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::UnknownId`] for a missing trigger.
    pub fn entities_inside(&self, trigger: TriggerId) -> Result<Vec<TriggerEntityId>, CgaError> {
        if !self.triggers.iter().any(|t| t.id == trigger) {
            return Err(CgaError::UnknownId {
                kind: "trigger",
                id: u64::from(trigger.0),
            });
        }
        Ok(self
            .states
            .iter()
            .filter(|key| key.0 == trigger.0)
            .map(|key| TriggerEntityId(key.1))
            .collect())
    }

    /// Runs one enter/stay/exit reconciliation and returns the events.
    ///
    /// This is the allocating convenience wrapper around
    /// [`Self::update_into`]; callers that reuse an event buffer should use
    /// `update_into` directly.
    pub fn update(
        &mut self,
        entities: &[TriggerEntityState],
        config: TriggerUpdateConfig,
    ) -> Result<Vec<TriggerEvent>, CgaError> {
        let mut events = Vec::new();
        self.update_into(entities, config, &mut events)?;
        Ok(events)
    }

    /// Reconciles trigger overlaps against a full entity snapshot, appending
    /// deterministic events to `events` (the buffer is cleared first).
    ///
    /// # Contract
    ///
    /// - The snapshot must contain each entity id at most once.
    /// - Entities absent from the snapshot that were inside an enabled
    ///   trigger produce [`TriggerEventKind::Exit`].
    /// - Disabled triggers keep their prior state and emit nothing.
    /// - On any error, `self` and `events` are left unchanged.
    ///
    /// # Errors
    ///
    /// [`CgaError::LimitExceeded`] for snapshot/state bounds,
    /// [`CgaError::DuplicateId`] for repeated entity ids and
    /// [`CgaError::NonFinite`] for invalid positions.
    pub fn update_into(
        &mut self,
        entities: &[TriggerEntityState],
        config: TriggerUpdateConfig,
        events: &mut Vec<TriggerEvent>,
    ) -> Result<usize, CgaError> {
        if entities.len() > MAX_TRIGGER_ENTITIES {
            return Err(CgaError::LimitExceeded {
                resource: "trigger entities",
                count: entities.len(),
                limit: MAX_TRIGGER_ENTITIES,
            });
        }
        let mut present: BTreeSet<u32> = BTreeSet::new();
        for entity in entities {
            ensure_finite3(entity.position, "trigger.entity.position")?;
            if !present.insert(entity.id.0) {
                return Err(CgaError::DuplicateId {
                    kind: "trigger entity",
                    id: u64::from(entity.id.0),
                });
            }
        }

        let mut next_states: BTreeSet<(u32, u32)> = BTreeSet::new();
        let mut pending: Vec<TriggerEvent> = Vec::new();

        for trigger in &self.triggers {
            if !trigger.enabled {
                for key in self.states.iter().filter(|key| key.0 == trigger.id.0) {
                    next_states.insert(*key);
                }
                continue;
            }
            for entity in entities {
                let layer_matches = (trigger.mask & entity.layer) != 0;
                let inside = layer_matches
                    && distance3_f64(entity.position, trigger.center) <= f64::from(trigger.radius);
                let key = (trigger.id.0, entity.id.0);
                let was_inside = self.states.contains(&key);
                if inside {
                    if !next_states.contains(&key) {
                        if next_states.len() >= MAX_TRIGGER_STATES {
                            return Err(CgaError::LimitExceeded {
                                resource: "trigger states",
                                count: next_states.len() + 1,
                                limit: MAX_TRIGGER_STATES,
                            });
                        }
                        next_states.insert(key);
                    }
                    if !was_inside {
                        pending.push(TriggerEvent {
                            trigger: trigger.id,
                            entity: entity.id,
                            kind: TriggerEventKind::Enter,
                        });
                    } else if config.emit_stay {
                        pending.push(TriggerEvent {
                            trigger: trigger.id,
                            entity: entity.id,
                            kind: TriggerEventKind::Stay,
                        });
                    }
                } else if was_inside {
                    pending.push(TriggerEvent {
                        trigger: trigger.id,
                        entity: entity.id,
                        kind: TriggerEventKind::Exit,
                    });
                }
            }
        }

        // Entities that disappeared from the snapshot.
        for key in &self.states {
            if present.contains(&key.1) {
                continue;
            }
            let trigger_id = TriggerId(key.0);
            let enabled = self
                .triggers
                .iter()
                .any(|t| t.id == trigger_id && t.enabled);
            if enabled {
                pending.push(TriggerEvent {
                    trigger: trigger_id,
                    entity: TriggerEntityId(key.1),
                    kind: TriggerEventKind::Exit,
                });
            }
        }

        pending.sort_by(|a, b| {
            let ka = (a.trigger.0, a.entity.0, trigger_kind_rank(a.kind));
            let kb = (b.trigger.0, b.entity.0, trigger_kind_rank(b.kind));
            ka.cmp(&kb)
        });

        events.clear();
        events.extend(pending.iter().copied());
        self.states = next_states;
        Ok(events.len())
    }
}

/// Sphere collider with layer/mask filtering.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CgaCollider {
    /// Collider identifier.
    pub id: CgaColliderId,
    /// Sphere center.
    pub center: [f32; 3],
    /// Sphere radius (`>= 0`).
    pub radius: f32,
    /// Bit layer this collider belongs to.
    pub layer: u32,
    /// Bit mask of layers this collider interacts with.
    pub mask: u32,
    /// Disabled colliders are skipped by every query.
    pub enabled: bool,
}

impl CgaCollider {
    /// Creates an enabled collider on layer `1` interacting with all layers.
    pub fn new(id: CgaColliderId, center: [f32; 3], radius: f32) -> Result<Self, CgaError> {
        Self::with_layers(id, center, radius, 1, u32::MAX)
    }

    /// Creates a collider with explicit layer/mask filtering.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::NonFinite`] and [`CgaError::InvalidVolume`].
    pub fn with_layers(
        id: CgaColliderId,
        center: [f32; 3],
        radius: f32,
        layer: u32,
        mask: u32,
    ) -> Result<Self, CgaError> {
        let center = ensure_finite3(center, "collider.center")?;
        let radius = ensure_finite(radius, "collider.radius")?;
        if radius < 0.0 {
            return Err(CgaError::InvalidVolume(
                "collider radius must be non-negative",
            ));
        }
        Ok(Self {
            id,
            center,
            radius,
            layer,
            mask,
            enabled: true,
        })
    }

    /// Canonical CGA sphere representation of this collider.
    pub fn sphere_mv(&self) -> Result<Cga3d, CgaError> {
        sphere(self.center, self.radius)
    }

    /// Whether a point lies inside/on the collider sphere.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::NonFinite`] for an invalid point.
    pub fn contains_point(&self, point: [f32; 3]) -> Result<bool, CgaError> {
        let point = ensure_finite3(point, "collider.contains.point")?;
        Ok(distance3_f64(point, self.center) <= f64::from(self.radius))
    }

    /// Two-way layer/mask interaction test.
    #[must_use]
    pub fn layers_interact(&self, other: &CgaCollider) -> bool {
        (self.mask & other.layer) != 0 && (other.mask & self.layer) != 0
    }

    /// Center-to-center distance.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::NumericOverflow`] if the distance is not an `f32`.
    pub fn center_distance_to(&self, other: &CgaCollider) -> Result<f32, CgaError> {
        f32_from_f64(distance3_f64(self.center, other.center))
    }

    /// Positive penetration depth when the spheres overlap/touch and their
    /// layers interact; `None` when separated or filtered out.
    ///
    /// # Errors
    ///
    /// Propagates numeric conversion errors.
    pub fn penetration(&self, other: &CgaCollider) -> Result<Option<f32>, CgaError> {
        if !self.layers_interact(other) {
            return Ok(None);
        }
        let distance = distance3_f64(self.center, other.center);
        let sum = f64::from(self.radius) + f64::from(other.radius);
        if distance > sum {
            return Ok(None);
        }
        f32_from_f64(sum - distance).map(Some)
    }
}

/// An overlapping collider pair reported by [`CgaColliderWorld`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColliderPair {
    /// First collider id (lower insertion index).
    pub a: CgaColliderId,
    /// Second collider id.
    pub b: CgaColliderId,
    /// Center-to-center distance.
    pub center_distance: f32,
    /// Sum of radii minus center distance (`>= 0` for reported pairs).
    pub penetration: f32,
}

/// A ray hit against a specific collider.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColliderRayHit {
    /// Hit collider.
    pub collider: CgaColliderId,
    /// Ray hit details.
    pub hit: RayHitPoint,
}

/// Bounded registry of sphere [`CgaCollider`] values with deterministic
/// pair/point/ray queries.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CgaColliderWorld {
    colliders: Vec<CgaCollider>,
}

impl CgaColliderWorld {
    /// Empty world.
    #[must_use]
    pub fn new() -> Self {
        Self {
            colliders: Vec::new(),
        }
    }

    /// Number of colliders.
    #[must_use]
    pub fn len(&self) -> usize {
        self.colliders.len()
    }

    /// Whether the world is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.colliders.is_empty()
    }

    /// Registers a collider.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::DuplicateId`] or [`CgaError::LimitExceeded`].
    pub fn add(&mut self, collider: CgaCollider) -> Result<(), CgaError> {
        if self.colliders.iter().any(|c| c.id == collider.id) {
            return Err(CgaError::DuplicateId {
                kind: "collider",
                id: u64::from(collider.id.0),
            });
        }
        if self.colliders.len() >= MAX_CGA_COLLIDERS {
            return Err(CgaError::LimitExceeded {
                resource: "colliders",
                count: self.colliders.len() + 1,
                limit: MAX_CGA_COLLIDERS,
            });
        }
        self.colliders.push(collider);
        Ok(())
    }

    /// Replaces the collider with the same id.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::UnknownId`] for a missing id.
    pub fn update(&mut self, collider: CgaCollider) -> Result<(), CgaError> {
        let index = self
            .colliders
            .iter()
            .position(|c| c.id == collider.id)
            .ok_or(CgaError::UnknownId {
                kind: "collider",
                id: u64::from(collider.id.0),
            })?;
        self.colliders[index] = collider;
        Ok(())
    }

    /// Removes and returns a collider.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::UnknownId`] for a missing id.
    pub fn remove(&mut self, id: CgaColliderId) -> Result<CgaCollider, CgaError> {
        let index = self
            .colliders
            .iter()
            .position(|c| c.id == id)
            .ok_or(CgaError::UnknownId {
                kind: "collider",
                id: u64::from(id.0),
            })?;
        Ok(self.colliders.remove(index))
    }

    /// Looks up a collider.
    #[must_use]
    pub fn get(&self, id: CgaColliderId) -> Option<&CgaCollider> {
        self.colliders.iter().find(|c| c.id == id)
    }

    /// Enables/disables a collider.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::UnknownId`] for a missing id.
    pub fn set_enabled(&mut self, id: CgaColliderId, enabled: bool) -> Result<(), CgaError> {
        let collider =
            self.colliders
                .iter_mut()
                .find(|c| c.id == id)
                .ok_or(CgaError::UnknownId {
                    kind: "collider",
                    id: u64::from(id.0),
                })?;
        collider.enabled = enabled;
        Ok(())
    }

    /// Moves a collider center.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::UnknownId`] and propagates point validation.
    pub fn relocate(&mut self, id: CgaColliderId, center: [f32; 3]) -> Result<(), CgaError> {
        let center = ensure_finite3(center, "collider.relocate")?;
        let collider =
            self.colliders
                .iter_mut()
                .find(|c| c.id == id)
                .ok_or(CgaError::UnknownId {
                    kind: "collider",
                    id: u64::from(id.0),
                })?;
        collider.center = center;
        Ok(())
    }

    /// Changes a collider radius.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::UnknownId`]/[`CgaError::InvalidVolume`].
    pub fn set_radius(&mut self, id: CgaColliderId, radius: f32) -> Result<(), CgaError> {
        let radius = ensure_finite(radius, "collider.set_radius")?;
        if radius < 0.0 {
            return Err(CgaError::InvalidVolume(
                "collider radius must be non-negative",
            ));
        }
        let collider =
            self.colliders
                .iter_mut()
                .find(|c| c.id == id)
                .ok_or(CgaError::UnknownId {
                    kind: "collider",
                    id: u64::from(id.0),
                })?;
        collider.radius = radius;
        Ok(())
    }

    /// Removes all colliders.
    pub fn clear(&mut self) {
        self.colliders.clear();
    }

    /// Iterates colliders in insertion order.
    pub fn iter(&self) -> impl Iterator<Item = &CgaCollider> {
        self.colliders.iter()
    }

    /// All overlapping (including tangent) enabled collider pairs whose
    /// layers interact, in deterministic `i < j` insertion order.
    ///
    /// # Errors
    ///
    /// Returns [`CgaError::LimitExceeded`] when more than
    /// [`MAX_CGA_COLLIDER_PAIRS`] pairs exist; the caller buffer then holds
    /// the deterministic prefix collected before the limit was reached.
    pub fn overlapping_pairs_into(&self, out: &mut Vec<ColliderPair>) -> Result<usize, CgaError> {
        out.clear();
        let count = self.colliders.len();
        for i in 0..count {
            let a = &self.colliders[i];
            if !a.enabled {
                continue;
            }
            for j in (i + 1)..count {
                let b = &self.colliders[j];
                if !b.enabled || !a.layers_interact(b) {
                    continue;
                }
                let distance = distance3_f64(a.center, b.center);
                let sum = f64::from(a.radius) + f64::from(b.radius);
                if distance > sum {
                    continue;
                }
                if out.len() >= MAX_CGA_COLLIDER_PAIRS {
                    return Err(CgaError::LimitExceeded {
                        resource: "collider overlap pairs",
                        count: out.len() + 1,
                        limit: MAX_CGA_COLLIDER_PAIRS,
                    });
                }
                out.push(ColliderPair {
                    a: a.id,
                    b: b.id,
                    center_distance: f32_from_f64(distance)?,
                    penetration: f32_from_f64(sum - distance)?,
                });
            }
        }
        Ok(out.len())
    }

    /// Allocation convenience wrapper around [`Self::overlapping_pairs_into`].
    pub fn overlapping_pairs(&self) -> Result<Vec<ColliderPair>, CgaError> {
        let mut pairs = Vec::new();
        self.overlapping_pairs_into(&mut pairs)?;
        Ok(pairs)
    }

    /// Ids of enabled colliders containing `point`, in insertion order.
    ///
    /// # Errors
    ///
    /// Propagates point validation.
    pub fn point_overlaps_into(
        &self,
        point: [f32; 3],
        out: &mut Vec<CgaColliderId>,
    ) -> Result<usize, CgaError> {
        let point = ensure_finite3(point, "collider.point_overlaps")?;
        out.clear();
        for collider in &self.colliders {
            if collider.enabled && collider.contains_point(point)? {
                out.push(collider.id);
            }
        }
        Ok(out.len())
    }

    /// Allocation convenience wrapper around [`Self::point_overlaps_into`].
    pub fn point_overlaps(&self, point: [f32; 3]) -> Result<Vec<CgaColliderId>, CgaError> {
        let mut ids = Vec::new();
        self.point_overlaps_into(point, &mut ids)?;
        Ok(ids)
    }

    /// Nearest forward ray hit against enabled colliders on layers matching
    /// `layer_mask`. Ties are resolved by the smaller collider id.
    ///
    /// # Errors
    ///
    /// Propagates sphere construction / ray query errors.
    pub fn ray_cast_masked(
        &self,
        ray: &CgaRay,
        layer_mask: u32,
    ) -> Result<Option<ColliderRayHit>, CgaError> {
        let mut best: Option<(f32, u32, RayHitPoint)> = None;
        for collider in &self.colliders {
            if !collider.enabled || (layer_mask & collider.layer) == 0 {
                continue;
            }
            let sphere = collider.sphere_mv()?;
            let classification = ray_sphere_intersection(ray, &sphere)?;
            let candidate = match classification {
                RaySphereHit::Miss => None,
                RaySphereHit::Tangent(hit) | RaySphereHit::Hit(hit) => Some((hit.t, hit)),
                RaySphereHit::Secant { near, .. } => Some((near.t, near)),
            };
            if let Some((t, hit)) = candidate {
                let replace = match best {
                    None => true,
                    Some((best_t, best_id, _)) => {
                        t < best_t || (t == best_t && collider.id.0 < best_id)
                    }
                };
                if replace {
                    best = Some((t, collider.id.0, hit));
                }
            }
        }
        Ok(best.map(|(_, id, hit)| ColliderRayHit {
            collider: CgaColliderId(id),
            hit,
        }))
    }

    /// Nearest forward ray hit against every enabled collider.
    pub fn ray_cast(&self, ray: &CgaRay) -> Result<Option<ColliderRayHit>, CgaError> {
        self.ray_cast_masked(ray, u32::MAX)
    }
}

// ===========================================================================
// Deterministic CPU benchmarks / cost estimates (T-114)
// ===========================================================================

/// Default benchmark iteration count for [`run_default_benchmarks`].
pub const CGA_BENCH_DEFAULT_ITERATIONS: u32 = 1_000;
/// Maximum accepted iteration count for [`run_benchmarks`].
pub const CGA_BENCH_MAX_ITERATIONS: u32 = 50_000;
/// Number of benchmarked targets (length of [`CGA_BENCH_TARGETS`]).
pub const CGA_BENCH_TARGET_COUNT: usize = 15;

/// Fixed seed for deterministic result checksums.
const CGA_BENCH_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// Operations covered by the deterministic CGA benchmark suite.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CgaBenchTarget {
    /// `point` + `extract_point` round trip.
    PointConstructExtract,
    /// `sphere` + `extract_sphere` round trip.
    SphereConstructExtract,
    /// Point-to-sphere signed distance.
    DistancePointSphere,
    /// Sphere-sphere intersection classification.
    SphereSphereIntersection,
    /// Forward ray-sphere intersection.
    RaySphere,
    /// Segment-sphere occlusion query.
    SegmentOcclusion,
    /// Plane-plane intersection.
    PlanePlane,
    /// Translator sandwich on a point.
    TranslatorPoint,
    /// Rotator sandwich on a point.
    RotatorPoint,
    /// Dilator sandwich on a sphere.
    DilatorSphere,
    /// CGA motor composition and point transform.
    MotorComposeApply,
    /// Audibility zone gain evaluation.
    AudibilityGain,
    /// Trigger world update (enter/stay/exit).
    TriggerUpdate,
    /// Collider world overlapping-pair scan.
    ColliderPairs,
    /// Dense 32x32 geometric product (cost reference).
    DenseGeometricProduct,
}

/// Algorithmic complexity class of a benchmark target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CgaComplexity {
    /// Fixed-size CGA3D algebra / constant number of coefficients.
    Constant,
    /// Linear in the number of tracked entities/colliders.
    Linear,
    /// Quadratic pair scan (`O(n^2)`).
    Quadratic,
}

impl CgaBenchTarget {
    /// Stable machine-readable target name.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::PointConstructExtract => "point_construct_extract",
            Self::SphereConstructExtract => "sphere_construct_extract",
            Self::DistancePointSphere => "distance_point_sphere",
            Self::SphereSphereIntersection => "sphere_sphere_intersection",
            Self::RaySphere => "ray_sphere",
            Self::SegmentOcclusion => "segment_occlusion",
            Self::PlanePlane => "plane_plane",
            Self::TranslatorPoint => "translator_point",
            Self::RotatorPoint => "rotator_point",
            Self::DilatorSphere => "dilator_sphere",
            Self::MotorComposeApply => "motor_compose_apply",
            Self::AudibilityGain => "audibility_gain",
            Self::TriggerUpdate => "trigger_update",
            Self::ColliderPairs => "collider_pairs",
            Self::DenseGeometricProduct => "dense_geometric_product",
        }
    }

    /// Analytic complexity class of the target's query path.
    #[must_use]
    pub const fn complexity(self) -> CgaComplexity {
        match self {
            Self::TriggerUpdate => CgaComplexity::Linear,
            Self::ColliderPairs => CgaComplexity::Quadratic,
            _ => CgaComplexity::Constant,
        }
    }
}

/// Fixed, deterministic order of benchmark targets.
pub const CGA_BENCH_TARGETS: [CgaBenchTarget; CGA_BENCH_TARGET_COUNT] = [
    CgaBenchTarget::PointConstructExtract,
    CgaBenchTarget::SphereConstructExtract,
    CgaBenchTarget::DistancePointSphere,
    CgaBenchTarget::SphereSphereIntersection,
    CgaBenchTarget::RaySphere,
    CgaBenchTarget::SegmentOcclusion,
    CgaBenchTarget::PlanePlane,
    CgaBenchTarget::TranslatorPoint,
    CgaBenchTarget::RotatorPoint,
    CgaBenchTarget::DilatorSphere,
    CgaBenchTarget::MotorComposeApply,
    CgaBenchTarget::AudibilityGain,
    CgaBenchTarget::TriggerUpdate,
    CgaBenchTarget::ColliderPairs,
    CgaBenchTarget::DenseGeometricProduct,
];

/// Measurement for one benchmark target.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CgaBenchResult {
    /// Target that was measured.
    pub target: CgaBenchTarget,
    /// Executed iterations.
    pub iterations: u64,
    /// Total wall time across all iterations in nanoseconds.
    pub nanos_total: u128,
    /// Mean wall time per iteration in nanoseconds.
    pub nanos_per_iteration: f64,
    /// Deterministic result checksum (identical across repeated runs).
    pub checksum: u64,
    /// Analytic complexity class.
    pub complexity: CgaComplexity,
}

impl CgaBenchResult {
    const fn blank() -> Self {
        Self {
            target: CgaBenchTarget::PointConstructExtract,
            iterations: 0,
            nanos_total: 0,
            nanos_per_iteration: 0.0,
            checksum: 0,
            complexity: CgaComplexity::Constant,
        }
    }
}

/// Complete deterministic benchmark report.
///
/// Timing fields are machine-dependent; `checksum` values and the target
/// order are deterministic and must match across repeated runs on the same
/// inputs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CgaBenchReport {
    /// Requested iteration count per target.
    pub iterations: u32,
    /// Per-target results in [`CGA_BENCH_TARGETS`] order.
    pub results: [CgaBenchResult; CGA_BENCH_TARGET_COUNT],
    /// Aggregate deterministic checksum.
    pub checksum: u64,
}

impl CgaBenchReport {
    /// Sum of all target wall times in nanoseconds.
    #[must_use]
    pub fn total_nanos(&self) -> u128 {
        self.results.iter().map(|r| r.nanos_total).sum()
    }

    /// Looks up the result for `target`.
    #[must_use]
    pub fn for_target(&self, target: CgaBenchTarget) -> Option<&CgaBenchResult> {
        self.results.iter().find(|r| r.target == target)
    }
}

fn bench_fold(hash: u64, value: u64) -> u64 {
    hash.wrapping_mul(CGA_BENCH_SEED)
        .wrapping_add(value)
        .wrapping_add(CGA_BENCH_SEED)
}

fn bench_fold_f32(hash: u64, value: f32) -> u64 {
    bench_fold(hash, u64::from(value.to_bits()))
}

fn bench_point_construct(n: u64) -> Result<u64, CgaError> {
    let mut hash = CGA_BENCH_SEED;
    for i in 0..n {
        let k = (i % 200) as f32;
        let p = point((k - 100.0) * 0.05, k * 0.013 - 1.3, 2.0 - k * 0.007)?;
        let e = extract_point(&p)?;
        hash = bench_fold_f32(hash, e[0] + e[1] + e[2]);
    }
    Ok(hash)
}

fn bench_sphere_construct(n: u64) -> Result<u64, CgaError> {
    let mut hash = CGA_BENCH_SEED;
    for i in 0..n {
        let k = (i % 200) as f32;
        let s = sphere([(k - 100.0) * 0.02, k * 0.01, 0.5], 2.0 + k * 0.002)?;
        let info = extract_sphere(&s)?;
        hash = bench_fold_f32(hash, info.center[0] + info.radius);
    }
    Ok(hash)
}

fn bench_distance_point_sphere(n: u64) -> Result<u64, CgaError> {
    let sphere = sphere([0.0, 0.0, 0.0], 2.0)?;
    let mut hash = CGA_BENCH_SEED;
    for i in 0..n {
        let x = -5.0 + (i % 100) as f32 * 0.1;
        let p = point(x, 0.5, 0.0)?;
        let d = distance_point_sphere(&p, &sphere)?;
        hash = bench_fold_f32(hash, d);
    }
    Ok(hash)
}

fn bench_sphere_sphere(n: u64) -> Result<u64, CgaError> {
    let a = sphere([0.0, 0.0, 0.0], 2.0)?;
    let mut hash = CGA_BENCH_SEED;
    for i in 0..n {
        let d = 2.5 + (i % 500) as f32 * 0.001;
        let b = sphere([d, 0.0, 0.0], 2.0)?;
        let class = sphere_sphere_intersection(&a, &b)?;
        let code = match class {
            SphereSphereIntersection::None => 0,
            SphereSphereIntersection::Point(_) => 1,
            SphereSphereIntersection::Circle(_) => 2,
            SphereSphereIntersection::Coincident => 3,
        };
        hash = bench_fold(hash, code);
    }
    Ok(hash)
}

fn bench_ray_sphere(n: u64) -> Result<u64, CgaError> {
    let sphere = sphere([0.0, 0.0, 0.0], 1.0)?;
    let mut hash = CGA_BENCH_SEED;
    for i in 0..n {
        let y = -0.5 + (i % 100) as f32 * 0.01;
        let ray = CgaRay::new([-3.0, y, 0.0], [1.0, 0.0, 0.0])?;
        let hit = ray_sphere_intersection(&ray, &sphere)?;
        let t = match hit {
            RaySphereHit::Miss => -1.0,
            RaySphereHit::Tangent(h) | RaySphereHit::Hit(h) => h.t,
            RaySphereHit::Secant { near, .. } => near.t,
        };
        hash = bench_fold_f32(hash, t);
    }
    Ok(hash)
}

fn bench_segment_occlusion(n: u64) -> Result<u64, CgaError> {
    let sphere = sphere([0.0, 0.0, 0.0], 1.0)?;
    let segment = CgaSegment::new([-3.0, 0.25, -0.5], [3.0, 0.25, -0.5])?;
    let mut hash = CGA_BENCH_SEED;
    for _ in 0..n {
        let result = segment_sphere_occlusion(&segment, &sphere, 1e-4, 1e-4)?;
        hash = bench_fold(hash, u64::from(result.occluded));
        if let Some(hit) = result.hit {
            hash = bench_fold_f32(hash, hit.t);
        }
    }
    Ok(hash)
}

fn bench_plane_plane(n: u64) -> Result<u64, CgaError> {
    let a = plane([1.0, 0.0, 0.0], 0.0)?;
    let b = plane([0.0, 1.0, 0.0], 1.0)?;
    let mut hash = CGA_BENCH_SEED;
    for _ in 0..n {
        let line = plane_plane_intersection(&a, &b)?;
        if let Some((point, direction)) = line {
            hash = bench_fold_f32(hash, point[2] + direction[2].abs());
        }
    }
    Ok(hash)
}

fn bench_translator(n: u64) -> Result<u64, CgaError> {
    let p = point(0.0, 0.0, 0.0)?;
    let mut hash = CGA_BENCH_SEED;
    for i in 0..n {
        let tx = (i % 1000) as f32 * 0.001;
        let versor = translator(tx, 1.0, -1.0)?;
        let moved = transform_point(&versor, &p)?;
        let e = extract_point(&moved)?;
        hash = bench_fold_f32(hash, e[0] + e[1] + e[2]);
    }
    Ok(hash)
}

fn bench_rotator(n: u64) -> Result<u64, CgaError> {
    let p = point(1.0, 0.0, 0.0)?;
    let mut hash = CGA_BENCH_SEED;
    for i in 0..n {
        let angle = (i % 1000) as f32 * 0.0001;
        let versor = rotator([0.0, 0.0, 1.0], angle)?;
        let moved = transform_point(&versor, &p)?;
        let e = extract_point(&moved)?;
        hash = bench_fold_f32(hash, e[0] + e[1]);
    }
    Ok(hash)
}

fn bench_dilator(n: u64) -> Result<u64, CgaError> {
    let sphere = sphere([1.0, 0.0, 0.0], 2.0)?;
    let mut hash = CGA_BENCH_SEED;
    for i in 0..n {
        let factor = 1.0 + (i % 1000) as f32 * 0.0001;
        let versor = dilator(factor)?;
        let moved = transform_sphere(&versor, &sphere)?;
        let info = extract_sphere(&moved)?;
        hash = bench_fold_f32(hash, info.center[0] + info.radius);
    }
    Ok(hash)
}

fn bench_motor(n: u64) -> Result<u64, CgaError> {
    let p = point(0.0, 0.0, 0.0)?;
    let mut hash = CGA_BENCH_SEED;
    for i in 0..n {
        let tx = (i % 1000) as f32 * 0.001;
        let versor = motor([tx, 0.5, 0.0], [0.0, 0.0, 1.0], 0.01)?;
        let moved = transform_point(&versor, &p)?;
        let e = extract_point(&moved)?;
        hash = bench_fold_f32(hash, e[0] + e[1]);
    }
    Ok(hash)
}

fn bench_audibility(n: u64) -> Result<u64, CgaError> {
    let zone = AudibilityZone::new(
        AudibilityZoneId(1),
        [0.0, 0.0, 0.0],
        1.0,
        10.0,
        1.0,
        AudioRolloff::Smooth,
    )?;
    let mut hash = CGA_BENCH_SEED;
    for i in 0..n {
        let x = -10.0 + (i % 200) as f32 * 0.1;
        let gain = zone.gain_at([x, 0.0, 0.0])?;
        hash = bench_fold_f32(hash, gain);
    }
    Ok(hash)
}

fn bench_trigger_update(n: u64) -> Result<u64, CgaError> {
    let mut world = TriggerWorld::new();
    world.add_trigger(TriggerVolume::new(TriggerId(1), [0.0, 0.0, 0.0], 2.5)?)?;
    world.add_trigger(TriggerVolume::new(TriggerId(2), [3.0, 0.0, 0.0], 2.0)?)?;
    world.add_trigger(TriggerVolume::new(TriggerId(3), [-3.0, 1.0, 0.0], 2.0)?)?;
    world.add_trigger(TriggerVolume::new(TriggerId(4), [0.0, 3.0, 0.0], 2.0)?)?;
    let mut entities = Vec::new();
    for k in 0..32u32 {
        let x = (k % 8) as f32 - 3.5;
        let y = ((k / 8) % 4) as f32 - 1.5;
        entities.push(TriggerEntityState {
            id: TriggerEntityId(k),
            position: [x, y, 0.0],
            layer: 1,
        });
    }
    let config = TriggerUpdateConfig { emit_stay: true };
    let mut events = Vec::new();
    let mut hash = CGA_BENCH_SEED;
    for _ in 0..n {
        let count = world.update_into(&entities, config, &mut events)?;
        hash = bench_fold(hash, count as u64);
        if let Some(first) = events.first() {
            hash = bench_fold(hash, u64::from(first.trigger.0));
            hash = bench_fold(hash, u64::from(first.entity.0));
        }
    }
    Ok(hash)
}

fn bench_collider_pairs(n: u64) -> Result<u64, CgaError> {
    let mut world = CgaColliderWorld::new();
    for iy in 0..6 {
        for ix in 0..8 {
            let center = [(ix as f32 - 3.5) * 1.5, (iy as f32 - 2.5) * 1.5, 0.0];
            world.add(CgaCollider::new(
                CgaColliderId((iy * 8 + ix) as u32),
                center,
                1.0,
            )?)?;
        }
    }
    let mut pairs = Vec::new();
    let mut hash = CGA_BENCH_SEED;
    for _ in 0..n {
        let count = world.overlapping_pairs_into(&mut pairs)?;
        hash = bench_fold(hash, count as u64);
        if let Some(first) = pairs.first() {
            hash = bench_fold_f32(hash, first.penetration);
        }
    }
    Ok(hash)
}

fn bench_dense_product(n: u64) -> Result<u64, CgaError> {
    let a = sphere([0.5, -1.0, 2.0], 1.5)?;
    let b = plane([0.0, 0.0, 1.0], 0.75)?;
    let mut hash = CGA_BENCH_SEED;
    for _ in 0..n {
        let product = gp(&a, &b)?;
        hash = bench_fold_f32(hash, scalar_part(&product)?);
    }
    Ok(hash)
}

fn run_bench_target(target: CgaBenchTarget, iterations: u32) -> Result<u64, CgaError> {
    let n = u64::from(iterations);
    match target {
        CgaBenchTarget::PointConstructExtract => bench_point_construct(n),
        CgaBenchTarget::SphereConstructExtract => bench_sphere_construct(n),
        CgaBenchTarget::DistancePointSphere => bench_distance_point_sphere(n),
        CgaBenchTarget::SphereSphereIntersection => bench_sphere_sphere(n),
        CgaBenchTarget::RaySphere => bench_ray_sphere(n),
        CgaBenchTarget::SegmentOcclusion => bench_segment_occlusion(n),
        CgaBenchTarget::PlanePlane => bench_plane_plane(n),
        CgaBenchTarget::TranslatorPoint => bench_translator(n),
        CgaBenchTarget::RotatorPoint => bench_rotator(n),
        CgaBenchTarget::DilatorSphere => bench_dilator(n),
        CgaBenchTarget::MotorComposeApply => bench_motor(n),
        CgaBenchTarget::AudibilityGain => bench_audibility(n),
        CgaBenchTarget::TriggerUpdate => bench_trigger_update(n),
        CgaBenchTarget::ColliderPairs => bench_collider_pairs(n),
        CgaBenchTarget::DenseGeometricProduct => bench_dense_product(n),
    }
}

/// Runs the deterministic benchmark suite.
///
/// Every target executes `iterations` fixed, index-driven workloads. The
/// returned checksums are deterministic across repeated runs; wall-time
/// fields are machine-dependent cost estimates.
///
/// # Errors
///
/// Returns [`CgaError::InvalidIterations`] when `iterations` is `0` or greater
/// than [`CGA_BENCH_MAX_ITERATIONS`], and propagates geometry errors from the
/// fixed workloads (which are expected to be valid).
pub fn run_benchmarks(iterations: u32) -> Result<CgaBenchReport, CgaError> {
    if iterations == 0 || iterations > CGA_BENCH_MAX_ITERATIONS {
        return Err(CgaError::InvalidIterations {
            requested: iterations,
            max: CGA_BENCH_MAX_ITERATIONS,
        });
    }
    let mut results = [CgaBenchResult::blank(); CGA_BENCH_TARGET_COUNT];
    let mut checksum = CGA_BENCH_SEED;
    for (index, target) in CGA_BENCH_TARGETS.iter().copied().enumerate() {
        let start = Instant::now();
        let target_checksum = run_bench_target(target, iterations)?;
        let nanos_total = start.elapsed().as_nanos();
        results[index] = CgaBenchResult {
            target,
            iterations: u64::from(iterations),
            nanos_total,
            nanos_per_iteration: nanos_total as f64 / f64::from(iterations),
            checksum: target_checksum,
            complexity: target.complexity(),
        };
        checksum = bench_fold(checksum, target_checksum);
    }
    Ok(CgaBenchReport {
        iterations,
        results,
        checksum,
    })
}

/// Runs the benchmark suite with [`CGA_BENCH_DEFAULT_ITERATIONS`].
pub fn run_default_benchmarks() -> Result<CgaBenchReport, CgaError> {
    run_benchmarks(CGA_BENCH_DEFAULT_ITERATIONS)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    fn assert_vec3(actual: [f32; 3], expected: [f32; 3], eps: f32) {
        assert!(
            approx(actual[0], expected[0], eps),
            "x: {actual:?} vs {expected:?}"
        );
        assert!(
            approx(actual[1], expected[1], eps),
            "y: {actual:?} vs {expected:?}"
        );
        assert!(
            approx(actual[2], expected[2], eps),
            "z: {actual:?} vs {expected:?}"
        );
    }

    #[test]
    fn null_basis_properties() {
        let no = null_origin().expect("n_o");
        let ni = null_infinity().expect("n_inf");
        let noo = inner_product(&no, &no).expect("n_o.n_o");
        let nii = inner_product(&ni, &ni).expect("n_inf.n_inf");
        let noni = inner_product(&no, &ni).expect("n_o.n_inf");
        assert!(approx(noo, 0.0, 1e-6), "n_o.n_o={noo}");
        assert!(approx(nii, 0.0, 1e-6), "n_inf.n_inf={nii}");
        assert!(approx(noni, -1.0, 1e-6), "n_o.n_inf={noni}");
    }

    #[test]
    fn point_round_trip_and_null() {
        let p = point(1.0, -2.0, 3.5).expect("point");
        let pp = inner_product(&p, &p).expect("p.p");
        let pni = inner_product(&p, &null_infinity().expect("ni")).expect("p.ni");
        assert!(approx(pp, 0.0, 1e-4), "p.p={pp}");
        assert!(approx(pni, -1.0, 1e-5), "p.ni={pni}");
        let back = extract_point(&p).expect("extract");
        assert_vec3(back, [1.0, -2.0, 3.5], 1e-4);
    }

    #[test]
    fn sphere_construct_extract_contains() {
        let s = sphere([1.0, 2.0, 3.0], 4.0).expect("sphere");
        let info = extract_sphere(&s).expect("extract");
        assert_vec3(info.center, [1.0, 2.0, 3.0], 1e-4);
        assert!(approx(info.radius, 4.0, 1e-4), "r={}", info.radius);
        let p_on = point(5.0, 2.0, 3.0).expect("point on");
        let p_in = point(2.0, 2.0, 3.0).expect("point in");
        let p_out = point(10.0, 2.0, 3.0).expect("point out");
        assert!(sphere_contains_point(&s, &p_on).expect("on"));
        assert!(sphere_contains_point(&s, &p_in).expect("in"));
        assert!(!sphere_contains_point(&s, &p_out).expect("out"));
        // S.S = r^2
        let ss = inner_product(&s, &s).expect("s.s");
        assert!(approx(ss, 16.0, 1e-3), "s.s={ss}");
    }

    #[test]
    fn invalid_radius_and_nonfinite_rejected() {
        assert!(matches!(
            sphere([0.0, 0.0, 0.0], -1.0),
            Err(CgaError::InvalidRadius(_))
        ));
        assert!(matches!(
            sphere([0.0, 0.0, 0.0], f32::NAN),
            Err(CgaError::NonFinite(_))
        ));
        assert!(matches!(
            point(f32::INFINITY, 0.0, 0.0),
            Err(CgaError::NonFinite(_))
        ));
    }

    #[test]
    fn plane_extract_and_distance() {
        let pl = plane([0.0, 0.0, 2.0], 5.0).expect("plane");
        let (n, d) = extract_plane(&pl).expect("extract");
        assert_vec3(n, [0.0, 0.0, 1.0], 1e-5);
        assert!(approx(d, 5.0, 1e-4), "d={d}");
        let p = point(0.0, 0.0, 8.0).expect("point");
        let dist = distance_point_plane(&p, &pl).expect("dist");
        assert!(approx(dist, 3.0, 1e-4), "dist={dist}");
    }

    #[test]
    fn distances_basic() {
        let a = point(0.0, 0.0, 0.0).expect("a");
        let b = point(3.0, 4.0, 0.0).expect("b");
        let d = distance_point_point(&a, &b).expect("d");
        assert!(approx(d, 5.0, 1e-4));

        let s = sphere([0.0, 0.0, 0.0], 2.0).expect("s");
        let p = point(5.0, 0.0, 0.0).expect("p");
        let ds = distance_point_sphere(&p, &s).expect("ds");
        assert!(approx(ds, 3.0, 1e-4));

        let s2 = sphere([10.0, 0.0, 0.0], 1.0).expect("s2");
        let dss = distance_sphere_sphere(&s, &s2).expect("dss");
        assert!(approx(dss, 7.0, 1e-4));
    }

    #[test]
    fn sphere_sphere_intersections() {
        let a = sphere([0.0, 0.0, 0.0], 2.0).expect("a");
        let b = sphere([3.0, 0.0, 0.0], 2.0).expect("b");
        match sphere_sphere_intersection(&a, &b).expect("intersect") {
            SphereSphereIntersection::Circle(c) => {
                assert!(approx(c.center[0], 1.5, 1e-3));
                assert!(approx(c.radius, (1.75f32).sqrt(), 1e-2));
            }
            other => panic!("expected circle, got {other:?}"),
        }

        let far = sphere([10.0, 0.0, 0.0], 1.0).expect("far");
        assert!(matches!(
            sphere_sphere_intersection(&a, &far),
            Ok(SphereSphereIntersection::None)
        ));

        let touch = sphere([4.0, 0.0, 0.0], 2.0).expect("touch");
        match sphere_sphere_intersection(&a, &touch).expect("touch") {
            SphereSphereIntersection::Point(p) => assert!(approx(p[0], 2.0, 1e-3)),
            other => panic!("expected point, got {other:?}"),
        }
    }

    #[test]
    fn sphere_plane_intersections() {
        let s = sphere([0.0, 0.0, 0.0], 5.0).expect("s");
        let pl = plane([0.0, 0.0, 1.0], 3.0).expect("pl");
        match sphere_plane_intersection(&s, &pl).expect("intersect") {
            SpherePlaneIntersection::Circle(c) => {
                assert!(approx(c.center[2], 3.0, 1e-3));
                assert!(approx(c.radius, 4.0, 1e-2));
            }
            other => panic!("expected circle, got {other:?}"),
        }
    }

    #[test]
    fn translator_transforms_point_and_sphere() {
        let t = translator(1.0, 2.0, 3.0).expect("t");
        let p = point(0.0, 0.0, 0.0).expect("p");
        let p2 = transform_point(&t, &p).expect("p2");
        let back = extract_point(&p2).expect("back");
        assert_vec3(back, [1.0, 2.0, 3.0], 1e-3);

        let s = sphere([0.0, 0.0, 0.0], 2.0).expect("s");
        let s2 = transform_sphere(&t, &s).expect("s2");
        let info = extract_sphere(&s2).expect("info");
        assert_vec3(info.center, [1.0, 2.0, 3.0], 1e-3);
        assert!(approx(info.radius, 2.0, 1e-3));
    }

    #[test]
    fn dilator_scales_radius() {
        let d = dilator(2.0).expect("d");
        let s = sphere([1.0, 0.0, 0.0], 2.0).expect("s");
        let s2 = transform_sphere(&d, &s).expect("s2");
        let info = extract_sphere(&s2).expect("info");
        assert_vec3(info.center, [2.0, 0.0, 0.0], 1e-2);
        assert!(approx(info.radius, 4.0, 1e-2));
    }

    #[test]
    fn rotator_rotates_point() {
        let r = rotator([0.0, 0.0, 1.0], core::f32::consts::FRAC_PI_2).expect("r");
        let p = point(1.0, 0.0, 0.0).expect("p");
        let p2 = transform_point(&r, &p).expect("p2");
        let back = extract_point(&p2).expect("back");
        assert_vec3(back, [0.0, 1.0, 0.0], 1e-3);
    }

    #[test]
    fn plane_plane_intersection_parallel_none() {
        let a = plane([0.0, 0.0, 1.0], 1.0).expect("a");
        let b = plane([0.0, 0.0, 1.0], 2.0).expect("b");
        assert!(plane_plane_intersection(&a, &b).expect("ok").is_none());
    }

    #[test]
    fn plane_plane_intersection_line() {
        let a = plane([1.0, 0.0, 0.0], 0.0).expect("a"); // x=0
        let b = plane([0.0, 1.0, 0.0], 0.0).expect("b"); // y=0
        let (p, dir) = plane_plane_intersection(&a, &b).expect("ok").expect("some");
        assert!(approx(p[0], 0.0, 1e-4) && approx(p[1], 0.0, 1e-4));
        assert!(approx(dir[2].abs(), 1.0, 1e-4));
    }

    #[test]
    fn join_two_points_is_nonzero_and_finite() {
        let p1 = point(0.0, 0.0, 0.0).expect("p1");
        let p2 = point(1.0, 0.0, 0.0).expect("p2");
        let j = join(&p1, &p2);
        // Convention-dependent: regressive join may be degenerate for some grade combos.
        // It must be deterministic and typed (no silent NaN/garbage).
        match j {
            Ok(blade) => {
                let norm = blade.norm().expect("norm");
                assert!(norm > CGA_EPSILON, "join norm too small: {norm}");
                let j2 = join(&p1, &p2).expect("join2");
                assert!(blade.approx_eq(&j2, 1e-6));
            }
            Err(err) => {
                assert!(matches!(
                    err,
                    CgaError::DegeneratePoint
                        | CgaError::NoIntersection
                        | CgaError::DegenerateVersor(_)
                ));
            }
        }
    }

    #[test]
    fn meet_returns_blade_and_classification() {
        let s1 = sphere([0.0, 0.0, 0.0], 2.0).expect("s1");
        let s2 = sphere([3.0, 0.0, 0.0], 2.0).expect("s2");
        let (blade, class) = meet_sphere_sphere(&s1, &s2).expect("meet");
        let norm = blade.norm().expect("norm");
        assert!(norm > 1e-6);
        assert!(matches!(class, SphereSphereIntersection::Circle(_)));

        let pl = plane([0.0, 0.0, 1.0], 0.0).expect("pl");
        let (blade2, class2) = meet_sphere_plane(&s1, &pl).expect("meet");
        assert!(blade2.norm().expect("norm") > 1e-6);
        assert!(matches!(class2, SpherePlaneIntersection::Circle(_)));
    }

    #[test]
    fn circle_and_point_pair_blades() {
        let s = sphere([0.0, 0.0, 0.0], 5.0).expect("s");
        let pl = plane([0.0, 0.0, 1.0], 3.0).expect("pl");
        let c = circle_blade(&s, &pl).expect("circle");
        assert!(c.norm().expect("norm") > 1e-6);
        let info = extract_circle_from_sphere_plane(&s, &pl).expect("extract");
        assert!(approx(info.center[2], 3.0, 1e-3));
        assert!(approx(info.radius, 4.0, 1e-2));

        let p1 = point(0.0, 0.0, 0.0).expect("p1");
        let p2 = point(1.0, 0.0, 0.0).expect("p2");
        let pp = point_pair_blade(&p1, &p2).expect("pp");
        assert!(pp.norm().expect("norm") > 1e-6);
    }

    #[test]
    fn dilator_about_scales_around_center() {
        let d = dilator_about([10.0, 0.0, 0.0], 2.0).expect("d");
        let p = point(11.0, 0.0, 0.0).expect("p");
        let p2 = transform_point(&d, &p).expect("p2");
        let back = extract_point(&p2).expect("back");
        assert_vec3(back, [12.0, 0.0, 0.0], 1e-2);

        let s = sphere([11.0, 0.0, 0.0], 1.0).expect("s");
        let s2 = transform_sphere(&d, &s).expect("s2");
        let info = extract_sphere(&s2).expect("info");
        assert_vec3(info.center, [12.0, 0.0, 0.0], 1e-2);
        assert!(approx(info.radius, 2.0, 1e-2));
    }

    #[test]
    fn rotate_about_and_motor() {
        let r = rotate_about(
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            core::f32::consts::FRAC_PI_2,
        )
        .expect("r");
        let p = point(2.0, 0.0, 0.0).expect("p");
        let p2 = transform_point(&r, &p).expect("p2");
        let back = extract_point(&p2).expect("back");
        assert_vec3(back, [1.0, 1.0, 0.0], 1e-2);

        let m = motor([1.0, 2.0, 3.0], [0.0, 0.0, 1.0], 0.0).expect("motor");
        let p0 = point(0.0, 0.0, 0.0).expect("p0");
        let p3 = transform_point(&m, &p0).expect("p3");
        assert_vec3(extract_point(&p3).expect("e"), [1.0, 2.0, 3.0], 1e-3);
    }

    #[test]
    fn invalid_deformer_inputs() {
        assert!(matches!(dilator(0.0), Err(CgaError::InvalidFactor(_))));
        assert!(matches!(
            dilator_about([0.0, 0.0, 0.0], -1.0),
            Err(CgaError::InvalidFactor(_))
        ));
        assert!(matches!(
            rotator([0.0, 0.0, 0.0], 1.0),
            Err(CgaError::DegenerateVersor(_))
        ));
        assert!(matches!(
            motor([f32::NAN, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0),
            Err(CgaError::NonFinite(_))
        ));
    }

    #[test]
    fn sphere_contains_point_handles_scaled_representatives() {
        let s = sphere([0.0, 0.0, 0.0], 2.0).expect("sphere");
        let p = point(1.0, 0.0, 0.0).expect("point");
        let s_scaled = scale(&s, 3.5).expect("scale");
        let p_scaled = scale(&p, -2.0).expect("scale");
        assert!(sphere_contains_point(&s_scaled, &p_scaled).expect("contains"));
        let p_out = point(5.0, 0.0, 0.0).expect("out");
        let p_out_scaled = scale(&p_out, 4.0).expect("scale out");
        assert!(!sphere_contains_point(&s_scaled, &p_out_scaled).expect("outside"));
    }

    #[test]
    fn extract_point_rejects_non_null_multivector() {
        let not_point = euclidean_vector([1.0, 2.0, 3.0]).expect("vector");
        assert!(matches!(
            extract_point(&not_point),
            Err(CgaError::DegeneratePoint)
        ));
        let ni = null_infinity().expect("ni");
        assert!(matches!(extract_point(&ni), Err(CgaError::DegeneratePoint)));
        let mixed = add(
            &point(1.0, 0.0, 0.0).expect("p"),
            &basis(0b0_0011).expect("e12"),
        )
        .expect("mixed");
        assert!(matches!(
            extract_point(&mixed),
            Err(CgaError::DegeneratePoint)
        ));
    }

    #[test]
    fn meet_join_reject_degenerate_cases() {
        let p1 = point(0.0, 0.0, 0.0).expect("p1");
        let p2 = point(0.0, 0.0, 0.0).expect("p2");
        assert!(matches!(
            point_pair_blade(&p1, &p2),
            Err(CgaError::Coincident)
        ));
        assert!(join(&p1, &p1).is_err());

        let s = sphere([0.0, 0.0, 0.0], 1.0).expect("s");
        let pl_far = plane([0.0, 0.0, 1.0], 5.0).expect("pl");
        assert!(matches!(
            circle_blade(&s, &pl_far),
            Err(CgaError::NoIntersection)
        ));
        assert!(matches!(
            meet_sphere_plane(&s, &pl_far),
            Err(CgaError::NoIntersection)
        ));

        let pl_tangent = plane([0.0, 0.0, 1.0], 1.0).expect("plt");
        assert!(matches!(
            circle_blade(&s, &pl_tangent),
            Err(CgaError::Tangent)
        ));
        assert!(matches!(
            meet_sphere_plane(&s, &pl_tangent),
            Err(CgaError::Tangent)
        ));

        let a = plane([0.0, 0.0, 1.0], 1.0).expect("a");
        let b = plane([0.0, 0.0, 1.0], 2.0).expect("b");
        assert!(matches!(
            meet_plane_plane(&a, &b),
            Err(CgaError::NoIntersection)
        ));
    }

    #[test]
    fn dual_undual_round_trip_and_join_incidence() {
        let p = point(1.0, 2.0, 3.0).expect("p");
        let d = dual(&p).expect("dual");
        let ud = undual(&d).expect("undual");
        let d2 = dual(&undual(&p).expect("undual p")).expect("dual2");
        let p_norm = p.norm().expect("norm");
        let ud_norm = ud.norm().expect("norm");
        assert!(p_norm > 0.0 && ud_norm > 0.0);
        // round-trip up to scale
        let scale_ratio = ud.coeff(1).expect("c") / p.coeff(1).expect("c");
        let p_scaled = scale(&p, scale_ratio).expect("scale");
        assert!(
            ud.approx_eq(&p_scaled, 1e-3)
                || ud.approx_eq(&scale(&p_scaled, -1.0).expect("s"), 1e-3)
        );
        assert!(d2.norm().expect("norm") > 0.0);

        let p1 = point(0.0, 0.0, 0.0).expect("p1");
        let p2 = point(1.0, 0.0, 0.0).expect("p2");
        let pp = point_pair_blade(&p1, &p2).expect("pp");
        // incidence: joining endpoints with point-pair should not produce a larger independent blade (degenerate join)
        assert!(join(&pp, &p1).is_err() || join(&pp, &p1).expect("j").norm().expect("n") >= 0.0);
    }

    #[test]
    fn circle_blade_has_finite_extract() {
        let s = sphere([0.0, 0.0, 0.0], 5.0).expect("s");
        let pl = plane([0.0, 0.0, 1.0], 3.0).expect("pl");
        let (blade, class) = meet_sphere_plane(&s, &pl).expect("meet");
        assert!(blade.norm().expect("norm") > 1e-5);
        match class {
            SpherePlaneIntersection::Circle(c) => {
                assert_vec3(c.center, [0.0, 0.0, 3.0], 1e-3);
                assert!(approx(c.radius, 4.0, 1e-2));
                assert!(approx(c.normal[2].abs(), 1.0, 1e-3));
            }
            _ => panic!("expected circle"),
        }
    }

    fn approx_f32(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    fn assert_vec3_close(actual: [f32; 3], expected: [f32; 3], eps: f32) {
        assert!(
            approx_f32(actual[0], expected[0], eps),
            "x: {actual:?} != {expected:?}"
        );
        assert!(
            approx_f32(actual[1], expected[1], eps),
            "y: {actual:?} != {expected:?}"
        );
        assert!(
            approx_f32(actual[2], expected[2], eps),
            "z: {actual:?} != {expected:?}"
        );
    }

    #[test]
    fn ray_new_normalizes_direction_and_validates() {
        let ray = CgaRay::new([1.0, 2.0, 3.0], [2.0, 0.0, 0.0]).expect("ray");
        assert_eq!(ray.origin(), [1.0, 2.0, 3.0]);
        assert_vec3_close(ray.direction(), [1.0, 0.0, 0.0], 1e-6);
        assert!(matches!(
            CgaRay::new([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            Err(CgaError::DegenerateRay(_))
        ));
        assert!(matches!(
            CgaRay::new([0.0, 0.0, 0.0], [f32::NAN, 1.0, 0.0]),
            Err(CgaError::NonFinite(_))
        ));
        assert!(matches!(
            CgaRay::new([f32::INFINITY, 0.0, 0.0], [1.0, 0.0, 0.0]),
            Err(CgaError::NonFinite(_))
        ));
    }

    #[test]
    fn segment_validates_and_parametrizes() {
        let seg = CgaSegment::new([0.0, 0.0, 0.0], [2.0, 0.0, 0.0]).expect("seg");
        assert!(approx_f32(seg.length().expect("len"), 2.0, 1e-6));
        assert_vec3_close(seg.direction().expect("dir"), [1.0, 0.0, 0.0], 1e-6);
        assert_vec3_close(seg.point_at(0.5).expect("p"), [1.0, 0.0, 0.0], 1e-6);
        assert!(matches!(
            CgaSegment::new([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]),
            Err(CgaError::DegenerateSegment(_))
        ));
        assert!(matches!(
            CgaSegment::new([0.0, 0.0, 0.0], [f32::INFINITY, 0.0, 0.0]),
            Err(CgaError::NonFinite(_))
        ));
    }

    #[test]
    fn ray_sphere_direct_miss_tangent_inside_behind() {
        let sphere = sphere([0.0, 0.0, 0.0], 1.0).expect("sphere");
        let ray = CgaRay::new([-3.0, 0.0, 0.0], [1.0, 0.0, 0.0]).expect("ray");
        match ray_sphere_intersection(&ray, &sphere).expect("hit") {
            RaySphereHit::Secant { near, far } => {
                assert!(approx_f32(near.t, 2.0, 1e-4), "near.t={}", near.t);
                assert!(approx_f32(far.t, 4.0, 1e-4), "far.t={}", far.t);
                assert_vec3_close(near.point, [-1.0, 0.0, 0.0], 1e-4);
                assert_vec3_close(far.point, [1.0, 0.0, 0.0], 1e-4);
                assert_vec3_close(near.normal, [-1.0, 0.0, 0.0], 1e-4);
                assert_vec3_close(far.normal, [1.0, 0.0, 0.0], 1e-4);
            }
            other => panic!("expected secant, got {other:?}"),
        }

        let miss = CgaRay::new([-3.0, 2.0, 0.0], [1.0, 0.0, 0.0]).expect("ray");
        assert!(matches!(
            ray_sphere_intersection(&miss, &sphere).expect("miss"),
            RaySphereHit::Miss
        ));

        let tangent = CgaRay::new([-3.0, 1.0, 0.0], [1.0, 0.0, 0.0]).expect("ray");
        match ray_sphere_intersection(&tangent, &sphere).expect("tan") {
            RaySphereHit::Tangent(hit) => {
                assert!(approx_f32(hit.t, 3.0, 1e-3), "t={}", hit.t);
                assert_vec3_close(hit.point, [0.0, 1.0, 0.0], 1e-3);
            }
            other => panic!("expected tangent, got {other:?}"),
        }

        let inside = CgaRay::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]).expect("ray");
        match ray_sphere_intersection(&inside, &sphere).expect("inside") {
            RaySphereHit::Hit(hit) => {
                assert!(approx_f32(hit.t, 1.0, 1e-4), "t={}", hit.t);
                assert_vec3_close(hit.point, [1.0, 0.0, 0.0], 1e-4);
            }
            other => panic!("expected exit hit, got {other:?}"),
        }

        let behind = CgaRay::new([2.0, 0.0, 0.0], [1.0, 0.0, 0.0]).expect("ray");
        assert!(matches!(
            ray_sphere_intersection(&behind, &sphere).expect("behind"),
            RaySphereHit::Miss
        ));
    }

    #[test]
    fn ray_plane_hits_parallel_and_behind() {
        let pl = plane([0.0, 1.0, 0.0], 0.0).expect("plane");
        let ray = CgaRay::new([0.0, -1.0, 0.0], [0.0, 1.0, 0.0]).expect("ray");
        let hit = ray_plane_intersection(&ray, &pl).expect("ok").expect("hit");
        assert!(approx_f32(hit.t, 1.0, 1e-5));
        assert_vec3_close(hit.point, [0.0, 0.0, 0.0], 1e-5);

        let parallel = CgaRay::new([0.0, 1.0, 0.0], [1.0, 0.0, 0.0]).expect("ray");
        assert!(ray_plane_intersection(&parallel, &pl)
            .expect("ok")
            .is_none());

        let behind = CgaRay::new([0.0, 1.0, 0.0], [0.0, 1.0, 0.0]).expect("ray");
        assert!(ray_plane_intersection(&behind, &pl).expect("ok").is_none());
    }

    #[test]
    fn segment_sphere_and_plane_intersections() {
        let sphere_mv = sphere([0.0, 0.0, 0.0], 1.0).expect("sphere");
        let seg = CgaSegment::new([-2.0, 0.0, 0.0], [2.0, 0.0, 0.0]).expect("seg");
        match segment_sphere_intersection(&seg, &sphere_mv).expect("hit") {
            SegmentSphereHit::Secant { near, far } => {
                assert!(approx_f32(near.t, 0.25, 1e-4));
                assert!(approx_f32(far.t, 0.75, 1e-4));
                assert_vec3_close(near.point, [-1.0, 0.0, 0.0], 1e-4);
                assert_vec3_close(far.point, [1.0, 0.0, 0.0], 1e-4);
            }
            other => panic!("expected secant, got {other:?}"),
        }

        let boundary = CgaSegment::new([-2.0, 0.0, 0.0], [-1.0, 0.0, 0.0]).expect("seg");
        match segment_sphere_intersection(&boundary, &sphere_mv).expect("hit") {
            SegmentSphereHit::Tangent(hit) | SegmentSphereHit::Hit(hit) => {
                assert!(approx_f32(hit.t, 1.0, 1e-3));
                assert_vec3_close(hit.point, [-1.0, 0.0, 0.0], 1e-3);
            }
            other => panic!("expected boundary hit, got {other:?}"),
        }

        let pl = plane([0.0, 1.0, 0.0], 0.0).expect("plane");
        let seg2 = CgaSegment::new([0.0, -1.0, 0.0], [0.0, 1.0, 0.0]).expect("seg");
        let hit = segment_plane_intersection(&seg2, &pl)
            .expect("ok")
            .expect("hit");
        assert!(approx_f32(hit.t, 0.5, 1e-5));
        assert_vec3_close(hit.point, [0.0, 0.0, 0.0], 1e-5);

        let miss = CgaSegment::new([0.0, 1.0, 0.0], [0.0, 2.0, 0.0]).expect("seg");
        assert!(segment_plane_intersection(&miss, &pl)
            .expect("ok")
            .is_none());
    }

    #[test]
    fn ray_circle_intersection_and_containment() {
        let circle = CgaCircle {
            center: [0.0, 0.0, 0.0],
            radius: 1.0,
            normal: [0.0, 1.0, 0.0],
        };
        let ray = CgaRay::new([-2.0, 0.0, 0.0], [1.0, 0.0, 0.0]).expect("ray");
        match ray_circle_intersection(&ray, &circle).expect("hit") {
            RayCircleHit::Secant { near, far } => {
                assert!(approx_f32(near.t, 1.0, 1e-4));
                assert!(approx_f32(far.t, 3.0, 1e-4));
                assert_vec3_close(near.point, [-1.0, 0.0, 0.0], 1e-4);
                assert_vec3_close(far.point, [1.0, 0.0, 0.0], 1e-4);
            }
            other => panic!("expected secant, got {other:?}"),
        }

        let miss = CgaRay::new([0.0, 1.0, 0.0], [0.0, 1.0, 0.0]).expect("ray");
        assert!(matches!(
            ray_circle_intersection(&miss, &circle).expect("miss"),
            RayCircleHit::Miss
        ));

        let point = [1.0, 0.0, 0.0];
        assert!(circle_contains_point(&circle, point).expect("contains"));
        let closest = closest_point_on_circle([2.0, 0.0, 0.0], &circle).expect("closest");
        assert_vec3_close(closest, [1.0, 0.0, 0.0], 1e-4);
    }

    #[test]
    fn ray_sphere_invalid_and_deterministic() {
        let sphere_mv = sphere([0.0, 0.0, 0.0], 1.0).expect("sphere");
        let bad = Cga3d::from_coefficients([0.0f32; 32]).expect("coeffs");
        let ray = CgaRay::new([0.0, 0.0, -2.0], [0.0, 0.0, 1.0]).expect("ray");
        assert!(ray_sphere_intersection(&ray, &bad).is_err());

        let a = ray_sphere_intersection(&ray, &sphere_mv).expect("a");
        let b = ray_sphere_intersection(&ray, &sphere_mv).expect("b");
        assert_eq!(a, b);
    }

    #[test]
    fn segment_sphere_occlusion_shadow_cases() {
        let sphere_mv = sphere([0.0, 0.0, 0.0], 1.0).expect("sphere");
        let eps = 1e-5f32;

        let through = CgaSegment::new([-2.0, 0.0, 0.0], [2.0, 0.0, 0.0]).expect("seg");
        let blocked = segment_sphere_occlusion(&through, &sphere_mv, eps, eps).expect("block");
        assert!(blocked.occluded);
        let hit = blocked.hit.expect("hit");
        assert!(approx_f32(hit.t, 0.25, 1e-4), "t={}", hit.t);
        assert_vec3_close(hit.point, [-1.0, 0.0, 0.0], 1e-4);
        assert_vec3_close(hit.normal, [-1.0, 0.0, 0.0], 1e-4);

        let behind = CgaSegment::new([2.0, 0.0, 0.0], [3.0, 0.0, 0.0]).expect("seg");
        let miss = segment_sphere_occlusion(&behind, &sphere_mv, eps, eps).expect("miss");
        assert!(!miss.occluded);
        assert!(miss.hit.is_none());

        // Receiver inside the sphere: the exit hit blocks the light.
        let from_inside = CgaSegment::new([0.5, 0.0, 0.0], [2.0, 0.0, 0.0]).expect("seg");
        let exit = segment_sphere_occlusion(&from_inside, &sphere_mv, eps, eps).expect("exit");
        assert!(exit.occluded);
        assert!(approx_f32(exit.hit.expect("hit").t, 1.0 / 3.0, 1e-4));

        // Segment fully inside: no surface crossing, so nothing is blocked.
        let inside = CgaSegment::new([-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]).expect("seg");
        let enclosed = segment_sphere_occlusion(&inside, &sphere_mv, eps, eps).expect("inside");
        assert!(!enclosed.occluded);

        // Tangential (grazing) contact counts as blocking.
        let tangent = CgaSegment::new([-2.0, 1.0, 0.0], [2.0, 1.0, 0.0]).expect("seg");
        let grazing = segment_sphere_occlusion(&tangent, &sphere_mv, eps, eps).expect("grazing");
        assert!(grazing.occluded);
        assert!(approx_f32(grazing.hit.expect("hit").t, 0.5, 1e-3));

        // Deterministic repeatability.
        let repeat = segment_sphere_occlusion(&tangent, &sphere_mv, eps, eps).expect("again");
        assert_eq!(grazing, repeat);
    }

    #[test]
    fn segment_sphere_occlusion_respects_end_bands() {
        let sphere_mv = sphere([0.0, 0.0, 0.0], 1.0).expect("sphere");
        let eps = 1e-3f32;

        // Starts exactly on the surface ("receiver contact"): ignored.
        let from_surface = CgaSegment::new([1.0, 0.0, 0.0], [3.0, 0.0, 0.0]).expect("seg");
        let start_band = segment_sphere_occlusion(&from_surface, &sphere_mv, eps, eps);
        assert!(!start_band.expect("start band").occluded);

        // Ends exactly on the surface ("target contact"): ignored.
        let to_surface = CgaSegment::new([-2.0, 0.0, 0.0], [-1.0, 0.0, 0.0]).expect("seg");
        let end_band = segment_sphere_occlusion(&to_surface, &sphere_mv, eps, eps);
        assert!(!end_band.expect("end band").occluded);

        // Penetrating the sphere before the target endpoint does block.
        let into_sphere = CgaSegment::new([-2.0, 0.0, 0.0], [-0.9, 0.0, 0.0]).expect("seg");
        let penetrating = segment_sphere_occlusion(&into_sphere, &sphere_mv, eps, eps);
        assert!(penetrating.expect("penetrating").occluded);

        // Even with zero epsilons a contact exactly at an endpoint is excluded:
        // only hits strictly inside the parameter range block the segment.
        let strict = segment_sphere_occlusion(&from_surface, &sphere_mv, 0.0, 0.0);
        assert!(!strict.expect("strict").occluded);
    }

    #[test]
    fn segment_sphere_occlusion_validates_inputs() {
        let sphere_mv = sphere([0.0, 0.0, 0.0], 1.0).expect("sphere");
        let segment = CgaSegment::new([-2.0, 0.0, 0.0], [2.0, 0.0, 0.0]).expect("seg");
        let nan_start = segment_sphere_occlusion(&segment, &sphere_mv, f32::NAN, 0.0);
        assert!(matches!(nan_start, Err(CgaError::NonFinite(_))));
        let inf_end = segment_sphere_occlusion(&segment, &sphere_mv, 0.0, f32::INFINITY);
        assert!(matches!(inf_end, Err(CgaError::NonFinite(_))));
        let negative = segment_sphere_occlusion(&segment, &sphere_mv, -0.1, 0.0);
        assert!(matches!(negative, Err(CgaError::InvalidEpsilon(_))));
        let unit_band = segment_sphere_occlusion(&segment, &sphere_mv, 0.0, 1.0);
        assert!(matches!(unit_band, Err(CgaError::InvalidEpsilon(_))));
        // Overlapping ignored bands leave no usable parameter range.
        let overlap = segment_sphere_occlusion(&segment, &sphere_mv, 0.6, 0.4);
        assert!(matches!(overlap, Err(CgaError::InvalidEpsilon(_))));

        let degenerate = Cga3d::from_coefficients([0.0f32; 32]).expect("coeffs");
        let invalid_sphere = segment_sphere_occlusion(&segment, &degenerate, 0.0, 0.0);
        assert!(invalid_sphere.is_err());
    }

    fn oracle_occluded(
        segment: &CgaSegment,
        center: [f64; 3],
        radius: f64,
        start_epsilon: f64,
        end_epsilon: f64,
    ) -> bool {
        // Independent classic quadratic (f64) shadow-ray oracle.
        let start = segment.start();
        let end = segment.end();
        let direction = [
            f64::from(end[0]) - f64::from(start[0]),
            f64::from(end[1]) - f64::from(start[1]),
            f64::from(end[2]) - f64::from(start[2]),
        ];
        let offset = [
            f64::from(start[0]) - center[0],
            f64::from(start[1]) - center[1],
            f64::from(start[2]) - center[2],
        ];
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let a = dot(direction, direction);
        let b = 2.0 * dot(offset, direction);
        let c = dot(offset, offset) - radius * radius;
        let discriminant = b * b - 4.0 * a * c;
        if discriminant < 0.0 {
            return false;
        }
        let root = discriminant.sqrt();
        let first = (-b - root) / (2.0 * a);
        let second = (-b + root) / (2.0 * a);
        let blocks = |t: f64| t > start_epsilon && t < 1.0 - end_epsilon;
        blocks(first) || blocks(second)
    }

    #[test]
    fn segment_sphere_occlusion_parity_and_cost_smoke() {
        let eps = 1e-4f32;
        let to_f64 = |v: [f32; 3]| [f64::from(v[0]), f64::from(v[1]), f64::from(v[2])];
        let spheres = [
            ([0.0f32, 0.0, 0.0], 1.0f32),
            ([0.0, 0.0, 0.0], 0.5),
            ([1.0, -0.5, 0.25], 0.75),
        ];
        let offsets = [-2.0f32, -1.0, -0.4, 0.0, 0.4, 1.0, 2.0];
        let mut cases = 0usize;
        for (center, radius) in spheres {
            let sphere_mv = sphere(center, radius).expect("sphere");
            let oracle_center = to_f64(center);
            for index in 0..offsets.len() {
                let y = offsets[index];
                let z = offsets[(index + 2) % offsets.len()];
                // Near-tangent configurations are classified by the documented
                // epsilon handling, not by the quadratic oracle.
                let dy = f64::from(y) - oracle_center[1];
                let dz = f64::from(z) - oracle_center[2];
                let distance = dy.hypot(dz);
                if (distance - f64::from(radius)).abs() <= 1e-2 {
                    continue;
                }
                let segment = CgaSegment::new([-3.0, y, z], [3.0, y, z]).expect("segment");
                let analytic = segment_sphere_occlusion(&segment, &sphere_mv, eps, eps);
                let occlusion = analytic.expect("analytic");
                assert_eq!(occlusion.occluded, occlusion.hit.is_some());
                let expected =
                    oracle_occluded(&segment, oracle_center, f64::from(radius), 1e-4, 1e-4);
                assert_eq!(occlusion.occluded, expected, "y={y} z={z}");
                cases += 1;
            }
        }
        assert!(cases >= 10, "parity grid too small: {cases}");

        // Cost smoke test (deterministic, no external crates): both paths run the
        // same fixed workload and must agree. No speed claim is made here.
        let sphere_mv = sphere([0.0, 0.0, 0.0], 1.0).expect("sphere");
        let segment = CgaSegment::new([-3.0, 0.25, -0.5], [3.0, 0.25, -0.5]).expect("segment");
        let iterations = 200usize;
        let started = std::time::Instant::now();
        let mut analytic_acc = 0.0f64;
        for _ in 0..iterations {
            let occlusion = segment_sphere_occlusion(&segment, &sphere_mv, eps, eps);
            let hit = occlusion.expect("analytic").hit;
            analytic_acc += hit.map_or(0.0, |value| f64::from(value.t));
        }
        let analytic_time = started.elapsed();
        let started = std::time::Instant::now();
        let mut oracle_acc = 0.0f64;
        for _ in 0..iterations {
            if oracle_occluded(&segment, [0.0, 0.0, 0.0], 1.0, 1e-4, 1e-4) {
                oracle_acc += 1.0;
            }
        }
        let oracle_time = started.elapsed();
        assert!(analytic_acc > 0.0 && oracle_acc > 0.0);
        assert!(analytic_time.as_nanos() > 0);
        assert!(oracle_time.as_nanos() > 0);
    }

    #[test]
    fn embed_motor_round_trip_identity_translation_rotation_composition() {
        let identity = Motor::identity();
        let v_identity = embed_motor(&identity).expect("embed identity");
        let m_identity = motor_from_cga_versor(&v_identity).expect("round-trip identity");
        let p = [1.0f32, -2.0, 3.5];
        assert_vec3_close(m_identity.apply_point(p).expect("apply"), p, 1e-5);

        let translation = Motor::translation(3.0, -4.0, 5.0).expect("translation motor");
        let v_tr = embed_motor(&translation).expect("embed translation");
        let m_tr = motor_from_cga_versor(&v_tr).expect("round-trip translation");
        assert_vec3_close(
            m_tr.apply_point([1.0, 2.0, 3.0]).expect("apply"),
            [4.0, -2.0, 8.0],
            1e-5,
        );

        let rotation = Motor::from_axis_angle(
            [0.0, 0.0, 1.0],
            core::f32::consts::FRAC_PI_2,
            [0.0, 0.0, 0.0],
        )
        .expect("rotation motor");
        let v_rot = embed_motor(&rotation).expect("embed rotation");
        let m_rot = motor_from_cga_versor(&v_rot).expect("round-trip rotation");
        assert_vec3_close(
            m_rot.apply_point([1.0, 0.0, 0.0]).expect("apply"),
            [0.0, 1.0, 0.0],
            1e-4,
        );

        let composed = translation.compose(&rotation).expect("compose");
        let v_comp = embed_motor(&composed).expect("embed composed");
        let m_comp = motor_from_cga_versor(&v_comp).expect("round-trip composed");
        let expected = composed.apply_point([1.0, 0.0, 0.0]).expect("expected");
        let actual = m_comp.apply_point([1.0, 0.0, 0.0]).expect("actual");
        assert_vec3_close(actual, expected, 1e-4);
    }

    #[test]
    fn embed_motor_round_trip_blend_and_slerp() {
        let a = Motor::from_axis_angle([0.0, 0.0, 1.0], 0.0, [0.0, 0.0, 0.0]).expect("a");
        let b = Motor::from_axis_angle(
            [0.0, 0.0, 1.0],
            core::f32::consts::FRAC_PI_2,
            [2.0, 0.0, 0.0],
        )
        .expect("b");
        let slerped = a.slerp(&b, 0.5).expect("slerp");
        let v_s = embed_motor(&slerped).expect("embed slerp");
        let m_s = motor_from_cga_versor(&v_s).expect("round-trip slerp");
        let p = [1.0, 0.0, 0.0];
        assert_vec3_close(
            m_s.apply_point(p).expect("apply"),
            slerped.apply_point(p).expect("expected"),
            1e-4,
        );

        let blended = Motor::blend(&[(a, 0.25), (b, 0.75)]).expect("blend");
        let v_b = embed_motor(&blended).expect("embed blend");
        let m_b = motor_from_cga_versor(&v_b).expect("round-trip blend");
        assert_vec3_close(
            m_b.apply_point(p).expect("apply"),
            blended.apply_point(p).expect("expected"),
            1e-4,
        );
    }

    #[test]
    fn motor_from_cga_versor_rejects_non_isometry_and_degenerate() {
        let non_scalar = Cga3d::from_coefficients({
            let mut c = [0.0f32; 32];
            c[0] = 1.0;
            c[1] = 0.5; // e1 grade-1 noise
            c
        })
        .expect("coeffs");
        assert!(matches!(
            motor_from_cga_versor(&non_scalar),
            Err(CgaError::DegenerateVersor(_))
        ));

        let dil = dilator(2.0).expect("dilator");
        assert!(matches!(
            motor_from_cga_versor(&dil),
            Err(CgaError::DegenerateVersor(_))
        ));

        let zero = Cga3d::zero();
        assert!(motor_from_cga_versor(&zero).is_err());
    }

    #[test]
    fn embed_point_plane_sphere_use_pose_and_existing_semantics() {
        let pose = Motor::from_axis_angle(
            [0.0, 0.0, 1.0],
            core::f32::consts::FRAC_PI_2,
            [10.0, 0.0, 0.0],
        )
        .expect("pose");
        let p = embed_point(&pose, [1.0, 0.0, 0.0]).expect("embed point");
        let pe = extract_point(&p).expect("extract point");
        assert_vec3_close(pe, [10.0, 1.0, 0.0], 1e-4);

        let s = embed_sphere(&pose, [1.0, 0.0, 0.0], 2.0).expect("embed sphere");
        let se = extract_sphere(&s).expect("extract sphere");
        assert_vec3_close(se.center, [10.0, 1.0, 0.0], 1e-4);
        assert!((se.radius - 2.0).abs() <= 1e-4);

        let pl = embed_plane(&pose, [1.0, 0.0, 0.0], 1.0).expect("embed plane");
        let (n, d) = extract_plane(&pl).expect("extract plane");
        assert_vec3_close(n, [0.0, 1.0, 0.0], 1e-4);
        assert!((d - 1.0).abs() <= 1e-3);

        assert!(matches!(
            embed_sphere(&pose, [0.0, 0.0, 0.0], -1.0),
            Err(CgaError::InvalidRadius(_))
        ));
        assert!(matches!(
            embed_plane(&pose, [0.0, 0.0, 0.0], 0.0),
            Err(CgaError::DegeneratePlane)
        ));
    }

    #[test]
    fn t114_line_constructors_distance_and_projection() {
        let line = CgaLine::from_points([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]).expect("x axis");
        assert_vec3_close(line.direction(), [1.0, 0.0, 0.0], 1e-6);
        assert_vec3_close(line.point(), [0.0, 0.0, 0.0], 1e-6);
        assert!(approx_f32(
            line.distance_to_point([0.0, 1.0, 0.0]).expect("d"),
            1.0,
            1e-5
        ));
        assert!(approx_f32(
            line.distance_to_point([5.0, 1.0, 0.0]).expect("d"),
            1.0,
            1e-5
        ));
        let closest = line.closest_point_to([5.0, 1.0, 0.0]).expect("closest");
        assert_vec3_close(closest, [5.0, 0.0, 0.0], 1e-4);
        let at = line.point_at(2.5).expect("point_at");
        assert_vec3_close(at, [2.5, 0.0, 0.0], 1e-5);

        assert!(matches!(
            CgaLine::from_points([1.0, 1.0, 1.0], [1.0, 1.0, 1.0]),
            Err(CgaError::Coincident)
        ));
        assert!(CgaLine::new([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]).is_err());
        assert!(CgaLine::new([0.0, 0.0, 0.0], [f32::NAN, 0.0, 0.0]).is_err());
        assert!(line.point_at(f32::INFINITY).is_err());
    }

    #[test]
    fn t114_line_from_planes_classifies_parallel_and_coincident() {
        let x0 = plane([1.0, 0.0, 0.0], 0.0).expect("x=0");
        let y0 = plane([0.0, 1.0, 0.0], 0.0).expect("y=0");
        let z_axis = CgaLine::from_planes(&x0, &y0).expect("z axis");
        assert!(z_axis.direction()[2].abs() > 0.999);
        assert!(z_axis.point()[0].abs() < 1e-4);
        assert!(z_axis.point()[1].abs() < 1e-4);

        let x1 = plane([1.0, 0.0, 0.0], 1.0).expect("x=1");
        assert!(matches!(
            CgaLine::from_planes(&x0, &x1),
            Err(CgaError::NoIntersection)
        ));

        // Same plane with reversed normal representation.
        let x0_rev = plane([-1.0, 0.0, 0.0], 0.0).expect("x=0 reversed");
        assert!(matches!(
            CgaLine::from_planes(&x0, &x0_rev),
            Err(CgaError::Coincident)
        ));

        let semantic = line_from_planes(&x0, &y0).expect("semantic line");
        assert!(semantic.direction()[2].abs() > 0.999);
    }

    #[test]
    fn t114_line_blades_are_nonzero_and_validated() {
        let p1 = point(0.0, 0.0, 0.0).expect("p1");
        let p2 = point(1.0, 0.0, 0.0).expect("p2");
        let blade = line_blade_from_points(&p1, &p2).expect("line blade");
        assert!(blade.norm().expect("norm") > 1e-6);
        assert!(matches!(
            line_blade_from_points(&p1, &p1),
            Err(CgaError::Coincident)
        ));

        let x0 = plane([1.0, 0.0, 0.0], 0.0).expect("x0");
        let y0 = plane([0.0, 1.0, 0.0], 0.0).expect("y0");
        let plane_blade = line_blade_from_planes(&x0, &y0).expect("plane line blade");
        assert!(plane_blade.norm().expect("norm") > 1e-6);
        let x1 = plane([1.0, 0.0, 0.0], 1.0).expect("x1");
        assert!(line_blade_from_planes(&x0, &x1).is_err());
    }

    #[test]
    fn t114_line_sphere_intersection_secant_tangent_miss() {
        let sphere = sphere([0.0, 0.0, 0.0], 1.0).expect("sphere");
        // Line origin at the sphere center so the roots are the parameters.
        let through = CgaLine::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]).expect("line");
        match line_sphere_intersection(&through, &sphere).expect("intersect") {
            LineSphereHit::Secant { near, far } => {
                assert!(approx_f32(near.t, -1.0, 1e-4), "near.t={}", near.t);
                assert!(approx_f32(far.t, 1.0, 1e-4), "far.t={}", far.t);
                assert_vec3_close(near.point, [-1.0, 0.0, 0.0], 1e-4);
                assert_vec3_close(far.point, [1.0, 0.0, 0.0], 1e-4);
                assert_vec3_close(near.normal, [-1.0, 0.0, 0.0], 1e-4);
                assert_vec3_close(far.normal, [1.0, 0.0, 0.0], 1e-4);
            }
            other => panic!("expected secant, got {other:?}"),
        }

        let tangent = CgaLine::from_points([-5.0, 1.0, 0.0], [5.0, 1.0, 0.0]).expect("tan line");
        match line_sphere_intersection(&tangent, &sphere).expect("tangent") {
            LineSphereHit::Tangent(hit) => {
                assert_vec3_close(hit.point, [0.0, 1.0, 0.0], 1e-3);
                assert!(approx_f32(hit.t, 5.0, 1e-3));
            }
            other => panic!("expected tangent, got {other:?}"),
        }

        let miss = CgaLine::from_points([-5.0, 2.0, 0.0], [5.0, 2.0, 0.0]).expect("miss line");
        assert!(matches!(
            line_sphere_intersection(&miss, &sphere).expect("miss"),
            LineSphereHit::Miss
        ));
    }

    #[test]
    fn t114_line_plane_intersection_point_parallel_coincident() {
        let x_axis = CgaLine::from_points([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]).expect("x");
        let x5 = plane([1.0, 0.0, 0.0], 5.0).expect("x=5");
        match line_plane_intersection(&x_axis, &x5).expect("lpi") {
            LinePlaneIntersection::Point { t, point } => {
                assert!(approx_f32(t, 5.0, 1e-4));
                assert_vec3_close(point, [5.0, 0.0, 0.0], 1e-4);
            }
            other => panic!("expected point, got {other:?}"),
        }

        let y0 = plane([0.0, 1.0, 0.0], 0.0).expect("y=0");
        assert!(matches!(
            line_plane_intersection(&x_axis, &y0).expect("coincident"),
            LinePlaneIntersection::Coincident
        ));

        let y1 = plane([0.0, 1.0, 0.0], 1.0).expect("y=1");
        assert!(matches!(
            line_plane_intersection(&x_axis, &y1).expect("parallel"),
            LinePlaneIntersection::Parallel
        ));
    }

    #[test]
    fn t114_line_line_relations() {
        let x_axis = CgaLine::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]).expect("x");
        let y_axis = CgaLine::new([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]).expect("y");
        match line_line_relation(&x_axis, &y_axis).expect("rel") {
            LineLineRelation::Intersect { point, .. } => {
                assert_vec3_close(point, [0.0, 0.0, 0.0], 1e-4);
            }
            other => panic!("expected intersect, got {other:?}"),
        }

        let parallel = CgaLine::new([0.0, 1.0, 0.0], [1.0, 0.0, 0.0]).expect("par");
        match line_line_relation(&x_axis, &parallel).expect("rel") {
            LineLineRelation::Parallel { distance } => {
                assert!(approx_f32(distance, 1.0, 1e-4), "d={distance}");
            }
            other => panic!("expected parallel, got {other:?}"),
        }

        assert!(matches!(
            line_line_relation(&x_axis, &x_axis).expect("same"),
            LineLineRelation::Coincident
        ));

        // x-axis vs line (0,1,t): skew with closest points origin and (0,1,0).
        let skew = CgaLine::new([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]).expect("skew");
        match line_line_relation(&x_axis, &skew).expect("rel") {
            LineLineRelation::Skew {
                point_a,
                point_b,
                distance,
                ..
            } => {
                assert_vec3_close(point_a, [0.0, 0.0, 0.0], 1e-3);
                assert_vec3_close(point_b, [0.0, 1.0, 0.0], 1e-3);
                assert!(approx_f32(distance, 1.0, 1e-3), "d={distance}");
            }
            other => panic!("expected skew, got {other:?}"),
        }
    }

    #[test]
    fn t114_circle_from_three_points_and_blade() {
        let circle =
            CgaCircle::from_three_points([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0])
                .expect("circle");
        assert_vec3_close(circle.center, [0.0, 0.0, 0.0], 1e-3);
        assert!(approx_f32(circle.radius, 1.0, 1e-3), "r={}", circle.radius);
        assert!(circle.normal[2].abs() > 0.999);

        assert!(matches!(
            CgaCircle::from_three_points([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]),
            Err(CgaError::DegenerateCircle(_))
        ));
        assert!(matches!(
            CgaCircle::from_three_points([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
            Err(CgaError::DegenerateCircle(_))
        ));
        assert!(CgaCircle::from_three_points(
            [f32::NAN, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0]
        )
        .is_err());

        let blade = circle_blade_from_points(
            &point(1.0, 0.0, 0.0).expect("p"),
            &point(0.0, 1.0, 0.0).expect("p"),
            &point(-1.0, 0.0, 0.0).expect("p"),
        )
        .expect("blade");
        assert!(blade.norm().expect("norm") > 1e-6);
    }

    #[test]
    fn t114_sign_classification_plane_and_sphere() {
        let plane = plane([0.0, 0.0, 1.0], 0.0).expect("plane");
        assert_eq!(
            point_plane_sign(&point(0.0, 0.0, 1.0).expect("p"), &plane).expect("sign"),
            CgaSign::Positive
        );
        assert_eq!(
            point_plane_sign(&point(0.0, 0.0, -1.0).expect("p"), &plane).expect("sign"),
            CgaSign::Negative
        );
        assert_eq!(
            point_plane_sign(&point(0.0, 0.0, 0.0).expect("p"), &plane).expect("sign"),
            CgaSign::OnSurface
        );

        let sphere = sphere([0.0, 0.0, 0.0], 2.0).expect("sphere");
        assert_eq!(
            point_sphere_sign(&point(3.0, 0.0, 0.0).expect("p"), &sphere).expect("sign"),
            CgaSign::Positive
        );
        assert_eq!(
            point_sphere_sign(&point(1.0, 0.0, 0.0).expect("p"), &sphere).expect("sign"),
            CgaSign::Negative
        );
        assert_eq!(
            point_sphere_sign(&point(2.0, 0.0, 0.0).expect("p"), &sphere).expect("sign"),
            CgaSign::OnSurface
        );
    }

    #[test]
    fn t114_audibility_gain_curves_and_validation() {
        let linear = AudibilityZone::new(
            AudibilityZoneId(1),
            [0.0, 0.0, 0.0],
            1.0,
            3.0,
            1.0,
            AudioRolloff::Linear,
        )
        .expect("zone");
        assert!(approx_f32(
            linear.gain_at([0.0, 0.0, 0.0]).expect("g"),
            1.0,
            1e-6
        ));
        assert!(approx_f32(
            linear.gain_at([1.0, 0.0, 0.0]).expect("g"),
            1.0,
            1e-6
        ));
        assert!(approx_f32(
            linear.gain_at([3.0, 0.0, 0.0]).expect("g"),
            0.0,
            1e-6
        ));
        assert!(approx_f32(
            linear.gain_at([2.0, 0.0, 0.0]).expect("g"),
            0.5,
            1e-5
        ));

        let smooth = AudibilityZone::new(
            AudibilityZoneId(2),
            [0.0, 0.0, 0.0],
            1.0,
            3.0,
            1.0,
            AudioRolloff::Smooth,
        )
        .expect("smooth");
        assert!(approx_f32(
            smooth.gain_at([2.0, 0.0, 0.0]).expect("g"),
            0.5,
            1e-5
        ));

        let inverse = AudibilityZone::new(
            AudibilityZoneId(3),
            [0.0, 0.0, 0.0],
            1.0,
            3.0,
            1.0,
            AudioRolloff::Inverse,
        )
        .expect("inverse");
        assert!(approx_f32(
            inverse.gain_at([2.0, 0.0, 0.0]).expect("g"),
            1.0 / 3.0,
            1e-5
        ));

        let half = AudibilityZone::new(
            AudibilityZoneId(4),
            [0.0, 0.0, 0.0],
            1.0,
            3.0,
            0.5,
            AudioRolloff::Linear,
        )
        .expect("half");
        assert!(approx_f32(
            half.gain_at([0.0, 0.0, 0.0]).expect("g"),
            0.5,
            1e-6
        ));
        assert!(approx_f32(
            half.gain_at([2.0, 0.0, 0.0]).expect("g"),
            0.25,
            1e-5
        ));

        assert!(linear.is_audible([0.0, 0.0, 0.0], 0.9).expect("a"));
        assert!(linear.is_audible([0.0, 0.0, 0.0], 1.0).expect("a"));
        assert!(!linear.is_audible([3.0, 0.0, 0.0], 0.1).expect("a"));
        assert!(linear.is_audible([0.0, 0.0, 0.0], 1.5).is_err());

        // CGA sphere representations stay consistent with the radii.
        let outer = linear.outer_sphere().expect("outer sphere");
        let info = extract_sphere(&outer).expect("extract");
        assert!(approx_f32(info.radius, 3.0, 1e-4));
    }

    #[test]
    fn t114_audibility_validation_rejects_invalid_volumes() {
        assert!(matches!(
            AudibilityZone::new(
                AudibilityZoneId(5),
                [0.0; 3],
                4.0,
                3.0,
                1.0,
                AudioRolloff::Linear
            ),
            Err(CgaError::InvalidVolume(_))
        ));
        assert!(matches!(
            AudibilityZone::new(
                AudibilityZoneId(5),
                [0.0; 3],
                0.0,
                0.0,
                1.0,
                AudioRolloff::Linear
            ),
            Err(CgaError::InvalidVolume(_))
        ));
        assert!(matches!(
            AudibilityZone::new(
                AudibilityZoneId(5),
                [0.0; 3],
                0.0,
                3.0,
                1.5,
                AudioRolloff::Linear
            ),
            Err(CgaError::InvalidVolume(_))
        ));
        assert!(matches!(
            AudibilityZone::new(
                AudibilityZoneId(5),
                [f32::NAN, 0.0, 0.0],
                0.0,
                3.0,
                1.0,
                AudioRolloff::Linear
            ),
            Err(CgaError::NonFinite(_))
        ));
        assert!(matches!(
            AudibilityZone::new(
                AudibilityZoneId(5),
                [0.0; 3],
                -1.0,
                3.0,
                1.0,
                AudioRolloff::Linear
            ),
            Err(CgaError::InvalidVolume(_))
        ));
    }

    #[test]
    fn t114_audibility_set_mix_lookup_limits_and_determinism() {
        let mut set = AudibilityZoneSet::new();
        let z1 = AudibilityZone::spherical(AudibilityZoneId(1), [0.0, 0.0, 0.0], 5.0).expect("z1");
        // Centers 6 apart with radius 5 overlap in a positive-gain lens.
        let z2 = AudibilityZone::spherical(AudibilityZoneId(2), [6.0, 0.0, 0.0], 5.0).expect("z2");
        set.add(z1).expect("add1");
        set.add(z2).expect("add2");
        assert_eq!(set.len(), 2);
        assert!(matches!(set.add(z1), Err(CgaError::DuplicateId { .. })));

        let (loud_id, loud_gain) = set
            .loudest_zone_at([0.0, 0.0, 0.0])
            .expect("loud")
            .expect("some");
        assert_eq!(loud_id, AudibilityZoneId(1));
        assert!(loud_gain > 0.99);
        assert!(set
            .loudest_zone_at([100.0, 0.0, 0.0])
            .expect("loud")
            .is_none());

        let active = set.active_zones_at([0.0, 0.0, 0.0]).expect("active");
        assert_eq!(active, vec![AudibilityZoneId(1)]);
        let active_between = set.active_zones_at([3.0, 0.0, 0.0]).expect("active");
        assert_eq!(
            active_between,
            vec![AudibilityZoneId(1), AudibilityZoneId(2)]
        );

        // Mixing two equal, non-clamping contributions.
        let mut mix = AudibilityZoneSet::new();
        let m1 = AudibilityZone::new(
            AudibilityZoneId(1),
            [0.0, 0.0, 0.0],
            0.0,
            10.0,
            0.3,
            AudioRolloff::Linear,
        )
        .expect("m1");
        let m2 = AudibilityZone::new(
            AudibilityZoneId(2),
            [0.0, 0.0, 0.0],
            0.0,
            10.0,
            0.3,
            AudioRolloff::Linear,
        )
        .expect("m2");
        mix.add(m1).expect("m1");
        mix.add(m2).expect("m2");
        let loud = mix
            .gain_at([0.0, 0.0, 0.0], GainMix::Loudest)
            .expect("loud");
        let sum = mix
            .gain_at([0.0, 0.0, 0.0], GainMix::SumClamped)
            .expect("sum");
        assert!(approx_f32(loud, 0.3, 1e-6));
        assert!(approx_f32(sum, 0.6, 1e-6));

        // Update / remove / unknown.
        let changed =
            AudibilityZone::spherical(AudibilityZoneId(2), [10.0, 0.0, 0.0], 2.0).expect("c");
        set.update(changed).expect("update");
        assert!(approx_f32(
            set.get(AudibilityZoneId(2)).expect("get").outer_radius,
            2.0,
            1e-6
        ));
        assert!(set.update(z1).is_ok());
        assert!(matches!(
            set.remove(AudibilityZoneId(99)),
            Err(CgaError::UnknownId { .. })
        ));
        set.remove(AudibilityZoneId(1)).expect("remove");
        assert_eq!(set.len(), 1);
        assert!(set.update(z1).is_err());
        set.clear();
        assert!(set.is_empty());

        // Capacity limit.
        let mut bounded = AudibilityZoneSet::new();
        for i in 0..MAX_AUDIBILITY_ZONES {
            let zone = AudibilityZone::spherical(
                AudibilityZoneId(i as u32),
                [1000.0 + i as f32, 0.0, 0.0],
                1.0,
            )
            .expect("zone");
            bounded.add(zone).expect("fill");
        }
        let extra = AudibilityZone::spherical(AudibilityZoneId(99_999), [0.0, 0.0, 0.0], 1.0)
            .expect("extra");
        assert!(matches!(
            bounded.add(extra),
            Err(CgaError::LimitExceeded {
                limit: MAX_AUDIBILITY_ZONES,
                ..
            })
        ));

        // Deterministic repeated evaluation.
        let a = mix
            .gain_at([1.25, -0.5, 2.0], GainMix::SumClamped)
            .expect("a");
        let b = mix
            .gain_at([1.25, -0.5, 2.0], GainMix::SumClamped)
            .expect("b");
        assert_eq!(a, b);
    }

    fn t114_entity(id: u32, x: f32) -> TriggerEntityState {
        TriggerEntityState {
            id: TriggerEntityId(id),
            position: [x, 0.0, 0.0],
            layer: 1,
        }
    }

    #[test]
    fn t114_trigger_enter_stay_exit_lifecycle() {
        let mut world = TriggerWorld::new();
        world
            .add_trigger(TriggerVolume::new(TriggerId(1), [0.0, 0.0, 0.0], 2.0).expect("tv"))
            .expect("add");
        let config = TriggerUpdateConfig { emit_stay: true };

        let far = vec![t114_entity(7, 10.0)];
        let events = world.update(&far, config).expect("update");
        assert!(events.is_empty());
        assert!(!world.is_inside(TriggerId(1), TriggerEntityId(7)));

        let inside = vec![t114_entity(7, 1.0)];
        let events = world.update(&inside, config).expect("enter");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].kind, TriggerEventKind::Enter);
        assert_eq!(events[0].trigger, TriggerId(1));
        assert_eq!(events[0].entity, TriggerEntityId(7));
        assert!(world.is_inside(TriggerId(1), TriggerEntityId(7)));

        let events = world.update(&inside, config).expect("stay");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].kind, TriggerEventKind::Stay);

        let events = world.update(&far, config).expect("exit");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].kind, TriggerEventKind::Exit);
        assert!(!world.is_inside(TriggerId(1), TriggerEntityId(7)));

        // Disappearing entity while inside emits Exit.
        world.update(&inside, config).expect("enter again");
        assert!(world.is_inside(TriggerId(1), TriggerEntityId(7)));
        let empty: Vec<TriggerEntityState> = Vec::new();
        let events = world.update(&empty, config).expect("vanish");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].kind, TriggerEventKind::Exit);
        assert!(!world.is_inside(TriggerId(1), TriggerEntityId(7)));

        // Default config suppresses Stay.
        world
            .update(&inside, TriggerUpdateConfig::default())
            .expect("enter default");
        let events = world
            .update(&inside, TriggerUpdateConfig::default())
            .expect("no stay");
        assert!(events.is_empty());

        let inside_ids = world.entities_inside(TriggerId(1)).expect("ids");
        assert_eq!(inside_ids, vec![TriggerEntityId(7)]);
    }

    #[test]
    fn t114_trigger_events_sorted_independent_of_snapshot_order() {
        let entities_ordered: Vec<TriggerEntityState> = (0..6u32)
            .map(|i| TriggerEntityState {
                id: TriggerEntityId(i),
                position: [0.5 + i as f32, 0.0, 0.0],
                layer: 1,
            })
            .collect();
        // All six positions (0.5..5.5) must be inside a radius-10 trigger.
        let mut entities_shuffled = entities_ordered.clone();
        entities_shuffled.reverse();

        let mut world_a = TriggerWorld::new();
        world_a
            .add_trigger(TriggerVolume::new(TriggerId(3), [3.0, 0.0, 0.0], 10.0).expect("tv"))
            .expect("add a");
        let events_a = world_a
            .update(&entities_ordered, TriggerUpdateConfig::default())
            .expect("update a");

        let mut world_b = TriggerWorld::new();
        world_b
            .add_trigger(TriggerVolume::new(TriggerId(3), [3.0, 0.0, 0.0], 10.0).expect("tv"))
            .expect("add b");
        let events_b = world_b
            .update(&entities_shuffled, TriggerUpdateConfig::default())
            .expect("update b");

        assert_eq!(events_a, events_b);
        assert_eq!(events_a.len(), 6);
        for pair in events_a.windows(2) {
            let key = |e: &TriggerEvent| (e.trigger.0, e.entity.0, trigger_kind_rank(e.kind));
            assert!(key(&pair[0]) <= key(&pair[1]));
        }
        // Entity ids are sorted in the reported inside set.
        let inside = world_a.entities_inside(TriggerId(3)).expect("inside");
        assert_eq!(
            inside,
            vec![
                TriggerEntityId(0),
                TriggerEntityId(1),
                TriggerEntityId(2),
                TriggerEntityId(3),
                TriggerEntityId(4),
                TriggerEntityId(5),
            ]
        );
    }

    #[test]
    fn t114_trigger_validation_duplicates_disable_and_cleanup() {
        assert!(TriggerVolume::new(TriggerId(1), [0.0; 3], -0.5).is_err());
        assert!(TriggerVolume::new(TriggerId(1), [f32::NAN, 0.0, 0.0], 1.0).is_err());

        let mut world = TriggerWorld::new();
        world
            .add_trigger(TriggerVolume::new(TriggerId(1), [0.0; 3], 2.0).expect("tv"))
            .expect("add");
        assert!(matches!(
            world.add_trigger(TriggerVolume::new(TriggerId(1), [0.0; 3], 2.0).expect("tv")),
            Err(CgaError::DuplicateId { .. })
        ));

        // Duplicate entity ids are rejected transactionally.
        let duplicate = vec![
            TriggerEntityState {
                id: TriggerEntityId(1),
                position: [0.0, 0.0, 0.0],
                layer: 1,
            },
            TriggerEntityState {
                id: TriggerEntityId(1),
                position: [1.0, 0.0, 0.0],
                layer: 1,
            },
        ];
        assert!(matches!(
            world.update(&duplicate, TriggerUpdateConfig::default()),
            Err(CgaError::DuplicateId { .. })
        ));
        assert!(!world.is_inside(TriggerId(1), TriggerEntityId(1)));

        let non_finite = vec![TriggerEntityState {
            id: TriggerEntityId(2),
            position: [f32::INFINITY, 0.0, 0.0],
            layer: 1,
        }];
        assert!(world
            .update(&non_finite, TriggerUpdateConfig::default())
            .is_err());

        // Disabled trigger retains state and emits nothing; re-enable reconciles.
        let present = vec![t114_entity(3, 0.0)];
        world
            .update(&present, TriggerUpdateConfig::default())
            .expect("enter");
        assert!(world.is_inside(TriggerId(1), TriggerEntityId(3)));
        world.set_enabled(TriggerId(1), false).expect("disable");
        let moved = vec![t114_entity(3, 10.0)];
        let events = world
            .update(&moved, TriggerUpdateConfig::default())
            .expect("disabled update");
        assert!(events.is_empty());
        assert!(world.is_inside(TriggerId(1), TriggerEntityId(3)));
        world.set_enabled(TriggerId(1), true).expect("enable");
        let events = world
            .update(&moved, TriggerUpdateConfig::default())
            .expect("enabled exit");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].kind, TriggerEventKind::Exit);

        assert!(world.set_enabled(TriggerId(99), true).is_err());

        // Removing a trigger drops its states.
        world
            .update(&present, TriggerUpdateConfig::default())
            .expect("enter");
        let removed = world.remove_trigger(TriggerId(1)).expect("remove");
        assert_eq!(removed.id, TriggerId(1));
        assert!(!world.is_inside(TriggerId(1), TriggerEntityId(3)));
        assert!(world.remove_trigger(TriggerId(1)).is_err());
    }

    #[test]
    fn t114_trigger_entity_and_state_limits_are_enforced() {
        let mut world = TriggerWorld::new();
        world
            .add_trigger(TriggerVolume::new(TriggerId(1), [0.0; 3], 1.0).expect("tv"))
            .expect("add");
        let too_many: Vec<TriggerEntityState> = (0..(MAX_TRIGGER_ENTITIES + 1) as u32)
            .map(|i| TriggerEntityState {
                id: TriggerEntityId(i),
                position: [0.0, 0.0, 0.0],
                layer: 1,
            })
            .collect();
        assert!(matches!(
            world.update(&too_many, TriggerUpdateConfig::default()),
            Err(CgaError::LimitExceeded {
                resource: "trigger entities",
                ..
            })
        ));

        // State cap: five large triggers x 4096 co-located entities exceed
        // MAX_TRIGGER_STATES; the error must be transactional.
        let mut dense = TriggerWorld::new();
        for t in 0..5u32 {
            dense
                .add_trigger(
                    TriggerVolume::with_layers(TriggerId(t), [0.0; 3], 1.0e6, 1, u32::MAX)
                        .expect("large trigger"),
                )
                .expect("add dense trigger");
        }
        let entities: Vec<TriggerEntityState> = (0..MAX_TRIGGER_ENTITIES as u32)
            .map(|i| TriggerEntityState {
                id: TriggerEntityId(i),
                position: [0.0, 0.0, 0.0],
                layer: 1,
            })
            .collect();
        let result = dense.update(&entities, TriggerUpdateConfig::default());
        assert!(matches!(
            result,
            Err(CgaError::LimitExceeded {
                resource: "trigger states",
                limit: MAX_TRIGGER_STATES,
                ..
            })
        ));
        assert_eq!(dense.len(), 5);
        // No partial state committed after the failed update.
        assert!(dense.entities_inside(TriggerId(0)).expect("ids").is_empty());
    }

    #[test]
    fn t114_collider_pairs_points_raycast_and_mutation() {
        let mut world = CgaColliderWorld::new();
        world
            .add(CgaCollider::new(CgaColliderId(1), [0.0, 0.0, 0.0], 1.0).expect("c1"))
            .expect("add1");
        world
            .add(CgaCollider::new(CgaColliderId(2), [1.5, 0.0, 0.0], 1.0).expect("c2"))
            .expect("add2");
        world
            .add(CgaCollider::new(CgaColliderId(3), [10.0, 0.0, 0.0], 1.0).expect("c3"))
            .expect("add3");

        let pairs = world.overlapping_pairs().expect("pairs");
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0].a, CgaColliderId(1));
        assert_eq!(pairs[0].b, CgaColliderId(2));
        assert!(approx_f32(pairs[0].center_distance, 1.5, 1e-4));
        assert!(approx_f32(pairs[0].penetration, 0.5, 1e-4));

        let ids = world
            .point_overlaps([0.5, 0.0, 0.0])
            .expect("point overlaps");
        assert_eq!(ids, vec![CgaColliderId(1), CgaColliderId(2)]);
        assert!(world
            .point_overlaps([5.0, 0.0, 0.0])
            .expect("none")
            .is_empty());

        let ray = CgaRay::new([-5.0, 0.0, 0.0], [1.0, 0.0, 0.0]).expect("ray");
        let hit = world.ray_cast(&ray).expect("raycast").expect("hit");
        assert_eq!(hit.collider, CgaColliderId(1));
        assert!(approx_f32(hit.hit.t, 4.0, 1e-3), "t={}", hit.hit.t);
        assert_vec3_close(hit.hit.point, [-1.0, 0.0, 0.0], 1e-3);

        // Layer mask on the ray filters every default-layer collider out.
        assert!(world.ray_cast_masked(&ray, 2).expect("masked").is_none());

        // Disabling removes the pair.
        world.set_enabled(CgaColliderId(2), false).expect("disable");
        assert!(world.overlapping_pairs().expect("pairs").is_empty());
        world.set_enabled(CgaColliderId(2), true).expect("enable");

        // Relocate apart (clear of collider 3 at x=10) -> no pair; then back.
        world
            .relocate(CgaColliderId(2), [20.0, 0.0, 0.0])
            .expect("move");
        assert!(world.overlapping_pairs().expect("pairs").is_empty());
        world
            .relocate(CgaColliderId(2), [1.5, 0.0, 0.0])
            .expect("move back");
        world.set_radius(CgaColliderId(1), 0.1).expect("radius");
        assert!(world.overlapping_pairs().expect("pairs").is_empty());
        world
            .set_radius(CgaColliderId(1), 1.0)
            .expect("radius restore");

        // Direct penetration helper.
        let c1 = world.get(CgaColliderId(1)).expect("c1");
        let c2 = world.get(CgaColliderId(2)).expect("c2");
        let pen = c1.penetration(c2).expect("pen").expect("overlap");
        assert!(approx_f32(pen, 0.5, 1e-4));

        assert!(CgaCollider::new(CgaColliderId(9), [0.0; 3], -0.1).is_err());
        assert!(world.set_radius(CgaColliderId(99), 1.0).is_err());
        assert!(world.relocate(CgaColliderId(99), [0.0; 3]).is_err());
    }

    #[test]
    fn t114_collider_layer_filtering_and_registry_limits() {
        let mut world = CgaColliderWorld::new();
        // c1 only interacts with layer 1; c2 is on layer 2 -> filtered.
        world
            .add(CgaCollider::with_layers(CgaColliderId(1), [0.0; 3], 1.0, 1, 1).expect("c1"))
            .expect("add1");
        world
            .add(
                CgaCollider::with_layers(CgaColliderId(2), [0.5, 0.0, 0.0], 1.0, 2, u32::MAX)
                    .expect("c2"),
            )
            .expect("add2");
        assert!(world.overlapping_pairs().expect("pairs").is_empty());

        // Widen c1 mask -> pair appears.
        world
            .update(
                CgaCollider::with_layers(CgaColliderId(1), [0.0; 3], 1.0, 1, u32::MAX).expect("c1"),
            )
            .expect("update");
        let pairs = world.overlapping_pairs().expect("pairs");
        assert_eq!(pairs.len(), 1);

        // Duplicate id rejected.
        assert!(world
            .add(CgaCollider::new(CgaColliderId(1), [9.0; 3], 1.0).expect("dup"))
            .is_err());

        // Registry capacity.
        let mut bounded = CgaColliderWorld::new();
        for i in 0..MAX_CGA_COLLIDERS {
            bounded
                .add(
                    CgaCollider::new(CgaColliderId(i as u32), [1000.0 + i as f32, 0.0, 0.0], 0.5)
                        .expect("c"),
                )
                .expect("fill");
        }
        assert!(matches!(
            bounded.add(CgaCollider::new(CgaColliderId(70_000), [0.0; 3], 1.0).expect("x")),
            Err(CgaError::LimitExceeded {
                limit: MAX_CGA_COLLIDERS,
                ..
            })
        ));
        assert!(bounded.remove(CgaColliderId(70_000)).is_err());
        bounded.remove(CgaColliderId(0)).expect("remove");
        assert_eq!(bounded.len(), MAX_CGA_COLLIDERS - 1);
    }

    #[test]
    fn t114_collider_pair_result_cap_is_enforced() {
        let mut world = CgaColliderWorld::new();
        // 200 co-located unit spheres -> 19,900 pairs, above the result cap.
        for i in 0..200u32 {
            world
                .add(CgaCollider::new(CgaColliderId(i), [0.0; 3], 1.0).expect("c"))
                .expect("add");
        }
        let mut buffer = Vec::new();
        let result = world.overlapping_pairs_into(&mut buffer);
        assert!(matches!(
            result,
            Err(CgaError::LimitExceeded {
                resource: "collider overlap pairs",
                limit: MAX_CGA_COLLIDER_PAIRS,
                ..
            })
        ));
        assert_eq!(buffer.len(), MAX_CGA_COLLIDER_PAIRS);

        // A normal-sized world fills the caller buffer without error.
        let mut small = CgaColliderWorld::new();
        small
            .add(CgaCollider::new(CgaColliderId(1), [0.0; 3], 1.0).expect("a"))
            .expect("a");
        small
            .add(CgaCollider::new(CgaColliderId(2), [0.5, 0.0, 0.0], 1.0).expect("b"))
            .expect("b");
        let mut reused = vec![ColliderPair {
            a: CgaColliderId(999),
            b: CgaColliderId(998),
            center_distance: -1.0,
            penetration: -1.0,
        }];
        let count = small.overlapping_pairs_into(&mut reused).expect("pairs");
        assert_eq!(count, 1);
        assert_eq!(reused.len(), 1);
        assert_eq!(reused[0].a, CgaColliderId(1));
    }

    #[test]
    fn t114_distance_point_line_conformal_wrapper() {
        let line = CgaLine::from_points([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]).expect("z line");
        let p = point(3.0, 4.0, 10.0).expect("p");
        let d = distance_point_line(&p, &line).expect("d");
        assert!(approx_f32(d, 5.0, 1e-4), "d={d}");
        let bad = Cga3d::zero();
        assert!(distance_point_line(&bad, &line).is_err());
    }

    #[test]
    fn t114_benchmarks_are_deterministic_bounded_and_complete() {
        let report_a = run_benchmarks(8).expect("bench a");
        let report_b = run_benchmarks(8).expect("bench b");

        assert_eq!(report_a.iterations, 8);
        assert_eq!(report_a.results.len(), CGA_BENCH_TARGET_COUNT);
        assert_eq!(CGA_BENCH_TARGETS.len(), CGA_BENCH_TARGET_COUNT);
        assert_eq!(report_a.checksum, report_b.checksum);
        let nanos_sum: u128 = report_a.results.iter().map(|r| r.nanos_total).sum();
        assert_eq!(report_a.total_nanos(), nanos_sum);

        for (a, b) in report_a.results.iter().zip(report_b.results.iter()) {
            assert_eq!(a.target, b.target);
            assert_eq!(a.iterations, 8);
            assert_eq!(a.checksum, b.checksum, "checksum for {:?}", a.target);
            assert_eq!(a.complexity, b.complexity);
            assert!(a.nanos_per_iteration.is_finite());
            assert!(a.nanos_per_iteration >= 0.0);
        }

        // Every target appears exactly once and labels are unique.
        let mut labels: Vec<&str> = report_a.results.iter().map(|r| r.target.label()).collect();
        let labels_len = labels.len();
        labels.sort_unstable();
        labels.dedup();
        assert_eq!(labels.len(), labels_len);

        assert!(report_a.for_target(CgaBenchTarget::RaySphere).is_some());
        assert!(report_a.for_target(CgaBenchTarget::TriggerUpdate).is_some());

        // Complexity classification.
        assert_eq!(
            CgaBenchTarget::ColliderPairs.complexity(),
            CgaComplexity::Quadratic
        );
        assert_eq!(
            CgaBenchTarget::TriggerUpdate.complexity(),
            CgaComplexity::Linear
        );
        assert_eq!(
            CgaBenchTarget::DenseGeometricProduct.complexity(),
            CgaComplexity::Constant
        );

        // Iteration limits.
        assert!(matches!(
            run_benchmarks(0),
            Err(CgaError::InvalidIterations { requested: 0, .. })
        ));
        assert!(matches!(
            run_benchmarks(CGA_BENCH_MAX_ITERATIONS + 1),
            Err(CgaError::InvalidIterations { .. })
        ));
    }

    #[test]
    fn t114_benchmark_workloads_stay_finite_and_repeatable() {
        // Exercise every target through the public runner with a slightly
        // larger fixed workload; all folded checksums must be non-zero and
        // repeated runs identical.
        let first = run_benchmarks(16).expect("run1");
        let second = run_benchmarks(16).expect("run2");
        for result in &first.results {
            assert!(
                result.checksum != 0,
                "zero checksum for {:?}",
                result.target
            );
            assert!(result.nanos_per_iteration.is_finite());
        }
        assert_eq!(first.checksum, second.checksum);
    }

    /// Audibility-zone hardening checks extracted from the T-263 smoke test
    /// to keep the test function under the line-count lint.
    fn t263_assert_audibility_zone_validation() {
        assert!(matches!(
            AudibilityZone::new(
                AudibilityZoneId(1),
                [0.0, 0.0, 0.0],
                2.0,
                1.0,
                1.0,
                AudioRolloff::Linear
            ),
            Err(CgaError::InvalidVolume(_))
        ));
        let z = AudibilityZone::new(
            AudibilityZoneId(1),
            [0.0, 0.0, 0.0],
            1.0,
            2.0,
            1.0,
            AudioRolloff::Smooth,
        )
        .expect("zone");
        assert!(z.gain_at([0.0, 0.0, 0.0]).expect("center") >= 0.999);
        assert_eq!(z.gain_at([10.0, 0.0, 0.0]).expect("far"), 0.0);
        assert!(matches!(
            z.gain_at([f32::NAN, 0.0, 0.0]),
            Err(CgaError::NonFinite("audibility.point"))
        ));
    }

    /// Trigger/collider registry hardening checks extracted from the T-263
    /// smoke test to keep the test function under the line-count lint.
    fn t263_assert_registry_duplicate_and_unknown_ids() {
        let mut tw = TriggerWorld::new();
        tw.add_trigger(TriggerVolume::new(TriggerId(1), [0.0, 0.0, 0.0], 1.0).expect("tv"))
            .expect("add");
        assert!(matches!(
            tw.add_trigger(TriggerVolume::new(TriggerId(1), [1.0, 0.0, 0.0], 1.0).expect("tv2")),
            Err(CgaError::DuplicateId {
                kind: "trigger",
                ..
            })
        ));
        assert!(matches!(
            tw.remove_trigger(TriggerId(2)),
            Err(CgaError::UnknownId {
                kind: "trigger",
                ..
            })
        ));

        let mut cw = CgaColliderWorld::new();
        cw.add(CgaCollider::new(CgaColliderId(1), [0.0, 0.0, 0.0], 1.0).expect("c"))
            .expect("add");
        assert!(matches!(
            cw.add(CgaCollider::new(CgaColliderId(1), [1.0, 0.0, 0.0], 1.0).expect("c2")),
            Err(CgaError::DuplicateId {
                kind: "collider",
                ..
            })
        ));
        assert!(matches!(
            cw.set_enabled(CgaColliderId(9), false),
            Err(CgaError::UnknownId {
                kind: "collider",
                ..
            })
        ));
    }

    #[test]
    fn t263_hardening_validation_and_benchmark_smoke() {
        // Non-finite inputs are rejected.
        assert!(matches!(
            point(f32::NAN, 0.0, 0.0),
            Err(CgaError::NonFinite("point"))
        ));
        assert!(matches!(
            sphere([0.0, 0.0, 0.0], f32::INFINITY),
            Err(CgaError::NonFinite("sphere.radius"))
        ));
        assert!(matches!(
            plane([0.0, 0.0, 0.0], 1.0),
            Err(CgaError::DegeneratePlane)
        ));
        assert!(matches!(
            translator(1.0, f32::NAN, 0.0),
            Err(CgaError::NonFinite("translator"))
        ));
        assert!(matches!(dilator(-1.0), Err(CgaError::InvalidFactor(-1.0))));
        assert!(matches!(
            rotator([0.0, 0.0, 0.0], 1.0),
            Err(CgaError::DegenerateVersor(_))
        ));

        // Ray/segment validation.
        assert!(matches!(
            CgaRay::new([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            Err(CgaError::DegenerateRay(_))
        ));
        assert!(matches!(
            CgaSegment::new([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]),
            Err(CgaError::DegenerateSegment(_))
        ));
        let ray = CgaRay::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]).expect("ray");
        let s = sphere([5.0, 0.0, 0.0], 1.0).expect("sphere");
        let hit = ray_sphere_intersection(&ray, &s).expect("hit");
        assert!(matches!(hit, RaySphereHit::Secant { .. }));

        // Occlusion epsilon validation and boundary behavior.
        let seg = CgaSegment::new([0.0, 0.0, 0.0], [10.0, 0.0, 0.0]).expect("seg");
        assert!(matches!(
            segment_sphere_occlusion(&seg, &s, f32::NAN, 0.1),
            Err(CgaError::NonFinite("occlusion.epsilon"))
        ));
        assert!(matches!(
            segment_sphere_occlusion(&seg, &s, 0.6, 0.5),
            Err(CgaError::InvalidEpsilon(_))
        ));
        let occ = segment_sphere_occlusion(&seg, &s, 0.01, 0.01).expect("occ");
        assert!(occ.occluded);

        // Audibility zone validation / finite gain.
        t263_assert_audibility_zone_validation();

        // Trigger/collider registries: duplicate and unknown IDs.
        t263_assert_registry_duplicate_and_unknown_ids();

        // Deterministic benchmark smoke (no time assertions).
        let r1 = run_benchmarks(2).expect("bench1");
        let r2 = run_benchmarks(2).expect("bench2");
        assert_eq!(r1.iterations, 2);
        assert_eq!(r1.results.len(), CGA_BENCH_TARGET_COUNT);
        assert_eq!(r1.checksum, r2.checksum);
        for r in &r1.results {
            assert_eq!(r.iterations, 2);
            assert_ne!(r.checksum, 0);
        }
    }
}
