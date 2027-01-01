//! CPU proof-of-concept geometric lighting: the cross-domain GA operator
//! "light Г— geometry/material".
//!
//! The module implements a deterministic CPU reference for shading a mesh
//! triangle with point and directional lights on top of [`Pga3d`]. Geometry,
//! directions, normals, planes, intersections, and angular factors are
//! expressed with GA objects and operations (point trivectors, ideal points,
//! grade-1 vectors, wedge products, Hodge dual, geometric product) rather than
//! a parallel vector-math subsystem.
//!
//! # Conventions and formulas
//!
//! - **Units**: world lengths are arbitrary but consistent units (point-light
//!   attenuation uses the world distance directly); colours, `albedo`,
//!   `emissive`, `specular`, and `ambient` are linear RGB `f32` values in
//!   `0..=1`; `shininess` is in `1..=1024`; light `intensity` is in
//!   `0..=1e6`. No gamma conversion is performed.
//! - **Triangle normal and plane**: for counter-clockwise vertices `A, B, C`
//!   with spatial GA edges `u = B - A`, `v = C - A`, the right-handed normal
//!   is the GA dual `n = -(e123 * (u в€§ v))`, normalised by
//!   [`Pga3d::normalize`]. The unit plane is
//!   `P = n_x*e1 + n_y*e2 + n_z*e3 + d*e0` with `d = -nВ·A` and equation
//!   `nВ·x + d = 0`. Degenerate triangles (`|u в€§ v| <= GA epsilon`) are
//!   rejected with [`LightError::InvalidGeometry`].
//! - **Face normals only**: shading uses the triangle face normal; per-vertex
//!   mesh normals are intentionally not interpolated in this CPU
//!   proof-of-concept.
//! - **Two-sided orientation**: the surface is double-sided. The caller
//!   passes `view_dir` as the GA direction from the surface toward the
//!   observer. If `nВ·V < 0`, the shading normal is flipped (`n' = -n`) so it
//!   always faces the observer. When `nВ·V == 0` the original normal is kept.
//!   The plane `P` stored for geometry checks keeps its winding orientation;
//!   shadow rays are biased along the oriented shading normal.
//! - **Direction to the light**: `L` is a unit spatial GA vector from the
//!   surface point toward the light. For a point light, subtracting the two
//!   canonical point trivectors yields an ideal point (`w = 0`) whose
//!   spatial components are the displacement to the light; its Euclidean
//!   norm is the distance `d`, and its normalised spatial vector is `L`. For
//!   a directional light the stored unit vector `D` is the travel direction
//!   of light (from the light toward the scene), so `L = -D`. A point light
//!   coincident with the surface (`d <= GA epsilon`) has no defined
//!   direction and contributes zero (`n_dot_l = 0`, `attenuation = 0`).
//! - **Cosine and Lambert diffuse**: for unit spatial grade-1 vectors the
//!   scalar part of the geometric product `scalar(a * b)` is their dot
//!   product, so `cos = scalar(n * L)` via [`Pga3d::geometric_product`].
//!   `n_dot_l = clamp(cos, 0, 1)`; back-facing light gives `0` diffuse.
//!   `diffuse = albedo * color * intensity * n_dot_l * attenuation`.
//! - **Distance attenuation**: point lights use the deterministic soft
//!   inverse-square law `attenuation(d) = 1 / (1 + d^2)` in `[0, 1]`
//!   (`d = 0` gives `1`, `d = 1` gives `0.5`, `d = 2` gives `0.2`; the value
//!   may underflow to `0` for extremely large finite distances).
//!   Directional lights have `attenuation = 1`.
//! - **Specular (Blinn-Phong via GA)**: `H = normalize(L + V)` where `L + V`
//!   is the GA sum of the unit spatial vectors and normalisation uses GA
//!   [`Pga3d::normalize`]. If `L + V` is degenerate (for example `L = -V`)
//!   specular is zero. `cos_h = clamp(scalar(n * H), 0, 1)` (GA geometric
//!   product), and
//!   `specular = specular_coeff * color * intensity * attenuation *
//!   cos_h^shininess`, gated to zero when `n_dot_l <= 0` or
//!   `specular_coeff == 0`. `H || n` maximises specular (`cos_h = 1`);
//!   symmetric incidence/reflection directions around `n` also give
//!   `H = n` (mirror-angle check), and larger `shininess` sharpens the lobe.
//!   This is classic non-energy-conserving Blinn-Phong: `specular` is an
//!   independent coefficient in `0..=1`, not derived from `albedo`.
//! - **Ambient and emissive**: `ambient_term = ambient * albedo`,
//!   `emissive_term = material.emissive`. With no lights the sample still
//!   contains `ambient_term + emissive_term`.
//! - **Occlusion/shadows**: when `shadows` is enabled and an occluder mesh is
//!   present, the segment from the surface point (translated by
//!   `shadow_bias` along the oriented shading normal) to the point light, or
//!   to the endpoint `origin + L * max_shadow_distance` for a directional
//!   light, is tested against every occluder triangle in mesh order. Each
//!   triangle is double-sided: the segment is intersected with its GA plane,
//!   intersection parameters within `(hit_epsilon, 1 - hit_epsilon)` exclude
//!   both endpoints (this also prevents self-shadowing), and the hit point
//!   is tested for containment with GA wedge-product barycentric weights.
//!   A blocked light contributes zero diffuse/specular and sets
//!   `shadowed = true`; its contribution keeps the geometric `n_dot_l` and
//!   `attenuation`.
//! - **Analytic sphere occluders**: a scene may additionally hold up to
//!   [`MAX_OCCLUDER_SPHERES`] analytic spheres in world space
//!   ([`SphereOccluder`], `radius > 0`). The same shadow segment is tested
//!   against every sphere in insertion order with the closed-form CGA
//!   segment/sphere query ([`cga::segment_sphere_occlusion`]); only hits
//!   strictly inside `(SHADOW_SEGMENT_EPSILON, 1 - SHADOW_SEGMENT_EPSILON)`
//!   block the light, so receiver contact and a target resting on a sphere do
//!   not self-shadow. Sphere occluders are evaluated before occluder
//!   triangles; both families are independent and combine freely. A shadow
//!   segment shorter than the CGA degeneracy threshold cannot be blocked, and
//!   `shadows = false` disables both families. Point lights are bounded by the
//!   light distance itself; `max_shadow_distance` bounds directional shadow
//!   rays only.
//! - **Result**: `total = ambient * albedo + emissive + ОЈ diffuse_i +
//!   ОЈ specular_i`. Values are **not clamped**: HDR results above `1` are
//!   allowed (for example from several lights or `intensity > 1`) and are
//!   documented; every intermediate is range-checked and a non-finite or
//!   out-of-`f32` result returns [`LightError::NumericOverflow`]. The sample
//!   `n_dot_l` is the maximum unshadowed per-light `n_dot_l` (`0` when all
//!   lights are back-facing or shadowed); sample `shadowed` is true if any
//!   light contribution was blocked.
//! - **Determinism and limits**: contributions are emitted in source list
//!   order with deterministic `light_index`, occluder triangles are scanned
//!   in mesh index order, and no time, threading, randomness, or I/O is used.
//!   Limits are [`MAX_LIGHTS`] = 64 lights, [`MAX_OCCLUDER_TRIANGLES`] = 16384
//!   occluder triangles, and [`MAX_OCCLUDER_SPHERES`] = 2048 analytic sphere
//!   occluders. This CPU proof-of-concept allocates the per-sample
//!   contribution vector; it is not a real-time audio callback path.
//! - **Errors**: non-finite inputs return [`LightError::NonFinite`];
//!   material ranges return [`LightError::InvalidMaterial`]; light ranges,
//!   wrong GA representations, and zero directions return
//!   [`LightError::InvalidLight`]; malformed/degenerate meshes and
//!   off-surface points return [`LightError::InvalidGeometry`]; bad scene
//!   options/ambient return [`LightError::InvalidOptions`]; zero/bad view
//!   directions return [`LightError::InvalidView`]; bad barycentric weights
//!   return [`LightError::InvalidBarycentric`]; limits return
//!   [`LightError::TooManyLights`] / [`LightError::TooManyTriangles`].

use std::fmt;

use crate::assets::MeshAsset;
use crate::cga::{self, CgaError, CgaSegment};
use crate::ga::{GaError, Motor, Pga3d, EPSILON as GA_EPSILON};

/// Maximum number of light sources in a [`LightingScene`].
pub const MAX_LIGHTS: usize = 64;
/// Maximum number of occluder triangles accepted by [`LightingScene::new`].
pub const MAX_OCCLUDER_TRIANGLES: usize = 16384;
/// Maximum number of analytic sphere occluders accepted by a [`LightingScene`].
pub const MAX_OCCLUDER_SPHERES: usize = 2048;
/// Maximum accepted light intensity.
pub const MAX_LIGHT_INTENSITY: f32 = 1_000_000.0;
/// Minimum accepted [`SurfaceMaterial::shininess`].
pub const MIN_SHININESS: f32 = 1.0;
/// Maximum accepted [`SurfaceMaterial::shininess`].
pub const MAX_SHININESS: f32 = 4096.0;
/// Default shadow-ray bias along the oriented normal, in world units.
pub const DEFAULT_SHADOW_BIAS: f32 = 1e-4;
/// Default maximum directional shadow-ray distance, in world units.
pub const DEFAULT_MAX_SHADOW_DISTANCE: f32 = 10_000.0;
/// Maximum accepted [`LightingOptions::max_shadow_distance`].
pub const MAX_SHADOW_DISTANCE_LIMIT: f32 = 1_000_000.0;
/// Maximum accepted [`LightingOptions::shadow_bias`].
pub const MAX_SHADOW_BIAS: f32 = 1.0;

const HIT_EPSILON: f64 = 1e-5;
const PLANE_DENOM_EPSILON: f64 = 1e-9;
const BARYCENTRIC_EPSILON: f32 = 1e-5;
const PLANE_DISTANCE_EPSILON: f32 = 1e-3;
/// Parameter band at both ends of a shadow segment that is ignored by the
/// analytic sphere occluder query (receiver bias and target contact).
const SHADOW_SEGMENT_EPSILON: f32 = 1e-5;

/// Typed errors returned by geometric lighting construction and shading.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LightError {
    /// An input coordinate, colour, intensity, option, or value is `NaN` or
    /// infinite.
    NonFinite,
    /// An intermediate scalar exceeded finite `f32` range.
    NumericOverflow,
    /// A [`SurfaceMaterial`] field is outside its documented range.
    InvalidMaterial,
    /// A [`LightSource`] field or GA representation is invalid.
    InvalidLight,
    /// A mesh, triangle, surface point, plane, or index is malformed or
    /// degenerate.
    InvalidGeometry,
    /// [`LightingOptions`] or scene ambient colour is out of range.
    InvalidOptions,
    /// The view direction is zero, degenerate, or not a direction.
    InvalidView,
    /// Barycentric weights are invalid or do not sum to one.
    InvalidBarycentric,
    /// A surface triangle index is outside the mesh.
    InvalidTriangleIndex {
        /// Invalid triangle index.
        index: usize,
        /// Number of triangles in the mesh.
        count: usize,
    },
    /// The scene has more lights than [`MAX_LIGHTS`].
    TooManyLights {
        /// Requested light count.
        count: usize,
        /// Maximum supported light count.
        max: usize,
    },
    /// The occluder mesh has more triangles than [`MAX_OCCLUDER_TRIANGLES`].
    TooManyTriangles {
        /// Requested triangle count.
        count: usize,
        /// Maximum supported triangle count.
        max: usize,
    },
    /// A [`SphereOccluder`] is invalid (non-finite or non-positive radius).
    InvalidSphere(&'static str),
    /// The scene has more sphere occluders than [`MAX_OCCLUDER_SPHERES`].
    TooManySpheres {
        /// Requested sphere occluder count.
        count: usize,
        /// Maximum supported sphere occluder count.
        max: usize,
    },
    /// Result storage could not be reserved.
    AllocationFailed,
    /// An underlying GA operation failed.
    Ga(GaError),
}

impl fmt::Display for LightError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite => f.write_str("lighting input contains NaN or infinity"),
            Self::NumericOverflow => f.write_str("lighting computation overflowed f32 range"),
            Self::InvalidMaterial => f.write_str("surface material values are out of range"),
            Self::InvalidLight => f.write_str("light source value or GA representation is invalid"),
            Self::InvalidGeometry => f.write_str("lighting mesh or triangle geometry is invalid"),
            Self::InvalidOptions => {
                f.write_str("lighting options or ambient colour are out of range")
            }
            Self::InvalidView => f.write_str("view direction is zero or invalid"),
            Self::InvalidBarycentric => f.write_str("barycentric coordinates are invalid"),
            Self::InvalidTriangleIndex { index, count } => {
                write!(
                    f,
                    "triangle index {index} is out of range for {count} triangles"
                )
            }
            Self::TooManyLights { count, max } => {
                write!(f, "scene has {count} lights, lighting limit is {max}")
            }
            Self::InvalidSphere(context) => write!(f, "sphere occluder is invalid: {context}"),
            Self::TooManySpheres { count, max } => {
                write!(
                    f,
                    "scene has {count} sphere occluders, at most {max} are supported"
                )
            }
            Self::TooManyTriangles { count, max } => {
                write!(f, "occluder has {count} triangles, lighting limit is {max}")
            }
            Self::AllocationFailed => f.write_str("lighting result allocation failed"),
            Self::Ga(error) => write!(f, "lighting geometric algebra error: {error}"),
        }
    }
}

impl std::error::Error for LightError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Ga(error) => Some(error),
            _ => None,
        }
    }
}

impl From<GaError> for LightError {
    fn from(error: GaError) -> Self {
        map_ga_error(error)
    }
}

fn map_ga_error(error: GaError) -> LightError {
    match error {
        GaError::NonFinite => LightError::NumericOverflow,
        GaError::DegenerateNorm | GaError::DegeneratePoint | GaError::InvalidEpsilon => {
            LightError::InvalidGeometry
        }
        other => LightError::Ga(other),
    }
}

fn map_cga_error(error: CgaError) -> LightError {
    match error {
        CgaError::NonFinite(_) => LightError::NonFinite,
        CgaError::NumericOverflow => LightError::NumericOverflow,
        CgaError::InvalidRadius(_) | CgaError::DegenerateSphere(_) => {
            LightError::InvalidSphere("sphere rejected by the CGA layer")
        }
        _ => LightError::InvalidGeometry,
    }
}

fn checked_f32(value: f64) -> Result<f32, LightError> {
    if !value.is_finite() || value.abs() > f64::from(f32::MAX) {
        return Err(LightError::NumericOverflow);
    }
    Ok(value as f32)
}

fn ensure_finite(value: f32) -> Result<f32, LightError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(LightError::NonFinite)
    }
}

fn ensure_finite3(values: [f32; 3]) -> Result<[f32; 3], LightError> {
    for value in values {
        ensure_finite(value)?;
    }
    Ok(values)
}

fn ensure_finite_ga(value: &Pga3d) -> Result<(), LightError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(LightError::NonFinite)
    }
}

/// Point-light distance attenuation `1 / (1 + d^2)`.
///
/// `distance` must be finite and `>= 0`; the result lies in `[0, 1]` and may
/// underflow to `0` for extremely large finite distances. Non-finite input
/// returns [`LightError::NonFinite`], negative input returns
/// [`LightError::InvalidOptions`].
pub fn point_attenuation(distance: f32) -> Result<f32, LightError> {
    ensure_finite(distance)?;
    if distance < 0.0 {
        return Err(LightError::InvalidOptions);
    }
    let d = f64::from(distance);
    checked_f32(1.0 / (1.0 + d * d))
}

/// Two-sided surface material in linear RGB with Blinn-Phong specular.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceMaterial {
    /// Diffuse albedo in linear RGB, each component in `0..=1`.
    pub albedo: [f32; 3],
    /// Blinn-Phong specular coefficient in `0..=1`.
    pub specular: f32,
    /// Blinn-Phong shininess in `1..=1024`.
    pub shininess: f32,
    /// Emissive term in linear RGB, each component in `0..=1`.
    pub emissive: [f32; 3],
}

impl Default for SurfaceMaterial {
    fn default() -> Self {
        Self {
            albedo: [0.8, 0.8, 0.8],
            specular: 0.2,
            shininess: 32.0,
            emissive: [0.0, 0.0, 0.0],
        }
    }
}

impl SurfaceMaterial {
    /// Construct and validate a surface material.
    ///
    /// Non-finite values return [`LightError::NonFinite`]; out-of-range
    /// values return [`LightError::InvalidMaterial`].
    pub fn new(
        albedo: [f32; 3],
        specular: f32,
        shininess: f32,
        emissive: [f32; 3],
    ) -> Result<Self, LightError> {
        let material = Self {
            albedo,
            specular,
            shininess,
            emissive,
        };
        material.validate()?;
        Ok(material)
    }

    /// Validate finiteness and documented ranges of every field.
    pub fn validate(&self) -> Result<(), LightError> {
        ensure_finite3(self.albedo)?;
        ensure_finite(self.specular)?;
        ensure_finite(self.shininess)?;
        ensure_finite3(self.emissive)?;
        for value in self.albedo {
            if !(0.0..=1.0).contains(&value) {
                return Err(LightError::InvalidMaterial);
            }
        }
        for value in self.emissive {
            if !(0.0..=1.0).contains(&value) {
                return Err(LightError::InvalidMaterial);
            }
        }
        if !(0.0..=1.0).contains(&self.specular) {
            return Err(LightError::InvalidMaterial);
        }
        if !(MIN_SHININESS..=MAX_SHININESS).contains(&self.shininess) {
            return Err(LightError::InvalidMaterial);
        }
        Ok(())
    }
}

/// Validated light source represented as GA geometry.
///
/// `Point.position` is a canonical GA point trivector (`w = 1`), and
/// `Directional.direction` is the unit spatial grade-1 GA travel direction of
/// light (from the light toward the scene). Constructors accept a canonical
/// point (or homogeneous point, canonicalised) and either an ideal-point or
/// spatial grade-1 direction, normalising them internally.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LightSource {
    /// Point light at a canonical GA point.
    Point {
        /// Point light position as canonical PGA3D point trivector.
        position: Pga3d,
        /// Linear RGB light colour in `0..=1`.
        color: [f32; 3],
        /// Light intensity in `0..=1e6`.
        intensity: f32,
    },
    /// Directional light: unit spatial GA travel direction (light -> scene).
    Directional {
        /// Unit spatial GA travel direction from light toward scene.
        direction: Pga3d,
        /// Linear RGB light colour in `0..=1`.
        color: [f32; 3],
        /// Light intensity in `0..=1e6`.
        intensity: f32,
    },
}

impl LightSource {
    /// Construct a validated point light from a GA point.
    ///
    /// The position must be a finite point trivector with non-zero
    /// homogeneous weight and is canonicalised to `w = 1`. Colour components
    /// must be in `0..=1`; intensity must be in `0..=1e6`.
    pub fn point(position: Pga3d, color: [f32; 3], intensity: f32) -> Result<Self, LightError> {
        validate_light_color(color)?;
        validate_light_intensity(intensity)?;
        let canonical = canonical_point(&position, LightError::InvalidLight)?;
        Ok(Self::Point {
            position: canonical,
            color,
            intensity,
        })
    }

    /// Construct a validated point light from affine `[x, y, z]` coordinates.
    pub fn point_at(
        position: [f32; 3],
        color: [f32; 3],
        intensity: f32,
    ) -> Result<Self, LightError> {
        let position = ensure_finite3(position)?;
        let point =
            Pga3d::point(position[0], position[1], position[2]).map_err(|error| match error {
                GaError::NonFinite => LightError::NonFinite,
                other => map_ga_error(other),
            })?;
        Self::point(point, color, intensity)
    }

    /// Construct a validated directional light from a GA direction.
    ///
    /// The direction is the light's travel direction (light -> scene). It may
    /// be a spatial grade-1 vector (`x*e1 + y*e2 + z*e3`) or an ideal point
    /// (`point_homogeneous(x, y, z, 0)`), must be finite and non-zero, and is
    /// normalised and stored as a unit spatial grade-1 vector.
    pub fn directional(
        direction: Pga3d,
        color: [f32; 3],
        intensity: f32,
    ) -> Result<Self, LightError> {
        validate_light_color(color)?;
        validate_light_intensity(intensity)?;
        let unit = normalized_direction(&direction, LightError::InvalidLight)?;
        Ok(Self::Directional {
            direction: unit,
            color,
            intensity,
        })
    }

    /// Construct a validated directional light from `[x, y, z]` components.
    pub fn directional_vector(
        direction: [f32; 3],
        color: [f32; 3],
        intensity: f32,
    ) -> Result<Self, LightError> {
        let direction = ensure_finite3(direction)?;
        let vector =
            Pga3d::vector(direction[0], direction[1], direction[2]).map_err(
                |error| match error {
                    GaError::NonFinite => LightError::NonFinite,
                    other => map_ga_error(other),
                },
            )?;
        Self::directional(vector, color, intensity)
    }

    /// Validate and return a canonical copy of this light.
    ///
    /// This re-canonicalises positions (`w = 1`) and re-normalises directional
    /// vectors, so it can validate enum values built directly via public
    /// variants.
    pub fn validated(&self) -> Result<Self, LightError> {
        match *self {
            Self::Point {
                position,
                color,
                intensity,
            } => Self::point(position, color, intensity),
            Self::Directional {
                direction,
                color,
                intensity,
            } => Self::directional(direction, color, intensity),
        }
    }
}

fn validate_light_color(color: [f32; 3]) -> Result<(), LightError> {
    ensure_finite3(color)?;
    for value in color {
        if !(0.0..=1.0).contains(&value) {
            return Err(LightError::InvalidLight);
        }
    }
    Ok(())
}

fn validate_light_intensity(intensity: f32) -> Result<(), LightError> {
    ensure_finite(intensity)?;
    if !(0.0..=MAX_LIGHT_INTENSITY).contains(&intensity) {
        return Err(LightError::InvalidLight);
    }
    Ok(())
}

fn validate_ambient(ambient: [f32; 3]) -> Result<(), LightError> {
    ensure_finite3(ambient)?;
    for value in ambient {
        if !(0.0..=1.0).contains(&value) {
            return Err(LightError::InvalidOptions);
        }
    }
    Ok(())
}

/// Canonicalise a finite GA point trivector to homogeneous weight `w = 1`.
fn canonical_point(value: &Pga3d, invalid: LightError) -> Result<Pga3d, LightError> {
    ensure_finite_ga(value)?;
    let coeffs = value.coefficients();
    for (mask, &coefficient) in coeffs.iter().enumerate() {
        let allowed = mask == 7 || mask == 11 || mask == 13 || mask == 14;
        if !allowed && coefficient.abs() > GA_EPSILON {
            return Err(invalid);
        }
    }
    if coeffs[7].abs() <= GA_EPSILON {
        return Err(invalid);
    }
    let coordinates = value
        .extract_point(GA_EPSILON)
        .map_err(|error| match error {
            GaError::NonFinite => LightError::NonFinite,
            GaError::DegeneratePoint | GaError::InvalidEpsilon => invalid,
            other => map_ga_error(other),
        })?;
    Pga3d::point(coordinates[0], coordinates[1], coordinates[2]).map_err(|error| match error {
        GaError::NonFinite => LightError::NonFinite,
        other => map_ga_error(other),
    })
}

/// Normalise a GA direction accepted as a spatial grade-1 vector or an ideal
/// point into a unit spatial grade-1 vector.
fn normalized_direction(value: &Pga3d, invalid: LightError) -> Result<Pga3d, LightError> {
    ensure_finite_ga(value)?;
    let coeffs = value.coefficients();
    let spatial_present = coeffs[1].abs() > GA_EPSILON
        || coeffs[2].abs() > GA_EPSILON
        || coeffs[4].abs() > GA_EPSILON;
    let ideal_present = coeffs[11].abs() > GA_EPSILON
        || coeffs[13].abs() > GA_EPSILON
        || coeffs[14].abs() > GA_EPSILON;
    if spatial_present && ideal_present {
        return Err(invalid);
    }
    if !spatial_present && !ideal_present {
        return Err(invalid);
    }
    let coordinates = if spatial_present {
        for (mask, &coefficient) in coeffs.iter().enumerate() {
            let allowed = mask == 1 || mask == 2 || mask == 4;
            if !allowed && coefficient.abs() > GA_EPSILON {
                return Err(invalid);
            }
        }
        [coeffs[1], coeffs[2], coeffs[4]]
    } else {
        for (mask, &coefficient) in coeffs.iter().enumerate() {
            let allowed = mask == 11 || mask == 13 || mask == 14;
            if !allowed && coefficient.abs() > GA_EPSILON {
                return Err(invalid);
            }
        }
        [-coeffs[14], coeffs[13], -coeffs[11]]
    };
    let vector = Pga3d::vector(coordinates[0], coordinates[1], coordinates[2]).map_err(
        |error| match error {
            GaError::NonFinite => LightError::NonFinite,
            other => map_ga_error(other),
        },
    )?;
    vector.normalize().map_err(|error| match error {
        GaError::DegenerateNorm => invalid,
        other => map_ga_error(other),
    })
}

/// Analytic world-space sphere occluder for shadow rays.
///
/// A sphere occluder is a solid volume (not a shell) tested with a closed-form
/// segment/sphere intersection, so it never needs tessellation. The pose-independent
/// world-space center and the radius are validated on construction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SphereOccluder {
    center: [f32; 3],
    radius: f32,
}

impl SphereOccluder {
    /// Creates a validated world-space sphere occluder.
    ///
    /// # Errors
    ///
    /// Returns [`LightError::NonFinite`] for a NaN/infinite center or radius and
    /// [`LightError::InvalidSphere`] for a non-positive radius.
    pub fn new(center: [f32; 3], radius: f32) -> Result<Self, LightError> {
        let center = ensure_finite3(center)?;
        let radius = ensure_finite(radius)?;
        if radius <= 0.0 {
            return Err(LightError::InvalidSphere(
                "radius must be greater than zero",
            ));
        }
        Ok(Self { center, radius })
    }

    /// World-space center of the occluder.
    #[must_use]
    pub fn center(&self) -> [f32; 3] {
        self.center
    }

    /// World-space radius of the occluder (always `> 0`).
    #[must_use]
    pub fn radius(&self) -> f32 {
        self.radius
    }

    /// Re-validates the occluder (for callers that keep their own copy).
    pub fn validated(&self) -> Result<Self, LightError> {
        Self::new(self.center, self.radius)
    }
}

/// Scene lighting options.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightingOptions {
    /// Whether occluder shadows are evaluated.
    pub shadows: bool,
    /// Shadow-ray origin offset along the oriented surface normal, in world
    /// units, in `0..=1`.
    pub shadow_bias: f32,
    /// Maximum directional shadow-ray distance, in world units, in
    /// `(0, 1e6]`.
    pub max_shadow_distance: f32,
}

impl Default for LightingOptions {
    fn default() -> Self {
        Self {
            shadows: true,
            shadow_bias: DEFAULT_SHADOW_BIAS,
            max_shadow_distance: DEFAULT_MAX_SHADOW_DISTANCE,
        }
    }
}

impl LightingOptions {
    /// Validate options and documented ranges.
    pub fn validate(&self) -> Result<(), LightError> {
        ensure_finite(self.shadow_bias)?;
        ensure_finite(self.max_shadow_distance)?;
        if !(0.0..=MAX_SHADOW_BIAS).contains(&self.shadow_bias)
            || self.max_shadow_distance <= 0.0
            || self.max_shadow_distance > MAX_SHADOW_DISTANCE_LIMIT
        {
            return Err(LightError::InvalidOptions);
        }
        Ok(())
    }
}

/// Per-light shading contribution in source order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightContribution {
    /// Zero-based index of the source in the scene light list.
    pub light_index: usize,
    /// Lambert diffuse term in linear RGB.
    pub diffuse: [f32; 3],
    /// Blinn-Phong specular term in linear RGB.
    pub specular: [f32; 3],
    /// Geometric clamped cosine `n_dot_l` for this light (even if shadowed).
    pub n_dot_l: f32,
    /// Distance attenuation applied to this light (`1` for directional).
    pub attenuation: f32,
    /// Whether an occluder blocked this light.
    pub shadowed: bool,
}

/// Result of shading one surface point.
#[derive(Clone, Debug, PartialEq)]
pub struct ShadingSample {
    /// Unit GA shading normal oriented toward the observer.
    pub normal: Pga3d,
    /// Sum of diffuse contributions in linear RGB.
    pub diffuse: [f32; 3],
    /// Sum of specular contributions in linear RGB.
    pub specular: [f32; 3],
    /// `ambient * albedo` term in linear RGB.
    pub ambient: [f32; 3],
    /// Material emissive term in linear RGB.
    pub emissive: [f32; 3],
    /// HDR total `ambient + emissive + diffuse + specular` (not clamped).
    pub total: [f32; 3],
    /// True if any light contribution was blocked by an occluder.
    pub shadowed: bool,
    /// Maximum unshadowed per-light `n_dot_l`, or `0` if none.
    pub n_dot_l: f32,
    /// Per-light contributions in source order.
    pub contributions: Vec<LightContribution>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct TriangleGeometry {
    vertices: [Pga3d; 3],
    plane: Pga3d,
    normal: Pga3d,
    edge0: Pga3d,
    edge1: Pga3d,
    denom: f32,
}

impl TriangleGeometry {
    fn build(positions: [[f32; 3]; 3]) -> Result<Self, LightError> {
        let verts = [
            ensure_finite3(positions[0])?,
            ensure_finite3(positions[1])?,
            ensure_finite3(positions[2])?,
        ];
        let vertices = [
            Pga3d::point(verts[0][0], verts[0][1], verts[0][2]).map_err(map_ga_error)?,
            Pga3d::point(verts[1][0], verts[1][1], verts[1][2]).map_err(map_ga_error)?,
            Pga3d::point(verts[2][0], verts[2][1], verts[2][2]).map_err(map_ga_error)?,
        ];
        let edge0 = spatial_difference(verts[0], verts[1])?;
        let edge1 = spatial_difference(verts[0], verts[2])?;
        let bivector = edge0.wedge(&edge1).map_err(map_ga_error)?;
        let spatial_pseudoscalar = Pga3d::basis_blade(7).map_err(map_ga_error)?;
        let cross = spatial_pseudoscalar
            .geometric_product(&bivector)
            .map_err(map_ga_error)?
            .neg();
        let normal = cross.normalize().map_err(|error| match error {
            GaError::DegenerateNorm => LightError::InvalidGeometry,
            other => map_ga_error(other),
        })?;
        let [nx, ny, nz] = normal.extract_vector().map_err(map_ga_error)?;
        let offset_f64 = -(f64::from(nx) * f64::from(verts[0][0])
            + f64::from(ny) * f64::from(verts[0][1])
            + f64::from(nz) * f64::from(verts[0][2]));
        let offset = checked_f32(offset_f64)?;
        let plane = Pga3d::plane(nx, ny, nz, offset).map_err(map_ga_error)?;
        let denom = triple_product(&edge0, &edge1, &normal)?;
        if !denom.is_finite() || denom <= 0.0 {
            return Err(LightError::InvalidGeometry);
        }
        Ok(Self {
            vertices,
            plane,
            normal,
            edge0,
            edge1,
            denom,
        })
    }

    fn contains(&self, point: &Pga3d) -> Result<bool, LightError> {
        let point_array = point.extract_point(GA_EPSILON).map_err(map_ga_error)?;
        let origin_array = self.vertices[0]
            .extract_point(GA_EPSILON)
            .map_err(map_ga_error)?;
        let relative = spatial_difference(origin_array, point_array)?;
        let denom = f64::from(self.denom);
        let weight_b = f64::from(triple_product(&relative, &self.edge1, &self.normal)?) / denom;
        let weight_c = f64::from(triple_product(&self.edge0, &relative, &self.normal)?) / denom;
        let weight_a = 1.0 - weight_b - weight_c;
        if !weight_a.is_finite() || !weight_b.is_finite() || !weight_c.is_finite() {
            return Err(LightError::NumericOverflow);
        }
        let epsilon = f64::from(BARYCENTRIC_EPSILON);
        let inside = weight_a >= -epsilon
            && weight_b >= -epsilon
            && weight_c >= -epsilon
            && weight_a <= 1.0 + epsilon
            && weight_b <= 1.0 + epsilon
            && weight_c <= 1.0 + epsilon;
        Ok(inside)
    }

    fn segment_hit(&self, from: &Pga3d, to: &Pga3d) -> Result<bool, LightError> {
        let Some((_parameter, point)) = segment_plane_intersection(&self.plane, from, to)? else {
            return Ok(false);
        };
        self.contains(&point)
    }
}

fn spatial_difference(from: [f32; 3], to: [f32; 3]) -> Result<Pga3d, LightError> {
    let mut components = [0.0f32; 3];
    for axis in 0..3 {
        let difference = f64::from(to[axis]) - f64::from(from[axis]);
        components[axis] = checked_f32(difference)?;
    }
    Pga3d::vector(components[0], components[1], components[2]).map_err(map_ga_error)
}

fn triple_product(first: &Pga3d, second: &Pga3d, third: &Pga3d) -> Result<f32, LightError> {
    let bivector = first.wedge(second).map_err(map_ga_error)?;
    let volume = bivector.wedge(third).map_err(map_ga_error)?;
    volume.coeff(7).map_err(map_ga_error)
}

fn plane_evaluation(plane: &Pga3d, point: &Pga3d) -> Result<f32, LightError> {
    let product = point.geometric_product(plane).map_err(map_ga_error)?;
    product.coeff(15).map_err(map_ga_error)
}

fn interpolate_point(from: &Pga3d, to: &Pga3d, parameter: f64) -> Result<Pga3d, LightError> {
    let from_scale = checked_f32(1.0 - parameter)?;
    let to_scale = checked_f32(parameter)?;
    let from_scaled = from.scale(from_scale).map_err(map_ga_error)?;
    let to_scaled = to.scale(to_scale).map_err(map_ga_error)?;
    let point = from_scaled.add(&to_scaled).map_err(map_ga_error)?;
    point
        .extract_point(GA_EPSILON)
        .map_err(|_| LightError::InvalidGeometry)?;
    Ok(point)
}

fn segment_plane_intersection(
    plane: &Pga3d,
    from: &Pga3d,
    to: &Pga3d,
) -> Result<Option<(f64, Pga3d)>, LightError> {
    let from_eval = f64::from(plane_evaluation(plane, from)?);
    let to_eval = f64::from(plane_evaluation(plane, to)?);
    let denominator = from_eval - to_eval;
    if !denominator.is_finite() {
        return Err(LightError::NumericOverflow);
    }
    if denominator.abs() <= PLANE_DENOM_EPSILON {
        return Ok(None);
    }
    let parameter = from_eval / denominator;
    if !parameter.is_finite() {
        return Err(LightError::NumericOverflow);
    }
    if parameter <= HIT_EPSILON || parameter >= 1.0 - HIT_EPSILON {
        return Ok(None);
    }
    let point = interpolate_point(from, to, parameter)?;
    Ok(Some((parameter, point)))
}

fn ga_dot(first: &Pga3d, second: &Pga3d) -> Result<f32, LightError> {
    let product = first.geometric_product(second).map_err(map_ga_error)?;
    checked_f32(f64::from(product.scalar_part()))
}

fn ideal_point_to_spatial(ideal: &Pga3d) -> Result<Pga3d, LightError> {
    ensure_finite_ga(ideal)?;
    let coeffs = ideal.coefficients();
    for (mask, &coefficient) in coeffs.iter().enumerate() {
        let allowed = mask == 11 || mask == 13 || mask == 14;
        if !allowed && coefficient.abs() > GA_EPSILON {
            return Err(LightError::InvalidGeometry);
        }
    }
    Pga3d::vector(-coeffs[14], coeffs[13], -coeffs[11]).map_err(map_ga_error)
}

fn translated_point(point: &Pga3d, direction: &Pga3d, distance: f32) -> Result<Pga3d, LightError> {
    let [dx, dy, dz] = direction.extract_vector().map_err(map_ga_error)?;
    let tx = checked_f32(f64::from(dx) * f64::from(distance))?;
    let ty = checked_f32(f64::from(dy) * f64::from(distance))?;
    let tz = checked_f32(f64::from(dz) * f64::from(distance))?;
    let motor = Motor::translation(tx, ty, tz).map_err(map_ga_error)?;
    let moved = motor.apply_multivector(point).map_err(map_ga_error)?;
    canonical_point(&moved, LightError::InvalidGeometry)
}

fn triangle_centroid(triangle: &TriangleGeometry) -> Result<Pga3d, LightError> {
    let third = 1.0f32 / 3.0f32;
    let a = triangle.vertices[0].scale(third).map_err(map_ga_error)?;
    let b = triangle.vertices[1].scale(third).map_err(map_ga_error)?;
    let c = triangle.vertices[2].scale(third).map_err(map_ga_error)?;
    let sum = a
        .add(&b)
        .map_err(map_ga_error)?
        .add(&c)
        .map_err(map_ga_error)?;
    canonical_point(&sum, LightError::InvalidGeometry)
}

fn barycentric_point(triangle: &TriangleGeometry, weights: [f32; 3]) -> Result<Pga3d, LightError> {
    for weight in weights {
        ensure_finite(weight)?;
        if !(0.0..=1.0).contains(&weight) {
            return Err(LightError::InvalidBarycentric);
        }
    }
    let sum = f64::from(weights[0]) + f64::from(weights[1]) + f64::from(weights[2]);
    if (sum - 1.0).abs() > f64::from(BARYCENTRIC_EPSILON) {
        return Err(LightError::InvalidBarycentric);
    }
    let a = triangle.vertices[0]
        .scale(weights[0])
        .map_err(map_ga_error)?;
    let b = triangle.vertices[1]
        .scale(weights[1])
        .map_err(map_ga_error)?;
    let c = triangle.vertices[2]
        .scale(weights[2])
        .map_err(map_ga_error)?;
    let sum = a
        .add(&b)
        .map_err(map_ga_error)?
        .add(&c)
        .map_err(map_ga_error)?;
    canonical_point(&sum, LightError::InvalidGeometry)
}

fn build_surface_triangle(
    mesh: &MeshAsset,
    triangle_index: usize,
) -> Result<TriangleGeometry, LightError> {
    if mesh.indices.len() % 3 != 0 {
        return Err(LightError::InvalidGeometry);
    }
    let triangle_count = mesh.indices.len() / 3;
    if triangle_index >= triangle_count {
        return Err(LightError::InvalidTriangleIndex {
            index: triangle_index,
            count: triangle_count,
        });
    }
    let start = triangle_index
        .checked_mul(3)
        .ok_or(LightError::InvalidGeometry)?;
    let indices = mesh
        .indices
        .get(start..start + 3)
        .ok_or(LightError::InvalidGeometry)?;
    let positions = [
        vertex_position(mesh, indices[0])?,
        vertex_position(mesh, indices[1])?,
        vertex_position(mesh, indices[2])?,
    ];
    TriangleGeometry::build(positions)
}

fn build_occluder(mesh: &MeshAsset) -> Result<Vec<TriangleGeometry>, LightError> {
    if mesh.indices.len() % 3 != 0 {
        return Err(LightError::InvalidGeometry);
    }
    let triangle_count = mesh.indices.len() / 3;
    if triangle_count > MAX_OCCLUDER_TRIANGLES {
        return Err(LightError::TooManyTriangles {
            count: triangle_count,
            max: MAX_OCCLUDER_TRIANGLES,
        });
    }
    let mut triangles = Vec::new();
    triangles
        .try_reserve(triangle_count)
        .map_err(|_| LightError::AllocationFailed)?;
    for chunk in mesh.indices.chunks_exact(3) {
        let &[i0, i1, i2] = chunk else {
            return Err(LightError::InvalidGeometry);
        };
        let positions = [
            vertex_position(mesh, i0)?,
            vertex_position(mesh, i1)?,
            vertex_position(mesh, i2)?,
        ];
        triangles.push(TriangleGeometry::build(positions)?);
    }
    Ok(triangles)
}

fn vertex_position(mesh: &MeshAsset, index: u32) -> Result<[f32; 3], LightError> {
    let index = usize::try_from(index).map_err(|_| LightError::InvalidGeometry)?;
    let vertex = mesh
        .vertices
        .get(index)
        .ok_or(LightError::InvalidGeometry)?;
    ensure_finite3(vertex.position)
}

/// Occluder geometry, validated scene lighting parameters, and light list.
#[derive(Clone, Debug, PartialEq)]
pub struct LightingScene {
    lights: Vec<LightSource>,
    occluder: Option<Vec<TriangleGeometry>>,
    sphere_occluders: Vec<SphereOccluder>,
    ambient: [f32; 3],
    options: LightingOptions,
}

impl LightingScene {
    /// Build a validated lighting scene.
    ///
    /// - `sources`: at most [`MAX_LIGHTS`] validated light sources, stored in
    ///   source order.
    /// - `occluders`: optional occluder mesh, at most
    ///   [`MAX_OCCLUDER_TRIANGLES`] triangles. An empty mesh is allowed and
    ///   means no occluding geometry.
    /// - `ambient`: linear RGB colour, each component finite and in `0..=1`.
    /// - `options`: validated [`LightingOptions`].
    pub fn new(
        sources: &[LightSource],
        occluders: Option<&MeshAsset>,
        ambient: [f32; 3],
        options: LightingOptions,
    ) -> Result<Self, LightError> {
        options.validate()?;
        validate_ambient(ambient)?;
        if sources.len() > MAX_LIGHTS {
            return Err(LightError::TooManyLights {
                count: sources.len(),
                max: MAX_LIGHTS,
            });
        }
        let mut lights = Vec::new();
        lights
            .try_reserve(sources.len())
            .map_err(|_| LightError::AllocationFailed)?;
        for light in sources {
            lights.push(light.validated()?);
        }
        let occluder = match occluders {
            Some(mesh) => Some(build_occluder(mesh)?),
            None => None,
        };
        Ok(Self {
            lights,
            occluder,
            sphere_occluders: Vec::new(),
            ambient,
            options,
        })
    }

    /// Builds a validated scene with mesh occluders and analytic sphere
    /// occluders.
    ///
    /// Equivalent to [`LightingScene::new`] followed by
    /// [`LightingScene::set_sphere_occluders`]; nothing is stored when either
    /// step fails.
    pub fn new_with_spheres(
        sources: &[LightSource],
        occluders: Option<&MeshAsset>,
        spheres: &[SphereOccluder],
        ambient: [f32; 3],
        options: LightingOptions,
    ) -> Result<Self, LightError> {
        let mut scene = Self::new(sources, occluders, ambient, options)?;
        scene.set_sphere_occluders(spheres)?;
        Ok(scene)
    }

    /// Builder-style variant of [`LightingScene::set_sphere_occluders`].
    pub fn with_sphere_occluders(mut self, spheres: &[SphereOccluder]) -> Result<Self, LightError> {
        self.set_sphere_occluders(spheres)?;
        Ok(self)
    }

    /// Replaces the analytic sphere occluders transactionally.
    ///
    /// Every entry is re-validated (finite center, `radius > 0`) and the list
    /// length is limited by [`MAX_OCCLUDER_SPHERES`] before anything is stored,
    /// so a failed call leaves the scene unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`LightError::TooManySpheres`] when `spheres` exceeds
    /// [`MAX_OCCLUDER_SPHERES`], the [`SphereOccluder`] validation errors for an
    /// invalid entry, and [`LightError::AllocationFailed`] when the storage
    /// cannot be reserved.
    pub fn set_sphere_occluders(&mut self, spheres: &[SphereOccluder]) -> Result<(), LightError> {
        if spheres.len() > MAX_OCCLUDER_SPHERES {
            return Err(LightError::TooManySpheres {
                count: spheres.len(),
                max: MAX_OCCLUDER_SPHERES,
            });
        }
        let mut validated = Vec::new();
        validated
            .try_reserve(spheres.len())
            .map_err(|_| LightError::AllocationFailed)?;
        for sphere in spheres {
            validated.push(sphere.validated()?);
        }
        self.sphere_occluders = validated;
        Ok(())
    }

    /// Validated analytic sphere occluders in scene order.
    #[must_use]
    pub fn sphere_occluders(&self) -> &[SphereOccluder] {
        &self.sphere_occluders
    }

    /// Number of analytic sphere occluders (`0` when none are set).
    #[must_use]
    pub fn sphere_occluder_count(&self) -> usize {
        self.sphere_occluders.len()
    }

    /// Validated light sources in scene order.
    #[must_use]
    pub fn lights(&self) -> &[LightSource] {
        &self.lights
    }

    /// Scene ambient linear RGB colour.
    #[must_use]
    pub fn ambient(&self) -> [f32; 3] {
        self.ambient
    }

    /// Scene lighting options.
    #[must_use]
    pub fn options(&self) -> LightingOptions {
        self.options
    }

    /// Number of validated occluder triangles (`0` when no occluder is set).
    #[must_use]
    pub fn occluder_triangle_count(&self) -> usize {
        self.occluder.as_ref().map_or(0, Vec::len)
    }

    /// Shade a point on a mesh triangle with the given material and observer
    /// direction.
    ///
    /// `world_pos = None` uses the triangle centroid; `Some(point)` must be a
    /// finite GA point trivector on the triangle plane (within plane distance
    /// tolerance). `view_dir` is the GA direction from the surface toward the
    /// observer (unit spatial vector or ideal point, non-zero, normalised
    /// internally). The triangle face normal is used and flipped toward the
    /// observer when `nВ·V < 0`.
    pub fn shade_point(
        &self,
        mesh: &MeshAsset,
        triangle_index: usize,
        material: &SurfaceMaterial,
        world_pos: Option<Pga3d>,
        view_dir: Pga3d,
    ) -> Result<ShadingSample, LightError> {
        material.validate()?;
        let view_unit = normalized_direction(&view_dir, LightError::InvalidView)?;
        let triangle = build_surface_triangle(mesh, triangle_index)?;
        let surface_point = match world_pos {
            Some(point) => {
                let canonical = canonical_point(&point, LightError::InvalidGeometry)?;
                let distance = plane_evaluation(&triangle.plane, &canonical)?;
                if f64::from(distance).abs() > f64::from(PLANE_DISTANCE_EPSILON) {
                    return Err(LightError::InvalidGeometry);
                }
                canonical
            }
            None => triangle_centroid(&triangle)?,
        };
        self.shade_surface(&triangle, material, &surface_point, &view_unit)
    }

    /// Shade the point of a mesh triangle given barycentric weights
    /// `[a, b, c]` (each in `0..=1`, sum `1` within tolerance).
    pub fn shade_triangle(
        &self,
        mesh: &MeshAsset,
        triangle_index: usize,
        material: &SurfaceMaterial,
        barycentric: [f32; 3],
        view_dir: Pga3d,
    ) -> Result<ShadingSample, LightError> {
        material.validate()?;
        let view_unit = normalized_direction(&view_dir, LightError::InvalidView)?;
        let triangle = build_surface_triangle(mesh, triangle_index)?;
        let surface_point = barycentric_point(&triangle, barycentric)?;
        self.shade_surface(&triangle, material, &surface_point, &view_unit)
    }

    /// Shade the triangle centroid (equivalent to `shade_point(..., None,
    /// ...)`).
    pub fn shade_centroid(
        &self,
        mesh: &MeshAsset,
        triangle_index: usize,
        material: &SurfaceMaterial,
        view_dir: Pga3d,
    ) -> Result<ShadingSample, LightError> {
        self.shade_point(mesh, triangle_index, material, None, view_dir)
    }

    fn shade_surface(
        &self,
        triangle: &TriangleGeometry,
        material: &SurfaceMaterial,
        surface_point: &Pga3d,
        view_dir: &Pga3d,
    ) -> Result<ShadingSample, LightError> {
        let mut normal = triangle.normal;
        if ga_dot(&normal, view_dir)? < 0.0 {
            normal = normal.neg();
        }
        let ambient_scaled = scale_channels(self.ambient, material.albedo, 1.0)?;
        let emissive = material.emissive;
        let mut diffuse_acc = [0.0f64; 3];
        let mut specular_acc = [0.0f64; 3];
        let mut any_shadowed = false;
        let mut max_unshadowed_cos = 0.0f32;
        let mut contributions = Vec::new();
        contributions
            .try_reserve(self.lights.len())
            .map_err(|_| LightError::AllocationFailed)?;
        for (light_index, light) in self.lights.iter().enumerate() {
            let contribution = self.shade_light(
                light_index,
                light,
                surface_point,
                &normal,
                material,
                view_dir,
            )?;
            if contribution.shadowed {
                any_shadowed = true;
            } else if contribution.n_dot_l > max_unshadowed_cos {
                max_unshadowed_cos = contribution.n_dot_l;
            }
            for channel in 0..3 {
                diffuse_acc[channel] += f64::from(contribution.diffuse[channel]);
                specular_acc[channel] += f64::from(contribution.specular[channel]);
            }
            contributions.push(contribution);
        }
        let mut diffuse_sum = [0.0f32; 3];
        let mut specular_sum = [0.0f32; 3];
        let mut total = [0.0f32; 3];
        for channel in 0..3 {
            diffuse_sum[channel] = checked_f32(diffuse_acc[channel])?;
            specular_sum[channel] = checked_f32(specular_acc[channel])?;
            total[channel] = checked_f32(
                f64::from(ambient_scaled[channel])
                    + f64::from(emissive[channel])
                    + diffuse_acc[channel]
                    + specular_acc[channel],
            )?;
        }
        Ok(ShadingSample {
            normal,
            diffuse: diffuse_sum,
            specular: specular_sum,
            ambient: ambient_scaled,
            emissive,
            total,
            shadowed: any_shadowed,
            n_dot_l: max_unshadowed_cos,
            contributions,
        })
    }

    fn shade_light(
        &self,
        light_index: usize,
        light: &LightSource,
        surface_point: &Pga3d,
        normal: &Pga3d,
        material: &SurfaceMaterial,
        view_dir: &Pga3d,
    ) -> Result<LightContribution, LightError> {
        let Some(direction) = light_direction(light, surface_point)? else {
            return Ok(LightContribution {
                light_index,
                diffuse: [0.0; 3],
                specular: [0.0; 3],
                n_dot_l: 0.0,
                attenuation: 0.0,
                shadowed: false,
            });
        };
        let attenuation_f32 = checked_f32(direction.attenuation)?;
        let n_dot_l = ga_dot(normal, &direction.l_vec)?.clamp(0.0, 1.0);
        if n_dot_l <= 0.0 {
            return Ok(LightContribution {
                light_index,
                diffuse: [0.0; 3],
                specular: [0.0; 3],
                n_dot_l: 0.0,
                attenuation: attenuation_f32,
                shadowed: false,
            });
        }
        if self.light_shadowed(light, surface_point, normal, &direction.l_vec)? {
            return Ok(LightContribution {
                light_index,
                diffuse: [0.0; 3],
                specular: [0.0; 3],
                n_dot_l,
                attenuation: attenuation_f32,
                shadowed: true,
            });
        }
        let diffuse_factor =
            f64::from(direction.intensity) * f64::from(n_dot_l) * direction.attenuation;
        let diffuse = scale_channels(material.albedo, direction.color, diffuse_factor)?;
        let specular = specular_term(
            material,
            normal,
            &direction.l_vec,
            view_dir,
            direction.color,
            f64::from(direction.intensity) * direction.attenuation,
        )?;
        Ok(LightContribution {
            light_index,
            diffuse,
            specular,
            n_dot_l,
            attenuation: attenuation_f32,
            shadowed: false,
        })
    }

    fn light_shadowed(
        &self,
        light: &LightSource,
        surface_point: &Pga3d,
        normal: &Pga3d,
        l_vec: &Pga3d,
    ) -> Result<bool, LightError> {
        if !self.options.shadows {
            return Ok(false);
        }
        let mut has_occluders = !self.sphere_occluders.is_empty();
        if let Some(triangles) = &self.occluder {
            has_occluders = has_occluders || !triangles.is_empty();
        }
        if !has_occluders {
            return Ok(false);
        }
        let origin = translated_point(surface_point, normal, self.options.shadow_bias)?;
        let target = match light {
            LightSource::Point { position, .. } => *position,
            LightSource::Directional { .. } => {
                translated_point(&origin, l_vec, self.options.max_shadow_distance)?
            }
        };
        if self.sphere_shadowed(&origin, &target)? {
            return Ok(true);
        }
        if let Some(triangles) = &self.occluder {
            for occluder_triangle in triangles {
                if occluder_triangle.segment_hit(&origin, &target)? {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// Tests every analytic sphere occluder against the shadow segment
    /// `origin -> target` (world space) in scene order.
    ///
    /// Hits inside `(SHADOW_SEGMENT_EPSILON, 1 - SHADOW_SEGMENT_EPSILON)` block
    /// the segment; a degenerate (near-zero length) segment cannot be blocked.
    fn sphere_shadowed(&self, origin: &Pga3d, target: &Pga3d) -> Result<bool, LightError> {
        if self.sphere_occluders.is_empty() {
            return Ok(false);
        }
        let start = origin.extract_point(GA_EPSILON).map_err(map_ga_error)?;
        let end = target.extract_point(GA_EPSILON).map_err(map_ga_error)?;
        let segment = match CgaSegment::new(start, end) {
            Ok(segment) => segment,
            // A shadow segment shorter than the CGA degeneracy threshold has no
            // room for an occluder between its ignored endpoints.
            Err(CgaError::DegenerateSegment(_)) => return Ok(false),
            Err(error) => return Err(map_cga_error(error)),
        };
        for sphere in &self.sphere_occluders {
            let geometry = cga::sphere(sphere.center(), sphere.radius()).map_err(map_cga_error)?;
            let occlusion = cga::segment_sphere_occlusion(
                &segment,
                &geometry,
                SHADOW_SEGMENT_EPSILON,
                SHADOW_SEGMENT_EPSILON,
            )
            .map_err(map_cga_error)?;
            if occlusion.occluded {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

struct LightDirection {
    color: [f32; 3],
    intensity: f32,
    l_vec: Pga3d,
    attenuation: f64,
}

fn light_direction(
    light: &LightSource,
    surface_point: &Pga3d,
) -> Result<Option<LightDirection>, LightError> {
    match light {
        LightSource::Point {
            position,
            color,
            intensity,
        } => {
            let delta = position.sub(surface_point).map_err(map_ga_error)?;
            let distance = delta.norm().map_err(map_ga_error)?;
            if distance <= GA_EPSILON {
                return Ok(None);
            }
            let unit_ideal = delta.normalize().map_err(|error| match error {
                GaError::DegenerateNorm => LightError::InvalidGeometry,
                other => map_ga_error(other),
            })?;
            let l_raw = ideal_point_to_spatial(&unit_ideal)?;
            let l_vec = l_raw.normalize().map_err(|error| match error {
                GaError::DegenerateNorm => LightError::InvalidGeometry,
                other => map_ga_error(other),
            })?;
            let d = f64::from(distance);
            Ok(Some(LightDirection {
                color: *color,
                intensity: *intensity,
                l_vec,
                attenuation: 1.0 / (1.0 + d * d),
            }))
        }
        LightSource::Directional {
            direction,
            color,
            intensity,
        } => Ok(Some(LightDirection {
            color: *color,
            intensity: *intensity,
            l_vec: direction.neg(),
            attenuation: 1.0,
        })),
    }
}

fn scale_channels(first: [f32; 3], second: [f32; 3], factor: f64) -> Result<[f32; 3], LightError> {
    let mut out = [0.0f32; 3];
    for channel in 0..3 {
        out[channel] =
            checked_f32(f64::from(first[channel]) * f64::from(second[channel]) * factor)?;
    }
    Ok(out)
}

fn specular_term(
    material: &SurfaceMaterial,
    normal: &Pga3d,
    l_vec: &Pga3d,
    view_dir: &Pga3d,
    color: [f32; 3],
    intensity_attenuation: f64,
) -> Result<[f32; 3], LightError> {
    if material.specular <= 0.0 {
        return Ok([0.0; 3]);
    }
    let half_sum = l_vec.add(view_dir).map_err(map_ga_error)?;
    let half = match half_sum.normalize() {
        Ok(half) => half,
        Err(GaError::DegenerateNorm) => return Ok([0.0; 3]),
        Err(error) => return Err(map_ga_error(error)),
    };
    let cos_h = ga_dot(normal, &half)?.clamp(0.0, 1.0);
    if cos_h <= 0.0 {
        return Ok([0.0; 3]);
    }
    let lobe = f64::from(cos_h).powf(f64::from(material.shininess));
    let factor = f64::from(material.specular) * intensity_attenuation * lobe;
    let mut out = [0.0f32; 3];
    for channel in 0..3 {
        out[channel] = checked_f32(f64::from(color[channel]) * factor)?;
    }
    Ok(out)
}

/// Maximum radiance samples stored in a [`LightProbe`].
pub const MAX_PROBE_SAMPLES: usize = 4096;
/// Number of L2 spherical-harmonics coefficients per color channel.
pub const PROBE_SH9_COEFF_COUNT: usize = 9;

/// Typed errors returned by light-probe / irradiance field operations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProbeError {
    /// A direction, radiance value, or matrix element is NaN/infinite.
    NonFinite,
    /// A direction is zero/degenerate or a sample is invalid.
    InvalidSample,
    /// Probe has no samples for an operation requiring samples.
    EmptyProbe,
    /// Sample count exceeds [`MAX_PROBE_SAMPLES`].
    TooManySamples {
        /// Requested sample count.
        count: usize,
        /// Maximum supported sample count.
        max: usize,
    },
    /// SH/oracle coefficient data is invalid.
    InvalidCoefficients,
    /// A computation overflowed finite f32 range.
    NumericOverflow,
}

impl fmt::Display for ProbeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite => f.write_str("light probe contains NaN or infinity"),
            Self::InvalidSample => f.write_str("light probe sample is invalid"),
            Self::EmptyProbe => f.write_str("light probe has no samples"),
            Self::TooManySamples { count, max } => {
                write!(f, "light probe has {count} samples, limit is {max}")
            }
            Self::InvalidCoefficients => f.write_str("probe coefficients are invalid"),
            Self::NumericOverflow => f.write_str("light probe computation overflowed f32 range"),
        }
    }
}

impl std::error::Error for ProbeError {}

fn probe_checked_f32(value: f64) -> Result<f32, ProbeError> {
    if !value.is_finite() || value.abs() > f64::from(f32::MAX) {
        return Err(ProbeError::NumericOverflow);
    }
    Ok(value as f32)
}

fn probe_finite3(values: [f32; 3]) -> Result<[f32; 3], ProbeError> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(values)
    } else {
        Err(ProbeError::NonFinite)
    }
}

fn normalize3(values: [f32; 3]) -> Result<[f32; 3], ProbeError> {
    let values = probe_finite3(values)?;
    let len_sq = f64::from(values[0]) * f64::from(values[0])
        + f64::from(values[1]) * f64::from(values[1])
        + f64::from(values[2]) * f64::from(values[2]);
    if !len_sq.is_finite() || len_sq <= f64::from(GA_EPSILON) * f64::from(GA_EPSILON) {
        return Err(ProbeError::InvalidSample);
    }
    let inv = 1.0 / len_sq.sqrt();
    Ok([
        probe_checked_f32(f64::from(values[0]) * inv)?,
        probe_checked_f32(f64::from(values[1]) * inv)?,
        probe_checked_f32(f64::from(values[2]) * inv)?,
    ])
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f64 {
    f64::from(a[0]) * f64::from(b[0])
        + f64::from(a[1]) * f64::from(b[1])
        + f64::from(a[2]) * f64::from(b[2])
}

/// One directional radiance sample used by [`LightProbe`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RadianceSample {
    /// Unit direction of the incoming radiance sample.
    pub direction: [f32; 3],
    /// Linear RGB radiance.
    pub radiance: [f32; 3],
}

impl RadianceSample {
    /// Validate and construct a sample.
    pub fn new(direction: [f32; 3], radiance: [f32; 3]) -> Result<Self, ProbeError> {
        let direction = normalize3(direction)?;
        let radiance = probe_finite3(radiance)?;
        if radiance.iter().any(|v| *v < 0.0) {
            return Err(ProbeError::InvalidSample);
        }
        Ok(Self {
            direction,
            radiance,
        })
    }
}

/// A deterministic GA-oriented light probe / ambient field represented as directional samples.
#[derive(Clone, Debug, PartialEq)]
pub struct LightProbe {
    samples: Vec<RadianceSample>,
}

impl LightProbe {
    /// Create an empty probe.
    pub fn new() -> Self {
        Self {
            samples: Vec::new(),
        }
    }

    /// Create a probe from validated samples.
    pub fn from_samples(samples: Vec<RadianceSample>) -> Result<Self, ProbeError> {
        if samples.len() > MAX_PROBE_SAMPLES {
            return Err(ProbeError::TooManySamples {
                count: samples.len(),
                max: MAX_PROBE_SAMPLES,
            });
        }
        let mut out = Vec::with_capacity(samples.len());
        for sample in samples {
            out.push(RadianceSample::new(sample.direction, sample.radiance)?);
        }
        Ok(Self { samples: out })
    }

    /// Number of samples.
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// Whether probe has no samples.
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Samples in deterministic insertion order.
    pub fn samples(&self) -> &[RadianceSample] {
        &self.samples
    }

    /// Add a validated sample.
    pub fn push(&mut self, sample: RadianceSample) -> Result<(), ProbeError> {
        if self.samples.len() >= MAX_PROBE_SAMPLES {
            return Err(ProbeError::TooManySamples {
                count: self.samples.len() + 1,
                max: MAX_PROBE_SAMPLES,
            });
        }
        self.samples
            .push(RadianceSample::new(sample.direction, sample.radiance)?);
        Ok(())
    }

    /// Rotate/transform all sample directions by a rigid motor.
    pub fn rotated(&self, motor: &Motor) -> Result<Self, ProbeError> {
        let mut samples = Vec::with_capacity(self.samples.len());
        for sample in &self.samples {
            let direction = motor
                .transform_direction(sample.direction)
                .map_err(|_| ProbeError::InvalidSample)?;
            let direction = normalize3(direction)?;
            samples.push(RadianceSample {
                direction,
                radiance: sample.radiance,
            });
        }
        Ok(Self { samples })
    }

    /// Evaluate irradiance as cosine-weighted hemisphere estimate over samples.
    pub fn evaluate_irradiance(&self, normal: [f32; 3]) -> Result<[f32; 3], ProbeError> {
        if self.samples.is_empty() {
            return Err(ProbeError::EmptyProbe);
        }
        let normal = normalize3(normal)?;
        let mut accum = [0.0f64; 3];
        let mut weight_sum = 0.0f64;
        for sample in &self.samples {
            let weight = dot3(normal, sample.direction).max(0.0);
            if weight <= 0.0 {
                continue;
            }
            weight_sum += weight;
            accum[0] += f64::from(sample.radiance[0]) * weight;
            accum[1] += f64::from(sample.radiance[1]) * weight;
            accum[2] += f64::from(sample.radiance[2]) * weight;
        }
        if weight_sum <= f64::from(GA_EPSILON) {
            return Ok([0.0, 0.0, 0.0]);
        }
        Ok([
            probe_checked_f32(accum[0] / weight_sum)?,
            probe_checked_f32(accum[1] / weight_sum)?,
            probe_checked_f32(accum[2] / weight_sum)?,
        ])
    }

    /// Average ambient radiance over all samples.
    pub fn evaluate_ambient(&self) -> Result<[f32; 3], ProbeError> {
        if self.samples.is_empty() {
            return Err(ProbeError::EmptyProbe);
        }
        let mut accum = [0.0f64; 3];
        for sample in &self.samples {
            accum[0] += f64::from(sample.radiance[0]);
            accum[1] += f64::from(sample.radiance[1]);
            accum[2] += f64::from(sample.radiance[2]);
        }
        let denom = self.samples.len() as f64;
        Ok([
            probe_checked_f32(accum[0] / denom)?,
            probe_checked_f32(accum[1] / denom)?,
            probe_checked_f32(accum[2] / denom)?,
        ])
    }
}

impl Default for LightProbe {
    fn default() -> Self {
        Self::new()
    }
}

/// L2 spherical harmonics (9 coefficients per RGB channel), used as comparison oracle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sh9Irradiance {
    /// Coefficients `[channel][coeff]` in standard SH order.
    pub coeffs: [[f32; PROBE_SH9_COEFF_COUNT]; 3],
}

impl Sh9Irradiance {
    /// Zero coefficients.
    pub const fn zero() -> Self {
        Self {
            coeffs: [[0.0; PROBE_SH9_COEFF_COUNT]; 3],
        }
    }

    /// Validate coefficients.
    pub fn validate(&self) -> Result<(), ProbeError> {
        for channel in &self.coeffs {
            for value in channel {
                if !value.is_finite() {
                    return Err(ProbeError::NonFinite);
                }
            }
        }
        Ok(())
    }

    /// Project a probe into SH9 using a deterministic sample accumulation.
    pub fn project_probe(probe: &LightProbe) -> Result<Self, ProbeError> {
        if probe.is_empty() {
            return Err(ProbeError::EmptyProbe);
        }
        let mut accum = [[0.0f64; PROBE_SH9_COEFF_COUNT]; 3];
        for sample in probe.samples() {
            let basis = sh9_basis(sample.direction);
            for ch in 0..3 {
                let r = f64::from(sample.radiance[ch]);
                for i in 0..PROBE_SH9_COEFF_COUNT {
                    accum[ch][i] += r * f64::from(basis[i]);
                }
            }
        }
        let scale = (4.0 * std::f64::consts::PI) / (probe.len() as f64);
        let mut out = Self::zero();
        for ch in 0..3 {
            for i in 0..PROBE_SH9_COEFF_COUNT {
                out.coeffs[ch][i] = probe_checked_f32(accum[ch][i] * scale)?;
            }
        }
        out.validate()?;
        Ok(out)
    }

    /// Evaluate SH9 approximation in direction.
    pub fn evaluate(&self, direction: [f32; 3]) -> Result<[f32; 3], ProbeError> {
        self.validate()?;
        let direction = normalize3(direction)?;
        let basis = sh9_basis(direction);
        let mut out = [0.0f32; 3];
        for ch in 0..3 {
            let mut sum = 0.0f64;
            for i in 0..PROBE_SH9_COEFF_COUNT {
                sum += f64::from(self.coeffs[ch][i]) * f64::from(basis[i]);
            }
            out[ch] = probe_checked_f32(sum)?;
        }
        Ok(out)
    }

    /// Rotate SH by applying the motor's rotation to the l=0/l=1/l=2 basis.
    ///
    /// The real SH9 coefficients are rotated analytically: the l=0 term is
    /// invariant, the l=1 vector is mapped by the rotation matrix, and the
    /// l=2 traceless symmetric tensor is mapped as `R A R^T`. This preserves
    /// the represented field exactly (`rotated(d) == self(R^-1 d)` for l<=2)
    /// without a lossy directional resampling step.
    pub fn rotated(&self, motor: &Motor) -> Result<Self, ProbeError> {
        self.validate()?;
        let basis = [[1.0_f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let mut rotation = [[0.0_f64; 3]; 3];
        for (column, axis) in basis.into_iter().enumerate() {
            let image = motor
                .transform_direction(axis)
                .map_err(|_| ProbeError::InvalidSample)?;
            if !image.iter().all(|value| value.is_finite()) {
                return Err(ProbeError::InvalidSample);
            }
            for row in 0..3 {
                rotation[row][column] = f64::from(image[row]);
            }
        }
        let k3 = f64::from(0.315_392_f32);
        let k2 = f64::from(0.546_274_f32);
        let mut out = Self::zero();
        for ch in 0..3 {
            let c = self.coeffs[ch];
            let l1 = [f64::from(c[3]), f64::from(c[1]), f64::from(c[2])];
            let mut rotated_l1 = [0.0_f64; 3];
            for row in 0..3 {
                for column in 0..3 {
                    rotated_l1[row] += rotation[row][column] * l1[column];
                }
            }
            let c4 = f64::from(c[4]);
            let c5 = f64::from(c[5]);
            let c6 = f64::from(c[6]);
            let c7 = f64::from(c[7]);
            let c8 = f64::from(c[8]);
            let mut tensor = [[0.0_f64; 3]; 3];
            tensor[0][0] = -k3 * c6 + k2 * c8;
            tensor[1][1] = -k3 * c6 - k2 * c8;
            tensor[2][2] = 2.0 * k3 * c6;
            tensor[0][1] = k2 * c4;
            tensor[1][0] = k2 * c4;
            tensor[1][2] = k2 * c5;
            tensor[2][1] = k2 * c5;
            tensor[0][2] = k2 * c7;
            tensor[2][0] = k2 * c7;
            let mut intermediate = [[0.0_f64; 3]; 3];
            for row in 0..3 {
                for column in 0..3 {
                    let mut sum = 0.0;
                    for index in 0..3 {
                        sum += rotation[row][index] * tensor[index][column];
                    }
                    intermediate[row][column] = sum;
                }
            }
            let mut rotated_tensor = [[0.0_f64; 3]; 3];
            for row in 0..3 {
                for column in 0..3 {
                    let mut sum = 0.0;
                    for index in 0..3 {
                        sum += intermediate[row][index] * rotation[column][index];
                    }
                    rotated_tensor[row][column] = sum;
                }
            }
            let mut values = [0.0_f32; PROBE_SH9_COEFF_COUNT];
            values[0] = probe_checked_f32(f64::from(c[0]))?;
            values[1] = probe_checked_f32(rotated_l1[1])?;
            values[2] = probe_checked_f32(rotated_l1[2])?;
            values[3] = probe_checked_f32(rotated_l1[0])?;
            values[4] = probe_checked_f32(rotated_tensor[0][1] / k2)?;
            values[5] = probe_checked_f32(rotated_tensor[1][2] / k2)?;
            values[6] = probe_checked_f32(rotated_tensor[2][2] / (2.0 * k3))?;
            values[7] = probe_checked_f32(rotated_tensor[0][2] / k2)?;
            values[8] =
                probe_checked_f32((rotated_tensor[0][0] - rotated_tensor[1][1]) / (2.0 * k2))?;
            out.coeffs[ch] = values;
        }
        out.validate()?;
        Ok(out)
    }
}

fn sh9_basis(direction: [f32; 3]) -> [f32; PROBE_SH9_COEFF_COUNT] {
    let x = direction[0];
    let y = direction[1];
    let z = direction[2];
    [
        0.282_095_f32,
        0.488_603_f32 * y,
        0.488_603_f32 * z,
        0.488_603_f32 * x,
        1.092_548_f32 * x * y,
        1.092_548_f32 * y * z,
        0.315_392_f32 * (3.0 * z * z - 1.0),
        1.092_548_f32 * x * z,
        0.546_274_f32 * (x * x - y * y),
    ]
}

/// Octahedral direction encoding oracle (unit direction <-> 2D).
pub fn octahedral_encode(direction: [f32; 3]) -> Result<[f32; 2], ProbeError> {
    let d = normalize3(direction)?;
    let inv_l1 = 1.0 / (d[0].abs() + d[1].abs() + d[2].abs()).max(GA_EPSILON);
    let mut x = d[0] * inv_l1;
    let mut y = d[1] * inv_l1;
    if d[2] < 0.0 {
        let ox = (1.0 - y.abs()) * if x >= 0.0 { 1.0 } else { -1.0 };
        let oy = (1.0 - x.abs()) * if y >= 0.0 { 1.0 } else { -1.0 };
        x = ox;
        y = oy;
    }
    Ok([x, y])
}

/// Octahedral direction decoding oracle.
pub fn octahedral_decode(encoded: [f32; 2]) -> Result<[f32; 3], ProbeError> {
    let e = probe_finite3([encoded[0], encoded[1], 0.0])?;
    let mut x = e[0];
    let mut y = e[1];
    let z = 1.0 - x.abs() - y.abs();
    if z < 0.0 {
        let ox = (1.0 - y.abs()) * if x >= 0.0 { 1.0 } else { -1.0 };
        let oy = (1.0 - x.abs()) * if y >= 0.0 { 1.0 } else { -1.0 };
        x = ox;
        y = oy;
    }
    normalize3([x, y, z])
}

/// Matrix oracle for direction rotation (row-major 3x3), used for comparison with Motor rotation.
pub fn rotate_direction_matrix(
    matrix: [[f32; 3]; 3],
    direction: [f32; 3],
) -> Result<[f32; 3], ProbeError> {
    for row in &matrix {
        probe_finite3(*row)?;
    }
    let d = probe_finite3(direction)?;
    let x = f64::from(matrix[0][0]) * f64::from(d[0])
        + f64::from(matrix[0][1]) * f64::from(d[1])
        + f64::from(matrix[0][2]) * f64::from(d[2]);
    let y = f64::from(matrix[1][0]) * f64::from(d[0])
        + f64::from(matrix[1][1]) * f64::from(d[1])
        + f64::from(matrix[1][2]) * f64::from(d[2]);
    let z = f64::from(matrix[2][0]) * f64::from(d[0])
        + f64::from(matrix[2][1]) * f64::from(d[1])
        + f64::from(matrix[2][2]) * f64::from(d[2]);
    normalize3([
        probe_checked_f32(x)?,
        probe_checked_f32(y)?,
        probe_checked_f32(z)?,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::Vertex3;
    use std::error::Error;
    use std::f32::consts::FRAC_1_SQRT_2;

    fn close(left: f32, right: f32, tolerance: f32) -> bool {
        (left - right).abs() <= tolerance
    }

    fn close3(left: [f32; 3], right: [f32; 3], tolerance: f32) -> bool {
        (0..3).all(|axis| close(left[axis], right[axis], tolerance))
    }

    fn mesh_from_triangles(triangles: &[[[f32; 3]; 3]]) -> MeshAsset {
        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for triangle in triangles {
            let base = vertices.len() as u32;
            for position in triangle {
                vertices.push(Vertex3::new(*position, [0.0, 0.0]));
            }
            indices.extend_from_slice(&[base, base + 1, base + 2]);
        }
        MeshAsset::new(vertices, indices).unwrap()
    }

    /// XY triangle in the plane z = 0, CCW from +Z, containing the origin.
    fn floor_mesh() -> MeshAsset {
        mesh_from_triangles(&[[[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]]])
    }

    fn origin_point() -> Pga3d {
        Pga3d::point(0.0, 0.0, 0.0).unwrap()
    }

    fn view_z() -> Pga3d {
        Pga3d::vector(0.0, 0.0, 1.0).unwrap()
    }

    fn matte_material() -> SurfaceMaterial {
        SurfaceMaterial::new([0.5, 0.25, 0.75], 0.0, 32.0, [0.0, 0.0, 0.0]).unwrap()
    }

    fn scene(lights: &[LightSource], occluder: Option<&MeshAsset>, shadows: bool) -> LightingScene {
        let options = LightingOptions {
            shadows,
            ..LightingOptions::default()
        };
        LightingScene::new(lights, occluder, [0.0, 0.0, 0.0], options).unwrap()
    }

    fn wall_mesh(z: f32) -> MeshAsset {
        mesh_from_triangles(&[[[-10.0, -10.0, z], [10.0, -10.0, z], [0.0, 10.0, z]]])
    }

    fn assert_error_trait<E: Error>() {}

    #[test]
    fn material_validation_and_default() {
        let default = SurfaceMaterial::default();
        assert!(default.validate().is_ok());
        assert!(SurfaceMaterial::new([0.0; 3], 0.0, 1.0, [0.0; 3]).is_ok());
        assert!(SurfaceMaterial::new([1.0; 3], 1.0, MAX_SHININESS, [1.0; 3]).is_ok());
        assert!(SurfaceMaterial::new([0.5; 3], 0.25, 32.0, [0.25; 3]).is_ok());

        assert_eq!(
            SurfaceMaterial::new([-0.1, 0.0, 0.0], 0.0, 1.0, [0.0; 3]),
            Err(LightError::InvalidMaterial)
        );
        assert_eq!(
            SurfaceMaterial::new([1.1, 0.0, 0.0], 0.0, 1.0, [0.0; 3]),
            Err(LightError::InvalidMaterial)
        );
        assert_eq!(
            SurfaceMaterial::new([0.5; 3], -0.1, 1.0, [0.0; 3]),
            Err(LightError::InvalidMaterial)
        );
        assert_eq!(
            SurfaceMaterial::new([0.5; 3], 1.1, 1.0, [0.0; 3]),
            Err(LightError::InvalidMaterial)
        );
        assert_eq!(
            SurfaceMaterial::new([0.5; 3], 0.5, 0.5, [0.0; 3]),
            Err(LightError::InvalidMaterial)
        );
        assert_eq!(
            SurfaceMaterial::new([0.5; 3], 0.5, MAX_SHININESS + 1.0, [0.0; 3]),
            Err(LightError::InvalidMaterial)
        );
        assert_eq!(
            SurfaceMaterial::new([0.5; 3], 0.5, 1.0, [0.0, -0.01, 0.0]),
            Err(LightError::InvalidMaterial)
        );
        assert_eq!(
            SurfaceMaterial::new([f32::NAN, 0.0, 0.0], 0.0, 1.0, [0.0; 3]),
            Err(LightError::NonFinite)
        );
        assert_eq!(
            SurfaceMaterial::new([0.0; 3], f32::INFINITY, 1.0, [0.0; 3]),
            Err(LightError::NonFinite)
        );
        assert_eq!(
            SurfaceMaterial::new([0.0; 3], 0.0, f32::NEG_INFINITY, [0.0; 3]),
            Err(LightError::NonFinite)
        );
        assert_eq!(
            SurfaceMaterial::new([0.0; 3], 0.0, 1.0, [f32::INFINITY, 0.0, 0.0]),
            Err(LightError::NonFinite)
        );
    }

    #[test]
    fn point_light_validation_and_canonicalization() {
        let white = [1.0, 1.0, 1.0];
        let point = LightSource::point(Pga3d::point(1.0, 2.0, 3.0).unwrap(), white, 2.0).unwrap();
        match point {
            LightSource::Point {
                position,
                intensity,
                ..
            } => {
                assert_eq!(position.extract_point(1e-6).unwrap(), [1.0, 2.0, 3.0]);
                assert_eq!(intensity, 2.0);
            }
            LightSource::Directional { .. } => panic!("expected point light"),
        }
        let homogeneous = LightSource::point(
            Pga3d::point_homogeneous(2.0, 4.0, 6.0, 2.0).unwrap(),
            white,
            1.0,
        )
        .unwrap();
        match homogeneous {
            LightSource::Point { position, .. } => {
                assert_eq!(position.extract_point(1e-6).unwrap(), [1.0, 2.0, 3.0]);
            }
            LightSource::Directional { .. } => panic!("expected point light"),
        }
        assert!(LightSource::point_at([0.0, 0.0, 0.0], [0.0; 3], 0.0).is_ok());
        assert!(LightSource::point_at([0.0; 3], white, MAX_LIGHT_INTENSITY).is_ok());
        assert_eq!(
            LightSource::point_at([0.0; 3], white, -0.1),
            Err(LightError::InvalidLight)
        );
        assert_eq!(
            LightSource::point_at([0.0; 3], white, MAX_LIGHT_INTENSITY * 2.0),
            Err(LightError::InvalidLight)
        );
        assert_eq!(
            LightSource::point_at([0.0; 3], [1.1, 0.0, 0.0], 1.0),
            Err(LightError::InvalidLight)
        );
        assert_eq!(
            LightSource::point_at([f32::NAN, 0.0, 0.0], white, 1.0),
            Err(LightError::NonFinite)
        );
        assert_eq!(
            LightSource::point_at([0.0; 3], [f32::INFINITY, 0.0, 0.0], 1.0),
            Err(LightError::NonFinite)
        );
        assert_eq!(
            LightSource::point_at([0.0; 3], white, f32::NAN),
            Err(LightError::NonFinite)
        );
        // A plane or zero point is not a light position.
        assert_eq!(
            LightSource::point(Pga3d::plane(0.0, 0.0, 1.0, 0.0).unwrap(), white, 1.0),
            Err(LightError::InvalidLight)
        );
        assert_eq!(
            LightSource::point(
                Pga3d::point_homogeneous(1.0, 0.0, 0.0, 0.0).unwrap(),
                white,
                1.0
            ),
            Err(LightError::InvalidLight)
        );
    }

    #[test]
    fn directional_light_validation_and_canonicalization() {
        let white = [1.0, 1.0, 1.0];
        let directional =
            LightSource::directional_vector([0.0, 3.0, 4.0], [0.5, 0.25, 1.0], 3.0).unwrap();
        match directional {
            LightSource::Directional {
                direction,
                intensity,
                ..
            } => {
                assert!(close3(
                    direction.extract_vector().unwrap(),
                    [0.0, 0.6, 0.8],
                    1e-6
                ));
                assert_eq!(intensity, 3.0);
            }
            LightSource::Point { .. } => panic!("expected directional light"),
        }
        let ideal = Pga3d::point_homogeneous(0.0, 3.0, 4.0, 0.0).unwrap();
        let from_ideal = LightSource::directional(ideal, white, 1.0).unwrap();
        match from_ideal {
            LightSource::Directional { direction, .. } => {
                assert!(close3(
                    direction.extract_vector().unwrap(),
                    [0.0, 0.6, 0.8],
                    1e-6
                ));
            }
            LightSource::Point { .. } => panic!("expected directional light"),
        }
        assert_eq!(
            LightSource::directional_vector([0.0, 0.0, 0.0], white, 1.0),
            Err(LightError::InvalidLight)
        );
        assert_eq!(
            LightSource::directional_vector([f32::NAN, 0.0, 1.0], white, 1.0),
            Err(LightError::NonFinite)
        );
        // A plane with a non-zero offset and a point trivector are not
        // directions.
        assert_eq!(
            LightSource::directional(Pga3d::plane(0.0, 0.0, 1.0, 2.0).unwrap(), white, 1.0),
            Err(LightError::InvalidLight)
        );
        assert_eq!(
            LightSource::directional(Pga3d::point(0.0, 0.0, 1.0).unwrap(), white, 1.0),
            Err(LightError::InvalidLight)
        );
        // Direct enum construction with an unnormalised direction is
        // canonicalised by `validated` / scene construction.
        let raw = LightSource::Directional {
            direction: Pga3d::vector(0.0, 0.0, 5.0).unwrap(),
            color: white,
            intensity: 1.0,
        };
        match raw.validated().unwrap() {
            LightSource::Directional { direction, .. } => {
                assert!(close3(
                    direction.extract_vector().unwrap(),
                    [0.0, 0.0, 1.0],
                    1e-6
                ));
            }
            LightSource::Point { .. } => panic!("expected directional light"),
        }
    }

    #[test]
    fn scene_validation_and_limits() {
        let white = [1.0, 1.0, 1.0];
        let light = LightSource::point_at([0.0, 0.0, 2.0], white, 1.0).unwrap();
        assert!(LightingScene::new(&[], None, [0.0; 3], LightingOptions::default()).is_ok());
        let at_limit = vec![light; MAX_LIGHTS];
        assert!(LightingScene::new(&at_limit, None, [1.0; 3], LightingOptions::default()).is_ok());
        let mut too_many = at_limit;
        too_many.push(light);
        assert_eq!(
            LightingScene::new(&too_many, None, [0.0; 3], LightingOptions::default()),
            Err(LightError::TooManyLights {
                count: MAX_LIGHTS + 1,
                max: MAX_LIGHTS
            })
        );
        assert_eq!(
            LightingScene::new(
                &[light],
                None,
                [f32::NAN, 0.0, 0.0],
                LightingOptions::default()
            ),
            Err(LightError::NonFinite)
        );
        assert_eq!(
            LightingScene::new(
                &[light],
                None,
                [0.0, f32::INFINITY, 0.0],
                LightingOptions::default()
            ),
            Err(LightError::NonFinite)
        );
        assert_eq!(
            LightingScene::new(&[light], None, [-0.1, 0.0, 0.0], LightingOptions::default()),
            Err(LightError::InvalidOptions)
        );
        assert_eq!(
            LightingScene::new(&[light], None, [0.0, 1.1, 0.0], LightingOptions::default()),
            Err(LightError::InvalidOptions)
        );
        let invalid_options = [
            LightingOptions {
                shadow_bias: -0.1,
                ..LightingOptions::default()
            },
            LightingOptions {
                shadow_bias: 1.1,
                ..LightingOptions::default()
            },
            LightingOptions {
                max_shadow_distance: 0.0,
                ..LightingOptions::default()
            },
            LightingOptions {
                max_shadow_distance: -1.0,
                ..LightingOptions::default()
            },
            LightingOptions {
                max_shadow_distance: MAX_SHADOW_DISTANCE_LIMIT * 2.0,
                ..LightingOptions::default()
            },
        ];
        for options in invalid_options {
            assert_eq!(
                LightingScene::new(&[light], None, [0.0; 3], options),
                Err(LightError::InvalidOptions)
            );
        }
        let nan_bias = LightingOptions {
            shadow_bias: f32::NAN,
            ..LightingOptions::default()
        };
        assert_eq!(
            LightingScene::new(&[light], None, [0.0; 3], nan_bias),
            Err(LightError::NonFinite)
        );
        let inf_distance = LightingOptions {
            max_shadow_distance: f32::INFINITY,
            ..LightingOptions::default()
        };
        assert_eq!(
            LightingScene::new(&[light], None, [0.0; 3], inf_distance),
            Err(LightError::NonFinite)
        );
    }

    #[test]
    fn occluder_mesh_validation_and_limits() {
        let white = [1.0, 1.0, 1.0];
        let light = LightSource::point_at([0.0, 0.0, 2.0], white, 1.0).unwrap();
        // Empty occluder mesh is allowed and contributes zero triangles.
        let empty = MeshAsset::new(Vec::new(), Vec::new()).unwrap();
        let empty_scene =
            LightingScene::new(&[light], Some(&empty), [0.0; 3], LightingOptions::default())
                .unwrap();
        assert_eq!(empty_scene.occluder_triangle_count(), 0);

        // Occluder mesh validation.
        let bad_indices = MeshAsset::new(
            vec![
                Vertex3::new([0.0; 3], [0.0; 2]),
                Vertex3::new([1.0, 0.0, 0.0], [0.0; 2]),
            ],
            vec![0, 1],
        )
        .unwrap();
        assert_eq!(
            LightingScene::new(
                &[light],
                Some(&bad_indices),
                [0.0; 3],
                LightingOptions::default()
            ),
            Err(LightError::InvalidGeometry)
        );
        let mut out_of_range = wall_mesh(1.0);
        out_of_range.indices[0] = 99;
        assert_eq!(
            LightingScene::new(
                &[light],
                Some(&out_of_range),
                [0.0; 3],
                LightingOptions::default()
            ),
            Err(LightError::InvalidGeometry)
        );
        let degenerate =
            mesh_from_triangles(&[[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]]);
        assert_eq!(
            LightingScene::new(
                &[light],
                Some(&degenerate),
                [0.0; 3],
                LightingOptions::default()
            ),
            Err(LightError::InvalidGeometry)
        );
        let mut non_finite = wall_mesh(1.0);
        non_finite.vertices[0].position[0] = f32::NAN;
        assert_eq!(
            LightingScene::new(
                &[light],
                Some(&non_finite),
                [0.0; 3],
                LightingOptions::default()
            ),
            Err(LightError::NonFinite)
        );
        let mut too_many_indices = Vec::with_capacity((MAX_OCCLUDER_TRIANGLES + 1) * 3);
        for _ in 0..=MAX_OCCLUDER_TRIANGLES {
            too_many_indices.extend_from_slice(&[0, 1, 2]);
        }
        let too_many = MeshAsset::new(
            vec![
                Vertex3::new([0.0, 0.0, 0.0], [0.0; 2]),
                Vertex3::new([1.0, 0.0, 0.0], [0.0; 2]),
                Vertex3::new([0.0, 1.0, 0.0], [0.0; 2]),
            ],
            too_many_indices,
        )
        .unwrap();
        assert_eq!(
            LightingScene::new(
                &[light],
                Some(&too_many),
                [0.0; 3],
                LightingOptions::default()
            ),
            Err(LightError::TooManyTriangles {
                count: MAX_OCCLUDER_TRIANGLES + 1,
                max: MAX_OCCLUDER_TRIANGLES
            })
        );
    }

    #[test]
    fn raised_limits_accept_reasonable_scene_and_material() {
        let white = [1.0, 1.0, 1.0];
        let light = LightSource::point_at([0.0, 0.0, 2.0], white, 1.0).unwrap();
        let lights = vec![light; 32];
        let mesh = floor_mesh();
        let lighting = LightingScene::new(
            &lights,
            Some(&mesh),
            [0.01, 0.01, 0.01],
            LightingOptions::default(),
        )
        .unwrap();
        let material = SurfaceMaterial {
            albedo: [0.8, 0.2, 0.1],
            specular: 0.3,
            shininess: 2048.0,
            emissive: [0.0, 0.0, 0.0],
        };
        material.validate().unwrap();
        let a = lighting
            .shade_point(&mesh, 0, &material, Some(origin_point()), view_z())
            .unwrap();
        let b = lighting
            .shade_point(&mesh, 0, &material, Some(origin_point()), view_z())
            .unwrap();
        assert_eq!(a, b);
        assert!((0.0..=1.0).contains(&a.n_dot_l));

        let mut probe = LightProbe::default();
        for index in 0..600_u16 {
            let x = (f32::from(index) / 600.0) * 2.0 - 1.0;
            let dir = [x, 0.0, (1.0 - x * x).max(0.0).sqrt()];
            probe
                .push(RadianceSample::new(dir, [0.1, 0.2, 0.3]).unwrap())
                .unwrap();
        }
        assert_eq!(probe.len(), 600);
    }

    #[test]
    fn diffuse_lambert_axis_angle_and_backside() {
        let mesh = floor_mesh();
        let material = matte_material();
        let white = [1.0, 1.0, 1.0];
        // Light on +Z at distance 2: nВ·l = 1, attenuation = 1/5.
        let light = LightSource::point_at([0.0, 0.0, 2.0], white, 1.0).unwrap();
        let lighting = scene(&[light], None, false);
        let sample = lighting
            .shade_point(&mesh, 0, &material, Some(origin_point()), view_z())
            .unwrap();
        assert!(!sample.shadowed);
        assert!(close(sample.n_dot_l, 1.0, 1e-6));
        assert!(close3(
            sample.normal.extract_vector().unwrap(),
            [0.0, 0.0, 1.0],
            1e-6
        ));
        let expected_diffuse = [0.5 * 0.2, 0.25 * 0.2, 0.75 * 0.2];
        assert!(close3(sample.diffuse, expected_diffuse, 1e-6));
        assert!(close3(sample.total, expected_diffuse, 1e-6));
        assert!(close3(sample.specular, [0.0; 3], 0.0));
        assert_eq!(sample.contributions.len(), 1);
        let contribution = sample.contributions[0];
        assert_eq!(contribution.light_index, 0);
        assert_eq!(contribution.attenuation, 0.2);
        assert!(!contribution.shadowed);
        assert!(close(contribution.n_dot_l, 1.0, 1e-6));

        // 60 degrees from the normal at distance 2: cos = 0.5,
        // attenuation = 0.2.
        let tilted =
            LightSource::point_at([2.0 * 0.866_025_4, 0.0, 2.0 * 0.5], white, 1.0).unwrap();
        let tilted_scene = scene(&[tilted], None, false);
        let tilted_sample = tilted_scene
            .shade_point(&mesh, 0, &material, Some(origin_point()), view_z())
            .unwrap();
        assert!(close(tilted_sample.n_dot_l, 0.5, 1e-5));
        let expected = [0.5 * 0.5 * 0.2, 0.25 * 0.5 * 0.2, 0.75 * 0.5 * 0.2];
        assert!(close3(tilted_sample.diffuse, expected, 1e-5));

        // Light below the surface: back-facing -> zero diffuse/specular.
        let below = LightSource::point_at([0.0, 0.0, -2.0], white, 1.0).unwrap();
        let below_scene = scene(&[below], None, false);
        let below_sample = below_scene
            .shade_point(&mesh, 0, &material, Some(origin_point()), view_z())
            .unwrap();
        assert_eq!(below_sample.n_dot_l, 0.0);
        assert!(close3(below_sample.diffuse, [0.0; 3], 0.0));
        assert!(close3(below_sample.specular, [0.0; 3], 0.0));
        assert_eq!(below_sample.contributions[0].n_dot_l, 0.0);
        assert!(!below_sample.contributions[0].shadowed);
    }

    #[test]
    fn directional_light_diffuse_and_backside() {
        let mesh = floor_mesh();
        let material = matte_material();
        let color = [1.0, 0.5, 0.25];
        // Travels along -Z, so L = +Z.
        let light = LightSource::directional_vector([0.0, 0.0, -1.0], color, 0.75).unwrap();
        let lighting = scene(&[light], None, false);
        let sample = lighting
            .shade_point(&mesh, 0, &material, Some(origin_point()), view_z())
            .unwrap();
        assert!(close(sample.n_dot_l, 1.0, 1e-6));
        assert_eq!(sample.contributions[0].attenuation, 1.0);
        let expected = [
            0.5 * color[0] * 0.75,
            0.25 * color[1] * 0.75,
            0.75 * color[2] * 0.75,
        ];
        assert!(close3(sample.diffuse, expected, 1e-6));
        assert!(close3(sample.total, expected, 1e-6));

        // Travels along +Z, so L = -Z -> backside.
        let reverse = LightSource::directional_vector([0.0, 0.0, 1.0], color, 0.75).unwrap();
        let reverse_scene = scene(&[reverse], None, false);
        let reverse_sample = reverse_scene
            .shade_point(&mesh, 0, &material, Some(origin_point()), view_z())
            .unwrap();
        assert_eq!(reverse_sample.n_dot_l, 0.0);
        assert!(close3(reverse_sample.diffuse, [0.0; 3], 0.0));

        // Zero intensity gives zero contribution and still reports the cosine.
        let off = LightSource::directional_vector([0.0, 0.0, -1.0], color, 0.0).unwrap();
        let off_scene = scene(&[off], None, false);
        let off_sample = off_scene
            .shade_point(&mesh, 0, &material, Some(origin_point()), view_z())
            .unwrap();
        assert!(close(off_sample.n_dot_l, 1.0, 1e-6));
        assert!(close3(off_sample.diffuse, [0.0; 3], 0.0));
        assert!(close3(off_sample.specular, [0.0; 3], 0.0));
    }

    #[test]
    fn multiple_lights_sum_in_source_order() {
        let mesh = floor_mesh();
        let material = matte_material();
        let light_a = LightSource::point_at([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], 0.5).unwrap();
        let light_b =
            LightSource::directional_vector([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], 0.25).unwrap();
        let lighting = scene(&[light_a, light_b], None, false);
        let sample = lighting
            .shade_point(&mesh, 0, &material, Some(origin_point()), view_z())
            .unwrap();
        assert_eq!(sample.contributions.len(), 2);
        assert_eq!(sample.contributions[0].light_index, 0);
        assert_eq!(sample.contributions[1].light_index, 1);
        assert!(close(sample.contributions[0].attenuation, 0.5, 1e-6));
        assert_eq!(sample.contributions[1].attenuation, 1.0);
        let expected_0 = [
            0.5 * 1.0 * 0.5 * 0.5,
            0.25 * 0.0 * 0.5 * 0.5,
            0.75 * 0.0 * 0.5 * 0.5,
        ];
        let expected_1 = [0.0, 0.25 * 1.0 * 0.25, 0.0];
        assert!(close3(sample.contributions[0].diffuse, expected_0, 1e-6));
        assert!(close3(sample.contributions[1].diffuse, expected_1, 1e-6));
        let expected = [
            expected_0[0] + expected_1[0],
            expected_0[1] + expected_1[1],
            expected_0[2] + expected_1[2],
        ];
        assert!(close3(sample.diffuse, expected, 1e-6));
        assert!(close3(sample.total, expected, 1e-6));
        assert!(close(sample.n_dot_l, 1.0, 1e-6));

        // Swapping source order swaps deterministic contribution indices.
        let swapped = scene(&[light_b, light_a], None, false);
        let swapped_sample = swapped
            .shade_point(&mesh, 0, &material, Some(origin_point()), view_z())
            .unwrap();
        assert!(close3(
            swapped_sample.contributions[0].diffuse,
            expected_1,
            1e-6
        ));
        assert!(close3(
            swapped_sample.contributions[1].diffuse,
            expected_0,
            1e-6
        ));
        assert!(close3(swapped_sample.total, expected, 1e-6));
    }

    #[test]
    fn point_attenuation_known_distances_and_coincident() {
        assert_eq!(point_attenuation(0.0).unwrap(), 1.0);
        assert!(close(point_attenuation(1.0).unwrap(), 0.5, 1e-7));
        assert!(close(point_attenuation(2.0).unwrap(), 0.2, 1e-7));
        assert!(close(point_attenuation(3.0).unwrap(), 0.1, 1e-7));
        assert_eq!(point_attenuation(-1.0), Err(LightError::InvalidOptions));
        assert_eq!(point_attenuation(f32::NAN), Err(LightError::NonFinite));
        assert_eq!(point_attenuation(f32::INFINITY), Err(LightError::NonFinite));

        let mesh = floor_mesh();
        let material = matte_material();
        let white = [1.0, 1.0, 1.0];
        let lighting = scene(
            &[
                LightSource::point_at([0.0, 0.0, 1.0], white, 1.0).unwrap(),
                LightSource::point_at([0.0, 0.0, 2.0], white, 1.0).unwrap(),
                // Coincident with the shaded point: zero contribution.
                LightSource::point_at([0.0, 0.0, 0.0], white, 1.0).unwrap(),
            ],
            None,
            false,
        );
        let sample = lighting
            .shade_point(&mesh, 0, &material, Some(origin_point()), view_z())
            .unwrap();
        assert!(close(sample.contributions[0].attenuation, 0.5, 1e-6));
        assert!(close(sample.contributions[1].attenuation, 0.2, 1e-6));
        assert_eq!(sample.contributions[2].attenuation, 0.0);
        assert_eq!(sample.contributions[2].n_dot_l, 0.0);
        assert!(close3(sample.contributions[2].diffuse, [0.0; 3], 0.0));
        assert!(close3(
            sample.contributions[0].diffuse,
            [0.25, 0.125, 0.375],
            1e-6
        ));
        assert!(close3(
            sample.contributions[1].diffuse,
            [0.1, 0.05, 0.15],
            1e-6
        ));
        assert_eq!(sample.contributions[2].light_index, 2);
    }

    #[test]
    fn specular_blinn_phong_maximum_falloff_and_mirror() {
        let mesh = floor_mesh();
        let white = [1.0, 1.0, 1.0];
        let material = SurfaceMaterial::new([0.0; 3], 0.5, 16.0, [0.0; 3]).unwrap();
        // Normal incidence: L = V = n -> H = n -> cos_h = 1.
        let light = LightSource::point_at([0.0, 0.0, 1.0], white, 1.0).unwrap();
        let lighting = scene(&[light], None, false);
        let sample = lighting
            .shade_point(&mesh, 0, &material, Some(origin_point()), view_z())
            .unwrap();
        let max_spec = 0.5 * 1.0 * 0.5;
        assert!(close3(sample.diffuse, [0.0; 3], 0.0));
        assert!(close3(
            sample.specular,
            [max_spec, max_spec, max_spec],
            1e-6
        ));
        assert!(close3(sample.total, [max_spec, max_spec, max_spec], 1e-6));

        // Symmetric incidence/reflection around +Z (45 degrees each side):
        // L + V is parallel to +Z, so the mirror lobe is maximal too.
        let s = FRAC_1_SQRT_2;
        let symmetric_light = LightSource::point_at([s, 0.0, s], white, 1.0).unwrap();
        let symmetric_scene = scene(&[symmetric_light], None, false);
        let view_left = Pga3d::vector(-s, 0.0, s).unwrap();
        let symmetric_sample = symmetric_scene
            .shade_point(&mesh, 0, &material, Some(origin_point()), view_left)
            .unwrap();
        assert!(close(symmetric_sample.n_dot_l, s, 1e-6));
        assert!(close3(
            symmetric_sample.specular,
            [max_spec, max_spec, max_spec],
            1e-5
        ));

        // Off-specular geometry: light 60 degrees off normal, view along +Z.
        let off_angle = LightSource::point_at([0.866_025_4, 0.0, 0.5], white, 1.0).unwrap();
        let off_scene = scene(&[off_angle], None, false);
        let off_sample = off_scene
            .shade_point(&mesh, 0, &material, Some(origin_point()), view_z())
            .unwrap();
        // H is 30 degrees off the normal: cos_h = cos(30 deg).
        let cos_h = 0.866_025_4_f32;
        let expected_off = 0.5 * 0.5 * cos_h.powi(16);
        assert!(off_sample.specular[0] < max_spec);
        assert!(close(off_sample.specular[0], expected_off, 1e-5));

        // Higher shininess sharpens the same off-specular lobe.
        let sharp_material = SurfaceMaterial::new([0.0; 3], 0.5, 64.0, [0.0; 3]).unwrap();
        let sharp = off_scene
            .shade_point(&mesh, 0, &sharp_material, Some(origin_point()), view_z())
            .unwrap();
        assert!(sharp.specular[0] < off_sample.specular[0]);

        // Specular coefficient zero disables the specular term.
        let no_spec = SurfaceMaterial::new([0.0; 3], 0.0, 16.0, [0.0; 3]).unwrap();
        let no_spec_sample = lighting
            .shade_point(&mesh, 0, &no_spec, Some(origin_point()), view_z())
            .unwrap();
        assert!(close3(no_spec_sample.specular, [0.0; 3], 0.0));

        // Light behind the surface gives no specular even if L + V is nonzero.
        let behind = LightSource::point_at([0.5, 0.0, -0.866_025_4], white, 1.0).unwrap();
        let behind_scene = scene(&[behind], None, false);
        let behind_sample = behind_scene
            .shade_point(&mesh, 0, &material, Some(origin_point()), view_z())
            .unwrap();
        assert_eq!(behind_sample.n_dot_l, 0.0);
        assert!(close3(behind_sample.specular, [0.0; 3], 0.0));

        // Degenerate half-vector: L = -V (light directly opposite view),
        // with the two-sided normal still facing the viewer's side check.
        // Use view from +Z and a directional light travelling +Z from +Z side?
        // L = -V = -Z is backside here (n_dot_l = 0), but exercise a tilted
        // normal with L exactly opposite V: no panic and zero specular.
        let opposite = LightSource::directional_vector([0.0, 0.0, 1.0], white, 1.0).unwrap();
        let opposite_scene = scene(&[opposite], None, false);
        let opposite_sample = opposite_scene
            .shade_point(&mesh, 0, &material, Some(origin_point()), view_z())
            .unwrap();
        assert!(close3(opposite_sample.specular, [0.0; 3], 0.0));

        // Specular energy is bounded by specular * color * intensity * attenuation.
        for value in sample.specular {
            assert!(value <= max_spec + 1e-6);
        }
        assert!(off_sample.specular[0] <= max_spec);
    }

    #[test]
    fn emissive_ambient_and_hdr_policy() {
        let mesh = floor_mesh();
        let material = SurfaceMaterial::new([0.5, 0.5, 0.5], 0.0, 32.0, [0.1, 0.2, 0.3]).unwrap();
        let lighting =
            LightingScene::new(&[], None, [0.2, 0.4, 0.6], LightingOptions::default()).unwrap();
        let sample = lighting
            .shade_point(&mesh, 0, &material, Some(origin_point()), view_z())
            .unwrap();
        assert!(close3(sample.ambient, [0.1, 0.2, 0.3], 1e-6));
        assert!(close3(sample.emissive, [0.1, 0.2, 0.3], 1e-6));
        assert!(close3(sample.diffuse, [0.0; 3], 0.0));
        assert!(close3(sample.specular, [0.0; 3], 0.0));
        assert!(close3(sample.total, [0.2, 0.4, 0.6], 1e-6));
        assert!(sample.contributions.is_empty());
        assert!(!sample.shadowed);
        assert_eq!(sample.n_dot_l, 0.0);

        // HDR: four full-intensity directional lights with albedo 1 and
        // emissive/ambient push the total well above 1; values are not clamped.
        let bright_material = SurfaceMaterial::new([1.0; 3], 0.0, 32.0, [1.0; 3]).unwrap();
        let light = LightSource::directional_vector([0.0, 0.0, -1.0], [1.0; 3], 1.0).unwrap();
        let bright_scene =
            LightingScene::new(&[light; 4], None, [1.0; 3], LightingOptions::default()).unwrap();
        let bright = bright_scene
            .shade_point(&mesh, 0, &bright_material, Some(origin_point()), view_z())
            .unwrap();
        assert!(close3(bright.diffuse, [4.0; 3], 1e-5));
        assert!(close3(bright.total, [6.0; 3], 1e-5));
        assert!(bright.total[0] > 1.0);
    }

    #[test]
    fn shadows_wall_absence_and_side_placement() {
        let mesh = floor_mesh();
        let material = matte_material();
        let light = LightSource::point_at([0.0, 0.0, 2.0], [1.0; 3], 1.0).unwrap();
        let wall = wall_mesh(1.0);

        let expected_diffuse = [0.1, 0.05, 0.15];
        // No occluder: lit.
        let open = scene(&[light], None, true);
        let open_sample = open
            .shade_point(&mesh, 0, &material, Some(origin_point()), view_z())
            .unwrap();
        assert!(!open_sample.shadowed);
        assert!(close3(open_sample.diffuse, expected_diffuse, 1e-5));
        assert!(close3(open_sample.total, expected_diffuse, 1e-5));

        // Wall between light and surface: shadowed, zero diffuse/specular.
        let blocked = scene(&[light], Some(&wall), true);
        let blocked_sample = blocked
            .shade_point(&mesh, 0, &material, Some(origin_point()), view_z())
            .unwrap();
        assert!(blocked_sample.shadowed);
        assert!(blocked_sample.contributions[0].shadowed);
        assert!(close(blocked_sample.contributions[0].n_dot_l, 1.0, 1e-6));
        assert!(close3(blocked_sample.diffuse, [0.0; 3], 0.0));
        assert!(close3(blocked_sample.specular, [0.0; 3], 0.0));
        assert!(close3(blocked_sample.total, [0.0; 3], 0.0));
        assert_eq!(blocked_sample.n_dot_l, 0.0);

        // shadows = false disables occlusion.
        let no_shadows = scene(&[light], Some(&wall), false);
        let no_shadows_sample = no_shadows
            .shade_point(&mesh, 0, &material, Some(origin_point()), view_z())
            .unwrap();
        assert!(!no_shadows_sample.shadowed);
        assert!(close3(no_shadows_sample.diffuse, expected_diffuse, 1e-5));

        // Wall behind the surface: no shadow.
        let behind = scene(&[light], Some(&wall_mesh(-1.0)), true);
        let behind_sample = behind
            .shade_point(&mesh, 0, &material, Some(origin_point()), view_z())
            .unwrap();
        assert!(!behind_sample.shadowed);
        assert!(close3(behind_sample.diffuse, expected_diffuse, 1e-5));

        // Wall beside the light ray: barycentric test rejects it.
        let side_wall =
            mesh_from_triangles(&[[[2.0, -10.0, 1.0], [10.0, -10.0, 1.0], [6.0, 10.0, 1.0]]]);
        let side = scene(&[light], Some(&side_wall), true);
        let side_sample = side
            .shade_point(&mesh, 0, &material, Some(origin_point()), view_z())
            .unwrap();
        assert!(!side_sample.shadowed);
        assert!(close3(side_sample.diffuse, expected_diffuse, 1e-5));

        // Occluder exactly the same mesh as the surface: epsilon/bias avoids
        // self-shadowing.
        let self_occluding = scene(&[light], Some(&mesh), true);
        let self_sample = self_occluding
            .shade_point(&mesh, 0, &material, Some(origin_point()), view_z())
            .unwrap();
        assert!(!self_sample.shadowed);
        assert!(close3(self_sample.diffuse, expected_diffuse, 1e-5));
        // Even with zero bias the endpoint parameter epsilon avoids a hit at
        // the surface plane.
        let zero_bias = LightingScene::new(
            &[light],
            Some(&mesh),
            [0.0; 3],
            LightingOptions {
                shadows: true,
                shadow_bias: 0.0,
                ..LightingOptions::default()
            },
        )
        .unwrap();
        let zero_bias_sample = zero_bias
            .shade_point(&mesh, 0, &material, Some(origin_point()), view_z())
            .unwrap();
        assert!(!zero_bias_sample.shadowed);
        assert!(close3(zero_bias_sample.diffuse, expected_diffuse, 1e-5));
    }

    #[test]
    fn directional_shadows_and_distance_limit() {
        let mesh = floor_mesh();
        let material = matte_material();
        // Travels -Z, so L = +Z.
        let light = LightSource::directional_vector([0.0, 0.0, -1.0], [1.0; 3], 1.0).unwrap();
        let wall = wall_mesh(1.0);
        let blocked = scene(&[light], Some(&wall), true);
        let blocked_sample = blocked
            .shade_point(&mesh, 0, &material, Some(origin_point()), view_z())
            .unwrap();
        assert!(blocked_sample.shadowed);
        assert!(close3(blocked_sample.diffuse, [0.0; 3], 0.0));
        assert!(close3(blocked_sample.total, [0.0; 3], 0.0));

        // The same wall beyond max_shadow_distance does not shadow.
        let limited = LightingScene::new(
            &[light],
            Some(&wall),
            [0.0; 3],
            LightingOptions {
                shadows: true,
                max_shadow_distance: 0.5,
                ..LightingOptions::default()
            },
        )
        .unwrap();
        let limited_sample = limited
            .shade_point(&mesh, 0, &material, Some(origin_point()), view_z())
            .unwrap();
        assert!(!limited_sample.shadowed);
        assert!(close3(limited_sample.diffuse, [0.5, 0.25, 0.75], 1e-5));
    }

    #[test]
    fn inclined_plane_and_two_sided_normal_orientation() {
        // Plane x + z = 0 with normal n = (1/sqrt2, 0, 1/sqrt2).
        let mesh = mesh_from_triangles(&[[[0.0, 0.0, 0.0], [1.0, 0.0, -1.0], [0.0, 1.0, 0.0]]]);
        let material = matte_material();
        let n = Pga3d::vector(FRAC_1_SQRT_2, 0.0, FRAC_1_SQRT_2).unwrap();
        let distance = 2.0f32;
        let light_pos = [distance * FRAC_1_SQRT_2, 0.0, distance * FRAC_1_SQRT_2];
        let light = LightSource::point_at(light_pos, [1.0; 3], 1.0).unwrap();
        let lighting = scene(&[light], None, false);
        let sample = lighting
            .shade_point(&mesh, 0, &material, Some(origin_point()), n)
            .unwrap();
        assert!(close(sample.n_dot_l, 1.0, 1e-5));
        let expected = [0.5 * 0.2, 0.25 * 0.2, 0.75 * 0.2];
        assert!(close3(sample.diffuse, expected, 1e-5));
        assert!(close3(
            sample.normal.extract_vector().unwrap(),
            [FRAC_1_SQRT_2, 0.0, FRAC_1_SQRT_2],
            1e-5
        ));

        // Viewing from the back side flips the normal toward the observer.
        let back_view = n.neg();
        let light_back = LightSource::point_at(
            [-distance * FRAC_1_SQRT_2, 0.0, -distance * FRAC_1_SQRT_2],
            [1.0; 3],
            1.0,
        )
        .unwrap();
        let back_scene = scene(&[light_back], None, false);
        let back_sample = back_scene
            .shade_point(&mesh, 0, &material, Some(origin_point()), back_view)
            .unwrap();
        assert!(close(back_sample.n_dot_l, 1.0, 1e-5));
        assert!(close3(back_sample.diffuse, expected, 1e-5));
        assert!(close3(
            back_sample.normal.extract_vector().unwrap(),
            [-FRAC_1_SQRT_2, 0.0, -FRAC_1_SQRT_2],
            1e-5
        ));

        // Same back-side light with the front-side normal is unlit.
        let front_scene = scene(&[light_back], None, false);
        let front_sample = front_scene
            .shade_point(&mesh, 0, &material, Some(origin_point()), n)
            .unwrap();
        assert_eq!(front_sample.n_dot_l, 0.0);
        assert!(close3(front_sample.diffuse, [0.0; 3], 0.0));
    }

    #[test]
    fn barycentric_centroid_and_world_pos_validation() {
        let mesh = floor_mesh();
        let material = matte_material();
        let light = LightSource::point_at([0.0, 0.0, 2.0], [1.0; 3], 1.0).unwrap();
        let lighting = scene(&[light], None, false);
        let centroid = lighting
            .shade_centroid(&mesh, 0, &material, view_z())
            .unwrap();
        let none = lighting
            .shade_point(&mesh, 0, &material, None, view_z())
            .unwrap();
        assert_eq!(centroid, none);
        let barycentric = lighting
            .shade_triangle(&mesh, 0, &material, [1.0 / 3.0; 3], view_z())
            .unwrap();
        assert!(close3(barycentric.total, centroid.total, 1e-5));

        // Vertex A = (-1, -1, 0) far from the light: weaker than centroid.
        let vertex = lighting
            .shade_triangle(&mesh, 0, &material, [1.0, 0.0, 0.0], view_z())
            .unwrap();
        assert!(vertex.diffuse[0] < centroid.diffuse[0]);
        assert!(vertex.contributions[0].attenuation < centroid.contributions[0].attenuation);

        // Barycentric validation.
        assert_eq!(
            lighting.shade_triangle(&mesh, 0, &material, [0.5, 0.5, 0.5], view_z()),
            Err(LightError::InvalidBarycentric)
        );
        assert_eq!(
            lighting.shade_triangle(&mesh, 0, &material, [-0.1, 0.6, 0.5], view_z()),
            Err(LightError::InvalidBarycentric)
        );
        assert_eq!(
            lighting.shade_triangle(&mesh, 0, &material, [f32::NAN, 0.0, 1.0], view_z()),
            Err(LightError::NonFinite)
        );

        // World position must be a canonical point on the triangle plane.
        let off_plane = Pga3d::point(0.0, 0.0, 0.5).unwrap();
        assert_eq!(
            lighting.shade_point(&mesh, 0, &material, Some(off_plane), view_z()),
            Err(LightError::InvalidGeometry)
        );
        assert_eq!(
            lighting.shade_point(
                &mesh,
                0,
                &material,
                Some(Pga3d::vector(0.0, 0.0, 0.0).unwrap()),
                view_z()
            ),
            Err(LightError::InvalidGeometry)
        );
        assert_eq!(
            lighting.shade_point(
                &mesh,
                0,
                &material,
                Some(Pga3d::point(0.0, 0.0, 0.0).unwrap()),
                Pga3d::plane(0.0, 0.0, 1.0, 2.0).unwrap()
            ),
            Err(LightError::InvalidView)
        );
    }

    #[test]
    fn shading_error_paths() {
        let mesh = floor_mesh();
        let material = matte_material();
        let light = LightSource::point_at([0.0, 0.0, 2.0], [1.0; 3], 1.0).unwrap();
        let lighting = scene(&[light], None, false);

        // Invalid triangle index.
        assert_eq!(
            lighting.shade_point(&mesh, 1, &material, Some(origin_point()), view_z()),
            Err(LightError::InvalidTriangleIndex { index: 1, count: 1 })
        );
        // Non-multiple-of-three index list.
        let mut ragged = MeshAsset::new(
            vec![
                Vertex3::new([0.0, 0.0, 0.0], [0.0; 2]),
                Vertex3::new([1.0, 0.0, 0.0], [0.0; 2]),
                Vertex3::new([0.0, 1.0, 0.0], [0.0; 2]),
            ],
            vec![0, 1, 2],
        )
        .unwrap();
        ragged.indices.pop();
        assert_eq!(
            lighting.shade_point(&ragged, 0, &material, Some(origin_point()), view_z()),
            Err(LightError::InvalidGeometry)
        );
        // Degenerate surface triangle.
        let degenerate =
            mesh_from_triangles(&[[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]]);
        assert_eq!(
            lighting.shade_point(&degenerate, 0, &material, Some(origin_point()), view_z()),
            Err(LightError::InvalidGeometry)
        );
        // Broken surface index.
        let mut broken = mesh.clone();
        broken.indices[1] = 42;
        assert_eq!(
            lighting.shade_point(&broken, 0, &material, Some(origin_point()), view_z()),
            Err(LightError::InvalidGeometry)
        );
        // Non-finite surface vertex.
        let mut non_finite = mesh.clone();
        non_finite.vertices[0].position[1] = f32::INFINITY;
        assert_eq!(
            lighting.shade_point(&non_finite, 0, &material, Some(origin_point()), view_z()),
            Err(LightError::NonFinite)
        );

        // Material and view validation.
        let bad_material = SurfaceMaterial {
            albedo: [2.0, 0.0, 0.0],
            ..SurfaceMaterial::default()
        };
        assert_eq!(
            lighting.shade_point(&mesh, 0, &bad_material, Some(origin_point()), view_z()),
            Err(LightError::InvalidMaterial)
        );
        assert_eq!(
            lighting.shade_point(
                &mesh,
                0,
                &material,
                Some(origin_point()),
                Pga3d::vector(0.0, 0.0, 0.0).unwrap()
            ),
            Err(LightError::InvalidView)
        );
        assert_eq!(
            lighting.shade_point(
                &mesh,
                0,
                &material,
                Some(origin_point()),
                Pga3d::point_homogeneous(0.0, 0.0, 0.0, 0.0).unwrap()
            ),
            Err(LightError::InvalidView)
        );

        // Huge point-light displacement overflows the f32 distance.
        let far_light = LightSource::point_at([3.0e38, 3.0e38, 3.0e38], [1.0; 3], 1.0).unwrap();
        let far_scene = scene(&[far_light], None, false);
        assert_eq!(
            far_scene.shade_point(&mesh, 0, &material, Some(origin_point()), view_z()),
            Err(LightError::NumericOverflow)
        );
    }

    #[test]
    fn determinism_and_error_traits() {
        let mesh = floor_mesh();
        let material = matte_material();
        let light = LightSource::point_at([0.0, 0.0, 2.0], [1.0; 3], 1.0).unwrap();
        let wall = wall_mesh(1.0);
        let first = LightingScene::new(
            &[light],
            Some(&wall),
            [0.1, 0.2, 0.3],
            LightingOptions::default(),
        )
        .unwrap();
        let second = LightingScene::new(
            &[light],
            Some(&wall),
            [0.1, 0.2, 0.3],
            LightingOptions::default(),
        )
        .unwrap();
        assert_eq!(first, second);
        assert_eq!(first.occluder_triangle_count(), 1);
        assert_eq!(first.lights().len(), 1);
        assert_eq!(first.ambient(), [0.1, 0.2, 0.3]);
        assert_eq!(first.options(), LightingOptions::default());
        let sample_a = first
            .shade_point(&mesh, 0, &material, Some(origin_point()), view_z())
            .unwrap();
        let sample_b = second
            .shade_point(&mesh, 0, &material, Some(origin_point()), view_z())
            .unwrap();
        assert_eq!(sample_a, sample_b);

        assert_error_trait::<LightError>();
        let messages = [
            LightError::NonFinite,
            LightError::NumericOverflow,
            LightError::InvalidMaterial,
            LightError::InvalidLight,
            LightError::InvalidGeometry,
            LightError::InvalidOptions,
            LightError::InvalidView,
            LightError::InvalidBarycentric,
            LightError::InvalidTriangleIndex { index: 1, count: 0 },
            LightError::TooManyLights {
                count: MAX_LIGHTS + 1,
                max: MAX_LIGHTS,
            },
            LightError::TooManyTriangles {
                count: MAX_OCCLUDER_TRIANGLES + 1,
                max: MAX_OCCLUDER_TRIANGLES,
            },
            LightError::AllocationFailed,
            LightError::Ga(GaError::DegenerateNorm),
        ];
        for error in messages {
            let text = error.to_string();
            assert!(!text.is_empty());
            if matches!(error, LightError::Ga(_)) {
                assert!(error.source().is_some());
            } else {
                assert!(error.source().is_none());
            }
        }
        assert!(LightError::NonFinite
            .to_string()
            .contains("NaN or infinity"));
    }

    #[test]
    fn specular_energy_bounds_and_default_material() {
        let mesh = floor_mesh();
        let light = LightSource::point_at([0.0, 0.0, 2.0], [1.0; 3], 1.0).unwrap();
        let lighting = scene(&[light], None, false);
        let sample = lighting
            .shade_point(
                &mesh,
                0,
                &SurfaceMaterial::default(),
                Some(origin_point()),
                view_z(),
            )
            .unwrap();
        // Default material: albedo 0.8, specular 0.2, shininess 32.
        let max_spec = 0.2 * 0.2; // coefficient * attenuation
        for value in sample.specular {
            assert!(value <= max_spec + 1e-6);
        }
        assert!(sample.total[0] >= 0.8 * 0.2);
    }
    fn point_light() -> LightSource {
        LightSource::point_at([0.0, 0.0, 2.0], [1.0; 3], 1.0).unwrap()
    }

    fn sun_light() -> LightSource {
        LightSource::directional_vector([0.0, 0.0, -1.0], [1.0; 3], 1.0).unwrap()
    }

    fn shadow_sphere(center: [f32; 3], radius: f32) -> SphereOccluder {
        SphereOccluder::new(center, radius).unwrap()
    }

    /// Matte albedo `[0.5, 0.25, 0.75]` without specular.
    fn glossy_material() -> SurfaceMaterial {
        SurfaceMaterial::new([0.5, 0.25, 0.75], 0.8, 32.0, [0.0, 0.0, 0.0]).unwrap()
    }

    /// Shades the floor triangle centroid at the origin.
    fn shade_origin(scene: &LightingScene, material: &SurfaceMaterial) -> ShadingSample {
        let mesh = floor_mesh();
        let sample = scene.shade_point(&mesh, 0, material, Some(origin_point()), view_z());
        sample.unwrap()
    }

    #[test]
    fn sphere_occluder_blocks_point_light_diffuse_and_specular() {
        let material = glossy_material();
        let open = LightingScene::new_with_spheres(
            &[point_light()],
            None,
            &[],
            [0.0; 3],
            LightingOptions::default(),
        )
        .unwrap();
        let lit = shade_origin(&open, &material);
        assert!(!lit.shadowed);
        assert!(close3(lit.diffuse, [0.1, 0.05, 0.15], 1e-5));
        assert!(close3(lit.specular, [0.16; 3], 1e-5));
        assert!(close3(lit.total, [0.26, 0.21, 0.31], 1e-5));

        let spheres = [shadow_sphere([0.0, 0.0, 1.0], 0.5)];
        let blocked = open.with_sphere_occluders(&spheres).unwrap();
        let shadowed = shade_origin(&blocked, &material);
        assert!(shadowed.shadowed);
        assert!(shadowed.contributions[0].shadowed);
        assert!(close(shadowed.contributions[0].n_dot_l, 1.0, 1e-6));
        assert!(close3(shadowed.diffuse, [0.0; 3], 0.0));
        assert!(close3(shadowed.specular, [0.0; 3], 0.0));
        assert!(close3(shadowed.total, [0.0; 3], 0.0));
        assert_eq!(shadowed.n_dot_l, 0.0);
        assert_eq!(blocked.sphere_occluder_count(), 1);
        let stored = blocked.sphere_occluders()[0];
        assert_eq!(stored.center(), [0.0, 0.0, 1.0]);
        assert!(close(stored.radius(), 0.5, 0.0));
    }

    #[test]
    fn sphere_occluder_placement_matrix_point_and_directional() {
        let material = matte_material();
        let placements = [
            ([0.0f32, 0.0, -1.0], 0.5f32, false), // behind the surface
            ([0.0, 0.0, -0.5], 0.5, false),       // touching the receiver from behind
            ([2.0, 0.0, 1.0], 0.5, false),        // beside the shadow ray
            ([0.0, 0.0, 1.0], 0.5, true),         // between the light and the surface
            ([0.0, 0.0, 0.1], 1.0, true),         // contains the receiver
        ];
        for (center, radius, expected) in placements {
            let spheres = [shadow_sphere(center, radius)];
            let lighting = LightingScene::new_with_spheres(
                &[point_light()],
                None,
                &spheres,
                [0.0; 3],
                LightingOptions::default(),
            )
            .unwrap();
            let sample = shade_origin(&lighting, &material);
            assert_eq!(sample.shadowed, expected, "point center={center:?}");
            assert_eq!(sample.contributions[0].shadowed, expected);
        }

        // Directional light: `max_shadow_distance` bounds the shadow ray.
        let spheres = [shadow_sphere([0.0, 0.0, 1.0], 0.3)];
        let unlimited = LightingScene::new_with_spheres(
            &[sun_light()],
            None,
            &spheres,
            [0.0; 3],
            LightingOptions::default(),
        )
        .unwrap();
        assert!(shade_origin(&unlimited, &material).shadowed);

        let options = LightingOptions {
            max_shadow_distance: 0.5,
            ..LightingOptions::default()
        };
        let limited =
            LightingScene::new_with_spheres(&[sun_light()], None, &spheres, [0.0; 3], options)
                .unwrap();
        let limited_sample = shade_origin(&limited, &material);
        assert!(!limited_sample.shadowed);
        assert!(close3(limited_sample.diffuse, [0.5, 0.25, 0.75], 1e-5));
    }

    #[test]
    fn sphere_occluder_tangency_and_near_miss_boundaries() {
        let material = matte_material();
        let cases = [
            ([0.0f32, 0.999, 1.0], true), // penetrates the shadow ray
            ([0.0, 1.0, 1.0], true),      // exact tangency counts as blocking
            ([0.0, 1.001, 1.0], false),   // clears the shadow ray
        ];
        for (center, expected) in cases {
            let spheres = [shadow_sphere(center, 1.0)];
            let lighting = LightingScene::new_with_spheres(
                &[point_light()],
                None,
                &spheres,
                [0.0; 3],
                LightingOptions::default(),
            )
            .unwrap();
            let sample = shade_origin(&lighting, &material);
            assert_eq!(sample.shadowed, expected, "center={center:?}");
        }
    }

    #[test]
    fn sphere_and_triangle_occluders_parity() {
        let material = matte_material();
        let options = LightingOptions::default();
        let blocking_sphere = [shadow_sphere([0.0, 0.0, 1.0], 0.5)];
        let behind_sphere = [shadow_sphere([0.0, 0.0, -1.0], 0.5)];
        let beside_sphere = [shadow_sphere([2.0, 0.0, 1.0], 0.5)];
        let wall = wall_mesh(1.0);
        let wall_behind = wall_mesh(-1.0);
        let side_wall =
            mesh_from_triangles(&[[[2.0, -10.0, 1.0], [10.0, -10.0, 1.0], [6.0, 10.0, 1.0]]]);

        let cases = [
            (&blocking_sphere[..], Some(&wall), true),
            (&behind_sphere[..], Some(&wall_behind), false),
            (&beside_sphere[..], Some(&side_wall), false),
        ];
        for (spheres, mesh, expected) in cases {
            let sphere_scene =
                LightingScene::new_with_spheres(&[point_light()], None, spheres, [0.0; 3], options)
                    .unwrap();
            let mesh_scene = LightingScene::new(&[point_light()], mesh, [0.0; 3], options).unwrap();
            let sphere_sample = shade_origin(&sphere_scene, &material);
            let mesh_sample = shade_origin(&mesh_scene, &material);
            assert_eq!(sphere_sample.shadowed, expected);
            assert_eq!(mesh_sample.shadowed, expected);
            assert!(close3(sphere_sample.diffuse, mesh_sample.diffuse, 1e-6));
            assert!(close3(sphere_sample.specular, mesh_sample.specular, 1e-6));
            assert!(close3(sphere_sample.total, mesh_sample.total, 1e-6));
        }
    }

    #[test]
    fn sphere_and_triangle_occluders_combine() {
        let material = matte_material();
        let options = LightingOptions::default();
        let non_blocking = [shadow_sphere([2.0, 0.0, 1.0], 0.5)];
        let blocking = [shadow_sphere([0.0, 0.0, 1.0], 0.5)];
        let wall = wall_mesh(1.0);

        let mixed = LightingScene::new_with_spheres(
            &[point_light()],
            Some(&wall),
            &non_blocking,
            [0.0; 3],
            options,
        )
        .unwrap();
        assert!(shade_origin(&mixed, &material).shadowed);
        assert_eq!(mixed.occluder_triangle_count(), 1);
        assert_eq!(mixed.sphere_occluder_count(), 1);

        let both = LightingScene::new_with_spheres(
            &[point_light()],
            Some(&wall),
            &blocking,
            [0.0; 3],
            options,
        )
        .unwrap();
        let sample = shade_origin(&both, &material);
        assert!(sample.shadowed);
        assert_eq!(sample.contributions.len(), 1);

        let lit = LightingScene::new_with_spheres(
            &[point_light()],
            None,
            &non_blocking,
            [0.0; 3],
            options,
        )
        .unwrap();
        assert!(!shade_origin(&lit, &material).shadowed);
    }

    #[test]
    fn sphere_occluder_ignored_when_shadows_disabled() {
        let material = matte_material();
        let spheres = [shadow_sphere([0.0, 0.0, 1.0], 0.5)];
        let options = LightingOptions {
            shadows: false,
            ..LightingOptions::default()
        };
        let lighting =
            LightingScene::new_with_spheres(&[point_light()], None, &spheres, [0.0; 3], options)
                .unwrap();
        let sample = shade_origin(&lighting, &material);
        assert!(!sample.shadowed);
        assert!(close3(sample.diffuse, [0.1, 0.05, 0.15], 1e-5));
    }

    #[test]
    fn sphere_occluder_validation_and_limits() {
        assert!(matches!(
            SphereOccluder::new([f32::NAN, 0.0, 0.0], 1.0),
            Err(LightError::NonFinite)
        ));
        assert!(matches!(
            SphereOccluder::new([0.0, f32::INFINITY, 0.0], 1.0),
            Err(LightError::NonFinite)
        ));
        assert!(matches!(
            SphereOccluder::new([0.0, 0.0, 0.0], f32::NAN),
            Err(LightError::NonFinite)
        ));
        assert!(matches!(
            SphereOccluder::new([0.0, 0.0, 0.0], 0.0),
            Err(LightError::InvalidSphere(_))
        ));
        assert!(matches!(
            SphereOccluder::new([0.0, 0.0, 0.0], -1.0),
            Err(LightError::InvalidSphere(_))
        ));

        let valid = shadow_sphere([1.0, 2.0, 3.0], 0.5);
        assert_eq!(valid.center(), [1.0, 2.0, 3.0]);
        assert!(close(valid.radius(), 0.5, 0.0));
        assert_eq!(valid.validated().unwrap(), valid);

        let mut lighting =
            LightingScene::new(&[point_light()], None, [0.0; 3], LightingOptions::default())
                .unwrap();
        let too_many = vec![valid; MAX_OCCLUDER_SPHERES + 1];
        let error = lighting.set_sphere_occluders(&too_many).expect_err("limit");
        assert_eq!(
            error,
            LightError::TooManySpheres {
                count: MAX_OCCLUDER_SPHERES + 1,
                max: MAX_OCCLUDER_SPHERES,
            }
        );
        assert_eq!(lighting.sphere_occluder_count(), 0);

        let at_limit = vec![valid; MAX_OCCLUDER_SPHERES];
        assert!(lighting.set_sphere_occluders(&at_limit).is_ok());
        assert_eq!(lighting.sphere_occluder_count(), MAX_OCCLUDER_SPHERES);
        assert_eq!(lighting.sphere_occluders().len(), MAX_OCCLUDER_SPHERES);
    }

    #[test]
    fn sphere_occluder_failed_update_leaves_scene_unchanged() {
        let material = matte_material();
        let spheres = [shadow_sphere([0.0, 0.0, 1.0], 0.5)];
        let mut lighting = LightingScene::new_with_spheres(
            &[point_light()],
            None,
            &spheres,
            [0.0; 3],
            LightingOptions::default(),
        )
        .unwrap();
        let before = shade_origin(&lighting, &material);
        assert!(before.shadowed);

        let too_many = vec![shadow_sphere([2.0, 0.0, 1.0], 0.5); MAX_OCCLUDER_SPHERES + 1];
        let error = lighting.set_sphere_occluders(&too_many).expect_err("limit");
        assert!(matches!(error, LightError::TooManySpheres { .. }));
        assert_eq!(lighting.sphere_occluder_count(), 1);
        assert_eq!(shade_origin(&lighting, &material), before);

        assert!(lighting.set_sphere_occluders(&[]).is_ok());
        assert_eq!(lighting.sphere_occluder_count(), 0);
        let cleared = shade_origin(&lighting, &material);
        assert!(!cleared.shadowed);
        assert!(close3(cleared.diffuse, [0.1, 0.05, 0.15], 1e-5));
    }

    #[test]
    fn sphere_occluders_are_deterministic() {
        let material = matte_material();
        let spheres = [
            shadow_sphere([2.0, 0.0, 1.0], 0.5),
            shadow_sphere([0.0, 0.0, 1.0], 0.5),
            shadow_sphere([0.0, 0.0, -1.0], 0.5),
        ];
        let wall = wall_mesh(3.0);
        let lighting = LightingScene::new_with_spheres(
            &[point_light()],
            Some(&wall),
            &spheres,
            [0.0; 3],
            LightingOptions::default(),
        )
        .unwrap();
        assert_eq!(lighting.sphere_occluder_count(), 3);
        let first = shade_origin(&lighting, &material);
        assert!(first.shadowed);
        for _ in 0..3 {
            assert_eq!(shade_origin(&lighting, &material), first);
        }
    }

    fn sample_probe() -> LightProbe {
        let mut probe = LightProbe::new();
        probe
            .push(RadianceSample::new([1.0, 0.0, 0.0], [1.0, 0.2, 0.1]).unwrap())
            .unwrap();
        probe
            .push(RadianceSample::new([0.0, 1.0, 0.0], [0.1, 1.0, 0.2]).unwrap())
            .unwrap();
        probe
            .push(RadianceSample::new([0.0, 0.0, 1.0], [0.1, 0.2, 1.0]).unwrap())
            .unwrap();
        probe
            .push(RadianceSample::new([-1.0, 0.0, 0.0], [0.2, 0.2, 0.2]).unwrap())
            .unwrap();
        probe
    }

    #[test]
    fn light_probe_rotates_with_motor_and_matches_matrix_oracle() {
        let probe = sample_probe();
        let motor = Motor::rotation([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2).unwrap();
        let rotated = probe.rotated(&motor).unwrap();
        assert_eq!(rotated.len(), probe.len());
        // +X rotated 90deg around +Z becomes +Y.
        assert!(close3(
            rotated.samples()[0].direction,
            [0.0, 1.0, 0.0],
            1e-4
        ));
        // matrix oracle comparison (Rz 90deg)
        let matrix = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let via_matrix = rotate_direction_matrix(matrix, [1.0, 0.0, 0.0]).unwrap();
        let via_motor = motor.transform_direction([1.0, 0.0, 0.0]).unwrap();
        assert!(close3(via_matrix, via_motor, 1e-5));
    }

    #[test]
    fn light_probe_irradiance_ambient_and_errors() {
        let probe = sample_probe();
        let ambient = probe.evaluate_ambient().unwrap();
        assert!(ambient[0] > 0.0 && ambient[1] > 0.0 && ambient[2] > 0.0);
        let irr = probe.evaluate_irradiance([1.0, 0.0, 0.0]).unwrap();
        assert!(irr[0] > irr[1]);

        let mut bad = LightProbe::new();
        assert_eq!(bad.evaluate_ambient(), Err(ProbeError::EmptyProbe));
        assert_eq!(
            bad.evaluate_irradiance([1.0, 0.0, 0.0]),
            Err(ProbeError::EmptyProbe)
        );
        assert_eq!(
            RadianceSample::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]).unwrap_err(),
            ProbeError::InvalidSample
        );
        assert_eq!(
            RadianceSample::new([1.0, 0.0, 0.0], [f32::NAN, 0.0, 0.0]).unwrap_err(),
            ProbeError::NonFinite
        );
        assert_eq!(
            RadianceSample::new([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]).unwrap_err(),
            ProbeError::InvalidSample
        );

        for _ in 0..MAX_PROBE_SAMPLES {
            bad.push(RadianceSample::new([0.0, 1.0, 0.0], [0.1, 0.1, 0.1]).unwrap())
                .unwrap();
        }
        let err = bad
            .push(RadianceSample::new([0.0, 1.0, 0.0], [0.1, 0.1, 0.1]).unwrap())
            .unwrap_err();
        assert!(matches!(err, ProbeError::TooManySamples { .. }));
    }

    #[test]
    fn sh9_and_octahedral_oracles_roundtrip_and_compare() {
        let probe = sample_probe();
        let sh = Sh9Irradiance::project_probe(&probe).unwrap();
        let eval = sh.evaluate([1.0, 0.0, 0.0]).unwrap();
        assert!(eval.iter().all(|v| v.is_finite()));

        let motor = Motor::from_axis_angle([0.0, 1.0, 0.0], 0.3, [0.0, 0.0, 0.0]).unwrap();
        let rotated_sh = sh.rotated(&motor).unwrap();
        let dir = [1.0, 0.2, 0.0];
        let dir_n = super::normalize3(dir).unwrap();
        let rotated_dir = motor.transform_direction(dir_n).unwrap();
        let a = rotated_sh.evaluate(rotated_dir).unwrap();
        let b = sh.evaluate(dir_n).unwrap();
        // Reprojection oracle should be close for smooth low-frequency field.
        for i in 0..3 {
            assert!(
                (a[i] - b[i]).abs() < 0.5,
                "channel {i} diverged: {a:?} vs {b:?}"
            );
        }

        let encoded = octahedral_encode([0.3, -0.7, 0.2]).unwrap();
        let decoded = octahedral_decode(encoded).unwrap();
        let original = super::normalize3([0.3, -0.7, 0.2]).unwrap();
        assert!(close3(decoded, original, 1e-4));
        assert!(octahedral_encode([f32::NAN, 0.0, 1.0]).is_err());
    }

    #[test]
    fn probe_benchmark_smoke_deterministic() {
        let mut probe = LightProbe::new();
        for i in 0..128u32 {
            let x = ((i * 17) % 31) as f32 / 15.0 - 1.0;
            let y = ((i * 13) % 29) as f32 / 14.0 - 1.0;
            let z = ((i * 7) % 23) as f32 / 11.0 - 1.0;
            let dir = super::normalize3([x, y, z]).unwrap();
            probe
                .push(RadianceSample::new(dir, [0.2, 0.4, 0.6]).unwrap())
                .unwrap();
        }
        let motor = Motor::from_axis_angle([0.0, 0.0, 1.0], 0.25, [0.0, 0.0, 0.0]).unwrap();
        let mut last = [0.0f32; 3];
        for _ in 0..200 {
            let rotated = probe.rotated(&motor).unwrap();
            last = rotated.evaluate_irradiance([0.0, 0.0, 1.0]).unwrap();
        }
        let again = probe
            .rotated(&motor)
            .unwrap()
            .evaluate_irradiance([0.0, 0.0, 1.0])
            .unwrap();
        assert!(close3(last, again, 1e-6));
    }
}
