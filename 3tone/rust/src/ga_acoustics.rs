//! CPU proof-of-concept geometric acoustics: the cross-domain GA operator
//! "sound × space mesh".
//!
//! The module models a deterministic, specular geometric-acoustics operator
//! built on the [`Pga3d`] layer of [`crate::ga`]. A mesh becomes an acoustic
//! space: every triangle is represented by its three canonical GA points and a
//! normalized GA plane, and rays/reflections/occlusion are computed with GA
//! points, planes, wedge products, projections, and versor sandwiches rather
//! than a parallel vector-math subsystem.
//!
//! # Conventions and formulas
//!
//! - **Plane**: `P = n_x*e1 + n_y*e2 + n_z*e3 + d*e0`, equation
//!   `n·x + d = 0`, stored with `|n| = 1`, so `P² = 1`. The signed plane
//!   evaluation of a canonical point `X` is the pseudoscalar part of `X*P`
//!   (`coeff(e1230)`), which equals `n·x + d`.
//! - **Triangle plane**: for counter-clockwise vertices `A, B, C`, let
//!   `u = B - A` and `v = C - A` be spatial GA vectors. The right-handed normal
//!   is obtained by the GA dual `n = -(e123 * (u ∧ v))` (a Hodge dual in the
//!   Euclidean spatial subalgebra), normalized by [`Pga3d::normalize`], and
//!   `d = -n·A`. Degenerate triangles (`|u × v| <= GA epsilon`) are rejected
//!   with [`AcousticError::InvalidGeometry`].
//! - **Reflection (plane versor)**: a normalized plane `P` is an odd unit
//!   versor; reflecting a point `X` is the sandwich `X' = P * X * P` (the
//!   reflection of a point across a plane), with no extra global minus because
//!   the canonical point is a grade-3 trivector. Reflecting an ideal point
//!   (`w = 0`) gives the reflected free direction, independent of the plane
//!   offset `d`. The direction law follows from the same sandwich.
//! - **Image-source**: for a bounce sequence `(i1, ..., ik)` the source images
//!   are `S_j = reflect(S_{j-1}, plane_{ij})`. Walking backwards from the
//!   listener, `P_j` is the intersection of the line `S_j -> P_{j+1}` with
//!   `plane_{ij}`; the point must lie inside triangle `ij`. The folded path
//!   length equals the straight image distance.
//! - **Occlusion**: a segment intersects a closed, double-sided triangle when
//!   its plane evaluation changes sign and the GA-plane intersection point is
//!   inside the triangle according to a GA wedge-product barycentric test.
//!   Every crossed triangle multiplies the path amplitude by
//!   `transmission * (1 - absorption)`. `transmission = 0` blocks the path.
//! - **Material model**: `AcousticMaterial` fields are amplitude coefficients
//!   in `0..=1` with `reflection + transmission + absorption <= 1 + eps`
//!   (conservative simplex bound). For this `PoC`, absorption is applied as an
//!   explicit dissipative loss factor: a bounce multiplies amplitude by
//!   `reflection * (1 - absorption)` and a transmitted wall crossing by
//!   `transmission * (1 - absorption)`. Both factors are monotone in their
//!   inputs and never exceed one.
//! - **Distance attenuation**: `g(d) = 1 / (1 + max(d, MIN_DISTANCE))` with
//!   `MIN_DISTANCE = 0.1` world units, so `g` is finite, monotone decreasing,
//!   and bounded by `1 / 1.1` for coincident points.
//! - **Amplitude**: direct `A = source_amplitude * g(d) * transmission_gain`;
//!   reflected `A = source_amplitude * g(d) * product(reflection_gain) *
//!   product(transmission_gain)`. Distances are in world units, delays in
//!   seconds (`distance / speed_of_sound`), and phases in radians
//!   (`source_phase + 2*pi*frequency*distance/speed_of_sound`, not wrapped).
//! - **Determinism and limits**: contributions are emitted as direct (order 0)
//!   first, then reflections by ascending order and lexicographic triangle
//!   sequence. The direct contribution is always present (with zero amplitude
//!   when fully blocked); reflected contributions with zero amplitude are
//!   omitted. Work is bounded by [`MAX_REFLECTIONS`], [`MAX_PATHS_LIMIT`], and
//!   [`MAX_CANDIDATE_SEQUENCES`]; `AcousticResponse::truncated` reports whether
//!   a limit stopped enumeration early.
//!
//! This is a CPU `PoC`, not a real-time audio callback: it allocates result
//! `Vec`s outside any audio `process` path and performs no I/O, threading, or
//! time-dependent work.

use std::fmt;

use crate::assets::MeshAsset;
use crate::ga::{GaError, Pga3d};

/// Maximum number of triangles accepted by [`AcousticSpace::from_mesh`].
pub const MAX_TRIANGLES: usize = 16_384;
/// Maximum number of mesh vertices accepted by [`AcousticSpace::from_mesh`].
pub const MAX_VERTICES: usize = 65_536;
/// Maximum supported reflection order.
pub const MAX_REFLECTIONS: u32 = 16;
/// Maximum accepted [`AcousticOptions::max_paths`].
pub const MAX_PATHS_LIMIT: usize = 1024;
/// Maximum accepted [`AcousticOptions::max_candidates`].
pub const MAX_CANDIDATE_SEQUENCES: usize = 262_144;
/// Default reflection order in [`AcousticOptions`].
pub const DEFAULT_MAX_REFLECTIONS: u32 = 1;
/// Default total path limit (including direct) in [`AcousticOptions`].
pub const DEFAULT_MAX_PATHS: usize = 32;
/// Default candidate-sequence budget in [`AcousticOptions`].
pub const DEFAULT_MAX_CANDIDATES: usize = 8192;
/// Minimum distance used by the geometric attenuation formula.
pub const MIN_DISTANCE: f32 = 0.1;
/// Default speed of sound in world units per second.
pub const DEFAULT_SPEED_OF_SOUND: f32 = 343.0;
/// Default tone frequency in hertz used for propagation phase.
pub const DEFAULT_FREQUENCY: f32 = 440.0;
/// Tolerance of the material energy-simplex bound.
pub const MATERIAL_SUM_EPSILON: f32 = 1e-5;

const GA_EPSILON: f32 = crate::ga::EPSILON;
const HIT_EPSILON: f64 = 1e-5;
const BARYCENTRIC_EPSILON: f32 = 1e-5;
const PLANE_DENOM_EPSILON: f64 = 1e-9;
const GEOMETRY_EPSILON: f32 = 1e-6;

/// Typed errors returned by geometric-acoustics construction and tracing.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AcousticError {
    /// An input coordinate, material coefficient, option, or signal value is
    /// `NaN` or infinite.
    NonFinite,
    /// An intermediate scalar exceeded finite `f32` range.
    NumericOverflow,
    /// Material coefficients are outside `0..=1` or violate the simplex bound.
    InvalidMaterial,
    /// A ray/sample direction or amplitude is invalid (zero direction for a
    /// ray, negative amplitude, or degenerate direction).
    InvalidSignal,
    /// Mesh topology, a triangle, a plane, or a point is malformed or
    /// degenerate.
    InvalidGeometry,
    /// An acoustic option is outside its documented range.
    InvalidOptions,
    /// The mesh has more triangles than [`MAX_TRIANGLES`].
    TooManyTriangles {
        /// Requested triangle count.
        count: usize,
        /// Maximum supported triangle count.
        max: usize,
    },
    /// The mesh has more vertices than [`MAX_VERTICES`].
    TooManyVertices {
        /// Requested vertex count.
        count: usize,
        /// Maximum supported vertex count.
        max: usize,
    },
    /// Result storage could not be reserved.
    AllocationFailed,
    /// An underlying GA operation failed.
    Ga(GaError),
}

impl fmt::Display for AcousticError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite => f.write_str("акустический вход содержит NaN или бесконечность"),
            Self::NumericOverflow => f.write_str("акустическое вычисление вышло за диапазон f32"),
            Self::InvalidMaterial => {
                f.write_str("коэффициенты акустического материала некорректны или не пассивны")
            }
            Self::InvalidSignal => f.write_str("акустический луч или значение выборки некорректны"),
            Self::InvalidGeometry => {
                f.write_str("геометрия акустической сетки или треугольника вырождена")
            }
            Self::InvalidOptions => f.write_str("параметры акустической трассировки вне диапазона"),
            Self::TooManyTriangles { count, max } => {
                write!(
                    f,
                    "в сетке {count} треугольников, акустический лимит — {max}"
                )
            }
            Self::TooManyVertices { count, max } => {
                write!(f, "в сетке {count} вершин, акустический лимит — {max}")
            }
            Self::AllocationFailed => {
                f.write_str("не удалось выделить память для акустического результата")
            }
            Self::Ga(error) => write!(f, "ошибка геометрической алгебры в акустике: {error}"),
        }
    }
}

impl std::error::Error for AcousticError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Ga(error) => Some(error),
            _ => None,
        }
    }
}

impl From<GaError> for AcousticError {
    fn from(error: GaError) -> Self {
        Self::Ga(error)
    }
}

fn map_ga_error(error: GaError) -> AcousticError {
    match error {
        GaError::NonFinite => AcousticError::NumericOverflow,
        GaError::DegenerateNorm | GaError::DegeneratePoint | GaError::InvalidEpsilon => {
            AcousticError::InvalidGeometry
        }
        other => AcousticError::Ga(other),
    }
}

fn checked_f32(value: f64) -> Result<f32, AcousticError> {
    if !value.is_finite() || value.abs() > f64::from(f32::MAX) {
        return Err(AcousticError::NumericOverflow);
    }
    Ok(value as f32)
}

fn ensure_finite(value: f32) -> Result<f32, AcousticError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(AcousticError::NonFinite)
    }
}

fn validate_position(position: [f32; 3]) -> Result<[f32; 3], AcousticError> {
    for value in position {
        ensure_finite(value)?;
    }
    Ok(position)
}

/// Surface material with amplitude coefficients in `0..=1`.
///
/// The conservative passivity condition is
/// `reflection + transmission + absorption <= 1 + MATERIAL_SUM_EPSILON`.
/// See the module documentation for how the coefficients enter amplitudes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcousticMaterial {
    /// Specular reflection amplitude coefficient in `0..=1`.
    pub reflection: f32,
    /// Transmission amplitude coefficient through the surface in `0..=1`.
    pub transmission: f32,
    /// Dissipative absorption fraction in `0..=1`.
    pub absorption: f32,
}

impl Default for AcousticMaterial {
    fn default() -> Self {
        Self {
            reflection: 0.5,
            transmission: 0.25,
            absorption: 0.25,
        }
    }
}

impl AcousticMaterial {
    /// Construct and validate material coefficients.
    pub fn new(reflection: f32, transmission: f32, absorption: f32) -> Result<Self, AcousticError> {
        let material = Self {
            reflection,
            transmission,
            absorption,
        };
        material.validate()?;
        Ok(material)
    }

    /// Validate finite coefficients, per-coefficient range, and simplex bound.
    pub fn validate(&self) -> Result<(), AcousticError> {
        for value in [self.reflection, self.transmission, self.absorption] {
            ensure_finite(value)?;
            if !(0.0..=1.0).contains(&value) {
                return Err(AcousticError::InvalidMaterial);
            }
        }
        let sum =
            f64::from(self.reflection) + f64::from(self.transmission) + f64::from(self.absorption);
        if sum > 1.0 + f64::from(MATERIAL_SUM_EPSILON) {
            return Err(AcousticError::InvalidMaterial);
        }
        Ok(())
    }

    fn reflection_gain(&self) -> f64 {
        f64::from(self.reflection) * (1.0 - f64::from(self.absorption))
    }

    fn transmission_gain(&self) -> f64 {
        f64::from(self.transmission) * (1.0 - f64::from(self.absorption))
    }
}

/// Deterministic options for [`AcousticSpace::trace`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcousticOptions {
    /// Maximum specular reflection order, `0..=4`.
    pub max_reflections: u32,
    /// Maximum total contributions including direct, `1..=128`.
    pub max_paths: usize,
    /// Maximum candidate bounce sequences examined, `1..=65536`.
    pub max_candidates: usize,
    /// Source pressure amplitude (finite, `>= 0`).
    pub source_amplitude: f32,
    /// Source phase in radians (finite).
    pub source_phase: f32,
    /// Tone frequency in hertz used for phase (finite, `>= 0`).
    pub frequency: f32,
    /// Propagation speed in world units per second (finite, `> 0`).
    pub speed_of_sound: f32,
}

impl Default for AcousticOptions {
    fn default() -> Self {
        Self {
            max_reflections: DEFAULT_MAX_REFLECTIONS,
            max_paths: DEFAULT_MAX_PATHS,
            max_candidates: DEFAULT_MAX_CANDIDATES,
            source_amplitude: 1.0,
            source_phase: 0.0,
            frequency: DEFAULT_FREQUENCY,
            speed_of_sound: DEFAULT_SPEED_OF_SOUND,
        }
    }
}

impl AcousticOptions {
    /// Validate all options and ranges.
    pub fn validate(&self) -> Result<(), AcousticError> {
        for value in [
            self.source_amplitude,
            self.source_phase,
            self.frequency,
            self.speed_of_sound,
        ] {
            ensure_finite(value)?;
        }
        if self.max_reflections > MAX_REFLECTIONS
            || self.max_paths == 0
            || self.max_paths > MAX_PATHS_LIMIT
            || self.max_candidates == 0
            || self.max_candidates > MAX_CANDIDATE_SEQUENCES
            || self.source_amplitude < 0.0
            || self.frequency < 0.0
            || self.speed_of_sound <= 0.0
        {
            return Err(AcousticError::InvalidOptions);
        }
        Ok(())
    }
}

/// Validated ideal-point direction (`w = 0`), rejecting zero or tiny vectors.
fn ideal_point_from_direction(direction: [f32; 3]) -> Result<Pga3d, AcousticError> {
    validate_position(direction)?;
    let vector = Pga3d::vector(direction[0], direction[1], direction[2]).map_err(map_ga_error)?;
    let normalized = vector.normalize().map_err(|error| match error {
        GaError::DegenerateNorm => AcousticError::InvalidSignal,
        other => map_ga_error(other),
    })?;
    let [x, y, z] = normalized.extract_vector().map_err(map_ga_error)?;
    Pga3d::point_homogeneous(x, y, z, 0.0).map_err(map_ga_error)
}

/// Extract the spatial vector of an ideal point (`w = 0`).
fn ideal_direction_components(ideal: &Pga3d) -> Result<[f32; 3], AcousticError> {
    ideal.validate().map_err(map_ga_error)?;
    let w = ideal.coeff(7).map_err(map_ga_error)?;
    if w.abs() > GEOMETRY_EPSILON {
        return Err(AcousticError::InvalidGeometry);
    }
    Ok([
        -ideal.coeff(14).map_err(map_ga_error)?,
        ideal.coeff(13).map_err(map_ga_error)?,
        -ideal.coeff(11).map_err(map_ga_error)?,
    ])
}

/// A sound ray represented by a GA canonical point origin, an ideal-point
/// direction, finite non-negative amplitude, and finite phase in radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcousticRay {
    origin: Pga3d,
    direction: Pga3d,
    amplitude: f32,
    phase: f32,
}

impl AcousticRay {
    /// Construct a validated sound ray. The direction is normalized and must
    /// be finite and non-zero; amplitude must be finite and `>= 0`.
    pub fn new(
        origin: [f32; 3],
        direction: [f32; 3],
        amplitude: f32,
        phase: f32,
    ) -> Result<Self, AcousticError> {
        validate_position(origin)?;
        ensure_finite(amplitude)?;
        ensure_finite(phase)?;
        if amplitude < 0.0 {
            return Err(AcousticError::InvalidSignal);
        }
        let origin = Pga3d::point(origin[0], origin[1], origin[2]).map_err(map_ga_error)?;
        let direction = ideal_point_from_direction(direction)?;
        Ok(Self {
            origin,
            direction,
            amplitude,
            phase,
        })
    }

    /// Ray origin as a canonical GA point trivector.
    #[must_use]
    pub fn origin(&self) -> Pga3d {
        self.origin
    }

    /// Ray direction as a normalized ideal GA point (`w = 0`).
    #[must_use]
    pub fn direction(&self) -> Pga3d {
        self.direction
    }

    /// Ray amplitude.
    #[must_use]
    pub fn amplitude(&self) -> f32 {
        self.amplitude
    }

    /// Ray phase in radians.
    #[must_use]
    pub fn phase(&self) -> f32 {
        self.phase
    }

    /// Extract the ray origin as `[x, y, z]`.
    pub fn origin_array(&self) -> Result<[f32; 3], AcousticError> {
        self.origin.extract_point(GA_EPSILON).map_err(map_ga_error)
    }

    /// Extract the normalized ray direction as `[x, y, z]`.
    pub fn direction_vector(&self) -> Result<[f32; 3], AcousticError> {
        ideal_direction_components(&self.direction)
    }
}

/// Acoustic sample at a point: a GA point position, an ideal-point propagation
/// direction (possibly zero for coincident endpoints), finite amplitude, and
/// finite phase in radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcousticSample {
    position: Pga3d,
    direction: Pga3d,
    amplitude: f32,
    phase: f32,
}

impl AcousticSample {
    /// Construct a validated sample. A zero direction is allowed for
    /// coincident endpoints; a non-zero direction is normalized. Amplitude
    /// must be finite and `>= 0`; phase must be finite.
    pub fn new(
        position: [f32; 3],
        direction: [f32; 3],
        amplitude: f32,
        phase: f32,
    ) -> Result<Self, AcousticError> {
        validate_position(position)?;
        validate_position(direction)?;
        ensure_finite(amplitude)?;
        ensure_finite(phase)?;
        if amplitude < 0.0 {
            return Err(AcousticError::InvalidSignal);
        }
        let position = Pga3d::point(position[0], position[1], position[2]).map_err(map_ga_error)?;
        let direction = if direction == [0.0, 0.0, 0.0] {
            Pga3d::zero()
        } else {
            ideal_point_from_direction(direction)?
        };
        Ok(Self {
            position,
            direction,
            amplitude,
            phase,
        })
    }

    /// Sample position as a canonical GA point trivector.
    #[must_use]
    pub fn position(&self) -> Pga3d {
        self.position
    }

    /// Propagation direction as an ideal GA point (`w = 0`), or zero when
    /// coincident endpoints leave the direction undefined.
    #[must_use]
    pub fn direction(&self) -> Pga3d {
        self.direction
    }

    /// Sample amplitude.
    #[must_use]
    pub fn amplitude(&self) -> f32 {
        self.amplitude
    }

    /// Sample phase in radians.
    #[must_use]
    pub fn phase(&self) -> f32 {
        self.phase
    }

    /// Extract the sample position as `[x, y, z]`.
    pub fn position_array(&self) -> Result<[f32; 3], AcousticError> {
        self.position
            .extract_point(GA_EPSILON)
            .map_err(map_ga_error)
    }

    /// Extract the propagation direction as `[x, y, z]`.
    pub fn direction_vector(&self) -> Result<[f32; 3], AcousticError> {
        ideal_direction_components(&self.direction)
    }
}

/// Reflect a canonical GA point across a GA plane.
///
/// The plane is normalized to `|n| = 1` and applied as the odd versor
/// sandwich `P * X * P`. Non-finite inputs return [`AcousticError::NonFinite`];
/// a degenerate plane or non-point input returns [`AcousticError::InvalidGeometry`].
pub fn reflect_point_across_plane(point: &Pga3d, plane: &Pga3d) -> Result<Pga3d, AcousticError> {
    point.validate().map_err(map_ga_error)?;
    point
        .extract_point(GA_EPSILON)
        .map_err(|_| AcousticError::InvalidGeometry)?;
    let reflected = reflect_sandwich(point, plane)?;
    reflected
        .extract_point(GA_EPSILON)
        .map_err(|_| AcousticError::InvalidGeometry)?;
    Ok(reflected)
}

/// Reflect a free direction (an ideal GA point `w = 0`) across a GA plane.
///
/// Uses the same normalized plane-versor sandwich `P * D * P`. The result is
/// independent of the plane offset `d` because ideal points have `w = 0`.
pub fn reflect_direction_across_plane(
    direction: &Pga3d,
    plane: &Pga3d,
) -> Result<Pga3d, AcousticError> {
    direction.validate().map_err(map_ga_error)?;
    let w = direction.coeff(7).map_err(map_ga_error)?;
    if w.abs() > GEOMETRY_EPSILON {
        return Err(AcousticError::InvalidGeometry);
    }
    reflect_sandwich(direction, plane)
}

fn normalize_plane(plane: &Pga3d) -> Result<Pga3d, AcousticError> {
    let [a, b, c, d] = plane.extract_plane().map_err(map_ga_error)?;
    for value in [a, b, c, d] {
        ensure_finite(value)?;
    }
    let normal = Pga3d::vector(a, b, c).map_err(map_ga_error)?;
    let norm = normal.norm().map_err(map_ga_error)?;
    if !norm.is_finite() || norm <= GA_EPSILON {
        return Err(AcousticError::InvalidGeometry);
    }
    let normalized = normal.normalize().map_err(|error| match error {
        GaError::DegenerateNorm => AcousticError::InvalidGeometry,
        other => map_ga_error(other),
    })?;
    let [nx, ny, nz] = normalized.extract_vector().map_err(map_ga_error)?;
    let offset = checked_f32(f64::from(d) / f64::from(norm))?;
    Pga3d::plane(nx, ny, nz, offset).map_err(map_ga_error)
}

fn reflect_sandwich(value: &Pga3d, plane: &Pga3d) -> Result<Pga3d, AcousticError> {
    let unit_plane = normalize_plane(plane)?;
    let left = unit_plane.geometric_product(value).map_err(map_ga_error)?;
    let result = left.geometric_product(&unit_plane).map_err(map_ga_error)?;
    result.validate().map_err(map_ga_error)?;
    Ok(result)
}

fn point_coordinates(point: &Pga3d) -> Result<[f32; 3], AcousticError> {
    point.extract_point(GA_EPSILON).map_err(map_ga_error)
}

fn spatial_vector_from_components(components: [f32; 3]) -> Result<Pga3d, AcousticError> {
    Pga3d::vector(components[0], components[1], components[2]).map_err(map_ga_error)
}

fn spatial_difference(from: [f32; 3], to: [f32; 3]) -> Result<Pga3d, AcousticError> {
    let mut components = [0.0f32; 3];
    for axis in 0..3 {
        let difference = f64::from(to[axis]) - f64::from(from[axis]);
        components[axis] = checked_f32(difference)?;
    }
    spatial_vector_from_components(components)
}

fn point_spatial_difference(from: &Pga3d, to: &Pga3d) -> Result<Pga3d, AcousticError> {
    let from_array = point_coordinates(from)?;
    let to_array = point_coordinates(to)?;
    spatial_difference(from_array, to_array)
}

fn segment_length(from: &Pga3d, to: &Pga3d) -> Result<f64, AcousticError> {
    let difference = point_spatial_difference(from, to)?;
    let length = difference.norm().map_err(map_ga_error)?;
    if !length.is_finite() {
        return Err(AcousticError::NumericOverflow);
    }
    Ok(f64::from(length))
}

fn direction_between(from: &Pga3d, to: &Pga3d) -> Result<Pga3d, AcousticError> {
    let difference = point_spatial_difference(from, to)?;
    let norm = difference.norm().map_err(map_ga_error)?;
    if !norm.is_finite() {
        return Err(AcousticError::NumericOverflow);
    }
    if norm <= GA_EPSILON {
        return Ok(Pga3d::zero());
    }
    let normalized = difference.normalize().map_err(map_ga_error)?;
    let [x, y, z] = normalized.extract_vector().map_err(map_ga_error)?;
    Pga3d::point_homogeneous(x, y, z, 0.0).map_err(map_ga_error)
}

fn triple_product(first: &Pga3d, second: &Pga3d, third: &Pga3d) -> Result<f32, AcousticError> {
    let bivector = first.wedge(second).map_err(map_ga_error)?;
    let volume = bivector.wedge(third).map_err(map_ga_error)?;
    volume.coeff(7).map_err(map_ga_error)
}

fn plane_evaluation(plane: &Pga3d, point: &Pga3d) -> Result<f32, AcousticError> {
    let product = point.geometric_product(plane).map_err(map_ga_error)?;
    product.coeff(15).map_err(map_ga_error)
}

fn interpolate_point(from: &Pga3d, to: &Pga3d, parameter: f64) -> Result<Pga3d, AcousticError> {
    let from_scale = checked_f32(1.0 - parameter)?;
    let to_scale = checked_f32(parameter)?;
    let from_scaled = from.scale(from_scale).map_err(map_ga_error)?;
    let to_scaled = to.scale(to_scale).map_err(map_ga_error)?;
    let point = from_scaled.add(&to_scaled).map_err(map_ga_error)?;
    point
        .extract_point(GA_EPSILON)
        .map_err(|_| AcousticError::InvalidGeometry)?;
    Ok(point)
}

fn segment_plane_intersection(
    plane: &Pga3d,
    from: &Pga3d,
    to: &Pga3d,
) -> Result<Option<(f64, Pga3d)>, AcousticError> {
    let from_eval = f64::from(plane_evaluation(plane, from)?);
    let to_eval = f64::from(plane_evaluation(plane, to)?);
    let denominator = from_eval - to_eval;
    if !denominator.is_finite() {
        return Err(AcousticError::NumericOverflow);
    }
    if denominator.abs() <= PLANE_DENOM_EPSILON {
        return Ok(None);
    }
    let parameter = from_eval / denominator;
    if !parameter.is_finite() {
        return Err(AcousticError::NumericOverflow);
    }
    if parameter <= HIT_EPSILON || parameter >= 1.0 - HIT_EPSILON {
        return Ok(None);
    }
    let point = interpolate_point(from, to, parameter)?;
    Ok(Some((parameter, point)))
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct AcousticTriangle {
    plane: Pga3d,
    normal: Pga3d,
    edge0: Pga3d,
    edge1: Pga3d,
    denom: f32,
    vertices: [Pga3d; 3],
    material: AcousticMaterial,
}

impl AcousticTriangle {
    fn build(positions: [[f32; 3]; 3], material: AcousticMaterial) -> Result<Self, AcousticError> {
        let vertices = [
            Pga3d::point(positions[0][0], positions[0][1], positions[0][2])
                .map_err(map_ga_error)?,
            Pga3d::point(positions[1][0], positions[1][1], positions[1][2])
                .map_err(map_ga_error)?,
            Pga3d::point(positions[2][0], positions[2][1], positions[2][2])
                .map_err(map_ga_error)?,
        ];
        let edge0 = spatial_difference(positions[0], positions[1])?;
        let edge1 = spatial_difference(positions[0], positions[2])?;
        let bivector = edge0.wedge(&edge1).map_err(map_ga_error)?;
        let spatial_pseudoscalar = Pga3d::basis_blade(7).map_err(map_ga_error)?;
        let cross = spatial_pseudoscalar
            .geometric_product(&bivector)
            .map_err(map_ga_error)?
            .neg();
        let normal = cross.normalize().map_err(|error| match error {
            GaError::DegenerateNorm => AcousticError::InvalidGeometry,
            other => map_ga_error(other),
        })?;
        let [nx, ny, nz] = normal.extract_vector().map_err(map_ga_error)?;
        let offset_f64 = -(f64::from(nx) * f64::from(positions[0][0])
            + f64::from(ny) * f64::from(positions[0][1])
            + f64::from(nz) * f64::from(positions[0][2]));
        let offset = checked_f32(offset_f64)?;
        let plane = Pga3d::plane(nx, ny, nz, offset).map_err(map_ga_error)?;
        let denom = triple_product(&edge0, &edge1, &normal)?;
        if !denom.is_finite() || denom <= 0.0 {
            return Err(AcousticError::InvalidGeometry);
        }
        Ok(Self {
            plane,
            normal,
            edge0,
            edge1,
            denom,
            vertices,
            material,
        })
    }

    fn contains(&self, point: &Pga3d) -> Result<bool, AcousticError> {
        let point_array = point_coordinates(point)?;
        let origin_array = point_coordinates(&self.vertices[0])?;
        let relative = spatial_difference(origin_array, point_array)?;
        let denom = f64::from(self.denom);
        let weight_b = f64::from(triple_product(&relative, &self.edge1, &self.normal)?) / denom;
        let weight_c = f64::from(triple_product(&self.edge0, &relative, &self.normal)?) / denom;
        let weight_a = 1.0 - weight_b - weight_c;
        let epsilon = f64::from(BARYCENTRIC_EPSILON);
        let inside = weight_a >= -epsilon
            && weight_b >= -epsilon
            && weight_c >= -epsilon
            && weight_a <= 1.0 + epsilon
            && weight_b <= 1.0 + epsilon
            && weight_c <= 1.0 + epsilon;
        Ok(inside)
    }

    fn segment_hit(&self, from: &Pga3d, to: &Pga3d) -> Result<Option<Pga3d>, AcousticError> {
        let Some((_parameter, point)) = segment_plane_intersection(&self.plane, from, to)? else {
            return Ok(None);
        };
        if self.contains(&point)? {
            Ok(Some(point))
        } else {
            Ok(None)
        }
    }
}

/// One specular reflection hit on a triangle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReflectionHit {
    /// Zero-based triangle index in the source mesh.
    pub triangle: u32,
    /// Bounce point in world coordinates.
    pub point: [f32; 3],
    /// Normalized GA plane of the hit triangle.
    pub plane: Pga3d,
    /// Material of the hit triangle.
    pub material: AcousticMaterial,
}

/// One deterministic source-to-listener contribution.
#[derive(Clone, Debug, PartialEq)]
pub struct PathContribution {
    /// Reflection order (`0` = direct path).
    pub order: u32,
    /// Total folded path length in world units.
    pub distance: f32,
    /// Geometric distance attenuation `g(distance)` only.
    pub attenuation: f32,
    /// Final path amplitude including source, distance, material gains, and
    /// occlusion transmission.
    pub amplitude: f32,
    /// Unwrapped propagation phase in radians.
    pub phase: f32,
    /// Propagation delay in seconds (`distance / speed_of_sound`).
    pub delay: f32,
    /// Product of reflection gains over all bounces (`1` for direct).
    pub reflection: f32,
    /// Product of transmission gains over all crossed triangles (`1` if none).
    pub transmission: f32,
    /// Whether any triangle crossed a segment of this path.
    pub occluded: bool,
    /// Reflection hits in source-to-listener order (empty for direct).
    pub bounces: Vec<ReflectionHit>,
    /// Arrival sample at the listener point.
    pub arrival: AcousticSample,
}

/// Result of [`AcousticSpace::trace`].
#[derive(Clone, Debug, PartialEq)]
pub struct AcousticResponse {
    /// Contributions in deterministic order: direct first, then reflections by
    /// ascending order and lexicographic triangle sequence.
    pub paths: Vec<PathContribution>,
    /// Whether a path or candidate limit stopped reflection enumeration early.
    pub truncated: bool,
}

impl AcousticResponse {
    /// All contributions in deterministic order.
    #[must_use]
    pub fn paths(&self) -> &[PathContribution] {
        &self.paths
    }

    /// The direct contribution (always the first path).
    #[must_use]
    pub fn direct(&self) -> Option<&PathContribution> {
        self.paths.iter().find(|path| path.order == 0)
    }

    /// Reflected contributions in deterministic order.
    pub fn reflections(&self) -> impl Iterator<Item = &PathContribution> {
        self.paths.iter().filter(|path| path.order > 0)
    }
}

struct ContributionFactors {
    order: u32,
    distance: f64,
    reflection: f64,
    transmission: f64,
    occluded: bool,
}

fn make_contribution(
    factors: ContributionFactors,
    last_from: &Pga3d,
    listener: &Pga3d,
    bounces: Vec<ReflectionHit>,
    options: &AcousticOptions,
) -> Result<PathContribution, AcousticError> {
    let attenuation_f64 = 1.0 / (1.0 + factors.distance.max(f64::from(MIN_DISTANCE)));
    let attenuation = checked_f32(attenuation_f64)?;
    let amplitude_f64 = f64::from(options.source_amplitude)
        * attenuation_f64
        * factors.reflection
        * factors.transmission;
    let amplitude = checked_f32(amplitude_f64)?;
    let speed = f64::from(options.speed_of_sound);
    let delay_f64 = factors.distance / speed;
    if !delay_f64.is_finite() {
        return Err(AcousticError::NumericOverflow);
    }
    let delay = checked_f32(delay_f64)?;
    let phase_f64 = f64::from(options.source_phase)
        + std::f64::consts::TAU * f64::from(options.frequency) * delay_f64;
    let phase = checked_f32(phase_f64)?;
    let distance = checked_f32(factors.distance)?;
    let reflection = checked_f32(factors.reflection)?;
    let transmission = checked_f32(factors.transmission)?;
    let direction = direction_between(last_from, listener)?;
    let arrival = AcousticSample {
        position: *listener,
        direction,
        amplitude,
        phase,
    };
    Ok(PathContribution {
        order: factors.order,
        distance,
        attenuation,
        amplitude,
        phase,
        delay,
        reflection,
        transmission,
        occluded: factors.occluded,
        bounces,
        arrival,
    })
}

/// Geometric acoustic space built from mesh triangles and a surface material.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AcousticSpace {
    material: AcousticMaterial,
    triangles: Vec<AcousticTriangle>,
}

impl AcousticSpace {
    /// Create an empty (free-space) acoustic space.
    pub fn free_space(material: AcousticMaterial) -> Result<Self, AcousticError> {
        material.validate()?;
        Ok(Self {
            material,
            triangles: Vec::new(),
        })
    }

    /// Build an acoustic space from a validated triangle mesh.
    ///
    /// Rejects empty meshes, non-finite vertex data, out-of-range indices,
    /// non-multiple-of-three index counts, degenerate triangles, and meshes
    /// exceeding [`MAX_TRIANGLES`] or [`MAX_VERTICES`].
    pub fn from_mesh(mesh: &MeshAsset, material: AcousticMaterial) -> Result<Self, AcousticError> {
        material.validate()?;
        if mesh.vertices.len() > MAX_VERTICES {
            return Err(AcousticError::TooManyVertices {
                count: mesh.vertices.len(),
                max: MAX_VERTICES,
            });
        }
        if mesh.vertices.is_empty() || mesh.indices.is_empty() {
            return Err(AcousticError::InvalidGeometry);
        }
        if mesh.indices.len() % 3 != 0 {
            return Err(AcousticError::InvalidGeometry);
        }
        let triangle_count = mesh.indices.len() / 3;
        if triangle_count > MAX_TRIANGLES {
            return Err(AcousticError::TooManyTriangles {
                count: triangle_count,
                max: MAX_TRIANGLES,
            });
        }
        for vertex in &mesh.vertices {
            validate_position(vertex.position)?;
            validate_position([vertex.uv[0], vertex.uv[1], 0.0])?;
        }
        for &index in &mesh.indices {
            let index = usize::try_from(index).map_err(|_| AcousticError::InvalidGeometry)?;
            if index >= mesh.vertices.len() {
                return Err(AcousticError::InvalidGeometry);
            }
        }
        let mut triangles = Vec::new();
        triangles
            .try_reserve(triangle_count)
            .map_err(|_| AcousticError::AllocationFailed)?;
        for chunk in mesh.indices.chunks_exact(3) {
            let &[i0, i1, i2] = chunk else {
                return Err(AcousticError::InvalidGeometry);
            };
            let positions = [
                vertex_position(mesh, i0)?,
                vertex_position(mesh, i1)?,
                vertex_position(mesh, i2)?,
            ];
            triangles.push(AcousticTriangle::build(positions, material)?);
        }
        Ok(Self {
            material,
            triangles,
        })
    }

    /// Surface material applied to all triangles.
    #[must_use]
    pub fn material(&self) -> AcousticMaterial {
        self.material
    }

    /// Number of triangles in the space.
    #[must_use]
    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    /// Whether the space has no triangles (vacuum/free space).
    #[must_use]
    pub fn is_free_space(&self) -> bool {
        self.triangles.is_empty()
    }

    /// Trace deterministic direct and specular-reflected paths from `source`
    /// to `listener`.
    pub fn trace(
        &self,
        source: [f32; 3],
        listener: [f32; 3],
        options: AcousticOptions,
    ) -> Result<AcousticResponse, AcousticError> {
        validate_position(source)?;
        validate_position(listener)?;
        options.validate()?;
        let source_point = Pga3d::point(source[0], source[1], source[2]).map_err(map_ga_error)?;
        let listener_point =
            Pga3d::point(listener[0], listener[1], listener[2]).map_err(map_ga_error)?;
        let direct = self.build_direct(&source_point, &listener_point, &options)?;
        let mut paths = Vec::new();
        paths
            .try_reserve(options.max_paths)
            .map_err(|_| AcousticError::AllocationFailed)?;
        paths.push(direct);
        let mut truncated = false;
        if options.max_reflections > 0 && !self.triangles.is_empty() {
            if paths.len() >= options.max_paths {
                truncated = true;
            } else {
                let mut search = ReflectionSearch {
                    space: self,
                    source: &source_point,
                    listener: &listener_point,
                    options: &options,
                    paths: &mut paths,
                    candidates_used: 0,
                    truncated: false,
                };
                for order in 1..=options.max_reflections {
                    search.search(order)?;
                    let stopped = search.paths.len() >= options.max_paths
                        || search.candidates_used >= options.max_candidates;
                    if stopped {
                        if order < options.max_reflections {
                            search.truncated = true;
                        }
                        break;
                    }
                }
                truncated = search.truncated;
            }
        }
        Ok(AcousticResponse { paths, truncated })
    }

    fn build_direct(
        &self,
        source: &Pga3d,
        listener: &Pga3d,
        options: &AcousticOptions,
    ) -> Result<PathContribution, AcousticError> {
        let distance = segment_length(source, listener)?;
        let (transmission, occluded) = self.segment_occlusion_factor(source, listener, &[])?;
        make_contribution(
            ContributionFactors {
                order: 0,
                distance,
                reflection: 1.0,
                transmission,
                occluded,
            },
            source,
            listener,
            Vec::new(),
            options,
        )
    }

    fn triangle(&self, index: usize) -> Result<&AcousticTriangle, AcousticError> {
        self.triangles
            .get(index)
            .ok_or(AcousticError::InvalidGeometry)
    }

    fn segment_occlusion_factor(
        &self,
        from: &Pga3d,
        to: &Pga3d,
        excluded: &[usize],
    ) -> Result<(f64, bool), AcousticError> {
        let mut factor = 1.0f64;
        let mut occluded = false;
        for (index, triangle) in self.triangles.iter().enumerate() {
            if excluded.contains(&index) {
                continue;
            }
            if triangle.segment_hit(from, to)?.is_some() {
                occluded = true;
                factor *= triangle.material.transmission_gain();
                if factor <= 0.0 {
                    factor = 0.0;
                    break;
                }
            }
        }
        Ok((factor, occluded))
    }

    fn reflection_occlusion(
        &self,
        points: &[Pga3d],
        sequence: &[usize],
    ) -> Result<(f64, bool), AcousticError> {
        let reflection_count = sequence.len();
        let mut factor = 1.0f64;
        let mut occluded = false;
        for segment in 0..points.len().saturating_sub(1) {
            let from = points.get(segment).ok_or(AcousticError::InvalidGeometry)?;
            let to = points
                .get(segment + 1)
                .ok_or(AcousticError::InvalidGeometry)?;
            let mut excluded = [usize::MAX; 2];
            let mut count = 0usize;
            if segment >= 1 {
                let index = sequence
                    .get(segment - 1)
                    .copied()
                    .ok_or(AcousticError::InvalidGeometry)?;
                excluded[count] = index;
                count += 1;
            }
            if segment < reflection_count {
                let index = sequence
                    .get(segment)
                    .copied()
                    .ok_or(AcousticError::InvalidGeometry)?;
                excluded[count] = index;
                count += 1;
            }
            let (segment_factor, segment_hit) =
                self.segment_occlusion_factor(from, to, &excluded[..count])?;
            factor *= segment_factor;
            occluded |= segment_hit;
            if factor <= 0.0 {
                factor = 0.0;
                break;
            }
        }
        Ok((factor, occluded))
    }

    fn compute_bounces(
        &self,
        sequence: &[usize],
        source: &Pga3d,
        listener: &Pga3d,
    ) -> Result<Option<Vec<Pga3d>>, AcousticError> {
        // Bounded by MAX_REFLECTIONS (<=16): use stack storage to avoid per-candidate heap allocs.
        let mut images: [Pga3d; (MAX_REFLECTIONS as usize) + 1] =
            [Pga3d::zero(); (MAX_REFLECTIONS as usize) + 1];
        let mut image_count = 0usize;
        images[image_count] = *source;
        image_count += 1;
        for &index in sequence {
            let triangle = self.triangle(index)?;
            let previous = images
                .get(image_count.saturating_sub(1))
                .copied()
                .ok_or(AcousticError::InvalidGeometry)?;
            let image = reflect_point_across_plane(&previous, &triangle.plane)?;
            if image_count >= images.len() {
                return Err(AcousticError::InvalidOptions);
            }
            images[image_count] = image;
            image_count += 1;
        }
        let mut target = *listener;
        let mut reversed: [Pga3d; MAX_REFLECTIONS as usize] =
            [Pga3d::zero(); MAX_REFLECTIONS as usize];
        let mut reversed_count = 0usize;
        for step in (0..sequence.len()).rev() {
            let index = sequence
                .get(step)
                .copied()
                .ok_or(AcousticError::InvalidGeometry)?;
            let triangle = self.triangle(index)?;
            let image = images
                .get(step + 1)
                .copied()
                .ok_or(AcousticError::InvalidGeometry)?;
            let Some((_parameter, point)) =
                segment_plane_intersection(&triangle.plane, &image, &target)?
            else {
                return Ok(None);
            };
            if !triangle.contains(&point)? {
                return Ok(None);
            }
            if reversed_count >= reversed.len() {
                return Err(AcousticError::InvalidOptions);
            }
            reversed[reversed_count] = point;
            reversed_count += 1;
            target = point;
        }
        let mut out = Vec::new();
        out.try_reserve(reversed_count)
            .map_err(|_| AcousticError::AllocationFailed)?;
        for i in (0..reversed_count).rev() {
            out.push(reversed[i]);
        }
        Ok(Some(out))
    }

    fn build_reflection_path(
        &self,
        sequence: &[usize],
        source: &Pga3d,
        listener: &Pga3d,
        options: &AcousticOptions,
    ) -> Result<Option<PathContribution>, AcousticError> {
        if sequence.is_empty() {
            return Ok(None);
        }
        let Some(bounces) = self.compute_bounces(sequence, source, listener)? else {
            return Ok(None);
        };
        let mut points = Vec::new();
        points
            .try_reserve(bounces.len() + 2)
            .map_err(|_| AcousticError::AllocationFailed)?;
        points.push(*source);
        points.extend_from_slice(&bounces);
        points.push(*listener);
        let mut distance = 0.0f64;
        for pair in points.windows(2) {
            let (Some(from), Some(to)) = (pair.first(), pair.get(1)) else {
                return Err(AcousticError::InvalidGeometry);
            };
            let length = segment_length(from, to)?;
            if length <= f64::from(GEOMETRY_EPSILON) {
                return Ok(None);
            }
            distance += length;
        }
        let mut reflection_gain = 1.0f64;
        let mut hits = Vec::new();
        hits.try_reserve(sequence.len())
            .map_err(|_| AcousticError::AllocationFailed)?;
        for (step, &index) in sequence.iter().enumerate() {
            let triangle = self.triangle(index)?;
            let point = bounces
                .get(step)
                .copied()
                .ok_or(AcousticError::InvalidGeometry)?;
            reflection_gain *= triangle.material.reflection_gain();
            hits.push(ReflectionHit {
                triangle: u32::try_from(index).map_err(|_| AcousticError::NumericOverflow)?,
                point: point_coordinates(&point)?,
                plane: triangle.plane,
                material: triangle.material,
            });
        }
        if reflection_gain <= 0.0 {
            return Ok(None);
        }
        let (transmission, occluded) = self.reflection_occlusion(&points, sequence)?;
        if transmission <= 0.0 {
            return Ok(None);
        }
        let last_from = points
            .get(points.len().saturating_sub(2))
            .copied()
            .ok_or(AcousticError::InvalidGeometry)?;
        let contribution = make_contribution(
            ContributionFactors {
                order: u32::try_from(sequence.len()).map_err(|_| AcousticError::NumericOverflow)?,
                distance,
                reflection: reflection_gain,
                transmission,
                occluded,
            },
            &last_from,
            listener,
            hits,
            options,
        )?;
        if contribution.amplitude <= 0.0 {
            return Ok(None);
        }
        Ok(Some(contribution))
    }
}

fn vertex_position(mesh: &MeshAsset, index: u32) -> Result<[f32; 3], AcousticError> {
    let index = usize::try_from(index).map_err(|_| AcousticError::InvalidGeometry)?;
    mesh.vertices
        .get(index)
        .map(|vertex| vertex.position)
        .ok_or(AcousticError::InvalidGeometry)
}

struct ReflectionSearch<'a> {
    space: &'a AcousticSpace,
    source: &'a Pga3d,
    listener: &'a Pga3d,
    options: &'a AcousticOptions,
    paths: &'a mut Vec<PathContribution>,
    candidates_used: usize,
    truncated: bool,
}

impl ReflectionSearch<'_> {
    fn search(&mut self, order: u32) -> Result<(), AcousticError> {
        let target_len = usize::try_from(order).map_err(|_| AcousticError::InvalidOptions)?;
        let mut sequence = Vec::new();
        sequence
            .try_reserve(target_len)
            .map_err(|_| AcousticError::AllocationFailed)?;
        self.dfs(target_len, &mut sequence)
    }

    fn dfs(&mut self, target_len: usize, sequence: &mut Vec<usize>) -> Result<(), AcousticError> {
        if self.paths.len() >= self.options.max_paths
            || self.candidates_used >= self.options.max_candidates
        {
            self.truncated = true;
            return Ok(());
        }
        if sequence.len() == target_len {
            self.candidates_used += 1;
            if let Some(contribution) = self.space.build_reflection_path(
                sequence,
                self.source,
                self.listener,
                self.options,
            )? {
                self.paths.push(contribution);
            }
            return Ok(());
        }
        for index in 0..self.space.triangles.len() {
            if self.paths.len() >= self.options.max_paths
                || self.candidates_used >= self.options.max_candidates
            {
                self.truncated = true;
                return Ok(());
            }
            sequence.push(index);
            self.dfs(target_len, sequence)?;
            sequence.pop();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::Vertex3;
    use std::error::Error;
    use std::f32::consts::SQRT_2;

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

    fn wall_mesh(axis_y: f32) -> MeshAsset {
        mesh_from_triangles(&[[
            [-10.0, axis_y, -10.0],
            [10.0, axis_y, -10.0],
            [0.0, axis_y, 10.0],
        ]])
    }

    fn options(max_reflections: u32) -> AcousticOptions {
        AcousticOptions {
            max_reflections,
            ..AcousticOptions::default()
        }
    }

    fn assert_error_trait<E: std::error::Error>() {}

    #[test]
    fn acoustic_error_display_is_russian() {
        let text = AcousticError::InvalidOptions.to_string();
        assert!(text.contains("акустической"));
        assert!(text
            .chars()
            .any(|ch| ('\u{0400}'..='\u{04FF}').contains(&ch)));
    }

    #[test]
    fn material_validation_and_default() {
        let default = AcousticMaterial::default();
        assert_eq!(default.reflection, 0.5);
        assert_eq!(default.transmission, 0.25);
        assert_eq!(default.absorption, 0.25);
        assert!(default.validate().is_ok());
        assert!(AcousticMaterial::new(0.0, 0.0, 0.0).is_ok());
        assert!(AcousticMaterial::new(1.0, 0.0, 0.0).is_ok());
        assert!(AcousticMaterial::new(0.5, 0.5, 0.0).is_ok());
        assert!(AcousticMaterial::new(0.5, 0.5, 1.0e-5).is_ok());
        assert_eq!(
            AcousticMaterial::new(0.6, 0.5, 0.0),
            Err(AcousticError::InvalidMaterial)
        );
        assert_eq!(
            AcousticMaterial::new(-0.1, 0.0, 0.0),
            Err(AcousticError::InvalidMaterial)
        );
        assert_eq!(
            AcousticMaterial::new(0.0, 1.1, 0.0),
            Err(AcousticError::InvalidMaterial)
        );
        assert_eq!(
            AcousticMaterial::new(f32::NAN, 0.0, 0.0),
            Err(AcousticError::NonFinite)
        );
        assert_eq!(
            AcousticMaterial::new(0.0, f32::INFINITY, 0.0),
            Err(AcousticError::NonFinite)
        );
        assert_eq!(
            AcousticMaterial::new(0.0, 0.0, f32::NEG_INFINITY),
            Err(AcousticError::NonFinite)
        );
        let invalid = AcousticMaterial {
            reflection: 0.9,
            transmission: 0.9,
            absorption: 0.0,
        };
        assert_eq!(
            AcousticSpace::free_space(invalid),
            Err(AcousticError::InvalidMaterial)
        );
        assert_eq!(
            AcousticSpace::from_mesh(&wall_mesh(0.0), invalid),
            Err(AcousticError::InvalidMaterial)
        );
    }

    #[test]
    fn plane_reflection_points_planes_and_directions() {
        let x_zero = Pga3d::plane(1.0, 0.0, 0.0, 0.0).unwrap();
        let y_one = Pga3d::plane(0.0, 1.0, 0.0, -1.0).unwrap();
        let oblique = Pga3d::plane(
            std::f32::consts::FRAC_1_SQRT_2,
            std::f32::consts::FRAC_1_SQRT_2,
            0.0,
            0.0,
        )
        .unwrap();
        let point = Pga3d::point(2.0, 3.0, 4.0).unwrap();
        let reflected_x = reflect_point_across_plane(&point, &x_zero)
            .unwrap()
            .extract_point(1e-6)
            .unwrap();
        assert!(close3(reflected_x, [-2.0, 3.0, 4.0], 1e-5));
        let reflected_y = reflect_point_across_plane(&point, &y_one)
            .unwrap()
            .extract_point(1e-6)
            .unwrap();
        assert!(close3(reflected_y, [2.0, -1.0, 4.0], 1e-5));
        let reflected_oblique = reflect_point_across_plane(&point, &oblique)
            .unwrap()
            .extract_point(1e-6)
            .unwrap();
        assert!(close3(reflected_oblique, [-3.0, -2.0, 4.0], 1e-5));

        // Reflection through x=5 is the same as x=0 shifted by the plane offset.
        let x_five = Pga3d::plane(1.0, 0.0, 0.0, -5.0).unwrap();
        let shifted = Pga3d::point(4.0, 2.0, 3.0).unwrap();
        let reflected_shift = reflect_point_across_plane(&shifted, &x_five)
            .unwrap()
            .extract_point(1e-6)
            .unwrap();
        assert!(close3(reflected_shift, [6.0, 2.0, 3.0], 1e-5));

        // Direction reflection flips the normal component only and ignores offset.
        let direction = Pga3d::point_homogeneous(1.0, 2.0, 3.0, 0.0).unwrap();
        let dir_x0 = reflect_direction_across_plane(&direction, &x_zero).unwrap();
        let dir_x5 = reflect_direction_across_plane(&direction, &x_five).unwrap();
        assert!(close3(
            ideal_direction_components(&dir_x0).unwrap(),
            [-1.0, 2.0, 3.0],
            1e-5
        ));
        assert!(close3(
            ideal_direction_components(&dir_x5).unwrap(),
            [-1.0, 2.0, 3.0],
            1e-5
        ));
        let dir_oblique = reflect_direction_across_plane(&direction, &oblique).unwrap();
        assert!(close3(
            ideal_direction_components(&dir_oblique).unwrap(),
            [-2.0, -1.0, 3.0],
            1e-5
        ));
    }

    #[test]
    fn ray_and_sample_validation() {
        let ray = AcousticRay::new([1.0, 2.0, 3.0], [0.0, 3.0, 4.0], 0.5, 0.25).unwrap();
        assert!(close3(ray.origin_array().unwrap(), [1.0, 2.0, 3.0], 1e-6));
        let direction = ray.direction_vector().unwrap();
        assert!(close3(direction, [0.0, 0.6, 0.8], 1e-6));
        assert_eq!(ray.amplitude(), 0.5);
        assert_eq!(ray.phase(), 0.25);
        assert_eq!(
            AcousticRay::new([1.0, 2.0, 3.0], [0.0, 0.0, 0.0], 1.0, 0.0),
            Err(AcousticError::InvalidSignal)
        );
        assert_eq!(
            AcousticRay::new([1.0, 2.0, 3.0], [1.0, 0.0, 0.0], -1.0, 0.0),
            Err(AcousticError::InvalidSignal)
        );
        assert_eq!(
            AcousticRay::new([f32::NAN, 0.0, 0.0], [1.0, 0.0, 0.0], 1.0, 0.0),
            Err(AcousticError::NonFinite)
        );
        assert_eq!(
            AcousticRay::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], f32::INFINITY, 0.0),
            Err(AcousticError::NonFinite)
        );

        let sample = AcousticSample::new([1.0, 2.0, 3.0], [0.0, 0.0, 0.0], 0.0, 1.0).unwrap();
        assert_eq!(sample.amplitude(), 0.0);
        assert!(close3(
            sample.direction_vector().unwrap(),
            [0.0, 0.0, 0.0],
            1e-6
        ));
        assert_eq!(
            AcousticSample::new([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], -0.5, 0.0),
            Err(AcousticError::InvalidSignal)
        );
        assert_eq!(
            AcousticSample::new([0.0, f32::INFINITY, 0.0], [1.0, 0.0, 0.0], 0.5, 0.0),
            Err(AcousticError::NonFinite)
        );
    }

    #[test]
    fn free_space_direct_path_is_analytic() {
        let space = AcousticSpace::default();
        assert!(space.is_free_space());
        assert_eq!(space.triangle_count(), 0);
        let response = space
            .trace([0.0, 0.0, 0.0], [3.0, 0.0, 0.0], options(2))
            .unwrap();
        assert!(!response.truncated);
        assert_eq!(response.paths().len(), 1);
        assert_eq!(response.reflections().count(), 0);
        let direct = response.direct().unwrap();
        assert_eq!(direct.order, 0);
        assert!(close(direct.distance, 3.0, 1e-5));
        let attenuation = 1.0 / (1.0 + 3.0);
        assert!(close(direct.attenuation, attenuation, 1e-6));
        assert!(close(direct.amplitude, attenuation, 1e-6));
        assert!(close(direct.delay, 3.0 / DEFAULT_SPEED_OF_SOUND, 1e-6));
        let phase = std::f32::consts::TAU * DEFAULT_FREQUENCY * direct.delay;
        assert!(close(direct.phase, phase, 1e-2));
        assert_eq!(direct.transmission, 1.0);
        assert!(!direct.occluded);
        assert!(direct.bounces.is_empty());
        let arrival = direct.arrival;
        assert!(close3(
            arrival.position_array().unwrap(),
            [3.0, 0.0, 0.0],
            1e-5
        ));
        assert!(close3(
            arrival.direction_vector().unwrap(),
            [1.0, 0.0, 0.0],
            1e-5
        ));
    }

    #[test]
    fn free_space_coincident_points_clamp_distance() {
        let space = AcousticSpace::free_space(AcousticMaterial::default()).unwrap();
        let response = space
            .trace([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], options(1))
            .unwrap();
        let direct = response.direct().unwrap();
        assert_eq!(direct.distance, 0.0);
        assert!(close(direct.attenuation, 1.0 / (1.0 + MIN_DISTANCE), 1e-6));
        assert_eq!(direct.arrival.direction_vector().unwrap(), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn single_wall_reflection_matches_image_source() {
        let material = AcousticMaterial::new(0.5, 0.25, 0.0).unwrap();
        let space = AcousticSpace::from_mesh(&wall_mesh(0.0), material).unwrap();
        assert_eq!(space.triangle_count(), 1);
        let response = space
            .trace([0.0, 1.0, 0.0], [2.0, 1.0, 0.0], options(1))
            .unwrap();
        assert!(!response.truncated);
        assert_eq!(response.paths().len(), 2);
        let direct = response.direct().unwrap();
        assert!(!direct.occluded);
        let reflection = response.reflections().next().unwrap();
        assert_eq!(reflection.order, 1);
        assert_eq!(reflection.bounces.len(), 1);
        let hit = reflection.bounces[0];
        assert_eq!(hit.triangle, 0);
        assert!(close3(hit.point, [1.0, 0.0, 0.0], 1e-4));
        assert!(close(reflection.distance, 2.0 * SQRT_2, 1e-4));
        assert!(!reflection.occluded);
        assert!(close(reflection.transmission, 1.0, 1e-6));
        assert!(close(reflection.reflection, 0.5, 1e-5));
        let attenuation = 1.0 / (1.0 + f64::from(2.0 * SQRT_2) as f32);
        assert!(close(reflection.amplitude, attenuation * 0.5, 1e-4));
        let arrival = reflection.arrival;
        assert!(close3(
            arrival.direction_vector().unwrap(),
            [SQRT_2 / 2.0, SQRT_2 / 2.0, 0.0],
            1e-4
        ));
        // The outgoing direction is the GA reflection of the incident direction
        // and preserves the tangential component while flipping the normal one.
        let incident = Pga3d::point_homogeneous(SQRT_2 / 2.0, -SQRT_2 / 2.0, 0.0, 0.0).unwrap();
        let plane = Pga3d::plane(0.0, 1.0, 0.0, 0.0).unwrap();
        let expected = reflect_direction_across_plane(&incident, &plane).unwrap();
        assert!(close3(
            ideal_direction_components(&expected).unwrap(),
            arrival.direction_vector().unwrap(),
            1e-4
        ));
        let outgoing = arrival.direction_vector().unwrap();
        assert!(close(outgoing[0], SQRT_2 / 2.0, 1e-4));
        assert!(close(outgoing[1].abs(), SQRT_2 / 2.0, 1e-4));
    }

    #[test]
    fn single_wall_spec_mirror_example_and_oblique_plane() {
        // Symmetric normal incidence on y=0: bounce at the origin, path length 2.
        let space = AcousticSpace::from_mesh(&wall_mesh(0.0), AcousticMaterial::default()).unwrap();
        let response = space
            .trace([0.0, 1.0, 0.0], [0.0, 1.0, 0.0], options(1))
            .unwrap();
        let reflection = response.reflections().next().unwrap();
        assert!(close3(reflection.bounces[0].point, [0.0, 0.0, 0.0], 1e-4));
        assert!(close(reflection.distance, 2.0, 1e-4));

        // Oblique plane x + y = 0: mirror direction and equal angles.
        let mesh =
            mesh_from_triangles(&[[[-10.0, 10.0, -10.0], [10.0, -10.0, -10.0], [0.0, 0.0, 10.0]]]);
        let space = AcousticSpace::from_mesh(&mesh, AcousticMaterial::default()).unwrap();
        let plane = Pga3d::plane(
            std::f32::consts::FRAC_1_SQRT_2,
            std::f32::consts::FRAC_1_SQRT_2,
            0.0,
            0.0,
        )
        .unwrap();
        let incoming = Pga3d::point_homogeneous(1.0, 0.0, 0.0, 0.0).unwrap();
        let reflected = reflect_direction_across_plane(&incoming, &plane).unwrap();
        assert!(close3(
            ideal_direction_components(&reflected).unwrap(),
            [0.0, -1.0, 0.0],
            1e-5
        ));
        let response = space
            .trace([1.0, 3.0, 0.0], [3.0, 1.0, 0.0], options(1))
            .unwrap();
        let reflection = response.reflections().next().unwrap();
        let hit = reflection.bounces[0].point;
        assert!(close(hit[0] + hit[1], 0.0, 1e-4));
        assert!(close3(hit, [0.0, 0.0, 0.0], 1e-4));
        let expected_distance = 2.0_f32 * 10.0_f32.sqrt();
        assert!(close(reflection.distance, expected_distance, 1e-3));
        assert_eq!(response.reflections().count(), 1);
    }

    #[test]
    fn reflection_material_scales_amplitude_and_zero_reflections() {
        let strong = AcousticMaterial::new(0.5, 0.25, 0.0).unwrap();
        let weak = AcousticMaterial::new(0.25, 0.25, 0.0).unwrap();
        let strong_space = AcousticSpace::from_mesh(&wall_mesh(0.0), strong).unwrap();
        let weak_space = AcousticSpace::from_mesh(&wall_mesh(0.0), weak).unwrap();
        let source = [0.0, 1.0, 0.0];
        let listener = [2.0, 1.0, 0.0];
        let strong_response = strong_space.trace(source, listener, options(1)).unwrap();
        let weak_response = weak_space.trace(source, listener, options(1)).unwrap();
        let strong_reflection = strong_response.reflections().next().unwrap();
        let weak_reflection = weak_response.reflections().next().unwrap();
        assert!(close(
            strong_reflection.amplitude,
            weak_reflection.amplitude * 2.0,
            1e-5
        ));

        let direct_only = strong_space.trace(source, listener, options(0)).unwrap();
        assert_eq!(direct_only.paths().len(), 1);
        assert_eq!(direct_only.reflections().count(), 0);
        assert_eq!(direct_only.direct().unwrap().order, 0);

        let zero_reflection = AcousticSpace::from_mesh(
            &wall_mesh(0.0),
            AcousticMaterial::new(0.0, 0.5, 0.0).unwrap(),
        )
        .unwrap();
        let silent = zero_reflection.trace(source, listener, options(1)).unwrap();
        assert_eq!(silent.reflections().count(), 0);
        assert_eq!(silent.paths().len(), 1);
    }

    #[test]
    fn two_parallel_walls_generate_double_bounce() {
        let mesh = mesh_from_triangles(&[
            [[-10.0, 0.0, -10.0], [10.0, 0.0, -10.0], [0.0, 0.0, 10.0]],
            [[-10.0, 4.0, -10.0], [10.0, 4.0, -10.0], [0.0, 4.0, 10.0]],
        ]);
        let space = AcousticSpace::from_mesh(&mesh, AcousticMaterial::default()).unwrap();
        let response = space
            .trace([0.0, 1.0, 0.0], [0.0, 1.0, 0.0], options(2))
            .unwrap();
        assert!(!response.truncated);
        assert_eq!(response.paths().len(), 5);
        let two_bounce: Vec<_> = response.reflections().filter(|p| p.order == 2).collect();
        assert_eq!(two_bounce.len(), 2);
        for path in &two_bounce {
            assert!(close(path.distance, 8.0, 1e-3));
            assert_eq!(path.bounces.len(), 2);
        }
        assert_eq!(two_bounce[0].bounces[0].triangle, 0);
        assert_eq!(two_bounce[0].bounces[1].triangle, 1);
        assert_eq!(two_bounce[1].bounces[0].triangle, 1);
        assert_eq!(two_bounce[1].bounces[1].triangle, 0);
        assert!(close3(
            two_bounce[0].bounces[0].point,
            [0.0, 0.0, 0.0],
            1e-3
        ));
        assert!(close3(
            two_bounce[0].bounces[1].point,
            [0.0, 4.0, 0.0],
            1e-3
        ));
        assert!(close3(
            two_bounce[1].bounces[0].point,
            [0.0, 4.0, 0.0],
            1e-3
        ));
        assert!(close3(
            two_bounce[1].bounces[1].point,
            [0.0, 0.0, 0.0],
            1e-3
        ));
    }

    #[test]
    fn two_perpendicular_walls_generate_corner_bounce() {
        let mesh = mesh_from_triangles(&[
            [[0.0, -10.0, -10.0], [0.0, 10.0, -10.0], [0.0, 0.0, 10.0]],
            [[-10.0, 0.0, -10.0], [10.0, 0.0, -10.0], [0.0, 0.0, 10.0]],
        ]);
        let space = AcousticSpace::from_mesh(&mesh, AcousticMaterial::default()).unwrap();
        let response = space
            .trace([1.0, 2.0, 0.0], [3.0, 2.0, 0.0], options(2))
            .unwrap();
        let corner: Vec<_> = response
            .reflections()
            .filter(|p| p.order == 2 && p.bounces[0].triangle == 0 && p.bounces[1].triangle == 1)
            .collect();
        assert_eq!(corner.len(), 1);
        let path = corner[0];
        assert!(close3(path.bounces[0].point, [0.0, 1.0, 0.0], 1e-3));
        assert!(close3(path.bounces[1].point, [1.0, 0.0, 0.0], 1e-3));
        assert!(close(path.distance, 4.0 * SQRT_2, 1e-3));
    }

    #[test]
    fn path_and_order_limits_are_deterministic() {
        let mesh = mesh_from_triangles(&[
            [[-10.0, 0.0, -10.0], [10.0, 0.0, -10.0], [0.0, 0.0, 10.0]],
            [[-10.0, 4.0, -10.0], [10.0, 4.0, -10.0], [0.0, 4.0, 10.0]],
            [[-10.0, 8.0, -10.0], [10.0, 8.0, -10.0], [0.0, 8.0, 10.0]],
        ]);
        let space = AcousticSpace::from_mesh(&mesh, AcousticMaterial::default()).unwrap();
        let limited = AcousticOptions {
            max_paths: 3,
            max_reflections: 2,
            max_candidates: 64,
            ..AcousticOptions::default()
        };
        let response = space
            .trace([0.0, 1.0, 0.0], [0.0, 1.0, 0.0], limited)
            .unwrap();
        assert_eq!(response.paths().len(), 3);
        assert!(response.truncated);
        let orders: Vec<u32> = response.paths().iter().map(|p| p.order).collect();
        assert_eq!(orders, vec![0, 1, 1]);

        let candidate_limited = AcousticOptions {
            max_paths: 16,
            max_reflections: 2,
            max_candidates: 4,
            ..AcousticOptions::default()
        };
        let first = space
            .trace([0.0, 1.0, 0.0], [0.0, 1.0, 0.0], candidate_limited)
            .unwrap();
        let second = space
            .trace([0.0, 1.0, 0.0], [0.0, 1.0, 0.0], candidate_limited)
            .unwrap();
        assert_eq!(first, second);
        assert!(first.truncated);
        assert!(!first.paths().is_empty());
    }

    #[test]
    fn occlusion_transmission_and_absorption() {
        let source = [0.0, 1.0, 0.0];
        let listener = [0.0, -1.0, 0.0];
        let blocked = AcousticSpace::from_mesh(
            &wall_mesh(0.0),
            AcousticMaterial::new(0.2, 0.0, 0.8).unwrap(),
        )
        .unwrap();
        let blocked_response = blocked.trace(source, listener, options(0)).unwrap();
        let direct = blocked_response.direct().unwrap();
        assert!(direct.occluded);
        assert_eq!(direct.transmission, 0.0);
        assert_eq!(direct.amplitude, 0.0);

        let semi = AcousticSpace::from_mesh(
            &wall_mesh(0.0),
            AcousticMaterial::new(0.2, 0.5, 0.0).unwrap(),
        )
        .unwrap();
        let semi_response = semi.trace(source, listener, options(0)).unwrap();
        let semi_direct = semi_response.direct().unwrap();
        assert!(semi_direct.occluded);
        let attenuation = 1.0 / (1.0 + 2.0);
        assert!(close(semi_direct.transmission, 0.5, 1e-6));
        assert!(close(semi_direct.amplitude, attenuation * 0.5, 1e-5));

        let lossy = AcousticSpace::from_mesh(
            &wall_mesh(0.0),
            AcousticMaterial::new(0.0, 0.5, 0.5).unwrap(),
        )
        .unwrap();
        let lossy_response = lossy.trace(source, listener, options(0)).unwrap();
        let lossy_direct = lossy_response.direct().unwrap();
        assert!(close(lossy_direct.transmission, 0.25, 1e-6));
        assert!(close(lossy_direct.amplitude, attenuation * 0.25, 1e-5));
        assert!(lossy_direct.amplitude < semi_direct.amplitude);

        // Reflection is also attenuated by absorption.
        let reflective = AcousticSpace::from_mesh(
            &wall_mesh(0.0),
            AcousticMaterial::new(0.5, 0.25, 0.0).unwrap(),
        )
        .unwrap();
        let absorb = AcousticSpace::from_mesh(
            &wall_mesh(0.0),
            AcousticMaterial::new(0.5, 0.0, 0.5).unwrap(),
        )
        .unwrap();
        let shiny = reflective
            .trace([0.0, 1.0, 0.0], [2.0, 1.0, 0.0], options(1))
            .unwrap();
        let dull = absorb
            .trace([0.0, 1.0, 0.0], [2.0, 1.0, 0.0], options(1))
            .unwrap();
        let shiny_reflection = shiny.reflections().next().unwrap();
        let dull_reflection = dull.reflections().next().unwrap();
        assert!(close(
            dull_reflection.amplitude,
            shiny_reflection.amplitude * 0.5,
            1e-5
        ));
    }

    #[test]
    fn opaque_wall_blocks_reflection_segment() {
        let mesh = mesh_from_triangles(&[
            [[-10.0, 0.0, -10.0], [10.0, 0.0, -10.0], [0.0, 0.0, 10.0]],
            [[-10.0, 2.0, -10.0], [10.0, 2.0, -10.0], [0.0, 2.0, 10.0]],
        ]);
        let material = AcousticMaterial::new(0.5, 0.0, 0.2).unwrap();
        let space = AcousticSpace::from_mesh(&mesh, material).unwrap();
        let response = space
            .trace([0.0, 3.0, 0.0], [0.0, 3.0, 0.0], options(1))
            .unwrap();
        let reflections: Vec<_> = response.reflections().collect();
        assert_eq!(reflections.len(), 1);
        assert_eq!(reflections[0].bounces[0].triangle, 1);
        assert!(!reflections[0].occluded);
        let direct = response.direct().unwrap();
        assert!(!direct.occluded);
        assert!(close3(
            direct.arrival.direction_vector().unwrap(),
            [0.0, 0.0, 0.0],
            1e-6
        ));
    }

    #[test]
    fn opposite_sides_have_only_transmitted_direct_and_no_specular_bounce() {
        // A source and listener on opposite sides of an infinite plane wall
        // cannot have a same-side specular bounce; the direct path is filtered
        // by the wall's transmission.
        let space = AcousticSpace::from_mesh(
            &wall_mesh(0.0),
            AcousticMaterial::new(0.5, 0.5, 0.0).unwrap(),
        )
        .unwrap();
        let response = space
            .trace([0.0, 1.0, 0.0], [0.0, -1.0, 0.0], options(2))
            .unwrap();
        assert_eq!(response.reflections().count(), 0);
        let direct = response.direct().unwrap();
        assert!(direct.occluded);
        assert!(close(direct.amplitude, (1.0 / 3.0) * 0.5, 1e-5));
    }

    #[test]
    fn trace_rejects_nonfinite_inputs_and_invalid_options() {
        let space = AcousticSpace::from_mesh(&wall_mesh(0.0), AcousticMaterial::default()).unwrap();
        assert_eq!(
            space.trace([f32::NAN, 0.0, 0.0], [0.0, 0.0, 0.0], options(0)),
            Err(AcousticError::NonFinite)
        );
        assert_eq!(
            space.trace([0.0, 0.0, 0.0], [0.0, f32::INFINITY, 0.0], options(0)),
            Err(AcousticError::NonFinite)
        );
        let too_many = options(MAX_REFLECTIONS + 1);
        assert_eq!(
            space.trace([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], too_many),
            Err(AcousticError::InvalidOptions)
        );
        let zero_paths = AcousticOptions {
            max_paths: 0,
            ..AcousticOptions::default()
        };
        assert_eq!(
            space.trace([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], zero_paths),
            Err(AcousticError::InvalidOptions)
        );
        let too_many_paths = AcousticOptions {
            max_paths: MAX_PATHS_LIMIT + 1,
            ..AcousticOptions::default()
        };
        assert_eq!(
            space.trace([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], too_many_paths),
            Err(AcousticError::InvalidOptions)
        );
        let zero_candidates = AcousticOptions {
            max_candidates: 0,
            ..AcousticOptions::default()
        };
        assert_eq!(
            space.trace([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], zero_candidates),
            Err(AcousticError::InvalidOptions)
        );
        let too_many_candidates = AcousticOptions {
            max_candidates: MAX_CANDIDATE_SEQUENCES + 1,
            ..AcousticOptions::default()
        };
        assert_eq!(
            space.trace([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], too_many_candidates),
            Err(AcousticError::InvalidOptions)
        );
        let negative_amplitude = AcousticOptions {
            source_amplitude: -0.1,
            ..AcousticOptions::default()
        };
        assert_eq!(
            space.trace([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], negative_amplitude),
            Err(AcousticError::InvalidOptions)
        );
        let bad_speed = AcousticOptions {
            speed_of_sound: 0.0,
            ..AcousticOptions::default()
        };
        assert_eq!(
            space.trace([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], bad_speed),
            Err(AcousticError::InvalidOptions)
        );
        let nan_phase = AcousticOptions {
            source_phase: f32::NAN,
            ..AcousticOptions::default()
        };
        assert_eq!(
            space.trace([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], nan_phase),
            Err(AcousticError::NonFinite)
        );
    }

    #[test]
    fn mesh_geometry_errors_and_limits() {
        let material = AcousticMaterial::default();
        let valid = mesh_from_triangles(&[[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]]);
        assert!(AcousticSpace::from_mesh(&valid, material).is_ok());

        let empty = MeshAsset::new(Vec::new(), Vec::new()).unwrap();
        assert_eq!(
            AcousticSpace::from_mesh(&empty, material),
            Err(AcousticError::InvalidGeometry)
        );

        let mut odd_indices = valid.clone();
        odd_indices.indices = vec![0, 1];
        assert_eq!(
            AcousticSpace::from_mesh(&odd_indices, material),
            Err(AcousticError::InvalidGeometry)
        );

        let mut bad_index = valid.clone();
        bad_index.indices = vec![0, 1, 9];
        assert_eq!(
            AcousticSpace::from_mesh(&bad_index, material),
            Err(AcousticError::InvalidGeometry)
        );

        let mut nan_vertex = valid.clone();
        nan_vertex.vertices[0].position[0] = f32::NAN;
        assert_eq!(
            AcousticSpace::from_mesh(&nan_vertex, material),
            Err(AcousticError::NonFinite)
        );

        let collinear = mesh_from_triangles(&[[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]]);
        assert_eq!(
            AcousticSpace::from_mesh(&collinear, material),
            Err(AcousticError::InvalidGeometry)
        );
        let duplicate = mesh_from_triangles(&[[[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]]);
        assert_eq!(
            AcousticSpace::from_mesh(&duplicate, material),
            Err(AcousticError::InvalidGeometry)
        );

        let huge_triangle_count = MAX_TRIANGLES + 1;
        let mut huge_indices = Vec::with_capacity(huge_triangle_count * 3);
        for _ in 0..huge_triangle_count {
            huge_indices.extend_from_slice(&[0, 1, 2]);
        }
        let huge = MeshAsset::new(valid.vertices.clone(), huge_indices).unwrap();
        assert_eq!(
            AcousticSpace::from_mesh(&huge, material),
            Err(AcousticError::TooManyTriangles {
                count: huge_triangle_count,
                max: MAX_TRIANGLES,
            })
        );

        let mut huge_vertices = Vec::with_capacity(MAX_VERTICES + 1);
        for _ in 0..=MAX_VERTICES {
            huge_vertices.push(Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0]));
        }
        let huge_mesh = MeshAsset::new(huge_vertices, vec![0, 1, 2]).unwrap();
        assert_eq!(
            AcousticSpace::from_mesh(&huge_mesh, material),
            Err(AcousticError::TooManyVertices {
                count: MAX_VERTICES + 1,
                max: MAX_VERTICES,
            })
        );

        let overflow_vertex =
            mesh_from_triangles(&[[[-f32::MAX, 0.0, 0.0], [f32::MAX, 0.0, 0.0], [0.0, 1.0, 0.0]]]);
        assert_eq!(
            AcousticSpace::from_mesh(&overflow_vertex, material),
            Err(AcousticError::NumericOverflow)
        );
    }

    #[test]
    fn raised_limits_accept_reasonable_acoustic_config() {
        let mesh = mesh_from_triangles(&[
            [[-10.0, 0.0, -10.0], [10.0, 0.0, -10.0], [0.0, 0.0, 10.0]],
            [[-10.0, 4.0, -10.0], [10.0, 4.0, -10.0], [0.0, 4.0, 10.0]],
        ]);
        let space = AcousticSpace::from_mesh(&mesh, AcousticMaterial::default()).unwrap();
        let opts = AcousticOptions {
            max_reflections: 8,
            max_paths: 64,
            max_candidates: 16_384,
            ..AcousticOptions::default()
        };
        let first = space.trace([0.0, 1.0, 0.0], [4.0, 1.0, 2.0], opts).unwrap();
        let second = space.trace([0.0, 1.0, 0.0], [4.0, 1.0, 2.0], opts).unwrap();
        assert_eq!(first, second);
        assert!(!first.paths.is_empty());
    }

    #[test]
    fn response_is_deterministic_and_errors_display() {
        let mesh = mesh_from_triangles(&[
            [[-10.0, 0.0, -10.0], [10.0, 0.0, -10.0], [0.0, 0.0, 10.0]],
            [[-10.0, 4.0, -10.0], [10.0, 4.0, -10.0], [0.0, 4.0, 10.0]],
        ]);
        let space = AcousticSpace::from_mesh(&mesh, AcousticMaterial::default()).unwrap();
        let opts = options(2);
        let first = space.trace([0.0, 1.0, 0.0], [0.0, 1.0, 0.0], opts).unwrap();
        let second = space.trace([0.0, 1.0, 0.0], [0.0, 1.0, 0.0], opts).unwrap();
        assert_eq!(first, second);

        assert_error_trait::<AcousticError>();
        let errors = [
            AcousticError::NonFinite,
            AcousticError::NumericOverflow,
            AcousticError::InvalidMaterial,
            AcousticError::InvalidSignal,
            AcousticError::InvalidGeometry,
            AcousticError::InvalidOptions,
            AcousticError::TooManyTriangles { count: 9, max: 1 },
            AcousticError::TooManyVertices { count: 9, max: 1 },
            AcousticError::AllocationFailed,
            AcousticError::Ga(GaError::DegenerateNorm),
        ];
        for error in errors {
            assert!(!error.to_string().is_empty());
            assert!(!format!("{error:?}").is_empty());
        }
        let wrapped = AcousticError::Ga(GaError::DegenerateNorm);
        assert!(wrapped.source().is_some());
        assert!(AcousticError::NonFinite.source().is_none());
    }

    #[test]
    fn triangle_plane_is_normalized_and_vertices_lie_on_it() {
        let positions = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]];
        let triangle = AcousticTriangle::build(positions, AcousticMaterial::default()).unwrap();
        let [a, b, c, d] = triangle.plane.extract_plane().unwrap();
        assert!(close(a * a + b * b + c * c, 1.0, 1e-5));
        assert!(close(a, 0.0, 1e-5));
        assert!(close(b, 0.0, 1e-5));
        assert!(close(c, 1.0, 1e-5));
        assert!(close(d, 0.0, 1e-5));
        for vertex in triangle.vertices {
            assert!(close(
                plane_evaluation(&triangle.plane, &vertex).unwrap(),
                0.0,
                1e-5
            ));
        }
    }

    #[test]
    fn trace_benchmark_smoke_is_deterministic() {
        let wall = MeshAsset::new(
            vec![
                Vertex3::new([1.0, -1.0, -1.0], [0.0, 0.0]),
                Vertex3::new([1.0, 1.0, -1.0], [1.0, 0.0]),
                Vertex3::new([1.0, 1.0, 1.0], [1.0, 1.0]),
                Vertex3::new([1.0, -1.0, 1.0], [0.0, 1.0]),
            ],
            vec![0, 1, 2, 0, 2, 3],
        )
        .unwrap();
        let space =
            AcousticSpace::from_mesh(&wall, AcousticMaterial::new(0.7, 0.1, 0.2).unwrap()).unwrap();
        let options = AcousticOptions {
            max_reflections: 1,
            max_paths: 8,
            max_candidates: 64,
            ..AcousticOptions::default()
        };
        let mut last = 0.0f32;
        for _ in 0..128 {
            let response = space
                .trace([-1.0, 0.0, 0.0], [2.0, 0.0, 0.0], options)
                .unwrap();
            assert!(!response.paths().is_empty());
            last = response.paths().iter().map(|p| p.amplitude).sum();
            assert!(last.is_finite());
        }
        let again = space
            .trace([-1.0, 0.0, 0.0], [2.0, 0.0, 0.0], options)
            .unwrap();
        let again_energy: f32 = again.paths().iter().map(|p| p.amplitude).sum();
        assert!(close(last, again_energy, 1e-6));
    }
}
