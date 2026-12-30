//! Domain-role GA values, deterministic 3D GA fields, and GA operators.
//!
//! This module materialises the base types from ADR-013
//! (`docs/ADR/ADR-013-ga-object-algebra.md`) without any domain physics:
//!
//! - [`GaValue`] pairs a finite `PGA3D` multivector with a [`DomainRole`].
//! - [`GaField`] is a dense 3D grid of `PGA3D` samples with fixed limits and
//!   allocation-free nearest/trilinear sampling.
//! - [`GaOperator`] is an object-safe transformation rule; [`MotorOperator`]
//!   applies a rigid `PGA3D` motor sandwich and remaps the domain role.
//!
//! # Field layout and indexing
//!
//! `GaField` stores `dims = [nx, ny, nz]` samples with `1 <= nx, ny, nz <=
//! MAX_FIELD_DIM` and `nx * ny * nz <= MAX_FIELD_SAMPLES`. The flat sample
//! order is x-major inside y inside z:
//!
//! ```text
//! index(x, y, z) = x + y * nx + z * nx * ny
//! ```
//!
//! `from_fn` visits coordinates in the same deterministic order: `z` outer,
//! `y` middle, `x` inner. Sample `(x, y, z)` sits at world position
//! `origin + spacing * (x, y, z)`. Index coordinates are zero-based and each
//! axis must stay within `0..dims[axis]` for [`GaField::index`],
//! [`GaField::get`], and [`GaField::set`].
//!
//! # Sampling and clamp policy
//!
//! Sampling converts a world position to grid coordinates
//! `g = (position - origin) / spacing` per axis in `f64`, then clamps each
//! axis to `[0, dims[axis] - 1]`. Positions outside the field therefore return
//! edge values instead of extrapolating, and a non-finite grid coordinate
//! (overflow) is reported as [`GaFieldError::NumericOverflow`]. Non-finite
//! input positions are rejected with [`GaFieldError::NonFinite`].
//!
//! - [`GaField::sample_nearest`] rounds half away from zero
//!   (`f64::round`) after clamping.
//! - [`GaField::sample_trilinear`] interpolates the eight surrounding nodes
//!   with `PGA3D::scale` and `PGA3D::add` in a fixed corner order, using no
//!   heap allocation. An axis with `dims == 1` is constant along that axis,
//!   and an exact grid node is returned verbatim without interpolation.
//! - [`GaField::contains`] reports whether a finite position lies in the
//!   inclusive grid bounds `origin ..= origin + spacing * (dims - 1)`.
//!
//! # JSON schema for [`GaValue`]
//!
//! `GaValue` serialises through [`crate::json`] as schema version 1:
//!
//! ```json
//! { "schema": 1, "role": "sound", "coeffs": [16 finite numbers] }
//! ```
//!
//! Coefficient order matches [`Pga3d::coefficients()`] (blade masks `0..16`).
//! Parsing is strict: the value must be an object with exactly the keys
//! `schema`, `role`, and `coeffs`; unknown or missing keys are rejected.
//! `schema` must be exactly `1` (other versions return
//! [`GaFieldError::UnsupportedSchema`]), `role` must be a known
//! [`DomainRole`] name, and `coeffs` must be exactly 16 finite numbers that
//! fit in `f32`.
//!
//! `GaField` is intentionally not serialised in this increment; JSON support
//! for fields is deferred to a later task. Sampling and operator application
//! perform no heap allocation.

use crate::ga::{GaError, Motor, Pga3d};
use crate::json;
use std::fmt;

/// Maximum number of `PGA3D` samples stored in one [`GaField`].
pub const MAX_FIELD_SAMPLES: usize = 65_536;

/// Maximum size of a [`GaField`] along each axis (inclusive).
pub const MAX_FIELD_DIM: u32 = 64;

/// Current JSON schema version for [`GaValue`].
pub const GA_VALUE_SCHEMA: u64 = 1;

/// Semantic domain role attached to a GA value or field.
///
/// Roles label the meaning of a multivector's blades; they do not change the
/// algebra itself. Names are stable, lowercase, and case-sensitive for
/// serialization and parsing.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum DomainRole {
    /// Geometry: points, planes, directions, lines.
    Geometry,
    /// Space/mesh: volume, boundaries, material properties.
    Space,
    /// Light: directions, positions, radiance/flux.
    Light,
    /// Sound: pressure, velocity, polarization, source/listener pose.
    Sound,
    /// Animation: poses, transforms, motion state.
    Animation,
    /// User interface geometry and transforms.
    Ui,
    /// Unspecialised GA value.
    Generic,
}

impl DomainRole {
    /// Stable lowercase wire/display name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Geometry => "geometry",
            Self::Space => "space",
            Self::Light => "light",
            Self::Sound => "sound",
            Self::Animation => "animation",
            Self::Ui => "ui",
            Self::Generic => "generic",
        }
    }

    /// Parse a role name strictly (exact lowercase match).
    pub fn parse(text: &str) -> Result<Self, GaFieldError> {
        match text {
            "geometry" => Ok(Self::Geometry),
            "space" => Ok(Self::Space),
            "light" => Ok(Self::Light),
            "sound" => Ok(Self::Sound),
            "animation" => Ok(Self::Animation),
            "ui" => Ok(Self::Ui),
            "generic" => Ok(Self::Generic),
            other => Err(GaFieldError::InvalidRole(other.to_owned())),
        }
    }
}

impl fmt::Display for DomainRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Algebra kind for typed GA values.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum AlgebraKind {
    /// 3D Projective GA `(3,0,1)`, 16 coefficients.
    Pga3d,
    /// 3D Conformal GA `(4,1,0)`, 32 coefficients.
    Cga3d,
    /// Minkowski/STA-like `(3,1,0)`, 16 coefficients.
    Minkowski3p1,
    /// 2D split algebra `(1,1,0)`.
    Ga11,
    /// 1D algebra `(1,0,0)`.
    Ga10,
}

impl AlgebraKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pga3d => "pga3d",
            Self::Cga3d => "cga3d",
            Self::Minkowski3p1 => "minkowski3p1",
            Self::Ga11 => "ga11",
            Self::Ga10 => "ga10",
        }
    }

    pub fn parse(text: &str) -> Result<Self, GaFieldError> {
        match text {
            "pga3d" => Ok(Self::Pga3d),
            "cga3d" => Ok(Self::Cga3d),
            "minkowski3p1" => Ok(Self::Minkowski3p1),
            "ga11" => Ok(Self::Ga11),
            "ga10" => Ok(Self::Ga10),
            other => Err(GaFieldError::InvalidAlgebra(other.to_owned())),
        }
    }

    /// Expected coefficient count for the algebra.
    #[must_use]
    pub const fn coefficient_count(self) -> usize {
        match self {
            Self::Pga3d | Self::Minkowski3p1 => 16,
            Self::Cga3d => 32,
            Self::Ga11 => 4,
            Self::Ga10 => 2,
        }
    }
}

impl fmt::Display for AlgebraKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Geometric/semantic kind of a GA object.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum GeometryKind {
    Scalar,
    Point,
    Direction,
    Plane,
    Line,
    Sphere,
    Circle,
    Motor,
    Field,
    Unknown,
}

impl GeometryKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Point => "point",
            Self::Direction => "direction",
            Self::Plane => "plane",
            Self::Line => "line",
            Self::Sphere => "sphere",
            Self::Circle => "circle",
            Self::Motor => "motor",
            Self::Field => "field",
            Self::Unknown => "unknown",
        }
    }

    pub fn parse(text: &str) -> Result<Self, GaFieldError> {
        match text {
            "scalar" => Ok(Self::Scalar),
            "point" => Ok(Self::Point),
            "direction" => Ok(Self::Direction),
            "plane" => Ok(Self::Plane),
            "line" => Ok(Self::Line),
            "sphere" => Ok(Self::Sphere),
            "circle" => Ok(Self::Circle),
            "motor" => Ok(Self::Motor),
            "field" => Ok(Self::Field),
            "unknown" => Ok(Self::Unknown),
            other => Err(GaFieldError::InvalidGeometryKind(other.to_owned())),
        }
    }
}

impl fmt::Display for GeometryKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Grade mask bitset (`bit g` set means grade `g` is allowed/present).
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct GradeMask(pub u16);

impl GradeMask {
    pub const ANY: Self = Self(u16::MAX);
    pub const SCALAR: Self = Self(1 << 0);

    #[must_use]
    pub const fn contains_grade(self, grade: u8) -> bool {
        if grade >= 16 {
            return false;
        }
        (self.0 & (1u16 << grade)) != 0
    }

    #[must_use]
    pub const fn from_grades(grades: &[u8]) -> Self {
        let mut bits = 0u16;
        let mut i = 0usize;
        while i < grades.len() {
            let g = grades[i];
            if g < 16 {
                bits |= 1u16 << g;
            }
            i += 1;
        }
        Self(bits)
    }
}

impl fmt::Display for GradeMask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "0x{:04x}", self.0)
    }
}

/// Coordinate frame identifier (ADR-016 D2). `WORLD` is the default root frame.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Ord, PartialOrd)]
pub struct FrameId(pub u32);

impl FrameId {
    pub const WORLD: Self = Self(0);
}

/// Unit system identifier (ADR-016 D2). `WORLD` is the default world unit system.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Ord, PartialOrd)]
pub struct UnitSystemId(pub u16);

impl UnitSystemId {
    pub const WORLD: Self = Self(0);
}

/// Clock identifier for typed time points.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Ord, PartialOrd)]
pub struct ClockId(pub u16);

impl ClockId {
    pub const SIMULATION: Self = Self(0);
}

/// Typed time point in a specific clock domain.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct TimePoint {
    pub clock: ClockId,
    pub ticks: i64,
}

impl TimePoint {
    #[must_use]
    pub const fn new(clock: ClockId, ticks: i64) -> Self {
        Self { clock, ticks }
    }
}

/// Object context (frame/units/time). Missing time means "static/untimed".
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ObjectContext {
    pub frame: FrameId,
    pub units: UnitSystemId,
    pub time: Option<TimePoint>,
}

impl ObjectContext {
    #[must_use]
    pub const fn world() -> Self {
        Self {
            frame: FrameId::WORLD,
            units: UnitSystemId::WORLD,
            time: None,
        }
    }

    /// Compatibility contract:
    ///
    /// - frame and unit system must match exactly;
    /// - time is compatible when either side is untimed (`None`) or both are the same clock+ticks.
    ///
    /// This keeps static geometry interoperable while preventing accidental cross-frame/cross-unit ops.
    pub fn ensure_compatible(&self, other: &Self) -> Result<(), GaFieldError> {
        if self.frame != other.frame || self.units != other.units {
            return Err(GaFieldError::ContextMismatch {
                left: *self,
                right: *other,
            });
        }
        match (self.time, other.time) {
            (Some(a), Some(b)) if a != b => Err(GaFieldError::ContextMismatch {
                left: *self,
                right: *other,
            }),
            _ => Ok(()),
        }
    }
}

impl Default for ObjectContext {
    fn default() -> Self {
        Self::world()
    }
}

/// Optional unit/scale metadata. This is descriptive metadata, not automatic
/// unit conversion.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Default)]
pub enum UnitDimension {
    #[default]
    Dimensionless,
    Meter,
    Second,
    MeterPerSecond,
    Radian,
}

impl UnitDimension {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dimensionless => "dimensionless",
            Self::Meter => "meter",
            Self::Second => "second",
            Self::MeterPerSecond => "meter_per_second",
            Self::Radian => "radian",
        }
    }

    pub fn parse(text: &str) -> Result<Self, GaFieldError> {
        match text {
            "dimensionless" => Ok(Self::Dimensionless),
            "meter" => Ok(Self::Meter),
            "second" => Ok(Self::Second),
            "meter_per_second" => Ok(Self::MeterPerSecond),
            "radian" => Ok(Self::Radian),
            other => Err(GaFieldError::InvalidUnit(other.to_owned())),
        }
    }
}

impl fmt::Display for UnitDimension {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Typed descriptor for a GA value.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct GaValueDescriptor {
    pub algebra: AlgebraKind,
    pub geometry: GeometryKind,
    pub grade_mask: GradeMask,
    pub unit: UnitDimension,
}

impl GaValueDescriptor {
    #[must_use]
    pub const fn new(
        algebra: AlgebraKind,
        geometry: GeometryKind,
        grade_mask: GradeMask,
        unit: UnitDimension,
    ) -> Self {
        Self {
            algebra,
            geometry,
            grade_mask,
            unit,
        }
    }

    #[must_use]
    pub const fn pga3d_unknown() -> Self {
        Self {
            algebra: AlgebraKind::Pga3d,
            geometry: GeometryKind::Unknown,
            grade_mask: GradeMask::ANY,
            unit: UnitDimension::Dimensionless,
        }
    }
}

/// Typed errors returned by GA value, field, operator, and JSON operations.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GaFieldError {
    /// An input or result contained `NaN` or infinity.
    NonFinite,
    /// A domain role name is unknown or invalid.
    InvalidRole(String),
    /// Algebra kind name is unknown or invalid.
    InvalidAlgebra(String),
    /// Geometry kind name is unknown or invalid.
    InvalidGeometryKind(String),
    /// Unit dimension name is unknown or invalid.
    InvalidUnit(String),
    /// Field dimensions are zero or exceed [`MAX_FIELD_DIM`].
    InvalidDims([u32; 3]),
    /// The requested field volume exceeds [`MAX_FIELD_SAMPLES`] or overflows.
    TooManySamples,
    /// Field spacing is not strictly positive on every axis.
    InvalidSpacing,
    /// Sample vector length does not match `dims[0] * dims[1] * dims[2]`.
    SampleCountMismatch { expected: usize, actual: usize },
    /// Field index coordinates are outside `0..dims`.
    IndexOutOfBounds { coords: [u32; 3], dims: [u32; 3] },
    /// An operator received a value with the wrong domain role.
    OperatorRoleMismatch {
        expected: DomainRole,
        actual: DomainRole,
    },
    /// An operator received a value with the wrong algebra.
    OperatorAlgebraMismatch {
        expected: AlgebraKind,
        actual: AlgebraKind,
    },
    /// An operator received a value with the wrong geometry kind.
    OperatorGeometryMismatch {
        expected: GeometryKind,
        actual: GeometryKind,
    },
    /// A value does not satisfy the required grade mask.
    GradeMismatch {
        expected: GradeMask,
        actual: GradeMask,
    },
    /// A value has an invalid descriptor for the current multivector.
    InvalidDescriptor(String),
    /// Object contexts are incompatible (frame/units/time).
    ContextMismatch {
        left: ObjectContext,
        right: ObjectContext,
    },
    /// Invalid object context (reserved for strict validation).
    InvalidContext(String),
    /// A motor was degenerate or not a valid unit versor; the inner error is
    /// available via [`std::error::Error::source`].
    InvalidMotor(GaError),
    /// A numeric operation overflowed `f32` or produced a non-finite result.
    NumericOverflow,
    /// Reserve for a field sample buffer failed.
    AllocationFailed,
    /// JSON structure, field set, type, length, or coefficient was invalid.
    InvalidJson(String),
    /// JSON schema version is not supported.
    UnsupportedSchema(u64),
}

impl fmt::Display for GaFieldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite => f.write_str("non-finite GA field value"),
            Self::InvalidRole(role) => write!(f, "invalid domain role '{role}'"),
            Self::InvalidAlgebra(kind) => write!(f, "неизвестный тип алгебры GA: '{kind}'"),
            Self::InvalidGeometryKind(kind) => {
                write!(f, "неизвестный геометрический тип GA: '{kind}'")
            }
            Self::InvalidUnit(unit) => write!(f, "неизвестная единица измерения GA: '{unit}'"),
            Self::InvalidDims(dims) => write!(
                f,
                "invalid field dimensions [{}, {}, {}]: each axis must be in 1..={}",
                dims[0], dims[1], dims[2], MAX_FIELD_DIM
            ),
            Self::TooManySamples => {
                write!(f, "field exceeds the limit of {MAX_FIELD_SAMPLES} samples")
            }
            Self::InvalidSpacing => {
                f.write_str("field spacing must be finite and strictly positive")
            }
            Self::SampleCountMismatch { expected, actual } => write!(
                f,
                "field sample count mismatch: expected {expected}, got {actual}"
            ),
            Self::IndexOutOfBounds { coords, dims } => write!(
                f,
                "field index [{}, {}, {}] is outside [{} x {} x {}]",
                coords[0], coords[1], coords[2], dims[0], dims[1], dims[2]
            ),
            Self::OperatorRoleMismatch { expected, actual } => {
                write!(f, "operator expects role '{expected}', got '{actual}'")
            }
            Self::OperatorAlgebraMismatch { expected, actual } => {
                write!(
                    f,
                    "несовместимая алгебра GA: ожидалась '{expected}', получена '{actual}'"
                )
            }
            Self::OperatorGeometryMismatch { expected, actual } => {
                write!(f, "несовместимый геометрический тип GA: ожидался '{expected}', получен '{actual}'")
            }
            Self::GradeMismatch { expected, actual } => {
                write!(
                    f,
                    "несовместимая града GA: ожидалась маска {expected}, получена {actual}"
                )
            }
            Self::InvalidDescriptor(message) => write!(f, "недопустимый дескриптор GA: {message}"),
            Self::ContextMismatch { left, right } => write!(
                f,
                "несовместимый контекст GA-объекта: frame {}/{:?} units {}/{} time {:?}/{:?}",
                left.frame.0, right.frame.0, left.units.0, right.units.0, left.time, right.time
            ),
            Self::InvalidContext(message) => {
                write!(f, "недопустимый контекст GA-объекта: {message}")
            }
            Self::InvalidMotor(error) => write!(f, "invalid GA motor: {error}"),
            Self::NumericOverflow => f.write_str("numeric overflow in GA field operation"),
            Self::AllocationFailed => f.write_str("failed to allocate GA field samples"),
            Self::InvalidJson(message) => write!(f, "invalid GA JSON value: {message}"),
            Self::UnsupportedSchema(version) => {
                write!(f, "unsupported GA JSON schema version {version}")
            }
        }
    }
}

impl std::error::Error for GaFieldError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidMotor(error) => Some(error),
            _ => None,
        }
    }
}

impl From<GaError> for GaFieldError {
    fn from(error: GaError) -> Self {
        match error {
            GaError::NonFinite => Self::NonFinite,
            other => Self::InvalidMotor(other),
        }
    }
}

fn map_json_error(error: json::JsonError) -> GaFieldError {
    GaFieldError::InvalidJson(error.to_string())
}

fn map_ga_numeric(error: GaError) -> GaFieldError {
    match error {
        GaError::NonFinite => GaFieldError::NumericOverflow,
        other => GaFieldError::InvalidMotor(other),
    }
}

fn validate_sample(sample: &Pga3d) -> Result<(), GaFieldError> {
    sample.validate().map_err(|_| GaFieldError::NonFinite)
}

/// Validated `PGA3D` multivector tagged with a semantic domain role.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaValue {
    value: Pga3d,
    role: DomainRole,
    descriptor: GaValueDescriptor,
    context: ObjectContext,
}

impl GaValue {
    /// Construct a value, rejecting non-finite coefficients.
    ///
    /// Backward-compatible constructor: descriptor defaults to PGA3D/Unknown,
    /// context defaults to [`ObjectContext::world()`].
    pub fn new(value: Pga3d, role: DomainRole) -> Result<Self, GaFieldError> {
        validate_sample(&value)?;
        Ok(Self {
            value,
            role,
            descriptor: GaValueDescriptor::pga3d_unknown(),
            context: ObjectContext::world(),
        })
    }

    /// Construct a typed value with explicit descriptor.
    pub fn typed(
        value: Pga3d,
        role: DomainRole,
        descriptor: GaValueDescriptor,
    ) -> Result<Self, GaFieldError> {
        Self::typed_with_context(value, role, descriptor, ObjectContext::world())
    }

    /// Construct a typed value with explicit descriptor and context.
    pub fn typed_with_context(
        value: Pga3d,
        role: DomainRole,
        descriptor: GaValueDescriptor,
        context: ObjectContext,
    ) -> Result<Self, GaFieldError> {
        validate_sample(&value)?;
        if descriptor.algebra != AlgebraKind::Pga3d {
            return Err(GaFieldError::InvalidDescriptor(format!(
                "алгебра {} несовместима с Pga3d-значением GaValue (ожидалось {} коэффициентов, поддерживается только pga3d)",
                descriptor.algebra,
                Pga3d::COEFFICIENT_COUNT
            )));
        }
        Ok(Self {
            value,
            role,
            descriptor,
            context,
        })
    }
    /// Borrow the underlying multivector.
    #[must_use]
    pub const fn value(&self) -> &Pga3d {
        &self.value
    }

    /// Borrow the raw underlying multivector (alias of [`Self::value`]).
    #[must_use]
    pub const fn raw(&self) -> &Pga3d {
        &self.value
    }

    /// Copy out the underlying multivector.
    #[must_use]
    pub const fn into_value(self) -> Pga3d {
        self.value
    }

    /// Semantic domain role.
    #[must_use]
    pub const fn role(&self) -> DomainRole {
        self.role
    }

    /// Typed descriptor (algebra/geometry/grade/unit metadata).
    #[must_use]
    pub const fn descriptor(&self) -> GaValueDescriptor {
        self.descriptor
    }

    #[must_use]
    pub const fn algebra(&self) -> AlgebraKind {
        self.descriptor.algebra
    }

    #[must_use]
    pub const fn geometry_kind(&self) -> GeometryKind {
        self.descriptor.geometry
    }

    #[must_use]
    pub const fn grade_mask(&self) -> GradeMask {
        self.descriptor.grade_mask
    }

    #[must_use]
    pub const fn unit(&self) -> UnitDimension {
        self.descriptor.unit
    }

    /// Object context (frame/unit system/time metadata).
    #[must_use]
    pub const fn context(&self) -> ObjectContext {
        self.context
    }

    /// Return the same value with a different context.
    #[must_use]
    pub const fn with_context(self, context: ObjectContext) -> Self {
        Self {
            value: self.value,
            role: self.role,
            descriptor: self.descriptor,
            context,
        }
    }

    /// Return the same multivector with a different domain role.
    #[must_use]
    pub const fn with_role(self, role: DomainRole) -> Self {
        Self {
            value: self.value,
            role,
            descriptor: self.descriptor,
            context: self.context,
        }
    }

    /// Explicit role remap (keeps descriptor/context). Use when role transition is intentional.
    #[must_use]
    pub const fn map_role(self, role: DomainRole) -> Self {
        self.with_role(role)
    }

    /// Approximate component-wise equality of multivector and role.
    ///
    /// Returns `false` for different roles or a negative/non-finite tolerance.
    /// Descriptor and context are not compared for backward compatibility.
    #[must_use]
    pub fn approx_eq(&self, rhs: &Self, tolerance: f32) -> bool {
        self.role == rhs.role && self.value.approx_eq(&rhs.value, tolerance)
    }

    /// Serialize to the schema-1 JSON representation.
    ///
    /// The object contains exactly `schema` (`1`), `role`, and `coeffs` (16
    /// numbers in [`Pga3d::coefficients()`] order). Descriptor metadata is not
    /// included for backward compatibility; use [`Self::to_typed_json_value`].
    pub fn to_json_value(&self) -> Result<json::Value, GaFieldError> {
        use json::Value as Json;
        self.value.validate().map_err(|_| GaFieldError::NonFinite)?;
        let mut object = Json::object();
        object
            .insert(
                "schema",
                Json::number(GA_VALUE_SCHEMA as f64).map_err(map_json_error)?,
            )
            .map_err(map_json_error)?;
        object
            .insert("role", Json::string(self.role.as_str()))
            .map_err(map_json_error)?;
        let coeffs = self
            .value
            .coefficients()
            .iter()
            .map(|coefficient| Json::number(f64::from(*coefficient)).map_err(map_json_error))
            .collect::<Result<Vec<_>, GaFieldError>>()?;
        object
            .insert("coeffs", Json::Array(coeffs))
            .map_err(map_json_error)?;
        Ok(object)
    }

    /// Serialize to schema-2 JSON representation including typed descriptor.
    pub fn to_typed_json_value(&self) -> Result<json::Value, GaFieldError> {
        use json::Value as Json;
        self.value.validate().map_err(|_| GaFieldError::NonFinite)?;
        let mut object = Json::object();
        object
            .insert("schema", Json::number(2.0).map_err(map_json_error)?)
            .map_err(map_json_error)?;
        object
            .insert("role", Json::string(self.role.as_str()))
            .map_err(map_json_error)?;
        let coeffs = self
            .value
            .coefficients()
            .iter()
            .map(|coefficient| Json::number(f64::from(*coefficient)).map_err(map_json_error))
            .collect::<Result<Vec<_>, GaFieldError>>()?;
        object
            .insert("coeffs", Json::Array(coeffs))
            .map_err(map_json_error)?;
        let mut desc = Json::object();
        desc.insert("algebra", Json::string(self.descriptor.algebra.as_str()))
            .map_err(map_json_error)?;
        desc.insert("geometry", Json::string(self.descriptor.geometry.as_str()))
            .map_err(map_json_error)?;
        desc.insert(
            "grade_mask",
            Json::number(f64::from(self.descriptor.grade_mask.0)).map_err(map_json_error)?,
        )
        .map_err(map_json_error)?;
        desc.insert("unit", Json::string(self.descriptor.unit.as_str()))
            .map_err(map_json_error)?;
        object.insert("descriptor", desc).map_err(map_json_error)?;
        object
            .insert(
                "frame",
                Json::number(f64::from(self.context.frame.0)).map_err(map_json_error)?,
            )
            .map_err(map_json_error)?;
        object
            .insert(
                "unit_system",
                Json::number(f64::from(self.context.units.0)).map_err(map_json_error)?,
            )
            .map_err(map_json_error)?;
        let time_value = match self.context.time {
            Some(time) => {
                let mut t = Json::object();
                t.insert(
                    "clock",
                    Json::number(f64::from(time.clock.0)).map_err(map_json_error)?,
                )
                .map_err(map_json_error)?;
                t.insert(
                    "ticks",
                    Json::number(time.ticks as f64).map_err(map_json_error)?,
                )
                .map_err(map_json_error)?;
                t
            }
            None => Json::Null,
        };
        object.insert("time", time_value).map_err(map_json_error)?;
        Ok(object)
    }

    /// Parse schema-1 (legacy) or schema-2 (typed) JSON representation.
    ///
    /// Unknown keys, missing keys, wrong types, non-finite coefficients or
    /// coefficients outside `f32` range, and invalid roles are rejected.
    pub fn from_json_value(value: &json::Value) -> Result<Self, GaFieldError> {
        let entries = value
            .as_object()
            .ok_or_else(|| GaFieldError::InvalidJson("expected a JSON object".into()))?;
        for (key, _) in entries {
            if !matches!(
                key.as_str(),
                "schema" | "role" | "coeffs" | "descriptor" | "frame" | "unit_system" | "time"
            ) {
                return Err(GaFieldError::InvalidJson(format!("unknown field '{key}'")));
            }
        }
        let version_u64 = parse_schema_version(value)?;
        let role = DomainRole::parse(
            value
                .get("role")
                .and_then(json::Value::as_str)
                .ok_or_else(|| GaFieldError::InvalidJson("'role' must be a string".into()))?,
        )?;
        let multivector = parse_ga_value_coeffs(value)?;
        let descriptor = parse_ga_value_descriptor(value, version_u64)?;
        let context = parse_ga_value_context(value, version_u64)?;
        if version_u64 == 1 {
            Ok(Self {
                value: multivector,
                role,
                descriptor,
                context,
            })
        } else {
            Self::typed_with_context(multivector, role, descriptor, context)
        }
    }
}

fn parse_schema_version(value: &json::Value) -> Result<u64, GaFieldError> {
    let schema = value
        .get("schema")
        .ok_or_else(|| GaFieldError::InvalidJson("missing field 'schema'".into()))?;
    let json::Value::Number(version) = schema else {
        return Err(GaFieldError::InvalidJson(
            "'schema' must be a number".into(),
        ));
    };
    if !version.is_finite() {
        return Err(GaFieldError::InvalidJson("'schema' must be finite".into()));
    }
    let version_u64 = if *version >= 0.0 && version.fract() == 0.0 && *version <= u64::MAX as f64 {
        *version as u64
    } else {
        return Err(GaFieldError::InvalidJson(
            "'schema' must be a non-negative integer".into(),
        ));
    };
    if version_u64 != GA_VALUE_SCHEMA && version_u64 != 2 {
        return Err(GaFieldError::UnsupportedSchema(version_u64));
    }
    Ok(version_u64)
}

fn parse_ga_value_coeffs(value: &json::Value) -> Result<Pga3d, GaFieldError> {
    let coeffs_value = value
        .get("coeffs")
        .ok_or_else(|| GaFieldError::InvalidJson("missing field 'coeffs'".into()))?;
    let coeffs_array = coeffs_value
        .as_array()
        .ok_or_else(|| GaFieldError::InvalidJson("'coeffs' must be an array".into()))?;
    if coeffs_array.len() != Pga3d::COEFFICIENT_COUNT {
        return Err(GaFieldError::InvalidJson(format!(
            "'coeffs' must contain {} numbers, got {}",
            Pga3d::COEFFICIENT_COUNT,
            coeffs_array.len()
        )));
    }
    let mut coefficients = [0.0f32; Pga3d::COEFFICIENT_COUNT];
    for (index, item) in coeffs_array.iter().enumerate() {
        let json::Value::Number(number) = item else {
            return Err(GaFieldError::InvalidJson(format!(
                "coefficient {index} must be a number"
            )));
        };
        if !number.is_finite() {
            return Err(GaFieldError::NonFinite);
        }
        let coefficient = *number as f32;
        if !coefficient.is_finite() {
            return Err(GaFieldError::NonFinite);
        }
        coefficients[index] = coefficient;
    }
    Pga3d::from_coefficients(coefficients).map_err(GaFieldError::from)
}

fn parse_u64_field(value: &json::Value, key: &str) -> Result<u64, GaFieldError> {
    let raw = value
        .get(key)
        .ok_or_else(|| GaFieldError::InvalidJson(format!("missing field '{key}'")))?;
    let json::Value::Number(number) = raw else {
        return Err(GaFieldError::InvalidJson(format!(
            "'{key}' must be a number"
        )));
    };
    if !number.is_finite() || *number < 0.0 || number.fract() != 0.0 || *number > u64::MAX as f64 {
        return Err(GaFieldError::InvalidJson(format!(
            "'{key}' must be a non-negative integer"
        )));
    }
    Ok(*number as u64)
}

fn parse_ga_value_descriptor(
    value: &json::Value,
    version_u64: u64,
) -> Result<GaValueDescriptor, GaFieldError> {
    if version_u64 == 1 {
        if value.get("descriptor").is_some() {
            return Err(GaFieldError::InvalidJson(
                "schema 1 must not contain 'descriptor'".into(),
            ));
        }
        return Ok(GaValueDescriptor::pga3d_unknown());
    }
    let desc_value = value
        .get("descriptor")
        .ok_or_else(|| GaFieldError::InvalidJson("missing field 'descriptor'".into()))?;
    let desc_obj = desc_value
        .as_object()
        .ok_or_else(|| GaFieldError::InvalidJson("'descriptor' must be an object".into()))?;
    for (key, _) in desc_obj {
        if !matches!(key.as_str(), "algebra" | "geometry" | "grade_mask" | "unit") {
            return Err(GaFieldError::InvalidJson(format!(
                "unknown descriptor field '{key}'"
            )));
        }
    }
    let algebra = AlgebraKind::parse(
        desc_value
            .get("algebra")
            .and_then(json::Value::as_str)
            .ok_or_else(|| {
                GaFieldError::InvalidJson("'descriptor.algebra' must be a string".into())
            })?,
    )?;
    let geometry = GeometryKind::parse(
        desc_value
            .get("geometry")
            .and_then(json::Value::as_str)
            .ok_or_else(|| {
                GaFieldError::InvalidJson("'descriptor.geometry' must be a string".into())
            })?,
    )?;
    let grade_mask_num = parse_u64_field(desc_value, "grade_mask")?;
    if grade_mask_num > u64::from(u16::MAX) {
        return Err(GaFieldError::InvalidJson(
            "'descriptor.grade_mask' is out of range".into(),
        ));
    }
    let unit = UnitDimension::parse(
        desc_value
            .get("unit")
            .and_then(json::Value::as_str)
            .ok_or_else(|| {
                GaFieldError::InvalidJson("'descriptor.unit' must be a string".into())
            })?,
    )?;
    Ok(GaValueDescriptor::new(
        algebra,
        geometry,
        GradeMask(grade_mask_num as u16),
        unit,
    ))
}

fn parse_ga_value_context(
    value: &json::Value,
    version_u64: u64,
) -> Result<ObjectContext, GaFieldError> {
    if version_u64 == 1 {
        if value.get("frame").is_some()
            || value.get("unit_system").is_some()
            || value.get("time").is_some()
        {
            return Err(GaFieldError::InvalidJson(
                "schema 1 must not contain context fields".into(),
            ));
        }
        return Ok(ObjectContext::world());
    }
    let frame_num = parse_u64_field(value, "frame")?;
    if frame_num > u64::from(u32::MAX) {
        return Err(GaFieldError::InvalidJson("'frame' is out of range".into()));
    }
    let units_num = parse_u64_field(value, "unit_system")?;
    if units_num > u64::from(u16::MAX) {
        return Err(GaFieldError::InvalidJson(
            "'unit_system' is out of range".into(),
        ));
    }
    let time_value = value
        .get("time")
        .ok_or_else(|| GaFieldError::InvalidJson("missing field 'time'".into()))?;
    let time = match time_value {
        json::Value::Null => None,
        json::Value::Object(_) => {
            let obj = time_value
                .as_object()
                .ok_or_else(|| GaFieldError::InvalidJson("'time' must be null or object".into()))?;
            for (key, _) in obj {
                if !matches!(key.as_str(), "clock" | "ticks") {
                    return Err(GaFieldError::InvalidJson(format!(
                        "unknown time field '{key}'"
                    )));
                }
            }
            let clock = parse_u64_field(time_value, "clock")?;
            if clock > u64::from(u16::MAX) {
                return Err(GaFieldError::InvalidJson(
                    "'time.clock' is out of range".into(),
                ));
            }
            let ticks_raw = time_value
                .get("ticks")
                .ok_or_else(|| GaFieldError::InvalidJson("missing field 'time.ticks'".into()))?;
            let json::Value::Number(ticks_num) = ticks_raw else {
                return Err(GaFieldError::InvalidJson(
                    "'time.ticks' must be a number".into(),
                ));
            };
            if !ticks_num.is_finite()
                || ticks_num.fract() != 0.0
                || *ticks_num < (i64::MIN as f64)
                || *ticks_num > (i64::MAX as f64)
            {
                return Err(GaFieldError::InvalidJson(
                    "'time.ticks' must be an integer".into(),
                ));
            }
            Some(TimePoint::new(ClockId(clock as u16), *ticks_num as i64))
        }
        _ => {
            return Err(GaFieldError::InvalidJson(
                "'time' must be null or an object".into(),
            ))
        }
    };
    Ok(ObjectContext {
        frame: FrameId(frame_num as u32),
        units: UnitSystemId(units_num as u16),
        time,
    })
}

fn ensure_typed_value(
    value: &GaValue,
    algebra: AlgebraKind,
    geometry: GeometryKind,
    grade_mask: GradeMask,
) -> Result<(), GaFieldError> {
    if value.algebra() != algebra {
        return Err(GaFieldError::OperatorAlgebraMismatch {
            expected: algebra,
            actual: value.algebra(),
        });
    }
    if value.geometry_kind() != geometry && value.geometry_kind() != GeometryKind::Unknown {
        return Err(GaFieldError::OperatorGeometryMismatch {
            expected: geometry,
            actual: value.geometry_kind(),
        });
    }
    let actual = value.grade_mask().0;
    let allowed = grade_mask.0;
    if allowed != GradeMask::ANY.0 && (actual & !allowed) != 0 {
        return Err(GaFieldError::GradeMismatch {
            expected: grade_mask,
            actual: value.grade_mask(),
        });
    }
    Ok(())
}

/// Typed 3D point wrapper (PGA3D point, grade 3).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point3 {
    coords: [f32; 3],
}

impl Point3 {
    pub fn new(x: f32, y: f32, z: f32) -> Result<Self, GaFieldError> {
        Pga3d::point(x, y, z).map_err(GaFieldError::from)?;
        Ok(Self { coords: [x, y, z] })
    }

    #[must_use]
    pub const fn coords(self) -> [f32; 3] {
        self.coords
    }

    pub fn to_ga_value(self, role: DomainRole) -> Result<GaValue, GaFieldError> {
        let mv = Pga3d::point(self.coords[0], self.coords[1], self.coords[2])
            .map_err(GaFieldError::from)?;
        GaValue::typed(
            mv,
            role,
            GaValueDescriptor::new(
                AlgebraKind::Pga3d,
                GeometryKind::Point,
                GradeMask::from_grades(&[3]),
                UnitDimension::Meter,
            ),
        )
    }

    pub fn try_from_ga_value(value: &GaValue) -> Result<Self, GaFieldError> {
        ensure_typed_value(
            value,
            AlgebraKind::Pga3d,
            GeometryKind::Point,
            GradeMask::from_grades(&[3]),
        )?;
        let coords = value
            .value()
            .extract_point(crate::ga::EPSILON)
            .map_err(GaFieldError::from)?;
        Ok(Self { coords })
    }
}

/// Typed 3D plane wrapper (PGA3D plane, grade 1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plane3 {
    normal: [f32; 3],
    offset: f32,
}

impl Plane3 {
    pub fn new(normal: [f32; 3], offset: f32) -> Result<Self, GaFieldError> {
        let mv =
            Pga3d::plane(normal[0], normal[1], normal[2], offset).map_err(GaFieldError::from)?;
        let [a, b, c, d] = mv.extract_plane().map_err(GaFieldError::from)?;
        Ok(Self {
            normal: [a, b, c],
            offset: d,
        })
    }

    #[must_use]
    pub const fn normal(self) -> [f32; 3] {
        self.normal
    }

    #[must_use]
    pub const fn offset(self) -> f32 {
        self.offset
    }

    pub fn to_ga_value(self, role: DomainRole) -> Result<GaValue, GaFieldError> {
        let mv = Pga3d::plane(self.normal[0], self.normal[1], self.normal[2], self.offset)
            .map_err(GaFieldError::from)?;
        GaValue::typed(
            mv,
            role,
            GaValueDescriptor::new(
                AlgebraKind::Pga3d,
                GeometryKind::Plane,
                GradeMask::from_grades(&[1]),
                UnitDimension::Meter,
            ),
        )
    }

    pub fn try_from_ga_value(value: &GaValue) -> Result<Self, GaFieldError> {
        ensure_typed_value(
            value,
            AlgebraKind::Pga3d,
            GeometryKind::Plane,
            GradeMask::from_grades(&[1]),
        )?;
        let [a, b, c, d] = value.value().extract_plane().map_err(GaFieldError::from)?;
        Ok(Self {
            normal: [a, b, c],
            offset: d,
        })
    }
}

/// Typed 3D direction/free-vector wrapper (PGA3D grade-1 Euclidean vector).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Direction3 {
    coords: [f32; 3],
}

impl Direction3 {
    pub fn new(x: f32, y: f32, z: f32) -> Result<Self, GaFieldError> {
        let mv = Pga3d::vector(x, y, z).map_err(GaFieldError::from)?;
        let [x, y, z] = mv.extract_vector().map_err(GaFieldError::from)?;
        Ok(Self { coords: [x, y, z] })
    }

    #[must_use]
    pub const fn coords(self) -> [f32; 3] {
        self.coords
    }

    pub fn to_ga_value(self, role: DomainRole) -> Result<GaValue, GaFieldError> {
        let mv = Pga3d::vector(self.coords[0], self.coords[1], self.coords[2])
            .map_err(GaFieldError::from)?;
        GaValue::typed(
            mv,
            role,
            GaValueDescriptor::new(
                AlgebraKind::Pga3d,
                GeometryKind::Direction,
                GradeMask::from_grades(&[1]),
                UnitDimension::Meter,
            ),
        )
    }

    pub fn try_from_ga_value(value: &GaValue) -> Result<Self, GaFieldError> {
        ensure_typed_value(
            value,
            AlgebraKind::Pga3d,
            GeometryKind::Direction,
            GradeMask::from_grades(&[1]),
        )?;
        let coords = value.value().extract_vector().map_err(GaFieldError::from)?;
        Ok(Self { coords })
    }
}

/// Typed rigid motor/pose wrapper (PGA3D even versor, grades 0/2/4).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotorPose {
    motor: Motor,
}

impl MotorPose {
    pub fn from_motor(motor: Motor) -> Result<Self, GaFieldError> {
        let motor = motor.normalize().map_err(GaFieldError::InvalidMotor)?;
        Ok(Self { motor })
    }

    pub fn from_multivector(mv: Pga3d) -> Result<Self, GaFieldError> {
        let motor = Motor::from_multivector(mv).map_err(GaFieldError::InvalidMotor)?;
        Ok(Self { motor })
    }

    #[must_use]
    pub const fn motor(self) -> Motor {
        self.motor
    }

    pub fn to_ga_value(self, role: DomainRole) -> Result<GaValue, GaFieldError> {
        GaValue::typed(
            *self.motor.multivector(),
            role,
            GaValueDescriptor::new(
                AlgebraKind::Pga3d,
                GeometryKind::Motor,
                GradeMask::from_grades(&[0, 2, 4]),
                UnitDimension::Dimensionless,
            ),
        )
    }

    pub fn try_from_ga_value(value: &GaValue) -> Result<Self, GaFieldError> {
        ensure_typed_value(
            value,
            AlgebraKind::Pga3d,
            GeometryKind::Motor,
            GradeMask::from_grades(&[0, 2, 4]),
        )?;
        let motor =
            Motor::from_multivector(value.into_value()).map_err(GaFieldError::InvalidMotor)?;
        Ok(Self { motor })
    }
}

fn validate_field_geometry(
    dims: [u32; 3],
    origin: [f32; 3],
    spacing: [f32; 3],
) -> Result<usize, GaFieldError> {
    if dims.iter().any(|&axis| axis == 0 || axis > MAX_FIELD_DIM) {
        return Err(GaFieldError::InvalidDims(dims));
    }
    let total = u64::from(dims[0])
        .checked_mul(u64::from(dims[1]))
        .and_then(|value| value.checked_mul(u64::from(dims[2])))
        .ok_or(GaFieldError::TooManySamples)?;
    if total > MAX_FIELD_SAMPLES as u64 {
        return Err(GaFieldError::TooManySamples);
    }
    if origin.iter().any(|value| !value.is_finite()) {
        return Err(GaFieldError::NonFinite);
    }
    if spacing.iter().any(|value| !value.is_finite()) {
        return Err(GaFieldError::NonFinite);
    }
    if spacing.iter().any(|value| *value <= 0.0) {
        return Err(GaFieldError::InvalidSpacing);
    }
    Ok(total as usize)
}

/// Dense 3D grid of finite `PGA3D` samples with a shared domain role.
///
/// See the module documentation for indexing, clamp policy, and limits. All
/// fields are private so every constructed value satisfies the dimension,
/// spacing, finiteness, and sample-count invariants.
#[derive(Clone, Debug, PartialEq)]
pub struct GaField {
    dims: [u32; 3],
    origin: [f32; 3],
    spacing: [f32; 3],
    role: DomainRole,
    samples: Vec<Pga3d>,
}

impl GaField {
    /// Construct a field from an existing sample vector, validating all
    /// invariants without cloning the samples.
    pub fn new(
        dims: [u32; 3],
        origin: [f32; 3],
        spacing: [f32; 3],
        role: DomainRole,
        samples: Vec<Pga3d>,
    ) -> Result<Self, GaFieldError> {
        let total = validate_field_geometry(dims, origin, spacing)?;
        if samples.len() != total {
            return Err(GaFieldError::SampleCountMismatch {
                expected: total,
                actual: samples.len(),
            });
        }
        for sample in &samples {
            validate_sample(sample)?;
        }
        Ok(Self {
            dims,
            origin,
            spacing,
            role,
            samples,
        })
    }

    /// Build a field deterministically. The closure is called for each grid
    /// coordinate in `z` outer, `y` middle, `x` inner order, matching
    /// `index = x + y * nx + z * nx * ny`.
    ///
    /// The sample buffer is reserved up front; allocation failure returns
    /// [`GaFieldError::AllocationFailed`]. An error from the closure or a
    /// non-finite produced sample aborts construction without exposing a
    /// partial field.
    pub fn from_fn(
        dims: [u32; 3],
        origin: [f32; 3],
        spacing: [f32; 3],
        role: DomainRole,
        f: impl Fn([u32; 3]) -> Result<Pga3d, GaFieldError>,
    ) -> Result<Self, GaFieldError> {
        let total = validate_field_geometry(dims, origin, spacing)?;
        let mut samples = Vec::new();
        samples
            .try_reserve_exact(total)
            .map_err(|_| GaFieldError::AllocationFailed)?;
        for z in 0..dims[2] {
            for y in 0..dims[1] {
                for x in 0..dims[0] {
                    let sample = f([x, y, z])?;
                    validate_sample(&sample)?;
                    samples.push(sample);
                }
            }
        }
        Ok(Self {
            dims,
            origin,
            spacing,
            role,
            samples,
        })
    }

    /// Grid dimensions `[nx, ny, nz]`.
    #[must_use]
    pub const fn dims(&self) -> [u32; 3] {
        self.dims
    }

    /// World position of grid coordinate `(0, 0, 0)`.
    #[must_use]
    pub const fn origin(&self) -> [f32; 3] {
        self.origin
    }

    /// Positive world distance between adjacent grid nodes per axis.
    #[must_use]
    pub const fn spacing(&self) -> [f32; 3] {
        self.spacing
    }

    /// Semantic domain role shared by all samples.
    #[must_use]
    pub const fn role(&self) -> DomainRole {
        self.role
    }

    /// All samples in flat index order.
    #[must_use]
    pub fn samples(&self) -> &[Pga3d] {
        &self.samples
    }

    /// Number of stored samples (`nx * ny * nz`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// Always `false`: a valid field has non-zero dimensions on every axis.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Flat index for grid coordinate `(x, y, z)`:
    /// `x + y * nx + z * nx * ny`.
    pub fn index(&self, x: u32, y: u32, z: u32) -> Result<usize, GaFieldError> {
        if x >= self.dims[0] || y >= self.dims[1] || z >= self.dims[2] {
            return Err(GaFieldError::IndexOutOfBounds {
                coords: [x, y, z],
                dims: self.dims,
            });
        }
        let nx = self.dims[0] as usize;
        let ny = self.dims[1] as usize;
        Ok(x as usize + y as usize * nx + z as usize * nx * ny)
    }

    /// Sample at grid coordinate `(x, y, z)`.
    pub fn get(&self, x: u32, y: u32, z: u32) -> Result<Pga3d, GaFieldError> {
        let index = self.index(x, y, z)?;
        self.samples
            .get(index)
            .copied()
            .ok_or(GaFieldError::IndexOutOfBounds {
                coords: [x, y, z],
                dims: self.dims,
            })
    }

    /// Replace the sample at grid coordinate `(x, y, z)`.
    ///
    /// Validation is atomic: bounds and finiteness are checked before the
    /// sample is mutated, so a rejected write leaves the field unchanged.
    pub fn set(&mut self, x: u32, y: u32, z: u32, value: Pga3d) -> Result<(), GaFieldError> {
        let index = self.index(x, y, z)?;
        validate_sample(&value)?;
        let slot = self
            .samples
            .get_mut(index)
            .ok_or(GaFieldError::IndexOutOfBounds {
                coords: [x, y, z],
                dims: self.dims,
            })?;
        *slot = value;
        Ok(())
    }

    /// Whether a finite world position lies inside the inclusive field bounds
    /// `origin ..= origin + spacing * (dims - 1)` on every axis.
    #[must_use]
    pub fn contains(&self, position: [f32; 3]) -> bool {
        if position.iter().any(|value| !value.is_finite()) {
            return false;
        }
        for axis in 0..3 {
            let coordinate = (f64::from(position[axis]) - f64::from(self.origin[axis]))
                / f64::from(self.spacing[axis]);
            if !coordinate.is_finite() {
                return false;
            }
            let max = f64::from(self.dims[axis] - 1);
            if coordinate < 0.0 || coordinate > max {
                return false;
            }
        }
        true
    }

    fn grid_coordinates(&self, position: [f32; 3]) -> Result<[f64; 3], GaFieldError> {
        if position.iter().any(|value| !value.is_finite()) {
            return Err(GaFieldError::NonFinite);
        }
        let mut coordinates = [0.0f64; 3];
        for axis in 0..3 {
            let coordinate = (f64::from(position[axis]) - f64::from(self.origin[axis]))
                / f64::from(self.spacing[axis]);
            if !coordinate.is_finite() {
                return Err(GaFieldError::NumericOverflow);
            }
            coordinates[axis] = coordinate;
        }
        Ok(coordinates)
    }

    /// Sample the nearest grid node. Grid coordinates are clamped per axis to
    /// `0..=dims[axis] - 1` and rounded half away from zero (`f64::round`).
    pub fn sample_nearest(&self, position: [f32; 3]) -> Result<Pga3d, GaFieldError> {
        let coordinates = self.grid_coordinates(position)?;
        let mut node = [0u32; 3];
        for axis in 0..3 {
            let max_index = self.dims[axis] - 1;
            let max = f64::from(max_index);
            let clamped = coordinates[axis].clamp(0.0, max);
            let rounded = clamped.round();
            node[axis] = if rounded >= max {
                max_index
            } else {
                rounded as u32
            };
        }
        self.get(node[0], node[1], node[2])
    }

    /// Trilinearly sample the field at a world position.
    ///
    /// Grid coordinates are clamped per axis to `0..=dims[axis] - 1`. Each
    /// axis with `dims == 1` is constant; an exact grid node is returned
    /// verbatim. Otherwise the eight surrounding nodes are blended with
    /// `Pga3d::scale` and `Pga3d::add` in deterministic corner order using
    /// fixed stack storage only (no heap allocation). Non-finite input or
    /// intermediate overflow returns an error.
    pub fn sample_trilinear(&self, position: [f32; 3]) -> Result<Pga3d, GaFieldError> {
        let coordinates = self.grid_coordinates(position)?;
        let mut lower = [0u32; 3];
        let mut upper = [0u32; 3];
        let mut fraction = [0.0f32; 3];
        for axis in 0..3 {
            let max_index = self.dims[axis] - 1;
            if max_index == 0 {
                lower[axis] = 0;
                upper[axis] = 0;
                fraction[axis] = 0.0;
                continue;
            }
            let max = f64::from(max_index);
            let clamped = coordinates[axis].clamp(0.0, max);
            let base = clamped.floor();
            let lo = if base >= max { max_index } else { base as u32 };
            let hi = if lo < max_index { lo + 1 } else { max_index };
            let local = clamped - f64::from(lo);
            lower[axis] = lo;
            upper[axis] = hi;
            fraction[axis] = if local <= 0.0 {
                0.0
            } else if local >= 1.0 {
                1.0
            } else {
                local as f32
            };
        }
        if fraction[0] == 0.0 && fraction[1] == 0.0 && fraction[2] == 0.0 {
            return self.get(lower[0], lower[1], lower[2]);
        }
        let weights = [
            [1.0f64 - f64::from(fraction[0]), f64::from(fraction[0])],
            [1.0f64 - f64::from(fraction[1]), f64::from(fraction[1])],
            [1.0f64 - f64::from(fraction[2]), f64::from(fraction[2])],
        ];
        let mut accumulated: Option<Pga3d> = None;
        for iz in 0..2 {
            let z = if iz == 0 { lower[2] } else { upper[2] };
            for iy in 0..2 {
                let y = if iy == 0 { lower[1] } else { upper[1] };
                for ix in 0..2 {
                    let x = if ix == 0 { lower[0] } else { upper[0] };
                    let weight = (weights[0][ix] * weights[1][iy] * weights[2][iz]) as f32;
                    if weight == 0.0 {
                        continue;
                    }
                    let sample = self.get(x, y, z)?;
                    let scaled = sample.scale(weight).map_err(map_ga_numeric)?;
                    accumulated = match accumulated {
                        Some(previous) => Some(previous.add(&scaled).map_err(map_ga_numeric)?),
                        None => Some(scaled),
                    };
                }
            }
        }
        match accumulated {
            Some(value) => Ok(value),
            None => self.get(lower[0], lower[1], lower[2]),
        }
    }
}

/// Object-safe transformation rule over role-tagged GA values.
pub trait GaOperator {
    /// Domain role required for inputs.
    fn input_role(&self) -> DomainRole;

    /// Domain role assigned to outputs.
    fn output_role(&self) -> DomainRole;

    /// Transform a value, rejecting role mismatches and failures.
    fn apply(&self, value: &GaValue) -> Result<GaValue, GaFieldError>;
}

/// Rigid transformation operator applying a unit `PGA3D` motor sandwich
/// `M * value * reverse(M)` and mapping `input_role` to `output_role`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotorOperator {
    motor: Motor,
    input_role: DomainRole,
    output_role: DomainRole,
}

impl MotorOperator {
    /// Construct an operator from an already-validated motor.
    ///
    /// The motor is checked and renormalised so the unit-versor invariant is
    /// guaranteed; degenerate or non-conformal multivectors return
    /// [`GaFieldError::InvalidMotor`].
    pub fn new(
        motor: Motor,
        input_role: DomainRole,
        output_role: DomainRole,
    ) -> Result<Self, GaFieldError> {
        let normalized = motor.normalize().map_err(GaFieldError::InvalidMotor)?;
        Ok(Self {
            motor: normalized,
            input_role,
            output_role,
        })
    }

    /// Construct an operator from an even motor multivector, validating
    /// finiteness, evenness, and the unit-versor condition.
    pub fn from_multivector(
        multivector: Pga3d,
        input_role: DomainRole,
        output_role: DomainRole,
    ) -> Result<Self, GaFieldError> {
        let motor = Motor::from_multivector(multivector).map_err(GaFieldError::InvalidMotor)?;
        Self::new(motor, input_role, output_role)
    }

    /// Borrow the validated unit motor.
    #[must_use]
    pub const fn motor(&self) -> &Motor {
        &self.motor
    }

    /// Domain role required for inputs.
    #[must_use]
    pub const fn input_role(&self) -> DomainRole {
        self.input_role
    }

    /// Domain role assigned to outputs.
    #[must_use]
    pub const fn output_role(&self) -> DomainRole {
        self.output_role
    }
}

impl GaOperator for MotorOperator {
    fn input_role(&self) -> DomainRole {
        self.input_role
    }

    fn output_role(&self) -> DomainRole {
        self.output_role
    }

    fn apply(&self, value: &GaValue) -> Result<GaValue, GaFieldError> {
        if value.role() != self.input_role {
            return Err(GaFieldError::OperatorRoleMismatch {
                expected: self.input_role,
                actual: value.role(),
            });
        }
        let transformed =
            self.motor
                .apply_multivector(value.value())
                .map_err(|error| match error {
                    GaError::NonFinite => GaFieldError::NumericOverflow,
                    other => GaFieldError::InvalidMotor(other),
                })?;
        GaValue::new(transformed, self.output_role)
    }
}

/// Apply an object-safe GA operator to a tagged value.
pub fn apply_operator(operator: &dyn GaOperator, value: &GaValue) -> Result<GaValue, GaFieldError> {
    operator.apply(value)
}

/// Object-safe binary operator over typed GA values.
pub trait GaBinaryOperator {
    /// Role required for left operand.
    fn left_role(&self) -> DomainRole;
    /// Role required for right operand.
    fn right_role(&self) -> DomainRole;
    /// Role assigned to output.
    fn output_role(&self) -> DomainRole;

    /// Apply operator after compatibility checks.
    fn apply(&self, lhs: &GaValue, rhs: &GaValue) -> Result<GaValue, GaFieldError>;
}

/// Binary operator: apply PGA motor (left) to value (right) via sandwich product.
///
/// Compatibility checks:
/// - roles match configured roles;
/// - both operands are PGA3D;
/// - left operand is a motor-like multivector (grade mask contains even grades 0/2/4);
/// - right operand grade mask is accepted by configured mask.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotorSandwichBinaryOperator {
    left_role: DomainRole,
    right_role: DomainRole,
    output_role: DomainRole,
    right_grade_mask: GradeMask,
    output_descriptor: GaValueDescriptor,
}

impl MotorSandwichBinaryOperator {
    pub const fn new(
        left_role: DomainRole,
        right_role: DomainRole,
        output_role: DomainRole,
        right_grade_mask: GradeMask,
        output_descriptor: GaValueDescriptor,
    ) -> Self {
        Self {
            left_role,
            right_role,
            output_role,
            right_grade_mask,
            output_descriptor,
        }
    }
}

fn ensure_binary_compat(
    lhs: &GaValue,
    rhs: &GaValue,
    left_role: DomainRole,
    right_role: DomainRole,
    right_grade_mask: GradeMask,
) -> Result<(), GaFieldError> {
    if lhs.role() != left_role {
        return Err(GaFieldError::OperatorRoleMismatch {
            expected: left_role,
            actual: lhs.role(),
        });
    }
    if rhs.role() != right_role {
        return Err(GaFieldError::OperatorRoleMismatch {
            expected: right_role,
            actual: rhs.role(),
        });
    }
    lhs.context().ensure_compatible(&rhs.context())?;
    if lhs.algebra() != AlgebraKind::Pga3d {
        return Err(GaFieldError::OperatorAlgebraMismatch {
            expected: AlgebraKind::Pga3d,
            actual: lhs.algebra(),
        });
    }
    if rhs.algebra() != AlgebraKind::Pga3d {
        return Err(GaFieldError::OperatorAlgebraMismatch {
            expected: AlgebraKind::Pga3d,
            actual: rhs.algebra(),
        });
    }
    if lhs.geometry_kind() != GeometryKind::Motor && lhs.geometry_kind() != GeometryKind::Unknown {
        return Err(GaFieldError::OperatorGeometryMismatch {
            expected: GeometryKind::Motor,
            actual: lhs.geometry_kind(),
        });
    }
    let motor_grades = GradeMask::from_grades(&[0, 2, 4]);
    let lhs_grades = lhs.grade_mask().0;
    if lhs_grades != GradeMask::ANY.0 && (lhs_grades & !motor_grades.0) != 0 {
        return Err(GaFieldError::GradeMismatch {
            expected: motor_grades,
            actual: lhs.grade_mask(),
        });
    }
    let allowed_right = right_grade_mask.0;
    let actual_right = rhs.grade_mask().0;
    if allowed_right != GradeMask::ANY.0 && (actual_right & !allowed_right) != 0 {
        return Err(GaFieldError::GradeMismatch {
            expected: right_grade_mask,
            actual: rhs.grade_mask(),
        });
    }
    Ok(())
}

impl GaBinaryOperator for MotorSandwichBinaryOperator {
    fn left_role(&self) -> DomainRole {
        self.left_role
    }

    fn right_role(&self) -> DomainRole {
        self.right_role
    }

    fn output_role(&self) -> DomainRole {
        self.output_role
    }

    fn apply(&self, lhs: &GaValue, rhs: &GaValue) -> Result<GaValue, GaFieldError> {
        ensure_binary_compat(
            lhs,
            rhs,
            self.left_role,
            self.right_role,
            self.right_grade_mask,
        )?;
        let motor =
            Motor::from_multivector(lhs.into_value()).map_err(GaFieldError::InvalidMotor)?;
        let transformed = motor
            .apply_multivector(rhs.value())
            .map_err(|error| match error {
                GaError::NonFinite => GaFieldError::NumericOverflow,
                other => GaFieldError::InvalidMotor(other),
            })?;
        // Result context is inherited from lhs (motor/transform context) after compatibility check.
        GaValue::typed_with_context(
            transformed,
            self.output_role,
            self.output_descriptor,
            lhs.context(),
        )
    }
}

/// Apply an object-safe binary GA operator.
pub fn apply_binary_operator(
    operator: &dyn GaBinaryOperator,
    lhs: &GaValue,
    rhs: &GaValue,
) -> Result<GaValue, GaFieldError> {
    operator.apply(lhs, rhs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ga::EPSILON;

    fn scalar_value(scalar: f32) -> Pga3d {
        let mut coefficients = [0.0f32; Pga3d::COEFFICIENT_COUNT];
        coefficients[0] = scalar;
        Pga3d::from_coefficients(coefficients).unwrap()
    }

    fn point(x: f32, y: f32, z: f32) -> Pga3d {
        Pga3d::point(x, y, z).unwrap()
    }

    fn assert_point_close(value: &Pga3d, expected: [f32; 3], tolerance: f32) {
        let actual = value.extract_point(EPSILON).unwrap();
        for axis in 0..3 {
            assert!(
                (actual[axis] - expected[axis]).abs() <= tolerance,
                "axis {axis}: expected {expected:?}, got {actual:?}"
            );
        }
    }

    fn field_3d(node: impl Fn(u32, u32, u32) -> Pga3d) -> GaField {
        GaField::from_fn(
            [3, 4, 2],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            DomainRole::Geometry,
            |[x, y, z]| Ok(node(x, y, z)),
        )
        .unwrap()
    }

    #[test]
    fn domain_role_round_trips_all_names() {
        let roles = [
            (DomainRole::Geometry, "geometry"),
            (DomainRole::Space, "space"),
            (DomainRole::Light, "light"),
            (DomainRole::Sound, "sound"),
            (DomainRole::Animation, "animation"),
            (DomainRole::Ui, "ui"),
            (DomainRole::Generic, "generic"),
        ];
        for (role, name) in roles {
            assert_eq!(role.as_str(), name);
            assert_eq!(DomainRole::parse(name), Ok(role));
            assert_eq!(role.to_string(), name);
        }
    }

    #[test]
    fn domain_role_parse_is_strict() {
        assert_eq!(
            DomainRole::parse("Sound"),
            Err(GaFieldError::InvalidRole("Sound".into()))
        );
        assert_eq!(
            DomainRole::parse(""),
            Err(GaFieldError::InvalidRole(String::new()))
        );
        assert_eq!(
            DomainRole::parse("geometry "),
            Err(GaFieldError::InvalidRole("geometry ".into()))
        );
    }

    #[test]
    fn ga_value_validates_and_switches_role() {
        let mv = point(1.0, -2.0, 3.0);
        let value = GaValue::new(mv, DomainRole::Geometry).unwrap();
        assert_eq!(value.value(), &mv);
        assert_eq!(value.raw(), &mv);
        assert_eq!(value.into_value(), mv);
        assert_eq!(value.role(), DomainRole::Geometry);
        let relabeled = value.with_role(DomainRole::Light);
        assert_eq!(relabeled.role(), DomainRole::Light);
        assert_eq!(relabeled.value(), &mv);
        assert!(!value.approx_eq(&relabeled, 0.0));
        assert!(value.approx_eq(&value, 0.0));
        assert!(!value.approx_eq(&value, -1.0));
        assert!(!value.approx_eq(&value, f32::NAN));
    }

    #[test]
    fn non_finite_ga_inputs_map_to_non_finite_error() {
        assert_eq!(
            Pga3d::from_coefficients([f32::NAN; 16]),
            Err(GaError::NonFinite)
        );
        assert_eq!(
            Pga3d::point(f32::INFINITY, 0.0, 0.0),
            Err(GaError::NonFinite)
        );
        let mapped = GaFieldError::from(GaError::NonFinite);
        assert_eq!(mapped, GaFieldError::NonFinite);
        assert!(GaValue::new(point(0.0, 0.0, 0.0), DomainRole::Generic).is_ok());
    }

    #[test]
    fn field_new_and_from_fn_match_index_order() {
        let from_fn = field_3d(|x, y, z| point(x as f32, y as f32, z as f32));
        assert_eq!(from_fn.dims(), [3, 4, 2]);
        assert_eq!(from_fn.origin(), [0.0, 0.0, 0.0]);
        assert_eq!(from_fn.spacing(), [1.0, 1.0, 1.0]);
        assert_eq!(from_fn.role(), DomainRole::Geometry);
        assert_eq!(from_fn.len(), 24);
        for z in 0..2 {
            for y in 0..4 {
                for x in 0..3 {
                    let index = from_fn.index(x, y, z).unwrap();
                    assert_eq!(index, (x + y * 3 + z * 12) as usize);
                    let expected = point(x as f32, y as f32, z as f32);
                    assert_eq!(from_fn.get(x, y, z).unwrap(), expected);
                    assert_eq!(from_fn.samples()[index], expected);
                }
            }
        }
        let samples = from_fn.samples().to_vec();
        let from_vec = GaField::new(
            [3, 4, 2],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            DomainRole::Geometry,
            samples,
        )
        .unwrap();
        assert_eq!(from_vec, from_fn);
    }

    #[test]
    fn from_fn_visits_coordinates_deterministically() {
        let visited = std::cell::RefCell::new(Vec::new());
        let field = GaField::from_fn([2, 2, 2], [0.0; 3], [1.0; 3], DomainRole::Ui, |coords| {
            visited.borrow_mut().push(coords);
            Ok(point(coords[0] as f32, coords[1] as f32, coords[2] as f32))
        })
        .unwrap();
        let expected = vec![
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [1, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [0, 1, 1],
            [1, 1, 1],
        ];
        assert_eq!(visited.into_inner(), expected);
        assert_eq!(field.len(), 8);
    }

    #[test]
    fn from_fn_propagates_closure_error() {
        let result = GaField::from_fn(
            [2, 2, 2],
            [0.0; 3],
            [1.0; 3],
            DomainRole::Space,
            |[x, _, _]| {
                if x == 1 {
                    Err(GaFieldError::InvalidRole("stop".into()))
                } else {
                    Ok(point(0.0, 0.0, 0.0))
                }
            },
        );
        assert_eq!(result, Err(GaFieldError::InvalidRole("stop".into())));
    }

    #[test]
    fn field_rejects_invalid_dimensions() {
        assert_eq!(
            GaField::new([0, 1, 1], [0.0; 3], [1.0; 3], DomainRole::Generic, vec![]),
            Err(GaFieldError::InvalidDims([0, 1, 1]))
        );
        assert_eq!(
            GaField::new(
                [65, 1, 1],
                [0.0; 3],
                [1.0; 3],
                DomainRole::Generic,
                vec![point(0.0, 0.0, 0.0); 65]
            ),
            Err(GaFieldError::InvalidDims([65, 1, 1]))
        );
        assert_eq!(
            GaField::new([1, 1, 0], [0.0; 3], [1.0; 3], DomainRole::Generic, vec![]),
            Err(GaFieldError::InvalidDims([1, 1, 0]))
        );
        assert!(matches!(
            GaField::from_fn([0, 2, 2], [0.0; 3], [1.0; 3], DomainRole::Generic, |_| Ok(
                point(0.0, 0.0, 0.0)
            )),
            Err(GaFieldError::InvalidDims([0, 2, 2]))
        ));
    }

    #[test]
    fn field_rejects_too_many_samples_and_overflowing_dims() {
        assert_eq!(
            GaField::new(
                [64, 64, 64],
                [0.0; 3],
                [1.0; 3],
                DomainRole::Generic,
                vec![]
            ),
            Err(GaFieldError::TooManySamples)
        );
        assert_eq!(
            GaField::new(
                [64, 64, 17],
                [0.0; 3],
                [1.0; 3],
                DomainRole::Generic,
                vec![]
            ),
            Err(GaFieldError::TooManySamples)
        );
        assert_eq!(
            GaField::new(
                [u32::MAX, u32::MAX, u32::MAX],
                [0.0; 3],
                [1.0; 3],
                DomainRole::Generic,
                vec![]
            ),
            Err(GaFieldError::InvalidDims([u32::MAX; 3]))
        );
        assert_eq!(
            GaField::new(
                [64, 64, 16],
                [0.0; 3],
                [1.0; 3],
                DomainRole::Generic,
                vec![]
            ),
            Err(GaFieldError::SampleCountMismatch {
                expected: MAX_FIELD_SAMPLES,
                actual: 0
            })
        );
    }

    #[test]
    fn field_rejects_bad_geometry_and_sample_counts() {
        assert_eq!(
            GaField::new(
                [2, 2, 2],
                [f32::NAN, 0.0, 0.0],
                [1.0; 3],
                DomainRole::Generic,
                vec![point(0.0, 0.0, 0.0); 8]
            ),
            Err(GaFieldError::NonFinite)
        );
        assert_eq!(
            GaField::new(
                [2, 2, 2],
                [0.0; 3],
                [1.0, f32::INFINITY, 1.0],
                DomainRole::Generic,
                vec![point(0.0, 0.0, 0.0); 8]
            ),
            Err(GaFieldError::NonFinite)
        );
        for spacing in [[0.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 0.0]] {
            assert_eq!(
                GaField::new(
                    [2, 2, 2],
                    [0.0; 3],
                    spacing,
                    DomainRole::Generic,
                    vec![point(0.0, 0.0, 0.0); 8]
                ),
                Err(GaFieldError::InvalidSpacing)
            );
        }
        assert_eq!(
            GaField::new(
                [2, 2, 2],
                [0.0; 3],
                [1.0; 3],
                DomainRole::Generic,
                vec![point(0.0, 0.0, 0.0); 7]
            ),
            Err(GaFieldError::SampleCountMismatch {
                expected: 8,
                actual: 7
            })
        );
    }

    #[test]
    fn index_and_get_enforce_bounds() {
        let field = field_3d(|x, y, z| point(x as f32, y as f32, z as f32));
        assert_eq!(
            field.index(3, 0, 0),
            Err(GaFieldError::IndexOutOfBounds {
                coords: [3, 0, 0],
                dims: [3, 4, 2]
            })
        );
        assert_eq!(
            field.index(0, 4, 0),
            Err(GaFieldError::IndexOutOfBounds {
                coords: [0, 4, 0],
                dims: [3, 4, 2]
            })
        );
        assert_eq!(
            field.index(0, 0, 2),
            Err(GaFieldError::IndexOutOfBounds {
                coords: [0, 0, 2],
                dims: [3, 4, 2]
            })
        );
        assert_eq!(
            field.get(u32::MAX, 0, 0),
            Err(GaFieldError::IndexOutOfBounds {
                coords: [u32::MAX, 0, 0],
                dims: [3, 4, 2]
            })
        );
        assert!(field.get(2, 3, 1).is_ok());
    }

    #[test]
    fn sample_nearest_rounds_half_up_and_clamps() {
        let field = field_3d(|x, y, z| point(x as f32, y as f32, z as f32));
        let exact = field.sample_nearest([2.0, 3.0, 1.0]).unwrap();
        assert_eq!(exact, point(2.0, 3.0, 1.0));
        let below_half = field.sample_nearest([0.49, 1.49, 0.0]).unwrap();
        assert_eq!(below_half, point(0.0, 1.0, 0.0));
        let half = field.sample_nearest([0.5, 1.5, 0.5]).unwrap();
        assert_eq!(half, point(1.0, 2.0, 1.0));
        let clamped_low = field.sample_nearest([-100.0, -0.6, -5.0]).unwrap();
        assert_eq!(clamped_low, point(0.0, 0.0, 0.0));
        let clamped_high = field.sample_nearest([100.0, 50.0, 25.0]).unwrap();
        assert_eq!(clamped_high, point(2.0, 3.0, 1.0));
        assert_eq!(
            field.sample_nearest([f32::NAN, 0.0, 0.0]),
            Err(GaFieldError::NonFinite)
        );
        assert_eq!(
            field.sample_nearest([f32::INFINITY, 0.0, 0.0]),
            Err(GaFieldError::NonFinite)
        );
    }

    #[test]
    fn sample_trilinear_returns_exact_nodes_and_analytic_midpoints() {
        let field = GaField::from_fn(
            [2, 2, 2],
            [0.0; 3],
            [1.0; 3],
            DomainRole::Light,
            |[x, y, z]| Ok(scalar_value(x as f32 + 2.0 * y as f32 + 4.0 * z as f32)),
        )
        .unwrap();
        for z in 0..2 {
            for y in 0..2 {
                for x in 0..2 {
                    let sampled = field
                        .sample_trilinear([x as f32, y as f32, z as f32])
                        .unwrap();
                    assert_eq!(sampled, field.get(x, y, z).unwrap());
                }
            }
        }
        let middle = field.sample_trilinear([0.5, 0.5, 0.5]).unwrap();
        assert!(middle.approx_eq(&scalar_value(3.5), 1e-6));
        let mixed = field.sample_trilinear([0.25, 0.5, 0.75]).unwrap();
        assert!(mixed.approx_eq(&scalar_value(4.25), 1e-6));
        let corner = field.sample_trilinear([-10.0, 10.0, -3.0]).unwrap();
        assert_eq!(corner, scalar_value(2.0));
        let high = field.sample_trilinear([100.0, 100.0, 100.0]).unwrap();
        assert_eq!(high, scalar_value(7.0));
    }

    #[test]
    fn sample_trilinear_interpolates_points_and_preserves_exact_identity() {
        let field = GaField::from_fn(
            [2, 2, 2],
            [-1.0, -1.0, -1.0],
            [2.0, 2.0, 2.0],
            DomainRole::Geometry,
            |[x, y, z]| Ok(point(x as f32, y as f32, z as f32)),
        )
        .unwrap();
        let mid = field.sample_trilinear([0.0, 0.0, 0.0]).unwrap();
        assert_point_close(&mid, [0.5, 0.5, 0.5], 1e-5);
        let corner = field.sample_trilinear([1.0, 1.0, 1.0]).unwrap();
        assert_eq!(corner, point(1.0, 1.0, 1.0));
        let complex_node = point(0.25, -0.75, 1.5);
        let mut mutable = field.clone();
        mutable.set(1, 0, 1, complex_node).unwrap();
        let sampled = mutable.sample_trilinear([1.0, -1.0, 1.0]).unwrap();
        assert_eq!(sampled, complex_node);
    }

    #[test]
    fn sample_trilinear_handles_single_element_axes() {
        let line = GaField::from_fn(
            [3, 1, 1],
            [0.0; 3],
            [1.0, 1.0, 1.0],
            DomainRole::Sound,
            |[x, _, _]| Ok(scalar_value(x as f32 * 10.0)),
        )
        .unwrap();
        let sampled = line.sample_trilinear([1.5, 5.0, -4.0]).unwrap();
        assert!(sampled.approx_eq(&scalar_value(15.0), 1e-6));
        let point_field = GaField::from_fn(
            [1, 1, 1],
            [2.0, 3.0, 4.0],
            [0.5, 0.5, 0.5],
            DomainRole::Ui,
            |_| Ok(point(2.0, 3.0, 4.0)),
        )
        .unwrap();
        assert_eq!(
            point_field.sample_trilinear([99.0, -99.0, 0.0]).unwrap(),
            point(2.0, 3.0, 4.0)
        );
        assert_eq!(
            point_field.sample_nearest([99.0, -99.0, 0.0]).unwrap(),
            point(2.0, 3.0, 4.0)
        );
    }

    #[test]
    fn sample_trilinear_rejects_bad_positions_and_overflow() {
        let field = field_3d(|x, y, z| point(x as f32, y as f32, z as f32));
        assert_eq!(
            field.sample_trilinear([f32::NAN, 0.0, 0.0]),
            Err(GaFieldError::NonFinite)
        );
        assert_eq!(
            field.sample_trilinear([0.0, f32::NEG_INFINITY, 0.0]),
            Err(GaFieldError::NonFinite)
        );
        let huge = field.sample_trilinear([f32::MAX, f32::MIN, 0.0]).unwrap();
        assert_eq!(huge, point(2.0, 0.0, 0.0));

        let overflow = GaField::from_fn([2, 1, 1], [0.0; 3], [1.0; 3], DomainRole::Generic, |_| {
            Ok(scalar_value(f32::MAX))
        })
        .unwrap();
        assert_eq!(
            overflow.sample_trilinear([0.001, 0.0, 0.0]),
            Err(GaFieldError::NumericOverflow)
        );
    }

    #[test]
    fn set_validates_and_is_atomic() {
        let mut field = field_3d(|x, y, z| point(x as f32, y as f32, z as f32));
        let before = field.clone();
        assert!(matches!(
            field.set(99, 0, 0, point(7.0, 7.0, 7.0)),
            Err(GaFieldError::IndexOutOfBounds { .. })
        ));
        assert_eq!(field, before);
        field.set(1, 2, 1, point(9.0, 8.0, 7.0)).unwrap();
        assert_eq!(field.get(1, 2, 1).unwrap(), point(9.0, 8.0, 7.0));
        assert_eq!(
            field.samples()[field.index(1, 2, 1).unwrap()],
            point(9.0, 8.0, 7.0)
        );
    }

    #[test]
    fn contains_uses_inclusive_bounds() {
        let field = GaField::from_fn(
            [3, 2, 1],
            [-1.0, 0.0, 2.0],
            [2.0, 1.5, 0.5],
            DomainRole::Space,
            |_| Ok(point(0.0, 0.0, 0.0)),
        )
        .unwrap();
        assert!(field.contains([-1.0, 0.0, 2.0]));
        assert!(field.contains([3.0, 1.5, 2.0]));
        assert!(field.contains([1.0, 0.5, 2.0]));
        assert!(!field.contains([-1.001, 0.0, 2.0]));
        assert!(!field.contains([3.001, 0.0, 2.0]));
        assert!(!field.contains([0.0, 1.6, 2.0]));
        assert!(!field.contains([f32::NAN, 0.0, 2.0]));
    }

    #[test]
    fn deterministic_construction_and_sampling() {
        let build = || {
            GaField::from_fn(
                [4, 3, 2],
                [-2.0, 0.5, 1.0],
                [0.25, 0.5, 1.5],
                DomainRole::Animation,
                |[x, y, z]| Ok(point(x as f32 * 0.25, y as f32 * 0.5, z as f32 * 1.5)),
            )
            .unwrap()
        };
        let first = build();
        let second = build();
        assert_eq!(first, second);
        let position = [0.4, 1.1, 2.2];
        assert_eq!(
            first.sample_trilinear(position).unwrap(),
            second.sample_trilinear(position).unwrap()
        );
        assert_eq!(
            first.sample_nearest(position).unwrap(),
            second.sample_nearest(position).unwrap()
        );
    }

    #[test]
    fn ga_value_json_round_trip_schema_one() {
        let mut coefficients = [0.0f32; 16];
        coefficients[0] = 1.5;
        coefficients[7] = -2.0;
        coefficients[15] = 0.25;
        let value = GaValue::new(
            Pga3d::from_coefficients(coefficients).unwrap(),
            DomainRole::Sound,
        )
        .unwrap();
        let json_value = value.to_json_value().unwrap();
        let keys: Vec<&str> = json_value
            .as_object()
            .unwrap()
            .iter()
            .map(|(key, _)| key.as_str())
            .collect();
        assert_eq!(keys, vec!["schema", "role", "coeffs"]);
        assert_eq!(
            json_value.get("schema").and_then(json::Value::as_u64),
            Some(1)
        );
        assert_eq!(
            json_value.get("role").and_then(json::Value::as_str),
            Some("sound")
        );
        let coeffs = json_value
            .get("coeffs")
            .and_then(json::Value::as_array)
            .unwrap();
        assert_eq!(coeffs.len(), 16);
        for (index, item) in coeffs.iter().enumerate() {
            let json::Value::Number(number) = item else {
                panic!("coefficient {index} is not a number");
            };
            assert_eq!(*number as f32, coefficients[index]);
        }
        let text = json::to_string(&json_value).unwrap();
        let reparsed = json::parse(&text).unwrap();
        let restored = GaValue::from_json_value(&reparsed).unwrap();
        assert_eq!(restored, value);
    }

    #[test]
    fn ga_value_json_rejects_unknown_and_missing_keys() {
        let value = GaValue::new(point(1.0, 2.0, 3.0), DomainRole::Geometry).unwrap();
        let valid = value.to_json_value().unwrap();
        let mut extra = valid.clone();
        extra.insert("extra", json::Value::Bool(true)).unwrap();
        assert!(matches!(
            GaValue::from_json_value(&extra),
            Err(GaFieldError::InvalidJson(_))
        ));
        for field in ["schema", "role", "coeffs"] {
            let mut missing = json::Value::object();
            for (key, entry) in valid.as_object().unwrap() {
                if key != field {
                    missing.insert(key.clone(), entry.clone()).unwrap();
                }
            }
            assert!(matches!(
                GaValue::from_json_value(&missing),
                Err(GaFieldError::InvalidJson(_))
            ));
        }
        assert!(matches!(
            GaValue::from_json_value(&json::Value::Null),
            Err(GaFieldError::InvalidJson(_))
        ));
        assert!(matches!(
            GaValue::from_json_value(&json::Value::Array(vec![])),
            Err(GaFieldError::InvalidJson(_))
        ));
    }

    #[test]
    fn ga_value_json_rejects_schema_role_and_coeff_errors() {
        let value = GaValue::new(point(1.0, 2.0, 3.0), DomainRole::Geometry).unwrap();
        let valid = value.to_json_value().unwrap();

        let with = |key: &str, replacement: json::Value| {
            let mut object = json::Value::object();
            for (name, entry) in valid.as_object().unwrap() {
                let entry = if name == key {
                    replacement.clone()
                } else {
                    entry.clone()
                };
                object.insert(name.clone(), entry).unwrap();
            }
            object
        };

        let future = with("schema", json::Value::Number(3.0));
        assert_eq!(
            GaValue::from_json_value(&future),
            Err(GaFieldError::UnsupportedSchema(3))
        );
        let string_schema = with("schema", json::Value::string("1"));
        assert!(matches!(
            GaValue::from_json_value(&string_schema),
            Err(GaFieldError::InvalidJson(_))
        ));
        let negative_schema = with("schema", json::Value::Number(-1.0));
        assert!(matches!(
            GaValue::from_json_value(&negative_schema),
            Err(GaFieldError::InvalidJson(_))
        ));
        let fractional_schema = with("schema", json::Value::Number(1.5));
        assert!(matches!(
            GaValue::from_json_value(&fractional_schema),
            Err(GaFieldError::InvalidJson(_))
        ));

        let unknown_role = with("role", json::Value::string("Physics"));
        assert_eq!(
            GaValue::from_json_value(&unknown_role),
            Err(GaFieldError::InvalidRole("Physics".into()))
        );
        let numeric_role = with("role", json::Value::Number(1.0));
        assert!(matches!(
            GaValue::from_json_value(&numeric_role),
            Err(GaFieldError::InvalidJson(_))
        ));

        let short = vec![json::Value::Number(0.0); 15];
        assert!(matches!(
            GaValue::from_json_value(&with("coeffs", json::Value::Array(short))),
            Err(GaFieldError::InvalidJson(_))
        ));
        let long = vec![json::Value::Number(0.0); 17];
        assert!(matches!(
            GaValue::from_json_value(&with("coeffs", json::Value::Array(long))),
            Err(GaFieldError::InvalidJson(_))
        ));
        let not_array = with("coeffs", json::Value::Number(1.0));
        assert!(matches!(
            GaValue::from_json_value(&not_array),
            Err(GaFieldError::InvalidJson(_))
        ));

        let mut wrong_type = vec![json::Value::Number(0.0); 16];
        wrong_type[3] = json::Value::Bool(true);
        assert!(matches!(
            GaValue::from_json_value(&with("coeffs", json::Value::Array(wrong_type))),
            Err(GaFieldError::InvalidJson(_))
        ));
        let mut nan = vec![json::Value::Number(0.0); 16];
        nan[0] = json::Value::Number(f64::NAN);
        assert_eq!(
            GaValue::from_json_value(&with("coeffs", json::Value::Array(nan))),
            Err(GaFieldError::NonFinite)
        );
        let mut overflow = vec![json::Value::Number(0.0); 16];
        overflow[0] = json::Value::Number(1.0e300);
        assert_eq!(
            GaValue::from_json_value(&with("coeffs", json::Value::Array(overflow))),
            Err(GaFieldError::NonFinite)
        );

        assert!(json::parse(r#"{"schema":1,"role":"ui","coeffs":[NaN]}"#).is_err());
        assert!(json::parse(
            r#"{"schema":1,"role":"ui","coeffs":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"role":"ui"}"#
        )
        .is_err());
    }

    #[test]
    fn motor_operator_translates_points_and_planes_and_remaps_role() {
        let translation = Motor::translation(1.0, 2.0, 3.0).unwrap();
        let operator =
            MotorOperator::new(translation, DomainRole::Geometry, DomainRole::Light).unwrap();
        assert_eq!(operator.input_role(), DomainRole::Geometry);
        assert_eq!(operator.output_role(), DomainRole::Light);
        assert_eq!(operator.motor(), &translation);

        let source = GaValue::new(point(0.0, 0.0, 0.0), DomainRole::Geometry).unwrap();
        let output = operator.apply(&source).unwrap();
        assert_eq!(output.role(), DomainRole::Light);
        assert_point_close(output.value(), [1.0, 2.0, 3.0], 1e-5);

        let plane = GaValue::new(
            Pga3d::plane(1.0, 0.0, 0.0, 0.0).unwrap(),
            DomainRole::Geometry,
        )
        .unwrap();
        let moved_plane = operator.apply(&plane).unwrap();
        let coefficients = moved_plane.value().extract_plane().unwrap();
        assert!((coefficients[0] - 1.0).abs() <= 1e-5);
        assert!(coefficients[1].abs() <= 1e-5);
        assert!(coefficients[2].abs() <= 1e-5);
        assert!((coefficients[3] + 1.0).abs() <= 1e-5);
    }

    #[test]
    fn motor_operator_rotates_points_around_z() {
        let rotation = Motor::rotation([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2).unwrap();
        let operator =
            MotorOperator::new(rotation, DomainRole::Geometry, DomainRole::Geometry).unwrap();
        let source = GaValue::new(point(1.0, 0.0, 0.0), DomainRole::Geometry).unwrap();
        let output = operator.apply(&source).unwrap();
        assert_point_close(output.value(), [0.0, 1.0, 0.0], 1e-5);
    }

    #[test]
    fn motor_operator_rejects_role_mismatch_and_invalid_motor() {
        let identity = Motor::identity();
        let operator =
            MotorOperator::new(identity, DomainRole::Geometry, DomainRole::Geometry).unwrap();
        let wrong_role = GaValue::new(point(0.0, 0.0, 0.0), DomainRole::Sound).unwrap();
        assert_eq!(
            operator.apply(&wrong_role),
            Err(GaFieldError::OperatorRoleMismatch {
                expected: DomainRole::Geometry,
                actual: DomainRole::Sound
            })
        );

        let odd = Pga3d::basis_blade(1).unwrap();
        assert_eq!(
            MotorOperator::from_multivector(odd, DomainRole::Geometry, DomainRole::Geometry),
            Err(GaFieldError::InvalidMotor(GaError::InvalidMotor))
        );
        let zero = Pga3d::zero();
        assert!(matches!(
            MotorOperator::from_multivector(zero, DomainRole::Geometry, DomainRole::Geometry),
            Err(GaFieldError::InvalidMotor(_))
        ));
        let non_conformal = scalar_value(1.0)
            .add(&Pga3d::basis_blade(3).unwrap())
            .unwrap()
            .add(&Pga3d::basis_blade(12).unwrap())
            .unwrap();
        assert!(
            Motor::from_multivector(non_conformal).is_err(),
            "mixed bivector motor must be rejected"
        );
        assert!(matches!(
            MotorOperator::from_multivector(
                non_conformal,
                DomainRole::Geometry,
                DomainRole::Geometry
            ),
            Err(GaFieldError::InvalidMotor(_))
        ));
    }

    #[test]
    fn motor_operator_reports_overflow() {
        let motor = Motor::translation(f32::MAX, 0.0, 0.0).unwrap();
        let operator =
            MotorOperator::new(motor, DomainRole::Geometry, DomainRole::Geometry).unwrap();
        let source = GaValue::new(point(f32::MAX, 0.0, 0.0), DomainRole::Geometry).unwrap();
        assert_eq!(operator.apply(&source), Err(GaFieldError::NumericOverflow));
    }

    #[test]
    fn operator_is_object_safe_and_polymorphic() {
        let identity = MotorOperator::new(
            Motor::identity(),
            DomainRole::Geometry,
            DomainRole::Geometry,
        )
        .unwrap();
        let translated = MotorOperator::new(
            Motor::translation(0.0, 1.0, 0.0).unwrap(),
            DomainRole::Geometry,
            DomainRole::Geometry,
        )
        .unwrap();
        let operators: [&dyn GaOperator; 2] = [&identity, &translated];
        let source = GaValue::new(point(1.0, 2.0, 3.0), DomainRole::Geometry).unwrap();
        let results: Vec<GaValue> = operators
            .iter()
            .map(|operator| apply_operator(*operator, &source).unwrap())
            .collect();
        assert_eq!(results[0].value(), source.value());
        assert_point_close(results[1].value(), [1.0, 3.0, 3.0], 1e-5);
    }

    #[test]
    fn errors_display_and_source() {
        let variants = [
            GaFieldError::NonFinite,
            GaFieldError::InvalidRole("x".into()),
            GaFieldError::InvalidDims([0, 1, 1]),
            GaFieldError::TooManySamples,
            GaFieldError::InvalidSpacing,
            GaFieldError::SampleCountMismatch {
                expected: 2,
                actual: 1,
            },
            GaFieldError::IndexOutOfBounds {
                coords: [1, 0, 0],
                dims: [1, 1, 1],
            },
            GaFieldError::OperatorRoleMismatch {
                expected: DomainRole::Geometry,
                actual: DomainRole::Light,
            },
            GaFieldError::InvalidMotor(GaError::InvalidMotor),
            GaFieldError::NumericOverflow,
            GaFieldError::AllocationFailed,
            GaFieldError::InvalidJson("bad".into()),
            GaFieldError::UnsupportedSchema(9),
        ];
        for error in variants {
            assert!(!error.to_string().is_empty());
            let source = std::error::Error::source(&error);
            match error {
                GaFieldError::InvalidMotor(_) => assert!(source.is_some()),
                _ => assert!(source.is_none()),
            }
        }
        let boxed: Box<dyn std::error::Error> = Box::new(GaFieldError::NonFinite);
        assert!(boxed.to_string().contains("non-finite"));
    }

    #[test]
    fn typed_ga_value_descriptor_round_trip_and_legacy_json_compat() {
        let mv = point(1.0, 2.0, 3.0);
        let desc = GaValueDescriptor::new(
            AlgebraKind::Pga3d,
            GeometryKind::Point,
            GradeMask::from_grades(&[3]),
            UnitDimension::Meter,
        );
        let typed = GaValue::typed(mv, DomainRole::Geometry, desc).unwrap();
        assert_eq!(typed.algebra(), AlgebraKind::Pga3d);
        assert_eq!(typed.geometry_kind(), GeometryKind::Point);
        assert_eq!(typed.grade_mask(), GradeMask::from_grades(&[3]));
        assert_eq!(typed.unit(), UnitDimension::Meter);

        let json2 = typed.to_typed_json_value().unwrap();
        let parsed2 = GaValue::from_json_value(&json2).unwrap();
        assert_eq!(parsed2.role(), DomainRole::Geometry);
        assert_eq!(parsed2.descriptor(), desc);
        assert!(parsed2.value().approx_eq(&mv, 0.0));

        // Legacy schema 1 has no descriptor and must still parse.
        let legacy = GaValue::new(mv, DomainRole::Geometry)
            .unwrap()
            .to_json_value()
            .unwrap();
        let parsed_legacy = GaValue::from_json_value(&legacy).unwrap();
        assert_eq!(parsed_legacy.algebra(), AlgebraKind::Pga3d);
        assert_eq!(parsed_legacy.geometry_kind(), GeometryKind::Unknown);
        assert_eq!(parsed_legacy.grade_mask(), GradeMask::ANY);
        assert_eq!(parsed_legacy.unit(), UnitDimension::Dimensionless);
    }

    #[test]
    fn typed_ga_value_rejects_incompatible_descriptor() {
        let mv = point(0.0, 0.0, 0.0);
        let bad = GaValueDescriptor::new(
            AlgebraKind::Cga3d,
            GeometryKind::Point,
            GradeMask::ANY,
            UnitDimension::Meter,
        );
        let err = GaValue::typed(mv, DomainRole::Geometry, bad).unwrap_err();
        assert!(matches!(err, GaFieldError::InvalidDescriptor(_)));

        // Same coefficient count does not make a different algebra compatible.
        let same_len = GaValueDescriptor::new(
            AlgebraKind::Minkowski3p1,
            GeometryKind::Point,
            GradeMask::ANY,
            UnitDimension::Meter,
        );
        let err = GaValue::typed(mv, DomainRole::Geometry, same_len).unwrap_err();
        assert!(matches!(err, GaFieldError::InvalidDescriptor(_)));
    }

    #[test]
    fn with_role_and_map_role_preserve_descriptor() {
        let desc = GaValueDescriptor::new(
            AlgebraKind::Pga3d,
            GeometryKind::Point,
            GradeMask::from_grades(&[3]),
            UnitDimension::Meter,
        );
        let value = GaValue::typed(point(1.0, 0.0, 0.0), DomainRole::Geometry, desc).unwrap();
        let remapped = value.map_role(DomainRole::Animation);
        assert_eq!(remapped.role(), DomainRole::Animation);
        assert_eq!(remapped.descriptor(), desc);
        let same = remapped.with_role(DomainRole::Ui);
        assert_eq!(same.role(), DomainRole::Ui);
        assert_eq!(same.descriptor(), desc);
    }

    #[test]
    fn binary_motor_sandwich_operator_success_and_role_mismatch() {
        let motor = *Motor::translation(1.0, 2.0, 3.0).unwrap().multivector();
        let motor_desc = GaValueDescriptor::new(
            AlgebraKind::Pga3d,
            GeometryKind::Motor,
            GradeMask::from_grades(&[0, 2, 4]),
            UnitDimension::Dimensionless,
        );
        let point_desc = GaValueDescriptor::new(
            AlgebraKind::Pga3d,
            GeometryKind::Point,
            GradeMask::from_grades(&[3]),
            UnitDimension::Meter,
        );
        let lhs = GaValue::typed(motor, DomainRole::Animation, motor_desc).unwrap();
        let rhs = GaValue::typed(point(0.0, 0.0, 0.0), DomainRole::Geometry, point_desc).unwrap();
        let op = MotorSandwichBinaryOperator::new(
            DomainRole::Animation,
            DomainRole::Geometry,
            DomainRole::Geometry,
            GradeMask::from_grades(&[3]),
            point_desc,
        );
        let out = apply_binary_operator(&op, &lhs, &rhs).unwrap();
        assert_eq!(out.role(), DomainRole::Geometry);
        assert_eq!(out.geometry_kind(), GeometryKind::Point);
        assert_point_close(out.value(), [1.0, 2.0, 3.0], 1.0e-4);

        let bad_role = GaValue::typed(point(0.0, 0.0, 0.0), DomainRole::Ui, point_desc).unwrap();
        let err = op.apply(&lhs, &bad_role).unwrap_err();
        assert!(matches!(err, GaFieldError::OperatorRoleMismatch { .. }));
    }

    #[test]
    fn binary_motor_sandwich_operator_rejects_grade_and_geometry_mismatch() {
        let motor = *Motor::translation(1.0, 0.0, 0.0).unwrap().multivector();
        let motor_desc = GaValueDescriptor::new(
            AlgebraKind::Pga3d,
            GeometryKind::Motor,
            GradeMask::from_grades(&[0, 2, 4]),
            UnitDimension::Dimensionless,
        );
        let point_desc = GaValueDescriptor::new(
            AlgebraKind::Pga3d,
            GeometryKind::Point,
            GradeMask::from_grades(&[3]),
            UnitDimension::Meter,
        );
        let lhs = GaValue::typed(motor, DomainRole::Animation, motor_desc).unwrap();
        let rhs = GaValue::typed(point(0.0, 0.0, 0.0), DomainRole::Geometry, point_desc).unwrap();
        let op = MotorSandwichBinaryOperator::new(
            DomainRole::Animation,
            DomainRole::Geometry,
            DomainRole::Geometry,
            GradeMask::from_grades(&[1]),
            point_desc,
        );
        let err = op.apply(&lhs, &rhs).unwrap_err();
        assert!(matches!(err, GaFieldError::GradeMismatch { .. }));

        let bad_lhs_desc = GaValueDescriptor::new(
            AlgebraKind::Pga3d,
            GeometryKind::Point,
            GradeMask::from_grades(&[3]),
            UnitDimension::Meter,
        );
        let bad_lhs =
            GaValue::typed(point(0.0, 0.0, 0.0), DomainRole::Animation, bad_lhs_desc).unwrap();
        let op2 = MotorSandwichBinaryOperator::new(
            DomainRole::Animation,
            DomainRole::Geometry,
            DomainRole::Geometry,
            GradeMask::ANY,
            point_desc,
        );
        let err = op2.apply(&bad_lhs, &rhs).unwrap_err();
        assert!(matches!(err, GaFieldError::OperatorGeometryMismatch { .. }));
    }

    #[test]
    fn typed_context_round_trip_and_schema1_compat() {
        let mut value = GaValue::typed(
            point(1.0, 2.0, 3.0),
            DomainRole::Geometry,
            GaValueDescriptor::new(
                AlgebraKind::Pga3d,
                GeometryKind::Point,
                GradeMask::from_grades(&[3]),
                UnitDimension::Meter,
            ),
        )
        .unwrap();
        let ctx = ObjectContext {
            frame: FrameId(7),
            units: UnitSystemId(2),
            time: Some(TimePoint::new(ClockId(1), 42)),
        };
        value = value.with_context(ctx);
        assert_eq!(value.context(), ctx);

        let json2 = value.to_typed_json_value().unwrap();
        let parsed = GaValue::from_json_value(&json2).unwrap();
        assert_eq!(parsed.context(), ctx);
        assert_eq!(parsed.descriptor(), value.descriptor());

        // schema 1 remains valid and defaults to world context.
        let legacy = GaValue::new(point(0.0, 0.0, 0.0), DomainRole::Geometry)
            .unwrap()
            .to_json_value()
            .unwrap();
        let parsed_legacy = GaValue::from_json_value(&legacy).unwrap();
        assert_eq!(parsed_legacy.context(), ObjectContext::world());
    }

    #[test]
    fn typed_json_context_rejects_invalid_shapes() {
        let value = GaValue::typed_with_context(
            point(0.0, 0.0, 0.0),
            DomainRole::Geometry,
            GaValueDescriptor::new(
                AlgebraKind::Pga3d,
                GeometryKind::Point,
                GradeMask::from_grades(&[3]),
                UnitDimension::Meter,
            ),
            ObjectContext::world(),
        )
        .unwrap();
        let _ok = value.to_typed_json_value().unwrap();

        let bad_frame = {
            let mut v = value.to_typed_json_value().unwrap();
            if let json::Value::Object(entries) = &mut v {
                for (k, val) in entries.iter_mut() {
                    if k == "frame" {
                        *val = json::Value::string("bad");
                    }
                }
            }
            v
        };
        assert!(matches!(
            GaValue::from_json_value(&bad_frame),
            Err(GaFieldError::InvalidJson(_))
        ));

        let bad_time = {
            let mut v = value.to_typed_json_value().unwrap();
            if let json::Value::Object(entries) = &mut v {
                for (k, val) in entries.iter_mut() {
                    if k == "time" {
                        *val = json::Value::Number(1.0);
                    }
                }
            }
            v
        };
        assert!(matches!(
            GaValue::from_json_value(&bad_time),
            Err(GaFieldError::InvalidJson(_))
        ));

        let unknown_top = {
            let mut v = value.to_typed_json_value().unwrap();
            if let json::Value::Object(entries) = &mut v {
                entries.push(("extra".to_owned(), json::Value::Null));
            }
            v
        };
        assert!(matches!(
            GaValue::from_json_value(&unknown_top),
            Err(GaFieldError::InvalidJson(_))
        ));
    }

    #[test]
    fn binary_operator_rejects_context_mismatch() {
        let motor = *Motor::translation(1.0, 0.0, 0.0).unwrap().multivector();
        let motor_desc = GaValueDescriptor::new(
            AlgebraKind::Pga3d,
            GeometryKind::Motor,
            GradeMask::from_grades(&[0, 2, 4]),
            UnitDimension::Dimensionless,
        );
        let point_desc = GaValueDescriptor::new(
            AlgebraKind::Pga3d,
            GeometryKind::Point,
            GradeMask::from_grades(&[3]),
            UnitDimension::Meter,
        );
        let lhs = GaValue::typed_with_context(
            motor,
            DomainRole::Animation,
            motor_desc,
            ObjectContext {
                frame: FrameId(1),
                units: UnitSystemId::WORLD,
                time: None,
            },
        )
        .unwrap();
        let rhs = GaValue::typed_with_context(
            point(0.0, 0.0, 0.0),
            DomainRole::Geometry,
            point_desc,
            ObjectContext {
                frame: FrameId(2),
                units: UnitSystemId::WORLD,
                time: None,
            },
        )
        .unwrap();
        let op = MotorSandwichBinaryOperator::new(
            DomainRole::Animation,
            DomainRole::Geometry,
            DomainRole::Geometry,
            GradeMask::from_grades(&[3]),
            point_desc,
        );
        let err = op.apply(&lhs, &rhs).unwrap_err();
        assert!(matches!(err, GaFieldError::ContextMismatch { .. }));
    }

    #[test]
    fn typed_wrappers_round_trip_and_validate() {
        let p = Point3::new(1.0, 2.0, 3.0).unwrap();
        let gv = p.to_ga_value(DomainRole::Geometry).unwrap();
        let p2 = Point3::try_from_ga_value(&gv).unwrap();
        assert_eq!(p2.coords(), [1.0, 2.0, 3.0]);

        let pl = Plane3::new([0.0, 0.0, 1.0], 2.0).unwrap();
        let gv = pl.to_ga_value(DomainRole::Geometry).unwrap();
        let pl2 = Plane3::try_from_ga_value(&gv).unwrap();
        assert!((pl2.normal()[2] - 1.0).abs() < 1e-4);
        assert!((pl2.offset() - 2.0).abs() < 1e-4);

        let d = Direction3::new(3.0, 0.0, 0.0).unwrap();
        let gv = d.to_ga_value(DomainRole::Geometry).unwrap();
        let d2 = Direction3::try_from_ga_value(&gv).unwrap();
        assert_eq!(d2.coords(), [3.0, 0.0, 0.0]);

        let m = MotorPose::from_motor(Motor::translation(1.0, 0.0, 0.0).unwrap()).unwrap();
        let gv = m.to_ga_value(DomainRole::Animation).unwrap();
        let m2 = MotorPose::try_from_ga_value(&gv).unwrap();
        let p = Point3::new(0.0, 0.0, 0.0)
            .unwrap()
            .to_ga_value(DomainRole::Geometry)
            .unwrap();
        let out = m2.motor().apply_multivector(p.value()).unwrap();
        let out = Point3::try_from_ga_value(
            &GaValue::typed(
                out,
                DomainRole::Geometry,
                GaValueDescriptor::new(
                    AlgebraKind::Pga3d,
                    GeometryKind::Point,
                    GradeMask::from_grades(&[3]),
                    UnitDimension::Meter,
                ),
            )
            .unwrap(),
        )
        .unwrap();
        assert!((out.coords()[0] - 1.0).abs() < 1e-4);

        let bad =
            Point3::try_from_ga_value(&d.to_ga_value(DomainRole::Geometry).unwrap()).unwrap_err();
        assert!(matches!(
            bad,
            GaFieldError::OperatorGeometryMismatch { .. } | GaFieldError::GradeMismatch { .. }
        ));
    }
}
