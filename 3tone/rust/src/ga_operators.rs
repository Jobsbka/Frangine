//! Typed GA graph operators (PGA3D) with JSON specs and executor-friendly ports.
//!
//! This module provides reusable, deterministic operator definitions for GA node
//! kernels (T-098/T-113): binary PGA products/joins/meets and field operators.
//! It does not register graph nodes; node wiring lives in `nodes.rs`/`factory.rs`.
//!
//! Port type names are stable string contracts used by graph node declarations.

use crate::ga::{GaError, Motor, Pga3d};
use crate::ga_field::{
    AlgebraKind, DomainRole, GaBinaryOperator, GaField, GaFieldError, GaOperator, GaValue,
    GaValueDescriptor, GeometryKind, GradeMask, MotorOperator, MotorSandwichBinaryOperator,
    UnitDimension,
};
use crate::json;
use std::fmt;

/// Graph port type: raw `PGA3D` multivector (`Value::Pga3d`).
pub const PORT_PGA3D: &str = "pga3d";
/// Graph port type: legacy role-tagged GA value (`Value::GaValue`, schema 1).
pub const PORT_GA_VALUE: &str = "ga_value";
/// Graph port type: typed GA value (`Value::GaTyped`, schema 2).
pub const PORT_GA_TYPED: &str = "ga_typed";
/// Graph port type: scalar number (`Value::Number`).
pub const PORT_NUMBER: &str = "number";
/// Graph port type: integer/index (`Value::Integer`).
pub const PORT_INTEGER: &str = "integer";

/// Port declaration for a GA operator.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GaPortSpec {
    /// Graph port name.
    pub name: &'static str,
    /// Graph port type name contract.
    pub type_name: &'static str,
}

impl GaPortSpec {
    #[must_use]
    /// Create a GA port specification.
    pub const fn new(name: &'static str, type_name: &'static str) -> Self {
        Self { name, type_name }
    }
}

/// Typed error for GA operator spec/JSON/application boundaries.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GaOperatorError {
    /// Unknown operator kind/name.
    InvalidKind(String),
    /// JSON shape/type/field error.
    InvalidJson(String),
    /// Unsupported schema version.
    UnsupportedSchema(u64),
    /// Operand algebra/role/grade/context/geometry mismatch.
    InvalidOperand(GaFieldError),
    /// Numeric/domain failure from GA algebra.
    Algebra(GaFieldError),
}

impl fmt::Display for GaOperatorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidKind(name) => write!(f, "unknown GA operator kind '{name}'"),
            Self::InvalidJson(message) => write!(f, "invalid GA operator JSON: {message}"),
            Self::UnsupportedSchema(version) => {
                write!(f, "unsupported GA operator schema version {version}")
            }
            Self::InvalidOperand(error) => write!(f, "invalid GA operator operand: {error}"),
            Self::Algebra(error) => write!(f, "GA operator failed: {error}"),
        }
    }
}

impl std::error::Error for GaOperatorError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidOperand(error) | Self::Algebra(error) => Some(error),
            Self::InvalidKind(_) | Self::InvalidJson(_) | Self::UnsupportedSchema(_) => None,
        }
    }
}

impl From<GaFieldError> for GaOperatorError {
    fn from(error: GaFieldError) -> Self {
        match error {
            GaFieldError::OperatorRoleMismatch { .. }
            | GaFieldError::OperatorAlgebraMismatch { .. }
            | GaFieldError::OperatorGeometryMismatch { .. }
            | GaFieldError::GradeMismatch { .. }
            | GaFieldError::InvalidDescriptor(_)
            | GaFieldError::ContextMismatch { .. }
            | GaFieldError::InvalidContext(_)
            | GaFieldError::InvalidRole(_)
            | GaFieldError::InvalidAlgebra(_)
            | GaFieldError::InvalidGeometryKind(_)
            | GaFieldError::InvalidUnit(_) => Self::InvalidOperand(error),
            _ => Self::Algebra(error),
        }
    }
}

fn json_err(error: json::JsonError) -> GaOperatorError {
    GaOperatorError::InvalidJson(error.to_string())
}

fn validate_pga3d(value: &Pga3d) -> Result<(), GaOperatorError> {
    value
        .validate()
        .map_err(|_| GaOperatorError::InvalidOperand(GaFieldError::NonFinite))
}

fn expect_object<'a>(
    value: &'a json::Value,
    context: &str,
) -> Result<&'a [(String, json::Value)], GaOperatorError> {
    value
        .as_object()
        .ok_or_else(|| GaOperatorError::InvalidJson(format!("{context} must be a JSON object")))
}

fn expect_key<'a>(
    object: &'a [(String, json::Value)],
    key: &str,
    context: &str,
) -> Result<&'a json::Value, GaOperatorError> {
    object
        .iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value)
        .ok_or_else(|| GaOperatorError::InvalidJson(format!("{context} is missing '{key}'")))
}

fn expect_string<'a>(value: &'a json::Value, context: &str) -> Result<&'a str, GaOperatorError> {
    value
        .as_str()
        .ok_or_else(|| GaOperatorError::InvalidJson(format!("{context} must be a string")))
}

fn expect_u64(value: &json::Value, context: &str) -> Result<u64, GaOperatorError> {
    value.as_u64().ok_or_else(|| {
        GaOperatorError::InvalidJson(format!("{context} must be an unsigned integer"))
    })
}

fn expect_u16(value: &json::Value, context: &str) -> Result<u16, GaOperatorError> {
    let raw = expect_u64(value, context)?;
    u16::try_from(raw)
        .map_err(|_| GaOperatorError::InvalidJson(format!("{context} is out of range for u16")))
}

fn ensure_only_keys(
    object: &[(String, json::Value)],
    allowed: &[&str],
    context: &str,
) -> Result<(), GaOperatorError> {
    for (key, _) in object {
        if !allowed.iter().any(|name| name == key) {
            return Err(GaOperatorError::InvalidJson(format!(
                "{context} has unknown key '{key}'"
            )));
        }
    }
    Ok(())
}

/// Binary GA operator kind for graph nodes.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum GaBinaryOpKind {
    /// Geometric product `lhs * rhs`.
    GeometricProduct,
    /// Exterior/wedge product `lhs ^ rhs`.
    Wedge,
    /// Left contraction `lhs << rhs`.
    LeftContraction,
    /// Motor sandwich `lhs * rhs * reverse(lhs)` (lhs is motor, rhs is value).
    Sandwich,
    /// PGA meet (intersection via duality/regressive product).
    Meet,
    /// PGA join (span via wedge/normalization path).
    Join,
}

impl GaBinaryOpKind {
    #[must_use]
    /// Return the canonical operator kind name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GeometricProduct => "geometric_product",
            Self::Wedge => "wedge",
            Self::LeftContraction => "left_contraction",
            Self::Sandwich => "sandwich",
            Self::Meet => "meet",
            Self::Join => "join",
        }
    }

    /// Parse an operator kind name or alias.
    pub fn parse(name: &str) -> Result<Self, GaOperatorError> {
        match name {
            "geometric_product" | "GeometricProduct" => Ok(Self::GeometricProduct),
            "wedge" | "Wedge" => Ok(Self::Wedge),
            "left_contraction" | "LeftContraction" => Ok(Self::LeftContraction),
            "sandwich" | "Sandwich" => Ok(Self::Sandwich),
            "meet" | "Meet" => Ok(Self::Meet),
            "join" | "Join" => Ok(Self::Join),
            other => Err(GaOperatorError::InvalidKind(other.to_owned())),
        }
    }

    /// Stable graph node kind name (matches existing node naming convention).
    #[must_use]
    pub const fn node_kind_name(self) -> &'static str {
        match self {
            Self::GeometricProduct => "GeometricProductPGA",
            Self::Wedge => "WedgePGA",
            Self::LeftContraction => "LeftContractionPGA",
            Self::Sandwich => "SandwichPGA",
            Self::Meet => "MeetPGA",
            Self::Join => "JoinPGA",
        }
    }

    /// Typed input ports for raw PGA graph nodes.
    #[must_use]
    pub const fn pga_ports(self) -> [GaPortSpec; 2] {
        match self {
            Self::Sandwich => [
                GaPortSpec::new("motor", PORT_PGA3D),
                GaPortSpec::new("value", PORT_PGA3D),
            ],
            _ => [
                GaPortSpec::new("lhs", PORT_PGA3D),
                GaPortSpec::new("rhs", PORT_PGA3D),
            ],
        }
    }

    /// Typed output port for raw PGA graph nodes.
    #[must_use]
    pub const fn pga_output_port(self) -> GaPortSpec {
        GaPortSpec::new("result", PORT_PGA3D)
    }

    /// Apply the operator to raw PGA3D multivectors.
    pub fn apply_pga3d(self, lhs: &Pga3d, rhs: &Pga3d) -> Result<Pga3d, GaOperatorError> {
        validate_pga3d(lhs)?;
        validate_pga3d(rhs)?;
        let result = match self {
            Self::GeometricProduct => lhs.geometric_product(rhs),
            Self::Wedge => lhs.wedge(rhs),
            Self::LeftContraction => lhs.left_contraction(rhs),
            Self::Sandwich => {
                let motor = Motor::from_multivector(*lhs).map_err(GaFieldError::from)?;
                motor.apply_multivector(rhs)
            }
            Self::Meet => lhs.meet(rhs),
            Self::Join => lhs.join(rhs),
        };
        result.map_err(|error| GaOperatorError::from(map_ga_error(error)))
    }
}

impl fmt::Display for GaBinaryOpKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

fn map_ga_error(error: GaError) -> GaFieldError {
    match error {
        GaError::NonFinite => GaFieldError::NumericOverflow,
        other => GaFieldError::InvalidMotor(other),
    }
}

/// Serializable typed binary GA operator specification.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaBinaryOp {
    kind: GaBinaryOpKind,
    left_role: DomainRole,
    right_role: DomainRole,
    output_role: DomainRole,
    right_grade_mask: GradeMask,
    output_descriptor: GaValueDescriptor,
}

impl GaBinaryOp {
    /// Supported JSON schema version for binary operator specs.
    pub const SCHEMA_VERSION: u64 = 1;

    #[must_use]
    /// Create a binary operator specification from all parameters.
    pub const fn new(
        kind: GaBinaryOpKind,
        left_role: DomainRole,
        right_role: DomainRole,
        output_role: DomainRole,
        right_grade_mask: GradeMask,
        output_descriptor: GaValueDescriptor,
    ) -> Self {
        Self {
            kind,
            left_role,
            right_role,
            output_role,
            right_grade_mask,
            output_descriptor,
        }
    }

    /// Convenience constructor for raw PGA product ops on generic values.
    #[must_use]
    pub const fn pga(kind: GaBinaryOpKind) -> Self {
        Self {
            kind,
            left_role: DomainRole::Generic,
            right_role: DomainRole::Generic,
            output_role: DomainRole::Generic,
            right_grade_mask: GradeMask::ANY,
            output_descriptor: GaValueDescriptor::pga3d_unknown(),
        }
    }

    #[must_use]
    /// Return the binary operation kind.
    pub const fn kind(&self) -> GaBinaryOpKind {
        self.kind
    }

    #[must_use]
    /// Return the required role of the left operand.
    pub const fn left_role(&self) -> DomainRole {
        self.left_role
    }

    #[must_use]
    /// Return the required role of the right operand.
    pub const fn right_role(&self) -> DomainRole {
        self.right_role
    }

    #[must_use]
    /// Return the role of the output value.
    pub const fn output_role(&self) -> DomainRole {
        self.output_role
    }

    /// Typed input ports for graph-node registration.
    #[must_use]
    pub const fn input_ports(&self) -> [GaPortSpec; 2] {
        self.kind.pga_ports()
    }

    /// Typed output ports for graph-node registration.
    #[must_use]
    pub const fn output_port(&self) -> GaPortSpec {
        self.kind.pga_output_port()
    }

    /// Apply to raw PGA multivectors (no role/context checks).
    pub fn apply_pga3d(&self, lhs: &Pga3d, rhs: &Pga3d) -> Result<Pga3d, GaOperatorError> {
        validate_pga3d(lhs)?;
        validate_pga3d(rhs)?;
        self.kind.apply_pga3d(lhs, rhs)
    }

    /// Apply to typed GA values with role/algebra/grade/context validation.
    pub fn apply_typed(&self, lhs: &GaValue, rhs: &GaValue) -> Result<GaValue, GaOperatorError> {
        validate_pga3d(lhs.value())?;
        validate_pga3d(rhs.value())?;
        if self.output_descriptor.algebra != AlgebraKind::Pga3d {
            return Err(GaOperatorError::InvalidOperand(
                GaFieldError::InvalidDescriptor(format!(
                    "GaBinaryOp output descriptor algebra must be pga3d, got {}",
                    self.output_descriptor.algebra
                )),
            ));
        }
        if lhs.role() != self.left_role {
            return Err(GaOperatorError::InvalidOperand(
                GaFieldError::OperatorRoleMismatch {
                    expected: self.left_role,
                    actual: lhs.role(),
                },
            ));
        }
        if rhs.role() != self.right_role {
            return Err(GaOperatorError::InvalidOperand(
                GaFieldError::OperatorRoleMismatch {
                    expected: self.right_role,
                    actual: rhs.role(),
                },
            ));
        }
        lhs.context().ensure_compatible(&rhs.context())?;
        if lhs.algebra() != AlgebraKind::Pga3d {
            return Err(GaOperatorError::InvalidOperand(
                GaFieldError::OperatorAlgebraMismatch {
                    expected: AlgebraKind::Pga3d,
                    actual: lhs.algebra(),
                },
            ));
        }
        if rhs.algebra() != AlgebraKind::Pga3d {
            return Err(GaOperatorError::InvalidOperand(
                GaFieldError::OperatorAlgebraMismatch {
                    expected: AlgebraKind::Pga3d,
                    actual: rhs.algebra(),
                },
            ));
        }
        let right_grade_ok = self.right_grade_mask.0 == GradeMask::ANY.0
            || (rhs.grade_mask().0 & !self.right_grade_mask.0) == 0;
        if !right_grade_ok {
            return Err(GaOperatorError::InvalidOperand(
                GaFieldError::GradeMismatch {
                    expected: self.right_grade_mask,
                    actual: rhs.grade_mask(),
                },
            ));
        }
        if self.kind == GaBinaryOpKind::Sandwich {
            // Reuse validated sandwich semantics for motor/value checks.
            let motor_op = MotorSandwichBinaryOperator::new(
                self.left_role,
                self.right_role,
                self.output_role,
                self.right_grade_mask,
                self.output_descriptor,
            );
            return motor_op.apply(lhs, rhs).map_err(GaOperatorError::from);
        }

        let output = self.kind.apply_pga3d(lhs.value(), rhs.value())?;
        GaValue::typed_with_context(
            output,
            self.output_role,
            self.output_descriptor,
            lhs.context(),
        )
        .map_err(GaOperatorError::from)
    }

    /// Serialize to a strict JSON object.
    pub fn to_json_value(&self) -> Result<json::Value, GaOperatorError> {
        if self.output_descriptor.algebra != AlgebraKind::Pga3d {
            return Err(GaOperatorError::InvalidOperand(
                GaFieldError::InvalidDescriptor(format!(
                    "GaBinaryOp output descriptor algebra must be pga3d, got {}",
                    self.output_descriptor.algebra
                )),
            ));
        }
        let mut object = json::Value::object();
        object
            .insert(
                "schema".to_owned(),
                json::Value::number(Self::SCHEMA_VERSION as f64).map_err(json_err)?,
            )
            .map_err(json_err)?;
        object
            .insert("kind".to_owned(), json::Value::string(self.kind.as_str()))
            .map_err(json_err)?;
        object
            .insert(
                "left_role".to_owned(),
                json::Value::string(self.left_role.as_str()),
            )
            .map_err(json_err)?;
        object
            .insert(
                "right_role".to_owned(),
                json::Value::string(self.right_role.as_str()),
            )
            .map_err(json_err)?;
        object
            .insert(
                "output_role".to_owned(),
                json::Value::string(self.output_role.as_str()),
            )
            .map_err(json_err)?;
        object
            .insert(
                "right_grade_mask".to_owned(),
                json::Value::number(f64::from(self.right_grade_mask.0)).map_err(json_err)?,
            )
            .map_err(json_err)?;
        // Descriptor is intentionally minimal and explicit for stable round-trip.
        let mut descriptor = json::Value::object();
        descriptor
            .insert(
                "algebra".to_owned(),
                json::Value::string(self.output_descriptor.algebra.as_str()),
            )
            .map_err(json_err)?;
        descriptor
            .insert(
                "geometry".to_owned(),
                json::Value::string(self.output_descriptor.geometry.as_str()),
            )
            .map_err(json_err)?;
        descriptor
            .insert(
                "grade_mask".to_owned(),
                json::Value::number(f64::from(self.output_descriptor.grade_mask.0))
                    .map_err(json_err)?,
            )
            .map_err(json_err)?;
        descriptor
            .insert(
                "unit".to_owned(),
                json::Value::string(self.output_descriptor.unit.as_str()),
            )
            .map_err(json_err)?;
        object
            .insert("output_descriptor".to_owned(), descriptor)
            .map_err(json_err)?;
        Ok(object)
    }

    /// Parse from a strict JSON object.
    pub fn from_json_value(value: &json::Value) -> Result<Self, GaOperatorError> {
        let object = expect_object(value, "GaBinaryOp")?;
        ensure_only_keys(
            object,
            &[
                "schema",
                "kind",
                "left_role",
                "right_role",
                "output_role",
                "right_grade_mask",
                "output_descriptor",
            ],
            "GaBinaryOp",
        )?;
        let schema = expect_u64(expect_key(object, "schema", "GaBinaryOp")?, "schema")?;
        if schema != Self::SCHEMA_VERSION {
            return Err(GaOperatorError::UnsupportedSchema(schema));
        }
        let kind = GaBinaryOpKind::parse(expect_string(
            expect_key(object, "kind", "GaBinaryOp")?,
            "kind",
        )?)?;
        let left_role = DomainRole::parse(expect_string(
            expect_key(object, "left_role", "GaBinaryOp")?,
            "left_role",
        )?)
        .map_err(GaOperatorError::from)?;
        let right_role = DomainRole::parse(expect_string(
            expect_key(object, "right_role", "GaBinaryOp")?,
            "right_role",
        )?)
        .map_err(GaOperatorError::from)?;
        let output_role = DomainRole::parse(expect_string(
            expect_key(object, "output_role", "GaBinaryOp")?,
            "output_role",
        )?)
        .map_err(GaOperatorError::from)?;
        let right_grade_mask = GradeMask(expect_u16(
            expect_key(object, "right_grade_mask", "GaBinaryOp")?,
            "right_grade_mask",
        )?);
        let descriptor_obj = expect_object(
            expect_key(object, "output_descriptor", "GaBinaryOp")?,
            "output_descriptor",
        )?;
        ensure_only_keys(
            descriptor_obj,
            &["algebra", "geometry", "grade_mask", "unit"],
            "output_descriptor",
        )?;
        let algebra = AlgebraKind::parse(expect_string(
            expect_key(descriptor_obj, "algebra", "output_descriptor")?,
            "algebra",
        )?)
        .map_err(GaOperatorError::from)?;
        let geometry = GeometryKind::parse(expect_string(
            expect_key(descriptor_obj, "geometry", "output_descriptor")?,
            "geometry",
        )?)
        .map_err(GaOperatorError::from)?;
        let grade_mask = GradeMask(expect_u16(
            expect_key(descriptor_obj, "grade_mask", "output_descriptor")?,
            "grade_mask",
        )?);
        let unit = UnitDimension::parse(expect_string(
            expect_key(descriptor_obj, "unit", "output_descriptor")?,
            "unit",
        )?)
        .map_err(GaOperatorError::from)?;
        let output_descriptor = GaValueDescriptor::new(algebra, geometry, grade_mask, unit);
        if output_descriptor.algebra != AlgebraKind::Pga3d {
            return Err(GaOperatorError::InvalidOperand(
                GaFieldError::InvalidDescriptor(format!(
                    "GaBinaryOp output descriptor algebra must be pga3d, got {}",
                    output_descriptor.algebra
                )),
            ));
        }
        Ok(Self {
            kind,
            left_role,
            right_role,
            output_role,
            right_grade_mask,
            output_descriptor,
        })
    }
}

/// Field operator: applies a motor to every field sample (deterministic, allocating result).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaFieldOperator {
    motor: MotorOperator,
}

impl GaFieldOperator {
    /// Supported JSON schema version for field operator specs.
    pub const SCHEMA_VERSION: u64 = 1;

    /// Create a field operator wrapping a motor operator.
    pub fn new(motor: MotorOperator) -> Self {
        Self { motor }
    }

    #[must_use]
    /// Return the wrapped motor operator.
    pub const fn motor_operator(&self) -> &MotorOperator {
        &self.motor
    }

    /// Typed ports for graph-node registration.
    #[must_use]
    pub const fn input_ports() -> [GaPortSpec; 1] {
        [GaPortSpec::new("field", PORT_GA_VALUE)]
    }

    #[must_use]
    /// Return the typed output port for graph-node registration.
    pub const fn output_port() -> GaPortSpec {
        GaPortSpec::new("field", PORT_GA_VALUE)
    }

    /// Apply to a single typed GA value.
    pub fn apply_value(&self, value: &GaValue) -> Result<GaValue, GaOperatorError> {
        validate_pga3d(value.value())?;
        GaOperator::apply(&self.motor, value).map_err(GaOperatorError::from)
    }

    /// Apply to a dense field, producing a new field with remapped role.
    ///
    /// Allocation happens only for the output sample buffer (same size as input).
    /// No allocation happens per-sample.
    pub fn apply_field(&self, field: &GaField) -> Result<GaField, GaOperatorError> {
        if field.role() != self.motor.input_role() {
            return Err(GaOperatorError::InvalidOperand(
                GaFieldError::OperatorRoleMismatch {
                    expected: self.motor.input_role(),
                    actual: field.role(),
                },
            ));
        }
        let mut out: Vec<Pga3d> = Vec::new();
        if out.try_reserve_exact(field.samples().len()).is_err() {
            return Err(GaOperatorError::Algebra(GaFieldError::AllocationFailed));
        }
        for sample in field.samples() {
            let value =
                GaValue::new(*sample, self.motor.input_role()).map_err(GaOperatorError::from)?;
            let transformed = self.apply_value(&value)?;
            out.push(*transformed.value());
        }
        GaField::new(
            field.dims(),
            field.origin(),
            field.spacing(),
            self.motor.output_role(),
            out,
        )
        .map_err(GaOperatorError::from)
    }

    /// Serialize as JSON (motor multivector coeffs + roles).
    pub fn to_json_value(&self) -> Result<json::Value, GaOperatorError> {
        validate_pga3d(self.motor.motor().multivector())?;
        let mut object = json::Value::object();
        object
            .insert(
                "schema".to_owned(),
                json::Value::number(Self::SCHEMA_VERSION as f64).map_err(json_err)?,
            )
            .map_err(json_err)?;
        object
            .insert("type".to_owned(), json::Value::string("ga_field_operator"))
            .map_err(json_err)?;
        object
            .insert(
                "input_role".to_owned(),
                json::Value::string(self.motor.input_role().as_str()),
            )
            .map_err(json_err)?;
        object
            .insert(
                "output_role".to_owned(),
                json::Value::string(self.motor.output_role().as_str()),
            )
            .map_err(json_err)?;
        let coeffs = self
            .motor
            .motor()
            .multivector()
            .coefficients()
            .iter()
            .map(|v| json::Value::number(f64::from(*v)))
            .collect::<Result<Vec<_>, _>>()
            .map_err(json_err)?;
        object
            .insert("motor_coeffs".to_owned(), json::Value::Array(coeffs))
            .map_err(json_err)?;
        Ok(object)
    }

    /// Parse from JSON.
    pub fn from_json_value(value: &json::Value) -> Result<Self, GaOperatorError> {
        let object = expect_object(value, "GaFieldOperator")?;
        ensure_only_keys(
            object,
            &[
                "schema",
                "type",
                "input_role",
                "output_role",
                "motor_coeffs",
            ],
            "GaFieldOperator",
        )?;
        let schema = expect_u64(expect_key(object, "schema", "GaFieldOperator")?, "schema")?;
        if schema != Self::SCHEMA_VERSION {
            return Err(GaOperatorError::UnsupportedSchema(schema));
        }
        let ty = expect_string(expect_key(object, "type", "GaFieldOperator")?, "type")?;
        if ty != "ga_field_operator" {
            return Err(GaOperatorError::InvalidJson(format!(
                "GaFieldOperator type must be 'ga_field_operator', got '{ty}'"
            )));
        }
        let input_role = DomainRole::parse(expect_string(
            expect_key(object, "input_role", "GaFieldOperator")?,
            "input_role",
        )?)
        .map_err(GaOperatorError::from)?;
        let output_role = DomainRole::parse(expect_string(
            expect_key(object, "output_role", "GaFieldOperator")?,
            "output_role",
        )?)
        .map_err(GaOperatorError::from)?;
        let coeffs_value = expect_key(object, "motor_coeffs", "GaFieldOperator")?;
        let coeffs = coeffs_value.as_array().ok_or_else(|| {
            GaOperatorError::InvalidJson("motor_coeffs must be an array".to_owned())
        })?;
        if coeffs.len() != 16 {
            return Err(GaOperatorError::InvalidJson(format!(
                "motor_coeffs must have 16 entries, got {}",
                coeffs.len()
            )));
        }
        let mut out = [0.0f32; 16];
        for (index, value) in coeffs.iter().enumerate() {
            let number = match value {
                json::Value::Number(number) => *number,
                _ => {
                    return Err(GaOperatorError::InvalidJson(format!(
                        "motor_coeffs[{index}] must be a number"
                    )))
                }
            };
            if !number.is_finite() || number.abs() > f64::from(f32::MAX) {
                return Err(GaOperatorError::InvalidOperand(GaFieldError::NonFinite));
            }
            out[index] = number as f32;
        }
        let mv =
            Pga3d::from_coefficients(out).map_err(|e| GaOperatorError::from(map_ga_error(e)))?;
        let motor = MotorOperator::from_multivector(mv, input_role, output_role)
            .map_err(GaOperatorError::from)?;
        Ok(Self { motor })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ga::{Motor, Pga3d};
    use crate::ga_field::{
        AlgebraKind, DomainRole, GaField, GaValue, GaValueDescriptor, GeometryKind, GradeMask,
        UnitDimension,
    };
    use crate::runtime::NodeKernel;
    use crate::{Executor, Graph, Node, Value};

    fn point(x: f32, y: f32, z: f32) -> Pga3d {
        Pga3d::point(x, y, z).unwrap()
    }

    fn pga_node(name: &str, in_ports: usize) -> Node {
        Node::new(
            name,
            vec!["pga3d".to_owned(); in_ports],
            vec!["pga3d".to_owned()],
        )
    }

    struct PgaBinaryKernel(GaBinaryOpKind);
    impl NodeKernel for PgaBinaryKernel {
        fn evaluate(&self, inputs: &[Value]) -> Result<Vec<Value>, String> {
            let [Value::Pga3d(lhs), Value::Pga3d(rhs)] = inputs else {
                return Err(format!(
                    "{} expects two pga3d inputs",
                    self.0.node_kind_name()
                ));
            };
            self.0
                .apply_pga3d(lhs, rhs)
                .map(|value| vec![Value::Pga3d(value)])
                .map_err(|error| format!("{} failed: {error}", self.0.node_kind_name()))
        }
    }

    struct ConstantPgaKernel(Pga3d);
    impl NodeKernel for ConstantPgaKernel {
        fn evaluate(&self, _inputs: &[Value]) -> Result<Vec<Value>, String> {
            Ok(vec![Value::Pga3d(self.0)])
        }
    }

    #[test]
    fn binary_kind_names_ports_and_json_round_trip() {
        let kinds = [
            GaBinaryOpKind::GeometricProduct,
            GaBinaryOpKind::Wedge,
            GaBinaryOpKind::LeftContraction,
            GaBinaryOpKind::Sandwich,
            GaBinaryOpKind::Meet,
            GaBinaryOpKind::Join,
        ];
        for kind in kinds {
            let parsed = GaBinaryOpKind::parse(kind.as_str()).unwrap();
            assert_eq!(parsed, kind);
            assert_eq!(kind.pga_ports().len(), 2);
            assert_eq!(kind.pga_output_port().type_name, PORT_PGA3D);
            assert!(!kind.node_kind_name().is_empty());
        }
        assert_eq!(
            GaBinaryOpKind::parse("GeometricProduct").unwrap(),
            GaBinaryOpKind::GeometricProduct
        );
        let err = GaBinaryOpKind::parse("Nope").unwrap_err();
        assert!(matches!(err, GaOperatorError::InvalidKind(_)));
    }

    #[test]
    fn binary_op_spec_json_round_trip_and_validation() {
        let spec = GaBinaryOp::new(
            GaBinaryOpKind::Sandwich,
            DomainRole::Animation,
            DomainRole::Geometry,
            DomainRole::Geometry,
            GradeMask::from_grades(&[3]),
            GaValueDescriptor::new(
                AlgebraKind::Pga3d,
                GeometryKind::Point,
                GradeMask::from_grades(&[3]),
                UnitDimension::Meter,
            ),
        );
        let json = spec.to_json_value().unwrap();
        let restored = GaBinaryOp::from_json_value(&json).unwrap();
        assert_eq!(restored, spec);

        let mut bad = json.clone();
        if let json::Value::Object(entries) = &mut bad {
            for (k, v) in entries.iter_mut() {
                if k == "schema" {
                    *v = json::Value::Number(2.0);
                }
            }
        }
        assert!(matches!(
            GaBinaryOp::from_json_value(&bad),
            Err(GaOperatorError::UnsupportedSchema(2))
        ));

        let mut unknown = json.clone();
        if let json::Value::Object(entries) = &mut unknown {
            entries.push(("extra".to_owned(), json::Value::Bool(true)));
        }
        assert!(matches!(
            GaBinaryOp::from_json_value(&unknown),
            Err(GaOperatorError::InvalidJson(_))
        ));

        let mut bad_kind = json;
        if let json::Value::Object(entries) = &mut bad_kind {
            for (k, v) in entries.iter_mut() {
                if k == "kind" {
                    *v = json::Value::string("bogus");
                }
            }
        }
        assert!(matches!(
            GaBinaryOp::from_json_value(&bad_kind),
            Err(GaOperatorError::InvalidKind(_))
        ));
    }

    #[test]
    fn pga_binary_ops_compute_expected_results() {
        let a = Pga3d::basis_blade(1).unwrap(); // e1
        let b = Pga3d::basis_blade(2).unwrap(); // e2
        let gp = GaBinaryOpKind::GeometricProduct
            .apply_pga3d(&a, &b)
            .unwrap();
        let wedge = GaBinaryOpKind::Wedge.apply_pga3d(&a, &b).unwrap();
        assert!(gp.approx_eq(&wedge, 1.0e-6));

        let e3 = Pga3d::basis_blade(4).unwrap();
        let lc = GaBinaryOpKind::LeftContraction.apply_pga3d(&a, &a).unwrap();
        assert!((lc.scalar_part() - 1.0).abs() < 1.0e-5);
        let lc0 = GaBinaryOpKind::LeftContraction
            .apply_pga3d(&a, &e3)
            .unwrap();
        assert!(lc0.norm().unwrap() < 1.0e-5);

        let motor = *Motor::translation(1.0, 2.0, 3.0).unwrap().multivector();
        let p = point(0.0, 0.0, 0.0);
        let moved = GaBinaryOpKind::Sandwich.apply_pga3d(&motor, &p).unwrap();
        let coords = moved.extract_point(crate::ga::EPSILON).unwrap();
        assert!((coords[0] - 1.0).abs() < 1.0e-4);
        assert!((coords[1] - 2.0).abs() < 1.0e-4);
        assert!((coords[2] - 3.0).abs() < 1.0e-4);

        let p0 = point(0.0, 0.0, 0.0);
        let p1 = point(1.0, 0.0, 0.0);
        let p2 = point(0.0, 1.0, 0.0);
        let line = GaBinaryOpKind::Join.apply_pga3d(&p0, &p1).unwrap();
        let plane = GaBinaryOpKind::Join.apply_pga3d(&line, &p2).unwrap();
        let n = plane.norm().unwrap();
        assert!(n > 1.0e-4, "join should produce a plane, norm={n}");

        let xy = Pga3d::plane(0.0, 0.0, 1.0, 0.0).unwrap();
        let xz = Pga3d::plane(0.0, 1.0, 0.0, 0.0).unwrap();
        let meet_line = GaBinaryOpKind::Meet.apply_pga3d(&xy, &xz).unwrap();
        let meet_norm = meet_line.norm().unwrap();
        assert!(meet_norm > 1.0e-5);
    }

    #[test]
    fn typed_binary_op_validates_roles_and_applies() {
        let spec = GaBinaryOp::new(
            GaBinaryOpKind::GeometricProduct,
            DomainRole::Geometry,
            DomainRole::Geometry,
            DomainRole::Geometry,
            GradeMask::ANY,
            GaValueDescriptor::pga3d_unknown(),
        );
        let lhs = GaValue::new(Pga3d::basis_blade(1).unwrap(), DomainRole::Geometry).unwrap();
        let rhs = GaValue::new(Pga3d::basis_blade(2).unwrap(), DomainRole::Geometry).unwrap();
        let out = spec.apply_typed(&lhs, &rhs).unwrap();
        assert_eq!(out.role(), DomainRole::Geometry);
        assert!(out
            .value()
            .approx_eq(&Pga3d::basis_blade(3).unwrap(), 1.0e-6));

        let bad = GaValue::new(Pga3d::basis_blade(2).unwrap(), DomainRole::Sound).unwrap();
        let err = spec.apply_typed(&lhs, &bad).unwrap_err();
        assert!(matches!(
            err,
            GaOperatorError::InvalidOperand(GaFieldError::OperatorRoleMismatch { .. })
        ));
    }

    #[test]
    fn typed_sandwich_rejects_invalid_motor() {
        let spec = GaBinaryOp::pga(GaBinaryOpKind::Sandwich);
        let not_motor = GaValue::new(Pga3d::basis_blade(1).unwrap(), DomainRole::Generic).unwrap(); // odd grade
        let point = GaValue::new(point(0.0, 0.0, 0.0), DomainRole::Generic).unwrap();
        let err = spec.apply_typed(&not_motor, &point).unwrap_err();
        assert!(matches!(
            err,
            GaOperatorError::Algebra(_) | GaOperatorError::InvalidOperand(_)
        ));
    }

    #[test]
    fn field_operator_applies_motor_and_round_trips_json() {
        let motor = MotorOperator::new(
            Motor::translation(1.0, 0.0, 0.0).unwrap(),
            DomainRole::Geometry,
            DomainRole::Geometry,
        )
        .unwrap();
        let op = GaFieldOperator::new(motor);
        let field = GaField::from_fn(
            [2, 1, 1],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            DomainRole::Geometry,
            |[x, _, _]| Ok(point(x as f32, 0.0, 0.0)),
        )
        .unwrap();
        let out = op.apply_field(&field).unwrap();
        assert_eq!(out.role(), DomainRole::Geometry);
        let p = out
            .get(0, 0, 0)
            .unwrap()
            .extract_point(crate::ga::EPSILON)
            .unwrap();
        assert!((p[0] - 1.0).abs() < 1.0e-4);
        let p1 = out
            .get(1, 0, 0)
            .unwrap()
            .extract_point(crate::ga::EPSILON)
            .unwrap();
        assert!((p1[0] - 2.0).abs() < 1.0e-4);

        let json = op.to_json_value().unwrap();
        let restored = GaFieldOperator::from_json_value(&json).unwrap();
        let out2 = restored.apply_field(&field).unwrap();
        assert!(out2
            .get(1, 0, 0)
            .unwrap()
            .approx_eq(&out.get(1, 0, 0).unwrap(), 1.0e-4));

        let bad = GaField::from_fn([1, 1, 1], [0.0; 3], [1.0; 3], DomainRole::Sound, |_| {
            Ok(point(0.0, 0.0, 0.0))
        })
        .unwrap();
        let err = op.apply_field(&bad).unwrap_err();
        assert!(matches!(
            err,
            GaOperatorError::InvalidOperand(GaFieldError::OperatorRoleMismatch { .. })
        ));
    }

    #[test]
    fn executor_runs_binary_ga_ops_end_to_end() {
        let mut graph = Graph::new();
        let c1 = graph.add_node(pga_node("ConstA", 0)).unwrap();
        let c2 = graph.add_node(pga_node("ConstB", 0)).unwrap();
        let join = graph.add_node(pga_node("JoinPGA", 2)).unwrap();
        graph
            .connect(crate::Connection {
                source: c1,
                source_port: 0,
                destination: join,
                destination_port: 0,
            })
            .unwrap();
        graph
            .connect(crate::Connection {
                source: c2,
                source_port: 0,
                destination: join,
                destination_port: 1,
            })
            .unwrap();

        let mut executor = Executor::new(&graph);
        executor.register_kind("ConstA", ConstantPgaKernel(point(0.0, 0.0, 0.0)));
        executor.register_kind("ConstB", ConstantPgaKernel(point(1.0, 0.0, 0.0)));
        executor.register_kind("JoinPGA", PgaBinaryKernel(GaBinaryOpKind::Join));
        let outputs = executor.run().unwrap();
        let out = outputs.get(&join).unwrap();
        let Value::Pga3d(line) = &out[0] else {
            panic!("expected pga3d")
        };
        assert!(line.norm().unwrap() > 1.0e-5);
    }

    #[test]
    fn executor_propagates_binary_op_errors() {
        let mut graph = Graph::new();
        let c1 = graph.add_node(pga_node("ConstA", 0)).unwrap();
        let c2 = graph.add_node(pga_node("ConstB", 0)).unwrap();
        let sandwich = graph.add_node(pga_node("SandwichPGA", 2)).unwrap();
        graph
            .connect(crate::Connection {
                source: c1,
                source_port: 0,
                destination: sandwich,
                destination_port: 0,
            })
            .unwrap();
        graph
            .connect(crate::Connection {
                source: c2,
                source_port: 0,
                destination: sandwich,
                destination_port: 1,
            })
            .unwrap();

        let mut executor = Executor::new(&graph);
        executor.register_kind("ConstA", ConstantPgaKernel(Pga3d::zero())); // invalid motor
        executor.register_kind("ConstB", ConstantPgaKernel(point(1.0, 0.0, 0.0)));
        executor.register_kind("SandwichPGA", PgaBinaryKernel(GaBinaryOpKind::Sandwich));
        let err = executor.run().unwrap_err();
        match err {
            crate::runtime::ExecutionError::Kernel { node, message } => {
                assert_eq!(node, sandwich);
                assert!(message.contains("SandwichPGA"));
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn field_operator_json_rejects_unknown_key_and_bad_version() {
        let motor = MotorOperator::new(
            Motor::translation(1.0, 0.0, 0.0).unwrap(),
            DomainRole::Geometry,
            DomainRole::Geometry,
        )
        .unwrap();
        let op = GaFieldOperator::new(motor);
        let json = op.to_json_value().unwrap();

        let mut unknown = json.clone();
        if let json::Value::Object(entries) = &mut unknown {
            entries.push(("extra".to_owned(), json::Value::Bool(true)));
        }
        let err = GaFieldOperator::from_json_value(&unknown).unwrap_err();
        assert!(matches!(err, GaOperatorError::InvalidJson(_)));

        let mut bad_schema = json;
        if let json::Value::Object(entries) = &mut bad_schema {
            for (k, v) in entries.iter_mut() {
                if k == "schema" {
                    *v = json::Value::Number(99.0);
                }
            }
        }
        let err = GaFieldOperator::from_json_value(&bad_schema).unwrap_err();
        assert!(matches!(err, GaOperatorError::UnsupportedSchema(99)));
    }

    struct GaFieldMotorKernel(GaFieldOperator);
    impl NodeKernel for GaFieldMotorKernel {
        fn evaluate(&self, inputs: &[Value]) -> Result<Vec<Value>, String> {
            let Some(Value::GaField(field)) = inputs.first() else {
                return Err("GaFieldMotor expects ga_field input".to_owned());
            };
            self.0
                .apply_field(field)
                .map(|out| vec![Value::GaField(std::sync::Arc::new(out))])
                .map_err(|e| format!("GaFieldMotor failed: {e}"))
        }
    }

    struct ConstFieldKernel(GaField);
    impl NodeKernel for ConstFieldKernel {
        fn evaluate(&self, _inputs: &[Value]) -> Result<Vec<Value>, String> {
            Ok(vec![Value::GaField(std::sync::Arc::new(self.0.clone()))])
        }
    }

    #[test]
    fn executor_runs_ga_field_operator_kernel_success_and_failure() {
        let field = GaField::from_fn(
            [1, 1, 1],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            DomainRole::Geometry,
            |_| Ok(point(0.0, 0.0, 0.0)),
        )
        .unwrap();
        let motor = MotorOperator::new(
            Motor::translation(2.0, 0.0, 0.0).unwrap(),
            DomainRole::Geometry,
            DomainRole::Geometry,
        )
        .unwrap();
        let op = GaFieldOperator::new(motor);

        let mut graph = Graph::new();
        let src = graph
            .add_node(Node::new("ConstField", vec![], vec!["ga_field".to_owned()]))
            .unwrap();
        let apply = graph
            .add_node(Node::new(
                "GaFieldMotor",
                vec!["ga_field".to_owned()],
                vec!["ga_field".to_owned()],
            ))
            .unwrap();
        graph
            .connect(crate::Connection {
                source: src,
                source_port: 0,
                destination: apply,
                destination_port: 0,
            })
            .unwrap();

        let mut executor = Executor::new(&graph);
        executor.register_kind("ConstField", ConstFieldKernel(field.clone()));
        executor.register_kind("GaFieldMotor", GaFieldMotorKernel(op));
        let outputs = executor.run().unwrap();
        let Some(Value::GaField(out)) = outputs.get(&apply).and_then(|v| v.first()) else {
            panic!("expected ga_field output");
        };
        let p = out
            .get(0, 0, 0)
            .unwrap()
            .extract_point(crate::ga::EPSILON)
            .unwrap();
        assert!((p[0] - 2.0).abs() < 1.0e-4);

        // Failure path: role mismatch.
        let bad_field = GaField::from_fn([1, 1, 1], [0.0; 3], [1.0; 3], DomainRole::Sound, |_| {
            Ok(point(0.0, 0.0, 0.0))
        })
        .unwrap();
        let mut graph2 = Graph::new();
        let src2 = graph2
            .add_node(Node::new("ConstField", vec![], vec!["ga_field".to_owned()]))
            .unwrap();
        let apply2 = graph2
            .add_node(Node::new(
                "GaFieldMotor",
                vec!["ga_field".to_owned()],
                vec!["ga_field".to_owned()],
            ))
            .unwrap();
        graph2
            .connect(crate::Connection {
                source: src2,
                source_port: 0,
                destination: apply2,
                destination_port: 0,
            })
            .unwrap();
        let mut ex2 = Executor::new(&graph2);
        let motor2 = MotorOperator::new(
            Motor::translation(1.0, 0.0, 0.0).unwrap(),
            DomainRole::Geometry,
            DomainRole::Geometry,
        )
        .unwrap();
        ex2.register_kind("ConstField", ConstFieldKernel(bad_field));
        ex2.register_kind(
            "GaFieldMotor",
            GaFieldMotorKernel(GaFieldOperator::new(motor2)),
        );
        let err = ex2.run().unwrap_err();
        match err {
            crate::runtime::ExecutionError::Kernel { node, message } => {
                assert_eq!(node, apply2);
                assert!(message.contains("GaFieldMotor"));
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn ga_operators_bench_smoke_deterministic() {
        let motor = Motor::translation(0.1, 0.0, 0.0)
            .unwrap()
            .multivector()
            .to_owned();
        let p = point(0.0, 0.0, 0.0);
        let mut cur = p;
        for _ in 0..256 {
            cur = GaBinaryOpKind::Sandwich.apply_pga3d(&motor, &cur).unwrap();
        }
        let coords = cur.extract_point(crate::ga::EPSILON).unwrap();
        assert!(coords[0].is_finite());
        assert!(coords[0] > 0.0);
    }

    #[test]
    fn binary_op_json_rejects_invalid_descriptor_algebra() {
        let spec = GaBinaryOp::new(
            GaBinaryOpKind::GeometricProduct,
            DomainRole::Geometry,
            DomainRole::Geometry,
            DomainRole::Geometry,
            GradeMask::ANY,
            GaValueDescriptor::new(
                AlgebraKind::Cga3d,
                GeometryKind::Unknown,
                GradeMask::ANY,
                UnitDimension::Dimensionless,
            ),
        );
        assert!(spec.to_json_value().is_err());
        let lhs = GaValue::new(Pga3d::basis_blade(1).unwrap(), DomainRole::Geometry).unwrap();
        let rhs = GaValue::new(Pga3d::basis_blade(2).unwrap(), DomainRole::Geometry).unwrap();
        assert!(spec.apply_typed(&lhs, &rhs).is_err());
    }

    #[test]
    fn typed_binary_op_rejects_context_mismatch() {
        let spec = GaBinaryOp::pga(GaBinaryOpKind::GeometricProduct);
        let lhs = GaValue::typed_with_context(
            Pga3d::basis_blade(1).unwrap(),
            DomainRole::Generic,
            GaValueDescriptor::pga3d_unknown(),
            crate::ga_field::ObjectContext {
                frame: crate::ga_field::FrameId(1),
                units: crate::ga_field::UnitSystemId::WORLD,
                time: None,
            },
        )
        .unwrap();
        let rhs = GaValue::new(Pga3d::basis_blade(2).unwrap(), DomainRole::Generic).unwrap();
        let err = spec.apply_typed(&lhs, &rhs).unwrap_err();
        assert!(matches!(
            err,
            GaOperatorError::InvalidOperand(GaFieldError::ContextMismatch { .. })
        ));
    }

    #[test]
    fn typed_binary_op_rejects_grade_mismatch() {
        let spec = GaBinaryOp::new(
            GaBinaryOpKind::GeometricProduct,
            DomainRole::Geometry,
            DomainRole::Geometry,
            DomainRole::Geometry,
            GradeMask::from_grades(&[1]),
            GaValueDescriptor::pga3d_unknown(),
        );
        let lhs = GaValue::new(Pga3d::basis_blade(1).unwrap(), DomainRole::Geometry).unwrap();
        let rhs = GaValue::new(Pga3d::basis_blade(2).unwrap(), DomainRole::Geometry).unwrap();
        let err = spec.apply_typed(&lhs, &rhs).unwrap_err();
        assert!(matches!(
            err,
            GaOperatorError::InvalidOperand(GaFieldError::GradeMismatch { .. })
        ));
    }

    #[test]
    fn field_operator_json_rejects_bad_coeffs() {
        let motor = MotorOperator::new(
            Motor::translation(1.0, 0.0, 0.0).unwrap(),
            DomainRole::Geometry,
            DomainRole::Geometry,
        )
        .unwrap();
        let op = GaFieldOperator::new(motor);
        let json = op.to_json_value().unwrap();

        let mut bad_count = json.clone();
        if let json::Value::Object(entries) = &mut bad_count {
            for (k, v) in entries.iter_mut() {
                if k == "motor_coeffs" {
                    *v = json::Value::Array(vec![json::Value::Number(0.0)]);
                }
            }
        }
        assert!(GaFieldOperator::from_json_value(&bad_count).is_err());

        let mut bad_nan = json.clone();
        if let json::Value::Object(entries) = &mut bad_nan {
            for (k, v) in entries.iter_mut() {
                if k == "motor_coeffs" {
                    if let json::Value::Array(items) = v {
                        items[0] = json::Value::Number(f64::NAN);
                    }
                }
            }
        }
        assert!(GaFieldOperator::from_json_value(&bad_nan).is_err());

        let mut unknown = json.clone();
        if let json::Value::Object(entries) = &mut unknown {
            entries.push(("extra".to_owned(), json::Value::Bool(true)));
        }
        assert!(matches!(
            GaFieldOperator::from_json_value(&unknown),
            Err(GaOperatorError::InvalidJson(_))
        ));

        let mut bad_schema = json;
        if let json::Value::Object(entries) = &mut bad_schema {
            for (k, v) in entries.iter_mut() {
                if k == "schema" {
                    *v = json::Value::Number(7.0);
                }
            }
        }
        assert!(matches!(
            GaFieldOperator::from_json_value(&bad_schema),
            Err(GaOperatorError::UnsupportedSchema(7))
        ));
    }

    #[test]
    fn field_operator_apply_value_rejects_role_mismatch() {
        let motor = MotorOperator::new(
            Motor::translation(1.0, 0.0, 0.0).unwrap(),
            DomainRole::Geometry,
            DomainRole::Geometry,
        )
        .unwrap();
        let op = GaFieldOperator::new(motor);
        let bad = GaValue::new(Pga3d::basis_blade(1).unwrap(), DomainRole::Sound).unwrap();
        let err = op.apply_value(&bad).unwrap_err();
        assert!(matches!(
            err,
            GaOperatorError::InvalidOperand(GaFieldError::OperatorRoleMismatch { .. })
        ));
    }

    #[test]
    fn binary_op_kind_parse_rejects_unknown() {
        assert!(matches!(
            GaBinaryOpKind::parse(""),
            Err(GaOperatorError::InvalidKind(_))
        ));
        assert!(matches!(
            GaBinaryOpKind::parse("geometric_product_extra"),
            Err(GaOperatorError::InvalidKind(_))
        ));
    }

    #[test]
    fn ga_operators_bench_smoke_json_and_field() {
        let motor = MotorOperator::new(
            Motor::translation(0.25, -0.5, 0.75).unwrap(),
            DomainRole::Geometry,
            DomainRole::Geometry,
        )
        .unwrap();
        let op = GaFieldOperator::new(motor);
        let field = GaField::from_fn(
            [4, 3, 2],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            DomainRole::Geometry,
            |[x, y, z]| Ok(point(x as f32, y as f32, z as f32)),
        )
        .unwrap();
        let mut fold: u64 = 0;
        for _ in 0..32 {
            let out = op.apply_field(&field).unwrap();
            let p = out.get(1, 1, 0).unwrap();
            fold = fold.wrapping_add(u64::from(p.coefficients()[0].to_bits()));
            let json = op.to_json_value().unwrap();
            let restored = GaFieldOperator::from_json_value(&json).unwrap();
            let out2 = restored.apply_field(&field).unwrap();
            assert!(out2.get(1, 1, 0).unwrap().approx_eq(&p, 1.0e-5));
        }
        let _ = fold;
    }
}
