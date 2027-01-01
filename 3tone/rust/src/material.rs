//! Typed named material parameters and texture slots with strict JSON persistence.
//!
//! A [`MaterialDesc`] is a typed, frontend-facing description of material inputs that can be
//! validated against the reflection produced by [`crate::shader::ShaderProgram::reflect`].
//! It does not own GPU resources and performs no GL binding; GPU binding is a separate
//! renderer concern.
//!
//! # Semantics
//!
//! * `parameters` maps a GLSL uniform name (for example `u_albedo`) to a [`MaterialValue`]
//!   whose kind must match the reflected [`ShaderUniformKind`].
//! * `textures` maps a sampler uniform name (for example `u_texture`) to a logical texture or
//!   asset slot name (for example `checker`). The key is always the shader sampler uniform;
//!   the value is the logical texture reference, never a GPU handle.
//!
//! # Limits and validation
//!
//! * Material names are non-empty, at most [`MAX_NAME_LEN`] bytes, and restricted to ASCII
//!   letters, digits, `_`, `.`, and `-`.
//! * Parameter and sampler keys are strict GLSL identifiers (`[A-Za-z_][A-Za-z0-9_]*`) of at
//!   most [`MAX_NAME_LEN`] bytes.
//! * Texture slot values are non-empty, at most [`MAX_NAME_LEN`] bytes, and restricted to
//!   ASCII letters, digits, `_`, `.`, and `-`.
//! * At most [`MAX_PARAMETERS`] parameters and [`MAX_TEXTURES`] textures may be stored.
//! * JSON payloads larger than [`MAX_JSON_BYTES`] are rejected before parsing.
//! * All floating-point components must be finite; `NaN` and infinities are rejected with
//!   [`MaterialError::NonFinite`].
//! * Mutations validate all inputs before changing maps, so a rejected mutation leaves the
//!   material unchanged.
//!
//! # Validation against shader reflection
//!
//! [`MaterialDesc::validate_against`] requires every parameter and texture key to exist in the
//! reflection, rejects uniforms whose reflected type is [`ShaderUniformKind::Other`] with
//! [`MaterialError::UnsupportedUniformType`], compares parameter kinds with the reflected kind
//! (`TypeMismatch { expected, actual }`), and requires every texture key to be a `Sampler2D`
//! uniform. A sampler uniform in `parameters` or a non-sampler uniform in `textures` is a
//! [`MaterialError::TypeMismatch`].
//!
//! # JSON schema 1
//!
//! Serialization uses the crate's strict [`crate::json`] module. Every document has exactly
//! four fields:
//!
//! ```json
//! {
//!   "schema": 1,
//!   "name": "wood",
//!   "parameters": {
//!     "u_albedo": { "type": "vec4", "value": [1.0, 0.5, 0.25, 1.0] },
//!     "u_use_texture": { "type": "int", "value": 1 }
//!   },
//!   "textures": { "u_texture": "checker" }
//! }
//! ```
//!
//! Parameter entries are objects with exactly `type` and `value`. Supported type names are
//! `float`, `vec2`, `vec3`, `vec4`, `int`, `bool`, `mat3`, and `mat4`; vector and matrix
//! values are JSON arrays of the exact component count in row-major order. Unknown fields,
//! duplicate keys, wrong types, wrong array lengths, invalid identifiers or slots, non-finite
//! numbers, and exceeded limits are rejected without constructing a partial material.
//!
//! # Installation plan
//!
//! [`resolve_material_bindings`] turns a validated [`MaterialDesc`] into a deterministic
//! plan for GL backends: one [`MaterialUniformBinding`] per parameter (in uniform-name
//! order) and one [`MaterialTextureBinding`] per texture slot (in sampler order). The
//! plan is derived from the same typed reflection validation as [`MaterialDesc::validate_against`].

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::json::{self, JsonError, Value as JsonValue};
use crate::shader::{ShaderReflection, ShaderUniformKind};

/// Version of the material JSON schema written by [`MaterialDesc::to_json`].
pub const MATERIAL_SCHEMA: u64 = 1;

/// Maximum UTF-8 byte length of material names, uniform identifiers, and texture slots.
pub const MAX_NAME_LEN: usize = 256;

/// Maximum number of named parameters stored in one material.
pub const MAX_PARAMETERS: usize = 256;

/// Maximum number of sampler-to-texture bindings stored in one material.
pub const MAX_TEXTURES: usize = 64;

/// Maximum accepted JSON payload size for [`MaterialDesc::from_json_str`].
pub const MAX_JSON_BYTES: usize = 1024 * 1024;

/// Typed errors produced by material construction, validation, and JSON persistence.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum MaterialError {
    /// A floating-point component is `NaN` or infinite.
    NonFinite,
    /// A material name is empty or contains characters outside `[A-Za-z0-9_.-]`.
    InvalidName(String),
    /// A parameter or sampler key is not a strict GLSL identifier.
    InvalidIdentifier(String),
    /// A texture slot value is empty or contains unsupported characters.
    InvalidTextureSlot(String),
    /// A name, identifier, or texture slot exceeds [`MAX_NAME_LEN`] bytes.
    NameTooLong {
        /// Offending value.
        name: String,
        /// Configured byte limit.
        limit: usize,
    },
    /// A mutation would exceed [`MAX_PARAMETERS`].
    TooManyParameters {
        /// Requested or observed parameter count.
        count: usize,
        /// Configured parameter limit.
        limit: usize,
    },
    /// A mutation would exceed [`MAX_TEXTURES`].
    TooManyTextures {
        /// Requested or observed texture count.
        count: usize,
        /// Configured texture limit.
        limit: usize,
    },
    /// No uniform with this name exists in the shader reflection.
    UnknownUniform(String),
    /// The material value kind does not match the reflected uniform kind.
    TypeMismatch {
        /// Uniform name.
        name: String,
        /// Kind required by the reflected shader uniform.
        expected: ShaderUniformKind,
        /// Kind supplied by the material (or `Sampler2D` for texture entries).
        actual: ShaderUniformKind,
    },
    /// The reflected uniform has a GLSL type the material layer does not model.
    UnsupportedUniformType {
        /// Uniform name.
        name: String,
        /// Reflected unsupported kind (normally [`ShaderUniformKind::Other`]).
        kind: ShaderUniformKind,
    },
    /// The JSON document violates the material schema-1 structure or value constraints.
    InvalidJson(String),
    /// The JSON schema version is not [`MATERIAL_SCHEMA`].
    UnsupportedSchema(u64),
    /// A numeric JSON value is finite as `f64` but overflows its `f32`/`i32` target.
    NumericOverflow,
    /// The shared JSON parser or writer rejected the document.
    Json(JsonError),
}

impl fmt::Display for MaterialError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite => f.write_str("material value must be finite"),
            Self::InvalidName(name) => {
                write!(f, "invalid material name '{name}'")
            }
            Self::InvalidIdentifier(name) => {
                write!(f, "invalid GLSL identifier '{name}'")
            }
            Self::InvalidTextureSlot(slot) => {
                write!(f, "invalid texture slot '{slot}'")
            }
            Self::NameTooLong { name, limit } => {
                write!(f, "name '{name}' exceeds the {limit}-byte limit")
            }
            Self::TooManyParameters { count, limit } => {
                write!(
                    f,
                    "material parameter count {count} exceeds maximum {limit}"
                )
            }
            Self::TooManyTextures { count, limit } => {
                write!(f, "material texture count {count} exceeds maximum {limit}")
            }
            Self::UnknownUniform(name) => {
                write!(f, "unknown shader uniform '{name}'")
            }
            Self::TypeMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "uniform '{name}' expects type {expected} but material provides {actual}"
            ),
            Self::UnsupportedUniformType { name, kind } => {
                write!(f, "uniform '{name}' has unsupported reflected type {kind}")
            }
            Self::InvalidJson(message) => write!(f, "invalid material JSON: {message}"),
            Self::UnsupportedSchema(version) => {
                write!(f, "unsupported material JSON schema version {version}")
            }
            Self::NumericOverflow => f.write_str("material numeric value is out of range"),
            Self::Json(error) => write!(f, "material JSON error: {error}"),
        }
    }
}

impl std::error::Error for MaterialError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Json(error) => Some(error),
            _ => None,
        }
    }
}

impl From<JsonError> for MaterialError {
    fn from(error: JsonError) -> Self {
        Self::Json(error)
    }
}

/// A typed material parameter value.
///
/// Tuple variants are public for convenient construction and pattern matching, so every
/// consumer that accepts a value (`MaterialDesc::set_value`, JSON serialization) re-validates
/// finiteness rather than trusting the variant's contents.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MaterialValue {
    /// Scalar `float` uniform.
    Float(f32),
    /// `vec2` uniform.
    Vec2([f32; 2]),
    /// `vec3` uniform.
    Vec3([f32; 3]),
    /// `vec4` uniform.
    Vec4([f32; 4]),
    /// `int` uniform.
    Int(i32),
    /// `bool` uniform.
    Bool(bool),
    /// `mat3` uniform in row-major order.
    Mat3([f32; 9]),
    /// `mat4` uniform in row-major order.
    Mat4([f32; 16]),
}

impl MaterialValue {
    /// Construct a finite `float` value.
    pub fn float(value: f32) -> Result<Self, MaterialError> {
        ensure_finite(value)?;
        Ok(Self::Float(value))
    }

    /// Construct a finite `vec2` value.
    pub fn vec2(value: [f32; 2]) -> Result<Self, MaterialError> {
        ensure_array_finite(&value)?;
        Ok(Self::Vec2(value))
    }

    /// Construct a finite `vec3` value.
    pub fn vec3(value: [f32; 3]) -> Result<Self, MaterialError> {
        ensure_array_finite(&value)?;
        Ok(Self::Vec3(value))
    }

    /// Construct a finite `vec4` value.
    pub fn vec4(value: [f32; 4]) -> Result<Self, MaterialError> {
        ensure_array_finite(&value)?;
        Ok(Self::Vec4(value))
    }

    /// Construct an `int` value.
    #[must_use]
    pub const fn int(value: i32) -> Self {
        Self::Int(value)
    }

    /// Construct a `bool` value.
    #[must_use]
    pub const fn boolean(value: bool) -> Self {
        Self::Bool(value)
    }

    /// Construct a finite `mat3` value in row-major order.
    pub fn mat3(value: [f32; 9]) -> Result<Self, MaterialError> {
        ensure_array_finite(&value)?;
        Ok(Self::Mat3(value))
    }

    /// Construct a finite `mat4` value in row-major order.
    pub fn mat4(value: [f32; 16]) -> Result<Self, MaterialError> {
        ensure_array_finite(&value)?;
        Ok(Self::Mat4(value))
    }

    /// Validate that all floating-point components are finite.
    pub fn validate(&self) -> Result<(), MaterialError> {
        match self {
            Self::Float(value) => ensure_finite(*value),
            Self::Vec2(value) => ensure_array_finite(value),
            Self::Vec3(value) => ensure_array_finite(value),
            Self::Vec4(value) => ensure_array_finite(value),
            Self::Int(_) | Self::Bool(_) => Ok(()),
            Self::Mat3(value) => ensure_array_finite(value),
            Self::Mat4(value) => ensure_array_finite(value),
        }
    }

    /// Reflected shader uniform kind corresponding to this value.
    #[must_use]
    pub fn kind(&self) -> ShaderUniformKind {
        match self {
            Self::Float(_) => ShaderUniformKind::Float,
            Self::Vec2(_) => ShaderUniformKind::Vec2,
            Self::Vec3(_) => ShaderUniformKind::Vec3,
            Self::Vec4(_) => ShaderUniformKind::Vec4,
            Self::Int(_) => ShaderUniformKind::Int,
            Self::Bool(_) => ShaderUniformKind::Bool,
            Self::Mat3(_) => ShaderUniformKind::Mat3,
            Self::Mat4(_) => ShaderUniformKind::Mat4,
        }
    }

    fn json_type_name(&self) -> &'static str {
        self.kind().glsl_name()
    }
}

fn ensure_finite(value: f32) -> Result<(), MaterialError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(MaterialError::NonFinite)
    }
}

fn ensure_array_finite(values: &[f32]) -> Result<(), MaterialError> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(MaterialError::NonFinite)
    }
}

/// Named typed material description validated against shader reflection.
///
/// Maps use [`BTreeMap`], so parameters, textures, and serialized JSON always have a
/// deterministic lexicographic order.
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialDesc {
    name: String,
    parameters: BTreeMap<String, MaterialValue>,
    textures: BTreeMap<String, String>,
}

impl MaterialDesc {
    /// Create an empty material with a validated name.
    pub fn new(name: impl Into<String>) -> Result<Self, MaterialError> {
        let name = name.into();
        validate_material_name(&name)?;
        Ok(Self {
            name,
            parameters: BTreeMap::new(),
            textures: BTreeMap::new(),
        })
    }

    /// Material name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// All parameters in deterministic name order.
    #[must_use]
    pub fn parameters(&self) -> &BTreeMap<String, MaterialValue> {
        &self.parameters
    }

    /// Look up a parameter value by uniform name.
    #[must_use]
    pub fn value(&self, name: &str) -> Option<&MaterialValue> {
        self.parameters.get(name)
    }

    /// All sampler-uniform to texture-slot bindings in deterministic name order.
    #[must_use]
    pub fn textures(&self) -> &BTreeMap<String, String> {
        &self.textures
    }

    /// Look up the texture slot bound to a sampler uniform name.
    #[must_use]
    pub fn texture(&self, sampler: &str) -> Option<&str> {
        self.textures.get(sampler).map(String::as_str)
    }

    /// Insert or replace a parameter after validating the identifier, value, and limits.
    ///
    /// On error the material is unchanged.
    pub fn set_value(
        &mut self,
        name: impl Into<String>,
        value: MaterialValue,
    ) -> Result<(), MaterialError> {
        let name = name.into();
        validate_identifier(&name)?;
        value.validate()?;
        if !self.parameters.contains_key(&name) && self.parameters.len() >= MAX_PARAMETERS {
            return Err(MaterialError::TooManyParameters {
                count: self.parameters.len() + 1,
                limit: MAX_PARAMETERS,
            });
        }
        self.parameters.insert(name, value);
        Ok(())
    }

    /// Remove a parameter, returning its previous value when present.
    pub fn remove_value(&mut self, name: &str) -> Option<MaterialValue> {
        self.parameters.remove(name)
    }

    /// Bind a sampler uniform name to a logical texture slot after validating all inputs.
    ///
    /// On error the material is unchanged.
    pub fn set_texture(
        &mut self,
        sampler: impl Into<String>,
        texture_slot: impl Into<String>,
    ) -> Result<(), MaterialError> {
        let sampler = sampler.into();
        let texture_slot = texture_slot.into();
        validate_identifier(&sampler)?;
        validate_texture_slot(&texture_slot)?;
        if !self.textures.contains_key(&sampler) && self.textures.len() >= MAX_TEXTURES {
            return Err(MaterialError::TooManyTextures {
                count: self.textures.len() + 1,
                limit: MAX_TEXTURES,
            });
        }
        self.textures.insert(sampler, texture_slot);
        Ok(())
    }

    /// Remove a texture binding, returning its previous slot when present.
    pub fn remove_texture(&mut self, sampler: &str) -> Option<String> {
        self.textures.remove(sampler)
    }

    /// Validate name, identifier, finite-value, and limit invariants in deterministic order.
    pub fn validate(&self) -> Result<(), MaterialError> {
        validate_material_name(&self.name)?;
        if self.parameters.len() > MAX_PARAMETERS {
            return Err(MaterialError::TooManyParameters {
                count: self.parameters.len(),
                limit: MAX_PARAMETERS,
            });
        }
        for (name, value) in &self.parameters {
            validate_identifier(name)?;
            value.validate()?;
        }
        if self.textures.len() > MAX_TEXTURES {
            return Err(MaterialError::TooManyTextures {
                count: self.textures.len(),
                limit: MAX_TEXTURES,
            });
        }
        for (sampler, slot) in &self.textures {
            validate_identifier(sampler)?;
            validate_texture_slot(slot)?;
        }
        Ok(())
    }

    /// Validate this material against typed shader reflection.
    ///
    /// Parameters must target reflected uniforms with an equal [`ShaderUniformKind`]; textures
    /// must target reflected `Sampler2D` uniforms. Reflected [`ShaderUniformKind::Other`]
    /// uniforms are rejected as unsupported. Parameters are checked before textures, each in
    /// lexicographic name order, so the first reported error is deterministic.
    pub fn validate_against(&self, reflection: &ShaderReflection) -> Result<(), MaterialError> {
        self.validate()?;
        for (name, value) in &self.parameters {
            let expected = reflection
                .uniform_kind(name)
                .ok_or_else(|| MaterialError::UnknownUniform(name.clone()))?;
            if expected == ShaderUniformKind::Other {
                return Err(MaterialError::UnsupportedUniformType {
                    name: name.clone(),
                    kind: expected,
                });
            }
            let actual = value.kind();
            if actual != expected {
                return Err(MaterialError::TypeMismatch {
                    name: name.clone(),
                    expected,
                    actual,
                });
            }
        }
        for sampler in self.textures.keys() {
            let expected = reflection
                .uniform_kind(sampler)
                .ok_or_else(|| MaterialError::UnknownUniform(sampler.clone()))?;
            if expected == ShaderUniformKind::Other {
                return Err(MaterialError::UnsupportedUniformType {
                    name: sampler.clone(),
                    kind: expected,
                });
            }
            if expected != ShaderUniformKind::Sampler2D {
                return Err(MaterialError::TypeMismatch {
                    name: sampler.clone(),
                    expected,
                    actual: ShaderUniformKind::Sampler2D,
                });
            }
        }
        Ok(())
    }

    /// Serialize to a strict schema-1 [`JsonValue`] object.
    ///
    /// Invalid in-memory state (for example a manually constructed non-finite value) is
    /// rejected before any JSON is produced.
    pub fn to_json(&self) -> Result<JsonValue, MaterialError> {
        self.validate()?;
        let mut document = JsonValue::object();
        document.insert("schema", JsonValue::number(MATERIAL_SCHEMA as f64)?)?;
        document.insert("name", JsonValue::string(&self.name))?;
        let mut parameters = Vec::with_capacity(self.parameters.len());
        for (name, value) in &self.parameters {
            let mut entry = JsonValue::object();
            entry.insert("type", JsonValue::string(value.json_type_name()))?;
            entry.insert("value", value_to_json(value)?)?;
            parameters.push((name.clone(), entry));
        }
        document.insert("parameters", JsonValue::Object(parameters))?;
        let mut textures = Vec::with_capacity(self.textures.len());
        for (sampler, slot) in &self.textures {
            textures.push((sampler.clone(), JsonValue::string(slot)));
        }
        document.insert("textures", JsonValue::Object(textures))?;
        Ok(document)
    }

    /// Parse a strict schema-1 [`JsonValue`] into a new material.
    ///
    /// All fields are required, unknown or duplicate keys are rejected, and no partial
    /// material is returned on error.
    pub fn from_json(value: &JsonValue) -> Result<Self, MaterialError> {
        check_object_keys(
            value,
            &["schema", "name", "parameters", "textures"],
            "material",
        )?;
        let schema_value = required_field(value, "schema", "material")?;
        let schema = parse_schema(schema_value)?;
        if schema != MATERIAL_SCHEMA {
            return Err(MaterialError::UnsupportedSchema(schema));
        }
        let name_value = required_field(value, "name", "material")?;
        let name = name_value
            .as_str()
            .ok_or_else(|| invalid_json("'name' in material must be a string"))?;
        let mut material = Self::new(name)?;

        let parameters_value = required_field(value, "parameters", "material")?;
        let parameter_entries = parameters_value
            .as_object()
            .ok_or_else(|| invalid_json("'parameters' in material must be an object"))?;
        let mut seen_parameters = BTreeSet::new();
        for (name, entry) in parameter_entries {
            if !seen_parameters.insert(name.as_str()) {
                return Err(invalid_json(format!("duplicate parameter '{name}'")));
            }
            validate_identifier(name)?;
            let parsed = value_from_json(entry, name)?;
            material.set_value(name.clone(), parsed)?;
        }

        let textures_value = required_field(value, "textures", "material")?;
        let texture_entries = textures_value
            .as_object()
            .ok_or_else(|| invalid_json("'textures' in material must be an object"))?;
        let mut seen_textures = BTreeSet::new();
        for (sampler, slot_value) in texture_entries {
            if !seen_textures.insert(sampler.as_str()) {
                return Err(invalid_json(format!(
                    "duplicate texture sampler '{sampler}'"
                )));
            }
            validate_identifier(sampler)?;
            let slot = slot_value.as_str().ok_or_else(|| {
                invalid_json(format!("texture slot for '{sampler}' must be a string"))
            })?;
            material.set_texture(sampler.clone(), slot)?;
        }

        material.validate()?;
        Ok(material)
    }

    /// Serialize to a deterministic pretty-printed schema-1 JSON string.
    pub fn to_json_str(&self) -> Result<String, MaterialError> {
        let value = self.to_json()?;
        json::to_string_pretty(&value).map_err(MaterialError::from)
    }

    /// Parse a strict schema-1 JSON string into a new material.
    pub fn from_json_str(text: &str) -> Result<Self, MaterialError> {
        if text.len() > MAX_JSON_BYTES {
            return Err(MaterialError::InvalidJson(format!(
                "material JSON payload exceeds {MAX_JSON_BYTES} bytes"
            )));
        }
        let value = json::parse(text).map_err(MaterialError::from)?;
        Self::from_json(&value)
    }
}

/// A resolved uniform binding for a [`MaterialDesc`] against a [`ShaderReflection`].
///
/// A binding is the GL-installation contract: a backend installs `value` on the
/// uniform `name`, whose reflected kind is `kind` (equal to `value.kind()` after
/// validation).
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialUniformBinding {
    /// Reflected uniform name.
    pub name: String,
    /// Reflected GLSL uniform kind for `name`.
    pub kind: ShaderUniformKind,
    /// The parameter value to install on the uniform.
    pub value: MaterialValue,
}

/// A resolved texture binding: a sampler uniform name and the logical texture slot.
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialTextureBinding {
    /// Sampler uniform name (must be a `Sampler2D` uniform in the reflection).
    pub sampler: String,
    /// Logical texture slot stored in the material's `textures` map.
    pub slot: String,
}

/// Deterministic installation plan for a [`MaterialDesc`] on a shader program.
///
/// Uniform bindings are ordered by uniform name (the parameters map is sorted);
/// texture bindings are ordered by sampler name (the textures map is sorted).
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialBindings {
    /// Parameter bindings in lexicographic uniform-name order.
    pub uniforms: Vec<MaterialUniformBinding>,
    /// Texture bindings in lexicographic sampler order.
    pub textures: Vec<MaterialTextureBinding>,
}

/// Resolve `material` against `reflection` into the ordered installation plan.
///
/// This reuses [`MaterialDesc::validate_against`], so the plan only contains
/// uniforms/textures that match the reflected kinds: every parameter has
/// `kind == value.kind()`, and every texture binding targets a reflected
/// `Sampler2D` uniform.
pub fn resolve_material_bindings(
    reflection: &ShaderReflection,
    material: &MaterialDesc,
) -> Result<MaterialBindings, MaterialError> {
    material.validate_against(reflection)?;
    let uniforms = material
        .parameters()
        .iter()
        .map(|(name, value)| MaterialUniformBinding {
            name: name.clone(),
            kind: value.kind(),
            value: *value,
        })
        .collect();
    let textures = material
        .textures()
        .iter()
        .map(|(sampler, slot)| MaterialTextureBinding {
            sampler: sampler.clone(),
            slot: slot.clone(),
        })
        .collect();
    Ok(MaterialBindings { uniforms, textures })
}

fn invalid_json(message: impl Into<String>) -> MaterialError {
    MaterialError::InvalidJson(message.into())
}

fn validate_material_name(name: &str) -> Result<(), MaterialError> {
    if name.len() > MAX_NAME_LEN {
        return Err(MaterialError::NameTooLong {
            name: name.to_owned(),
            limit: MAX_NAME_LEN,
        });
    }
    let valid = !name.is_empty()
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-'));
    if valid {
        Ok(())
    } else {
        Err(MaterialError::InvalidName(name.to_owned()))
    }
}

fn validate_identifier(name: &str) -> Result<(), MaterialError> {
    if name.len() > MAX_NAME_LEN {
        return Err(MaterialError::NameTooLong {
            name: name.to_owned(),
            limit: MAX_NAME_LEN,
        });
    }
    let bytes = name.as_bytes();
    let valid = bytes
        .first()
        .is_some_and(|byte| byte.is_ascii_alphabetic() || *byte == b'_')
        && bytes
            .iter()
            .skip(1)
            .all(|byte| byte.is_ascii_alphanumeric() || *byte == b'_');
    if valid {
        Ok(())
    } else {
        Err(MaterialError::InvalidIdentifier(name.to_owned()))
    }
}

fn validate_texture_slot(slot: &str) -> Result<(), MaterialError> {
    if slot.len() > MAX_NAME_LEN {
        return Err(MaterialError::NameTooLong {
            name: slot.to_owned(),
            limit: MAX_NAME_LEN,
        });
    }
    let valid = !slot.is_empty()
        && slot
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-'));
    if valid {
        Ok(())
    } else {
        Err(MaterialError::InvalidTextureSlot(slot.to_owned()))
    }
}

fn check_object_keys(
    value: &JsonValue,
    allowed: &[&str],
    context: &str,
) -> Result<(), MaterialError> {
    let entries = value
        .as_object()
        .ok_or_else(|| invalid_json(format!("{context} must be an object")))?;
    let mut seen = BTreeSet::new();
    for (key, _) in entries {
        if !seen.insert(key.as_str()) {
            return Err(invalid_json(format!(
                "duplicate field '{key}' in {context}"
            )));
        }
        if !allowed.contains(&key.as_str()) {
            return Err(invalid_json(format!("unknown field '{key}' in {context}")));
        }
    }
    Ok(())
}

fn required_field<'a>(
    value: &'a JsonValue,
    key: &str,
    context: &str,
) -> Result<&'a JsonValue, MaterialError> {
    value
        .get(key)
        .ok_or_else(|| invalid_json(format!("missing field '{key}' in {context}")))
}

fn parse_schema(value: &JsonValue) -> Result<u64, MaterialError> {
    let JsonValue::Number(number) = value else {
        return Err(invalid_json("'schema' in material must be a number"));
    };
    if !number.is_finite() {
        return Err(MaterialError::NonFinite);
    }
    if *number < 0.0 || number.fract() != 0.0 || *number > u64::MAX as f64 {
        return Err(invalid_json(
            "'schema' in material must be a non-negative integer",
        ));
    }
    Ok(*number as u64)
}

fn value_to_json(value: &MaterialValue) -> Result<JsonValue, MaterialError> {
    Ok(match value {
        MaterialValue::Float(component) => JsonValue::number(f64::from(*component))?,
        MaterialValue::Vec2(components) => f32_array_to_json(components)?,
        MaterialValue::Vec3(components) => f32_array_to_json(components)?,
        MaterialValue::Vec4(components) => f32_array_to_json(components)?,
        MaterialValue::Int(component) => JsonValue::number(f64::from(*component))?,
        MaterialValue::Bool(component) => JsonValue::Bool(*component),
        MaterialValue::Mat3(components) => f32_array_to_json(components)?,
        MaterialValue::Mat4(components) => f32_array_to_json(components)?,
    })
}

fn f32_array_to_json(components: &[f32]) -> Result<JsonValue, MaterialError> {
    let values = components
        .iter()
        .map(|component| JsonValue::number(f64::from(*component)))
        .collect::<Result<Vec<_>, JsonError>>()?;
    Ok(JsonValue::Array(values))
}

fn value_from_json(entry: &JsonValue, name: &str) -> Result<MaterialValue, MaterialError> {
    check_object_keys(entry, &["type", "value"], "material parameter")?;
    let type_value = required_field(entry, "type", "material parameter")?;
    let type_name = type_value
        .as_str()
        .ok_or_else(|| invalid_json(format!("'type' for parameter '{name}' must be a string")))?;
    let raw = required_field(entry, "value", "material parameter")?;
    match type_name {
        "float" => MaterialValue::float(parse_f32(raw, name)?),
        "vec2" => MaterialValue::vec2(parse_f32_array::<2>(raw, name)?),
        "vec3" => MaterialValue::vec3(parse_f32_array::<3>(raw, name)?),
        "vec4" => MaterialValue::vec4(parse_f32_array::<4>(raw, name)?),
        "int" => Ok(MaterialValue::int(parse_i32(raw, name)?)),
        "bool" => match raw {
            JsonValue::Bool(flag) => Ok(MaterialValue::boolean(*flag)),
            _ => Err(invalid_json(format!(
                "parameter '{name}' value must be a boolean"
            ))),
        },
        "mat3" => MaterialValue::mat3(parse_f32_array::<9>(raw, name)?),
        "mat4" => MaterialValue::mat4(parse_f32_array::<16>(raw, name)?),
        other => Err(invalid_json(format!(
            "unknown type '{other}' for parameter '{name}'"
        ))),
    }
}

fn parse_f32(value: &JsonValue, name: &str) -> Result<f32, MaterialError> {
    let JsonValue::Number(number) = value else {
        return Err(invalid_json(format!(
            "parameter '{name}' value must be a number"
        )));
    };
    if !number.is_finite() {
        return Err(MaterialError::NonFinite);
    }
    let converted = *number as f32;
    if !converted.is_finite() {
        return Err(MaterialError::NumericOverflow);
    }
    Ok(converted)
}

fn parse_f32_array<const N: usize>(
    value: &JsonValue,
    name: &str,
) -> Result<[f32; N], MaterialError> {
    let array = value
        .as_array()
        .ok_or_else(|| invalid_json(format!("parameter '{name}' value must be an array")))?;
    if array.len() != N {
        return Err(invalid_json(format!(
            "parameter '{name}' value must contain {N} numbers, found {}",
            array.len()
        )));
    }
    let mut result = [0.0_f32; N];
    for (index, item) in array.iter().enumerate() {
        let Some(slot) = result.get_mut(index) else {
            return Err(invalid_json(format!(
                "parameter '{name}' array length mismatch"
            )));
        };
        *slot = parse_f32(item, name)?;
    }
    Ok(result)
}

fn parse_i32(value: &JsonValue, name: &str) -> Result<i32, MaterialError> {
    let JsonValue::Number(number) = value else {
        return Err(invalid_json(format!(
            "parameter '{name}' value must be an integer"
        )));
    };
    if !number.is_finite() {
        return Err(MaterialError::NonFinite);
    }
    if number.fract() != 0.0 {
        return Err(invalid_json(format!(
            "parameter '{name}' value must be an integer"
        )));
    }
    if *number < f64::from(i32::MIN) || *number > f64::from(i32::MAX) {
        return Err(MaterialError::NumericOverflow);
    }
    Ok(*number as i32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shader::{standard_material_shader, standard_material_shader_lit, ShaderProgram};

    fn lit_textured_reflection() -> ShaderReflection {
        standard_material_shader_lit(true).reflect().unwrap()
    }

    fn full_material() -> MaterialDesc {
        let mut material = MaterialDesc::new("wood.v1-a").unwrap();
        material
            .set_value("u_a_float", MaterialValue::float(0.25).unwrap())
            .unwrap();
        material
            .set_value("u_b_vec2", MaterialValue::vec2([1.0, -2.5]).unwrap())
            .unwrap();
        material
            .set_value("u_c_vec3", MaterialValue::vec3([0.0, 0.5, 1.0]).unwrap())
            .unwrap();
        material
            .set_value(
                "u_d_vec4",
                MaterialValue::vec4([0.1, 0.2, 0.3, 0.4]).unwrap(),
            )
            .unwrap();
        material
            .set_value("u_e_int", MaterialValue::int(-7))
            .unwrap();
        material
            .set_value("u_f_bool", MaterialValue::boolean(true))
            .unwrap();
        let mat3: [f32; 9] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        material
            .set_value("u_g_mat3", MaterialValue::mat3(mat3).unwrap())
            .unwrap();
        let mut mat4 = [0.0_f32; 16];
        for (index, slot) in mat4.iter_mut().enumerate() {
            *slot = index as f32 + 0.5;
        }
        material
            .set_value("u_h_mat4", MaterialValue::mat4(mat4).unwrap())
            .unwrap();
        material.set_texture("u_texture", "checker").unwrap();
        material.set_texture("u_alt_texture", "tex.v1-a").unwrap();
        material
    }

    #[test]
    fn values_validate_finiteness_and_report_kinds() {
        assert_eq!(
            MaterialValue::float(1.5).unwrap().kind(),
            ShaderUniformKind::Float
        );
        assert_eq!(
            MaterialValue::vec2([1.0, 2.0]).unwrap().kind(),
            ShaderUniformKind::Vec2
        );
        assert_eq!(
            MaterialValue::vec3([1.0, 2.0, 3.0]).unwrap().kind(),
            ShaderUniformKind::Vec3
        );
        assert_eq!(
            MaterialValue::vec4([1.0, 2.0, 3.0, 4.0]).unwrap().kind(),
            ShaderUniformKind::Vec4
        );
        assert_eq!(MaterialValue::int(-3).kind(), ShaderUniformKind::Int);
        assert_eq!(
            MaterialValue::boolean(false).kind(),
            ShaderUniformKind::Bool
        );
        assert_eq!(
            MaterialValue::mat3([0.0; 9]).unwrap().kind(),
            ShaderUniformKind::Mat3
        );
        assert_eq!(
            MaterialValue::mat4([0.0; 16]).unwrap().kind(),
            ShaderUniformKind::Mat4
        );

        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(MaterialValue::float(bad), Err(MaterialError::NonFinite));
            assert_eq!(
                MaterialValue::vec2([1.0, bad]),
                Err(MaterialError::NonFinite)
            );
            assert_eq!(
                MaterialValue::vec3([bad, 1.0, 2.0]),
                Err(MaterialError::NonFinite)
            );
            assert_eq!(
                MaterialValue::vec4([1.0, 2.0, 3.0, bad]),
                Err(MaterialError::NonFinite)
            );
            let mut mat3 = [0.0_f32; 9];
            mat3[4] = bad;
            assert_eq!(MaterialValue::mat3(mat3), Err(MaterialError::NonFinite));
            let mut mat4 = [0.0_f32; 16];
            mat4[15] = bad;
            assert_eq!(MaterialValue::mat4(mat4), Err(MaterialError::NonFinite));
        }

        assert_eq!(
            MaterialValue::Vec4([f32::NAN, 0.0, 0.0, 0.0]).validate(),
            Err(MaterialError::NonFinite)
        );
        assert_eq!(MaterialValue::Int(1).validate(), Ok(()));
        assert_eq!(MaterialValue::Bool(true).validate(), Ok(()));
    }

    #[test]
    fn desc_validates_names_identifiers_and_texture_slots() {
        assert!(MaterialDesc::new("").is_err());
        assert_eq!(
            MaterialDesc::new("bad name").unwrap_err(),
            MaterialError::InvalidName("bad name".to_owned())
        );
        assert_eq!(
            MaterialDesc::new("bad/name").unwrap_err(),
            MaterialError::InvalidName("bad/name".to_owned())
        );
        assert_eq!(
            MaterialDesc::new("имя").unwrap_err(),
            MaterialError::InvalidName("имя".to_owned())
        );
        let long = "m".repeat(MAX_NAME_LEN + 1);
        assert_eq!(
            MaterialDesc::new(long.clone()).unwrap_err(),
            MaterialError::NameTooLong {
                name: long,
                limit: MAX_NAME_LEN
            }
        );
        let max_name = "m".repeat(MAX_NAME_LEN);
        assert_eq!(
            MaterialDesc::new(max_name).unwrap().name().len(),
            MAX_NAME_LEN
        );

        let mut material = MaterialDesc::new("mat").unwrap();
        for bad in ["", "1abc", "u-text", "u text", "ü"] {
            assert_eq!(
                material.set_value(bad, MaterialValue::int(1)).unwrap_err(),
                MaterialError::InvalidIdentifier(bad.to_owned()),
                "value id {bad:?}"
            );
            assert_eq!(
                material.set_texture(bad, "checker").unwrap_err(),
                MaterialError::InvalidIdentifier(bad.to_owned()),
                "sampler id {bad:?}"
            );
        }
        let long_ident = format!("u_{}", "x".repeat(MAX_NAME_LEN));
        assert_eq!(
            material
                .set_value(long_ident.clone(), MaterialValue::int(1))
                .unwrap_err(),
            MaterialError::NameTooLong {
                name: long_ident,
                limit: MAX_NAME_LEN
            }
        );
        assert_eq!(
            material.set_texture("u_texture", "").unwrap_err(),
            MaterialError::InvalidTextureSlot(String::new())
        );
        assert_eq!(
            material.set_texture("u_texture", "bad slot").unwrap_err(),
            MaterialError::InvalidTextureSlot("bad slot".to_owned())
        );
        assert_eq!(
            material.set_texture("u_texture", "bad/slot").unwrap_err(),
            MaterialError::InvalidTextureSlot("bad/slot".to_owned())
        );
        let long_slot = "s".repeat(MAX_NAME_LEN + 1);
        assert_eq!(
            material
                .set_texture("u_texture", long_slot.clone())
                .unwrap_err(),
            MaterialError::NameTooLong {
                name: long_slot,
                limit: MAX_NAME_LEN
            }
        );
        assert!(material.parameters().is_empty());
        assert!(material.textures().is_empty());
    }

    #[test]
    fn set_remove_and_replace_are_atomic() {
        let mut material = MaterialDesc::new("atomic").unwrap();
        assert_eq!(material.value("u_scale"), None);
        material
            .set_value("u_scale", MaterialValue::float(1.0).unwrap())
            .unwrap();
        material
            .set_value("u_scale", MaterialValue::float(2.0).unwrap())
            .unwrap();
        assert_eq!(material.value("u_scale"), Some(&MaterialValue::Float(2.0)));
        // A rejected replacement must preserve the previous value.
        assert_eq!(
            material
                .set_value("u_scale", MaterialValue::Float(f32::NAN))
                .unwrap_err(),
            MaterialError::NonFinite
        );
        assert_eq!(material.value("u_scale"), Some(&MaterialValue::Float(2.0)));
        assert_eq!(
            material
                .set_value("bad-id", MaterialValue::int(1))
                .unwrap_err(),
            MaterialError::InvalidIdentifier("bad-id".to_owned())
        );
        assert_eq!(material.parameters().len(), 1);

        assert_eq!(
            material.remove_value("u_scale"),
            Some(MaterialValue::Float(2.0))
        );
        assert_eq!(material.remove_value("u_scale"), None);

        material.set_texture("u_texture", "checker").unwrap();
        material.set_texture("u_texture", "wood").unwrap();
        assert_eq!(material.texture("u_texture"), Some("wood"));
        assert_eq!(
            material.set_texture("u_texture", "bad slot").unwrap_err(),
            MaterialError::InvalidTextureSlot("bad slot".to_owned())
        );
        assert_eq!(material.texture("u_texture"), Some("wood"));
        assert_eq!(material.textures().len(), 1);
        assert_eq!(
            material.remove_texture("u_texture"),
            Some("wood".to_owned())
        );
        assert_eq!(material.remove_texture("u_texture"), None);
        assert_eq!(material.texture("u_texture"), None);
    }

    #[test]
    fn parameter_and_texture_limits_are_enforced_without_mutation() {
        let mut material = MaterialDesc::new("limits").unwrap();
        for index in 0..MAX_PARAMETERS {
            material
                .set_value(format!("u_p{index}"), MaterialValue::int(index as i32))
                .unwrap();
        }
        assert_eq!(material.parameters().len(), MAX_PARAMETERS);
        // Replacing an existing parameter is allowed at the limit.
        material.set_value("u_p0", MaterialValue::int(99)).unwrap();
        let err = material
            .set_value("u_extra", MaterialValue::int(0))
            .unwrap_err();
        assert_eq!(
            err,
            MaterialError::TooManyParameters {
                count: MAX_PARAMETERS + 1,
                limit: MAX_PARAMETERS
            }
        );
        assert_eq!(material.parameters().len(), MAX_PARAMETERS);
        assert_eq!(material.value("u_extra"), None);

        for index in 0..MAX_TEXTURES {
            material
                .set_texture(format!("u_t{index}"), format!("slot{index}"))
                .unwrap();
        }
        assert_eq!(material.textures().len(), MAX_TEXTURES);
        // Replacing an existing binding is allowed at the limit.
        material.set_texture("u_t0", "updated").unwrap();
        let err = material.set_texture("u_t_extra", "slot").unwrap_err();
        assert_eq!(
            err,
            MaterialError::TooManyTextures {
                count: MAX_TEXTURES + 1,
                limit: MAX_TEXTURES
            }
        );
        assert_eq!(material.textures().len(), MAX_TEXTURES);
        assert_eq!(material.texture("u_t_extra"), None);
        assert_eq!(material.texture("u_t0"), Some("updated"));
    }

    #[test]
    fn validate_against_lit_textured_shader_accepts_valid_material() {
        let reflection = lit_textured_reflection();
        let mut material = MaterialDesc::new("valid").unwrap();
        material
            .set_value(
                "u_albedo",
                MaterialValue::vec4([1.0, 0.5, 0.25, 1.0]).unwrap(),
            )
            .unwrap();
        material
            .set_value("u_use_texture", MaterialValue::int(1))
            .unwrap();
        material
            .set_value("u_model", MaterialValue::mat4([0.0; 16]).unwrap())
            .unwrap();
        material
            .set_value("u_light_dir", MaterialValue::vec3([0.0, 1.0, 0.0]).unwrap())
            .unwrap();
        material.set_texture("u_texture", "checker").unwrap();
        assert_eq!(material.validate_against(&reflection), Ok(()));

        let unlit = standard_material_shader(true).reflect().unwrap();
        assert_eq!(
            material.validate_against(&unlit),
            Err(MaterialError::UnknownUniform("u_light_dir".to_owned()))
        );
        let mut unlit_material = MaterialDesc::new("unlit").unwrap();
        unlit_material
            .set_value("u_albedo", MaterialValue::vec4([1.0; 4]).unwrap())
            .unwrap();
        unlit_material
            .set_value("u_use_texture", MaterialValue::int(1))
            .unwrap();
        unlit_material.set_texture("u_texture", "checker").unwrap();
        assert_eq!(unlit_material.validate_against(&unlit), Ok(()));

        let lit_untextured = standard_material_shader_lit(false).reflect().unwrap();
        assert_eq!(
            material.validate_against(&lit_untextured),
            Err(MaterialError::UnknownUniform("u_use_texture".to_owned()))
        );
        let mut textured_only = MaterialDesc::new("textured-only").unwrap();
        textured_only.set_texture("u_texture", "checker").unwrap();
        assert_eq!(
            textured_only.validate_against(&lit_untextured),
            Err(MaterialError::UnknownUniform("u_texture".to_owned()))
        );
    }

    #[test]
    fn validate_against_reports_unknown_type_and_sampler_errors() {
        let reflection = lit_textured_reflection();
        let mut material = MaterialDesc::new("errors").unwrap();
        material
            .set_value("u_missing", MaterialValue::int(0))
            .unwrap();
        assert_eq!(
            material.validate_against(&reflection),
            Err(MaterialError::UnknownUniform("u_missing".to_owned()))
        );

        let mut material = MaterialDesc::new("errors").unwrap();
        material
            .set_value("u_albedo", MaterialValue::float(1.0).unwrap())
            .unwrap();
        assert_eq!(
            material.validate_against(&reflection),
            Err(MaterialError::TypeMismatch {
                name: "u_albedo".to_owned(),
                expected: ShaderUniformKind::Vec4,
                actual: ShaderUniformKind::Float
            })
        );

        for wrong in [
            MaterialValue::mat3([0.0; 9]).unwrap(),
            MaterialValue::float(0.0).unwrap(),
        ] {
            let mut material = MaterialDesc::new("errors").unwrap();
            material.set_value("u_model", wrong).unwrap();
            assert_eq!(
                material.validate_against(&reflection),
                Err(MaterialError::TypeMismatch {
                    name: "u_model".to_owned(),
                    expected: ShaderUniformKind::Mat4,
                    actual: wrong.kind()
                })
            );
        }

        // A sampler in parameters is a type mismatch, not a silent binding.
        let mut material = MaterialDesc::new("errors").unwrap();
        material
            .set_value("u_texture", MaterialValue::vec4([0.0; 4]).unwrap())
            .unwrap();
        assert_eq!(
            material.validate_against(&reflection),
            Err(MaterialError::TypeMismatch {
                name: "u_texture".to_owned(),
                expected: ShaderUniformKind::Sampler2D,
                actual: ShaderUniformKind::Vec4
            })
        );

        // A non-sampler in textures is a type mismatch with `Sampler2D` as provided kind.
        let mut material = MaterialDesc::new("errors").unwrap();
        material.set_texture("u_albedo", "checker").unwrap();
        assert_eq!(
            material.validate_against(&reflection),
            Err(MaterialError::TypeMismatch {
                name: "u_albedo".to_owned(),
                expected: ShaderUniformKind::Vec4,
                actual: ShaderUniformKind::Sampler2D
            })
        );

        let mut material = MaterialDesc::new("errors").unwrap();
        material.set_texture("u_missing", "checker").unwrap();
        assert_eq!(
            material.validate_against(&reflection),
            Err(MaterialError::UnknownUniform("u_missing".to_owned()))
        );
    }

    #[test]
    fn validate_against_handles_other_types_and_deterministic_order() {
        let vertex = "\
#version 120
uniform ivec2 u_custom;
uniform float u_z;
uniform vec3 u_a;
uniform mat2 u_m2;
void main() {
    gl_Position = vec4(0.0);
}
";
        let fragment = "#version 120\nvoid main() { gl_FragColor = vec4(1.0); }";
        let program = ShaderProgram::new("custom", vertex, fragment);
        let reflection = program.reflect().unwrap();

        let mut material = MaterialDesc::new("other").unwrap();
        material
            .set_value("u_custom", MaterialValue::int(0))
            .unwrap();
        assert_eq!(
            material.validate_against(&reflection),
            Err(MaterialError::UnsupportedUniformType {
                name: "u_custom".to_owned(),
                kind: ShaderUniformKind::Other
            })
        );

        let mut material = MaterialDesc::new("other").unwrap();
        material.set_texture("u_custom", "checker").unwrap();
        assert_eq!(
            material.validate_against(&reflection),
            Err(MaterialError::UnsupportedUniformType {
                name: "u_custom".to_owned(),
                kind: ShaderUniformKind::Other
            })
        );

        // `MaterialValue` has no `Mat2`, so a `mat2` uniform cannot be satisfied.
        let mut material = MaterialDesc::new("mat2").unwrap();
        material
            .set_value("u_m2", MaterialValue::float(1.0).unwrap())
            .unwrap();
        assert_eq!(
            material.validate_against(&reflection),
            Err(MaterialError::TypeMismatch {
                name: "u_m2".to_owned(),
                expected: ShaderUniformKind::Mat2,
                actual: ShaderUniformKind::Float
            })
        );

        // Errors are reported in sorted parameter order: u_a before u_z.
        let mut material = MaterialDesc::new("order").unwrap();
        material.set_value("u_z", MaterialValue::int(1)).unwrap();
        material
            .set_value("u_a", MaterialValue::vec4([0.0; 4]).unwrap())
            .unwrap();
        assert_eq!(
            material.validate_against(&reflection),
            Err(MaterialError::TypeMismatch {
                name: "u_a".to_owned(),
                expected: ShaderUniformKind::Vec3,
                actual: ShaderUniformKind::Vec4
            })
        );
    }

    #[test]
    fn resolve_material_bindings_returns_ordered_plan() {
        let reflection = lit_textured_reflection();
        let mut material = MaterialDesc::new("plan").unwrap();
        material
            .set_value(
                "u_albedo",
                MaterialValue::vec4([1.0, 0.5, 0.25, 1.0]).unwrap(),
            )
            .unwrap();
        material
            .set_value("u_use_texture", MaterialValue::int(1))
            .unwrap();
        material
            .set_value("u_model", MaterialValue::mat4([0.0; 16]).unwrap())
            .unwrap();
        material
            .set_value("u_light_dir", MaterialValue::vec3([0.0, 1.0, 0.0]).unwrap())
            .unwrap();
        material.set_texture("u_texture", "checker").unwrap();

        let bindings = resolve_material_bindings(&reflection, &material).unwrap();
        assert_eq!(
            bindings
                .uniforms
                .iter()
                .map(|binding| binding.name.as_str())
                .collect::<Vec<_>>(),
            vec!["u_albedo", "u_light_dir", "u_model", "u_use_texture"]
        );
        assert_eq!(bindings.uniforms[0].kind, ShaderUniformKind::Vec4);
        assert_eq!(
            bindings.uniforms[0].value,
            MaterialValue::Vec4([1.0, 0.5, 0.25, 1.0])
        );
        assert_eq!(bindings.uniforms[3].value, MaterialValue::Int(1));
        assert_eq!(
            bindings.textures,
            vec![MaterialTextureBinding {
                sampler: "u_texture".to_owned(),
                slot: "checker".to_owned(),
            }]
        );
        // Empty materials resolve to an empty plan.
        let empty = MaterialDesc::new("empty-plan").unwrap();
        let empty_bindings = resolve_material_bindings(&reflection, &empty).unwrap();
        assert!(empty_bindings.uniforms.is_empty());
        assert!(empty_bindings.textures.is_empty());
    }

    #[test]
    fn resolve_material_bindings_rejects_invalid_materials() {
        let reflection = lit_textured_reflection();

        // Unknown uniform.
        let mut material = MaterialDesc::new("unknown").unwrap();
        material
            .set_value("u_missing", MaterialValue::int(0))
            .unwrap();
        assert_eq!(
            resolve_material_bindings(&reflection, &material),
            Err(MaterialError::UnknownUniform("u_missing".to_owned()))
        );

        // Type mismatch.
        let mut material = MaterialDesc::new("mismatch").unwrap();
        material
            .set_value("u_albedo", MaterialValue::float(1.0).unwrap())
            .unwrap();
        assert_eq!(
            resolve_material_bindings(&reflection, &material),
            Err(MaterialError::TypeMismatch {
                name: "u_albedo".to_owned(),
                expected: ShaderUniformKind::Vec4,
                actual: ShaderUniformKind::Float
            })
        );

        // A sampler uniform cannot be a parameter.
        let mut material = MaterialDesc::new("sampler-param").unwrap();
        material
            .set_value("u_texture", MaterialValue::vec4([0.0; 4]).unwrap())
            .unwrap();
        assert!(matches!(
            resolve_material_bindings(&reflection, &material),
            Err(MaterialError::TypeMismatch { .. })
        ));

        // A non-sampler uniform cannot be a texture binding.
        let mut material = MaterialDesc::new("non-sampler").unwrap();
        material.set_texture("u_albedo", "checker").unwrap();
        assert!(matches!(
            resolve_material_bindings(&reflection, &material),
            Err(MaterialError::TypeMismatch { .. })
        ));

        // An unsupported reflected kind (ivec2) cannot be bound at all.
        let vertex =
            "#version 120\nuniform ivec2 u_custom;\nvoid main() { gl_Position = vec4(0.0); }";
        let fragment = "#version 120\nvoid main() { gl_FragColor = vec4(1.0); }";
        let program = ShaderProgram::new("custom", vertex, fragment);
        let reflection = program.reflect().unwrap();
        let mut material = MaterialDesc::new("other").unwrap();
        material
            .set_value("u_custom", MaterialValue::int(0))
            .unwrap();
        assert_eq!(
            resolve_material_bindings(&reflection, &material),
            Err(MaterialError::UnsupportedUniformType {
                name: "u_custom".to_owned(),
                kind: ShaderUniformKind::Other
            })
        );
    }

    #[test]
    fn json_round_trips_all_types_parameters_and_textures() {
        let material = full_material();
        let text = material.to_json_str().unwrap();
        assert_eq!(text, material.to_json_str().unwrap());
        assert_eq!(text, full_material().to_json_str().unwrap());
        let restored = MaterialDesc::from_json_str(&text).unwrap();
        assert_eq!(restored, material);
        assert_eq!(restored.name(), "wood.v1-a");
        assert_eq!(restored.parameters().len(), 8);
        assert_eq!(restored.textures().len(), 2);
        assert_eq!(restored.texture("u_texture"), Some("checker"));
        assert_eq!(restored.texture("u_alt_texture"), Some("tex.v1-a"));
        let value = material.to_json().unwrap();
        assert_eq!(MaterialDesc::from_json(&value).unwrap(), material);
        assert_eq!(json::parse(&text).unwrap(), value);
        assert_eq!(
            value.get("schema").and_then(JsonValue::as_u64),
            Some(MATERIAL_SCHEMA)
        );

        // Deterministic key ordering: parameters sorted by uniform name.
        let params = value.get("parameters").unwrap().as_object().unwrap();
        let names: Vec<&str> = params.iter().map(|(key, _)| key.as_str()).collect();
        let mut sorted = names.clone();
        sorted.sort_unstable();
        assert_eq!(names, sorted);

        let empty = MaterialDesc::new("empty").unwrap();
        let empty_text = empty.to_json_str().unwrap();
        let empty_restored = MaterialDesc::from_json_str(&empty_text).unwrap();
        assert_eq!(empty_restored, empty);
        assert!(empty_restored.parameters().is_empty());
        assert!(empty_restored.textures().is_empty());
    }

    #[test]
    fn json_rejects_schema_types_and_keys() {
        let valid = full_material().to_json().unwrap();
        for non_object in [
            JsonValue::Null,
            JsonValue::Bool(true),
            JsonValue::Array(Vec::new()),
            JsonValue::string("x"),
            JsonValue::number(1.0).unwrap(),
        ] {
            assert!(matches!(
                MaterialDesc::from_json(&non_object),
                Err(MaterialError::InvalidJson(_))
            ));
        }
        for path in ["[]", "\"text\"", "1", "{}"] {
            assert!(MaterialDesc::from_json_str(path).is_err());
        }

        let unsupported =
            MaterialDesc::from_json_str(r#"{"schema":2,"name":"m","parameters":{},"textures":{}}"#)
                .unwrap_err();
        assert_eq!(unsupported, MaterialError::UnsupportedSchema(2));

        for schema in [
            JsonValue::string("1"),
            JsonValue::Number(1.5),
            JsonValue::Number(-1.0),
        ] {
            let mut document = valid.clone();
            replace_field(&mut document, "schema", schema);
            assert!(matches!(
                MaterialDesc::from_json(&document),
                Err(MaterialError::InvalidJson(_))
            ));
        }

        let mut unknown = valid.clone();
        unknown.insert("extra", JsonValue::Bool(true)).unwrap();
        assert!(matches!(
            MaterialDesc::from_json(&unknown),
            Err(MaterialError::InvalidJson(_))
        ));

        let mut missing = JsonValue::object();
        missing
            .insert("schema", JsonValue::number(1.0).unwrap())
            .unwrap();
        missing.insert("name", JsonValue::string("m")).unwrap();
        assert!(matches!(
            MaterialDesc::from_json(&missing),
            Err(MaterialError::InvalidJson(_))
        ));

        for bad_name in ["", "bad name", &"x".repeat(MAX_NAME_LEN + 1)] {
            let mut document = valid.clone();
            replace_field(&mut document, "name", JsonValue::string(bad_name));
            assert!(MaterialDesc::from_json(&document).is_err());
        }
    }

    #[test]
    fn json_rejects_malformed_parameters_and_textures() {
        let cases = [
            r#"{"schema":1,"name":"m","parameters":[],"textures":{}}"#,
            r#"{"schema":1,"name":"m","parameters":{},"textures":[]}"#,
            r#"{"schema":1,"name":"m","parameters":{"1bad":{"type":"int","value":1}},"textures":{}}"#,
            r#"{"schema":1,"name":"m","parameters":{"u-x":{"type":"int","value":1}},"textures":{}}"#,
            r#"{"schema":1,"name":"m","parameters":{"u_a":1},"textures":{}}"#,
            r#"{"schema":1,"name":"m","parameters":{"u_a":{"type":"int"}},"textures":{}}"#,
            r#"{"schema":1,"name":"m","parameters":{"u_a":{"value":1}},"textures":{}}"#,
            r#"{"schema":1,"name":"m","parameters":{"u_a":{"type":"int","value":1,"x":2}},"textures":{}}"#,
            r#"{"schema":1,"name":"m","parameters":{"u_a":{"type":"int","value":1.5}},"textures":{}}"#,
            r#"{"schema":1,"name":"m","parameters":{"u_a":{"type":"int","value":"1"}},"textures":{}}"#,
            r#"{"schema":1,"name":"m","parameters":{"u_a":{"type":"vec4","value":[1,2,3]}},"textures":{}}"#,
            r#"{"schema":1,"name":"m","parameters":{"u_a":{"type":"vec2","value":[1,"x"]}},"textures":{}}"#,
            r#"{"schema":1,"name":"m","parameters":{"u_a":{"type":"mat3","value":[0,0,0,0,0,0,0,0]}},"textures":{}}"#,
            r#"{"schema":1,"name":"m","parameters":{"u_a":{"type":"bool","value":1}},"textures":{}}"#,
            r#"{"schema":1,"name":"m","parameters":{"u_a":{"type":"unknown","value":1}},"textures":{}}"#,
            r#"{"schema":1,"name":"m","parameters":{"u_a":{"type":"float","value":"1"}},"textures":{}}"#,
            r#"{"schema":1,"name":"m","parameters":{},"textures":{"u_t":5}}"#,
            r#"{"schema":1,"name":"m","parameters":{},"textures":{"u-t":"checker"}}"#,
            r#"{"schema":1,"name":"m","parameters":{},"textures":{"u_t":"bad slot"}}"#,
        ];
        for case in cases {
            let error = MaterialDesc::from_json_str(case).unwrap_err();
            assert!(
                matches!(
                    error,
                    MaterialError::InvalidJson(_)
                        | MaterialError::InvalidIdentifier(_)
                        | MaterialError::InvalidTextureSlot(_)
                ),
                "unexpected error for {case}: {error:?}"
            );
        }

        // Numeric range failures have dedicated errors.
        let overflow = MaterialDesc::from_json_str(
            r#"{"schema":1,"name":"m","parameters":{"u_a":{"type":"float","value":1e40}},"textures":{}}"#,
        )
        .unwrap_err();
        assert_eq!(overflow, MaterialError::NumericOverflow);
        let int_overflow = MaterialDesc::from_json_str(
            r#"{"schema":1,"name":"m","parameters":{"u_a":{"type":"int","value":2147483648}},"textures":{}}"#,
        )
        .unwrap_err();
        assert_eq!(int_overflow, MaterialError::NumericOverflow);
    }

    #[test]
    fn json_rejects_non_finite_duplicates_and_limits() {
        let mut document = MaterialDesc::new("m").unwrap().to_json().unwrap();
        let mut parameters = Vec::new();
        let mut entry = JsonValue::object();
        entry.insert("type", JsonValue::string("float")).unwrap();
        entry.insert("value", JsonValue::Number(f64::NAN)).unwrap();
        parameters.push(("u_a".to_owned(), entry));
        replace_field(&mut document, "parameters", JsonValue::Object(parameters));
        assert_eq!(
            MaterialDesc::from_json(&document),
            Err(MaterialError::NonFinite)
        );

        // Non-finite values cannot enter through the public mutation API.
        let mut material = MaterialDesc::new("m").unwrap();
        assert_eq!(
            material.set_value("u_a", MaterialValue::Float(f32::INFINITY)),
            Err(MaterialError::NonFinite)
        );
        assert!(material.parameters().is_empty());
        assert_eq!(
            MaterialValue::Float(f32::NAN).validate(),
            Err(MaterialError::NonFinite)
        );

        // Duplicate keys from the textual parser surface as Json errors.
        let duplicate = MaterialDesc::from_json_str(
            r#"{"schema":1,"schema":1,"name":"m","parameters":{},"textures":{}}"#,
        )
        .unwrap_err();
        assert_eq!(duplicate, MaterialError::Json(JsonError::DuplicateKey));

        // Duplicate entries in a manually built JsonValue object are rejected too.
        let duplicated = JsonValue::Object(vec![
            ("schema".to_owned(), JsonValue::number(1.0).unwrap()),
            ("schema".to_owned(), JsonValue::number(1.0).unwrap()),
        ]);
        assert!(matches!(
            MaterialDesc::from_json(&duplicated),
            Err(MaterialError::InvalidJson(_))
        ));

        let mut params = Vec::new();
        for index in 0..=MAX_PARAMETERS {
            let mut entry = JsonValue::object();
            entry.insert("type", JsonValue::string("int")).unwrap();
            entry
                .insert("value", JsonValue::number(1.0).unwrap())
                .unwrap();
            params.push((format!("u_p{index}"), entry));
        }
        let mut document = MaterialDesc::new("m").unwrap().to_json().unwrap();
        replace_field(&mut document, "parameters", JsonValue::Object(params));
        assert_eq!(
            MaterialDesc::from_json(&document),
            Err(MaterialError::TooManyParameters {
                count: MAX_PARAMETERS + 1,
                limit: MAX_PARAMETERS
            })
        );

        let mut textures = Vec::new();
        for index in 0..=MAX_TEXTURES {
            textures.push((
                format!("u_t{index}"),
                JsonValue::string(format!("slot{index}")),
            ));
        }
        let mut document = MaterialDesc::new("m").unwrap().to_json().unwrap();
        replace_field(&mut document, "textures", JsonValue::Object(textures));
        assert_eq!(
            MaterialDesc::from_json(&document),
            Err(MaterialError::TooManyTextures {
                count: MAX_TEXTURES + 1,
                limit: MAX_TEXTURES
            })
        );
    }

    #[test]
    fn errors_display_and_chain_json_sources() {
        let json_error = MaterialError::from(JsonError::Type);
        assert_eq!(json_error, MaterialError::Json(JsonError::Type));
        assert!(json_error.to_string().contains("JSON"));
        let dyn_error: &dyn std::error::Error = &json_error;
        assert!(dyn_error.source().is_some());
        let boxed: Box<dyn std::error::Error> = Box::new(MaterialError::NonFinite);
        assert!(boxed.source().is_none());

        let samples = [
            MaterialError::NonFinite,
            MaterialError::InvalidName("x y".to_owned()),
            MaterialError::InvalidIdentifier("1x".to_owned()),
            MaterialError::InvalidTextureSlot("x/y".to_owned()),
            MaterialError::NameTooLong {
                name: "x".to_owned(),
                limit: MAX_NAME_LEN,
            },
            MaterialError::TooManyParameters {
                count: 65,
                limit: MAX_PARAMETERS,
            },
            MaterialError::TooManyTextures {
                count: 17,
                limit: MAX_TEXTURES,
            },
            MaterialError::UnknownUniform("u_x".to_owned()),
            MaterialError::TypeMismatch {
                name: "u_x".to_owned(),
                expected: ShaderUniformKind::Vec4,
                actual: ShaderUniformKind::Float,
            },
            MaterialError::UnsupportedUniformType {
                name: "u_x".to_owned(),
                kind: ShaderUniformKind::Other,
            },
            MaterialError::InvalidJson("bad".to_owned()),
            MaterialError::UnsupportedSchema(2),
            MaterialError::NumericOverflow,
            MaterialError::Json(JsonError::NonFinite),
        ];
        for error in samples {
            assert!(!error.to_string().is_empty());
            let dyn_error: &dyn std::error::Error = &error;
            let expects_source = matches!(error, MaterialError::Json(_));
            assert_eq!(dyn_error.source().is_some(), expects_source);
        }
    }

    #[test]
    fn json_rejects_oversized_payload() {
        let mut oversized = String::from(
            "{\"schema\":1,\"name\":\"m\",\"parameters\":{},\"textures\":{},\"pad\":\"",
        );
        while oversized.len() <= MAX_JSON_BYTES {
            oversized.push('a');
        }
        oversized.push_str("\"}");
        let err = MaterialDesc::from_json_str(&oversized).unwrap_err();
        assert_eq!(
            err,
            MaterialError::InvalidJson(format!(
                "material JSON payload exceeds {MAX_JSON_BYTES} bytes"
            ))
        );
    }

    #[test]
    fn json_accepts_schema_one_as_integer_float() {
        let material = MaterialDesc::from_json_str(
            r#"{"schema":1.0,"name":"m","parameters":{},"textures":{}}"#,
        )
        .unwrap();
        assert_eq!(material.name(), "m");
    }

    #[test]
    fn negative_zero_is_finite_and_round_trips() {
        let mut material = MaterialDesc::new("neg-zero").unwrap();
        material
            .set_value("u_a", MaterialValue::float(-0.0_f32).unwrap())
            .unwrap();
        let text = material.to_json_str().unwrap();
        let restored = MaterialDesc::from_json_str(&text).unwrap();
        assert_eq!(restored.value("u_a"), Some(&MaterialValue::Float(-0.0)));
    }

    #[test]
    fn json_rejects_duplicate_parameter_and_texture_entries_in_manual_object() {
        let mut document = MaterialDesc::new("m").unwrap().to_json().unwrap();
        let mut entry = JsonValue::object();
        entry.insert("type", JsonValue::string("int")).unwrap();
        entry
            .insert("value", JsonValue::number(1.0).unwrap())
            .unwrap();
        let parameters = vec![("u_a".to_owned(), entry.clone()), ("u_a".to_owned(), entry)];
        replace_field(&mut document, "parameters", JsonValue::Object(parameters));
        let err = MaterialDesc::from_json(&document).unwrap_err();
        assert_eq!(
            err,
            MaterialError::InvalidJson("duplicate parameter 'u_a'".to_owned())
        );

        let mut document = MaterialDesc::new("m").unwrap().to_json().unwrap();
        let textures = vec![
            ("u_t".to_owned(), JsonValue::string("a")),
            ("u_t".to_owned(), JsonValue::string("b")),
        ];
        replace_field(&mut document, "textures", JsonValue::Object(textures));
        let err = MaterialDesc::from_json(&document).unwrap_err();
        assert_eq!(
            err,
            MaterialError::InvalidJson("duplicate texture sampler 'u_t'".to_owned())
        );
    }

    #[test]
    fn json_rejects_wrong_parameter_and_texture_container_types() {
        let mut document = MaterialDesc::new("m").unwrap().to_json().unwrap();
        replace_field(&mut document, "parameters", JsonValue::Array(Vec::new()));
        let err = MaterialDesc::from_json(&document).unwrap_err();
        assert_eq!(
            err,
            MaterialError::InvalidJson("'parameters' in material must be an object".to_owned())
        );

        let mut document = MaterialDesc::new("m").unwrap().to_json().unwrap();
        replace_field(&mut document, "textures", JsonValue::Array(Vec::new()));
        let err = MaterialDesc::from_json(&document).unwrap_err();
        assert_eq!(
            err,
            MaterialError::InvalidJson("'textures' in material must be an object".to_owned())
        );
    }

    #[test]
    fn mat3_mat4_round_trip_preserves_component_order() {
        let mut material = MaterialDesc::new("mats").unwrap();
        let mat3: [f32; 9] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let mut mat4 = [0.0_f32; 16];
        for (index, slot) in mat4.iter_mut().enumerate() {
            *slot = index as f32 + 10.0;
        }
        material
            .set_value("u_m3", MaterialValue::mat3(mat3).unwrap())
            .unwrap();
        material
            .set_value("u_m4", MaterialValue::mat4(mat4).unwrap())
            .unwrap();
        let restored = MaterialDesc::from_json_str(&material.to_json_str().unwrap()).unwrap();
        assert_eq!(restored.value("u_m3"), Some(&MaterialValue::Mat3(mat3)));
        assert_eq!(restored.value("u_m4"), Some(&MaterialValue::Mat4(mat4)));
    }

    #[test]
    fn raised_limits_accept_reasonable_large_materials() {
        let max_name = "n".repeat(MAX_NAME_LEN);
        let mut material = MaterialDesc::new(max_name.clone()).unwrap();
        assert_eq!(material.name().len(), MAX_NAME_LEN);

        for index in 0..MAX_PARAMETERS {
            let name = format!("u_p_{index:03}");
            material
                .set_value(&name, MaterialValue::int(index as i32))
                .unwrap();
        }
        assert_eq!(material.parameters().len(), MAX_PARAMETERS);
        assert_eq!(
            material
                .set_value("u_extra", MaterialValue::int(1))
                .unwrap_err(),
            MaterialError::TooManyParameters {
                count: MAX_PARAMETERS + 1,
                limit: MAX_PARAMETERS
            }
        );

        for index in 0..MAX_TEXTURES {
            let sampler = format!("u_t_{index:02}");
            let slot = format!("tex_{index:02}");
            material.set_texture(&sampler, &slot).unwrap();
        }
        assert_eq!(material.textures().len(), MAX_TEXTURES);
        assert_eq!(
            material.set_texture("u_t_extra", "tex_extra").unwrap_err(),
            MaterialError::TooManyTextures {
                count: MAX_TEXTURES + 1,
                limit: MAX_TEXTURES
            }
        );

        let json = material.to_json_str().unwrap();
        let restored = MaterialDesc::from_json_str(&json).unwrap();
        assert_eq!(restored.parameters().len(), MAX_PARAMETERS);
        assert_eq!(restored.textures().len(), MAX_TEXTURES);
        assert_eq!(restored.name(), max_name);

        // Payloads above the old 256 KiB limit but within the new 1 MiB limit must be accepted.
        let padded = format!(
            "{}{}",
            " ".repeat(256 * 1024 + 1),
            r#"{"schema":1,"name":"padded","parameters":{},"textures":{}}"#
        );
        let padded_material = MaterialDesc::from_json_str(&padded).unwrap();
        assert_eq!(padded_material.name(), "padded");

        let oversized = " ".repeat(MAX_JSON_BYTES + 1);
        let err = MaterialDesc::from_json_str(&oversized).unwrap_err();
        assert_eq!(
            err,
            MaterialError::InvalidJson(format!(
                "material JSON payload exceeds {MAX_JSON_BYTES} bytes"
            ))
        );
    }

    #[test]
    fn benchmark_smoke_deterministic_material_pipeline() {
        fn run() -> (u64, usize, usize) {
            let reflection = lit_textured_reflection();
            let mut checksum: u64 = 0xcbf2_9ce4_8422_2325;
            let mut total_json_len: usize = 0;
            let mut total_bindings: usize = 0;
            for round in 0..256_u32 {
                let mut material = MaterialDesc::new("bench").unwrap();
                material
                    .set_value(
                        "u_albedo",
                        MaterialValue::vec4([round as f32 / 255.0, 0.25, 0.5, 1.0]).unwrap(),
                    )
                    .unwrap();
                material
                    .set_value("u_use_texture", MaterialValue::int((round % 2) as i32))
                    .unwrap();
                material
                    .set_value(
                        "u_model",
                        MaterialValue::mat4({
                            let mut m = [0.0_f32; 16];
                            m[0] = 1.0;
                            m[5] = 1.0;
                            m[10] = 1.0;
                            m[15] = 1.0;
                            m[12] = round as f32;
                            m
                        })
                        .unwrap(),
                    )
                    .unwrap();
                material
                    .set_value("u_light_dir", MaterialValue::vec3([0.0, 1.0, 0.0]).unwrap())
                    .unwrap();
                material.set_texture("u_texture", "checker").unwrap();
                let json = material.to_json_str().unwrap();
                let restored = MaterialDesc::from_json_str(&json).unwrap();
                let bindings = resolve_material_bindings(&reflection, &restored).unwrap();
                checksum = checksum.wrapping_mul(1_099_511_628_211);
                checksum ^= json.len() as u64;
                checksum ^= (bindings.uniforms.len() as u64) << 8;
                checksum ^= bindings.textures.len() as u64;
                checksum ^= u64::from(round);
                total_json_len += json.len();
                total_bindings += bindings.uniforms.len() + bindings.textures.len();
            }
            (checksum, total_json_len, total_bindings)
        }

        let first = run();
        let second = run();
        assert_eq!(first, second);
        assert!(first.1 > 0);
        assert_eq!(first.2, 256 * (4 + 1));
    }

    fn replace_field(document: &mut JsonValue, key: &str, replacement: JsonValue) {
        let JsonValue::Object(entries) = document else {
            return;
        };
        if let Some((_, value)) = entries.iter_mut().find(|(existing, _)| existing == key) {
            *value = replacement;
        }
    }
}
