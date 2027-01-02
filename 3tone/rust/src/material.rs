//! Typed named material parameters and texture slots with strict JSON and OGON persistence.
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
//! * OGON payloads larger than [`MAX_OGON_BYTES`] are rejected before parsing or returned.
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
//! # OGON schema 1
//!
//! [`MaterialDesc::to_ogon_document`] and [`MaterialDesc::to_ogon_string`] produce a strict OGON
//! v1 document whose metadata is `#!ogon version 1.0`, `#!format "3tone.material"`, and
//! `#!schema "1"`. The graph contains exactly one `@Material material (...)` node with exactly
//! three attributes: `name`, `parameters`, and `textures`:
//!
//! ```text
//! #!ogon version 1.0
//! #!format "3tone.material"
//! #!schema "1"
//! @Material material (name="wood", parameters={u_albedo={type="vec4", value=[1.0, 0.5, 0.25, 1.0]}}, textures={u_texture="checker"})
//! ```
//!
//! Parameter entries are objects with exactly `type` and `value`. Values keep their OGON type:
//! floats and float vectors/matrices are `OgonValue::Float` (never `Int`), `int` is
//! `OgonValue::Int`, and `bool` is `OgonValue::Bool`; reading enforces the same distinction.
//! Objects are serialized in sorted key order by the OGON serializer, so canonical output is
//! deterministic and byte-identical across repeated serializations.
//!
//! [`MaterialDesc::from_ogon_document`] and [`MaterialDesc::from_ogon_str`] reject JSON input,
//! `@include` directives, wrong metadata (`format`, `schema`), extra metadata keys, extra nodes,
//! tags, schemas, edges, data/table/template blocks, unknown or missing fields, duplicate keys
//! (surfaced by the OGON parser), invalid identifiers or texture slots, non-finite or out-of-range
//! numbers, and exceeded limits without constructing a partial material.
//!
//! # Installation plan
//!
//! [`resolve_material_bindings`] turns a validated [`MaterialDesc`] into a deterministic
//! plan for GL backends: one [`MaterialUniformBinding`] per parameter (in uniform-name
//! order) and one [`MaterialTextureBinding`] per texture slot (in sampler order). The
//! plan is derived from the same typed reflection validation as [`MaterialDesc::validate_against`].

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::io::{self, Write};
use std::path::{Component, Path, PathBuf};

use crate::json::{self, JsonError, Value as JsonValue};
use crate::ogon::{OgonDocument, OgonError, OgonMetadata, OgonNode, OgonValue, OGON_VERSION};
use crate::shader::{ShaderReflection, ShaderUniformKind};

/// Version of the material JSON schema written by [`MaterialDesc::to_json`].
pub const MATERIAL_SCHEMA: u64 = 1;

/// Canonical OGON format identifier written by [`MaterialDesc::to_ogon_document`].
pub const MATERIAL_OGON_FORMAT: &str = "3tone.material";

/// Canonical OGON schema version written by [`MaterialDesc::to_ogon_document`].
pub const MATERIAL_OGON_SCHEMA: &str = "1";

/// Maximum UTF-8 byte length of material names, uniform identifiers, and texture slots.
pub const MAX_NAME_LEN: usize = 256;

/// Maximum number of named parameters stored in one material.
pub const MAX_PARAMETERS: usize = 256;

/// Maximum number of sampler-to-texture bindings stored in one material.
pub const MAX_TEXTURES: usize = 64;

/// Maximum accepted JSON payload size for [`MaterialDesc::from_json_str`].
pub const MAX_JSON_BYTES: usize = 1024 * 1024;

/// Maximum accepted OGON source and serialized output size in bytes.
pub const MAX_OGON_BYTES: usize = 1024 * 1024;

const OGON_NODE_TYPE: &str = "Material";
const OGON_NODE_ID: &str = "material";
const OGON_ROOT_KEYS: [&str; 3] = ["name", "parameters", "textures"];
const OGON_PARAMETER_KEYS: [&str; 2] = ["type", "value"];

/// Typed errors produced by material construction, validation, and JSON/OGON persistence.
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
    /// The OGON document violates the material schema-1 structure or value constraints.
    InvalidOgon(String),
    /// The OGON metadata `format` is not [`MATERIAL_OGON_FORMAT`].
    UnsupportedOgonFormat(String),
    /// The OGON metadata `schema` is not [`MATERIAL_OGON_SCHEMA`].
    UnsupportedOgonSchema(String),
    /// JSON input was supplied to an OGON-only entry point.
    JsonNotAllowed,
    /// A material OGON source or serialized output exceeds [`MAX_OGON_BYTES`].
    OgonTooLarge {
        /// Observed payload size in bytes.
        size: usize,
        /// Configured byte limit.
        limit: usize,
    },
    /// The shared OGON parser, writer, or document model rejected the document.
    Ogon(OgonError),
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
            Self::InvalidOgon(message) => write!(f, "invalid material OGON: {message}"),
            Self::UnsupportedOgonFormat(format) => {
                write!(f, "unsupported material OGON format '{format}'")
            }
            Self::UnsupportedOgonSchema(schema) => {
                write!(f, "unsupported material OGON schema '{schema}'")
            }
            Self::JsonNotAllowed => f.write_str("JSON is not accepted by the material OGON codec"),
            Self::OgonTooLarge { size, limit } => {
                write!(
                    f,
                    "material OGON payload of {size} bytes exceeds the {limit}-byte limit"
                )
            }
            Self::Ogon(error) => write!(f, "material OGON error: {error}"),
        }
    }
}

impl std::error::Error for MaterialError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Json(error) => Some(error),
            Self::Ogon(error) => Some(error),
            _ => None,
        }
    }
}

impl From<JsonError> for MaterialError {
    fn from(error: JsonError) -> Self {
        Self::Json(error)
    }
}

impl From<OgonError> for MaterialError {
    fn from(error: OgonError) -> Self {
        Self::Ogon(error)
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

    fn type_name(&self) -> &'static str {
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
            entry.insert("type", JsonValue::string(value.type_name()))?;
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

    /// Serialize to a canonical schema-1 OGON [`OgonDocument`].
    ///
    /// The document has `#!ogon version 1.0`, `#!format "3tone.material"`,
    /// `#!schema "1"`, and exactly one `@Material material` node with `name`,
    /// `parameters`, and `textures` attributes. Invalid in-memory state (for
    /// example a non-finite value or exceeded limit) is rejected before any
    /// document is produced.
    pub fn to_ogon_document(&self) -> Result<OgonDocument, MaterialError> {
        self.validate()?;
        let mut custom = BTreeMap::new();
        custom.insert("format".to_owned(), MATERIAL_OGON_FORMAT.to_owned());
        custom.insert("schema".to_owned(), MATERIAL_OGON_SCHEMA.to_owned());
        let metadata = OgonMetadata {
            version: Some(OGON_VERSION.to_owned()),
            author: None,
            description: None,
            custom,
        };

        let mut node = OgonNode::new(OGON_NODE_TYPE, OGON_NODE_ID);
        node.attributes
            .insert("name".to_owned(), OgonValue::String(self.name.clone()));
        let mut parameters = BTreeMap::new();
        for (name, value) in &self.parameters {
            let mut entry = BTreeMap::new();
            entry.insert(
                "type".to_owned(),
                OgonValue::String(value.type_name().to_owned()),
            );
            entry.insert("value".to_owned(), value_to_ogon(value)?);
            parameters.insert(name.clone(), OgonValue::Object(entry));
        }
        node.attributes
            .insert("parameters".to_owned(), OgonValue::Object(parameters));
        let mut textures = BTreeMap::new();
        for (sampler, slot) in &self.textures {
            textures.insert(sampler.clone(), OgonValue::String(slot.clone()));
        }
        node.attributes
            .insert("textures".to_owned(), OgonValue::Object(textures));

        let mut document = OgonDocument::new();
        document.metadata = metadata;
        document.graph.add_node(node).map_err(MaterialError::Ogon)?;
        Ok(document)
    }

    /// Parse a strict schema-1 OGON [`OgonDocument`] into a new material.
    ///
    /// Metadata, node shape, attribute keys, parameter and texture entries are
    /// all validated; unknown or missing fields, extra graph content, invalid
    /// identifiers/slots, non-finite or out-of-range values, and exceeded
    /// limits are rejected without returning a partial material.
    pub fn from_ogon_document(document: &OgonDocument) -> Result<Self, MaterialError> {
        validate_ogon_metadata(&document.metadata)?;
        if !document.schemas.is_empty() {
            return Err(invalid_ogon(
                "material OGON document must not contain schemas",
            ));
        }
        if !document.graph.edges.is_empty() {
            return Err(invalid_ogon(
                "material OGON document must not contain edges",
            ));
        }
        if !document.graph.data_blocks.is_empty()
            || !document.graph.tables.is_empty()
            || !document.graph.templates.is_empty()
        {
            return Err(invalid_ogon(
                "material OGON document must not contain data/table/template blocks",
            ));
        }
        if document.graph.nodes.len() != 1 {
            return Err(invalid_ogon(format!(
                "material OGON document must contain exactly one node, got {}",
                document.graph.nodes.len()
            )));
        }
        let Some(node) = document.graph.nodes.first() else {
            return Err(invalid_ogon(
                "material OGON document must contain exactly one node",
            ));
        };
        if node.type_name != OGON_NODE_TYPE {
            return Err(invalid_ogon(format!(
                "material OGON node type must be {OGON_NODE_TYPE:?}, got {:?}",
                node.type_name
            )));
        }
        if node.id != OGON_NODE_ID {
            return Err(invalid_ogon(format!(
                "material OGON node id must be {OGON_NODE_ID:?}, got {:?}",
                node.id
            )));
        }
        if !node.tags.is_empty() {
            return Err(invalid_ogon("material OGON node must not have tags"));
        }
        check_ogon_object_keys(&node.attributes, &OGON_ROOT_KEYS, "material node")?;

        let name_value = node
            .attributes
            .get("name")
            .ok_or_else(|| invalid_ogon("material node is missing 'name'"))?;
        let name = name_value
            .as_str()
            .ok_or_else(|| invalid_ogon("material 'name' must be a string"))?;
        let mut material = Self::new(name)?;

        let parameters_value = node
            .attributes
            .get("parameters")
            .ok_or_else(|| invalid_ogon("material node is missing 'parameters'"))?;
        let parameter_entries = parameters_value
            .as_object()
            .ok_or_else(|| invalid_ogon("material 'parameters' must be an object"))?;
        if parameter_entries.len() > MAX_PARAMETERS {
            return Err(MaterialError::TooManyParameters {
                count: parameter_entries.len(),
                limit: MAX_PARAMETERS,
            });
        }
        for (parameter_name, entry) in parameter_entries {
            validate_identifier(parameter_name)?;
            let parsed = value_from_ogon(entry, parameter_name)?;
            material.set_value(parameter_name.clone(), parsed)?;
        }

        let textures_value = node
            .attributes
            .get("textures")
            .ok_or_else(|| invalid_ogon("material node is missing 'textures'"))?;
        let texture_entries = textures_value
            .as_object()
            .ok_or_else(|| invalid_ogon("material 'textures' must be an object"))?;
        if texture_entries.len() > MAX_TEXTURES {
            return Err(MaterialError::TooManyTextures {
                count: texture_entries.len(),
                limit: MAX_TEXTURES,
            });
        }
        for (sampler, slot_value) in texture_entries {
            validate_identifier(sampler)?;
            let slot = slot_value.as_str().ok_or_else(|| {
                invalid_ogon(format!("texture slot for '{sampler}' must be a string"))
            })?;
            material.set_texture(sampler.clone(), slot)?;
        }

        material.validate()?;
        Ok(material)
    }

    /// Serialize to a canonical deterministic schema-1 OGON string.
    ///
    /// The serialized text size is checked against [`MAX_OGON_BYTES`].
    pub fn to_ogon_string(&self) -> Result<String, MaterialError> {
        let document = self.to_ogon_document()?;
        let text = document.to_ogon().map_err(MaterialError::Ogon)?;
        if text.len() > MAX_OGON_BYTES {
            return Err(MaterialError::OgonTooLarge {
                size: text.len(),
                limit: MAX_OGON_BYTES,
            });
        }
        Ok(text)
    }

    /// Parse a strict schema-1 OGON string into a new material.
    ///
    /// JSON input, empty input, oversized input, `@include`, malformed OGON
    /// and any implicit `MaterialDesc` violations are rejected with typed
    /// errors. `@include` is rejected by the default OGON parse options.
    pub fn from_ogon_str(text: &str) -> Result<Self, MaterialError> {
        if text.len() > MAX_OGON_BYTES {
            return Err(MaterialError::OgonTooLarge {
                size: text.len(),
                limit: MAX_OGON_BYTES,
            });
        }
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(invalid_ogon("material OGON is empty"));
        }
        if trimmed.starts_with('{') || trimmed.starts_with('[') {
            return Err(MaterialError::JsonNotAllowed);
        }
        let document = OgonDocument::parse(text).map_err(MaterialError::Ogon)?;
        Self::from_ogon_document(&document)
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

fn invalid_ogon(message: impl Into<String>) -> MaterialError {
    MaterialError::InvalidOgon(message.into())
}

fn validate_ogon_metadata(metadata: &OgonMetadata) -> Result<(), MaterialError> {
    if metadata.version.as_deref() != Some(OGON_VERSION) {
        return Err(invalid_ogon(format!(
            "material OGON metadata must declare version {OGON_VERSION:?}"
        )));
    }
    if metadata.author.is_some() || metadata.description.is_some() {
        return Err(invalid_ogon(
            "material OGON must not use author/description metadata",
        ));
    }
    let Some(format) = metadata.custom.get("format") else {
        return Err(invalid_ogon("material OGON metadata is missing 'format'"));
    };
    if format != MATERIAL_OGON_FORMAT {
        return Err(MaterialError::UnsupportedOgonFormat(format.clone()));
    }
    let Some(schema) = metadata.custom.get("schema") else {
        return Err(invalid_ogon("material OGON metadata is missing 'schema'"));
    };
    if schema != MATERIAL_OGON_SCHEMA {
        return Err(MaterialError::UnsupportedOgonSchema(schema.clone()));
    }
    for key in metadata.custom.keys() {
        if key != "format" && key != "schema" {
            return Err(invalid_ogon(format!(
                "unknown material OGON metadata key '{key}'"
            )));
        }
    }
    Ok(())
}

fn check_ogon_object_keys(
    object: &BTreeMap<String, OgonValue>,
    allowed: &[&str],
    context: &str,
) -> Result<(), MaterialError> {
    for key in object.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(invalid_ogon(format!("unknown field '{key}' in {context}")));
        }
    }
    for key in allowed {
        if !object.contains_key(*key) {
            return Err(invalid_ogon(format!("missing field '{key}' in {context}")));
        }
    }
    Ok(())
}

fn value_to_ogon(value: &MaterialValue) -> Result<OgonValue, MaterialError> {
    value.validate()?;
    Ok(match value {
        MaterialValue::Float(component) => OgonValue::Float(f64::from(*component)),
        MaterialValue::Vec2(components) => f32_array_to_ogon(components),
        MaterialValue::Vec3(components) => f32_array_to_ogon(components),
        MaterialValue::Vec4(components) => f32_array_to_ogon(components),
        MaterialValue::Int(component) => OgonValue::Int(i64::from(*component)),
        MaterialValue::Bool(component) => OgonValue::Bool(*component),
        MaterialValue::Mat3(components) => f32_array_to_ogon(components),
        MaterialValue::Mat4(components) => f32_array_to_ogon(components),
    })
}

fn f32_array_to_ogon(components: &[f32]) -> OgonValue {
    OgonValue::Array(
        components
            .iter()
            .map(|component| OgonValue::Float(f64::from(*component)))
            .collect(),
    )
}

fn value_from_ogon(entry: &OgonValue, name: &str) -> Result<MaterialValue, MaterialError> {
    let object = entry
        .as_object()
        .ok_or_else(|| invalid_ogon(format!("parameter '{name}' must be an object")))?;
    check_ogon_object_keys(object, &OGON_PARAMETER_KEYS, "material parameter")?;
    let Some(type_value) = object.get("type") else {
        return Err(invalid_ogon(format!(
            "parameter '{name}' is missing 'type'"
        )));
    };
    let Some(type_name) = type_value.as_str() else {
        return Err(invalid_ogon(format!(
            "'type' for parameter '{name}' must be a string"
        )));
    };
    let Some(raw) = object.get("value") else {
        return Err(invalid_ogon(format!(
            "parameter '{name}' is missing 'value'"
        )));
    };
    match type_name {
        "float" => MaterialValue::float(parse_ogon_f32(raw, name)?),
        "vec2" => MaterialValue::vec2(parse_ogon_f32_array::<2>(raw, name)?),
        "vec3" => MaterialValue::vec3(parse_ogon_f32_array::<3>(raw, name)?),
        "vec4" => MaterialValue::vec4(parse_ogon_f32_array::<4>(raw, name)?),
        "int" => Ok(MaterialValue::int(parse_ogon_i32(raw, name)?)),
        "bool" => match raw {
            OgonValue::Bool(flag) => Ok(MaterialValue::boolean(*flag)),
            other => Err(invalid_ogon(format!(
                "parameter '{name}' value must be a bool, found {}",
                other.type_name()
            ))),
        },
        "mat3" => MaterialValue::mat3(parse_ogon_f32_array::<9>(raw, name)?),
        "mat4" => MaterialValue::mat4(parse_ogon_f32_array::<16>(raw, name)?),
        other => Err(invalid_ogon(format!(
            "unknown type '{other}' for parameter '{name}'"
        ))),
    }
}

fn parse_ogon_f32(value: &OgonValue, name: &str) -> Result<f32, MaterialError> {
    let OgonValue::Float(number) = value else {
        return Err(invalid_ogon(format!(
            "parameter '{name}' value must be a float, found {}",
            value.type_name()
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

fn parse_ogon_f32_array<const N: usize>(
    value: &OgonValue,
    name: &str,
) -> Result<[f32; N], MaterialError> {
    let array = value
        .as_array()
        .ok_or_else(|| invalid_ogon(format!("parameter '{name}' value must be an array")))?;
    if array.len() != N {
        return Err(invalid_ogon(format!(
            "parameter '{name}' value must contain {N} floats, found {}",
            array.len()
        )));
    }
    let mut result = [0.0_f32; N];
    for (index, item) in array.iter().enumerate() {
        let Some(slot) = result.get_mut(index) else {
            return Err(invalid_ogon(format!(
                "parameter '{name}' array length mismatch"
            )));
        };
        *slot = parse_ogon_f32(item, name)?;
    }
    Ok(result)
}

fn parse_ogon_i32(value: &OgonValue, name: &str) -> Result<i32, MaterialError> {
    let OgonValue::Int(number) = value else {
        return Err(invalid_ogon(format!(
            "parameter '{name}' value must be an integer, found {}",
            value.type_name()
        )));
    };
    if *number < i64::from(i32::MIN) || *number > i64::from(i32::MAX) {
        return Err(MaterialError::NumericOverflow);
    }
    i32::try_from(*number).map_err(|_| MaterialError::NumericOverflow)
}

/// Uniform name of the PBR base color (`vec4`, RGBA in `[0, 1]`).
pub const PBR_UNIFORM_ALBEDO: &str = "u_albedo";
/// Uniform name of the PBR metallic factor (`float` in `[0, 1]`).
pub const PBR_UNIFORM_METALLIC: &str = "u_metallic";
/// Uniform name of the PBR roughness factor (`float` in
/// `[PBR_MIN_ROUGHNESS, PBR_MAX_ROUGHNESS]`).
pub const PBR_UNIFORM_ROUGHNESS: &str = "u_roughness";
/// Uniform name of the PBR emissive radiance (`vec3`, non-negative, unbounded HDR).
pub const PBR_UNIFORM_EMISSIVE: &str = "u_emissive";

/// Minimum PBR roughness accepted by validation and clamped by the CPU/GLSL BRDFs.
///
/// A zero roughness GGX lobe degenerates into a Dirac delta and divides by zero, so production
/// metallic-roughness pipelines clamp roughness to a small positive floor. The same value is
/// used by [`PbrMaterialParams`], the CPU reference BRDF, and the GLSL PBR shaders.
pub const PBR_MIN_ROUGHNESS: f32 = 0.04;

/// Maximum PBR roughness (fully rough surface).
pub const PBR_MAX_ROUGHNESS: f32 = 1.0;

/// Dielectric base reflectance `F0` at normal incidence used by the Cook-Torrance BRDF.
pub const PBR_DIELECTRIC_F0: f32 = 0.04;

const PBR_BASE_COLOR_FIELDS: [&str; 4] = [
    "base_color[0]",
    "base_color[1]",
    "base_color[2]",
    "base_color[3]",
];
const PBR_EMISSIVE_FIELDS: [&str; 3] = ["emissive[0]", "emissive[1]", "emissive[2]"];
const PBR_LIGHT_COLOR_FIELDS: [&str; 3] = ["light_color[0]", "light_color[1]", "light_color[2]"];
const PBR_F0_FIELDS: [&str; 3] = ["f0[0]", "f0[1]", "f0[2]"];

/// Typed errors produced by PBR material validation and CPU BRDF evaluation.
#[derive(Clone, Debug, PartialEq)]
pub enum PbrMaterialError {
    /// A floating-point input is `NaN` or infinite.
    NonFinite {
        /// Name of the offending field or argument.
        field: &'static str,
    },
    /// A field is strictly below its allowed minimum.
    BelowMinimum {
        /// Name of the offending field.
        field: &'static str,
        /// Rejected value.
        value: f32,
        /// Inclusive lower bound.
        minimum: f32,
    },
    /// A field is strictly above its allowed maximum.
    AboveMaximum {
        /// Name of the offending field.
        field: &'static str,
        /// Rejected value.
        value: f32,
        /// Inclusive upper bound.
        maximum: f32,
    },
    /// A direction vector input is zero-length (normalization is undefined).
    DegenerateVector {
        /// Name of the offending argument.
        field: &'static str,
    },
    /// [`PbrMaterialParams::from_material_desc`] found a parameter with an unexpected kind.
    InvalidParameter {
        /// Uniform name of the offending parameter.
        name: &'static str,
        /// GLSL kind required for that parameter.
        expected: &'static str,
    },
    /// Installing parameters into a [`MaterialDesc`] failed (for example the parameter limit).
    Material(MaterialError),
}

impl fmt::Display for PbrMaterialError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite { field } => write!(f, "PBR field '{field}' must be finite"),
            Self::BelowMinimum {
                field,
                value,
                minimum,
            } => write!(
                f,
                "PBR field '{field}' value {value} is below the minimum {minimum}"
            ),
            Self::AboveMaximum {
                field,
                value,
                maximum,
            } => write!(
                f,
                "PBR field '{field}' value {value} exceeds the maximum {maximum}"
            ),
            Self::DegenerateVector { field } => {
                write!(f, "PBR vector '{field}' must have non-zero length")
            }
            Self::InvalidParameter { name, expected } => {
                write!(f, "PBR material parameter '{name}' must be {expected}")
            }
            Self::Material(error) => write!(f, "PBR material binding error: {error}"),
        }
    }
}

impl std::error::Error for PbrMaterialError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Material(error) => Some(error),
            _ => None,
        }
    }
}

/// Validated metallic-roughness PBR surface parameters.
///
/// # Ranges
///
/// * `base_color`: all four RGBA components finite and in `[0, 1]`.
/// * `metallic`: finite and in `[0, 1]` (`0` dielectric, `1` metal).
/// * `roughness`: finite and in `[PBR_MIN_ROUGHNESS, PBR_MAX_ROUGHNESS]`.
/// * `emissive`: each RGB component finite and `>= 0` (HDR, no upper bound).
/// * `normal_scale`: when `Some`, finite and `>= 0` (normal-map intensity).
/// * `occlusion_strength`: when `Some`, finite and in `[0, 1]`.
///
/// The struct holds plain public fields for convenient construction; every consumer that turns
/// it into uniforms or evaluates the BRDF calls [`PbrMaterialParams::validate`] first so an
/// unvalidated value can never reach the GPU or a shading calculation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PbrMaterialParams {
    /// Linear base color RGBA in `[0, 1]`.
    pub base_color: [f32; 4],
    /// Metallic factor in `[0, 1]`.
    pub metallic: f32,
    /// Perceptual roughness in `[PBR_MIN_ROUGHNESS, PBR_MAX_ROUGHNESS]`.
    pub roughness: f32,
    /// Emissive radiance RGB, non-negative (HDR allowed).
    pub emissive: [f32; 3],
    /// Optional normal-map scale; `None` means no normal map contribution.
    pub normal_scale: Option<f32>,
    /// Optional occlusion-map strength; `None` means no occlusion map.
    pub occlusion_strength: Option<f32>,
}

impl Default for PbrMaterialParams {
    /// Neutral dielectric: white base color, `metallic = 0`, `roughness = 0.55`.
    fn default() -> Self {
        Self {
            base_color: [1.0, 1.0, 1.0, 1.0],
            metallic: 0.0,
            roughness: 0.55,
            emissive: [0.0, 0.0, 0.0],
            normal_scale: None,
            occlusion_strength: None,
        }
    }
}

impl PbrMaterialParams {
    /// Validate finiteness and physical ranges of every field.
    ///
    /// Fields are checked in deterministic order: `base_color[0..4]`, `metallic`, `roughness`,
    /// `emissive[0..3]`, `normal_scale`, `occlusion_strength`. The first violation is returned.
    pub fn validate(&self) -> Result<(), PbrMaterialError> {
        for (component, field) in self
            .base_color
            .iter()
            .zip(PBR_BASE_COLOR_FIELDS.iter().copied())
        {
            pbr_check_range(field, *component, 0.0, 1.0)?;
        }
        pbr_check_range("metallic", self.metallic, 0.0, 1.0)?;
        pbr_check_range(
            "roughness",
            self.roughness,
            PBR_MIN_ROUGHNESS,
            PBR_MAX_ROUGHNESS,
        )?;
        for (component, field) in self
            .emissive
            .iter()
            .zip(PBR_EMISSIVE_FIELDS.iter().copied())
        {
            pbr_check_non_negative(field, *component)?;
        }
        if let Some(scale) = self.normal_scale {
            pbr_check_non_negative("normal_scale", scale)?;
        }
        if let Some(strength) = self.occlusion_strength {
            pbr_check_range("occlusion_strength", strength, 0.0, 1.0)?;
        }
        Ok(())
    }

    /// Convert to validated uniform parameters in deterministic lexicographic order.
    ///
    /// The produced names are [`PBR_UNIFORM_ALBEDO`] (`vec4`), [`PBR_UNIFORM_EMISSIVE`]
    /// (`vec3`), [`PBR_UNIFORM_METALLIC`] (`float`), and [`PBR_UNIFORM_ROUGHNESS`] (`float`).
    /// `normal_scale` and `occlusion_strength` are not bound by the core PBR shader contract
    /// yet (normal/occlusion texture sampling is a renderer task, T-323b).
    pub fn to_parameters(&self) -> Result<Vec<(&'static str, MaterialValue)>, PbrMaterialError> {
        self.validate()?;
        Ok(vec![
            (
                PBR_UNIFORM_ALBEDO,
                MaterialValue::vec4(self.base_color).map_err(PbrMaterialError::Material)?,
            ),
            (
                PBR_UNIFORM_EMISSIVE,
                MaterialValue::vec3(self.emissive).map_err(PbrMaterialError::Material)?,
            ),
            (
                PBR_UNIFORM_METALLIC,
                MaterialValue::float(self.metallic).map_err(PbrMaterialError::Material)?,
            ),
            (
                PBR_UNIFORM_ROUGHNESS,
                MaterialValue::float(self.roughness).map_err(PbrMaterialError::Material)?,
            ),
        ])
    }

    /// Write the PBR uniform parameters into `material` atomically.
    ///
    /// Existing unrelated parameters and texture bindings are preserved; the four PBR
    /// uniforms are inserted or replaced. Validation and all fallible mutations run on a
    /// clone first, so on any error the original `material` is unchanged.
    pub fn apply_to(&self, material: &mut MaterialDesc) -> Result<(), PbrMaterialError> {
        let parameters = self.to_parameters()?;
        let mut candidate = material.clone();
        for (name, value) in parameters {
            candidate
                .set_value(name, value)
                .map_err(PbrMaterialError::Material)?;
        }
        *material = candidate;
        Ok(())
    }

    /// Extract PBR parameters from a [`MaterialDesc`].
    ///
    /// Present PBR uniforms are read with strict kind checks (`u_albedo` = `vec4`,
    /// `u_metallic`/`u_roughness` = `float`, `u_emissive` = `vec3`); absent uniforms keep
    /// [`Default`] values. Unrelated parameters (transforms, lights) are ignored. The resulting
    /// parameters are validated before being returned.
    pub fn from_material_desc(material: &MaterialDesc) -> Result<Self, PbrMaterialError> {
        let mut params = Self::default();
        if let Some(value) = material.value(PBR_UNIFORM_ALBEDO) {
            match value {
                MaterialValue::Vec4(components) => params.base_color = *components,
                _ => {
                    return Err(PbrMaterialError::InvalidParameter {
                        name: PBR_UNIFORM_ALBEDO,
                        expected: "vec4",
                    });
                }
            }
        }
        if let Some(value) = material.value(PBR_UNIFORM_METALLIC) {
            match value {
                MaterialValue::Float(component) => params.metallic = *component,
                _ => {
                    return Err(PbrMaterialError::InvalidParameter {
                        name: PBR_UNIFORM_METALLIC,
                        expected: "float",
                    });
                }
            }
        }
        if let Some(value) = material.value(PBR_UNIFORM_ROUGHNESS) {
            match value {
                MaterialValue::Float(component) => params.roughness = *component,
                _ => {
                    return Err(PbrMaterialError::InvalidParameter {
                        name: PBR_UNIFORM_ROUGHNESS,
                        expected: "float",
                    });
                }
            }
        }
        if let Some(value) = material.value(PBR_UNIFORM_EMISSIVE) {
            match value {
                MaterialValue::Vec3(components) => params.emissive = *components,
                _ => {
                    return Err(PbrMaterialError::InvalidParameter {
                        name: PBR_UNIFORM_EMISSIVE,
                        expected: "vec3",
                    });
                }
            }
        }
        params.validate()?;
        Ok(params)
    }
}

fn pbr_check_range(
    field: &'static str,
    value: f32,
    minimum: f32,
    maximum: f32,
) -> Result<(), PbrMaterialError> {
    if !value.is_finite() {
        return Err(PbrMaterialError::NonFinite { field });
    }
    if value < minimum {
        return Err(PbrMaterialError::BelowMinimum {
            field,
            value,
            minimum,
        });
    }
    if value > maximum {
        return Err(PbrMaterialError::AboveMaximum {
            field,
            value,
            maximum,
        });
    }
    Ok(())
}

fn pbr_check_non_negative(field: &'static str, value: f32) -> Result<(), PbrMaterialError> {
    if !value.is_finite() {
        return Err(PbrMaterialError::NonFinite { field });
    }
    if value < 0.0 {
        return Err(PbrMaterialError::BelowMinimum {
            field,
            value,
            minimum: 0.0,
        });
    }
    Ok(())
}

fn pbr_finite_scalar(field: &'static str, value: f32) -> Result<f64, PbrMaterialError> {
    if value.is_finite() {
        Ok(f64::from(value))
    } else {
        Err(PbrMaterialError::NonFinite { field })
    }
}

fn pbr_finite_output(field: &'static str, value: f64) -> Result<f32, PbrMaterialError> {
    let converted = value as f32;
    if converted.is_finite() {
        Ok(converted)
    } else {
        Err(PbrMaterialError::NonFinite { field })
    }
}

fn pbr_normalize3(field: &'static str, vector: [f32; 3]) -> Result<[f64; 3], PbrMaterialError> {
    let mut components = [0.0_f64; 3];
    for (slot, raw) in components.iter_mut().zip(vector.iter()) {
        if !raw.is_finite() {
            return Err(PbrMaterialError::NonFinite { field });
        }
        *slot = f64::from(*raw);
    }
    let length_squared = components[0] * components[0]
        + components[1] * components[1]
        + components[2] * components[2];
    if !length_squared.is_finite() || length_squared <= 1e-24 {
        return Err(PbrMaterialError::DegenerateVector { field });
    }
    let inverse_length = 1.0 / length_squared.sqrt();
    Ok([
        components[0] * inverse_length,
        components[1] * inverse_length,
        components[2] * inverse_length,
    ])
}

fn pbr_dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn pbr_clamp_roughness(roughness: f64) -> f64 {
    roughness.clamp(f64::from(PBR_MIN_ROUGHNESS), f64::from(PBR_MAX_ROUGHNESS))
}

fn ggx_distribution_f64(n_dot_h: f64, roughness: f64) -> f64 {
    let n = n_dot_h.clamp(0.0, 1.0);
    let roughness = pbr_clamp_roughness(roughness);
    let alpha = roughness * roughness;
    let alpha_squared = alpha * alpha;
    let denominator = n * n * (alpha_squared - 1.0) + 1.0;
    alpha_squared / (std::f64::consts::PI * denominator * denominator).max(1e-20)
}

fn geometry_smith_f64(n_dot_v: f64, n_dot_l: f64, roughness: f64) -> f64 {
    let nv = n_dot_v.clamp(0.0, 1.0);
    let nl = n_dot_l.clamp(0.0, 1.0);
    if nv <= 0.0 || nl <= 0.0 {
        return 0.0;
    }
    let r = pbr_clamp_roughness(roughness);
    let k = (r + 1.0) * (r + 1.0) / 8.0;
    let gv = nv / (nv * (1.0 - k) + k);
    let gl = nl / (nl * (1.0 - k) + k);
    gv * gl
}

fn fresnel_schlick_f64(cos_theta: f64, f0: [f64; 3]) -> [f64; 3] {
    let x = 1.0 - cos_theta.clamp(0.0, 1.0);
    let x2 = x * x;
    let x5 = x2 * x2 * x;
    [
        f0[0] + (1.0 - f0[0]) * x5,
        f0[1] + (1.0 - f0[1]) * x5,
        f0[2] + (1.0 - f0[2]) * x5,
    ]
}

/// GGX/Trowbridge-Reitz normal distribution function `D`.
///
/// `n_dot_h` is clamped to `[0, 1]` and `roughness` to
/// `[PBR_MIN_ROUGHNESS, PBR_MAX_ROUGHNESS]`; non-finite inputs are rejected with
/// [`PbrMaterialError::NonFinite`]. Computed in `f64` and returned as `f32`.
pub fn distribution_ggx(n_dot_h: f32, roughness: f32) -> Result<f32, PbrMaterialError> {
    let n_dot_h = pbr_finite_scalar("n_dot_h", n_dot_h)?;
    let roughness = pbr_finite_scalar("roughness", roughness)?;
    pbr_finite_output("distribution_ggx", ggx_distribution_f64(n_dot_h, roughness))
}

/// Smith geometry term with Schlick-GGX remapping for direct lighting.
///
/// Returns `0` when either `n_dot_v <= 0` or `n_dot_l <= 0`. Dots are clamped to `[0, 1]`,
/// `roughness` is clamped to `[PBR_MIN_ROUGHNESS, PBR_MAX_ROUGHNESS]`, and non-finite inputs
/// are rejected.
pub fn geometry_smith_schlick_ggx(
    n_dot_v: f32,
    n_dot_l: f32,
    roughness: f32,
) -> Result<f32, PbrMaterialError> {
    let n_dot_v = pbr_finite_scalar("n_dot_v", n_dot_v)?;
    let n_dot_l = pbr_finite_scalar("n_dot_l", n_dot_l)?;
    let roughness = pbr_finite_scalar("roughness", roughness)?;
    pbr_finite_output(
        "geometry_smith_schlick_ggx",
        geometry_smith_f64(n_dot_v, n_dot_l, roughness),
    )
}

/// Fresnel-Schlick reflectance for a scalar `cos_theta` and RGB `f0`.
///
/// `cos_theta` is clamped to `[0, 1]` and `f0` components are clamped to `[0, 1]`. Non-finite
/// inputs are rejected. At grazing incidence (`cos_theta = 0`) the result is `1` per channel;
/// at normal incidence (`cos_theta = 1`) it is `f0`.
pub fn fresnel_schlick(cos_theta: f32, f0: [f32; 3]) -> Result<[f32; 3], PbrMaterialError> {
    let cos_theta = pbr_finite_scalar("cos_theta", cos_theta)?;
    let mut f0_components = [0.0_f64; 3];
    for ((slot, raw), field) in f0_components
        .iter_mut()
        .zip(f0.iter())
        .zip(PBR_F0_FIELDS.iter().copied())
    {
        let value = pbr_finite_scalar(field, *raw)?;
        *slot = value.clamp(0.0, 1.0);
    }
    let result = fresnel_schlick_f64(cos_theta, f0_components);
    Ok([
        pbr_finite_output(PBR_F0_FIELDS[0], result[0])?,
        pbr_finite_output(PBR_F0_FIELDS[1], result[1])?,
        pbr_finite_output(PBR_F0_FIELDS[2], result[2])?,
    ])
}

/// CPU reference direct-light metallic-roughness BRDF (Cook-Torrance + Lambert).
///
/// Evaluates a single directional light against a surface:
///
/// * `f0 = mix(vec3(PBR_DIELECTRIC_F0), base_color.rgb, metallic)`
/// * `specular = D_GGX * G_Smith * F_Schlick / max(4 * n·v * n·l, 1e-4)`
/// * `diffuse = (1 - F) * (1 - metallic) * base_color.rgb / PI`
/// * `Lo = (diffuse + specular) * light_color * max(n·l, 0)`
///
/// Direction vectors are normalized; zero-length or non-finite directions are typed errors.
/// `base_color` channels are clamped to `[0, 1]`, `metallic` to `[0, 1]`, `roughness` to
/// `[PBR_MIN_ROUGHNESS, PBR_MAX_ROUGHNESS]`, and `light_color` components to `>= 0`. When
/// `n·l <= 0`, `n·v <= 0`, or `l + v` is degenerate the result is `[0, 0, 0]`. All arithmetic
/// runs in `f64` for deterministic cross-platform parity with the GLSL shader.
pub fn pbr_direct_light(
    light_dir: [f32; 3],
    view_dir: [f32; 3],
    normal: [f32; 3],
    base_color: [f32; 4],
    metallic: f32,
    roughness: f32,
    light_color: [f32; 3],
) -> Result<[f32; 3], PbrMaterialError> {
    let l = pbr_normalize3("light_dir", light_dir)?;
    let v = pbr_normalize3("view_dir", view_dir)?;
    let n = pbr_normalize3("normal", normal)?;

    let mut albedo = [0.0_f64; 3];
    for (index, (raw, field)) in base_color
        .iter()
        .zip(PBR_BASE_COLOR_FIELDS.iter().copied())
        .enumerate()
    {
        let value = pbr_finite_scalar(field, *raw)?.clamp(0.0, 1.0);
        if let Some(slot) = albedo.get_mut(index) {
            *slot = value;
        }
    }
    let metallic = pbr_finite_scalar("metallic", metallic)?.clamp(0.0, 1.0);
    let roughness = pbr_clamp_roughness(pbr_finite_scalar("roughness", roughness)?);
    let mut radiance = [0.0_f64; 3];
    for ((slot, raw), field) in radiance
        .iter_mut()
        .zip(light_color.iter())
        .zip(PBR_LIGHT_COLOR_FIELDS.iter().copied())
    {
        *slot = pbr_finite_scalar(field, *raw)?.max(0.0);
    }

    let n_dot_l = pbr_dot3(n, l);
    if n_dot_l <= 0.0 {
        return Ok([0.0, 0.0, 0.0]);
    }
    let n_dot_v = pbr_dot3(n, v);
    if n_dot_v <= 0.0 {
        return Ok([0.0, 0.0, 0.0]);
    }
    let half_sum = [l[0] + v[0], l[1] + v[1], l[2] + v[2]];
    let half_length_squared =
        half_sum[0] * half_sum[0] + half_sum[1] * half_sum[1] + half_sum[2] * half_sum[2];
    if !half_length_squared.is_finite() || half_length_squared <= 1e-24 {
        return Ok([0.0, 0.0, 0.0]);
    }
    let inverse_half = 1.0 / half_length_squared.sqrt();
    let h = [
        half_sum[0] * inverse_half,
        half_sum[1] * inverse_half,
        half_sum[2] * inverse_half,
    ];
    let n_dot_h = pbr_dot3(n, h).max(0.0);
    let v_dot_h = pbr_dot3(v, h).max(0.0);

    let f0 = [
        f64::from(PBR_DIELECTRIC_F0) + (albedo[0] - f64::from(PBR_DIELECTRIC_F0)) * metallic,
        f64::from(PBR_DIELECTRIC_F0) + (albedo[1] - f64::from(PBR_DIELECTRIC_F0)) * metallic,
        f64::from(PBR_DIELECTRIC_F0) + (albedo[2] - f64::from(PBR_DIELECTRIC_F0)) * metallic,
    ];
    let distribution = ggx_distribution_f64(n_dot_h, roughness);
    let geometry = geometry_smith_f64(n_dot_v, n_dot_l, roughness);
    let fresnel = fresnel_schlick_f64(v_dot_h, f0);
    let specular_scale = distribution * geometry / (4.0 * n_dot_v * n_dot_l).max(1e-4);
    let mut output = [0.0_f32; 3];
    for (index, slot) in output.iter_mut().enumerate() {
        let diffuse =
            (1.0 - fresnel[index]) * (1.0 - metallic) * albedo[index] / std::f64::consts::PI;
        let specular = fresnel[index] * specular_scale;
        let value = (diffuse + specular) * radiance[index] * n_dot_l;
        if !value.is_finite() || value < 0.0 {
            return Err(PbrMaterialError::NonFinite {
                field: "pbr_direct_light",
            });
        }
        *slot = pbr_finite_output("pbr_direct_light", value)?;
    }
    Ok(output)
}

/// Alias of [`pbr_direct_light`] kept for the shader-style name used in documentation/tests.
pub fn pbr_brdf(
    light_dir: [f32; 3],
    view_dir: [f32; 3],
    normal: [f32; 3],
    base_color: [f32; 4],
    metallic: f32,
    roughness: f32,
    light_color: [f32; 3],
) -> Result<[f32; 3], PbrMaterialError> {
    pbr_direct_light(
        light_dir,
        view_dir,
        normal,
        base_color,
        metallic,
        roughness,
        light_color,
    )
}

/// Canonical OGON format identifier for the material library index.
pub const MATERIAL_LIBRARY_OGON_FORMAT: &str = "3tone.material.library";
/// Canonical OGON schema version for the material library index.
pub const MATERIAL_LIBRARY_OGON_SCHEMA: &str = "1";
/// File name of the material library index inside `assets/materials/`.
pub const MATERIAL_LIBRARY_INDEX_FILE: &str = "library.ogon";
/// Maximum number of material files scanned from one materials directory.
pub const MAX_MATERIAL_LIBRARY_FILES: usize = 4096;
/// Maximum accepted material file size in bytes during library scan/load/save.
pub const MAX_MATERIAL_FILE_BYTES: u64 = MAX_OGON_BYTES as u64;
/// Maximum accepted material library index OGON size in bytes.
pub const MAX_MATERIAL_LIBRARY_INDEX_BYTES: usize = 4 * 1024 * 1024;

const MATERIAL_FILE_EXTENSION: &str = "ogon";
const LIBRARY_OGON_NODE_TYPE: &str = "MaterialLibrary";
const LIBRARY_OGON_NODE_ID: &str = "library";
const LIBRARY_OGON_ROOT_KEYS: [&str; 2] = ["entries", "schema"];
const LIBRARY_ENTRY_KEYS: [&str; 5] = ["description", "hash", "name", "relative_path", "size"];

/// Typed errors produced by material library scan/load/save/remove/index operations.
#[derive(Clone, Debug)]
pub enum MaterialLibraryError {
    /// Filesystem I/O failed for a library path.
    Io {
        /// Path involved in the operation.
        path: PathBuf,
        /// Short action name (`read_dir`, `read`, `write`, `rename`, `remove`, ...).
        action: &'static str,
        /// OS error kind.
        kind: io::ErrorKind,
        /// OS error message.
        message: String,
    },
    /// Project root is missing, not a directory, or invalid.
    InvalidProjectRoot(String),
    /// The materials directory path exists but is not a directory.
    NotADirectory(PathBuf),
    /// A materials directory contains too many `.ogon` material files.
    TooManyFiles {
        /// Observed file count.
        count: usize,
        /// Configured limit.
        limit: usize,
    },
    /// A material file exceeds the configured byte limit.
    FileTooLarge {
        /// File path.
        path: PathBuf,
        /// Observed size.
        size: u64,
        /// Configured limit.
        limit: u64,
    },
    /// A path/name is unsafe or outside the expected materials directory.
    InvalidPath(String),
    /// Two material files declare the same material name.
    DuplicateName {
        /// Conflicting material name.
        name: String,
        /// First relative path.
        first: String,
        /// Second relative path.
        second: String,
    },
    /// Requested material name is not present in the library.
    MissingMaterial(String),
    /// A material file or material payload is invalid.
    Material {
        /// File path when the error came from a file.
        path: Option<PathBuf>,
        /// Underlying material error.
        source: MaterialError,
    },
    /// The library index document is structurally invalid.
    InvalidIndex(String),
    /// The library index OGON metadata `format` is not [`MATERIAL_LIBRARY_OGON_FORMAT`].
    UnsupportedIndexFormat(String),
    /// The library index OGON metadata `schema` is not [`MATERIAL_LIBRARY_OGON_SCHEMA`].
    UnsupportedIndexSchema(String),
    /// JSON input was supplied to an OGON-only library index entry point.
    JsonNotAllowed,
    /// A library index OGON source or serialized output exceeds [`MAX_MATERIAL_LIBRARY_INDEX_BYTES`].
    OgonTooLarge {
        /// Observed payload size.
        size: usize,
        /// Configured limit.
        limit: usize,
    },
    /// The shared OGON parser, writer, or document model rejected the index.
    Ogon(OgonError),
}

impl fmt::Display for MaterialLibraryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io {
                path,
                action,
                kind,
                message,
            } => write!(
                f,
                "material library I/O error during {action} for '{}': {kind:?}: {message}",
                path.display()
            ),
            Self::InvalidProjectRoot(message) => {
                write!(f, "invalid material library project root: {message}")
            }
            Self::NotADirectory(path) => write!(
                f,
                "material library path is not a directory: '{}'",
                path.display()
            ),
            Self::TooManyFiles { count, limit } => write!(
                f,
                "material library file count {count} exceeds maximum {limit}"
            ),
            Self::FileTooLarge { path, size, limit } => write!(
                f,
                "material file '{}' size {size} exceeds maximum {limit} bytes",
                path.display()
            ),
            Self::InvalidPath(message) => write!(f, "invalid material library path: {message}"),
            Self::DuplicateName {
                name,
                first,
                second,
            } => write!(
                f,
                "duplicate material name '{name}' in '{first}' and '{second}'"
            ),
            Self::MissingMaterial(name) => write!(f, "material '{name}' is not in the library"),
            Self::Material {
                path: Some(path),
                source,
            } => {
                write!(f, "material library file '{}': {source}", path.display())
            }
            Self::Material { path: None, source } => write!(f, "material library error: {source}"),
            Self::InvalidIndex(message) => write!(f, "invalid material library index: {message}"),
            Self::UnsupportedIndexFormat(format) => {
                write!(f, "unsupported material library index format '{format}'")
            }
            Self::UnsupportedIndexSchema(schema) => {
                write!(f, "unsupported material library index schema '{schema}'")
            }
            Self::JsonNotAllowed => {
                f.write_str("JSON is not accepted by the material library index OGON codec")
            }
            Self::OgonTooLarge { size, limit } => write!(
                f,
                "material library index OGON payload of {size} bytes exceeds the {limit}-byte limit"
            ),
            Self::Ogon(error) => write!(f, "material library index OGON error: {error}"),
        }
    }
}

impl std::error::Error for MaterialLibraryError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Material { source, .. } => Some(source),
            Self::Ogon(error) => Some(error),
            _ => None,
        }
    }
}

impl From<OgonError> for MaterialLibraryError {
    fn from(error: OgonError) -> Self {
        Self::Ogon(error)
    }
}

/// One indexed material file from `assets/materials/`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MaterialLibraryEntry {
    /// Material name from [`MaterialDesc::name`].
    pub name: String,
    /// Project-relative path using forward slashes, e.g. `assets/materials/wood.material.ogon`.
    pub relative_path: String,
    /// Deterministic content hash (`fnv1a64:<16 lowercase hex chars>`).
    pub hash: String,
    /// Material file size in bytes.
    pub size: u64,
    /// Optional human description (not provided by `MaterialDesc`; preserved by index round-trip).
    pub description: Option<String>,
}

/// Deterministic in-memory index of project materials.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct MaterialLibrary {
    materials: BTreeMap<String, MaterialLibraryEntry>,
}

impl MaterialLibrary {
    /// Creates an empty material library.
    #[must_use]
    pub fn new() -> Self {
        Self {
            materials: BTreeMap::new(),
        }
    }

    /// Returns the number of indexed materials.
    #[must_use]
    pub fn len(&self) -> usize {
        self.materials.len()
    }

    /// Returns `true` when no materials are indexed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.materials.is_empty()
    }

    /// Returns an indexed entry by material name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&MaterialLibraryEntry> {
        self.materials.get(name)
    }

    /// Returns material names in deterministic sorted order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.materials.keys().map(String::as_str)
    }

    /// Returns indexed entries in deterministic sorted name order.
    pub fn entries(&self) -> impl Iterator<Item = &MaterialLibraryEntry> {
        self.materials.values()
    }

    /// Validates library entries for name/path/size/hash/limit invariants and duplicate names.
    pub fn validate_library(&self) -> Result<(), MaterialLibraryError> {
        if self.materials.len() > MAX_MATERIAL_LIBRARY_FILES {
            return Err(MaterialLibraryError::TooManyFiles {
                count: self.materials.len(),
                limit: MAX_MATERIAL_LIBRARY_FILES,
            });
        }
        let mut seen_paths: BTreeSet<String> = BTreeSet::new();
        for (name, entry) in &self.materials {
            validate_library_material_name(name)
                .map_err(|source| MaterialLibraryError::Material { path: None, source })?;
            if &entry.name != name {
                return Err(MaterialLibraryError::InvalidIndex(format!(
                    "library key '{name}' does not match entry name '{}'",
                    entry.name
                )));
            }
            validate_library_material_name(&entry.name)
                .map_err(|source| MaterialLibraryError::Material { path: None, source })?;
            validate_relative_material_path(&entry.relative_path)?;
            if !seen_paths.insert(entry.relative_path.clone()) {
                return Err(MaterialLibraryError::InvalidIndex(format!(
                    "duplicate relative_path '{}' in material library index",
                    entry.relative_path
                )));
            }
            validate_content_hash(&entry.hash)?;
            if entry.size > MAX_MATERIAL_FILE_BYTES {
                return Err(MaterialLibraryError::FileTooLarge {
                    path: PathBuf::from(&entry.relative_path),
                    size: entry.size,
                    limit: MAX_MATERIAL_FILE_BYTES,
                });
            }
            if let Some(description) = &entry.description {
                if description.len() > MAX_NAME_LEN {
                    return Err(MaterialLibraryError::InvalidIndex(format!(
                        "description for '{}' exceeds {MAX_NAME_LEN} bytes",
                        entry.name
                    )));
                }
            }
        }
        Ok(())
    }

    /// Scans `<project_root>/assets/materials` for `.ogon` material files.
    ///
    /// Missing `assets/materials` directory is treated as an empty library.
    /// The library index file `library.ogon` is ignored. Results are deterministic
    /// (sorted by material name) and duplicate names are rejected as an error.
    pub fn scan_materials_dir(project_root: &Path) -> Result<Self, MaterialLibraryError> {
        validate_project_root(project_root)?;
        let materials_dir = project_root.join("assets").join("materials");
        if !materials_dir.exists() {
            return Ok(Self::new());
        }
        validate_materials_directory(&materials_dir)?;
        let files = collect_material_files(&materials_dir)?;

        let mut materials: BTreeMap<String, MaterialLibraryEntry> = BTreeMap::new();
        for path in files {
            let entry = load_library_material_entry(&path)?;
            if let Some(existing) = materials.get(&entry.name) {
                return Err(MaterialLibraryError::DuplicateName {
                    name: entry.name.clone(),
                    first: existing.relative_path.clone(),
                    second: entry.relative_path,
                });
            }
            materials.insert(entry.name.clone(), entry);
        }

        let library = Self { materials };
        library.validate_library()?;
        Ok(library)
    }

    /// Loads a material by name from `<project_root>/assets/materials`.
    pub fn load_material(
        project_root: &Path,
        name: &str,
    ) -> Result<MaterialDesc, MaterialLibraryError> {
        validate_project_root(project_root)?;
        validate_library_material_name(name)
            .map_err(|source| MaterialLibraryError::Material { path: None, source })?;
        let library = Self::scan_materials_dir(project_root)?;
        let entry = library
            .get(name)
            .ok_or_else(|| MaterialLibraryError::MissingMaterial(name.to_owned()))?;
        let path = project_root.join(relative_path_to_native(&entry.relative_path));
        read_material_file(&path)
    }

    /// Saves a material as `<project_root>/assets/materials/<name>.material.ogon` atomically.
    ///
    /// The materials directory is created if missing. Existing file with the same name is
    /// atomically replaced.
    pub fn save_material(
        project_root: &Path,
        material: &MaterialDesc,
    ) -> Result<MaterialLibraryEntry, MaterialLibraryError> {
        validate_project_root(project_root)?;
        material
            .validate()
            .map_err(|source| MaterialLibraryError::Material { path: None, source })?;
        validate_library_material_name(&material.name)
            .map_err(|source| MaterialLibraryError::Material { path: None, source })?;

        let materials_dir = project_root.join("assets").join("materials");
        ensure_directory(&materials_dir)?;

        let file_name = format!("{}.material.ogon", material.name);
        if is_library_index_file_name(&file_name) {
            return Err(MaterialLibraryError::InvalidPath(
                "material file name collides with library index".to_owned(),
            ));
        }
        let relative_path = format!("assets/materials/{file_name}");
        validate_relative_material_path(&relative_path)?;
        let path = materials_dir.join(&file_name);

        let text = material
            .to_ogon_string()
            .map_err(|source| MaterialLibraryError::Material { path: None, source })?;
        let bytes = text.as_bytes();
        let size = bytes.len() as u64;
        if size > MAX_MATERIAL_FILE_BYTES {
            return Err(MaterialLibraryError::FileTooLarge {
                path: path.clone(),
                size,
                limit: MAX_MATERIAL_FILE_BYTES,
            });
        }

        write_file_atomic(&path, bytes)?;

        Ok(MaterialLibraryEntry {
            name: material.name.clone(),
            relative_path,
            hash: crate::asset_pipeline::fnv1a64_hex(bytes),
            size,
            description: None,
        })
    }

    /// Removes a material file by material name after resolving it from a directory scan.
    pub fn remove_material(
        project_root: &Path,
        name: &str,
    ) -> Result<MaterialLibraryEntry, MaterialLibraryError> {
        validate_project_root(project_root)?;
        validate_library_material_name(name)
            .map_err(|source| MaterialLibraryError::Material { path: None, source })?;
        let library = Self::scan_materials_dir(project_root)?;
        let entry = library
            .get(name)
            .ok_or_else(|| MaterialLibraryError::MissingMaterial(name.to_owned()))?
            .clone();
        let path = project_root.join(relative_path_to_native(&entry.relative_path));
        let materials_dir = project_root.join("assets").join("materials");
        ensure_path_within_dir(&materials_dir, &path)?;
        fs::remove_file(&path).map_err(|err| library_io_error(&path, "remove", &err))?;
        Ok(entry)
    }

    /// Serializes the material library index as a deterministic OGON v1 document.
    pub fn to_ogon_string(&self) -> Result<String, MaterialLibraryError> {
        self.validate_library()?;
        let mut document = OgonDocument::new();
        document.metadata.version = Some(OGON_VERSION.to_owned());
        document
            .metadata
            .custom
            .insert("format".to_owned(), MATERIAL_LIBRARY_OGON_FORMAT.to_owned());
        document
            .metadata
            .custom
            .insert("schema".to_owned(), MATERIAL_LIBRARY_OGON_SCHEMA.to_owned());

        let mut entries: Vec<OgonValue> = Vec::with_capacity(self.materials.len());
        for entry in self.materials.values() {
            let mut map = BTreeMap::new();
            map.insert("name".to_owned(), OgonValue::String(entry.name.clone()));
            map.insert(
                "relative_path".to_owned(),
                OgonValue::String(entry.relative_path.clone()),
            );
            map.insert("hash".to_owned(), OgonValue::String(entry.hash.clone()));
            map.insert("size".to_owned(), u64_to_ogon_int(entry.size, "size")?);
            match &entry.description {
                Some(description) => {
                    map.insert(
                        "description".to_owned(),
                        OgonValue::String(description.clone()),
                    );
                }
                None => {
                    map.insert("description".to_owned(), OgonValue::Null);
                }
            }
            entries.push(OgonValue::Object(map));
        }

        let mut node = OgonNode::new(LIBRARY_OGON_NODE_TYPE, LIBRARY_OGON_NODE_ID);
        node.attributes
            .insert("schema".to_owned(), OgonValue::Int(MATERIAL_SCHEMA as i64));
        node.attributes
            .insert("entries".to_owned(), OgonValue::Array(entries));
        document
            .graph
            .add_node(node)
            .map_err(MaterialLibraryError::Ogon)?;

        let text = document.to_ogon().map_err(MaterialLibraryError::Ogon)?;
        if text.len() > MAX_MATERIAL_LIBRARY_INDEX_BYTES {
            return Err(MaterialLibraryError::OgonTooLarge {
                size: text.len(),
                limit: MAX_MATERIAL_LIBRARY_INDEX_BYTES,
            });
        }
        Ok(text)
    }

    /// Parses a material library index from a strict OGON v1 document.
    pub fn from_ogon_str(text: &str) -> Result<Self, MaterialLibraryError> {
        if text.len() > MAX_MATERIAL_LIBRARY_INDEX_BYTES {
            return Err(MaterialLibraryError::OgonTooLarge {
                size: text.len(),
                limit: MAX_MATERIAL_LIBRARY_INDEX_BYTES,
            });
        }
        if json::parse(text).is_ok() {
            return Err(MaterialLibraryError::JsonNotAllowed);
        }
        let document = OgonDocument::parse(text).map_err(MaterialLibraryError::Ogon)?;
        Self::from_ogon_document(&document)
    }

    /// Parses a material library index from an already-parsed OGON document.
    pub fn from_ogon_document(document: &OgonDocument) -> Result<Self, MaterialLibraryError> {
        ensure_library_metadata(&document.metadata)?;
        if !document.schemas.is_empty() {
            return Err(MaterialLibraryError::InvalidIndex(
                "material library index must not contain schemas".to_owned(),
            ));
        }
        if !document.graph.edges.is_empty()
            || !document.graph.data_blocks.is_empty()
            || !document.graph.tables.is_empty()
            || !document.graph.templates.is_empty()
        {
            return Err(MaterialLibraryError::InvalidIndex(
                "material library index must not contain edges, data, tables, or templates"
                    .to_owned(),
            ));
        }
        if document.graph.nodes.len() != 1 {
            return Err(MaterialLibraryError::InvalidIndex(format!(
                "material library index must contain exactly one node, got {}",
                document.graph.nodes.len()
            )));
        }
        let node = document.graph.nodes.first().ok_or_else(|| {
            MaterialLibraryError::InvalidIndex(
                "material library index must contain exactly one node".to_owned(),
            )
        })?;
        if node.type_name != LIBRARY_OGON_NODE_TYPE {
            return Err(MaterialLibraryError::InvalidIndex(format!(
                "material library index node type must be '{LIBRARY_OGON_NODE_TYPE}', got '{}'",
                node.type_name
            )));
        }
        if node.id != LIBRARY_OGON_NODE_ID {
            return Err(MaterialLibraryError::InvalidIndex(format!(
                "material library index node id must be '{LIBRARY_OGON_NODE_ID}', got '{}'",
                node.id
            )));
        }
        if !node.tags.is_empty() {
            return Err(MaterialLibraryError::InvalidIndex(
                "material library index node must not contain tags".to_owned(),
            ));
        }
        ensure_exact_object_keys(&node.attributes, &LIBRARY_OGON_ROOT_KEYS, "library node")?;

        let schema = match node.attributes.get("schema") {
            Some(OgonValue::Int(value)) if *value >= 0 => *value as u64,
            Some(_) => {
                return Err(MaterialLibraryError::InvalidIndex(
                    "library field 'schema' must be a non-negative integer".to_owned(),
                ))
            }
            None => {
                return Err(MaterialLibraryError::InvalidIndex(
                    "library node is missing field 'schema'".to_owned(),
                ))
            }
        };
        if schema != MATERIAL_SCHEMA {
            return Err(MaterialLibraryError::UnsupportedIndexSchema(
                schema.to_string(),
            ));
        }

        let entries_value = node.attributes.get("entries").ok_or_else(|| {
            MaterialLibraryError::InvalidIndex("library node is missing field 'entries'".to_owned())
        })?;
        let materials = parse_library_entries(entries_value)?;

        let library = Self { materials };
        library.validate_library()?;
        Ok(library)
    }
}

fn validate_materials_directory(materials_dir: &Path) -> Result<(), MaterialLibraryError> {
    let metadata = fs::symlink_metadata(materials_dir)
        .map_err(|err| library_io_error(materials_dir, "metadata", &err))?;
    if metadata.file_type().is_symlink() {
        return Err(MaterialLibraryError::InvalidPath(format!(
            "materials directory must not be a symlink: '{}'",
            materials_dir.display()
        )));
    }
    if !metadata.is_dir() {
        return Err(MaterialLibraryError::NotADirectory(
            materials_dir.to_path_buf(),
        ));
    }
    Ok(())
}

fn collect_material_files(materials_dir: &Path) -> Result<Vec<PathBuf>, MaterialLibraryError> {
    let mut files: Vec<PathBuf> = Vec::new();
    let read_dir = fs::read_dir(materials_dir)
        .map_err(|err| library_io_error(materials_dir, "read_dir", &err))?;
    for entry in read_dir {
        let entry = entry.map_err(|err| library_io_error(materials_dir, "read_dir", &err))?;
        let file_name = entry.file_name();
        let Some(file_name_str) = file_name.to_str() else {
            return Err(MaterialLibraryError::InvalidPath(format!(
                "non-UTF-8 file name in '{}'",
                materials_dir.display()
            )));
        };
        if is_library_index_file_name(file_name_str) {
            continue;
        }
        if !has_ogon_extension(file_name_str) {
            continue;
        }
        let path = entry.path();
        let file_meta =
            fs::symlink_metadata(&path).map_err(|err| library_io_error(&path, "metadata", &err))?;
        if file_meta.file_type().is_symlink() {
            return Err(MaterialLibraryError::InvalidPath(format!(
                "material file must not be a symlink: '{}'",
                path.display()
            )));
        }
        if !file_meta.is_file() {
            return Err(MaterialLibraryError::InvalidPath(format!(
                "material path is not a regular file: '{}'",
                path.display()
            )));
        }
        files.push(path);
    }
    files.sort();

    if files.len() > MAX_MATERIAL_LIBRARY_FILES {
        return Err(MaterialLibraryError::TooManyFiles {
            count: files.len(),
            limit: MAX_MATERIAL_LIBRARY_FILES,
        });
    }
    Ok(files)
}

fn load_library_material_entry(path: &Path) -> Result<MaterialLibraryEntry, MaterialLibraryError> {
    let file_meta =
        fs::symlink_metadata(path).map_err(|err| library_io_error(path, "metadata", &err))?;
    let size = file_meta.len();
    if size > MAX_MATERIAL_FILE_BYTES {
        return Err(MaterialLibraryError::FileTooLarge {
            path: path.to_path_buf(),
            size,
            limit: MAX_MATERIAL_FILE_BYTES,
        });
    }
    let bytes = fs::read(path).map_err(|err| library_io_error(path, "read", &err))?;
    let actual_size = bytes.len() as u64;
    if actual_size > MAX_MATERIAL_FILE_BYTES {
        return Err(MaterialLibraryError::FileTooLarge {
            path: path.to_path_buf(),
            size: actual_size,
            limit: MAX_MATERIAL_FILE_BYTES,
        });
    }
    let text = std::str::from_utf8(&bytes).map_err(|_| MaterialLibraryError::Material {
        path: Some(path.to_path_buf()),
        source: MaterialError::InvalidOgon("material file is not valid UTF-8".to_owned()),
    })?;
    let material =
        MaterialDesc::from_ogon_str(text).map_err(|source| MaterialLibraryError::Material {
            path: Some(path.to_path_buf()),
            source,
        })?;
    validate_library_material_name(&material.name).map_err(|source| {
        MaterialLibraryError::Material {
            path: Some(path.to_path_buf()),
            source,
        }
    })?;

    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| {
            MaterialLibraryError::InvalidPath(format!(
                "non-UTF-8 material file name: '{}'",
                path.display()
            ))
        })?;
    let relative_path = format!("assets/materials/{file_name}");
    validate_relative_material_path(&relative_path)?;

    Ok(MaterialLibraryEntry {
        name: material.name.clone(),
        relative_path: relative_path.clone(),
        hash: crate::asset_pipeline::fnv1a64_hex(&bytes),
        size: actual_size,
        description: None,
    })
}

fn parse_library_entries(
    entries_value: &OgonValue,
) -> Result<BTreeMap<String, MaterialLibraryEntry>, MaterialLibraryError> {
    let OgonValue::Array(entries) = entries_value else {
        return Err(MaterialLibraryError::InvalidIndex(
            "library field 'entries' must be an array".to_owned(),
        ));
    };
    if entries.len() > MAX_MATERIAL_LIBRARY_FILES {
        return Err(MaterialLibraryError::TooManyFiles {
            count: entries.len(),
            limit: MAX_MATERIAL_LIBRARY_FILES,
        });
    }

    let mut materials: BTreeMap<String, MaterialLibraryEntry> = BTreeMap::new();
    for (index, value) in entries.iter().enumerate() {
        let OgonValue::Object(object) = value else {
            return Err(MaterialLibraryError::InvalidIndex(format!(
                "library entry {index} must be an object"
            )));
        };
        ensure_exact_object_keys(object, &LIBRARY_ENTRY_KEYS, "library entry")?;

        let name = ogon_string_field(object, "name", "library entry")?;
        validate_library_material_name(&name)
            .map_err(|source| MaterialLibraryError::Material { path: None, source })?;
        let relative_path = ogon_string_field(object, "relative_path", "library entry")?;
        validate_relative_material_path(&relative_path)?;
        let hash = ogon_string_field(object, "hash", "library entry")?;
        validate_content_hash(&hash)?;
        let size = ogon_u64_field(object, "size", "library entry")?;
        if size > MAX_MATERIAL_FILE_BYTES {
            return Err(MaterialLibraryError::FileTooLarge {
                path: PathBuf::from(&relative_path),
                size,
                limit: MAX_MATERIAL_FILE_BYTES,
            });
        }
        let description = match object.get("description") {
            Some(OgonValue::Null) | None => None,
            Some(OgonValue::String(value)) => {
                if value.len() > MAX_NAME_LEN {
                    return Err(MaterialLibraryError::InvalidIndex(format!(
                        "description for '{name}' exceeds {MAX_NAME_LEN} bytes"
                    )));
                }
                Some(value.clone())
            }
            Some(_) => {
                return Err(MaterialLibraryError::InvalidIndex(
                    "library entry field 'description' must be a string or null".to_owned(),
                ))
            }
        };

        let entry = MaterialLibraryEntry {
            name: name.clone(),
            relative_path: relative_path.clone(),
            hash,
            size,
            description,
        };
        if let Some(existing) = materials.get(&name) {
            return Err(MaterialLibraryError::DuplicateName {
                name,
                first: existing.relative_path.clone(),
                second: relative_path,
            });
        }
        materials.insert(name, entry);
    }
    Ok(materials)
}

fn library_io_error(path: &Path, action: &'static str, err: &io::Error) -> MaterialLibraryError {
    MaterialLibraryError::Io {
        path: path.to_path_buf(),
        action,
        kind: err.kind(),
        message: err.to_string(),
    }
}

fn validate_project_root(project_root: &Path) -> Result<(), MaterialLibraryError> {
    if project_root.as_os_str().is_empty() {
        return Err(MaterialLibraryError::InvalidProjectRoot(
            "project root is empty".to_owned(),
        ));
    }
    let metadata = fs::metadata(project_root).map_err(|err| {
        if err.kind() == io::ErrorKind::NotFound {
            MaterialLibraryError::InvalidProjectRoot(format!(
                "project root does not exist: '{}'",
                project_root.display()
            ))
        } else {
            library_io_error(project_root, "metadata", &err)
        }
    })?;
    if !metadata.is_dir() {
        return Err(MaterialLibraryError::InvalidProjectRoot(format!(
            "project root is not a directory: '{}'",
            project_root.display()
        )));
    }
    Ok(())
}

fn ensure_directory(path: &Path) -> Result<(), MaterialLibraryError> {
    if path.exists() {
        let metadata =
            fs::symlink_metadata(path).map_err(|err| library_io_error(path, "metadata", &err))?;
        if metadata.file_type().is_symlink() {
            return Err(MaterialLibraryError::InvalidPath(format!(
                "directory must not be a symlink: '{}'",
                path.display()
            )));
        }
        if !metadata.is_dir() {
            return Err(MaterialLibraryError::NotADirectory(path.to_path_buf()));
        }
        return Ok(());
    }
    fs::create_dir_all(path).map_err(|err| library_io_error(path, "create_dir_all", &err))
}

fn has_ogon_extension(file_name: &str) -> bool {
    Path::new(file_name)
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case(MATERIAL_FILE_EXTENSION))
}

fn is_library_index_file_name(file_name: &str) -> bool {
    file_name.eq_ignore_ascii_case(MATERIAL_LIBRARY_INDEX_FILE)
}

fn validate_library_material_name(name: &str) -> Result<(), MaterialError> {
    validate_material_name(name)?;
    if name == "." || name == ".." {
        return Err(MaterialError::InvalidName(name.to_owned()));
    }
    Ok(())
}

fn validate_relative_material_path(relative_path: &str) -> Result<(), MaterialLibraryError> {
    if relative_path.is_empty() || relative_path.len() > MAX_NAME_LEN * 4 {
        return Err(MaterialLibraryError::InvalidPath(
            "material relative_path is empty or too long".to_owned(),
        ));
    }
    if relative_path.contains('\\') {
        return Err(MaterialLibraryError::InvalidPath(format!(
            "material relative_path must use forward slashes: '{relative_path}'"
        )));
    }
    let path = Path::new(relative_path);
    let mut components = path.components();
    let first = components.next();
    let second = components.next();
    let third = components.next();
    let fourth = components.next();
    match (first, second, third, fourth) {
        (
            Some(Component::Normal(a)),
            Some(Component::Normal(b)),
            Some(Component::Normal(c)),
            None,
        ) => {
            let a = a.to_str().ok_or_else(|| {
                MaterialLibraryError::InvalidPath("non-UTF-8 path component".to_owned())
            })?;
            let b = b.to_str().ok_or_else(|| {
                MaterialLibraryError::InvalidPath("non-UTF-8 path component".to_owned())
            })?;
            let c = c.to_str().ok_or_else(|| {
                MaterialLibraryError::InvalidPath("non-UTF-8 path component".to_owned())
            })?;
            if a != "assets" || b != "materials" {
                return Err(MaterialLibraryError::InvalidPath(format!(
                    "material relative_path must be under assets/materials/: '{relative_path}'"
                )));
            }
            if is_library_index_file_name(c) {
                return Err(MaterialLibraryError::InvalidPath(
                    "material relative_path must not point to the library index".to_owned(),
                ));
            }
            if !has_ogon_extension(c) {
                return Err(MaterialLibraryError::InvalidPath(format!(
                    "material relative_path must point to an .ogon file: '{relative_path}'"
                )));
            }
            if c == "." || c == ".." {
                return Err(MaterialLibraryError::InvalidPath(format!(
                    "material relative_path has invalid file name: '{relative_path}'"
                )));
            }
            Ok(())
        }
        _ => Err(MaterialLibraryError::InvalidPath(format!(
            "material relative_path must be assets/materials/<file>.ogon: '{relative_path}'"
        ))),
    }
}

fn relative_path_to_native(relative_path: &str) -> PathBuf {
    let mut path = PathBuf::new();
    for component in relative_path.split('/') {
        if !component.is_empty() {
            path.push(component);
        }
    }
    path
}

fn ensure_path_within_dir(dir: &Path, path: &Path) -> Result<(), MaterialLibraryError> {
    let dir_canon = dir
        .canonicalize()
        .map_err(|err| library_io_error(dir, "canonicalize", &err))?;
    let path_canon = path
        .canonicalize()
        .map_err(|err| library_io_error(path, "canonicalize", &err))?;
    if !path_canon.starts_with(&dir_canon) {
        return Err(MaterialLibraryError::InvalidPath(format!(
            "path '{}' escapes materials directory '{}'",
            path.display(),
            dir.display()
        )));
    }
    Ok(())
}

fn read_material_file(path: &Path) -> Result<MaterialDesc, MaterialLibraryError> {
    let metadata =
        fs::symlink_metadata(path).map_err(|err| library_io_error(path, "metadata", &err))?;
    if metadata.file_type().is_symlink() {
        return Err(MaterialLibraryError::InvalidPath(format!(
            "material file must not be a symlink: '{}'",
            path.display()
        )));
    }
    if !metadata.is_file() {
        return Err(MaterialLibraryError::InvalidPath(format!(
            "material path is not a regular file: '{}'",
            path.display()
        )));
    }
    if metadata.len() > MAX_MATERIAL_FILE_BYTES {
        return Err(MaterialLibraryError::FileTooLarge {
            path: path.to_path_buf(),
            size: metadata.len(),
            limit: MAX_MATERIAL_FILE_BYTES,
        });
    }
    let bytes = fs::read(path).map_err(|err| library_io_error(path, "read", &err))?;
    if (bytes.len() as u64) > MAX_MATERIAL_FILE_BYTES {
        return Err(MaterialLibraryError::FileTooLarge {
            path: path.to_path_buf(),
            size: bytes.len() as u64,
            limit: MAX_MATERIAL_FILE_BYTES,
        });
    }
    let text = std::str::from_utf8(&bytes).map_err(|_| MaterialLibraryError::Material {
        path: Some(path.to_path_buf()),
        source: MaterialError::InvalidOgon("material file is not valid UTF-8".to_owned()),
    })?;
    MaterialDesc::from_ogon_str(text).map_err(|source| MaterialLibraryError::Material {
        path: Some(path.to_path_buf()),
        source,
    })
}

fn write_file_atomic(path: &Path, bytes: &[u8]) -> Result<(), MaterialLibraryError> {
    let parent = path.parent().ok_or_else(|| {
        MaterialLibraryError::InvalidPath(format!(
            "material path has no parent directory: '{}'",
            path.display()
        ))
    })?;
    ensure_directory(parent)?;

    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| {
            MaterialLibraryError::InvalidPath("material file name is not UTF-8".to_owned())
        })?;
    let temp_name = format!(
        ".{file_name}.tmp-{}-{}",
        std::process::id(),
        unique_counter()
    );
    let temp_path = parent.join(temp_name);

    let write_result = (|| -> Result<(), MaterialLibraryError> {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp_path)
            .map_err(|err| library_io_error(&temp_path, "create", &err))?;
        file.write_all(bytes)
            .map_err(|err| library_io_error(&temp_path, "write", &err))?;
        file.sync_all()
            .map_err(|err| library_io_error(&temp_path, "sync", &err))?;
        drop(file);

        match fs::rename(&temp_path, path) {
            Ok(()) => Ok(()),
            Err(rename_err) => {
                // Windows rename does not replace an existing file atomically.
                if path.exists() {
                    fs::remove_file(path).map_err(|err| library_io_error(path, "remove", &err))?;
                    fs::rename(&temp_path, path)
                        .map_err(|err| library_io_error(&temp_path, "rename", &err))?;
                    Ok(())
                } else {
                    Err(library_io_error(&temp_path, "rename", &rename_err))
                }
            }
        }
    })();

    if write_result.is_err() && temp_path.exists() {
        let _ = fs::remove_file(&temp_path);
    }
    write_result
}

fn unique_counter() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos() as u64);
    nanos ^ (u64::from(std::process::id()) << 32)
}

fn validate_content_hash(value: &str) -> Result<(), MaterialLibraryError> {
    const PREFIX: &str = "fnv1a64:";
    let valid = value.len() == PREFIX.len() + 16
        && value.starts_with(PREFIX)
        && value[PREFIX.len()..]
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase());
    if valid {
        Ok(())
    } else {
        Err(MaterialLibraryError::InvalidIndex(format!(
            "invalid content hash '{value}', expected fnv1a64:<16 lowercase hex chars>"
        )))
    }
}

fn ensure_library_metadata(metadata: &OgonMetadata) -> Result<(), MaterialLibraryError> {
    let version = metadata.version.as_deref().ok_or_else(|| {
        MaterialLibraryError::InvalidIndex("missing required metadata key 'version'".to_owned())
    })?;
    if version != OGON_VERSION {
        return Err(MaterialLibraryError::InvalidIndex(format!(
            "material library index requires OGON version {OGON_VERSION}, got '{version}'"
        )));
    }
    let format = metadata
        .custom
        .get("format")
        .map(String::as_str)
        .ok_or_else(|| {
            MaterialLibraryError::InvalidIndex("missing required metadata key 'format'".to_owned())
        })?;
    if format != MATERIAL_LIBRARY_OGON_FORMAT {
        return Err(MaterialLibraryError::UnsupportedIndexFormat(
            format.to_owned(),
        ));
    }
    let schema = metadata
        .custom
        .get("schema")
        .map(String::as_str)
        .ok_or_else(|| {
            MaterialLibraryError::InvalidIndex("missing required metadata key 'schema'".to_owned())
        })?;
    if schema != MATERIAL_LIBRARY_OGON_SCHEMA {
        return Err(MaterialLibraryError::UnsupportedIndexSchema(
            schema.to_owned(),
        ));
    }
    for key in metadata.custom.keys() {
        if key != "format" && key != "schema" {
            return Err(MaterialLibraryError::InvalidIndex(format!(
                "unknown metadata key '{key}'"
            )));
        }
    }
    if metadata.author.is_some() || metadata.description.is_some() {
        return Err(MaterialLibraryError::InvalidIndex(
            "material library index metadata must not contain author or description".to_owned(),
        ));
    }
    Ok(())
}

fn ensure_exact_object_keys(
    object: &BTreeMap<String, OgonValue>,
    expected: &[&str],
    context: &str,
) -> Result<(), MaterialLibraryError> {
    for key in object.keys() {
        if !expected.iter().any(|candidate| candidate == &key.as_str()) {
            return Err(MaterialLibraryError::InvalidIndex(format!(
                "unknown field '{key}' in {context}"
            )));
        }
    }
    for key in expected {
        if !object.contains_key(*key) {
            return Err(MaterialLibraryError::InvalidIndex(format!(
                "missing field '{key}' in {context}"
            )));
        }
    }
    Ok(())
}

fn ogon_string_field(
    object: &BTreeMap<String, OgonValue>,
    field: &str,
    context: &str,
) -> Result<String, MaterialLibraryError> {
    match object.get(field) {
        Some(OgonValue::String(value)) => Ok(value.clone()),
        Some(_) => Err(MaterialLibraryError::InvalidIndex(format!(
            "{context} field '{field}' must be a string"
        ))),
        None => Err(MaterialLibraryError::InvalidIndex(format!(
            "{context} is missing field '{field}'"
        ))),
    }
}

fn ogon_u64_field(
    object: &BTreeMap<String, OgonValue>,
    field: &str,
    context: &str,
) -> Result<u64, MaterialLibraryError> {
    match object.get(field) {
        Some(OgonValue::Int(value)) if *value >= 0 => Ok(*value as u64),
        Some(_) => Err(MaterialLibraryError::InvalidIndex(format!(
            "{context} field '{field}' must be a non-negative integer"
        ))),
        None => Err(MaterialLibraryError::InvalidIndex(format!(
            "{context} is missing field '{field}'"
        ))),
    }
}

fn u64_to_ogon_int(value: u64, field: &str) -> Result<OgonValue, MaterialLibraryError> {
    if value > i64::MAX as u64 {
        return Err(MaterialLibraryError::InvalidIndex(format!(
            "{field} is out of supported integer range"
        )));
    }
    Ok(OgonValue::Int(value as i64))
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

    fn assert_close(actual: f32, expected: f32, tolerance: f32) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn pbr_default_is_valid_dielectric() {
        let params = PbrMaterialParams::default();
        assert_eq!(params.validate(), Ok(()));
        assert_eq!(params.base_color, [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(params.metallic, 0.0);
        assert!((0.5..=0.6).contains(&params.roughness));
        assert_eq!(params.emissive, [0.0, 0.0, 0.0]);
        assert_eq!(params.normal_scale, None);
        assert_eq!(params.occlusion_strength, None);
        assert_eq!(PBR_DIELECTRIC_F0, 0.04);
        assert!(params.roughness > PBR_MIN_ROUGHNESS && params.roughness < PBR_MAX_ROUGHNESS);
    }

    fn pbr_invalid(params: PbrMaterialParams) -> PbrMaterialError {
        params.validate().unwrap_err()
    }

    #[test]
    fn pbr_validation_accepts_boundaries() {
        let min_params = PbrMaterialParams {
            base_color: [0.0, 0.0, 0.0, 0.0],
            metallic: 0.0,
            roughness: PBR_MIN_ROUGHNESS,
            emissive: [0.0, 0.0, 0.0],
            normal_scale: Some(0.0),
            occlusion_strength: Some(0.0),
        };
        assert_eq!(min_params.validate(), Ok(()));
        let max_params = PbrMaterialParams {
            base_color: [1.0, 1.0, 1.0, 1.0],
            metallic: 1.0,
            roughness: PBR_MAX_ROUGHNESS,
            emissive: [12.5, 0.0, 100.0],
            normal_scale: Some(8.0),
            occlusion_strength: Some(1.0),
        };
        assert_eq!(max_params.validate(), Ok(()));
    }

    #[test]
    fn pbr_validation_rejects_non_finite_fields() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(
                pbr_invalid(PbrMaterialParams {
                    base_color: [1.0, 1.0, bad, 1.0],
                    ..PbrMaterialParams::default()
                }),
                PbrMaterialError::NonFinite {
                    field: "base_color[2]"
                }
            );
            assert_eq!(
                pbr_invalid(PbrMaterialParams {
                    metallic: bad,
                    ..PbrMaterialParams::default()
                }),
                PbrMaterialError::NonFinite { field: "metallic" }
            );
            assert_eq!(
                pbr_invalid(PbrMaterialParams {
                    roughness: bad,
                    ..PbrMaterialParams::default()
                }),
                PbrMaterialError::NonFinite { field: "roughness" }
            );
            assert_eq!(
                pbr_invalid(PbrMaterialParams {
                    emissive: [0.0, bad, 0.0],
                    ..PbrMaterialParams::default()
                }),
                PbrMaterialError::NonFinite {
                    field: "emissive[1]"
                }
            );
            assert_eq!(
                pbr_invalid(PbrMaterialParams {
                    normal_scale: Some(bad),
                    ..PbrMaterialParams::default()
                }),
                PbrMaterialError::NonFinite {
                    field: "normal_scale"
                }
            );
            assert_eq!(
                pbr_invalid(PbrMaterialParams {
                    occlusion_strength: Some(bad),
                    ..PbrMaterialParams::default()
                }),
                PbrMaterialError::NonFinite {
                    field: "occlusion_strength"
                }
            );
        }
    }

    #[test]
    fn pbr_validation_rejects_out_of_range_fields() {
        assert_eq!(
            pbr_invalid(PbrMaterialParams {
                base_color: [-0.01, 1.0, 1.0, 1.0],
                ..PbrMaterialParams::default()
            }),
            PbrMaterialError::BelowMinimum {
                field: "base_color[0]",
                value: -0.01,
                minimum: 0.0
            }
        );
        assert_eq!(
            pbr_invalid(PbrMaterialParams {
                base_color: [1.0, 1.0, 1.0, 1.5],
                ..PbrMaterialParams::default()
            }),
            PbrMaterialError::AboveMaximum {
                field: "base_color[3]",
                value: 1.5,
                maximum: 1.0
            }
        );
        assert!(matches!(
            pbr_invalid(PbrMaterialParams {
                metallic: -0.001,
                ..PbrMaterialParams::default()
            }),
            PbrMaterialError::BelowMinimum {
                field: "metallic",
                ..
            }
        ));
        assert!(matches!(
            pbr_invalid(PbrMaterialParams {
                metallic: 1.0001,
                ..PbrMaterialParams::default()
            }),
            PbrMaterialError::AboveMaximum {
                field: "metallic",
                ..
            }
        ));
        assert_eq!(
            pbr_invalid(PbrMaterialParams {
                roughness: 0.0,
                ..PbrMaterialParams::default()
            }),
            PbrMaterialError::BelowMinimum {
                field: "roughness",
                value: 0.0,
                minimum: PBR_MIN_ROUGHNESS
            }
        );
        assert!(matches!(
            pbr_invalid(PbrMaterialParams {
                roughness: 1.01,
                ..PbrMaterialParams::default()
            }),
            PbrMaterialError::AboveMaximum {
                field: "roughness",
                ..
            }
        ));
    }

    #[test]
    fn pbr_validation_rejects_invalid_optional_and_emissive_fields() {
        assert!(matches!(
            pbr_invalid(PbrMaterialParams {
                emissive: [0.0, 0.0, -1e-4],
                ..PbrMaterialParams::default()
            }),
            PbrMaterialError::BelowMinimum {
                field: "emissive[2]",
                minimum: 0.0,
                ..
            }
        ));
        assert!(matches!(
            pbr_invalid(PbrMaterialParams {
                normal_scale: Some(-0.5),
                ..PbrMaterialParams::default()
            }),
            PbrMaterialError::BelowMinimum {
                field: "normal_scale",
                ..
            }
        ));
        assert!(matches!(
            pbr_invalid(PbrMaterialParams {
                occlusion_strength: Some(1.2),
                ..PbrMaterialParams::default()
            }),
            PbrMaterialError::AboveMaximum {
                field: "occlusion_strength",
                maximum: 1.0,
                ..
            }
        ));
    }

    #[test]
    fn pbr_errors_display_and_implement_std_error() {
        let errors = [
            PbrMaterialError::NonFinite { field: "metallic" },
            PbrMaterialError::BelowMinimum {
                field: "metallic",
                value: -1.0,
                minimum: 0.0,
            },
            PbrMaterialError::AboveMaximum {
                field: "metallic",
                value: 2.0,
                maximum: 1.0,
            },
            PbrMaterialError::DegenerateVector { field: "normal" },
            PbrMaterialError::InvalidParameter {
                name: PBR_UNIFORM_ALBEDO,
                expected: "vec4",
            },
            PbrMaterialError::Material(MaterialError::NonFinite),
        ];
        for error in &errors {
            let text = error.to_string();
            assert!(!text.is_empty());
        }
        let material_error = PbrMaterialError::Material(MaterialError::NonFinite);
        let source: &dyn std::error::Error = &material_error;
        assert!(source.source().is_some());
        let plain: &dyn std::error::Error = &PbrMaterialError::NonFinite { field: "metallic" };
        assert!(plain.source().is_none());
    }

    #[test]
    fn pbr_parameters_bind_to_pbr_shader_reflections() {
        let params = PbrMaterialParams {
            base_color: [0.8, 0.7, 0.6, 1.0],
            metallic: 0.25,
            roughness: 0.4,
            emissive: [0.1, 0.0, 0.3],
            normal_scale: None,
            occlusion_strength: None,
        };
        let parameters = params.to_parameters().unwrap();
        assert_eq!(
            parameters.iter().map(|(name, _)| *name).collect::<Vec<_>>(),
            vec![
                PBR_UNIFORM_ALBEDO,
                PBR_UNIFORM_EMISSIVE,
                PBR_UNIFORM_METALLIC,
                PBR_UNIFORM_ROUGHNESS
            ]
        );
        assert_eq!(parameters[0].1, MaterialValue::Vec4([0.8, 0.7, 0.6, 1.0]));
        assert_eq!(parameters[1].1, MaterialValue::Vec3([0.1, 0.0, 0.3]));
        assert_eq!(parameters[2].1, MaterialValue::Float(0.25));
        assert_eq!(parameters[3].1, MaterialValue::Float(0.4));

        let mut material = MaterialDesc::new("pbr").unwrap();
        material
            .set_value("u_model", MaterialValue::mat4([0.0; 16]).unwrap())
            .unwrap();
        material
            .set_value("u_use_texture", MaterialValue::int(1))
            .unwrap();
        material.set_texture("u_texture", "checker").unwrap();
        params.apply_to(&mut material).unwrap();
        assert!(material.value("u_model").is_some());
        assert_eq!(
            material.value("u_use_texture"),
            Some(&MaterialValue::Int(1))
        );
        assert_eq!(material.texture("u_texture"), Some("checker"));

        for program in [
            crate::shader::standard_material_shader_pbr_lit(true),
            crate::shader::standard_material_shader_pbr_lit_330(true),
        ] {
            let reflection = program.reflect().unwrap();
            assert_eq!(material.validate_against(&reflection), Ok(()));
        }

        let mut untextured = MaterialDesc::new("pbr-untextured").unwrap();
        params.apply_to(&mut untextured).unwrap();
        for program in [
            crate::shader::standard_material_shader_pbr_lit(false),
            crate::shader::standard_material_shader_pbr_lit_330(false),
        ] {
            let reflection = program.reflect().unwrap();
            assert_eq!(untextured.validate_against(&reflection), Ok(()));
        }
    }

    #[test]
    fn pbr_apply_to_is_atomic_on_error() {
        let params = PbrMaterialParams {
            metallic: 0.5,
            roughness: 0.3,
            ..PbrMaterialParams::default()
        };
        let mut material = MaterialDesc::new("full").unwrap();
        for index in 0..MAX_PARAMETERS {
            material
                .set_value(format!("u_p{index}"), MaterialValue::int(index as i32))
                .unwrap();
        }
        let before = material.clone();
        assert_eq!(
            params.apply_to(&mut material),
            Err(PbrMaterialError::Material(
                MaterialError::TooManyParameters {
                    count: MAX_PARAMETERS + 1,
                    limit: MAX_PARAMETERS,
                }
            ))
        );
        assert_eq!(material, before);
        assert_eq!(material.value(PBR_UNIFORM_ALBEDO), None);
        assert_eq!(material.value(PBR_UNIFORM_METALLIC), None);

        let mut target = MaterialDesc::new("unchanged").unwrap();
        target
            .set_value(
                PBR_UNIFORM_ALBEDO,
                MaterialValue::Vec4([0.1, 0.2, 0.3, 1.0]),
            )
            .unwrap();
        let before = target.clone();
        let invalid = PbrMaterialParams {
            roughness: f32::NAN,
            ..PbrMaterialParams::default()
        };
        assert_eq!(
            invalid.apply_to(&mut target),
            Err(PbrMaterialError::NonFinite { field: "roughness" })
        );
        assert_eq!(target, before);
    }

    #[test]
    fn pbr_from_material_desc_roundtrips_and_rejects_mismatches() {
        let params = PbrMaterialParams {
            base_color: [0.3, 0.4, 0.5, 0.9],
            metallic: 0.75,
            roughness: 0.25,
            emissive: [0.0, 0.2, 0.0],
            normal_scale: None,
            occlusion_strength: None,
        };
        let mut material = MaterialDesc::new("roundtrip").unwrap();
        params.apply_to(&mut material).unwrap();
        assert_eq!(PbrMaterialParams::from_material_desc(&material), Ok(params));

        let empty = MaterialDesc::new("empty").unwrap();
        assert_eq!(
            PbrMaterialParams::from_material_desc(&empty),
            Ok(PbrMaterialParams::default())
        );

        let mut wrong_type = MaterialDesc::new("wrong").unwrap();
        wrong_type
            .set_value(PBR_UNIFORM_METALLIC, MaterialValue::vec3([0.0; 3]).unwrap())
            .unwrap();
        assert_eq!(
            PbrMaterialParams::from_material_desc(&wrong_type),
            Err(PbrMaterialError::InvalidParameter {
                name: PBR_UNIFORM_METALLIC,
                expected: "float"
            })
        );

        let mut out_of_range = MaterialDesc::new("range").unwrap();
        out_of_range
            .set_value(PBR_UNIFORM_ROUGHNESS, MaterialValue::float(0.0).unwrap())
            .unwrap();
        assert_eq!(
            PbrMaterialParams::from_material_desc(&out_of_range),
            Err(PbrMaterialError::BelowMinimum {
                field: "roughness",
                value: 0.0,
                minimum: PBR_MIN_ROUGHNESS
            })
        );
    }

    #[test]
    fn pbr_brdf_helpers_cover_ggx_geometry_and_fresnel() {
        // Fresnel: normal incidence returns f0, grazing incidence returns 1.
        let dielectric_f0 = [PBR_DIELECTRIC_F0; 3];
        let at_normal = fresnel_schlick(1.0, dielectric_f0).unwrap();
        for channel in 0..3 {
            assert_close(at_normal[channel], PBR_DIELECTRIC_F0, 1e-6);
        }
        let at_grazing = fresnel_schlick(0.0, dielectric_f0).unwrap();
        for channel in 0..3 {
            assert_close(at_grazing[channel], 1.0, 1e-6);
        }
        let metal_f0 = [0.8, 0.5, 0.2];
        assert_eq!(fresnel_schlick(1.0, metal_f0).unwrap(), metal_f0);
        let grazing_metal = fresnel_schlick(0.0, metal_f0).unwrap();
        for channel in 0..3 {
            assert_close(grazing_metal[channel], 1.0, 1e-6);
        }
        let mid = fresnel_schlick(0.5, dielectric_f0).unwrap();
        assert!(mid[0] > PBR_DIELECTRIC_F0 && mid[0] < 1.0);
        // Clamps: cos outside [0, 1] saturates, f0 above 1 clamps to 1.
        assert_eq!(fresnel_schlick(2.0, dielectric_f0).unwrap(), at_normal);
        assert_eq!(fresnel_schlick(-1.0, dielectric_f0).unwrap(), at_grazing);
        assert_eq!(fresnel_schlick(1.0, [2.0, 2.0, 2.0]).unwrap(), [1.0; 3]);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(
                fresnel_schlick(bad, dielectric_f0),
                Err(PbrMaterialError::NonFinite { field: "cos_theta" })
            );
            assert_eq!(
                fresnel_schlick(0.5, [0.1, bad, 0.2]),
                Err(PbrMaterialError::NonFinite { field: "f0[1]" })
            );
        }

        // GGX: roughness 1 flattens to 1/PI; sharper roughness concentrates the lobe at N=H.
        let flat = distribution_ggx(0.5, 1.0).unwrap();
        assert_close(flat, 1.0 / std::f32::consts::PI, 1e-6);
        assert_close(
            distribution_ggx(0.0, 1.0).unwrap(),
            1.0 / std::f32::consts::PI,
            1e-6,
        );
        let smooth_peak = distribution_ggx(1.0, PBR_MIN_ROUGHNESS).unwrap();
        let rough_peak = distribution_ggx(1.0, 1.0).unwrap();
        assert!(smooth_peak > rough_peak);
        let mut previous = f32::INFINITY;
        for roughness in [0.04_f32, 0.1, 0.3, 0.6, 1.0] {
            let value = distribution_ggx(1.0, roughness).unwrap();
            assert!(value.is_finite() && value > 0.0);
            assert!(value <= previous);
            previous = value;
        }
        // Roughness below the floor clamps to the floor instead of dividing by zero.
        assert_eq!(
            distribution_ggx(1.0, 0.0).unwrap(),
            distribution_ggx(1.0, PBR_MIN_ROUGHNESS).unwrap()
        );
        assert_eq!(
            distribution_ggx(1.0, -5.0).unwrap(),
            distribution_ggx(1.0, PBR_MIN_ROUGHNESS).unwrap()
        );
        assert_eq!(
            distribution_ggx(f32::NAN, 0.5),
            Err(PbrMaterialError::NonFinite { field: "n_dot_h" })
        );
        assert_eq!(
            distribution_ggx(0.5, f32::INFINITY),
            Err(PbrMaterialError::NonFinite { field: "roughness" })
        );

        // Geometry term: zero for non-positive dots, bounded by 1, rougher is darker.
        assert_eq!(geometry_smith_schlick_ggx(0.0, 1.0, 0.5).unwrap(), 0.0);
        assert_eq!(geometry_smith_schlick_ggx(1.0, -0.5, 0.5).unwrap(), 0.0);
        assert_close(
            geometry_smith_schlick_ggx(1.0, 1.0, 0.5).unwrap(),
            1.0,
            1e-6,
        );
        let smooth_g = geometry_smith_schlick_ggx(0.5, 0.5, PBR_MIN_ROUGHNESS).unwrap();
        let rough_g = geometry_smith_schlick_ggx(0.5, 0.5, 1.0).unwrap();
        assert!(smooth_g > rough_g);
        assert!(smooth_g <= 1.0 && rough_g >= 0.0);
        assert_eq!(
            geometry_smith_schlick_ggx(f32::NAN, 0.5, 0.5),
            Err(PbrMaterialError::NonFinite { field: "n_dot_v" })
        );
        assert_eq!(
            geometry_smith_schlick_ggx(0.5, f32::INFINITY, 0.5),
            Err(PbrMaterialError::NonFinite { field: "n_dot_l" })
        );
    }

    #[test]
    fn pbr_direct_light_zero_backface_and_clamps() {
        let normal = [0.0, 1.0, 0.0];
        let view = [0.0, 1.0, 0.0];
        let light = [0.0, 1.0, 0.0];
        let base_color = [1.0, 0.8, 0.6, 1.0];
        let light_color = [1.0, 1.0, 1.0];

        // Zero light produces zero radiance.
        assert_eq!(
            pbr_brdf(light, view, normal, base_color, 0.0, 0.5, [0.0; 3]).unwrap(),
            [0.0; 3]
        );
        // Back-facing light or view gets no direct contribution.
        assert_eq!(
            pbr_brdf(
                [0.0, -1.0, 0.0],
                view,
                normal,
                base_color,
                0.0,
                0.5,
                light_color
            )
            .unwrap(),
            [0.0; 3]
        );
        assert_eq!(
            pbr_brdf(
                light,
                [0.0, -1.0, 0.0],
                normal,
                base_color,
                0.0,
                0.5,
                light_color
            )
            .unwrap(),
            [0.0; 3]
        );
    }

    #[test]
    fn pbr_direct_light_energy_roughness_and_scaling() {
        let normal = [0.0, 1.0, 0.0];
        let view = [0.0, 1.0, 0.0];
        let light = [0.0, 1.0, 0.0];
        let base_color = [1.0, 0.8, 0.6, 1.0];
        let light_color = [1.0, 1.0, 1.0];
        // Metallic surfaces have no diffuse term and a higher colored specular than dielectrics.
        let metal = pbr_brdf(light, view, normal, base_color, 1.0, 0.25, light_color).unwrap();
        let dielectric = pbr_brdf(light, view, normal, base_color, 0.0, 0.25, light_color).unwrap();
        for value in metal.iter().chain(dielectric.iter()) {
            assert!(value.is_finite() && *value >= 0.0);
        }
        assert!(metal[0] > dielectric[0]);
        assert!(metal[0] > metal[2]);

        // Roughness monotonicity at the aligned peak (Fresnel/Schlick geometry stay identical).
        let smooth = pbr_brdf(light, view, normal, base_color, 1.0, 0.05, light_color).unwrap();
        let rough = pbr_brdf(light, view, normal, base_color, 1.0, 1.0, light_color).unwrap();
        assert!(smooth[0] > rough[0]);

        // Light color scaling is linear.
        let scaled = pbr_brdf(light, view, normal, base_color, 0.4, 0.6, [2.0, 0.5, 0.25]).unwrap();
        let unit = pbr_brdf(
            light,
            view,
            normal,
            base_color,
            0.4,
            0.6,
            [1.0, 0.25, 0.125],
        )
        .unwrap();
        for channel in 0..3 {
            assert_close(scaled[channel], unit[channel] * 2.0, 1e-5);
        }

        // Deterministic and f64-computed: repeated calls are bit-identical.
        assert_eq!(
            scaled,
            pbr_brdf(light, view, normal, base_color, 0.4, 0.6, [2.0, 0.5, 0.25]).unwrap()
        );

        // Opposite light/view directions make l + v degenerate and return no light.
        assert_eq!(
            pbr_brdf(
                light,
                [0.0, -1.0, 0.0],
                normal,
                base_color,
                0.0,
                0.5,
                light_color
            )
            .unwrap(),
            [0.0; 3]
        );

        // Negative light color clamps to zero; negative base color clamps to zero.
        assert_eq!(
            pbr_brdf(
                light,
                view,
                normal,
                base_color,
                0.0,
                0.5,
                [-1.0, -1.0, -1.0]
            )
            .unwrap(),
            [0.0; 3]
        );
        assert_eq!(
            pbr_brdf(
                [1.0, 0.0, 0.0],
                view,
                normal,
                [-1.0, -1.0, -1.0, 1.0],
                0.0,
                0.5,
                light_color
            )
            .unwrap(),
            [0.0; 3]
        );
    }

    fn pbr_non_finite(result: Result<[f32; 3], PbrMaterialError>, field: &'static str) {
        assert_eq!(result, Err(PbrMaterialError::NonFinite { field }));
    }

    #[test]
    fn pbr_direct_light_rejects_non_finite_and_degenerate_inputs() {
        let normal = [0.0, 1.0, 0.0];
        let view = [0.0, 1.0, 0.0];
        let light = [0.0, 1.0, 0.0];
        let base_color = [1.0, 0.8, 0.6, 1.0];
        let light_color = [1.0, 1.0, 1.0];
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            pbr_non_finite(
                pbr_brdf(
                    [bad, 1.0, 0.0],
                    view,
                    normal,
                    base_color,
                    0.0,
                    0.5,
                    light_color,
                ),
                "light_dir",
            );
            pbr_non_finite(
                pbr_brdf(
                    light,
                    [0.0, bad, 0.0],
                    normal,
                    base_color,
                    0.0,
                    0.5,
                    light_color,
                ),
                "view_dir",
            );
            pbr_non_finite(
                pbr_brdf(
                    light,
                    view,
                    [0.0, bad, 0.0],
                    base_color,
                    0.0,
                    0.5,
                    light_color,
                ),
                "normal",
            );
            pbr_non_finite(
                pbr_brdf(
                    light,
                    view,
                    normal,
                    [bad, 0.0, 0.0, 1.0],
                    0.0,
                    0.5,
                    light_color,
                ),
                "base_color[0]",
            );
            pbr_non_finite(
                pbr_brdf(light, view, normal, base_color, bad, 0.5, light_color),
                "metallic",
            );
            pbr_non_finite(
                pbr_brdf(light, view, normal, base_color, 0.0, bad, light_color),
                "roughness",
            );
            pbr_non_finite(
                pbr_brdf(light, view, normal, base_color, 0.0, 0.5, [0.0, bad, 0.0]),
                "light_color[1]",
            );
        }
        assert_eq!(
            pbr_brdf(
                [0.0, 0.0, 0.0],
                view,
                normal,
                base_color,
                0.0,
                0.5,
                light_color
            ),
            Err(PbrMaterialError::DegenerateVector { field: "light_dir" })
        );
        assert_eq!(
            pbr_brdf(
                light,
                view,
                [0.0, 0.0, 0.0],
                base_color,
                0.0,
                0.5,
                light_color
            ),
            Err(PbrMaterialError::DegenerateVector { field: "normal" })
        );
    }

    fn replace_field(document: &mut JsonValue, key: &str, replacement: JsonValue) {
        let JsonValue::Object(entries) = document else {
            return;
        };
        if let Some((_, value)) = entries.iter_mut().find(|(existing, _)| existing == key) {
            *value = replacement;
        }
    }

    fn minimal_ogon_source(name_literal: &str, parameters: &str, textures: &str) -> String {
        format!(
            "#!ogon version 1.0\n#!format \"3tone.material\"\n#!schema \"1\"\n@Material material (name={name_literal}, parameters={{{parameters}}}, textures={{{textures}}})\n"
        )
    }

    fn fresh_ogon_document(name: &str) -> OgonDocument {
        MaterialDesc::new(name).unwrap().to_ogon_document().unwrap()
    }

    fn material_node_mut(document: &mut OgonDocument) -> &mut OgonNode {
        document.graph.nodes.first_mut().unwrap()
    }

    fn parameter_entry_mut<'a>(
        document: &'a mut OgonDocument,
        name: &str,
    ) -> &'a mut BTreeMap<String, OgonValue> {
        let node = document.graph.nodes.first_mut().unwrap();
        let Some(OgonValue::Object(parameters)) = node.attributes.get_mut("parameters") else {
            panic!("missing parameters object");
        };
        let Some(OgonValue::Object(entry)) = parameters.get_mut(name) else {
            panic!("missing parameter entry {name}");
        };
        entry
    }

    fn assert_float_bits(actual: f32, expected: f32) {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "expected {expected:?}, got {actual:?}"
        );
    }

    fn assert_slice_bits(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (index, (left, right)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(
                left.to_bits(),
                right.to_bits(),
                "component {index}: expected {right:?}, got {left:?}"
            );
        }
    }

    fn assert_value_bits(actual: &MaterialValue, expected: &MaterialValue) {
        match (actual, expected) {
            (MaterialValue::Float(left), MaterialValue::Float(right)) => {
                assert_float_bits(*left, *right);
            }
            (MaterialValue::Vec2(left), MaterialValue::Vec2(right)) => {
                assert_slice_bits(left, right);
            }
            (MaterialValue::Vec3(left), MaterialValue::Vec3(right)) => {
                assert_slice_bits(left, right);
            }
            (MaterialValue::Vec4(left), MaterialValue::Vec4(right)) => {
                assert_slice_bits(left, right);
            }
            (MaterialValue::Mat3(left), MaterialValue::Mat3(right)) => {
                assert_slice_bits(left, right);
            }
            (MaterialValue::Mat4(left), MaterialValue::Mat4(right)) => {
                assert_slice_bits(left, right);
            }
            (MaterialValue::Int(left), MaterialValue::Int(right)) => assert_eq!(left, right),
            (MaterialValue::Bool(left), MaterialValue::Bool(right)) => assert_eq!(left, right),
            (left, right) => panic!("value kind mismatch: {left:?} vs {right:?}"),
        }
    }

    #[test]
    fn ogon_round_trips_all_types_parameters_and_textures() {
        let material = full_material();
        let text = material.to_ogon_string().unwrap();
        assert_eq!(text, material.to_ogon_string().unwrap());
        assert_eq!(text, full_material().to_ogon_string().unwrap());
        assert!(text.starts_with(
            "#!ogon version 1.0\n#!format \"3tone.material\"\n#!schema \"1\"\n@Material material ("
        ));
        assert!(text.ends_with(")\n"));

        let restored = MaterialDesc::from_ogon_str(&text).unwrap();
        assert_eq!(restored, material);
        assert_eq!(restored.to_ogon_string().unwrap(), text);

        let document = material.to_ogon_document().unwrap();
        assert_eq!(
            MaterialDesc::from_ogon_document(&document).unwrap(),
            material
        );
        assert_eq!(document.metadata.version.as_deref(), Some(OGON_VERSION));
        assert_eq!(document.metadata.custom.len(), 2);
        assert_eq!(
            document.metadata.custom.get("format").map(String::as_str),
            Some(MATERIAL_OGON_FORMAT)
        );
        assert_eq!(
            document.metadata.custom.get("schema").map(String::as_str),
            Some(MATERIAL_OGON_SCHEMA)
        );
        assert_eq!(document.graph.nodes.len(), 1);
        let node = document.node_by_id("material").unwrap();
        assert_eq!(node.type_name, "Material");
        assert_eq!(node.id, "material");
        assert!(node.tags.is_empty());
        assert_eq!(node.attributes.len(), 3);
        let attribute_names: Vec<&str> = node.attributes.keys().map(String::as_str).collect();
        assert_eq!(attribute_names, vec!["name", "parameters", "textures"]);
        let parameter_entries = node
            .get_attribute("parameters")
            .unwrap()
            .as_object()
            .unwrap();
        let parameter_names: Vec<&str> = parameter_entries.keys().map(String::as_str).collect();
        assert_eq!(
            parameter_names,
            vec![
                "u_a_float",
                "u_b_vec2",
                "u_c_vec3",
                "u_d_vec4",
                "u_e_int",
                "u_f_bool",
                "u_g_mat3",
                "u_h_mat4"
            ]
        );

        let empty = MaterialDesc::new("empty").unwrap();
        let empty_text = empty.to_ogon_string().unwrap();
        let empty_restored = MaterialDesc::from_ogon_str(&empty_text).unwrap();
        assert_eq!(empty_restored, empty);
        assert!(empty_restored.parameters().is_empty());
        assert!(empty_restored.textures().is_empty());
        assert_eq!(empty_restored.to_ogon_string().unwrap(), empty_text);
        let empty_document = empty.to_ogon_document().unwrap();
        assert_eq!(
            MaterialDesc::from_ogon_document(&empty_document).unwrap(),
            empty
        );
    }

    fn make_precision_material() -> MaterialDesc {
        let mat3 = [
            f32::MAX,
            f32::MIN,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            -0.0,
            0.0,
            0.1,
            1.0 / 3.0,
            -123.456_79,
        ];
        let mat4 = [
            1.0,
            -1.0,
            0.5,
            -0.25,
            1.0 / 7.0,
            1e-30,
            1e30,
            f32::MAX,
            f32::MIN,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            -0.0,
            0.0,
            std::f32::consts::PI,
            -2.718_281_7,
            42.0,
        ];
        let mut material = MaterialDesc::new("precise").unwrap();
        material
            .set_value("u_float", MaterialValue::float(0.1).unwrap())
            .unwrap();
        material
            .set_value(
                "u_vec2",
                MaterialValue::vec2([-0.0, f32::from_bits(1)]).unwrap(),
            )
            .unwrap();
        material
            .set_value(
                "u_vec3",
                MaterialValue::vec3([1.0 / 3.0, f32::MAX, f32::MIN]).unwrap(),
            )
            .unwrap();
        material
            .set_value(
                "u_vec4",
                MaterialValue::vec4([0.0, -0.0, f32::MIN_POSITIVE, 7.0]).unwrap(),
            )
            .unwrap();
        material
            .set_value("u_int_min", MaterialValue::int(i32::MIN))
            .unwrap();
        material
            .set_value("u_int_max", MaterialValue::int(i32::MAX))
            .unwrap();
        material
            .set_value("u_bool_false", MaterialValue::boolean(false))
            .unwrap();
        material
            .set_value("u_bool_true", MaterialValue::boolean(true))
            .unwrap();
        material
            .set_value("u_mat3", MaterialValue::mat3(mat3).unwrap())
            .unwrap();
        material
            .set_value("u_mat4", MaterialValue::mat4(mat4).unwrap())
            .unwrap();
        material.set_texture("u_texture", "checker").unwrap();
        material
    }

    fn assert_precision_ogon_document_shape(material: &MaterialDesc) {
        let document = material.to_ogon_document().unwrap();
        let node = document.node_by_id("material").unwrap();
        let parameters = node
            .get_attribute("parameters")
            .unwrap()
            .as_object()
            .unwrap();
        let float_entry = parameters.get("u_float").unwrap().as_object().unwrap();
        assert_eq!(
            float_entry.get("type"),
            Some(&OgonValue::String("float".to_owned()))
        );
        assert!(matches!(
            float_entry.get("value"),
            Some(OgonValue::Float(value)) if value.is_finite()
        ));
        let int_entry = parameters.get("u_int_min").unwrap().as_object().unwrap();
        assert_eq!(
            int_entry.get("type"),
            Some(&OgonValue::String("int".to_owned()))
        );
        assert_eq!(
            int_entry.get("value"),
            Some(&OgonValue::Int(i64::from(i32::MIN)))
        );
        let bool_entry = parameters.get("u_bool_false").unwrap().as_object().unwrap();
        assert_eq!(
            bool_entry.get("type"),
            Some(&OgonValue::String("bool".to_owned()))
        );
        assert_eq!(bool_entry.get("value"), Some(&OgonValue::Bool(false)));
        let vec2_entry = parameters.get("u_vec2").unwrap().as_object().unwrap();
        let Some(OgonValue::Array(vec2_values)) = vec2_entry.get("value") else {
            panic!("expected vec2 array");
        };
        assert_eq!(vec2_values.len(), 2);
        assert!(vec2_values
            .iter()
            .all(|value| matches!(value, OgonValue::Float(number) if number.is_finite())));
        let mat4_entry = parameters.get("u_mat4").unwrap().as_object().unwrap();
        let Some(OgonValue::Array(mat4_values)) = mat4_entry.get("value") else {
            panic!("expected mat4 array");
        };
        assert_eq!(mat4_values.len(), 16);
        assert!(mat4_values
            .iter()
            .all(|value| matches!(value, OgonValue::Float(_))));
    }

    #[test]
    fn ogon_preserves_float_precision_and_value_types() {
        let material = make_precision_material();
        let text = material.to_ogon_string().unwrap();
        let restored = MaterialDesc::from_ogon_str(&text).unwrap();
        assert_eq!(restored.name(), material.name());
        assert_eq!(restored.textures(), material.textures());
        assert_eq!(restored.parameters().len(), material.parameters().len());
        for (name, expected) in material.parameters() {
            let actual = restored.value(name).unwrap();
            assert_value_bits(actual, expected);
        }
        let Some(MaterialValue::Float(float_value)) = restored.value("u_float") else {
            panic!("expected float parameter");
        };
        assert_float_bits(*float_value, 0.1_f32);
        assert_precision_ogon_document_shape(&material);
    }

    #[test]
    fn ogon_canonical_output_ignores_source_layout_and_accepts_utf8_comments() {
        let mut material = MaterialDesc::new("order").unwrap();
        material.set_value("u_b", MaterialValue::int(2)).unwrap();
        material
            .set_value("u_a", MaterialValue::float(1.5).unwrap())
            .unwrap();
        material.set_texture("u_b_tex", "b_slot").unwrap();
        material.set_texture("u_a_tex", "a_slot").unwrap();

        let canonical = material.to_ogon_string().unwrap();
        assert_eq!(canonical, material.to_ogon_string().unwrap());
        let name_position = canonical.find("name=").unwrap();
        let parameters_position = canonical.find("parameters=").unwrap();
        let textures_position = canonical.find("textures=").unwrap();
        assert!(name_position < parameters_position);
        assert!(parameters_position < textures_position);
        let u_a_position = canonical.find("u_a={").unwrap();
        let u_b_position = canonical.find("u_b={").unwrap();
        assert!(u_a_position < u_b_position);
        let sampler_a_position = canonical.find("u_a_tex=").unwrap();
        let sampler_b_position = canonical.find("u_b_tex=").unwrap();
        assert!(sampler_a_position < sampler_b_position);

        let reordered = "// Комментарий: материал «порядок»\n#!ogon version 1.0\n/* блок UTF-8: ёлка */\n#!format \"3tone.material\"\n#!schema \"1\"\n\n@Material material (textures={u_b_tex=\"b_slot\", u_a_tex=\"a_slot\"}, parameters={u_b={value=2, type=\"int\"}, u_a={value=1.5, type=\"float\"}}, name=\"order\")\n";
        let parsed = MaterialDesc::from_ogon_str(reordered).unwrap();
        assert_eq!(parsed, material);
        assert_eq!(parsed.to_ogon_string().unwrap(), canonical);
    }

    #[test]
    fn ogon_rejects_json_empty_and_broken_input() {
        for json in ["{\"schema\":1,\"name\":\"m\"}", "  [1, 2]", "{}"] {
            assert_eq!(
                MaterialDesc::from_ogon_str(json).unwrap_err(),
                MaterialError::JsonNotAllowed
            );
        }
        for empty in ["", "   \n\t "] {
            assert!(matches!(
                MaterialDesc::from_ogon_str(empty),
                Err(MaterialError::InvalidOgon(_))
            ));
        }
        assert!(matches!(
            MaterialDesc::from_ogon_str("@Material material ("),
            Err(MaterialError::Ogon(_))
        ));
        assert!(MaterialDesc::from_ogon_str("\"material\"").is_err());
    }

    #[test]
    fn ogon_rejects_invalid_metadata_and_text_shape() {
        let valid = MaterialDesc::new("m").unwrap().to_ogon_string().unwrap();
        let wrong_format = valid.replace("3tone.material", "3tone.other");
        assert_eq!(
            MaterialDesc::from_ogon_str(&wrong_format).unwrap_err(),
            MaterialError::UnsupportedOgonFormat("3tone.other".to_owned())
        );
        let wrong_schema = valid.replace("#!schema \"1\"", "#!schema \"2\"");
        assert_eq!(
            MaterialDesc::from_ogon_str(&wrong_schema).unwrap_err(),
            MaterialError::UnsupportedOgonSchema("2".to_owned())
        );
        let missing_format = valid.replace("#!format \"3tone.material\"\n", "");
        assert!(matches!(
            MaterialDesc::from_ogon_str(&missing_format),
            Err(MaterialError::InvalidOgon(_))
        ));
        let missing_schema = valid.replace("#!schema \"1\"\n", "");
        assert!(matches!(
            MaterialDesc::from_ogon_str(&missing_schema),
            Err(MaterialError::InvalidOgon(_))
        ));
        let extra_metadata = format!("{valid}#!extra \"value\"\n");
        assert!(matches!(
            MaterialDesc::from_ogon_str(&extra_metadata),
            Err(MaterialError::InvalidOgon(_))
        ));
        let author = format!("{valid}#!author \"me\"\n");
        assert!(matches!(
            MaterialDesc::from_ogon_str(&author),
            Err(MaterialError::InvalidOgon(_))
        ));
        let wrong_version = valid.replace("#!ogon version 1.0", "#!ogon version 2.0");
        assert!(matches!(
            MaterialDesc::from_ogon_str(&wrong_version),
            Err(MaterialError::Ogon(OgonError::UnsupportedVersion { .. }))
        ));
        let include = format!("{valid}@include \"sub.ogon\"\n");
        assert!(matches!(
            MaterialDesc::from_ogon_str(&include),
            Err(MaterialError::Ogon(OgonError::IncludeNotAllowed { .. }))
        ));
        let extra_node = format!("{valid}@Extra extra\n");
        assert!(matches!(
            MaterialDesc::from_ogon_str(&extra_node),
            Err(MaterialError::InvalidOgon(_))
        ));
    }

    fn assert_invalid_ogon_document(document: &OgonDocument) {
        assert!(matches!(
            MaterialDesc::from_ogon_document(document),
            Err(MaterialError::InvalidOgon(_))
        ));
    }

    #[test]
    fn ogon_rejects_invalid_document_graph_shape() {
        let mut document = fresh_ogon_document("m");
        document.metadata.version = None;
        assert_invalid_ogon_document(&document);
        let mut document = fresh_ogon_document("m");
        document.metadata.description = Some("extra".to_owned());
        assert_invalid_ogon_document(&document);
        let mut document = fresh_ogon_document("m");
        document
            .metadata
            .custom
            .insert("extra".to_owned(), "value".to_owned());
        assert_invalid_ogon_document(&document);
        let mut document = fresh_ogon_document("m");
        document.schemas.nodes.insert(
            "Extra".to_owned(),
            crate::ogon::OgonNodeSchema {
                type_name: "Extra".to_owned(),
                attributes: Vec::new(),
            },
        );
        assert_invalid_ogon_document(&document);
        let mut document = fresh_ogon_document("m");
        document.graph.edges.push(crate::ogon::OgonEdge::directed(
            "edge",
            Vec::new(),
            Vec::new(),
        ));
        assert_invalid_ogon_document(&document);
        let mut document = fresh_ogon_document("m");
        document
            .graph
            .data_blocks
            .insert("extra".to_owned(), OgonValue::Object(BTreeMap::new()));
        assert_invalid_ogon_document(&document);
        let mut document = fresh_ogon_document("m");
        document.graph.tables.insert(
            "t".to_owned(),
            crate::ogon::OgonTable {
                name: "t".to_owned(),
                columns: vec!["c".to_owned()],
                rows: vec![vec![OgonValue::Int(1)]],
            },
        );
        assert_invalid_ogon_document(&document);
        let mut document = fresh_ogon_document("m");
        document.graph.templates.insert(
            "t".to_owned(),
            crate::ogon::OgonTemplate {
                name: "t".to_owned(),
                params: Vec::new(),
                body: String::new(),
            },
        );
        assert_invalid_ogon_document(&document);

        let mut document = fresh_ogon_document("m");
        material_node_mut(&mut document).type_name = "Other".to_owned();
        assert_invalid_ogon_document(&document);
        let mut document = fresh_ogon_document("m");
        material_node_mut(&mut document).id = "other".to_owned();
        assert_invalid_ogon_document(&document);
        let mut document = fresh_ogon_document("m");
        material_node_mut(&mut document).tags.push("tag".to_owned());
        assert_invalid_ogon_document(&document);
        let mut document = fresh_ogon_document("m");
        material_node_mut(&mut document)
            .attributes
            .insert("extra".to_owned(), OgonValue::Int(1));
        assert_invalid_ogon_document(&document);
        let mut document = fresh_ogon_document("m");
        material_node_mut(&mut document).attributes.remove("name");
        assert_invalid_ogon_document(&document);
        let mut document = fresh_ogon_document("m");
        material_node_mut(&mut document)
            .attributes
            .insert("name".to_owned(), OgonValue::Int(1));
        assert_invalid_ogon_document(&document);
        let mut document = fresh_ogon_document("m");
        material_node_mut(&mut document)
            .attributes
            .insert("parameters".to_owned(), OgonValue::Int(1));
        assert_invalid_ogon_document(&document);
        let mut document = fresh_ogon_document("m");
        material_node_mut(&mut document)
            .attributes
            .insert("textures".to_owned(), OgonValue::Int(1));
        assert_invalid_ogon_document(&document);
        let mut document = fresh_ogon_document("m");
        document.graph.nodes.clear();
        assert_invalid_ogon_document(&document);
        let mut document = fresh_ogon_document("m");
        document
            .graph
            .add_node(OgonNode::new("Material", "second"))
            .unwrap();
        assert_invalid_ogon_document(&document);
    }

    #[test]
    fn ogon_rejects_invalid_parameters_and_textures() {
        let source =
            |parameters: &str, textures: &str| minimal_ogon_source("\"m\"", parameters, textures);
        for parameters in [
            "u_a={type=\"int\"}",
            "u_a={value=1}",
            "u_a={type=\"int\", value=1, extra=2}",
            "u_a=1",
            "u_a={type=\"unknown\", value=1}",
            "u_a={type=1, value=1}",
            "u_a={type=\"float\", value=1}",
            "u_a={type=\"vec2\", value=1.0}",
            "u_a={type=\"vec2\", value=[1.0]}",
            "u_a={type=\"vec2\", value=[1.0, 2]}",
            "u_a={type=\"vec3\", value=[1.0, 2, 3.0]}",
            "u_a={type=\"vec4\", value=[1.0, 2.0, 3.0, 4]}",
            "u_a={type=\"mat3\", value=[0.0, 0.0, 0.0]}",
            "u_a={type=\"mat4\", value=[0.0, 0.0, 0.0, 0.0]}",
            "u_a={type=\"int\", value=1.0}",
            "u_a={type=\"bool\", value=1}",
            "u_a={type=\"bool\", value=\"true\"}",
            "u_a={type=\"uint\", value=1}",
        ] {
            let error = MaterialDesc::from_ogon_str(&source(parameters, "")).unwrap_err();
            assert!(
                matches!(error, MaterialError::InvalidOgon(_)),
                "unexpected error for {parameters}: {error:?}"
            );
        }

        for parameters in [
            "u_a={type=\"int\", value=2147483648}",
            "u_a={type=\"int\", value=-2147483649}",
            "u_a={type=\"float\", value=1e40}",
            "u_a={type=\"vec2\", value=[1.0, 1e40]}",
        ] {
            let error = MaterialDesc::from_ogon_str(&source(parameters, "")).unwrap_err();
            assert_eq!(error, MaterialError::NumericOverflow, "{parameters}");
        }
        assert!(
            MaterialDesc::from_ogon_str(&source("u_a={type=\"float\", value=1e400}", "")).is_err()
        );

        for parameters in [
            "\"1bad\"={type=\"int\", value=1}",
            "\"u-x\"={type=\"int\", value=1}",
            "\"имя\"={type=\"int\", value=1}",
        ] {
            let error = MaterialDesc::from_ogon_str(&source(parameters, "")).unwrap_err();
            assert!(
                matches!(error, MaterialError::InvalidIdentifier(_)),
                "unexpected error for {parameters}: {error:?}"
            );
        }
        assert_eq!(
            MaterialDesc::from_ogon_str(&source("", "\"1bad\"=\"slot\"")).unwrap_err(),
            MaterialError::InvalidIdentifier("1bad".to_owned())
        );
        assert!(matches!(
            MaterialDesc::from_ogon_str(&source("", "u_t=5")),
            Err(MaterialError::InvalidOgon(_))
        ));
        assert_eq!(
            MaterialDesc::from_ogon_str(&source("", "u_t=\"bad slot\"")).unwrap_err(),
            MaterialError::InvalidTextureSlot("bad slot".to_owned())
        );

        assert_eq!(
            MaterialDesc::from_ogon_str(&minimal_ogon_source("\"\"", "", "")).unwrap_err(),
            MaterialError::InvalidName(String::new())
        );
        assert_eq!(
            MaterialDesc::from_ogon_str(&minimal_ogon_source("\"bad name\"", "", "")).unwrap_err(),
            MaterialError::InvalidName("bad name".to_owned())
        );
        let cyrillic_error =
            MaterialDesc::from_ogon_str(&minimal_ogon_source("\"имя\"", "", "")).unwrap_err();
        assert_eq!(cyrillic_error, MaterialError::InvalidName("имя".to_owned()));
        assert!(cyrillic_error.to_string().contains("имя"));
        let long_name = "m".repeat(MAX_NAME_LEN + 1);
        let long_name_error =
            MaterialDesc::from_ogon_str(&minimal_ogon_source(&format!("\"{long_name}\""), "", ""))
                .unwrap_err();
        assert_eq!(
            long_name_error,
            MaterialError::NameTooLong {
                name: long_name,
                limit: MAX_NAME_LEN
            }
        );
    }

    #[test]
    fn ogon_rejects_duplicate_and_non_finite_parameter_values() {
        let source =
            |parameters: &str, textures: &str| minimal_ogon_source("\"m\"", parameters, textures);
        let duplicate_parameter = source(
            "u_a={type=\"int\", value=1}, u_a={type=\"int\", value=2}",
            "",
        );
        assert!(matches!(
            MaterialDesc::from_ogon_str(&duplicate_parameter),
            Err(MaterialError::Ogon(OgonError::DuplicateAttribute { .. }))
        ));
        let duplicate_texture = source("", "u_t=\"a\", u_t=\"b\"");
        assert!(matches!(
            MaterialDesc::from_ogon_str(&duplicate_texture),
            Err(MaterialError::Ogon(OgonError::DuplicateAttribute { .. }))
        ));

        let mut document = MaterialDesc::new("m").unwrap();
        document
            .set_value("u_a", MaterialValue::float(0.5).unwrap())
            .unwrap();
        let mut document = document.to_ogon_document().unwrap();
        parameter_entry_mut(&mut document, "u_a")
            .insert("value".to_owned(), OgonValue::Float(f64::NAN));
        assert_eq!(
            MaterialDesc::from_ogon_document(&document),
            Err(MaterialError::NonFinite)
        );

        let mut document = MaterialDesc::new("m").unwrap();
        document
            .set_value("u_a", MaterialValue::float(0.5).unwrap())
            .unwrap();
        let mut document = document.to_ogon_document().unwrap();
        parameter_entry_mut(&mut document, "u_a")
            .insert("value".to_owned(), OgonValue::Float(f64::INFINITY));
        assert_eq!(
            MaterialDesc::from_ogon_document(&document),
            Err(MaterialError::NonFinite)
        );

        let mut document = MaterialDesc::new("m").unwrap();
        document
            .set_value("u_a", MaterialValue::float(0.5).unwrap())
            .unwrap();
        let mut document = document.to_ogon_document().unwrap();
        parameter_entry_mut(&mut document, "u_a")
            .insert("value".to_owned(), OgonValue::Float(1e40));
        assert_eq!(
            MaterialDesc::from_ogon_document(&document),
            Err(MaterialError::NumericOverflow)
        );

        let mut document = fresh_ogon_document("m");
        let node = material_node_mut(&mut document);
        let Some(OgonValue::Object(parameters)) = node.attributes.get_mut("parameters") else {
            panic!("missing parameters object");
        };
        let mut entry = BTreeMap::new();
        entry.insert("type".to_owned(), OgonValue::String("int".to_owned()));
        entry.insert("value".to_owned(), OgonValue::Int(i64::from(i32::MAX) + 1));
        parameters.insert("u_a".to_owned(), OgonValue::Object(entry));
        assert_eq!(
            MaterialDesc::from_ogon_document(&document),
            Err(MaterialError::NumericOverflow)
        );
    }

    #[test]
    fn ogon_enforces_parameter_texture_and_size_limits() {
        let exact_parameters = (0..MAX_PARAMETERS)
            .map(|index| format!("u_p{index}={{type=\"int\", value={index}}}"))
            .collect::<Vec<_>>()
            .join(", ");
        let parsed =
            MaterialDesc::from_ogon_str(&minimal_ogon_source("\"m\"", &exact_parameters, ""))
                .unwrap();
        assert_eq!(parsed.parameters().len(), MAX_PARAMETERS);

        let too_many_parameters = (0..=MAX_PARAMETERS)
            .map(|index| format!("u_p{index}={{type=\"int\", value={index}}}"))
            .collect::<Vec<_>>()
            .join(", ");
        assert_eq!(
            MaterialDesc::from_ogon_str(&minimal_ogon_source("\"m\"", &too_many_parameters, "",))
                .unwrap_err(),
            MaterialError::TooManyParameters {
                count: MAX_PARAMETERS + 1,
                limit: MAX_PARAMETERS
            }
        );

        let exact_textures = (0..MAX_TEXTURES)
            .map(|index| format!("u_t{index}=\"slot{index}\""))
            .collect::<Vec<_>>()
            .join(", ");
        let parsed =
            MaterialDesc::from_ogon_str(&minimal_ogon_source("\"m\"", "", &exact_textures))
                .unwrap();
        assert_eq!(parsed.textures().len(), MAX_TEXTURES);

        let too_many_textures = (0..=MAX_TEXTURES)
            .map(|index| format!("u_t{index}=\"slot{index}\""))
            .collect::<Vec<_>>()
            .join(", ");
        assert_eq!(
            MaterialDesc::from_ogon_str(&minimal_ogon_source("\"m\"", "", &too_many_textures,))
                .unwrap_err(),
            MaterialError::TooManyTextures {
                count: MAX_TEXTURES + 1,
                limit: MAX_TEXTURES
            }
        );

        let base = minimal_ogon_source("\"m\"", "", "");
        let mut padded = base.clone();
        padded.push_str(&" ".repeat(MAX_OGON_BYTES - padded.len()));
        assert_eq!(padded.len(), MAX_OGON_BYTES);
        assert_eq!(MaterialDesc::from_ogon_str(&padded).unwrap().name(), "m");
        padded.push(' ');
        assert_eq!(
            MaterialDesc::from_ogon_str(&padded).unwrap_err(),
            MaterialError::OgonTooLarge {
                size: MAX_OGON_BYTES + 1,
                limit: MAX_OGON_BYTES
            }
        );
        let oversized = " ".repeat(MAX_OGON_BYTES + 1);
        assert_eq!(
            MaterialDesc::from_ogon_str(&oversized).unwrap_err(),
            MaterialError::OgonTooLarge {
                size: MAX_OGON_BYTES + 1,
                limit: MAX_OGON_BYTES
            }
        );
    }

    #[test]
    fn ogon_round_trips_pbr_material_params() {
        let params = PbrMaterialParams {
            base_color: [0.8, 0.7, 0.6, 1.0],
            metallic: 0.25,
            roughness: 0.4,
            emissive: [0.1, 0.0, 0.3],
            normal_scale: None,
            occlusion_strength: None,
        };
        let mut material = MaterialDesc::new("pbr").unwrap();
        params.apply_to(&mut material).unwrap();
        material.set_texture("u_texture", "checker").unwrap();
        let text = material.to_ogon_string().unwrap();
        let restored = MaterialDesc::from_ogon_str(&text).unwrap();
        assert_eq!(restored, material);
        assert_eq!(PbrMaterialParams::from_material_desc(&restored), Ok(params));
        assert_eq!(restored.to_ogon_string().unwrap(), text);
    }

    #[test]
    fn ogon_errors_display_and_chain_sources() {
        let ogon_error = MaterialError::from(OgonError::Graph {
            message: "broken".to_owned(),
        });
        assert_eq!(
            ogon_error,
            MaterialError::Ogon(OgonError::Graph {
                message: "broken".to_owned()
            })
        );
        assert!(ogon_error.to_string().contains("OGON"));
        let dyn_error: &dyn std::error::Error = &ogon_error;
        assert!(dyn_error.source().is_some());

        let json_not_allowed = MaterialError::JsonNotAllowed;
        assert!(json_not_allowed.to_string().contains("JSON"));
        let too_large = MaterialError::OgonTooLarge { size: 10, limit: 4 };
        assert!(too_large.to_string().contains("10"));
        let samples = [
            MaterialError::InvalidOgon("bad".to_owned()),
            MaterialError::UnsupportedOgonFormat("x".to_owned()),
            MaterialError::UnsupportedOgonSchema("2".to_owned()),
            json_not_allowed,
            too_large,
        ];
        for error in samples {
            assert!(!error.to_string().is_empty());
            let dyn_error: &dyn std::error::Error = &error;
            assert!(dyn_error.source().is_none());
        }
    }

    fn temp_test_dir(name: &str) -> std::path::PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "threetone-material-{name}-{}-{nanos}",
            std::process::id()
        ))
    }

    fn cleanup_dir(path: &std::path::Path) {
        if path.exists() {
            std::fs::remove_dir_all(path).unwrap();
        }
    }

    fn sample_material(name: &str) -> MaterialDesc {
        let mut material = MaterialDesc::new(name).unwrap();
        material
            .set_value("u_albedo", MaterialValue::Vec4([1.0, 0.5, 0.25, 1.0]))
            .unwrap();
        material
    }

    #[test]
    fn material_library_scan_missing_dir_is_empty() {
        let root = temp_test_dir("scan-missing");
        std::fs::create_dir_all(&root).unwrap();
        let library = MaterialLibrary::scan_materials_dir(&root).unwrap();
        assert!(library.is_empty());
        assert_eq!(library.len(), 0);
        cleanup_dir(&root);
    }

    #[test]
    fn material_library_save_scan_load_round_trip_and_ignores_index() {
        let root = temp_test_dir("roundtrip");
        let materials_dir = root.join("assets").join("materials");
        std::fs::create_dir_all(&materials_dir).unwrap();

        let mut wood = sample_material("wood");
        wood.set_texture("u_texture", "wood_tex").unwrap();
        let mut metal = sample_material("metal");
        metal
            .set_value("u_roughness", MaterialValue::Float(0.2))
            .unwrap();

        let entry_wood = MaterialLibrary::save_material(&root, &wood).unwrap();
        let entry_metal = MaterialLibrary::save_material(&root, &metal).unwrap();
        assert_eq!(entry_wood.name, "wood");
        assert_eq!(
            entry_wood.relative_path,
            "assets/materials/wood.material.ogon"
        );
        assert!(entry_wood.hash.starts_with("fnv1a64:"));
        assert!(entry_wood.size > 0);

        // Index file must be ignored by scan.
        let index = MaterialLibrary::new().to_ogon_string().unwrap();
        std::fs::write(materials_dir.join("library.ogon"), index).unwrap();
        // Non-.ogon file must be ignored.
        std::fs::write(materials_dir.join("note.txt"), "ignore me").unwrap();

        let library = MaterialLibrary::scan_materials_dir(&root).unwrap();
        let names: Vec<&str> = library.names().collect();
        assert_eq!(names, vec!["metal", "wood"]);
        assert_eq!(library.len(), 2);
        assert_eq!(library.get("wood").unwrap().hash, entry_wood.hash);
        assert_eq!(library.get("metal").unwrap().size, entry_metal.size);

        let loaded = MaterialLibrary::load_material(&root, "wood").unwrap();
        assert_eq!(loaded, wood);
        let loaded_metal = MaterialLibrary::load_material(&root, "metal").unwrap();
        assert_eq!(loaded_metal, metal);
        cleanup_dir(&root);
    }

    #[test]
    fn material_library_duplicate_name_is_rejected() {
        let root = temp_test_dir("duplicate");
        let materials_dir = root.join("assets").join("materials");
        std::fs::create_dir_all(&materials_dir).unwrap();

        let wood = sample_material("wood");
        let text = wood.to_ogon_string().unwrap();
        std::fs::write(materials_dir.join("a.ogon"), &text).unwrap();
        std::fs::write(materials_dir.join("b.ogon"), &text).unwrap();

        let err = MaterialLibrary::scan_materials_dir(&root).unwrap_err();
        match err {
            MaterialLibraryError::DuplicateName { name, .. } => assert_eq!(name, "wood"),
            other => panic!("unexpected error: {other:?}"),
        }
        cleanup_dir(&root);
    }

    #[test]
    fn material_library_broken_json_and_invalid_files_are_rejected() {
        let root = temp_test_dir("broken");
        let materials_dir = root.join("assets").join("materials");
        std::fs::create_dir_all(&materials_dir).unwrap();

        // Broken OGON (not JSON-shaped) must be rejected as an OGON parse/shape error.
        std::fs::write(materials_dir.join("broken.ogon"), "material \"x\" {").unwrap();
        let err = MaterialLibrary::scan_materials_dir(&root).unwrap_err();
        match err {
            MaterialLibraryError::Material {
                path: Some(path),
                source,
            } => {
                assert!(path.ends_with("broken.ogon"));
                assert!(matches!(
                    source,
                    MaterialError::InvalidOgon(_) | MaterialError::Ogon(_)
                ));
            }
            other => panic!("unexpected error: {other:?}"),
        }

        std::fs::remove_file(materials_dir.join("broken.ogon")).unwrap();
        let json = r#"{"schema":1,"name":"wood","parameters":{},"textures":{}}"#;
        std::fs::write(materials_dir.join("json.ogon"), json).unwrap();
        let err = MaterialLibrary::scan_materials_dir(&root).unwrap_err();
        match err {
            MaterialLibraryError::Material {
                source: MaterialError::JsonNotAllowed,
                ..
            } => {}
            other => panic!("unexpected error: {other:?}"),
        }
        cleanup_dir(&root);
    }

    #[test]
    fn material_library_save_atomic_replace_and_remove() {
        let root = temp_test_dir("atomic-remove");
        std::fs::create_dir_all(&root).unwrap();

        let mut material = sample_material("stone");
        let first = MaterialLibrary::save_material(&root, &material).unwrap();
        material
            .set_value("u_roughness", MaterialValue::Float(0.9))
            .unwrap();
        let second = MaterialLibrary::save_material(&root, &material).unwrap();
        assert_eq!(first.relative_path, second.relative_path);
        assert_ne!(first.hash, second.hash);

        let loaded = MaterialLibrary::load_material(&root, "stone").unwrap();
        assert_eq!(loaded, material);

        let removed = MaterialLibrary::remove_material(&root, "stone").unwrap();
        assert_eq!(removed.name, "stone");
        let err = MaterialLibrary::remove_material(&root, "stone").unwrap_err();
        match err {
            MaterialLibraryError::MissingMaterial(name) => assert_eq!(name, "stone"),
            other => panic!("unexpected error: {other:?}"),
        }

        // no temp files left behind
        let materials_dir = root.join("assets").join("materials");
        for entry in std::fs::read_dir(&materials_dir).unwrap() {
            let entry = entry.unwrap();
            let name = entry.file_name().to_string_lossy().to_string();
            assert!(!name.contains(".tmp-"), "leftover temp file: {name}");
        }
        cleanup_dir(&root);
    }

    #[test]
    fn material_library_rejects_invalid_paths_and_names() {
        let root = temp_test_dir("invalid-path");
        std::fs::create_dir_all(&root).unwrap();
        let err = MaterialLibrary::load_material(&root, "../bad").unwrap_err();
        match err {
            MaterialLibraryError::Material {
                source: MaterialError::InvalidName(_),
                ..
            } => {}
            other => panic!("unexpected error: {other:?}"),
        }

        let bad_entry = MaterialLibraryEntry {
            name: "ok".to_owned(),
            relative_path: "assets/other/ok.ogon".to_owned(),
            hash: "fnv1a64:0000000000000000".to_owned(),
            size: 1,
            description: None,
        };
        let mut lib = MaterialLibrary::new();
        lib.materials.insert(bad_entry.name.clone(), bad_entry);
        let err = lib.validate_library().unwrap_err();
        assert!(matches!(err, MaterialLibraryError::InvalidPath(_)));
        cleanup_dir(&root);
    }

    #[test]
    fn material_library_index_ogon_round_trip_and_rejects_json() {
        let mut library = MaterialLibrary::new();
        library.materials.insert(
            "wood".to_owned(),
            MaterialLibraryEntry {
                name: "wood".to_owned(),
                relative_path: "assets/materials/wood.material.ogon".to_owned(),
                hash: "fnv1a64:0123456789abcdef".to_owned(),
                size: 42,
                description: Some("oak".to_owned()),
            },
        );
        library.materials.insert(
            "metal".to_owned(),
            MaterialLibraryEntry {
                name: "metal".to_owned(),
                relative_path: "assets/materials/metal.material.ogon".to_owned(),
                hash: "fnv1a64:abcdef0123456789".to_owned(),
                size: 7,
                description: None,
            },
        );

        let ogon = library.to_ogon_string().unwrap();
        let ogon2 = library.to_ogon_string().unwrap();
        assert_eq!(ogon, ogon2, "index OGON must be deterministic");
        let parsed = MaterialLibrary::from_ogon_str(&ogon).unwrap();
        assert_eq!(parsed, library);

        let json = r#"{"schema":1,"entries":[]}"#;
        let err = MaterialLibrary::from_ogon_str(json).unwrap_err();
        assert!(matches!(err, MaterialLibraryError::JsonNotAllowed));
    }

    #[test]
    fn material_library_index_rejects_invalid_shapes_and_limits() {
        let err = MaterialLibrary::from_ogon_str("not ogon").unwrap_err();
        assert!(matches!(err, MaterialLibraryError::Ogon(_)));

        let mut library = MaterialLibrary::new();
        library.materials.insert(
            "bad".to_owned(),
            MaterialLibraryEntry {
                name: "bad".to_owned(),
                relative_path: "assets/materials/bad.ogon".to_owned(),
                hash: "BADHASH".to_owned(),
                size: 1,
                description: None,
            },
        );
        let err = library.validate_library().unwrap_err();
        assert!(matches!(err, MaterialLibraryError::InvalidIndex(_)));

        let mut too_big = MaterialLibrary::new();
        for i in 0..=MAX_MATERIAL_LIBRARY_FILES {
            let name = format!("m{i}");
            too_big.materials.insert(
                name.clone(),
                MaterialLibraryEntry {
                    name,
                    relative_path: format!("assets/materials/m{i}.material.ogon"),
                    hash: "fnv1a64:0123456789abcdef".to_owned(),
                    size: 1,
                    description: None,
                },
            );
        }
        let err = too_big.validate_library().unwrap_err();
        assert!(matches!(err, MaterialLibraryError::TooManyFiles { .. }));
    }

    #[test]
    fn material_library_load_missing_returns_typed_error() {
        let root = temp_test_dir("missing-load");
        std::fs::create_dir_all(&root).unwrap();
        let err = MaterialLibrary::load_material(&root, "nope").unwrap_err();
        assert!(matches!(err, MaterialLibraryError::MissingMaterial(name) if name == "nope"));
        cleanup_dir(&root);
    }
}
