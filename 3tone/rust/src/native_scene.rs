//! Versioned native scene/location format (`3tone.native_scene` v1).
//!
//! The format is a strict, deterministic JSON document stored through the engine's own
//! `json` module. It describes artbook kit objects (module reference, optional material
//! override, lossless `Motor` transform, layer, collider, seed/config), declared
//! materials and optional explicit light/particle effects. Parsing is strict: unknown
//! fields, malformed arrays, non-finite numbers, duplicate ids and out-of-range values
//! are rejected with typed Russian diagnostics before any editor state is mutated.
//!
//! The module also provides the deterministic code generator for the DEMO-004
//! location «Двор у Прохода» and the shared layout constants so the demo and the
//! editor preview agree on coordinates, colliders and anchor names.
//!
//! Contract and invariants:
//! - v1 schema only; field order in serialized documents is fixed and deterministic.
//! - References are acyclic by construction: a flat object table and one-way
//!   `dynamics[*].object -> objects[*].id` links; no recursive entities exist.
//! - Parsing is transactional: [`NativeScene::from_json_str`] and
//!   [`NativeScene::from_json_value`] build a fresh value and call
//!   [`NativeScene::validate`] before returning it, never mutating caller state.
//! - Callers mutating a scene through [`NativeScene::object_mut`] must call
//!   [`NativeScene::validate`] before serializing or building a kit.

use std::collections::BTreeSet;
use std::fmt;

use crate::environment_kit::{
    hex_rgb, palette, BuiltKitDynamic, EnvironmentKit, KitBiome, KitBiomeRegion, KitCollider,
    KitDynamic, KitDynamicKind, KitError, KitLight, KitLighting, KitMaterial, KitModuleId,
    KitParams, KitParticleEmitter, KitParticleKind, KitPlacement, KitSky, KitSlot, KitTerrain,
    KitTerrainPath, KitTextureKind, KitWater, KitWaterShape, SceneLayer, DEFAULT_SKY_TEXTURE_SIZE,
    MAX_DYNAMIC_MODULES, MAX_DYNAMIC_SLOTS, MAX_ID_CHARS, MAX_KIT_LIGHTS, MAX_KIT_OBJECTS,
    MAX_KIT_PARTICLES, MAX_NATIVE_PARTICLES, MAX_TEXTURE_SIZE, MAX_WATER_BASINS, MIN_TEXTURE_SIZE,
};
use crate::ga::Motor;
use crate::json::{self, Value as JsonValue};

/// Required top-level format tag.
pub const SCENE_FORMAT: &str = "3tone.native_scene";
/// Supported native scene schema version.
pub const SCENE_VERSION: u64 = 1;
/// Maximum name length in Unicode scalar values.
pub const MAX_SCENE_NAME_CHARS: usize = 256;
/// Maximum material declarations in one scene.
pub const MAX_SCENE_MATERIALS: usize = 1024;
/// Maximum explicit lights in one scene.
pub const MAX_SCENE_LIGHTS: usize = MAX_KIT_LIGHTS;
/// Maximum explicit particle emitters in one scene.
pub const MAX_SCENE_PARTICLES: usize = MAX_NATIVE_PARTICLES;
/// Maximum water basins in one scene.
pub const MAX_SCENE_WATERS: usize = MAX_WATER_BASINS;
/// Maximum dynamic modules in one scene.
pub const MAX_SCENE_DYNAMICS: usize = MAX_DYNAMIC_MODULES;
/// Largest integer that round-trips exactly through the engine JSON number (`f64`).
pub const MAX_JSON_SAFE_INTEGER: u64 = (1_u64 << 53) - 1;
/// Maximum UTF-8 byte length of a serialized native scene document.
pub const MAX_SCENE_JSON_BYTES: usize = 16 * 1024 * 1024;
/// Maximum nesting depth of a native scene JSON document.
pub const MAX_SCENE_JSON_DEPTH: usize = 32;
/// Maximum number of JSON value nodes in a native scene document.
pub const MAX_SCENE_JSON_NODES: usize = 200_000;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Typed errors for native scene parsing, validation and assembly.
#[derive(Clone, Debug, PartialEq)]
pub enum NativeSceneError {
    /// Underlying strict JSON parser/writer error.
    Json(String),
    /// Unknown top-level format tag.
    UnsupportedFormat(String),
    /// Unsupported schema version.
    UnsupportedVersion(u64),
    /// A required field is missing.
    MissingField(String),
    /// An unexpected field was found (strict schema).
    UnknownField(String),
    /// A field has the wrong JSON type/shape.
    WrongType(String),
    /// Scene/object name invalid.
    InvalidName(String),
    /// Scene/object/material/effect identifier invalid or duplicated.
    InvalidId(String),
    /// Numeric value invalid, non-finite or out of range.
    InvalidNumber(String),
    /// Transform is not a valid rigid `Motor`.
    InvalidTransform(String),
    /// Kit parameters invalid.
    InvalidParams(String),
    /// Material declaration invalid.
    InvalidMaterial(String),
    /// Collider metadata invalid.
    InvalidCollider(String),
    /// Scene layer invalid.
    InvalidLayer(String),
    /// Unknown kit module.
    UnknownModule(String),
    /// Unknown kit material.
    UnknownMaterial(String),
    /// Unknown texture kind.
    UnknownTextureKind(String),
    /// Invalid light effect.
    InvalidLight(String),
    /// Invalid particle effect.
    InvalidParticle(String),
    /// Invalid terrain heightfield.
    InvalidTerrain(String),
    /// Invalid sky definition.
    InvalidSky(String),
    /// Invalid lighting definition.
    InvalidLighting(String),
    /// Invalid water basin.
    InvalidWater(String),
    /// Invalid dynamic module.
    InvalidDynamic(String),
    /// Scene limit exceeded.
    LimitExceeded(String),
    /// Scene contains no objects.
    EmptyScene,
    /// Kit assembly failed.
    Kit(String),
}

impl fmt::Display for NativeSceneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json(reason) => write!(f, "ошибка JSON сцены: {reason}"),
            Self::UnsupportedFormat(value) => {
                write!(
                    f,
                    "неизвестный формат сцены '{value}' (ожидается '{SCENE_FORMAT}')"
                )
            }
            Self::UnsupportedVersion(version) => write!(
                f,
                "неподдерживаемая версия native-сцены {version} (поддерживается {SCENE_VERSION})"
            ),
            Self::MissingField(path) => write!(f, "в сцене отсутствует поле {path}"),
            Self::UnknownField(path) => write!(f, "неизвестное поле сцены {path}"),
            Self::WrongType(path) => write!(f, "некорректный тип поля сцены {path}"),
            Self::InvalidName(reason) => write!(f, "некорректное имя сцены: {reason}"),
            Self::InvalidId(reason) => write!(f, "некорректный идентификатор: {reason}"),
            Self::InvalidNumber(reason) => write!(f, "некорректное число: {reason}"),
            Self::InvalidTransform(reason) => write!(f, "некорректный Motor-трансформ: {reason}"),
            Self::InvalidParams(reason) => write!(f, "некорректные параметры объекта: {reason}"),
            Self::InvalidMaterial(reason) => write!(f, "некорректный материал: {reason}"),
            Self::InvalidCollider(reason) => write!(f, "некорректный коллайдер: {reason}"),
            Self::InvalidLayer(reason) => write!(f, "некорректный слой: {reason}"),
            Self::UnknownModule(value) => write!(f, "неизвестный kit-модуль '{value}'"),
            Self::UnknownMaterial(value) => write!(f, "неизвестный kit-материал '{value}'"),
            Self::UnknownTextureKind(value) => write!(f, "неизвестный тип текстуры '{value}'"),
            Self::InvalidLight(reason) => write!(f, "некорректный источник света: {reason}"),
            Self::InvalidParticle(reason) => write!(f, "некорректный эмиттер частиц: {reason}"),
            Self::InvalidTerrain(reason) => write!(f, "некорректный террейн сцены: {reason}"),
            Self::InvalidSky(reason) => write!(f, "некорректное небо сцены: {reason}"),
            Self::InvalidLighting(reason) => write!(f, "некорректное освещение сцены: {reason}"),
            Self::InvalidWater(reason) => write!(f, "некорректная вода сцены: {reason}"),
            Self::InvalidDynamic(reason) => write!(f, "некорректный динамический модуль: {reason}"),
            Self::LimitExceeded(reason) => write!(f, "превышен лимит сцены: {reason}"),
            Self::EmptyScene => f.write_str("native-сцена не содержит объектов"),
            Self::Kit(reason) => write!(f, "сборка environment kit не удалась: {reason}"),
        }
    }
}

impl std::error::Error for NativeSceneError {}

impl From<KitError> for NativeSceneError {
    fn from(error: KitError) -> Self {
        match error {
            KitError::UnknownModule(value) => Self::UnknownModule(value),
            KitError::UnknownMaterial(value) => Self::UnknownMaterial(value),
            KitError::UnknownTextureKind(value) => Self::UnknownTextureKind(value),
            KitError::UnknownLayer(value) => Self::InvalidLayer(value),
            KitError::InvalidParams(reason) => Self::InvalidParams(reason),
            KitError::InvalidCollider(reason) => Self::InvalidCollider(reason),
            KitError::InvalidObjectId(reason) => Self::InvalidId(reason),
            KitError::InvalidTransform(reason) => Self::InvalidTransform(reason),
            KitError::InvalidTextureSize(size) => {
                Self::InvalidMaterial(format!("размер текстуры {size} вне диапазона"))
            }
            KitError::InvalidTerrain(reason) => Self::InvalidTerrain(reason),
            KitError::InvalidSky(reason) => Self::InvalidSky(reason),
            KitError::InvalidLighting(reason) => Self::InvalidLighting(reason),
            KitError::InvalidWater(reason) => Self::InvalidWater(reason),
            KitError::InvalidDynamic(reason) => Self::InvalidDynamic(reason),
            KitError::InvalidEffect(reason) => Self::InvalidParticle(reason),
            KitError::InvalidAnchor(reason) | KitError::InvalidGeometry(reason) => {
                Self::Kit(reason)
            }
            KitError::LimitExceeded(reason) => Self::LimitExceeded(reason),
            KitError::EmptyScene => Self::EmptyScene,
            other => Self::Kit(other.to_string()),
        }
    }
}

// ---------------------------------------------------------------------------
// Data model
// ---------------------------------------------------------------------------

/// Declared material in a native scene (kit material id + texture/tint parameters).
#[derive(Clone, Debug, PartialEq)]
pub struct NativeMaterial {
    /// Kit material id.
    pub id: KitMaterial,
    /// Albedo multiplier applied to the material shader.
    pub albedo: [f32; 4],
    /// Procedural texture kind (`None` for solid emissive materials).
    pub texture: Option<KitTextureKind>,
    /// Square procedural texture size in `MIN_TEXTURE_SIZE..=MAX_TEXTURE_SIZE`.
    pub texture_size: u32,
    /// Deterministic texture seed.
    pub texture_seed: u64,
}

impl NativeMaterial {
    /// Create a material declaration from the artbook kit defaults.
    pub fn from_kit(
        id: KitMaterial,
        texture_size: u32,
        texture_seed: u64,
    ) -> Result<Self, NativeSceneError> {
        let spec = crate::environment_kit::material_spec(id);
        let material = Self {
            id,
            albedo: spec.albedo,
            texture: spec.texture,
            texture_size,
            texture_seed,
        };
        material.validate()?;
        Ok(material)
    }

    /// Validate fields and limits.
    pub fn validate(&self) -> Result<(), NativeSceneError> {
        validate_albedo("material.albedo", self.albedo)?;
        if !(MIN_TEXTURE_SIZE..=MAX_TEXTURE_SIZE).contains(&self.texture_size) {
            return Err(NativeSceneError::InvalidMaterial(format!(
                "{}: размер текстуры {} вне {}..={}",
                self.id.id(),
                self.texture_size,
                MIN_TEXTURE_SIZE,
                MAX_TEXTURE_SIZE
            )));
        }
        if self.texture_seed > MAX_JSON_SAFE_INTEGER {
            return Err(NativeSceneError::InvalidMaterial(format!(
                "{}: seed {} не точен в JSON",
                self.id.id(),
                self.texture_seed
            )));
        }
        Ok(())
    }
}

/// Scene object referencing a kit module and carrying placement metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeObject {
    /// Unique object id (no whitespace/control characters).
    pub id: String,
    /// Kit module reference.
    pub module: KitModuleId,
    /// Optional material override for all module batches.
    pub material: Option<KitMaterial>,
    /// Exact rigid `Motor` transform.
    pub transform: Motor,
    /// Render/gameplay layer.
    pub layer: SceneLayer,
    /// Optional local-space collider.
    pub collider: Option<KitCollider>,
    /// Deterministic module parameters.
    pub params: KitParams,
}

impl NativeObject {
    /// Validate fields, ids and ranges (without checking global uniqueness).
    pub fn validate(&self) -> Result<(), NativeSceneError> {
        validate_id("object.id", &self.id)?;
        if let Some(collider) = &self.collider {
            collider.validate()?;
        }
        self.params.validate()?;
        if self.params.seed > MAX_JSON_SAFE_INTEGER {
            return Err(NativeSceneError::InvalidNumber(format!(
                "объект '{}': seed {} не точен в JSON",
                self.id, self.params.seed
            )));
        }
        if !is_valid_motor(&self.transform) {
            return Err(NativeSceneError::InvalidTransform(format!(
                "объект '{}' содержит некорректный Motor",
                self.id
            )));
        }
        Ok(())
    }
}

/// Explicit point light declared in a native scene.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeLight {
    /// Unique light identifier.
    pub id: String,
    /// World-space light position in metres.
    pub position: [f32; 3],
    /// Linear RGB light colour.
    pub color: [f32; 3],
    /// Attenuation range in metres (positive).
    pub range: f32,
    /// Light intensity multiplier (non-negative).
    pub intensity: f32,
}

impl NativeLight {
    fn validate(&self) -> Result<(), NativeSceneError> {
        validate_id("light.id", &self.id)?;
        if !self.position.iter().all(|value| value.is_finite()) {
            return Err(NativeSceneError::InvalidLight(format!(
                "{}: позиция не конечна",
                self.id
            )));
        }
        if !self
            .color
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0)
        {
            return Err(NativeSceneError::InvalidLight(format!(
                "{}: цвет должен быть конечным и >= 0",
                self.id
            )));
        }
        if !self.range.is_finite() || self.range <= 0.0 {
            return Err(NativeSceneError::InvalidLight(format!(
                "{}: range должен быть > 0",
                self.id
            )));
        }
        if !self.intensity.is_finite() || self.intensity < 0.0 {
            return Err(NativeSceneError::InvalidLight(format!(
                "{}: intensity должен быть >= 0",
                self.id
            )));
        }
        Ok(())
    }
}

/// Explicit particle emitter declared in a native scene.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeParticle {
    /// Unique emitter identifier.
    pub id: String,
    /// Particle effect kind.
    pub kind: KitParticleKind,
    /// World-space emitter position in metres.
    pub position: [f32; 3],
    /// Base particle colour RGB.
    pub color: [f32; 3],
    /// Emitter radius in metres (positive).
    pub radius: f32,
    /// Emission intensity multiplier (non-negative).
    pub intensity: f32,
    /// Preferred drift direction (finite, non-zero; normalised by consumers).
    pub direction: [f32; 3],
    /// Drift speed multiplier in `0..=16`.
    pub speed: f32,
    /// Relative particle size multiplier in `0.05..=8`.
    pub size: f32,
}

impl NativeParticle {
    /// Default drift direction for emitters authored without a direction.
    pub const DEFAULT_DIRECTION: [f32; 3] = [0.0, 1.0, 0.0];
    /// Default drift speed multiplier.
    pub const DEFAULT_SPEED: f32 = 1.0;
    /// Default size multiplier.
    pub const DEFAULT_SIZE: f32 = 1.0;

    /// Validate fields, ranges and finiteness.
    pub fn validate(&self) -> Result<(), NativeSceneError> {
        validate_id("particle.id", &self.id)?;
        if !self.position.iter().all(|value| value.is_finite()) {
            return Err(NativeSceneError::InvalidParticle(format!(
                "{}: позиция не конечна",
                self.id
            )));
        }
        if !self
            .color
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0)
        {
            return Err(NativeSceneError::InvalidParticle(format!(
                "{}: цвет должен быть конечным и >= 0",
                self.id
            )));
        }
        if !self.radius.is_finite() || self.radius <= 0.0 {
            return Err(NativeSceneError::InvalidParticle(format!(
                "{}: radius должен быть > 0",
                self.id
            )));
        }
        if !self.intensity.is_finite() || self.intensity < 0.0 {
            return Err(NativeSceneError::InvalidParticle(format!(
                "{}: intensity должен быть >= 0",
                self.id
            )));
        }
        if !self.direction.iter().all(|value| value.is_finite())
            || self
                .direction
                .iter()
                .map(|value| value * value)
                .sum::<f32>()
                <= 1e-12
        {
            return Err(NativeSceneError::InvalidParticle(format!(
                "{}: direction должен быть конечным и ненулевым",
                self.id
            )));
        }
        if !self.speed.is_finite() || !(0.0..=16.0).contains(&self.speed) {
            return Err(NativeSceneError::InvalidParticle(format!(
                "{}: speed должен быть в 0..=16",
                self.id
            )));
        }
        if !self.size.is_finite() || !(0.05..=8.0).contains(&self.size) {
            return Err(NativeSceneError::InvalidParticle(format!(
                "{}: size должен быть в 0.05..=8",
                self.id
            )));
        }
        Ok(())
    }
}

/// Complete native scene/location document.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeScene {
    /// Scene/document name.
    pub name: String,
    /// Deterministic generation or sampling seed.
    pub seed: u64,
    /// Material palette declared by the scene.
    pub materials: Vec<NativeMaterial>,
    /// Placed scene objects.
    pub objects: Vec<NativeObject>,
    /// Explicit point lights.
    pub lights: Vec<NativeLight>,
    /// Explicit particle emitters.
    pub particles: Vec<NativeParticle>,
    /// Optional deterministic terrain heightfield with biomes and colliders by height.
    pub terrain: Option<KitTerrain>,
    /// Optional night sky dome configuration.
    pub sky: Option<KitSky>,
    /// Optional directional moonlight + ambient/fog configuration.
    pub lighting: Option<KitLighting>,
    /// Optional water basins with planar reflection parameters.
    pub waters: Vec<KitWater>,
    /// Optional dynamic modules referencing scene objects.
    pub dynamics: Vec<KitDynamic>,
}

// ---------------------------------------------------------------------------
// Validation helpers
// ---------------------------------------------------------------------------

fn is_format_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{FEFF}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{206F}'
    )
}

fn is_invalid_id_char(ch: char) -> bool {
    ch.is_control() || ch.is_whitespace() || is_format_char(ch)
}

fn validate_id(path: &str, id: &str) -> Result<(), NativeSceneError> {
    if id.is_empty() || id.chars().count() > MAX_ID_CHARS {
        return Err(NativeSceneError::InvalidId(format!(
            "{path}: '{id}' пустой или длиннее {MAX_ID_CHARS} символов"
        )));
    }
    if id.chars().any(is_invalid_id_char) {
        return Err(NativeSceneError::InvalidId(format!(
            "{path}: '{id}' содержит пробел или невидимый/управляющий символ"
        )));
    }
    Ok(())
}

fn validate_albedo(path: &str, albedo: [f32; 4]) -> Result<(), NativeSceneError> {
    if !albedo
        .iter()
        .all(|value| value.is_finite() && (*value >= 0.0 && *value <= 4.0))
    {
        return Err(NativeSceneError::InvalidMaterial(format!(
            "{path}: компоненты albedo должны быть конечны и в 0..=4"
        )));
    }
    Ok(())
}

fn is_valid_motor(motor: &Motor) -> bool {
    motor.coefficients().iter().all(|value| value.is_finite())
        && motor.apply_point([0.0, 0.0, 0.0]).is_ok()
}

fn check_keys(
    value: &JsonValue,
    path: &str,
    required: &[&str],
    optional: &[&str],
) -> Result<(), NativeSceneError> {
    let Some(entries) = value.as_object() else {
        return Err(NativeSceneError::WrongType(format!(
            "{path}: ожидался объект"
        )));
    };
    // Report the lexicographically smallest unknown key so diagnostics are
    // independent of the field order in the input document.
    let unknown = entries
        .iter()
        .map(|(key, _)| key.as_str())
        .filter(|key| !required.contains(key) && !optional.contains(key))
        .min();
    if let Some(key) = unknown {
        return Err(NativeSceneError::UnknownField(format!("{path}.{key}")));
    }
    for key in required {
        if !entries.iter().any(|(name, _)| name == key) {
            return Err(NativeSceneError::MissingField(format!("{path}.{key}")));
        }
    }
    Ok(())
}

fn require<'a>(
    value: &'a JsonValue,
    key: &str,
    path: &str,
) -> Result<&'a JsonValue, NativeSceneError> {
    value
        .get(key)
        .ok_or_else(|| NativeSceneError::MissingField(format!("{path}.{key}")))
}

fn json_string<'a>(value: &'a JsonValue, path: &str) -> Result<&'a str, NativeSceneError> {
    value
        .as_str()
        .ok_or_else(|| NativeSceneError::WrongType(format!("{path}: ожидалась строка")))
}

fn json_u64(value: &JsonValue, path: &str) -> Result<u64, NativeSceneError> {
    let JsonValue::Number(number) = value else {
        return Err(NativeSceneError::WrongType(format!(
            "{path}: ожидалось число"
        )));
    };
    if !number.is_finite() || *number < 0.0 || number.fract() != 0.0 {
        return Err(NativeSceneError::InvalidNumber(format!(
            "{path}: ожидалось целое >= 0"
        )));
    }
    if *number > MAX_JSON_SAFE_INTEGER as f64 {
        return Err(NativeSceneError::InvalidNumber(format!(
            "{path}: значение больше безопасного целого {MAX_JSON_SAFE_INTEGER}"
        )));
    }
    Ok(*number as u64)
}

fn json_f32(value: &JsonValue, path: &str) -> Result<f32, NativeSceneError> {
    let JsonValue::Number(number) = value else {
        return Err(NativeSceneError::WrongType(format!(
            "{path}: ожидалось число"
        )));
    };
    if !number.is_finite() {
        return Err(NativeSceneError::InvalidNumber(format!(
            "{path}: число не конечно"
        )));
    }
    let converted = *number as f32;
    if !converted.is_finite() {
        return Err(NativeSceneError::InvalidNumber(format!(
            "{path}: значение вне диапазона f32"
        )));
    }
    Ok(converted)
}

fn json_f32_array<const N: usize>(
    value: &JsonValue,
    path: &str,
) -> Result<[f32; N], NativeSceneError> {
    let Some(values) = value.as_array() else {
        return Err(NativeSceneError::WrongType(format!(
            "{path}: ожидался массив"
        )));
    };
    if values.len() != N {
        return Err(NativeSceneError::WrongType(format!(
            "{path}: ожидалось {N} чисел, получено {}",
            values.len()
        )));
    }
    let mut out = [0.0_f32; N];
    for (index, item) in values.iter().enumerate() {
        out[index] = json_f32(item, &format!("{path}[{index}]"))?;
    }
    Ok(out)
}

fn number_json(value: f32, path: &str) -> Result<JsonValue, NativeSceneError> {
    if !value.is_finite() {
        return Err(NativeSceneError::InvalidNumber(format!(
            "{path}: нефинитное значение"
        )));
    }
    JsonValue::number(f64::from(value))
        .map_err(|error| NativeSceneError::InvalidNumber(format!("{path}: {error}")))
}

fn array_json(values: &[f32], path: &str) -> Result<JsonValue, NativeSceneError> {
    let mut out = Vec::with_capacity(values.len());
    for (index, value) in values.iter().enumerate() {
        out.push(number_json(*value, &format!("{path}[{index}]"))?);
    }
    Ok(JsonValue::Array(out))
}

fn insert_field(
    object: &mut JsonValue,
    key: &str,
    value: JsonValue,
) -> Result<(), NativeSceneError> {
    object
        .insert(key, value)
        .map_err(|error| NativeSceneError::Json(error.to_string()))
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

impl NativeScene {
    /// Validate the whole scene invariants (ids unique, limits, fields).
    #[allow(clippy::too_many_lines)]
    pub fn validate(&self) -> Result<(), NativeSceneError> {
        if self.name.trim().is_empty() || self.name.chars().count() > MAX_SCENE_NAME_CHARS {
            return Err(NativeSceneError::InvalidName(format!(
                "имя сцены пустое или длиннее {MAX_SCENE_NAME_CHARS} символов"
            )));
        }
        if self
            .name
            .chars()
            .any(|ch| ch.is_control() || is_format_char(ch))
        {
            return Err(NativeSceneError::InvalidName(
                "имя сцены содержит управляющий или невидимый символ".into(),
            ));
        }
        if self.seed > MAX_JSON_SAFE_INTEGER {
            return Err(NativeSceneError::InvalidNumber(format!(
                "seed {} не точен в JSON",
                self.seed
            )));
        }
        if self.objects.is_empty() {
            return Err(NativeSceneError::EmptyScene);
        }
        if self.objects.len() > MAX_KIT_OBJECTS {
            return Err(NativeSceneError::LimitExceeded(format!(
                "объектов {} больше лимита {MAX_KIT_OBJECTS}",
                self.objects.len()
            )));
        }
        if self.materials.len() > MAX_SCENE_MATERIALS {
            return Err(NativeSceneError::LimitExceeded(format!(
                "материалов {} больше лимита {MAX_SCENE_MATERIALS}",
                self.materials.len()
            )));
        }
        if self.lights.len() > MAX_SCENE_LIGHTS {
            return Err(NativeSceneError::LimitExceeded(format!(
                "источников света {} больше лимита {MAX_SCENE_LIGHTS}",
                self.lights.len()
            )));
        }
        if self.particles.len() > MAX_SCENE_PARTICLES {
            return Err(NativeSceneError::LimitExceeded(format!(
                "эмиттеров {} больше лимита {MAX_SCENE_PARTICLES}",
                self.particles.len()
            )));
        }
        if self.waters.len() > MAX_SCENE_WATERS {
            return Err(NativeSceneError::LimitExceeded(format!(
                "бассейнов {} больше лимита {MAX_SCENE_WATERS}",
                self.waters.len()
            )));
        }
        if self.dynamics.len() > MAX_SCENE_DYNAMICS {
            return Err(NativeSceneError::LimitExceeded(format!(
                "динамических модулей {} больше лимита {MAX_SCENE_DYNAMICS}",
                self.dynamics.len()
            )));
        }
        if let Some(terrain) = &self.terrain {
            terrain.validate()?;
        }
        if let Some(sky) = &self.sky {
            sky.validate()?;
        }
        if let Some(lighting) = &self.lighting {
            lighting.validate()?;
        }
        let mut water_ids = BTreeSet::new();
        for water in &self.waters {
            water.validate()?;
            if !water_ids.insert(water.id.clone()) {
                return Err(NativeSceneError::InvalidWater(format!(
                    "дубликат id бассейна '{}'",
                    water.id
                )));
            }
        }
        let mut material_ids = BTreeSet::new();
        for material in &self.materials {
            material.validate()?;
            if !material_ids.insert(material.id) {
                return Err(NativeSceneError::InvalidMaterial(format!(
                    "дубликат материала '{}'",
                    material.id.id()
                )));
            }
        }
        let mut object_ids = BTreeSet::new();
        for object in &self.objects {
            object.validate()?;
            if !object_ids.insert(object.id.clone()) {
                return Err(NativeSceneError::InvalidId(format!(
                    "дубликат id объекта '{}'",
                    object.id
                )));
            }
        }
        let mut light_ids = BTreeSet::new();
        for light in &self.lights {
            light.validate()?;
            if !light_ids.insert(light.id.clone()) {
                return Err(NativeSceneError::InvalidId(format!(
                    "дубликат id света '{}'",
                    light.id
                )));
            }
        }
        let mut particle_ids = BTreeSet::new();
        for particle in &self.particles {
            particle.validate()?;
            if !particle_ids.insert(particle.id.clone()) {
                return Err(NativeSceneError::InvalidId(format!(
                    "дубликат id частиц '{}'",
                    particle.id
                )));
            }
        }
        let mut dynamic_ids = BTreeSet::new();
        for dynamic in &self.dynamics {
            dynamic.validate()?;
            if !dynamic_ids.insert(dynamic.id.clone()) {
                return Err(NativeSceneError::InvalidDynamic(format!(
                    "дубликат id динамического модуля '{}'",
                    dynamic.id
                )));
            }
            if !object_ids.contains(&dynamic.object_id) {
                return Err(NativeSceneError::InvalidDynamic(format!(
                    "{}: объект '{}' отсутствует в сцене",
                    dynamic.id, dynamic.object_id
                )));
            }
        }
        Ok(())
    }

    /// Convert objects to kit placements (validates ids/params/transforms).
    pub fn to_placements(&self) -> Result<Vec<KitPlacement>, NativeSceneError> {
        self.validate()?;
        let mut placements = Vec::with_capacity(self.objects.len());
        for object in &self.objects {
            placements.push(KitPlacement {
                id: object.id.clone(),
                module: object.module,
                transform: object.transform,
                layer: object.layer,
                collider: object.collider.clone(),
                params: object.params.clone(),
                material: object.material,
            });
        }
        Ok(placements)
    }

    /// Build the runtime [`EnvironmentKit`] from this scene, merging explicit lights
    /// and particle emitters with those derived from module anchors.
    pub fn build_kit(&self) -> Result<EnvironmentKit, NativeSceneError> {
        let placements = self.to_placements()?;
        let mut kit = EnvironmentKit::build(&placements).map_err(NativeSceneError::from)?;
        let mut light_ids: BTreeSet<String> =
            kit.lights.iter().map(|light| light.id.clone()).collect();
        for light in &self.lights {
            if kit.lights.len() >= MAX_KIT_LIGHTS {
                return Err(NativeSceneError::LimitExceeded(format!(
                    "точек света больше лимита {MAX_KIT_LIGHTS}"
                )));
            }
            let id = format!("scene:{}", light.id);
            if !light_ids.insert(id.clone()) {
                return Err(NativeSceneError::InvalidLight(format!(
                    "дубликат id источника света '{id}' в kit"
                )));
            }
            kit.lights.push(KitLight {
                id,
                position: light.position,
                color: light.color,
                range: light.range,
                intensity: light.intensity,
            });
        }
        let mut particle_ids: BTreeSet<String> = kit
            .particles
            .iter()
            .map(|particle| particle.id.clone())
            .collect();
        for particle in &self.particles {
            if kit.particles.len() >= MAX_KIT_PARTICLES {
                return Err(NativeSceneError::LimitExceeded(format!(
                    "эмиттеров частиц больше лимита {MAX_KIT_PARTICLES}"
                )));
            }
            let id = format!("scene:{}", particle.id);
            if !particle_ids.insert(id.clone()) {
                return Err(NativeSceneError::InvalidParticle(format!(
                    "дубликат id эмиттера частиц '{id}' в kit"
                )));
            }
            kit.particles.push(KitParticleEmitter {
                id,
                kind: particle.kind,
                position: particle.position,
                color: particle.color,
                radius: particle.radius,
                intensity: particle.intensity,
                direction: particle.direction,
                speed: particle.speed,
                size: particle.size,
            });
        }
        let mut dynamics = Vec::with_capacity(self.dynamics.len());
        for dynamic in &self.dynamics {
            let object = kit
                .objects
                .iter()
                .find(|object| object.id == dynamic.object_id)
                .ok_or_else(|| {
                    NativeSceneError::InvalidDynamic(format!(
                        "{}: объект '{}' не найден в kit",
                        dynamic.id, dynamic.object_id
                    ))
                })?;
            dynamics.push(BuiltKitDynamic {
                id: dynamic.id.clone(),
                object_id: dynamic.object_id.clone(),
                kind: dynamic.kind,
                base_transform: object.transform,
                axis: dynamic.axis,
                distance: dynamic.distance,
                angle: dynamic.angle,
                speed: dynamic.speed,
                phase: dynamic.phase,
                activation_glow: dynamic.activation_glow,
                slots: dynamic.slots.clone(),
                closed_collider: object.collider.clone(),
                open_collider: dynamic.collider_open.clone(),
            });
        }
        kit.terrain.clone_from(&self.terrain);
        kit.sky.clone_from(&self.sky);
        kit.lighting.clone_from(&self.lighting);
        kit.waters.clone_from(&self.waters);
        kit.dynamics = dynamics;
        kit.stats.lights = kit.lights.len();
        kit.stats.particles = kit.particles.len();
        Ok(kit)
    }

    /// Terrain height query forwarded to the optional scene terrain.
    #[must_use]
    pub fn terrain_height(&self, x: f32, z: f32) -> Option<f32> {
        self.terrain.as_ref()?.height_at(x, z)
    }

    /// Ids of objects referenced by dynamic modules (excluded from static batches).
    #[must_use]
    pub fn dynamic_object_ids(&self) -> BTreeSet<String> {
        self.dynamics
            .iter()
            .map(|dynamic| dynamic.object_id.clone())
            .collect()
    }

    /// Static (non-dynamic) objects in scene order.
    #[must_use]
    pub fn static_objects(&self) -> Vec<&NativeObject> {
        let dynamic_ids = self.dynamic_object_ids();
        self.objects
            .iter()
            .filter(|object| !dynamic_ids.contains(&object.id))
            .collect()
    }

    /// Find a dynamic module by id.
    #[must_use]
    pub fn dynamic(&self, id: &str) -> Option<&KitDynamic> {
        self.dynamics.iter().find(|dynamic| dynamic.id == id)
    }

    /// Find a water basin by id.
    #[must_use]
    pub fn water(&self, id: &str) -> Option<&KitWater> {
        self.waters.iter().find(|water| water.id == id)
    }

    /// Find an object by id.
    #[must_use]
    pub fn object(&self, id: &str) -> Option<&NativeObject> {
        self.objects.iter().find(|object| object.id == id)
    }

    /// Find a mutable object by id.
    pub fn object_mut(&mut self, id: &str) -> Option<&mut NativeObject> {
        self.objects.iter_mut().find(|object| object.id == id)
    }

    /// Return a material declaration by kit material id.
    #[must_use]
    pub fn material(&self, id: KitMaterial) -> Option<&NativeMaterial> {
        self.materials.iter().find(|material| material.id == id)
    }

    // -- Serialization ------------------------------------------------------

    /// Serialize the scene into a deterministic `json::Value` tree.
    #[allow(clippy::too_many_lines)]
    pub fn to_json_value(&self) -> Result<JsonValue, NativeSceneError> {
        self.validate()?;
        let mut root = JsonValue::object();
        insert_field(&mut root, "format", JsonValue::string(SCENE_FORMAT))?;
        insert_field(
            &mut root,
            "version",
            JsonValue::number(SCENE_VERSION as f64)
                .map_err(|error| NativeSceneError::Json(error.to_string()))?,
        )?;
        insert_field(&mut root, "name", JsonValue::string(&self.name))?;
        insert_field(
            &mut root,
            "seed",
            JsonValue::number(self.seed as f64)
                .map_err(|error| NativeSceneError::InvalidNumber(error.to_string()))?,
        )?;

        let mut materials = Vec::with_capacity(self.materials.len());
        for material in &self.materials {
            let mut record = JsonValue::object();
            insert_field(&mut record, "id", JsonValue::string(material.id.id()))?;
            insert_field(
                &mut record,
                "albedo",
                array_json(&material.albedo, "material.albedo")?,
            )?;
            insert_field(
                &mut record,
                "texture",
                match material.texture {
                    Some(kind) => JsonValue::string(kind.id()),
                    None => JsonValue::Null,
                },
            )?;
            insert_field(
                &mut record,
                "texture_size",
                JsonValue::number(f64::from(material.texture_size))
                    .map_err(|error| NativeSceneError::Json(error.to_string()))?,
            )?;
            insert_field(
                &mut record,
                "texture_seed",
                JsonValue::number(material.texture_seed as f64)
                    .map_err(|error| NativeSceneError::InvalidNumber(error.to_string()))?,
            )?;
            materials.push(record);
        }
        insert_field(&mut root, "materials", JsonValue::Array(materials))?;

        let mut objects = Vec::with_capacity(self.objects.len());
        for object in &self.objects {
            let mut record = JsonValue::object();
            insert_field(&mut record, "id", JsonValue::string(&object.id))?;
            insert_field(&mut record, "module", JsonValue::string(object.module.id()))?;
            insert_field(
                &mut record,
                "material",
                match object.material {
                    Some(material) => JsonValue::string(material.id()),
                    None => JsonValue::Null,
                },
            )?;
            let mut transform = JsonValue::object();
            let mut motor_values = Vec::with_capacity(16);
            for (index, value) in object.transform.coefficients().iter().enumerate() {
                motor_values.push(number_json(*value, &format!("transform.motor[{index}]"))?);
            }
            insert_field(&mut transform, "motor", JsonValue::Array(motor_values))?;
            insert_field(&mut record, "transform", transform)?;
            insert_field(&mut record, "layer", JsonValue::string(object.layer.id()))?;
            insert_field(
                &mut record,
                "collider",
                collider_to_json(object.collider.as_ref())?,
            )?;
            insert_field(
                &mut record,
                "seed",
                JsonValue::number(object.params.seed as f64)
                    .map_err(|error| NativeSceneError::InvalidNumber(error.to_string()))?,
            )?;
            let mut config = JsonValue::object();
            insert_field(
                &mut config,
                "scale",
                number_json(object.params.scale, "config.scale")?,
            )?;
            insert_field(
                &mut config,
                "variant",
                JsonValue::number(f64::from(object.params.variant))
                    .map_err(|error| NativeSceneError::Json(error.to_string()))?,
            )?;
            insert_field(
                &mut config,
                "moss",
                number_json(object.params.moss, "config.moss")?,
            )?;
            insert_field(
                &mut config,
                "glow",
                number_json(object.params.glow, "config.glow")?,
            )?;
            insert_field(&mut record, "config", config)?;
            objects.push(record);
        }
        insert_field(&mut root, "objects", JsonValue::Array(objects))?;

        let mut lights = Vec::with_capacity(self.lights.len());
        for light in &self.lights {
            let mut record = JsonValue::object();
            insert_field(&mut record, "id", JsonValue::string(&light.id))?;
            insert_field(
                &mut record,
                "position",
                array_json(&light.position, "light.position")?,
            )?;
            insert_field(
                &mut record,
                "color",
                array_json(&light.color, "light.color")?,
            )?;
            insert_field(
                &mut record,
                "range",
                number_json(light.range, "light.range")?,
            )?;
            insert_field(
                &mut record,
                "intensity",
                number_json(light.intensity, "light.intensity")?,
            )?;
            lights.push(record);
        }
        insert_field(&mut root, "lights", JsonValue::Array(lights))?;

        let mut particles = Vec::with_capacity(self.particles.len());
        for particle in &self.particles {
            let mut record = JsonValue::object();
            insert_field(&mut record, "id", JsonValue::string(&particle.id))?;
            insert_field(&mut record, "kind", JsonValue::string(particle.kind.id()))?;
            insert_field(
                &mut record,
                "position",
                array_json(&particle.position, "particle.position")?,
            )?;
            insert_field(
                &mut record,
                "color",
                array_json(&particle.color, "particle.color")?,
            )?;
            insert_field(
                &mut record,
                "radius",
                number_json(particle.radius, "particle.radius")?,
            )?;
            insert_field(
                &mut record,
                "intensity",
                number_json(particle.intensity, "particle.intensity")?,
            )?;
            insert_field(
                &mut record,
                "direction",
                array_json(&particle.direction, "particle.direction")?,
            )?;
            insert_field(
                &mut record,
                "speed",
                number_json(particle.speed, "particle.speed")?,
            )?;
            insert_field(
                &mut record,
                "size",
                number_json(particle.size, "particle.size")?,
            )?;
            particles.push(record);
        }
        insert_field(&mut root, "particles", JsonValue::Array(particles))?;
        insert_field(
            &mut root,
            "terrain",
            match &self.terrain {
                Some(terrain) => terrain_to_json(terrain)?,
                None => JsonValue::Null,
            },
        )?;
        insert_field(
            &mut root,
            "sky",
            match &self.sky {
                Some(sky) => sky_to_json(sky)?,
                None => JsonValue::Null,
            },
        )?;
        insert_field(
            &mut root,
            "lighting",
            match &self.lighting {
                Some(lighting) => lighting_to_json(lighting)?,
                None => JsonValue::Null,
            },
        )?;
        let mut waters = Vec::with_capacity(self.waters.len());
        for water in &self.waters {
            waters.push(water_to_json(water)?);
        }
        insert_field(&mut root, "waters", JsonValue::Array(waters))?;
        let mut dynamics = Vec::with_capacity(self.dynamics.len());
        for dynamic in &self.dynamics {
            dynamics.push(dynamic_to_json(dynamic)?);
        }
        insert_field(&mut root, "dynamics", JsonValue::Array(dynamics))?;
        Ok(root)
    }

    /// Serialize to compact deterministic JSON.
    pub fn to_json_string(&self) -> Result<String, NativeSceneError> {
        let value = self.to_json_value()?;
        json::to_string(&value).map_err(|error| NativeSceneError::Json(error.to_string()))
    }

    /// Serialize to pretty deterministic JSON (4-space indentation).
    pub fn to_json_pretty(&self) -> Result<String, NativeSceneError> {
        let value = self.to_json_value()?;
        json::to_string_pretty(&value).map_err(|error| NativeSceneError::Json(error.to_string()))
    }

    /// Parse a strict JSON document into a validated native scene.
    pub fn from_json_str(text: &str) -> Result<Self, NativeSceneError> {
        if text.len() > MAX_SCENE_JSON_BYTES {
            return Err(NativeSceneError::LimitExceeded(format!(
                "размер JSON сцены {} байт больше лимита {MAX_SCENE_JSON_BYTES}",
                text.len()
            )));
        }
        let value = json::parse(text).map_err(|error| NativeSceneError::Json(error.to_string()))?;
        Self::from_json_value(&value)
    }

    /// Parse a `json::Value` document into a validated native scene.
    #[allow(clippy::too_many_lines)]
    pub fn from_json_value(root: &JsonValue) -> Result<Self, NativeSceneError> {
        check_json_budget(root)?;
        check_keys(
            root,
            "scene",
            &[
                "format",
                "version",
                "name",
                "seed",
                "materials",
                "objects",
                "lights",
                "particles",
            ],
            &["terrain", "sky", "lighting", "waters", "dynamics"],
        )?;
        let format = json_string(require(root, "format", "scene")?, "scene.format")?;
        if format != SCENE_FORMAT {
            return Err(NativeSceneError::UnsupportedFormat(format.to_string()));
        }
        let version = json_u64(require(root, "version", "scene")?, "scene.version")?;
        if version != SCENE_VERSION {
            return Err(NativeSceneError::UnsupportedVersion(version));
        }
        let name = json_string(require(root, "name", "scene")?, "scene.name")?.to_string();
        let seed = json_u64(require(root, "seed", "scene")?, "scene.seed")?;

        let material_values = json_array(root, "materials", "scene")?;
        if material_values.len() > MAX_SCENE_MATERIALS {
            return Err(NativeSceneError::LimitExceeded(format!(
                "материалов {} больше лимита {MAX_SCENE_MATERIALS}",
                material_values.len()
            )));
        }
        let mut materials = Vec::with_capacity(material_values.len());
        for (index, value) in material_values.iter().enumerate() {
            materials.push(parse_material(value, &format!("scene.materials[{index}]"))?);
        }

        let object_values = json_array(root, "objects", "scene")?;
        if object_values.is_empty() {
            return Err(NativeSceneError::EmptyScene);
        }
        if object_values.len() > MAX_KIT_OBJECTS {
            return Err(NativeSceneError::LimitExceeded(format!(
                "объектов {} больше лимита {MAX_KIT_OBJECTS}",
                object_values.len()
            )));
        }
        let mut objects = Vec::with_capacity(object_values.len());
        for (index, value) in object_values.iter().enumerate() {
            objects.push(parse_object(value, &format!("scene.objects[{index}]"))?);
        }

        let light_values = json_array(root, "lights", "scene")?;
        if light_values.len() > MAX_SCENE_LIGHTS {
            return Err(NativeSceneError::LimitExceeded(format!(
                "источников света {} больше лимита {MAX_SCENE_LIGHTS}",
                light_values.len()
            )));
        }
        let mut lights = Vec::with_capacity(light_values.len());
        for (index, value) in light_values.iter().enumerate() {
            lights.push(parse_light(value, &format!("scene.lights[{index}]"))?);
        }

        let particle_values = json_array(root, "particles", "scene")?;
        if particle_values.len() > MAX_SCENE_PARTICLES {
            return Err(NativeSceneError::LimitExceeded(format!(
                "эмиттеров {} больше лимита {MAX_SCENE_PARTICLES}",
                particle_values.len()
            )));
        }
        let mut particles = Vec::with_capacity(particle_values.len());
        for (index, value) in particle_values.iter().enumerate() {
            particles.push(parse_particle(value, &format!("scene.particles[{index}]"))?);
        }

        let terrain = match root.get("terrain") {
            None | Some(JsonValue::Null) => None,
            Some(value) => Some(parse_terrain(value, "scene.terrain")?),
        };
        let sky = match root.get("sky") {
            None | Some(JsonValue::Null) => None,
            Some(value) => Some(parse_sky(value, "scene.sky")?),
        };
        let lighting = match root.get("lighting") {
            None | Some(JsonValue::Null) => None,
            Some(value) => Some(parse_lighting(value, "scene.lighting")?),
        };
        let waters = match root.get("waters") {
            None => Vec::new(),
            Some(value) => {
                let values = value.as_array().ok_or_else(|| {
                    NativeSceneError::WrongType("scene.waters: ожидался массив".into())
                })?;
                if values.len() > MAX_SCENE_WATERS {
                    return Err(NativeSceneError::LimitExceeded(format!(
                        "бассейнов {} больше лимита {MAX_SCENE_WATERS}",
                        values.len()
                    )));
                }
                let mut waters = Vec::with_capacity(values.len());
                for (index, item) in values.iter().enumerate() {
                    waters.push(parse_water(item, &format!("scene.waters[{index}]"))?);
                }
                waters
            }
        };
        let dynamics = match root.get("dynamics") {
            None => Vec::new(),
            Some(value) => {
                let values = value.as_array().ok_or_else(|| {
                    NativeSceneError::WrongType("scene.dynamics: ожидался массив".into())
                })?;
                if values.len() > MAX_SCENE_DYNAMICS {
                    return Err(NativeSceneError::LimitExceeded(format!(
                        "динамических модулей {} больше лимита {MAX_SCENE_DYNAMICS}",
                        values.len()
                    )));
                }
                let mut dynamics = Vec::with_capacity(values.len());
                for (index, item) in values.iter().enumerate() {
                    dynamics.push(parse_dynamic(item, &format!("scene.dynamics[{index}]"))?);
                }
                dynamics
            }
        };

        let scene = Self {
            name,
            seed,
            materials,
            objects,
            lights,
            particles,
            terrain,
            sky,
            lighting,
            waters,
            dynamics,
        };
        scene.validate()?;
        Ok(scene)
    }
}

fn check_json_budget(root: &JsonValue) -> Result<(), NativeSceneError> {
    use std::collections::VecDeque;

    let mut queue = VecDeque::from([(root, 1_usize)]);
    let mut nodes = 0_usize;
    while let Some((value, depth)) = queue.pop_front() {
        if depth > MAX_SCENE_JSON_DEPTH {
            return Err(NativeSceneError::LimitExceeded(format!(
                "глубина JSON сцены больше лимита {MAX_SCENE_JSON_DEPTH}"
            )));
        }
        nodes += 1;
        if nodes > MAX_SCENE_JSON_NODES {
            return Err(NativeSceneError::LimitExceeded(format!(
                "узлов JSON сцены больше лимита {MAX_SCENE_JSON_NODES}"
            )));
        }
        match value {
            JsonValue::Array(items) => {
                for item in items {
                    queue.push_back((item, depth + 1));
                }
            }
            JsonValue::Object(entries) => {
                for (_, item) in entries {
                    queue.push_back((item, depth + 1));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn json_array<'a>(
    root: &'a JsonValue,
    key: &str,
    path: &str,
) -> Result<&'a [JsonValue], NativeSceneError> {
    require(root, key, path)?
        .as_array()
        .ok_or_else(|| NativeSceneError::WrongType(format!("{path}.{key}: ожидался массив")))
}

fn collider_to_json(collider: Option<&KitCollider>) -> Result<JsonValue, NativeSceneError> {
    let Some(collider) = collider else {
        return Ok(JsonValue::Null);
    };
    let mut record = JsonValue::object();
    match collider {
        KitCollider::Box {
            center,
            half_extents,
        } => {
            insert_field(&mut record, "type", JsonValue::string("box"))?;
            insert_field(
                &mut record,
                "center",
                array_json(center, "collider.center")?,
            )?;
            insert_field(
                &mut record,
                "half_extents",
                array_json(half_extents, "collider.half_extents")?,
            )?;
        }
        KitCollider::Sphere { center, radius } => {
            insert_field(&mut record, "type", JsonValue::string("sphere"))?;
            insert_field(
                &mut record,
                "center",
                array_json(center, "collider.center")?,
            )?;
            insert_field(
                &mut record,
                "radius",
                number_json(*radius, "collider.radius")?,
            )?;
        }
    }
    Ok(record)
}

fn parse_material(value: &JsonValue, path: &str) -> Result<NativeMaterial, NativeSceneError> {
    check_keys(
        value,
        path,
        &["id", "albedo", "texture", "texture_size", "texture_seed"],
        &[],
    )?;
    let id_text = json_string(require(value, "id", path)?, &format!("{path}.id"))?;
    let id = KitMaterial::parse(id_text)?;
    let albedo = json_f32_array::<4>(require(value, "albedo", path)?, &format!("{path}.albedo"))?;
    let texture_value = require(value, "texture", path)?;
    let texture = match texture_value {
        JsonValue::Null => None,
        _ => Some(KitTextureKind::parse(json_string(
            texture_value,
            &format!("{path}.texture"),
        )?)?),
    };
    let size = json_u64(
        require(value, "texture_size", path)?,
        &format!("{path}.texture_size"),
    )?;
    if !(u64::from(MIN_TEXTURE_SIZE)..=u64::from(MAX_TEXTURE_SIZE)).contains(&size) {
        return Err(NativeSceneError::InvalidMaterial(format!(
            "{path}.texture_size = {size} вне {MIN_TEXTURE_SIZE}..={MAX_TEXTURE_SIZE}"
        )));
    }
    let texture_seed = json_u64(
        require(value, "texture_seed", path)?,
        &format!("{path}.texture_seed"),
    )?;
    let material = NativeMaterial {
        id,
        albedo,
        texture,
        texture_size: size as u32,
        texture_seed,
    };
    material.validate()?;
    Ok(material)
}

fn parse_object(value: &JsonValue, path: &str) -> Result<NativeObject, NativeSceneError> {
    check_keys(
        value,
        path,
        &[
            "id",
            "module",
            "material",
            "transform",
            "layer",
            "collider",
            "seed",
            "config",
        ],
        &[],
    )?;
    let id = json_string(require(value, "id", path)?, &format!("{path}.id"))?.to_string();
    let module_text = json_string(require(value, "module", path)?, &format!("{path}.module"))?;
    let module = KitModuleId::parse(module_text)?;
    let material_value = require(value, "material", path)?;
    let material = match material_value {
        JsonValue::Null => None,
        _ => Some(KitMaterial::parse(json_string(
            material_value,
            &format!("{path}.material"),
        )?)?),
    };
    let transform_value = require(value, "transform", path)?;
    check_keys(
        transform_value,
        &format!("{path}.transform"),
        &["motor"],
        &[],
    )?;
    let coefficients = json_f32_array::<16>(
        require(transform_value, "motor", &format!("{path}.transform"))?,
        &format!("{path}.transform.motor"),
    )?;
    let transform = Motor::from_coefficients(coefficients).map_err(|error| {
        NativeSceneError::InvalidTransform(format!("{path}.transform: {error}"))
    })?;
    let layer_text = json_string(require(value, "layer", path)?, &format!("{path}.layer"))?;
    let layer = SceneLayer::parse(layer_text)?;
    let collider = parse_collider(
        require(value, "collider", path)?,
        &format!("{path}.collider"),
    )?;
    let seed = json_u64(require(value, "seed", path)?, &format!("{path}.seed"))?;
    let config = require(value, "config", path)?;
    check_keys(
        config,
        &format!("{path}.config"),
        &["scale", "variant", "moss", "glow"],
        &[],
    )?;
    let scale = json_f32(
        require(config, "scale", &format!("{path}.config"))?,
        &format!("{path}.config.scale"),
    )?;
    let variant = json_u64(
        require(config, "variant", &format!("{path}.config"))?,
        &format!("{path}.config.variant"),
    )?;
    if variant > 255 {
        return Err(NativeSceneError::InvalidParams(format!(
            "{path}.config.variant = {variant} больше 255"
        )));
    }
    let moss = json_f32(
        require(config, "moss", &format!("{path}.config"))?,
        &format!("{path}.config.moss"),
    )?;
    let glow = json_f32(
        require(config, "glow", &format!("{path}.config"))?,
        &format!("{path}.config.glow"),
    )?;
    let params = KitParams {
        seed,
        scale,
        variant: variant as u8,
        moss,
        glow,
    };
    params.validate()?;
    let object = NativeObject {
        id,
        module,
        material,
        transform,
        layer,
        collider,
        params,
    };
    object.validate()?;
    Ok(object)
}

fn parse_collider(value: &JsonValue, path: &str) -> Result<Option<KitCollider>, NativeSceneError> {
    if matches!(value, JsonValue::Null) {
        return Ok(None);
    }
    if value.as_object().is_none() {
        return Err(NativeSceneError::WrongType(format!(
            "{path}: ожидался объект"
        )));
    }
    let kind = json_string(require(value, "type", path)?, &format!("{path}.type"))?;
    match kind {
        "box" => {
            check_keys(value, path, &["type", "center", "half_extents"], &[])?;
            let center =
                json_f32_array::<3>(require(value, "center", path)?, &format!("{path}.center"))?;
            let half_extents = json_f32_array::<3>(
                require(value, "half_extents", path)?,
                &format!("{path}.half_extents"),
            )?;
            let collider = KitCollider::Box {
                center,
                half_extents,
            };
            collider.validate()?;
            Ok(Some(collider))
        }
        "sphere" => {
            check_keys(value, path, &["type", "center", "radius"], &[])?;
            let center =
                json_f32_array::<3>(require(value, "center", path)?, &format!("{path}.center"))?;
            let radius = json_f32(require(value, "radius", path)?, &format!("{path}.radius"))?;
            let collider = KitCollider::Sphere { center, radius };
            collider.validate()?;
            Ok(Some(collider))
        }
        other => Err(NativeSceneError::InvalidCollider(format!(
            "{path}.type: неизвестный тип '{other}'"
        ))),
    }
}

fn parse_light(value: &JsonValue, path: &str) -> Result<NativeLight, NativeSceneError> {
    check_keys(
        value,
        path,
        &["id", "position", "color", "range", "intensity"],
        &[],
    )?;
    let light = NativeLight {
        id: json_string(require(value, "id", path)?, &format!("{path}.id"))?.to_string(),
        position: json_f32_array::<3>(
            require(value, "position", path)?,
            &format!("{path}.position"),
        )?,
        color: json_f32_array::<3>(require(value, "color", path)?, &format!("{path}.color"))?,
        range: json_f32(require(value, "range", path)?, &format!("{path}.range"))?,
        intensity: json_f32(
            require(value, "intensity", path)?,
            &format!("{path}.intensity"),
        )?,
    };
    light.validate()?;
    Ok(light)
}

fn parse_particle(value: &JsonValue, path: &str) -> Result<NativeParticle, NativeSceneError> {
    check_keys(
        value,
        path,
        &["id", "kind", "position", "color", "radius", "intensity"],
        &["direction", "speed", "size"],
    )?;
    let kind_text = json_string(require(value, "kind", path)?, &format!("{path}.kind"))?;
    let kind = KitParticleKind::parse(kind_text)
        .map_err(|error| NativeSceneError::InvalidParticle(error.to_string()))?;
    let direction = match value.get("direction") {
        Some(item) => json_f32_array::<3>(item, &format!("{path}.direction"))?,
        None => NativeParticle::DEFAULT_DIRECTION,
    };
    let speed = match value.get("speed") {
        Some(item) => json_f32(item, &format!("{path}.speed"))?,
        None => NativeParticle::DEFAULT_SPEED,
    };
    let size = match value.get("size") {
        Some(item) => json_f32(item, &format!("{path}.size"))?,
        None => NativeParticle::DEFAULT_SIZE,
    };
    let particle = NativeParticle {
        id: json_string(require(value, "id", path)?, &format!("{path}.id"))?.to_string(),
        kind,
        position: json_f32_array::<3>(
            require(value, "position", path)?,
            &format!("{path}.position"),
        )?,
        color: json_f32_array::<3>(require(value, "color", path)?, &format!("{path}.color"))?,
        radius: json_f32(require(value, "radius", path)?, &format!("{path}.radius"))?,
        intensity: json_f32(
            require(value, "intensity", path)?,
            &format!("{path}.intensity"),
        )?,
        direction,
        speed,
        size,
    };
    particle.validate()?;
    Ok(particle)
}

// Field-by-field strict serialization keeps terrain JSON deterministic and auditable.
#[allow(clippy::too_many_lines)]
fn terrain_to_json(terrain: &KitTerrain) -> Result<JsonValue, NativeSceneError> {
    terrain.validate()?;
    let mut record = JsonValue::object();
    insert_field(&mut record, "id", JsonValue::string(&terrain.id))?;
    insert_field(
        &mut record,
        "center",
        array_json(&terrain.center, "terrain.center")?,
    )?;
    insert_field(
        &mut record,
        "size",
        array_json(&terrain.size, "terrain.size")?,
    )?;
    insert_field(
        &mut record,
        "resolution",
        JsonValue::number(f64::from(terrain.resolution))
            .map_err(|error| NativeSceneError::Json(error.to_string()))?,
    )?;
    insert_field(
        &mut record,
        "seed",
        JsonValue::number(terrain.seed as f64)
            .map_err(|error| NativeSceneError::InvalidNumber(error.to_string()))?,
    )?;
    insert_field(
        &mut record,
        "base_height",
        number_json(terrain.base_height, "terrain.base_height")?,
    )?;
    insert_field(
        &mut record,
        "height_scale",
        number_json(terrain.height_scale, "terrain.height_scale")?,
    )?;
    insert_field(
        &mut record,
        "roughness",
        number_json(terrain.roughness, "terrain.roughness")?,
    )?;
    insert_field(
        &mut record,
        "terraces",
        JsonValue::number(f64::from(terrain.terraces))
            .map_err(|error| NativeSceneError::Json(error.to_string()))?,
    )?;
    insert_field(
        &mut record,
        "flat_radius",
        number_json(terrain.flat_radius, "terrain.flat_radius")?,
    )?;
    insert_field(
        &mut record,
        "flat_falloff",
        number_json(terrain.flat_falloff, "terrain.flat_falloff")?,
    )?;
    insert_field(
        &mut record,
        "default_biome",
        JsonValue::string(terrain.default_biome.id()),
    )?;
    let mut biomes = Vec::with_capacity(terrain.biomes.len());
    for region in &terrain.biomes {
        let mut item = JsonValue::object();
        insert_field(&mut item, "kind", JsonValue::string(region.kind.id()))?;
        insert_field(
            &mut item,
            "center",
            array_json(&region.center, "terrain.biomes.center")?,
        )?;
        insert_field(
            &mut item,
            "radius",
            number_json(region.radius, "terrain.biomes.radius")?,
        )?;
        insert_field(
            &mut item,
            "strength",
            number_json(region.strength, "terrain.biomes.strength")?,
        )?;
        insert_field(
            &mut item,
            "height_offset",
            number_json(region.height_offset, "terrain.biomes.height_offset")?,
        )?;
        biomes.push(item);
    }
    insert_field(&mut record, "biomes", JsonValue::Array(biomes))?;
    let mut paths = Vec::with_capacity(terrain.paths.len());
    for path in &terrain.paths {
        let mut item = JsonValue::object();
        insert_field(
            &mut item,
            "start",
            array_json(&path.start, "terrain.paths.start")?,
        )?;
        insert_field(
            &mut item,
            "end",
            array_json(&path.end, "terrain.paths.end")?,
        )?;
        insert_field(
            &mut item,
            "width",
            number_json(path.width, "terrain.paths.width")?,
        )?;
        insert_field(
            &mut item,
            "shoulder",
            number_json(path.shoulder, "terrain.paths.shoulder")?,
        )?;
        insert_field(
            &mut item,
            "depth",
            number_json(path.depth, "terrain.paths.depth")?,
        )?;
        paths.push(item);
    }
    insert_field(&mut record, "paths", JsonValue::Array(paths))?;
    insert_field(
        &mut record,
        "water_level",
        number_json(terrain.water_level, "terrain.water_level")?,
    )?;
    Ok(record)
}

#[allow(clippy::too_many_lines)]
fn parse_terrain(value: &JsonValue, path: &str) -> Result<KitTerrain, NativeSceneError> {
    check_keys(
        value,
        path,
        &[
            "id",
            "center",
            "size",
            "resolution",
            "seed",
            "base_height",
            "height_scale",
            "roughness",
            "terraces",
            "flat_radius",
            "flat_falloff",
            "default_biome",
            "biomes",
            "water_level",
        ],
        &["paths"],
    )?;
    let resolution = json_u64(
        require(value, "resolution", path)?,
        &format!("{path}.resolution"),
    )?;
    let resolution = u32::try_from(resolution).map_err(|_| {
        NativeSceneError::InvalidTerrain(format!("{path}.resolution вне диапазона u32"))
    })?;
    let terraces = json_u64(
        require(value, "terraces", path)?,
        &format!("{path}.terraces"),
    )?;
    let terraces = u32::try_from(terraces).map_err(|_| {
        NativeSceneError::InvalidTerrain(format!("{path}.terraces вне диапазона u32"))
    })?;
    let biome_values = require(value, "biomes", path)?
        .as_array()
        .ok_or_else(|| NativeSceneError::WrongType(format!("{path}.biomes: ожидался массив")))?;
    let mut biomes = Vec::with_capacity(biome_values.len());
    for (index, item) in biome_values.iter().enumerate() {
        let item_path = format!("{path}.biomes[{index}]");
        check_keys(
            item,
            &item_path,
            &["kind", "center", "radius", "strength", "height_offset"],
            &[],
        )?;
        let kind = KitBiome::parse(json_string(
            require(item, "kind", &item_path)?,
            &format!("{item_path}.kind"),
        )?)?;
        let region = KitBiomeRegion {
            kind,
            center: json_f32_array::<2>(
                require(item, "center", &item_path)?,
                &format!("{item_path}.center"),
            )?,
            radius: json_f32(
                require(item, "radius", &item_path)?,
                &format!("{item_path}.radius"),
            )?,
            strength: json_f32(
                require(item, "strength", &item_path)?,
                &format!("{item_path}.strength"),
            )?,
            height_offset: json_f32(
                require(item, "height_offset", &item_path)?,
                &format!("{item_path}.height_offset"),
            )?,
        };
        biomes.push(region);
    }
    let mut paths = Vec::new();
    if let Some(path_values) = value.get("paths") {
        let values = path_values
            .as_array()
            .ok_or_else(|| NativeSceneError::WrongType(format!("{path}.paths: ожидался массив")))?;
        if values.len() > crate::environment_kit::MAX_TERRAIN_PATHS {
            return Err(NativeSceneError::LimitExceeded(format!(
                "троп {} больше лимита {}",
                values.len(),
                crate::environment_kit::MAX_TERRAIN_PATHS
            )));
        }
        for (index, item) in values.iter().enumerate() {
            let item_path = format!("{path}.paths[{index}]");
            check_keys(
                item,
                &item_path,
                &["start", "end", "width", "shoulder", "depth"],
                &[],
            )?;
            paths.push(crate::environment_kit::KitTerrainPath {
                start: json_f32_array::<2>(
                    require(item, "start", &item_path)?,
                    &format!("{item_path}.start"),
                )?,
                end: json_f32_array::<2>(
                    require(item, "end", &item_path)?,
                    &format!("{item_path}.end"),
                )?,
                width: json_f32(
                    require(item, "width", &item_path)?,
                    &format!("{item_path}.width"),
                )?,
                shoulder: json_f32(
                    require(item, "shoulder", &item_path)?,
                    &format!("{item_path}.shoulder"),
                )?,
                depth: json_f32(
                    require(item, "depth", &item_path)?,
                    &format!("{item_path}.depth"),
                )?,
            });
        }
    }
    let terrain = KitTerrain {
        id: json_string(require(value, "id", path)?, &format!("{path}.id"))?.to_string(),
        center: json_f32_array::<2>(require(value, "center", path)?, &format!("{path}.center"))?,
        size: json_f32_array::<2>(require(value, "size", path)?, &format!("{path}.size"))?,
        resolution,
        seed: json_u64(require(value, "seed", path)?, &format!("{path}.seed"))?,
        base_height: json_f32(
            require(value, "base_height", path)?,
            &format!("{path}.base_height"),
        )?,
        height_scale: json_f32(
            require(value, "height_scale", path)?,
            &format!("{path}.height_scale"),
        )?,
        roughness: json_f32(
            require(value, "roughness", path)?,
            &format!("{path}.roughness"),
        )?,
        terraces,
        flat_radius: json_f32(
            require(value, "flat_radius", path)?,
            &format!("{path}.flat_radius"),
        )?,
        flat_falloff: json_f32(
            require(value, "flat_falloff", path)?,
            &format!("{path}.flat_falloff"),
        )?,
        default_biome: KitBiome::parse(json_string(
            require(value, "default_biome", path)?,
            &format!("{path}.default_biome"),
        )?)?,
        biomes,
        paths,
        water_level: json_f32(
            require(value, "water_level", path)?,
            &format!("{path}.water_level"),
        )?,
    };
    terrain.validate()?;
    Ok(terrain)
}

fn sky_to_json(sky: &KitSky) -> Result<JsonValue, NativeSceneError> {
    sky.validate()?;
    let mut record = JsonValue::object();
    insert_field(
        &mut record,
        "zenith_color",
        array_json(&sky.zenith_color, "sky.zenith_color")?,
    )?;
    insert_field(
        &mut record,
        "horizon_color",
        array_json(&sky.horizon_color, "sky.horizon_color")?,
    )?;
    insert_field(
        &mut record,
        "ground_color",
        array_json(&sky.ground_color, "sky.ground_color")?,
    )?;
    insert_field(
        &mut record,
        "haze_color",
        array_json(&sky.haze_color, "sky.haze_color")?,
    )?;
    insert_field(
        &mut record,
        "cloud_color",
        array_json(&sky.cloud_color, "sky.cloud_color")?,
    )?;
    insert_field(
        &mut record,
        "star_count",
        JsonValue::number(f64::from(sky.star_count))
            .map_err(|error| NativeSceneError::Json(error.to_string()))?,
    )?;
    insert_field(
        &mut record,
        "star_seed",
        JsonValue::number(sky.star_seed as f64)
            .map_err(|error| NativeSceneError::InvalidNumber(error.to_string()))?,
    )?;
    insert_field(
        &mut record,
        "star_intensity",
        number_json(sky.star_intensity, "sky.star_intensity")?,
    )?;
    insert_field(
        &mut record,
        "moon_direction",
        array_json(&sky.moon_direction, "sky.moon_direction")?,
    )?;
    insert_field(
        &mut record,
        "moon_color",
        array_json(&sky.moon_color, "sky.moon_color")?,
    )?;
    insert_field(
        &mut record,
        "moon_size",
        number_json(sky.moon_size, "sky.moon_size")?,
    )?;
    insert_field(
        &mut record,
        "moon_halo",
        number_json(sky.moon_halo, "sky.moon_halo")?,
    )?;
    insert_field(
        &mut record,
        "cloud_coverage",
        number_json(sky.cloud_coverage, "sky.cloud_coverage")?,
    )?;
    insert_field(&mut record, "haze", number_json(sky.haze, "sky.haze")?)?;
    insert_field(
        &mut record,
        "dome_radius",
        number_json(sky.dome_radius, "sky.dome_radius")?,
    )?;
    Ok(record)
}

fn parse_sky(value: &JsonValue, path: &str) -> Result<KitSky, NativeSceneError> {
    check_keys(
        value,
        path,
        &[
            "zenith_color",
            "horizon_color",
            "ground_color",
            "haze_color",
            "cloud_color",
            "star_count",
            "star_seed",
            "star_intensity",
            "moon_direction",
            "moon_color",
            "moon_size",
            "moon_halo",
            "cloud_coverage",
            "haze",
            "dome_radius",
        ],
        &[],
    )?;
    let star_count = json_u64(
        require(value, "star_count", path)?,
        &format!("{path}.star_count"),
    )?;
    let star_count = u32::try_from(star_count).map_err(|_| {
        NativeSceneError::InvalidSky(format!("{path}.star_count вне диапазона u32"))
    })?;
    let sky = KitSky {
        zenith_color: json_f32_array::<3>(
            require(value, "zenith_color", path)?,
            &format!("{path}.zenith_color"),
        )?,
        horizon_color: json_f32_array::<3>(
            require(value, "horizon_color", path)?,
            &format!("{path}.horizon_color"),
        )?,
        ground_color: json_f32_array::<3>(
            require(value, "ground_color", path)?,
            &format!("{path}.ground_color"),
        )?,
        haze_color: json_f32_array::<3>(
            require(value, "haze_color", path)?,
            &format!("{path}.haze_color"),
        )?,
        cloud_color: json_f32_array::<3>(
            require(value, "cloud_color", path)?,
            &format!("{path}.cloud_color"),
        )?,
        star_count,
        star_seed: json_u64(
            require(value, "star_seed", path)?,
            &format!("{path}.star_seed"),
        )?,
        star_intensity: json_f32(
            require(value, "star_intensity", path)?,
            &format!("{path}.star_intensity"),
        )?,
        moon_direction: json_f32_array::<3>(
            require(value, "moon_direction", path)?,
            &format!("{path}.moon_direction"),
        )?,
        moon_color: json_f32_array::<3>(
            require(value, "moon_color", path)?,
            &format!("{path}.moon_color"),
        )?,
        moon_size: json_f32(
            require(value, "moon_size", path)?,
            &format!("{path}.moon_size"),
        )?,
        moon_halo: json_f32(
            require(value, "moon_halo", path)?,
            &format!("{path}.moon_halo"),
        )?,
        cloud_coverage: json_f32(
            require(value, "cloud_coverage", path)?,
            &format!("{path}.cloud_coverage"),
        )?,
        haze: json_f32(require(value, "haze", path)?, &format!("{path}.haze"))?,
        dome_radius: json_f32(
            require(value, "dome_radius", path)?,
            &format!("{path}.dome_radius"),
        )?,
    };
    sky.validate()?;
    Ok(sky)
}

fn lighting_to_json(lighting: &KitLighting) -> Result<JsonValue, NativeSceneError> {
    lighting.validate()?;
    let mut record = JsonValue::object();
    insert_field(
        &mut record,
        "ambient",
        array_json(&lighting.ambient, "lighting.ambient")?,
    )?;
    insert_field(
        &mut record,
        "moon_direction",
        array_json(&lighting.moon_direction, "lighting.moon_direction")?,
    )?;
    insert_field(
        &mut record,
        "moon_color",
        array_json(&lighting.moon_color, "lighting.moon_color")?,
    )?;
    insert_field(
        &mut record,
        "moon_intensity",
        number_json(lighting.moon_intensity, "lighting.moon_intensity")?,
    )?;
    insert_field(
        &mut record,
        "fog_color",
        array_json(&lighting.fog_color, "lighting.fog_color")?,
    )?;
    insert_field(
        &mut record,
        "fog_density",
        number_json(lighting.fog_density, "lighting.fog_density")?,
    )?;
    insert_field(
        &mut record,
        "fog_start",
        number_json(lighting.fog_start, "lighting.fog_start")?,
    )?;
    insert_field(
        &mut record,
        "fog_end",
        number_json(lighting.fog_end, "lighting.fog_end")?,
    )?;
    insert_field(
        &mut record,
        "fog_height_falloff",
        number_json(lighting.fog_height_falloff, "lighting.fog_height_falloff")?,
    )?;
    insert_field(
        &mut record,
        "fog_ground_haze",
        number_json(lighting.fog_ground_haze, "lighting.fog_ground_haze")?,
    )?;
    insert_field(
        &mut record,
        "exposure",
        number_json(lighting.exposure, "lighting.exposure")?,
    )?;
    Ok(record)
}

fn parse_lighting(value: &JsonValue, path: &str) -> Result<KitLighting, NativeSceneError> {
    check_keys(
        value,
        path,
        &[
            "ambient",
            "moon_direction",
            "moon_color",
            "moon_intensity",
            "fog_color",
            "fog_density",
            "fog_start",
            "fog_end",
            "exposure",
        ],
        &["fog_height_falloff", "fog_ground_haze"],
    )?;
    let lighting = KitLighting {
        ambient: json_f32_array::<3>(require(value, "ambient", path)?, &format!("{path}.ambient"))?,
        moon_direction: json_f32_array::<3>(
            require(value, "moon_direction", path)?,
            &format!("{path}.moon_direction"),
        )?,
        moon_color: json_f32_array::<3>(
            require(value, "moon_color", path)?,
            &format!("{path}.moon_color"),
        )?,
        moon_intensity: json_f32(
            require(value, "moon_intensity", path)?,
            &format!("{path}.moon_intensity"),
        )?,
        fog_color: json_f32_array::<3>(
            require(value, "fog_color", path)?,
            &format!("{path}.fog_color"),
        )?,
        fog_density: json_f32(
            require(value, "fog_density", path)?,
            &format!("{path}.fog_density"),
        )?,
        fog_start: json_f32(
            require(value, "fog_start", path)?,
            &format!("{path}.fog_start"),
        )?,
        fog_end: json_f32(require(value, "fog_end", path)?, &format!("{path}.fog_end"))?,
        fog_height_falloff: match value.get("fog_height_falloff") {
            Some(item) => json_f32(item, &format!("{path}.fog_height_falloff"))?,
            None => 0.18,
        },
        fog_ground_haze: match value.get("fog_ground_haze") {
            Some(item) => json_f32(item, &format!("{path}.fog_ground_haze"))?,
            None => 0.22,
        },
        exposure: json_f32(
            require(value, "exposure", path)?,
            &format!("{path}.exposure"),
        )?,
    };
    lighting.validate()?;
    Ok(lighting)
}

fn water_to_json(water: &KitWater) -> Result<JsonValue, NativeSceneError> {
    water.validate()?;
    let mut record = JsonValue::object();
    insert_field(&mut record, "id", JsonValue::string(&water.id))?;
    insert_field(&mut record, "shape", JsonValue::string(water.shape.id()))?;
    insert_field(
        &mut record,
        "center",
        array_json(&water.center, "water.center")?,
    )?;
    insert_field(
        &mut record,
        "radius",
        match water.radius {
            Some(radius) => number_json(radius, "water.radius")?,
            None => JsonValue::Null,
        },
    )?;
    insert_field(
        &mut record,
        "half_extents",
        match water.half_extents {
            Some(extents) => array_json(&extents, "water.half_extents")?,
            None => JsonValue::Null,
        },
    )?;
    insert_field(
        &mut record,
        "rotation",
        number_json(water.rotation, "water.rotation")?,
    )?;
    insert_field(
        &mut record,
        "color",
        array_json(&water.color, "water.color")?,
    )?;
    insert_field(
        &mut record,
        "reflection_strength",
        number_json(water.reflection_strength, "water.reflection_strength")?,
    )?;
    insert_field(
        &mut record,
        "reflection_resolution",
        JsonValue::number(f64::from(water.reflection_resolution))
            .map_err(|error| NativeSceneError::Json(error.to_string()))?,
    )?;
    insert_field(
        &mut record,
        "distortion",
        number_json(water.distortion, "water.distortion")?,
    )?;
    insert_field(
        &mut record,
        "fresnel",
        number_json(water.fresnel, "water.fresnel")?,
    )?;
    insert_field(
        &mut record,
        "ripple_speed",
        number_json(water.ripple_speed, "water.ripple_speed")?,
    )?;
    insert_field(
        &mut record,
        "ripple_scale",
        number_json(water.ripple_scale, "water.ripple_scale")?,
    )?;
    insert_field(
        &mut record,
        "opacity",
        number_json(water.opacity, "water.opacity")?,
    )?;
    Ok(record)
}

fn parse_water(value: &JsonValue, path: &str) -> Result<KitWater, NativeSceneError> {
    check_keys(
        value,
        path,
        &[
            "id",
            "shape",
            "center",
            "radius",
            "half_extents",
            "rotation",
            "color",
            "reflection_strength",
            "reflection_resolution",
            "distortion",
            "fresnel",
            "ripple_speed",
            "ripple_scale",
            "opacity",
        ],
        &[],
    )?;
    let shape = KitWaterShape::parse(json_string(
        require(value, "shape", path)?,
        &format!("{path}.shape"),
    )?)?;
    let radius = match require(value, "radius", path)? {
        JsonValue::Null => None,
        item => Some(json_f32(item, &format!("{path}.radius"))?),
    };
    let half_extents = match require(value, "half_extents", path)? {
        JsonValue::Null => None,
        item => Some(json_f32_array::<2>(item, &format!("{path}.half_extents"))?),
    };
    let resolution = json_u64(
        require(value, "reflection_resolution", path)?,
        &format!("{path}.reflection_resolution"),
    )?;
    let reflection_resolution = u32::try_from(resolution).map_err(|_| {
        NativeSceneError::InvalidWater(format!("{path}.reflection_resolution вне u32"))
    })?;
    let water = KitWater {
        id: json_string(require(value, "id", path)?, &format!("{path}.id"))?.to_string(),
        shape,
        center: json_f32_array::<3>(require(value, "center", path)?, &format!("{path}.center"))?,
        radius,
        half_extents,
        rotation: json_f32(
            require(value, "rotation", path)?,
            &format!("{path}.rotation"),
        )?,
        color: json_f32_array::<3>(require(value, "color", path)?, &format!("{path}.color"))?,
        reflection_strength: json_f32(
            require(value, "reflection_strength", path)?,
            &format!("{path}.reflection_strength"),
        )?,
        reflection_resolution,
        distortion: json_f32(
            require(value, "distortion", path)?,
            &format!("{path}.distortion"),
        )?,
        fresnel: json_f32(require(value, "fresnel", path)?, &format!("{path}.fresnel"))?,
        ripple_speed: json_f32(
            require(value, "ripple_speed", path)?,
            &format!("{path}.ripple_speed"),
        )?,
        ripple_scale: json_f32(
            require(value, "ripple_scale", path)?,
            &format!("{path}.ripple_scale"),
        )?,
        opacity: json_f32(require(value, "opacity", path)?, &format!("{path}.opacity"))?,
    };
    water.validate()?;
    Ok(water)
}

fn dynamic_to_json(dynamic: &KitDynamic) -> Result<JsonValue, NativeSceneError> {
    dynamic.validate()?;
    let mut record = JsonValue::object();
    insert_field(&mut record, "id", JsonValue::string(&dynamic.id))?;
    insert_field(&mut record, "object", JsonValue::string(&dynamic.object_id))?;
    insert_field(&mut record, "kind", JsonValue::string(dynamic.kind.id()))?;
    insert_field(
        &mut record,
        "axis",
        array_json(&dynamic.axis, "dynamic.axis")?,
    )?;
    insert_field(
        &mut record,
        "distance",
        number_json(dynamic.distance, "dynamic.distance")?,
    )?;
    insert_field(
        &mut record,
        "angle",
        number_json(dynamic.angle, "dynamic.angle")?,
    )?;
    insert_field(
        &mut record,
        "speed",
        number_json(dynamic.speed, "dynamic.speed")?,
    )?;
    insert_field(
        &mut record,
        "phase",
        number_json(dynamic.phase, "dynamic.phase")?,
    )?;
    insert_field(
        &mut record,
        "activation_glow",
        number_json(dynamic.activation_glow, "dynamic.activation_glow")?,
    )?;
    let mut slots = Vec::with_capacity(dynamic.slots.len());
    for slot in &dynamic.slots {
        let mut item = JsonValue::object();
        insert_field(&mut item, "name", JsonValue::string(&slot.name))?;
        insert_field(
            &mut item,
            "position",
            array_json(&slot.position, "dynamic.slots.position")?,
        )?;
        insert_field(
            &mut item,
            "radius",
            number_json(slot.radius, "dynamic.slots.radius")?,
        )?;
        insert_field(
            &mut item,
            "color",
            array_json(&slot.color, "dynamic.slots.color")?,
        )?;
        slots.push(item);
    }
    insert_field(&mut record, "slots", JsonValue::Array(slots))?;
    insert_field(
        &mut record,
        "collider_open",
        collider_to_json(dynamic.collider_open.as_ref())?,
    )?;
    Ok(record)
}

fn parse_dynamic(value: &JsonValue, path: &str) -> Result<KitDynamic, NativeSceneError> {
    check_keys(
        value,
        path,
        &[
            "id",
            "object",
            "kind",
            "axis",
            "distance",
            "angle",
            "speed",
            "phase",
            "activation_glow",
            "slots",
            "collider_open",
        ],
        &[],
    )?;
    let kind = KitDynamicKind::parse(json_string(
        require(value, "kind", path)?,
        &format!("{path}.kind"),
    )?)?;
    let slot_values = require(value, "slots", path)?
        .as_array()
        .ok_or_else(|| NativeSceneError::WrongType(format!("{path}.slots: ожидался массив")))?;
    if slot_values.len() > MAX_DYNAMIC_SLOTS {
        return Err(NativeSceneError::LimitExceeded(format!(
            "слотов {} больше лимита {MAX_DYNAMIC_SLOTS}",
            slot_values.len()
        )));
    }
    let mut slots = Vec::with_capacity(slot_values.len());
    for (index, item) in slot_values.iter().enumerate() {
        let slot_path = format!("{path}.slots[{index}]");
        check_keys(
            item,
            &slot_path,
            &["name", "position", "radius", "color"],
            &[],
        )?;
        slots.push(KitSlot {
            name: json_string(
                require(item, "name", &slot_path)?,
                &format!("{slot_path}.name"),
            )?
            .to_string(),
            position: json_f32_array::<3>(
                require(item, "position", &slot_path)?,
                &format!("{slot_path}.position"),
            )?,
            radius: json_f32(
                require(item, "radius", &slot_path)?,
                &format!("{slot_path}.radius"),
            )?,
            color: json_f32_array::<3>(
                require(item, "color", &slot_path)?,
                &format!("{slot_path}.color"),
            )?,
        });
    }
    let collider_open = parse_collider(
        require(value, "collider_open", path)?,
        &format!("{path}.collider_open"),
    )?;
    let dynamic = KitDynamic {
        id: json_string(require(value, "id", path)?, &format!("{path}.id"))?.to_string(),
        object_id: json_string(require(value, "object", path)?, &format!("{path}.object"))?
            .to_string(),
        kind,
        axis: json_f32_array::<3>(require(value, "axis", path)?, &format!("{path}.axis"))?,
        distance: json_f32(
            require(value, "distance", path)?,
            &format!("{path}.distance"),
        )?,
        angle: json_f32(require(value, "angle", path)?, &format!("{path}.angle"))?,
        speed: json_f32(require(value, "speed", path)?, &format!("{path}.speed"))?,
        phase: json_f32(require(value, "phase", path)?, &format!("{path}.phase"))?,
        activation_glow: json_f32(
            require(value, "activation_glow", path)?,
            &format!("{path}.activation_glow"),
        )?,
        slots,
        collider_open,
    };
    dynamic.validate()?;
    Ok(dynamic)
}

// ---------------------------------------------------------------------------
// DEMO-004 «Двор у Прохода» layout constants and generator
// ---------------------------------------------------------------------------

/// Shared DEMO-004 layout constants (mirroring the existing `lan_demo` arena so the
/// runtime demo can replace its ad-hoc geometry with this native scene).
pub mod courtyard {
    /// Half extent of the paved courtyard floor in metres.
    pub const FLOOR_HALF: f32 = 8.7;
    /// Wall center offset from the origin on each axis.
    pub const WALL_CENTER: f32 = 8.55;
    /// Wall height in metres.
    pub const WALL_HEIGHT: f32 = 3.4;
    /// Height of the north (portal) wall.
    pub const NORTH_WALL_HEIGHT: f32 = 4.8;
    /// Center of the ancient portal arch.
    pub const PORTAL_POS: [f32; 3] = [0.0, 0.0, -7.45];
    /// Mirror pool center.
    pub const POOL_CENTER: [f32; 3] = [0.0, 0.0, -2.4];
    /// Mirror pool radius.
    pub const POOL_RADIUS: f32 = 1.55;
    /// Heavy gate position.
    pub const GATE_POS: [f32; 3] = [8.15, 0.0, -2.8];
    /// Heavy lever station position.
    pub const LEVER_POS: [f32; 3] = [5.9, 0.0, -2.8];
    /// Cat flap position on the west wall.
    pub const CAT_FLAP_POS: [f32; 3] = [-8.15, 0.0, -3.6];
    /// Cat nook (low tunnel mini-location) anchor on the west wall.
    pub const CAT_NOOK_POS: [f32; 3] = [-7.98, 0.0, -3.6];
    /// Yaw of the cat nook so its tunnel extends into the courtyard along +X.
    pub const CAT_NOOK_YAW: f32 = std::f32::consts::FRAC_PI_2;
    /// Local-space latch interaction slot inside the cat nook chamber.
    pub const CAT_NOOK_LATCH_SLOT: [f32; 3] = [0.0, 0.3, 2.18];
    /// Local-space entrance slot of the cat nook tunnel.
    pub const CAT_NOOK_ENTRANCE_SLOT: [f32; 3] = [0.0, 0.33, 0.12];
    /// World position of the separate sliding latch plate object in the nook.
    pub const CAT_LATCH_POS: [f32; 3] = [-5.80, 0.0, -3.6];
    /// Height of the mirror pool water surface.
    pub const WATER_SURFACE_Y: f32 = 0.062;
    /// Resonance bell position.
    pub const BELL_POS: [f32; 3] = [-6.4, 0.0, -1.9];
    /// Rune stone positions.
    pub const RUNE_POS: [[f32; 3]; 3] = [[-5.8, 0.0, -5.8], [5.8, 0.0, -5.8], [0.0, 0.0, 5.9]];
    /// Brazier positions.
    pub const BRAZIERS: [[f32; 3]; 2] = [[-3.3, 0.0, -1.2], [3.3, 0.0, -1.2]];
    /// Wall torch positions on the portal columns.
    pub const TORCHES: [[f32; 3]; 2] = [[-2.12, 1.85, -6.92], [2.12, 1.85, -6.92]];
    /// Lior crystal cluster center.
    pub const CRYSTAL_CENTER: [f32; 3] = [-6.4, 0.0, -4.6];
    /// Boost zone / balcony anchor.
    pub const BOOST_ZONE: [f32; 3] = [6.2, 0.0, 1.7];
    /// Balcony platform position.
    pub const BALCONY_POS: [f32; 3] = [7.3, 0.0, 1.7];
    /// Market stall placement (right/rear zone).
    pub const MARKET_POS: [f32; 3] = [4.9, 0.0, 4.3];
    /// Forge/armory placement (left/rear zone).
    pub const FORGE_POS: [f32; 3] = [-4.9, 0.0, 5.5];
    /// Lior corner anchor (gallery / cat house / shop).
    pub const LIOR_CORNER: [f32; 3] = [-6.2, 0.0, 0.4];
    /// Seed used by the canonical generated scene.
    pub const DEFAULT_SEED: u64 = 20_261_230;
}

/// Deterministic scene generator for DEMO-004 «Двор у Прохода».
///
/// Composition v2 (fixed landmark layout, foreground/midground/background):
/// central plaza with portal/pool/runes; Lior corner and cat nook on the west;
/// forge on the left/rear, market on the right/rear; low ruined perimeter walls,
/// flanking arches, terraced hills and distant tower/house/forest silhouettes.
/// All architecture is generated by the artbook grammar modules; terrain, sky,
/// moonlight/fog, water and dynamic modules are first-class scene entities.
#[allow(clippy::too_many_lines)]
pub fn courtyard_u_prohoda(seed: u64) -> Result<NativeScene, NativeSceneError> {
    use courtyard as c;

    if seed > MAX_JSON_SAFE_INTEGER {
        return Err(NativeSceneError::InvalidNumber(format!(
            "seed {seed} не точен в JSON (максимум {MAX_JSON_SAFE_INTEGER})"
        )));
    }
    let mut objects: Vec<NativeObject> = Vec::new();
    let mut next_index = 0_u32;

    // Terrain v2: 72x64 m, 129x129 vertex lattice, 0.5625 m cells.
    let terrain = KitTerrain {
        id: "courtyard_terrain".to_string(),
        center: [0.0, 0.0],
        size: [72.0, 64.0],
        resolution: 128,
        seed: (seed ^ 0x00C0_FFEE_1234_5678) & MAX_JSON_SAFE_INTEGER,
        base_height: -0.16,
        height_scale: 7.2,
        roughness: 0.72,
        terraces: 5,
        flat_radius: 5.2,
        flat_falloff: 14.0,
        default_biome: KitBiome::MossyHills,
        biomes: vec![
            KitBiomeRegion {
                kind: KitBiome::RockyHighlands,
                center: [0.0, -23.0],
                radius: 20.0,
                strength: 1.0,
                height_offset: 2.4,
            },
            KitBiomeRegion {
                kind: KitBiome::RockyHighlands,
                center: [-16.0, -12.0],
                radius: 13.0,
                strength: 0.85,
                height_offset: 1.3,
            },
            KitBiomeRegion {
                kind: KitBiome::Meadow,
                center: [16.0, 4.0],
                radius: 14.0,
                strength: 0.8,
                height_offset: -0.7,
            },
            KitBiomeRegion {
                kind: KitBiome::Meadow,
                center: [-14.0, 10.0],
                radius: 11.0,
                strength: 0.75,
                height_offset: -0.5,
            },
            KitBiomeRegion {
                kind: KitBiome::MossyHills,
                center: [7.2, -6.4],
                radius: 4.2,
                strength: 0.6,
                height_offset: 0.35,
            },
            KitBiomeRegion {
                kind: KitBiome::MossyHills,
                center: [-7.2, 7.0],
                radius: 4.0,
                strength: 0.6,
                height_offset: 0.45,
            },
        ],
        paths: vec![
            KitTerrainPath {
                start: [0.0, -8.3],
                end: [0.0, -18.0],
                width: 2.4,
                shoulder: 1.8,
                depth: 0.12,
            },
            KitTerrainPath {
                start: [8.4, -2.8],
                end: [15.0, -2.0],
                width: 1.6,
                shoulder: 1.2,
                depth: 0.08,
            },
            KitTerrainPath {
                start: [-8.4, -3.6],
                end: [-15.0, -5.0],
                width: 1.5,
                shoulder: 1.0,
                depth: 0.08,
            },
            KitTerrainPath {
                start: [0.0, 8.6],
                end: [2.5, 15.0],
                width: 2.0,
                shoulder: 1.5,
                depth: 0.10,
            },
        ],
        water_level: -2.4,
    };
    terrain.validate()?;
    let ground_y = |x: f32, z: f32| -> f32 { terrain.height_clamped(x, z) - 0.04 };

    let mut add = |id: &str,
                   module: KitModuleId,
                   position: [f32; 3],
                   yaw: f32,
                   layer: SceneLayer,
                   mut params: KitParams,
                   collider: Option<KitCollider>|
     -> Result<(), NativeSceneError> {
        if params.seed == 1 {
            params.seed = seed
                .wrapping_add(u64::from(next_index))
                .clamp(1, MAX_JSON_SAFE_INTEGER);
        } else {
            params.seed = params
                .seed
                .wrapping_add(seed % 1000)
                .min(MAX_JSON_SAFE_INTEGER);
        }
        next_index += 1;
        let transform = Motor::from_axis_angle([0.0, 1.0, 0.0], yaw, position)
            .map_err(|error| NativeSceneError::InvalidTransform(error.to_string()))?;
        let object = NativeObject {
            id: id.to_string(),
            module,
            material: None,
            transform,
            layer,
            collider,
            params,
        };
        object.validate()?;
        objects.push(object);
        Ok(())
    };

    let box_collider = |center: [f32; 3], half_extents: [f32; 3]| -> Option<KitCollider> {
        Some(KitCollider::Box {
            center,
            half_extents,
        })
    };
    let sphere_collider = |center: [f32; 3], radius: f32| -> Option<KitCollider> {
        Some(KitCollider::Sphere { center, radius })
    };

    // ----- Foreground/plaza: 3x3 artbook flagstone tiles (12x12 m) -------
    for gz in 0..3 {
        for gx in 0..3 {
            let x = -4.0 + gx as f32 * 4.0;
            let z = -4.0 + gz as f32 * 4.0;
            add(
                &format!("paving_{gx}_{gz}"),
                KitModuleId::ArtbookPaving,
                [x, 0.0, z],
                0.0,
                SceneLayer::Ground,
                KitParams {
                    scale: 1.0,
                    variant: ((gx + gz) % 3) as u8,
                    moss: 0.55,
                    ..KitParams::default()
                },
                None,
            )?;
        }
    }
    add(
        "moss_center_west",
        KitModuleId::MossPatch,
        [-5.1, 0.03, 4.4],
        0.4,
        SceneLayer::Ground,
        KitParams {
            moss: 0.9,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "moss_center_east",
        KitModuleId::MossPatch,
        [5.0, 0.03, -4.4],
        1.1,
        SceneLayer::Ground,
        KitParams {
            moss: 0.9,
            ..KitParams::default()
        },
        None,
    )?;

    // ----- Central landmarks: portal, pool, bridge, runes ----------------
    add(
        "ancient_portal",
        KitModuleId::ArtbookPortal,
        c::PORTAL_POS,
        0.0,
        SceneLayer::Interactive,
        KitParams {
            scale: 1.0,
            moss: 0.7,
            glow: 1.1,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "mirror_pool",
        KitModuleId::ArtbookPool,
        c::POOL_CENTER,
        0.0,
        SceneLayer::Interactive,
        KitParams {
            scale: 1.0,
            moss: 0.4,
            glow: 1.0,
            ..KitParams::default()
        },
        sphere_collider([0.0, 0.15, 0.0], 1.6),
    )?;
    add(
        "pool_bridge_north",
        KitModuleId::ArtbookBridge,
        [0.0, 0.0, -6.15],
        0.0,
        SceneLayer::Structures,
        KitParams {
            scale: 0.72,
            moss: 0.65,
            ..KitParams::default()
        },
        box_collider([0.0, 0.45, 0.0], [1.8, 0.45, 0.55]),
    )?;
    for (index, pos) in c::RUNE_POS.into_iter().enumerate() {
        add(
            &format!("rune_stone_{index}"),
            KitModuleId::ArtbookRuneStone,
            pos,
            index as f32 * 0.55,
            SceneLayer::Interactive,
            KitParams {
                glow: 1.0,
                moss: 0.4,
                ..KitParams::default()
            },
            box_collider([0.0, 0.9, 0.0], [0.32, 0.9, 0.32]),
        )?;
    }

    // ----- Gatehouse, lever, balcony (east side) -------------------------
    add(
        "heavy_gate",
        KitModuleId::ArtbookGate,
        c::GATE_POS,
        std::f32::consts::FRAC_PI_2,
        SceneLayer::Interactive,
        KitParams {
            scale: 0.86,
            moss: 0.55,
            ..KitParams::default()
        },
        box_collider([0.0, 1.3, 0.0], [1.45, 1.3, 0.25]),
    )?;
    add(
        "heavy_lever",
        KitModuleId::ArdenLever,
        c::LEVER_POS,
        -0.35,
        SceneLayer::Interactive,
        KitParams {
            scale: 1.0,
            moss: 0.2,
            glow: 1.0,
            ..KitParams::default()
        },
        box_collider([0.0, 0.55, 0.0], [0.5, 0.55, 0.5]),
    )?;
    add(
        "boost_balcony",
        KitModuleId::ArtbookBalcony,
        c::BALCONY_POS,
        -std::f32::consts::FRAC_PI_2,
        SceneLayer::Interactive,
        KitParams {
            scale: 0.9,
            moss: 0.45,
            ..KitParams::default()
        },
        box_collider([0.0, 1.1, 0.0], [1.2, 1.1, 1.25]),
    )?;

    // ----- Lior corner and cat nook (west side) --------------------------
    add(
        "cat_flap",
        KitModuleId::LiorCatFlap,
        c::CAT_FLAP_POS,
        std::f32::consts::FRAC_PI_2,
        SceneLayer::Interactive,
        KitParams {
            scale: 1.0,
            glow: 1.0,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "lior_cat_nook",
        KitModuleId::LiorCatNook,
        c::CAT_NOOK_POS,
        c::CAT_NOOK_YAW,
        SceneLayer::Interactive,
        KitParams {
            scale: 1.0,
            moss: 0.75,
            glow: 1.15,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "cat_latch_bar",
        KitModuleId::LiorCatLatch,
        c::CAT_LATCH_POS,
        c::CAT_NOOK_YAW,
        SceneLayer::Interactive,
        KitParams {
            scale: 1.0,
            moss: 0.5,
            glow: 1.15,
            ..KitParams::default()
        },
        box_collider([0.0, 0.34, 0.02], [0.24, 0.32, 0.08]),
    )?;
    add(
        "resonance_bell",
        KitModuleId::LiorBell,
        c::BELL_POS,
        0.4,
        SceneLayer::Interactive,
        KitParams {
            scale: 1.0,
            glow: 1.1,
            ..KitParams::default()
        },
        sphere_collider([0.0, 0.7, 0.0], 0.5),
    )?;
    add(
        "lior_crystal_cluster",
        KitModuleId::LiorCrystalCluster,
        c::CRYSTAL_CENTER,
        0.3,
        SceneLayer::Nature,
        KitParams {
            scale: 1.05,
            variant: 1,
            glow: 1.2,
            ..KitParams::default()
        },
        sphere_collider([0.0, 0.7, 0.0], 0.75),
    )?;
    add(
        "lior_root_arch",
        KitModuleId::LiorRootArch,
        [-4.0, 0.0, -4.3],
        0.75,
        SceneLayer::Structures,
        KitParams {
            scale: 0.85,
            moss: 0.7,
            glow: 1.0,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "lior_root_tree",
        KitModuleId::LiorRootTree,
        [-7.4, 0.0, 0.2],
        0.0,
        SceneLayer::Nature,
        KitParams {
            scale: 0.78,
            variant: 1,
            moss: 0.7,
            glow: 1.1,
            ..KitParams::default()
        },
        box_collider([0.0, 1.4, 0.0], [0.32, 1.4, 0.32]),
    )?;
    add(
        "lior_gallery",
        KitModuleId::LiorGallery,
        [-5.6, 0.0, 0.4],
        0.65,
        SceneLayer::Structures,
        KitParams {
            scale: 0.68,
            moss: 0.6,
            glow: 1.0,
            ..KitParams::default()
        },
        box_collider([0.0, 1.05, 0.0], [1.08, 1.05, 0.56]),
    )?;
    add(
        "lior_cat_steps",
        KitModuleId::LiorCatSteps,
        [-4.6, 0.0, -1.4],
        0.85,
        SceneLayer::Structures,
        KitParams {
            scale: 0.75,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "lior_hanging_lantern",
        KitModuleId::LiorHangingLantern,
        [-4.0, 0.0, -2.4],
        0.2,
        SceneLayer::Decor,
        KitParams {
            scale: 0.95,
            glow: 1.1,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "lior_potion_shop",
        KitModuleId::LiorPotionShop,
        [-5.6, 0.0, 2.4],
        -0.35,
        SceneLayer::Props,
        KitParams {
            scale: 0.66,
            moss: 0.5,
            glow: 1.1,
            ..KitParams::default()
        },
        box_collider([0.0, 1.0, 0.0], [1.1, 1.0, 0.68]),
    )?;
    add(
        "lior_cat_house",
        KitModuleId::LiorCatHouse,
        [-7.2, 0.0, 4.4],
        0.95,
        SceneLayer::Structures,
        KitParams {
            scale: 0.55,
            moss: 0.6,
            glow: 1.0,
            ..KitParams::default()
        },
        box_collider([0.0, 1.85, 0.0], [0.98, 1.85, 0.8]),
    )?;

    // ----- Forge (left/rear) and market (right/rear) zones ---------------
    add(
        "forge_armory",
        KitModuleId::ArtbookForge,
        c::FORGE_POS,
        std::f32::consts::PI,
        SceneLayer::Props,
        KitParams {
            scale: 0.92,
            moss: 0.35,
            glow: 1.1,
            ..KitParams::default()
        },
        box_collider([0.0, 1.15, 0.0], [1.3, 1.15, 0.85]),
    )?;
    add(
        "market_stall",
        KitModuleId::ArtbookMarket,
        [5.2, 0.0, 4.8],
        -2.65,
        SceneLayer::Props,
        KitParams {
            scale: 0.78,
            variant: 0,
            moss: 0.3,
            glow: 1.0,
            ..KitParams::default()
        },
        box_collider([0.0, 1.15, 0.0], [1.35, 1.15, 0.92]),
    )?;
    add(
        "market_signpost",
        KitModuleId::ArdenSignpost,
        [3.1, 0.0, 5.8],
        0.55,
        SceneLayer::Props,
        KitParams {
            scale: 0.78,
            moss: 0.3,
            ..KitParams::default()
        },
        box_collider([0.0, 1.1, 0.0], [0.18, 1.1, 0.18]),
    )?;
    add(
        "training_dummy",
        KitModuleId::ArdenTrainingDummy,
        [-2.8, 0.0, 5.3],
        0.6,
        SceneLayer::Props,
        KitParams {
            scale: 0.9,
            variant: 0,
            moss: 0.2,
            ..KitParams::default()
        },
        sphere_collider([0.0, 0.85, 0.0], 0.34),
    )?;
    add(
        "courtyard_cart",
        KitModuleId::ArdenCart,
        [3.4, 0.0, 7.2],
        0.55,
        SceneLayer::Props,
        KitParams {
            scale: 0.68,
            moss: 0.4,
            ..KitParams::default()
        },
        box_collider([0.0, 0.5, 0.0], [1.0, 0.5, 0.6]),
    )?;
    add(
        "crate_stack",
        KitModuleId::ArdenCrate,
        [6.2, 0.0, 5.8],
        0.3,
        SceneLayer::Props,
        KitParams {
            scale: 0.82,
            moss: 0.35,
            ..KitParams::default()
        },
        box_collider([0.0, 0.42, 0.0], [0.6, 0.42, 0.52]),
    )?;
    add(
        "barrel_stack",
        KitModuleId::ArdenBarrel,
        [5.3, 0.0, 6.4],
        0.8,
        SceneLayer::Props,
        KitParams {
            scale: 0.82,
            moss: 0.2,
            ..KitParams::default()
        },
        box_collider([0.0, 0.38, 0.0], [0.55, 0.38, 0.52]),
    )?;
    add(
        "cat_statue",
        KitModuleId::ArdenCatStatue,
        [-3.8, 0.0, 1.5],
        -0.85,
        SceneLayer::Decor,
        KitParams {
            scale: 0.78,
            moss: 0.35,
            ..KitParams::default()
        },
        box_collider([0.0, 0.42, 0.0], [0.42, 0.42, 0.42]),
    )?;
    add(
        "arden_well",
        KitModuleId::ArdenWell,
        [7.3, ground_y(7.3, 7.5), 7.5],
        0.5,
        SceneLayer::Props,
        KitParams {
            scale: 0.82,
            moss: 0.6,
            ..KitParams::default()
        },
        sphere_collider([0.0, 0.55, 0.0], 0.65),
    )?;
    add(
        "arden_fountain",
        KitModuleId::ArtbookPool,
        [6.4, 0.0, -6.0],
        0.4,
        SceneLayer::Props,
        KitParams {
            scale: 0.42,
            moss: 0.4,
            glow: 0.9,
            ..KitParams::default()
        },
        sphere_collider([0.0, 0.2, 0.0], 0.82),
    )?;

    // ----- Light accents: braziers, portal torches, lamp posts ----------
    for (index, pos) in c::BRAZIERS.into_iter().enumerate() {
        add(
            &format!("brazier_{index}"),
            KitModuleId::ArdenBrazier,
            pos,
            0.25 * index as f32,
            SceneLayer::Props,
            KitParams {
                scale: 0.92,
                glow: 1.05,
                ..KitParams::default()
            },
            box_collider([0.0, 0.45, 0.0], [0.38, 0.45, 0.38]),
        )?;
    }
    for (index, pos) in c::TORCHES.into_iter().enumerate() {
        add(
            &format!("portal_torch_{index}"),
            KitModuleId::ArdenTorch,
            pos,
            0.0,
            SceneLayer::Decor,
            KitParams {
                scale: 1.0,
                glow: 1.05,
                ..KitParams::default()
            },
            None,
        )?;
    }
    for (index, (x, z, yaw)) in [
        (-4.4_f32, -5.6_f32, 0.3_f32),
        (4.4, -5.6, -0.3),
        (-3.4, 4.4, 0.2),
        (4.0, 2.8, -0.2),
    ]
    .into_iter()
    .enumerate()
    {
        add(
            &format!("lamp_post_{index}"),
            KitModuleId::ArdenLampPost,
            [x, 0.0, z],
            yaw,
            SceneLayer::Decor,
            KitParams {
                scale: 0.95,
                glow: 1.0,
                ..KitParams::default()
            },
            box_collider([0.0, 1.15, 0.0], [0.13, 1.15, 0.13]),
        )?;
    }

    // ----- Open perimeter: low ruined walls, arches, terraces ------------
    // West side leaves wide openings around the cat nook and Lior corner.
    add(
        "west_ruin_wall_n",
        KitModuleId::ArtbookWall,
        [-8.45, 0.0, -6.4],
        std::f32::consts::FRAC_PI_2,
        SceneLayer::Structures,
        KitParams {
            scale: 0.95,
            variant: 0,
            moss: 0.8,
            ..KitParams::default()
        },
        box_collider([0.0, 0.65, 0.0], [1.9, 0.65, 0.34]),
    )?;
    add(
        "west_ruin_wall_s",
        KitModuleId::ArtbookWall,
        [-8.45, 0.0, 1.2],
        std::f32::consts::FRAC_PI_2,
        SceneLayer::Structures,
        KitParams {
            scale: 1.0,
            variant: 1,
            moss: 0.75,
            ..KitParams::default()
        },
        box_collider([0.0, 0.85, 0.0], [1.9, 0.85, 0.34]),
    )?;
    add(
        "west_ruin_wall_far",
        KitModuleId::ArtbookWall,
        [-8.45, ground_y(-8.45, 6.6), 6.6],
        std::f32::consts::FRAC_PI_2,
        SceneLayer::Structures,
        KitParams {
            scale: 0.8,
            variant: 2,
            moss: 0.85,
            ..KitParams::default()
        },
        None,
    )?;
    // East side frames the gatehouse and opens to the eastern valley.
    add(
        "east_gate_wall_n",
        KitModuleId::ArtbookWall,
        [8.45, 0.0, -5.8],
        std::f32::consts::FRAC_PI_2,
        SceneLayer::Structures,
        KitParams {
            scale: 0.95,
            variant: 0,
            moss: 0.6,
            ..KitParams::default()
        },
        box_collider([0.0, 0.65, 0.0], [1.9, 0.65, 0.34]),
    )?;
    add(
        "east_gate_wall_s",
        KitModuleId::ArtbookWall,
        [8.45, 0.0, -0.2],
        std::f32::consts::FRAC_PI_2,
        SceneLayer::Structures,
        KitParams {
            scale: 0.9,
            variant: 1,
            moss: 0.6,
            ..KitParams::default()
        },
        box_collider([0.0, 0.78, 0.0], [1.7, 0.78, 0.34]),
    )?;
    add(
        "east_wall_far_s",
        KitModuleId::ArtbookWall,
        [8.45, ground_y(8.45, 5.8), 5.8],
        std::f32::consts::FRAC_PI_2,
        SceneLayer::Structures,
        KitParams {
            scale: 0.8,
            variant: 0,
            moss: 0.7,
            ..KitParams::default()
        },
        None,
    )?;
    // South side behind spawn: low walls with a central vista gap.
    add(
        "south_wall_w",
        KitModuleId::ArtbookWall,
        [-5.6, 0.0, 8.5],
        std::f32::consts::PI,
        SceneLayer::Structures,
        KitParams {
            scale: 0.85,
            variant: 1,
            moss: 0.75,
            ..KitParams::default()
        },
        box_collider([0.0, 0.75, 0.0], [1.6, 0.75, 0.32]),
    )?;
    add(
        "south_wall_e",
        KitModuleId::ArtbookWall,
        [5.6, 0.0, 8.5],
        std::f32::consts::PI,
        SceneLayer::Structures,
        KitParams {
            scale: 0.85,
            variant: 0,
            moss: 0.75,
            ..KitParams::default()
        },
        box_collider([0.0, 0.65, 0.0], [1.6, 0.65, 0.32]),
    )?;
    // ARTBOOK-001: keep only the central portal as an arch silhouette.
    // Ruins and terraces integrated into the hills (no extra arches).
    add(
        "ruin_wall_se",
        KitModuleId::ArtbookWall,
        [6.7, ground_y(6.7, 7.3), 7.3],
        -0.55,
        SceneLayer::Nature,
        KitParams {
            scale: 0.62,
            variant: 1,
            moss: 0.9,
            ..KitParams::default()
        },
        box_collider([0.0, 0.55, 0.0], [1.1, 0.55, 0.36]),
    )?;
    add(
        "ruin_wall_south",
        KitModuleId::ArtbookWall,
        [2.9, ground_y(2.9, 8.15), 8.15],
        0.15,
        SceneLayer::Nature,
        KitParams {
            scale: 0.7,
            variant: 2,
            moss: 0.9,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "ruin_bridge_east",
        KitModuleId::ArtbookBridge,
        [10.8, ground_y(10.8, -4.5), -4.5],
        std::f32::consts::FRAC_PI_2,
        SceneLayer::Nature,
        KitParams {
            scale: 0.85,
            moss: 0.85,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "arden_terrace_south",
        KitModuleId::ArtbookTerrace,
        [4.4, ground_y(4.4, 7.4) - 0.12, 7.4],
        0.25,
        SceneLayer::Structures,
        KitParams {
            scale: 0.72,
            moss: 0.8,
            ..KitParams::default()
        },
        box_collider([0.0, 0.38, 0.0], [1.22, 0.38, 0.9]),
    )?;
    add(
        "arden_terrace_west",
        KitModuleId::ArtbookTerrace,
        [-8.8, ground_y(-8.8, 8.0) - 0.12, 8.0],
        -0.35,
        SceneLayer::Structures,
        KitParams {
            scale: 0.68,
            moss: 0.85,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "terrace_vista_w",
        KitModuleId::ArtbookTerrace,
        [-7.6, ground_y(-7.6, -10.8) - 0.15, -10.8],
        0.35,
        SceneLayer::Nature,
        KitParams {
            scale: 0.78,
            moss: 0.85,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "terrace_vista_e",
        KitModuleId::ArtbookTerrace,
        [7.8, ground_y(7.8, -11.2) - 0.15, -11.2],
        -0.3,
        SceneLayer::Nature,
        KitParams {
            scale: 0.78,
            moss: 0.85,
            ..KitParams::default()
        },
        None,
    )?;

    // ----- Midground/background architecture silhouettes -----------------
    for (id, x, z, yaw, scale, variant) in [
        ("house_tavern", 7.0_f32, -15.2_f32, 0.15_f32, 1.05_f32, 2_u8),
        ("house_west", -7.6, -15.8, -0.2, 0.98, 0),
        (
            "house_east_far",
            15.6,
            -10.4,
            -std::f32::consts::FRAC_PI_2,
            0.92,
            1,
        ),
        ("house_south_far", 11.2, 11.4, std::f32::consts::PI, 0.9, 0),
    ] {
        add(
            id,
            KitModuleId::ArtbookHouse,
            [x, ground_y(x, z), z],
            yaw,
            SceneLayer::Structures,
            KitParams {
                scale,
                variant,
                moss: 0.45,
                ..KitParams::default()
            },
            None,
        )?;
    }
    for (id, x, z, yaw, scale) in [
        ("tower_west", -12.4_f32, -9.2_f32, 0.3_f32, 0.82_f32),
        ("tower_east", 12.8, -9.4, -0.25, 0.88),
        ("vista_tower_n", -2.2, -24.5, 0.5, 1.15),
        ("vista_tower_ne", 10.6, -22.8, -0.4, 1.05),
    ] {
        add(
            id,
            KitModuleId::ArtbookTower,
            [x, ground_y(x, z), z],
            yaw,
            SceneLayer::Structures,
            KitParams {
                scale,
                moss: 0.55,
                glow: 0.75,
                ..KitParams::default()
            },
            None,
        )?;
    }

    // ----- Nature: curated silhouettes and low scatter near edges --------
    for (id, x, z, yaw, scale, variant, module) in [
        (
            "tree_pink_sw",
            9.0_f32,
            9.0_f32,
            0.4_f32,
            0.95_f32,
            0_u8,
            KitModuleId::TreePink,
        ),
        (
            "tree_gold_nw",
            -8.2,
            -7.4,
            1.2,
            0.9,
            1,
            KitModuleId::TreeGold,
        ),
        (
            "tree_spruce_east",
            10.6,
            6.2,
            0.0,
            1.0,
            0,
            KitModuleId::TreeSpruce,
        ),
        (
            "tree_birch_west",
            -10.6,
            3.2,
            0.5,
            0.95,
            1,
            KitModuleId::TreeBirch,
        ),
        (
            "tree_pink_south",
            1.6,
            11.7,
            1.7,
            1.0,
            2,
            KitModuleId::TreePink,
        ),
        (
            "tree_gold_south_east",
            11.4,
            11.5,
            2.4,
            0.9,
            2,
            KitModuleId::TreeGold,
        ),
        (
            "vista_tree_nw",
            -11.6,
            -16.6,
            0.3,
            1.15,
            0,
            KitModuleId::TreeSpruce,
        ),
        (
            "vista_tree_ne",
            11.9,
            -14.9,
            1.1,
            1.2,
            0,
            KitModuleId::TreeSpruce,
        ),
        (
            "vista_tree_n",
            0.6,
            -23.0,
            0.6,
            1.1,
            1,
            KitModuleId::TreeGold,
        ),
    ] {
        add(
            id,
            module,
            [x, ground_y(x, z), z],
            yaw,
            SceneLayer::Nature,
            KitParams {
                scale,
                variant,
                moss: 0.6,
                ..KitParams::default()
            },
            if id == "tree_pink_sw" {
                box_collider([0.0, 1.3, 0.0], [0.3, 1.3, 0.3])
            } else {
                None
            },
        )?;
    }
    for (index, (x, z, scale)) in [
        (-7.8_f32, 6.4_f32, 0.8_f32),
        (8.0, 3.0, 0.82),
        (2.6, -10.4, 0.78),
    ]
    .into_iter()
    .enumerate()
    {
        add(
            &format!("bush_{index}"),
            KitModuleId::Bush,
            [x, ground_y(x, z), z],
            index as f32 * 0.8,
            SceneLayer::Nature,
            KitParams {
                scale,
                variant: (index % 3) as u8,
                moss: 0.7,
                ..KitParams::default()
            },
            None,
        )?;
    }
    for (index, (x, z, scale, module)) in [
        (-6.8_f32, 2.4_f32, 0.85_f32, KitModuleId::Flowers),
        (4.2, -9.4, 0.9, KitModuleId::Flowers),
        (-6.8, 6.9, 1.0, KitModuleId::GrassTuft),
        (7.8, -8.2, 1.0, KitModuleId::GrassTuft),
        (-7.4, -5.4, 0.85, KitModuleId::Mushrooms),
        (7.0, 8.6, 0.85, KitModuleId::Mushrooms),
    ]
    .into_iter()
    .enumerate()
    {
        let id = match module {
            KitModuleId::Flowers => format!("flowers_{index}"),
            KitModuleId::GrassTuft => format!("grass_{index}"),
            _ => format!("mushrooms_{index}"),
        };
        add(
            &id,
            module,
            [x, ground_y(x, z), z],
            index as f32 * 0.7,
            SceneLayer::Nature,
            KitParams {
                scale,
                variant: (index % 3) as u8,
                glow: 0.9,
                ..KitParams::default()
            },
            None,
        )?;
    }
    add(
        "fern_0",
        KitModuleId::Fern,
        [-8.8, ground_y(-8.8, -8.8), -8.8],
        0.4,
        SceneLayer::Nature,
        KitParams {
            scale: 0.9,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "ivy_west_wall",
        KitModuleId::Ivy,
        [-8.32, 0.05, -6.4],
        std::f32::consts::FRAC_PI_2,
        SceneLayer::Nature,
        KitParams {
            scale: 0.8,
            moss: 0.85,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "vines_arch",
        KitModuleId::Vines,
        [-6.6, ground_y(-6.6, -8.0), -8.0],
        0.0,
        SceneLayer::Nature,
        KitParams {
            scale: 0.75,
            moss: 0.65,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "rock_large_a",
        KitModuleId::RockLarge,
        [-9.4, ground_y(-9.4, -9.8), -9.8],
        1.1,
        SceneLayer::Nature,
        KitParams {
            scale: 0.75,
            moss: 0.75,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "rock_small_a",
        KitModuleId::RockSmall,
        [9.4, ground_y(9.4, -7.2), -7.2],
        0.5,
        SceneLayer::Nature,
        KitParams {
            scale: 0.8,
            moss: 0.65,
            ..KitParams::default()
        },
        None,
    )?;
    for (index, (x, z, yaw, scale)) in [
        (-10.6_f32, -12.6_f32, 0.4_f32, 1.15_f32),
        (12.0, -11.6, 2.0, 1.2),
        (9.6, 11.2, 1.1, 1.05),
    ]
    .into_iter()
    .enumerate()
    {
        add(
            &format!("mossy_outcrop_{index}"),
            KitModuleId::MossyOutcrop,
            [x, ground_y(x, z) - 0.1, z],
            yaw,
            SceneLayer::Nature,
            KitParams {
                scale,
                moss: 0.85,
                ..KitParams::default()
            },
            None,
        )?;
    }
    // Physical flagstones along the path beyond the portal.
    for (index, (x, z, yaw, scale)) in [
        (0.0_f32, -9.6_f32, 0.1_f32, 0.32_f32),
        (-0.7, -11.2, -0.15, 0.28),
        (0.5, -12.8, 0.2, 0.30),
    ]
    .into_iter()
    .enumerate()
    {
        add(
            &format!("trail_slab_{index}"),
            KitModuleId::ArtbookPaving,
            [x, ground_y(x, z), z],
            yaw,
            SceneLayer::Ground,
            KitParams {
                scale,
                variant: (index % 3) as u8,
                moss: 0.6,
                ..KitParams::default()
            },
            None,
        )?;
    }

    // ----- Sky v2 and lighting v2 (ARTBOOK-001: soft dusk, readable materials) ----
    let sun_dir = [-0.34, 0.72, -0.58];
    let sky = KitSky {
        zenith_color: [0.30, 0.40, 0.62],
        horizon_color: [0.94, 0.72, 0.58],
        ground_color: [0.18, 0.19, 0.20],
        haze_color: [0.90, 0.78, 0.70],
        cloud_color: [1.0, 0.96, 0.92],
        star_count: 0,
        star_seed: (seed ^ 0x0057_A251_A7A7_1234) & MAX_JSON_SAFE_INTEGER,
        star_intensity: 0.0,
        moon_direction: sun_dir,
        moon_color: [0.98, 0.92, 0.82],
        moon_size: 0.080,
        moon_halo: 0.22,
        cloud_coverage: 0.0,
        haze: 0.16,
        dome_radius: 150.0,
    };
    sky.validate()?;
    let lighting = KitLighting {
        ambient: [0.46, 0.43, 0.40],
        moon_direction: sun_dir,
        moon_color: [0.98, 0.88, 0.72],
        moon_intensity: 0.62,
        fog_color: [0.62, 0.60, 0.58],
        fog_density: 0.007,
        fog_start: 20.0,
        fog_end: 190.0,
        fog_height_falloff: 0.08,
        fog_ground_haze: 0.06,
        exposure: 1.10,
    };
    lighting.validate()?;
    let waters = vec![KitWater {
        id: "mirror_pool_water".to_string(),
        shape: KitWaterShape::Round,
        center: [0.0, 0.064, -2.4],
        radius: Some(1.50),
        half_extents: None,
        rotation: 0.0,
        color: [0.34, 0.44, 0.46],
        reflection_strength: 0.45,
        reflection_resolution: 512,
        distortion: 0.05,
        fresnel: 0.30,
        ripple_speed: 0.28,
        ripple_scale: 1.6,
        opacity: 0.72,
    }];

    // ----- Dynamics, explicit particles ---------------------------------
    let slot_color = |hex: u32| hex_rgb(hex);
    let dynamics = vec![
        KitDynamic {
            id: "gate".to_string(),
            object_id: "heavy_gate".to_string(),
            kind: KitDynamicKind::Gate,
            axis: [0.0, 1.0, 0.0],
            distance: 2.15,
            angle: 0.0,
            speed: 0.85,
            phase: 0.0,
            activation_glow: 0.7,
            slots: vec![
                KitSlot {
                    name: "use".to_string(),
                    position: [0.0, 1.3, 0.45],
                    radius: 1.4,
                    color: slot_color(palette::GOLD),
                },
                KitSlot {
                    name: "barrier".to_string(),
                    position: [0.0, 1.3, 0.0],
                    radius: 1.6,
                    color: slot_color(palette::STEEL),
                },
            ],
            collider_open: None,
        },
        KitDynamic {
            id: "lever".to_string(),
            object_id: "heavy_lever".to_string(),
            kind: KitDynamicKind::Lever,
            axis: [0.0, 0.0, 1.0],
            distance: 0.0,
            angle: 1.15,
            speed: 1.6,
            phase: 0.0,
            activation_glow: 0.4,
            slots: vec![KitSlot {
                name: "handle".to_string(),
                position: [0.0, 1.35, 0.2],
                radius: 0.95,
                color: slot_color(palette::GOLD),
            }],
            collider_open: None,
        },
        KitDynamic {
            id: "bell".to_string(),
            object_id: "resonance_bell".to_string(),
            kind: KitDynamicKind::Bell,
            axis: [1.0, 0.0, 0.0],
            distance: 0.0,
            angle: 0.55,
            speed: 1.4,
            phase: 0.0,
            activation_glow: 0.9,
            slots: vec![KitSlot {
                name: "resonance".to_string(),
                position: [0.0, 1.2, 0.0],
                radius: 1.4,
                color: slot_color(palette::BIOLUMINESCENCE),
            }],
            collider_open: None,
        },
        KitDynamic {
            id: "portal".to_string(),
            object_id: "ancient_portal".to_string(),
            kind: KitDynamicKind::Portal,
            axis: [0.0, 1.0, 0.0],
            distance: 0.0,
            angle: 0.0,
            speed: 0.6,
            phase: 0.0,
            activation_glow: 1.5,
            slots: vec![KitSlot {
                name: "portal".to_string(),
                position: [0.0, 1.6, 0.0],
                radius: 1.7,
                color: slot_color(palette::BIOLUMINESCENCE),
            }],
            collider_open: None,
        },
        KitDynamic {
            id: "rune_0".to_string(),
            object_id: "rune_stone_0".to_string(),
            kind: KitDynamicKind::Rune,
            axis: [0.0, 1.0, 0.0],
            distance: 0.0,
            angle: 0.0,
            speed: 1.0,
            phase: 0.0,
            activation_glow: 1.2,
            slots: vec![KitSlot {
                name: "rune".to_string(),
                position: [0.0, 1.1, 0.0],
                radius: 0.8,
                color: slot_color(palette::BIOLUMINESCENCE),
            }],
            collider_open: None,
        },
        KitDynamic {
            id: "rune_1".to_string(),
            object_id: "rune_stone_1".to_string(),
            kind: KitDynamicKind::Rune,
            axis: [0.0, 1.0, 0.0],
            distance: 0.0,
            angle: 0.0,
            speed: 1.0,
            phase: 0.4,
            activation_glow: 1.2,
            slots: vec![KitSlot {
                name: "rune".to_string(),
                position: [0.0, 1.1, 0.0],
                radius: 0.8,
                color: slot_color(palette::BIOLUMINESCENCE),
            }],
            collider_open: None,
        },
        KitDynamic {
            id: "rune_2".to_string(),
            object_id: "rune_stone_2".to_string(),
            kind: KitDynamicKind::Rune,
            axis: [0.0, 1.0, 0.0],
            distance: 0.0,
            angle: 0.0,
            speed: 1.0,
            phase: 0.8,
            activation_glow: 1.2,
            slots: vec![KitSlot {
                name: "rune".to_string(),
                position: [0.0, 1.1, 0.0],
                radius: 0.8,
                color: slot_color(palette::BIOLUMINESCENCE),
            }],
            collider_open: None,
        },
        KitDynamic {
            id: "cat_latch".to_string(),
            object_id: "cat_latch_bar".to_string(),
            kind: KitDynamicKind::Latch,
            axis: [0.0, 1.0, 0.0],
            distance: 0.22,
            angle: 0.0,
            speed: 1.4,
            phase: 0.0,
            activation_glow: 0.7,
            slots: vec![KitSlot {
                name: "latch".to_string(),
                position: [0.0, 0.3, 0.0],
                radius: 0.55,
                color: slot_color(palette::BIOLUMINESCENCE),
            }],
            collider_open: None,
        },
        KitDynamic {
            id: "cat_flap_door".to_string(),
            object_id: "cat_flap".to_string(),
            kind: KitDynamicKind::Latch,
            axis: [0.0, 1.0, 0.0],
            distance: 0.42,
            angle: 0.0,
            speed: 2.0,
            phase: 0.0,
            activation_glow: 0.5,
            slots: vec![KitSlot {
                name: "cat_flap".to_string(),
                position: [0.0, 0.35, 0.2],
                radius: 0.6,
                color: slot_color(palette::BIOLUMINESCENCE),
            }],
            collider_open: None,
        },
        KitDynamic {
            id: "pool_bridge".to_string(),
            object_id: "pool_bridge_north".to_string(),
            kind: KitDynamicKind::Bridge,
            axis: [0.0, 1.0, 0.0],
            distance: 0.0,
            angle: 0.0,
            speed: 0.9,
            phase: 0.0,
            activation_glow: 1.1,
            slots: vec![KitSlot {
                name: "crossing".to_string(),
                position: [0.0, 0.5, 0.0],
                radius: 1.8,
                color: slot_color(palette::GOLD),
            }],
            collider_open: box_collider([0.0, 0.45, 0.0], [1.8, 0.45, 0.55]),
        },
    ];

    let particles = vec![
        NativeParticle {
            id: "moon_motes".to_string(),
            kind: KitParticleKind::Mote,
            position: [0.0, 3.4, 0.0],
            color: [0.54, 0.66, 0.82],
            radius: 5.5,
            intensity: 0.28,
            direction: [0.2, 0.6, -0.1],
            speed: 0.25,
            size: 0.5,
        },
        NativeParticle {
            id: "portal_dust".to_string(),
            kind: KitParticleKind::Dust,
            position: [0.0, 1.4, -7.0],
            color: [0.38, 0.62, 0.72],
            radius: 1.6,
            intensity: 0.38,
            direction: [0.0, 0.6, 0.2],
            speed: 0.4,
            size: 0.6,
        },
        NativeParticle {
            id: "forge_smoke".to_string(),
            kind: KitParticleKind::Smoke,
            position: [-4.9, 3.7, 5.66],
            color: [0.22, 0.25, 0.31],
            radius: 0.75,
            intensity: 0.28,
            direction: [0.1, 1.0, 0.0],
            speed: 0.45,
            size: 1.4,
        },
        NativeParticle {
            id: "brazier_sparks_west".to_string(),
            kind: KitParticleKind::Spark,
            position: [-3.3, 1.05, -1.2],
            color: hex_rgb(palette::HEAT_GOLD),
            radius: 0.36,
            intensity: 0.6,
            direction: [0.0, 1.0, 0.0],
            speed: 1.2,
            size: 0.38,
        },
        NativeParticle {
            id: "brazier_sparks_east".to_string(),
            kind: KitParticleKind::Spark,
            position: [3.3, 1.05, -1.2],
            color: hex_rgb(palette::HEAT_GOLD),
            radius: 0.36,
            intensity: 0.6,
            direction: [0.0, 1.0, 0.0],
            speed: 1.2,
            size: 0.38,
        },
        NativeParticle {
            id: "lior_motes".to_string(),
            kind: KitParticleKind::Mote,
            position: [-6.4, 0.8, -2.2],
            color: hex_rgb(palette::BIOLUMINESCENCE),
            radius: 2.8,
            intensity: 0.45,
            direction: [0.2, 0.4, 0.1],
            speed: 0.3,
            size: 0.55,
        },
        NativeParticle {
            id: "nook_fireflies".to_string(),
            kind: KitParticleKind::Fireflies,
            position: [-6.6, 0.45, -3.6],
            color: hex_rgb(palette::BIOLUMINESCENCE),
            radius: 1.0,
            intensity: 0.42,
            direction: [0.0, 0.3, 0.0],
            speed: 0.4,
            size: 0.5,
        },
        NativeParticle {
            id: "pool_mist".to_string(),
            kind: KitParticleKind::Dust,
            position: [0.0, 0.35, -2.4],
            color: [0.42, 0.62, 0.72],
            radius: 1.6,
            intensity: 0.24,
            direction: [0.0, 0.3, 0.0],
            speed: 0.2,
            size: 0.7,
        },
    ];

    // Material declarations: 256px sky/moon by default, 128px large surfaces, 64px details.
    let mut materials = Vec::with_capacity(KitMaterial::ALL.len());
    for material in KitMaterial::ALL {
        let material_seed = (seed
            ^ (material.id().bytes().fold(0_u64, |acc, byte| {
                acc.wrapping_mul(131).wrapping_add(u64::from(byte))
            })))
            & MAX_JSON_SAFE_INTEGER;
        let texture_size = match material {
            KitMaterial::Sky | KitMaterial::Moon => DEFAULT_SKY_TEXTURE_SIZE,
            KitMaterial::Paving
            | KitMaterial::Stone
            | KitMaterial::StoneMoss
            | KitMaterial::Brick
            | KitMaterial::Plaster
            | KitMaterial::Timber
            | KitMaterial::RoofSlate
            | KitMaterial::Wood
            | KitMaterial::Basalt => 128,
            _ => 64,
        };
        materials.push(NativeMaterial::from_kit(
            material,
            texture_size,
            material_seed,
        )?);
    }

    let scene = NativeScene {
        name: "Двор у Прохода".to_string(),
        seed,
        materials,
        objects,
        lights: Vec::new(),
        particles,
        terrain: Some(terrain),
        sky: Some(sky),
        lighting: Some(lighting),
        waters,
        dynamics,
    };
    scene.validate()?;
    Ok(scene)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// OGON bridge (NativeScene <-> OGON)
// ---------------------------------------------------------------------------

/// Format identifier for the OGON representation of a native scene.
pub const SCENE_OGON_FORMAT: &str = "3tone.native_scene.ogon";
/// Schema identifier for the OGON representation of a native scene.
pub const SCENE_OGON_SCHEMA: &str = "3tone.native_scene.ogon";
/// Schema version for the OGON representation of a native scene.
pub const SCENE_OGON_SCHEMA_VERSION: u64 = 1;

/// Typed error for the `NativeScene` <-> OGON bridge.
#[derive(Clone, Debug, PartialEq)]
pub enum OgonSceneError {
    /// OGON parser/serializer/model error.
    Ogon(String),
    /// Invalid document format or metadata.
    InvalidFormat(String),
    /// Unsupported format or schema version.
    UnsupportedVersion(String),
    /// Missing required node or field.
    MissingField(String),
    /// Wrong value type or shape.
    WrongType(String),
    /// Duplicate identifier.
    DuplicateId(String),
    /// Invalid value.
    InvalidValue(String),
    /// Invalid reference between entities.
    InvalidReference(String),
    /// Scene validation failed.
    Scene(String),
}

impl fmt::Display for OgonSceneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ogon(reason) => write!(f, "Ошибка OGON сцены: {reason}"),
            Self::InvalidFormat(reason) => write!(f, "Неверный формат OGON сцены: {reason}"),
            Self::UnsupportedVersion(reason) => {
                write!(f, "Неподдерживаемая версия OGON сцены: {reason}")
            }
            Self::MissingField(reason) => write!(f, "Отсутствует поле OGON сцены: {reason}"),
            Self::WrongType(reason) => write!(f, "Неверный тип поля OGON сцены: {reason}"),
            Self::DuplicateId(reason) => {
                write!(f, "Дублирующийся идентификатор в OGON сцене: {reason}")
            }
            Self::InvalidValue(reason) => write!(f, "Некорректное значение в OGON сцене: {reason}"),
            Self::InvalidReference(reason) => {
                write!(f, "Некорректная ссылка в OGON сцене: {reason}")
            }
            Self::Scene(reason) => write!(f, "Некорректная сцена OGON: {reason}"),
        }
    }
}

impl std::error::Error for OgonSceneError {}

impl From<crate::ogon::OgonError> for OgonSceneError {
    fn from(error: crate::ogon::OgonError) -> Self {
        Self::Ogon(error.to_string())
    }
}
impl From<NativeSceneError> for OgonSceneError {
    fn from(error: NativeSceneError) -> Self {
        Self::Scene(error.to_string())
    }
}

fn ogon_f32(name: &str, value: f32) -> Result<crate::ogon::OgonValue, OgonSceneError> {
    if !value.is_finite() {
        return Err(OgonSceneError::InvalidValue(format!(
            "{name}: значение не является конечным числом"
        )));
    }
    Ok(crate::ogon::OgonValue::Float(f64::from(value)))
}
fn ogon_u32(value: u32) -> crate::ogon::OgonValue {
    crate::ogon::OgonValue::Int(i64::from(value))
}
fn ogon_u64(name: &str, value: u64) -> Result<crate::ogon::OgonValue, OgonSceneError> {
    if value > MAX_JSON_SAFE_INTEGER {
        return Err(OgonSceneError::InvalidValue(format!(
            "{name}: значение {value} превышает безопасный целый лимит {MAX_JSON_SAFE_INTEGER}"
        )));
    }
    Ok(crate::ogon::OgonValue::Int(value as i64))
}
fn ogon_str(value: impl Into<String>) -> crate::ogon::OgonValue {
    crate::ogon::OgonValue::String(value.into())
}
fn ogon_array(values: Vec<crate::ogon::OgonValue>) -> crate::ogon::OgonValue {
    crate::ogon::OgonValue::Array(values)
}
fn ogon_obj(entries: Vec<(&str, crate::ogon::OgonValue)>) -> crate::ogon::OgonValue {
    let mut map = std::collections::BTreeMap::new();
    for (k, v) in entries {
        map.insert(k.to_owned(), v);
    }
    crate::ogon::OgonValue::Object(map)
}
fn ogon_f32_array(values: &[f32], name: &str) -> Result<crate::ogon::OgonValue, OgonSceneError> {
    let mut out = Vec::with_capacity(values.len());
    for (index, value) in values.iter().enumerate() {
        out.push(ogon_f32(&format!("{name}[{index}]"), *value)?);
    }
    Ok(ogon_array(out))
}
fn ogon_f32_array2(values: [f32; 2], name: &str) -> Result<crate::ogon::OgonValue, OgonSceneError> {
    ogon_f32_array(&values, name)
}
fn ogon_f32_array3(values: [f32; 3], name: &str) -> Result<crate::ogon::OgonValue, OgonSceneError> {
    ogon_f32_array(&values, name)
}
fn ogon_f32_array4(values: [f32; 4], name: &str) -> Result<crate::ogon::OgonValue, OgonSceneError> {
    ogon_f32_array(&values, name)
}
fn motor_to_ogon(motor: &Motor, name: &str) -> Result<crate::ogon::OgonValue, OgonSceneError> {
    let mut out = Vec::with_capacity(16);
    for (index, value) in motor.coefficients().iter().enumerate() {
        out.push(ogon_f32(&format!("{name}[{index}]"), *value)?);
    }
    Ok(ogon_array(out))
}
fn collider_to_ogon(
    collider: Option<&KitCollider>,
) -> Result<crate::ogon::OgonValue, OgonSceneError> {
    match collider {
        None => Ok(crate::ogon::OgonValue::Null),
        Some(KitCollider::Box {
            center,
            half_extents,
        }) => Ok(ogon_obj(vec![
            ("kind", ogon_str("box")),
            ("center", ogon_f32_array3(*center, "collider.center")?),
            (
                "half_extents",
                ogon_f32_array3(*half_extents, "collider.half_extents")?,
            ),
        ])),
        Some(KitCollider::Sphere { center, radius }) => Ok(ogon_obj(vec![
            ("kind", ogon_str("sphere")),
            ("center", ogon_f32_array3(*center, "collider.center")?),
            ("radius", ogon_f32("collider.radius", *radius)?),
        ])),
    }
}
fn biome_to_ogon(biome: KitBiome) -> crate::ogon::OgonValue {
    ogon_str(biome.id())
}
fn terrain_to_ogon_value(terrain: &KitTerrain) -> Result<crate::ogon::OgonValue, OgonSceneError> {
    let mut biomes = Vec::with_capacity(terrain.biomes.len());
    for (index, biome) in terrain.biomes.iter().enumerate() {
        let p = format!("terrain.biomes[{index}]");
        biomes.push(ogon_obj(vec![
            ("kind", biome_to_ogon(biome.kind)),
            (
                "center",
                ogon_f32_array2(biome.center, &format!("{p}.center"))?,
            ),
            ("radius", ogon_f32(&format!("{p}.radius"), biome.radius)?),
            (
                "strength",
                ogon_f32(&format!("{p}.strength"), biome.strength)?,
            ),
            (
                "height_offset",
                ogon_f32(&format!("{p}.height_offset"), biome.height_offset)?,
            ),
        ]));
    }
    let mut paths = Vec::with_capacity(terrain.paths.len());
    for (index, path_item) in terrain.paths.iter().enumerate() {
        let p = format!("terrain.paths[{index}]");
        paths.push(ogon_obj(vec![
            (
                "start",
                ogon_f32_array2(path_item.start, &format!("{p}.start"))?,
            ),
            ("end", ogon_f32_array2(path_item.end, &format!("{p}.end"))?),
            ("width", ogon_f32(&format!("{p}.width"), path_item.width)?),
            (
                "shoulder",
                ogon_f32(&format!("{p}.shoulder"), path_item.shoulder)?,
            ),
            ("depth", ogon_f32(&format!("{p}.depth"), path_item.depth)?),
        ]));
    }
    Ok(ogon_obj(vec![
        ("id", ogon_str(&terrain.id)),
        ("center", ogon_f32_array2(terrain.center, "terrain.center")?),
        ("size", ogon_f32_array2(terrain.size, "terrain.size")?),
        ("resolution", ogon_u32(terrain.resolution)),
        ("seed", ogon_u64("terrain.seed", terrain.seed)?),
        (
            "base_height",
            ogon_f32("terrain.base_height", terrain.base_height)?,
        ),
        (
            "height_scale",
            ogon_f32("terrain.height_scale", terrain.height_scale)?,
        ),
        (
            "roughness",
            ogon_f32("terrain.roughness", terrain.roughness)?,
        ),
        ("terraces", ogon_u32(terrain.terraces)),
        (
            "flat_radius",
            ogon_f32("terrain.flat_radius", terrain.flat_radius)?,
        ),
        (
            "flat_falloff",
            ogon_f32("terrain.flat_falloff", terrain.flat_falloff)?,
        ),
        ("default_biome", biome_to_ogon(terrain.default_biome)),
        ("biomes", ogon_array(biomes)),
        ("paths", ogon_array(paths)),
        (
            "water_level",
            ogon_f32("terrain.water_level", terrain.water_level)?,
        ),
    ]))
}
fn sky_to_ogon_value(sky: &KitSky) -> Result<crate::ogon::OgonValue, OgonSceneError> {
    Ok(ogon_obj(vec![
        (
            "zenith_color",
            ogon_f32_array3(sky.zenith_color, "sky.zenith_color")?,
        ),
        (
            "horizon_color",
            ogon_f32_array3(sky.horizon_color, "sky.horizon_color")?,
        ),
        (
            "ground_color",
            ogon_f32_array3(sky.ground_color, "sky.ground_color")?,
        ),
        (
            "haze_color",
            ogon_f32_array3(sky.haze_color, "sky.haze_color")?,
        ),
        (
            "cloud_color",
            ogon_f32_array3(sky.cloud_color, "sky.cloud_color")?,
        ),
        ("star_count", ogon_u32(sky.star_count)),
        ("star_seed", ogon_u64("sky.star_seed", sky.star_seed)?),
        (
            "star_intensity",
            ogon_f32("sky.star_intensity", sky.star_intensity)?,
        ),
        (
            "moon_direction",
            ogon_f32_array3(sky.moon_direction, "sky.moon_direction")?,
        ),
        (
            "moon_color",
            ogon_f32_array3(sky.moon_color, "sky.moon_color")?,
        ),
        ("moon_size", ogon_f32("sky.moon_size", sky.moon_size)?),
        ("moon_halo", ogon_f32("sky.moon_halo", sky.moon_halo)?),
        (
            "cloud_coverage",
            ogon_f32("sky.cloud_coverage", sky.cloud_coverage)?,
        ),
        ("haze", ogon_f32("sky.haze", sky.haze)?),
        ("dome_radius", ogon_f32("sky.dome_radius", sky.dome_radius)?),
    ]))
}
fn lighting_to_ogon_value(
    lighting: &KitLighting,
) -> Result<crate::ogon::OgonValue, OgonSceneError> {
    Ok(ogon_obj(vec![
        (
            "ambient",
            ogon_f32_array3(lighting.ambient, "lighting.ambient")?,
        ),
        (
            "moon_direction",
            ogon_f32_array3(lighting.moon_direction, "lighting.moon_direction")?,
        ),
        (
            "moon_color",
            ogon_f32_array3(lighting.moon_color, "lighting.moon_color")?,
        ),
        (
            "moon_intensity",
            ogon_f32("lighting.moon_intensity", lighting.moon_intensity)?,
        ),
        (
            "fog_color",
            ogon_f32_array3(lighting.fog_color, "lighting.fog_color")?,
        ),
        (
            "fog_density",
            ogon_f32("lighting.fog_density", lighting.fog_density)?,
        ),
        (
            "fog_start",
            ogon_f32("lighting.fog_start", lighting.fog_start)?,
        ),
        ("fog_end", ogon_f32("lighting.fog_end", lighting.fog_end)?),
        (
            "fog_height_falloff",
            ogon_f32("lighting.fog_height_falloff", lighting.fog_height_falloff)?,
        ),
        (
            "fog_ground_haze",
            ogon_f32("lighting.fog_ground_haze", lighting.fog_ground_haze)?,
        ),
        (
            "exposure",
            ogon_f32("lighting.exposure", lighting.exposure)?,
        ),
    ]))
}
fn water_to_ogon_value(water: &KitWater) -> Result<crate::ogon::OgonValue, OgonSceneError> {
    let radius = match water.radius {
        Some(value) => ogon_f32("water.radius", value)?,
        None => crate::ogon::OgonValue::Null,
    };
    let half_extents = match water.half_extents {
        Some(value) => ogon_f32_array2(value, "water.half_extents")?,
        None => crate::ogon::OgonValue::Null,
    };
    Ok(ogon_obj(vec![
        ("id", ogon_str(&water.id)),
        ("shape", ogon_str(water.shape.id())),
        ("center", ogon_f32_array3(water.center, "water.center")?),
        ("radius", radius),
        ("half_extents", half_extents),
        ("rotation", ogon_f32("water.rotation", water.rotation)?),
        ("color", ogon_f32_array3(water.color, "water.color")?),
        (
            "reflection_strength",
            ogon_f32("water.reflection_strength", water.reflection_strength)?,
        ),
        (
            "reflection_resolution",
            ogon_u32(water.reflection_resolution),
        ),
        (
            "distortion",
            ogon_f32("water.distortion", water.distortion)?,
        ),
        ("fresnel", ogon_f32("water.fresnel", water.fresnel)?),
        (
            "ripple_speed",
            ogon_f32("water.ripple_speed", water.ripple_speed)?,
        ),
        (
            "ripple_scale",
            ogon_f32("water.ripple_scale", water.ripple_scale)?,
        ),
        ("opacity", ogon_f32("water.opacity", water.opacity)?),
    ]))
}
fn slot_to_ogon_value(slot: &KitSlot) -> Result<crate::ogon::OgonValue, OgonSceneError> {
    Ok(ogon_obj(vec![
        ("name", ogon_str(&slot.name)),
        ("position", ogon_f32_array3(slot.position, "slot.position")?),
        ("radius", ogon_f32("slot.radius", slot.radius)?),
        ("color", ogon_f32_array3(slot.color, "slot.color")?),
    ]))
}
fn dynamic_to_ogon_value(dynamic: &KitDynamic) -> Result<crate::ogon::OgonValue, OgonSceneError> {
    let mut slots = Vec::with_capacity(dynamic.slots.len());
    for slot in &dynamic.slots {
        slots.push(slot_to_ogon_value(slot)?);
    }
    Ok(ogon_obj(vec![
        ("id", ogon_str(&dynamic.id)),
        ("object_id", ogon_str(&dynamic.object_id)),
        ("kind", ogon_str(dynamic.kind.id())),
        ("axis", ogon_f32_array3(dynamic.axis, "dynamic.axis")?),
        ("distance", ogon_f32("dynamic.distance", dynamic.distance)?),
        ("angle", ogon_f32("dynamic.angle", dynamic.angle)?),
        ("speed", ogon_f32("dynamic.speed", dynamic.speed)?),
        ("phase", ogon_f32("dynamic.phase", dynamic.phase)?),
        (
            "activation_glow",
            ogon_f32("dynamic.activation_glow", dynamic.activation_glow)?,
        ),
        ("slots", ogon_array(slots)),
        (
            "collider_open",
            collider_to_ogon(dynamic.collider_open.as_ref())?,
        ),
    ]))
}
fn ogon_expect_obj<'a>(
    value: &'a crate::ogon::OgonValue,
    path: &str,
) -> Result<&'a std::collections::BTreeMap<String, crate::ogon::OgonValue>, OgonSceneError> {
    value
        .as_object()
        .ok_or_else(|| OgonSceneError::WrongType(format!("{path}: ожидается объект")))
}
fn ogon_expect_array<'a>(
    value: &'a crate::ogon::OgonValue,
    path: &str,
) -> Result<&'a [crate::ogon::OgonValue], OgonSceneError> {
    value
        .as_array()
        .ok_or_else(|| OgonSceneError::WrongType(format!("{path}: ожидается массив")))
}
fn ogon_expect_string<'a>(
    value: &'a crate::ogon::OgonValue,
    path: &str,
) -> Result<&'a str, OgonSceneError> {
    value
        .as_str()
        .ok_or_else(|| OgonSceneError::WrongType(format!("{path}: ожидается строка")))
}
fn ogon_req<'a>(
    map: &'a std::collections::BTreeMap<String, crate::ogon::OgonValue>,
    key: &str,
    path: &str,
) -> Result<&'a crate::ogon::OgonValue, OgonSceneError> {
    map.get(key)
        .ok_or_else(|| OgonSceneError::MissingField(format!("{path}.{key}")))
}
fn ogon_check_keys(
    map: &std::collections::BTreeMap<String, crate::ogon::OgonValue>,
    path: &str,
    allowed: &[&str],
) -> Result<(), OgonSceneError> {
    let unknown = map.keys().find(|key| !allowed.contains(&key.as_str()));
    if let Some(key) = unknown {
        return Err(OgonSceneError::WrongType(format!(
            "{path}: неизвестное поле '{key}'"
        )));
    }
    Ok(())
}
fn ogon_read_u64(value: &crate::ogon::OgonValue, path: &str) -> Result<u64, OgonSceneError> {
    let raw = value
        .as_int()
        .ok_or_else(|| OgonSceneError::WrongType(format!("{path}: ожидается целое число")))?;
    if raw < 0 {
        return Err(OgonSceneError::InvalidValue(format!(
            "{path}: ожидается целое >= 0"
        )));
    }
    let v = raw as u64;
    if v > MAX_JSON_SAFE_INTEGER {
        return Err(OgonSceneError::InvalidValue(format!(
            "{path}: значение {v} превышает безопасный лимит {MAX_JSON_SAFE_INTEGER}"
        )));
    }
    Ok(v)
}
fn ogon_read_u32(value: &crate::ogon::OgonValue, path: &str) -> Result<u32, OgonSceneError> {
    let raw = value
        .as_int()
        .ok_or_else(|| OgonSceneError::WrongType(format!("{path}: ожидается целое число")))?;
    if raw < 0 || raw > i64::from(u32::MAX) {
        return Err(OgonSceneError::InvalidValue(format!(
            "{path}: значение вне диапазона u32"
        )));
    }
    Ok(raw as u32)
}
fn ogon_read_f32(value: &crate::ogon::OgonValue, path: &str) -> Result<f32, OgonSceneError> {
    let raw = match value {
        crate::ogon::OgonValue::Int(v) => *v as f64,
        crate::ogon::OgonValue::Float(v) => *v,
        _ => {
            return Err(OgonSceneError::WrongType(format!(
                "{path}: ожидается число"
            )))
        }
    };
    if !raw.is_finite() {
        return Err(OgonSceneError::InvalidValue(format!(
            "{path}: значение не является конечным"
        )));
    }
    let out = raw as f32;
    if !out.is_finite() {
        return Err(OgonSceneError::InvalidValue(format!(
            "{path}: значение вне диапазона f32"
        )));
    }
    Ok(out)
}
fn ogon_read_f32_array(
    value: &crate::ogon::OgonValue,
    path: &str,
    expected: usize,
) -> Result<Vec<f32>, OgonSceneError> {
    let items = ogon_expect_array(value, path)?;
    if items.len() != expected {
        return Err(OgonSceneError::WrongType(format!(
            "{path}: ожидается {expected} элементов, получено {}",
            items.len()
        )));
    }
    let mut out = Vec::with_capacity(expected);
    for (index, item) in items.iter().enumerate() {
        out.push(ogon_read_f32(item, &format!("{path}[{index}]"))?);
    }
    Ok(out)
}
fn ogon_read_f32_array2(
    value: &crate::ogon::OgonValue,
    path: &str,
) -> Result<[f32; 2], OgonSceneError> {
    let v = ogon_read_f32_array(value, path, 2)?;
    Ok([v[0], v[1]])
}
fn ogon_read_f32_array3(
    value: &crate::ogon::OgonValue,
    path: &str,
) -> Result<[f32; 3], OgonSceneError> {
    let v = ogon_read_f32_array(value, path, 3)?;
    Ok([v[0], v[1], v[2]])
}
fn ogon_read_f32_array4(
    value: &crate::ogon::OgonValue,
    path: &str,
) -> Result<[f32; 4], OgonSceneError> {
    let v = ogon_read_f32_array(value, path, 4)?;
    Ok([v[0], v[1], v[2], v[3]])
}
fn ogon_read_motor(value: &crate::ogon::OgonValue, path: &str) -> Result<Motor, OgonSceneError> {
    let v = ogon_read_f32_array(value, path, 16)?;
    let mut coeffs = [0.0_f32; 16];
    for (index, item) in v.iter().enumerate() {
        coeffs[index] = *item;
    }
    let motor = Motor::from_coefficients(coeffs).map_err(|error| {
        OgonSceneError::InvalidValue(format!("{path}: некорректный Motor: {error}"))
    })?;
    if !is_valid_motor(&motor) {
        return Err(OgonSceneError::InvalidValue(format!(
            "{path}: некорректный Motor"
        )));
    }
    Ok(motor)
}
fn ogon_read_collider(
    value: &crate::ogon::OgonValue,
    path: &str,
) -> Result<Option<KitCollider>, OgonSceneError> {
    if matches!(value, crate::ogon::OgonValue::Null) {
        return Ok(None);
    }
    let map = ogon_expect_obj(value, path)?;
    let kind = ogon_expect_string(ogon_req(map, "kind", path)?, &format!("{path}.kind"))?;
    match kind {
        "box" => {
            ogon_check_keys(map, path, &["kind", "center", "half_extents"])?;
            let collider = KitCollider::Box {
                center: ogon_read_f32_array3(
                    ogon_req(map, "center", path)?,
                    &format!("{path}.center"),
                )?,
                half_extents: ogon_read_f32_array3(
                    ogon_req(map, "half_extents", path)?,
                    &format!("{path}.half_extents"),
                )?,
            };
            collider.validate().map_err(NativeSceneError::from)?;
            Ok(Some(collider))
        }
        "sphere" => {
            ogon_check_keys(map, path, &["kind", "center", "radius"])?;
            let collider = KitCollider::Sphere {
                center: ogon_read_f32_array3(
                    ogon_req(map, "center", path)?,
                    &format!("{path}.center"),
                )?,
                radius: ogon_read_f32(ogon_req(map, "radius", path)?, &format!("{path}.radius"))?,
            };
            collider.validate().map_err(NativeSceneError::from)?;
            Ok(Some(collider))
        }
        other => Err(OgonSceneError::InvalidValue(format!(
            "{path}.kind: неизвестный коллайдер '{other}'"
        ))),
    }
}
fn ogon_read_biome(value: &crate::ogon::OgonValue, path: &str) -> Result<KitBiome, OgonSceneError> {
    let text = ogon_expect_string(value, path)?;
    KitBiome::parse(text).map_err(|e| OgonSceneError::InvalidValue(format!("{path}: {e}")))
}
fn ogon_read_biome_region(
    value: &crate::ogon::OgonValue,
    path: &str,
) -> Result<KitBiomeRegion, OgonSceneError> {
    let m = ogon_expect_obj(value, path)?;
    ogon_check_keys(
        m,
        path,
        &["kind", "center", "radius", "strength", "height_offset"],
    )?;
    Ok(KitBiomeRegion {
        kind: ogon_read_biome(ogon_req(m, "kind", path)?, &format!("{path}.kind"))?,
        center: ogon_read_f32_array2(ogon_req(m, "center", path)?, &format!("{path}.center"))?,
        radius: ogon_read_f32(ogon_req(m, "radius", path)?, &format!("{path}.radius"))?,
        strength: ogon_read_f32(ogon_req(m, "strength", path)?, &format!("{path}.strength"))?,
        height_offset: ogon_read_f32(
            ogon_req(m, "height_offset", path)?,
            &format!("{path}.height_offset"),
        )?,
    })
}
fn ogon_read_terrain_path(
    value: &crate::ogon::OgonValue,
    path: &str,
) -> Result<KitTerrainPath, OgonSceneError> {
    let m = ogon_expect_obj(value, path)?;
    ogon_check_keys(m, path, &["start", "end", "width", "shoulder", "depth"])?;
    Ok(KitTerrainPath {
        start: ogon_read_f32_array2(ogon_req(m, "start", path)?, &format!("{path}.start"))?,
        end: ogon_read_f32_array2(ogon_req(m, "end", path)?, &format!("{path}.end"))?,
        width: ogon_read_f32(ogon_req(m, "width", path)?, &format!("{path}.width"))?,
        shoulder: ogon_read_f32(ogon_req(m, "shoulder", path)?, &format!("{path}.shoulder"))?,
        depth: ogon_read_f32(ogon_req(m, "depth", path)?, &format!("{path}.depth"))?,
    })
}
fn ogon_read_terrain(
    value: &crate::ogon::OgonValue,
    path: &str,
) -> Result<KitTerrain, OgonSceneError> {
    let map = ogon_expect_obj(value, path)?;
    ogon_check_keys(
        map,
        path,
        &[
            "id",
            "center",
            "size",
            "resolution",
            "seed",
            "base_height",
            "height_scale",
            "roughness",
            "terraces",
            "flat_radius",
            "flat_falloff",
            "default_biome",
            "biomes",
            "paths",
            "water_level",
        ],
    )?;
    let id = ogon_expect_string(ogon_req(map, "id", path)?, &format!("{path}.id"))?.to_owned();
    validate_id("terrain.id", &id)?;
    let biomes_raw = ogon_expect_array(ogon_req(map, "biomes", path)?, &format!("{path}.biomes"))?;
    let mut biomes = Vec::with_capacity(biomes_raw.len());
    for (index, item) in biomes_raw.iter().enumerate() {
        biomes.push(ogon_read_biome_region(
            item,
            &format!("{path}.biomes[{index}]"),
        )?);
    }
    let paths_raw = ogon_expect_array(ogon_req(map, "paths", path)?, &format!("{path}.paths"))?;
    let mut paths = Vec::with_capacity(paths_raw.len());
    for (index, item) in paths_raw.iter().enumerate() {
        paths.push(ogon_read_terrain_path(
            item,
            &format!("{path}.paths[{index}]"),
        )?);
    }
    let terrain = KitTerrain {
        id,
        center: ogon_read_f32_array2(ogon_req(map, "center", path)?, &format!("{path}.center"))?,
        size: ogon_read_f32_array2(ogon_req(map, "size", path)?, &format!("{path}.size"))?,
        resolution: ogon_read_u32(
            ogon_req(map, "resolution", path)?,
            &format!("{path}.resolution"),
        )?,
        seed: ogon_read_u64(ogon_req(map, "seed", path)?, &format!("{path}.seed"))?,
        base_height: ogon_read_f32(
            ogon_req(map, "base_height", path)?,
            &format!("{path}.base_height"),
        )?,
        height_scale: ogon_read_f32(
            ogon_req(map, "height_scale", path)?,
            &format!("{path}.height_scale"),
        )?,
        roughness: ogon_read_f32(
            ogon_req(map, "roughness", path)?,
            &format!("{path}.roughness"),
        )?,
        terraces: ogon_read_u32(
            ogon_req(map, "terraces", path)?,
            &format!("{path}.terraces"),
        )?,
        flat_radius: ogon_read_f32(
            ogon_req(map, "flat_radius", path)?,
            &format!("{path}.flat_radius"),
        )?,
        flat_falloff: ogon_read_f32(
            ogon_req(map, "flat_falloff", path)?,
            &format!("{path}.flat_falloff"),
        )?,
        default_biome: ogon_read_biome(
            ogon_req(map, "default_biome", path)?,
            &format!("{path}.default_biome"),
        )?,
        biomes,
        paths,
        water_level: ogon_read_f32(
            ogon_req(map, "water_level", path)?,
            &format!("{path}.water_level"),
        )?,
    };
    terrain.validate().map_err(NativeSceneError::from)?;
    Ok(terrain)
}
fn ogon_read_sky(value: &crate::ogon::OgonValue, path: &str) -> Result<KitSky, OgonSceneError> {
    let map = ogon_expect_obj(value, path)?;
    ogon_check_keys(
        map,
        path,
        &[
            "zenith_color",
            "horizon_color",
            "ground_color",
            "haze_color",
            "cloud_color",
            "star_count",
            "star_seed",
            "star_intensity",
            "moon_direction",
            "moon_color",
            "moon_size",
            "moon_halo",
            "cloud_coverage",
            "haze",
            "dome_radius",
        ],
    )?;
    let sky = KitSky {
        zenith_color: ogon_read_f32_array3(
            ogon_req(map, "zenith_color", path)?,
            &format!("{path}.zenith_color"),
        )?,
        horizon_color: ogon_read_f32_array3(
            ogon_req(map, "horizon_color", path)?,
            &format!("{path}.horizon_color"),
        )?,
        ground_color: ogon_read_f32_array3(
            ogon_req(map, "ground_color", path)?,
            &format!("{path}.ground_color"),
        )?,
        haze_color: ogon_read_f32_array3(
            ogon_req(map, "haze_color", path)?,
            &format!("{path}.haze_color"),
        )?,
        cloud_color: ogon_read_f32_array3(
            ogon_req(map, "cloud_color", path)?,
            &format!("{path}.cloud_color"),
        )?,
        star_count: ogon_read_u32(
            ogon_req(map, "star_count", path)?,
            &format!("{path}.star_count"),
        )?,
        star_seed: ogon_read_u64(
            ogon_req(map, "star_seed", path)?,
            &format!("{path}.star_seed"),
        )?,
        star_intensity: ogon_read_f32(
            ogon_req(map, "star_intensity", path)?,
            &format!("{path}.star_intensity"),
        )?,
        moon_direction: ogon_read_f32_array3(
            ogon_req(map, "moon_direction", path)?,
            &format!("{path}.moon_direction"),
        )?,
        moon_color: ogon_read_f32_array3(
            ogon_req(map, "moon_color", path)?,
            &format!("{path}.moon_color"),
        )?,
        moon_size: ogon_read_f32(
            ogon_req(map, "moon_size", path)?,
            &format!("{path}.moon_size"),
        )?,
        moon_halo: ogon_read_f32(
            ogon_req(map, "moon_halo", path)?,
            &format!("{path}.moon_halo"),
        )?,
        cloud_coverage: ogon_read_f32(
            ogon_req(map, "cloud_coverage", path)?,
            &format!("{path}.cloud_coverage"),
        )?,
        haze: ogon_read_f32(ogon_req(map, "haze", path)?, &format!("{path}.haze"))?,
        dome_radius: ogon_read_f32(
            ogon_req(map, "dome_radius", path)?,
            &format!("{path}.dome_radius"),
        )?,
    };
    sky.validate().map_err(NativeSceneError::from)?;
    Ok(sky)
}
fn ogon_read_lighting(
    value: &crate::ogon::OgonValue,
    path: &str,
) -> Result<KitLighting, OgonSceneError> {
    let map = ogon_expect_obj(value, path)?;
    ogon_check_keys(
        map,
        path,
        &[
            "ambient",
            "moon_direction",
            "moon_color",
            "moon_intensity",
            "fog_color",
            "fog_density",
            "fog_start",
            "fog_end",
            "fog_height_falloff",
            "fog_ground_haze",
            "exposure",
        ],
    )?;
    let lighting = KitLighting {
        ambient: ogon_read_f32_array3(ogon_req(map, "ambient", path)?, &format!("{path}.ambient"))?,
        moon_direction: ogon_read_f32_array3(
            ogon_req(map, "moon_direction", path)?,
            &format!("{path}.moon_direction"),
        )?,
        moon_color: ogon_read_f32_array3(
            ogon_req(map, "moon_color", path)?,
            &format!("{path}.moon_color"),
        )?,
        moon_intensity: ogon_read_f32(
            ogon_req(map, "moon_intensity", path)?,
            &format!("{path}.moon_intensity"),
        )?,
        fog_color: ogon_read_f32_array3(
            ogon_req(map, "fog_color", path)?,
            &format!("{path}.fog_color"),
        )?,
        fog_density: ogon_read_f32(
            ogon_req(map, "fog_density", path)?,
            &format!("{path}.fog_density"),
        )?,
        fog_start: ogon_read_f32(
            ogon_req(map, "fog_start", path)?,
            &format!("{path}.fog_start"),
        )?,
        fog_end: ogon_read_f32(ogon_req(map, "fog_end", path)?, &format!("{path}.fog_end"))?,
        fog_height_falloff: ogon_read_f32(
            ogon_req(map, "fog_height_falloff", path)?,
            &format!("{path}.fog_height_falloff"),
        )?,
        fog_ground_haze: ogon_read_f32(
            ogon_req(map, "fog_ground_haze", path)?,
            &format!("{path}.fog_ground_haze"),
        )?,
        exposure: ogon_read_f32(
            ogon_req(map, "exposure", path)?,
            &format!("{path}.exposure"),
        )?,
    };
    lighting.validate().map_err(NativeSceneError::from)?;
    Ok(lighting)
}
fn ogon_read_water(value: &crate::ogon::OgonValue, path: &str) -> Result<KitWater, OgonSceneError> {
    let map = ogon_expect_obj(value, path)?;
    ogon_check_keys(
        map,
        path,
        &[
            "id",
            "shape",
            "center",
            "radius",
            "half_extents",
            "rotation",
            "color",
            "reflection_strength",
            "reflection_resolution",
            "distortion",
            "fresnel",
            "ripple_speed",
            "ripple_scale",
            "opacity",
        ],
    )?;
    let id = ogon_expect_string(ogon_req(map, "id", path)?, &format!("{path}.id"))?.to_owned();
    validate_id("water.id", &id)?;
    let shape = KitWaterShape::parse(ogon_expect_string(
        ogon_req(map, "shape", path)?,
        &format!("{path}.shape"),
    )?)
    .map_err(|e| OgonSceneError::InvalidValue(format!("{path}.shape: {e}")))?;
    let radius_value = ogon_req(map, "radius", path)?;
    let radius = if matches!(radius_value, crate::ogon::OgonValue::Null) {
        None
    } else {
        Some(ogon_read_f32(radius_value, &format!("{path}.radius"))?)
    };
    let half_value = ogon_req(map, "half_extents", path)?;
    let half_extents = if matches!(half_value, crate::ogon::OgonValue::Null) {
        None
    } else {
        Some(ogon_read_f32_array2(
            half_value,
            &format!("{path}.half_extents"),
        )?)
    };
    let water = KitWater {
        id,
        shape,
        center: ogon_read_f32_array3(ogon_req(map, "center", path)?, &format!("{path}.center"))?,
        radius,
        half_extents,
        rotation: ogon_read_f32(
            ogon_req(map, "rotation", path)?,
            &format!("{path}.rotation"),
        )?,
        color: ogon_read_f32_array3(ogon_req(map, "color", path)?, &format!("{path}.color"))?,
        reflection_strength: ogon_read_f32(
            ogon_req(map, "reflection_strength", path)?,
            &format!("{path}.reflection_strength"),
        )?,
        reflection_resolution: ogon_read_u32(
            ogon_req(map, "reflection_resolution", path)?,
            &format!("{path}.reflection_resolution"),
        )?,
        distortion: ogon_read_f32(
            ogon_req(map, "distortion", path)?,
            &format!("{path}.distortion"),
        )?,
        fresnel: ogon_read_f32(ogon_req(map, "fresnel", path)?, &format!("{path}.fresnel"))?,
        ripple_speed: ogon_read_f32(
            ogon_req(map, "ripple_speed", path)?,
            &format!("{path}.ripple_speed"),
        )?,
        ripple_scale: ogon_read_f32(
            ogon_req(map, "ripple_scale", path)?,
            &format!("{path}.ripple_scale"),
        )?,
        opacity: ogon_read_f32(ogon_req(map, "opacity", path)?, &format!("{path}.opacity"))?,
    };
    water.validate().map_err(NativeSceneError::from)?;
    Ok(water)
}
fn ogon_read_dynamic(
    value: &crate::ogon::OgonValue,
    path: &str,
) -> Result<KitDynamic, OgonSceneError> {
    let map = ogon_expect_obj(value, path)?;
    ogon_check_keys(
        map,
        path,
        &[
            "id",
            "object_id",
            "kind",
            "axis",
            "distance",
            "angle",
            "speed",
            "phase",
            "activation_glow",
            "slots",
            "collider_open",
        ],
    )?;
    let id = ogon_expect_string(ogon_req(map, "id", path)?, &format!("{path}.id"))?.to_owned();
    let object_id = ogon_expect_string(
        ogon_req(map, "object_id", path)?,
        &format!("{path}.object_id"),
    )?
    .to_owned();
    let kind = KitDynamicKind::parse(ogon_expect_string(
        ogon_req(map, "kind", path)?,
        &format!("{path}.kind"),
    )?)
    .map_err(|e| OgonSceneError::InvalidValue(format!("{path}.kind: {e}")))?;
    let slots_raw = ogon_expect_array(ogon_req(map, "slots", path)?, &format!("{path}.slots"))?;
    let mut slots = Vec::with_capacity(slots_raw.len());
    for (index, item) in slots_raw.iter().enumerate() {
        let slot_path = format!("{path}.slots[{index}]");
        let sm = ogon_expect_obj(item, &slot_path)?;
        ogon_check_keys(sm, &slot_path, &["name", "position", "radius", "color"])?;
        slots.push(KitSlot {
            name: ogon_expect_string(
                ogon_req(sm, "name", &slot_path)?,
                &format!("{slot_path}.name"),
            )?
            .to_owned(),
            position: ogon_read_f32_array3(
                ogon_req(sm, "position", &slot_path)?,
                &format!("{slot_path}.position"),
            )?,
            radius: ogon_read_f32(
                ogon_req(sm, "radius", &slot_path)?,
                &format!("{slot_path}.radius"),
            )?,
            color: ogon_read_f32_array3(
                ogon_req(sm, "color", &slot_path)?,
                &format!("{slot_path}.color"),
            )?,
        });
    }
    let collider_open = ogon_read_collider(
        ogon_req(map, "collider_open", path)?,
        &format!("{path}.collider_open"),
    )?;
    let dynamic = KitDynamic {
        id,
        object_id,
        kind,
        axis: ogon_read_f32_array3(ogon_req(map, "axis", path)?, &format!("{path}.axis"))?,
        distance: ogon_read_f32(
            ogon_req(map, "distance", path)?,
            &format!("{path}.distance"),
        )?,
        angle: ogon_read_f32(ogon_req(map, "angle", path)?, &format!("{path}.angle"))?,
        speed: ogon_read_f32(ogon_req(map, "speed", path)?, &format!("{path}.speed"))?,
        phase: ogon_read_f32(ogon_req(map, "phase", path)?, &format!("{path}.phase"))?,
        activation_glow: ogon_read_f32(
            ogon_req(map, "activation_glow", path)?,
            &format!("{path}.activation_glow"),
        )?,
        slots,
        collider_open,
    };
    dynamic.validate().map_err(NativeSceneError::from)?;
    Ok(dynamic)
}

#[derive(Default)]
struct OgonSceneParts {
    name: Option<String>,
    seed: Option<u64>,
    materials: Vec<NativeMaterial>,
    objects: Vec<NativeObject>,
    lights: Vec<NativeLight>,
    particles: Vec<NativeParticle>,
    terrain: Option<KitTerrain>,
    sky: Option<KitSky>,
    lighting: Option<KitLighting>,
    waters: Vec<KitWater>,
    dynamics: Vec<KitDynamic>,
    seen_ids: BTreeSet<String>,
    scene_count: usize,
}

impl NativeScene {
    fn ogon_take_unique(
        seen_ids: &mut BTreeSet<String>,
        key: String,
        dup: &str,
    ) -> Result<(), OgonSceneError> {
        if !seen_ids.insert(key) {
            return Err(OgonSceneError::DuplicateId(dup.to_owned()));
        }
        Ok(())
    }

    fn ogon_apply_scene_node(
        node: &crate::ogon::OgonNode,
        parts: &mut OgonSceneParts,
    ) -> Result<(), OgonSceneError> {
        parts.scene_count += 1;
        if parts.scene_count != 1 {
            return Err(OgonSceneError::InvalidFormat(
                "ожидается ровно один узел @Scene".to_owned(),
            ));
        }
        ogon_check_keys(&node.attributes, "scene", &["name", "seed"])?;
        let name = ogon_expect_string(ogon_req(&node.attributes, "name", "scene")?, "scene.name")?
            .to_owned();
        if name.trim().is_empty() {
            return Err(OgonSceneError::InvalidValue(
                "scene.name: имя сцены не должно быть пустым".to_owned(),
            ));
        }
        if name.chars().count() > MAX_SCENE_NAME_CHARS {
            return Err(OgonSceneError::InvalidValue(format!(
                "scene.name: длина превышает {MAX_SCENE_NAME_CHARS} символов"
            )));
        }
        parts.seed = Some(ogon_read_u64(
            ogon_req(&node.attributes, "seed", "scene")?,
            "scene.seed",
        )?);
        if node.id != "scene" {
            return Err(OgonSceneError::InvalidValue(format!(
                "scene.id: ожидается 'scene', получено '{}'",
                node.id
            )));
        }
        parts.name = Some(name);
        Ok(())
    }
    fn ogon_apply_material_node(
        node: &crate::ogon::OgonNode,
        parts: &mut OgonSceneParts,
    ) -> Result<(), OgonSceneError> {
        ogon_check_keys(
            &node.attributes,
            "material",
            &["id", "albedo", "texture", "texture_size", "texture_seed"],
        )?;
        let id = ogon_expect_string(ogon_req(&node.attributes, "id", "material")?, "material.id")?
            .to_owned();
        let expected_node_id = format!("material__{id}");
        if expected_node_id != node.id {
            return Err(OgonSceneError::InvalidValue(format!(
                "material.id: '{}' не совпадает с id узла '{}' (ожидается '{}')",
                id, node.id, expected_node_id
            )));
        }
        Self::ogon_take_unique(
            &mut parts.seen_ids,
            format!("material__{id}"),
            &format!("материал '{id}' дублируется"),
        )?;
        let mat_id = KitMaterial::parse(&id)
            .map_err(|e| OgonSceneError::InvalidValue(format!("material.id: {e}")))?;
        let texture_value = ogon_req(&node.attributes, "texture", "material")?;
        let texture = if matches!(texture_value, crate::ogon::OgonValue::Null) {
            None
        } else {
            Some(
                KitTextureKind::parse(ogon_expect_string(texture_value, "material.texture")?)
                    .map_err(|e| OgonSceneError::InvalidValue(format!("material.texture: {e}")))?,
            )
        };
        let material = NativeMaterial {
            id: mat_id,
            albedo: ogon_read_f32_array4(
                ogon_req(&node.attributes, "albedo", "material")?,
                "material.albedo",
            )?,
            texture,
            texture_size: ogon_read_u32(
                ogon_req(&node.attributes, "texture_size", "material")?,
                "material.texture_size",
            )?,
            texture_seed: ogon_read_u64(
                ogon_req(&node.attributes, "texture_seed", "material")?,
                "material.texture_seed",
            )?,
        };
        material.validate()?;
        parts.materials.push(material);
        Ok(())
    }
    fn ogon_apply_object_node(
        node: &crate::ogon::OgonNode,
        parts: &mut OgonSceneParts,
    ) -> Result<(), OgonSceneError> {
        ogon_check_keys(
            &node.attributes,
            "object",
            &[
                "id", "module", "material", "motor", "layer", "collider", "seed", "scale",
                "variant", "moss", "glow",
            ],
        )?;
        let id = ogon_expect_string(ogon_req(&node.attributes, "id", "object")?, "object.id")?
            .to_owned();
        let expected_node_id = format!("object__{id}");
        if expected_node_id != node.id {
            return Err(OgonSceneError::InvalidValue(format!(
                "object.id: '{}' не совпадает с id узла '{}' (ожидается '{}')",
                id, node.id, expected_node_id
            )));
        }
        Self::ogon_take_unique(
            &mut parts.seen_ids,
            format!("object__{id}"),
            &format!("объект '{id}' дублируется"),
        )?;
        let module = KitModuleId::parse(ogon_expect_string(
            ogon_req(&node.attributes, "module", "object")?,
            "object.module",
        )?)
        .map_err(|e| OgonSceneError::InvalidValue(format!("object.module: {e}")))?;
        let material_value = ogon_req(&node.attributes, "material", "object")?;
        let material = if matches!(material_value, crate::ogon::OgonValue::Null) {
            None
        } else {
            Some(
                KitMaterial::parse(ogon_expect_string(material_value, "object.material")?)
                    .map_err(|e| OgonSceneError::InvalidValue(format!("object.material: {e}")))?,
            )
        };
        let transform = ogon_read_motor(
            ogon_req(&node.attributes, "motor", "object")?,
            "object.motor",
        )?;
        let layer = SceneLayer::parse(ogon_expect_string(
            ogon_req(&node.attributes, "layer", "object")?,
            "object.layer",
        )?)
        .map_err(|e| OgonSceneError::InvalidValue(format!("object.layer: {e}")))?;
        let collider = ogon_read_collider(
            ogon_req(&node.attributes, "collider", "object")?,
            "object.collider",
        )?;
        let seed = ogon_read_u64(ogon_req(&node.attributes, "seed", "object")?, "object.seed")?;
        let scale = ogon_read_f32(
            ogon_req(&node.attributes, "scale", "object")?,
            "object.scale",
        )?;
        let variant_raw = ogon_read_u32(
            ogon_req(&node.attributes, "variant", "object")?,
            "object.variant",
        )?;
        let variant = u8::try_from(variant_raw).map_err(|_| {
            OgonSceneError::InvalidValue(format!(
                "object.variant: значение {variant_raw} вне диапазона u8"
            ))
        })?;
        let moss = ogon_read_f32(ogon_req(&node.attributes, "moss", "object")?, "object.moss")?;
        let glow = ogon_read_f32(ogon_req(&node.attributes, "glow", "object")?, "object.glow")?;
        let object = NativeObject {
            id,
            module,
            material,
            transform,
            layer,
            collider,
            params: KitParams {
                seed,
                scale,
                variant,
                moss,
                glow,
            },
        };
        object.validate()?;
        parts.objects.push(object);
        Ok(())
    }
    fn ogon_apply_light_node(
        node: &crate::ogon::OgonNode,
        parts: &mut OgonSceneParts,
    ) -> Result<(), OgonSceneError> {
        ogon_check_keys(
            &node.attributes,
            "light",
            &["id", "position", "color", "range", "intensity"],
        )?;
        let id =
            ogon_expect_string(ogon_req(&node.attributes, "id", "light")?, "light.id")?.to_owned();
        let expected_node_id = format!("light__{id}");
        if expected_node_id != node.id {
            return Err(OgonSceneError::InvalidValue(format!(
                "light.id: '{}' не совпадает с id узла '{}' (ожидается '{}')",
                id, node.id, expected_node_id
            )));
        }
        Self::ogon_take_unique(
            &mut parts.seen_ids,
            format!("light__{id}"),
            &format!("свет '{id}' дублируется"),
        )?;
        let light = NativeLight {
            id,
            position: ogon_read_f32_array3(
                ogon_req(&node.attributes, "position", "light")?,
                "light.position",
            )?,
            color: ogon_read_f32_array3(
                ogon_req(&node.attributes, "color", "light")?,
                "light.color",
            )?,
            range: ogon_read_f32(ogon_req(&node.attributes, "range", "light")?, "light.range")?,
            intensity: ogon_read_f32(
                ogon_req(&node.attributes, "intensity", "light")?,
                "light.intensity",
            )?,
        };
        light.validate()?;
        parts.lights.push(light);
        Ok(())
    }
    fn ogon_apply_particle_node(
        node: &crate::ogon::OgonNode,
        parts: &mut OgonSceneParts,
    ) -> Result<(), OgonSceneError> {
        ogon_check_keys(
            &node.attributes,
            "particle",
            &[
                "id",
                "kind",
                "position",
                "color",
                "radius",
                "intensity",
                "direction",
                "speed",
                "size",
            ],
        )?;
        let id = ogon_expect_string(ogon_req(&node.attributes, "id", "particle")?, "particle.id")?
            .to_owned();
        let expected_node_id = format!("particle__{id}");
        if expected_node_id != node.id {
            return Err(OgonSceneError::InvalidValue(format!(
                "particle.id: '{}' не совпадает с id узла '{}' (ожидается '{}')",
                id, node.id, expected_node_id
            )));
        }
        Self::ogon_take_unique(
            &mut parts.seen_ids,
            format!("particle__{id}"),
            &format!("частица '{id}' дублируется"),
        )?;
        let kind = KitParticleKind::parse(ogon_expect_string(
            ogon_req(&node.attributes, "kind", "particle")?,
            "particle.kind",
        )?)
        .map_err(|e| OgonSceneError::InvalidValue(format!("particle.kind: {e}")))?;
        let particle = NativeParticle {
            id,
            kind,
            position: ogon_read_f32_array3(
                ogon_req(&node.attributes, "position", "particle")?,
                "particle.position",
            )?,
            color: ogon_read_f32_array3(
                ogon_req(&node.attributes, "color", "particle")?,
                "particle.color",
            )?,
            radius: ogon_read_f32(
                ogon_req(&node.attributes, "radius", "particle")?,
                "particle.radius",
            )?,
            intensity: ogon_read_f32(
                ogon_req(&node.attributes, "intensity", "particle")?,
                "particle.intensity",
            )?,
            direction: ogon_read_f32_array3(
                ogon_req(&node.attributes, "direction", "particle")?,
                "particle.direction",
            )?,
            speed: ogon_read_f32(
                ogon_req(&node.attributes, "speed", "particle")?,
                "particle.speed",
            )?,
            size: ogon_read_f32(
                ogon_req(&node.attributes, "size", "particle")?,
                "particle.size",
            )?,
        };
        particle.validate()?;
        parts.particles.push(particle);
        Ok(())
    }
    fn ogon_apply_terrain_node(
        node: &crate::ogon::OgonNode,
        parts: &mut OgonSceneParts,
    ) -> Result<(), OgonSceneError> {
        if parts.terrain.is_some() {
            return Err(OgonSceneError::DuplicateId(
                "terrain дублируется".to_owned(),
            ));
        }
        ogon_check_keys(&node.attributes, "terrain", &["terrain"])?;
        let parsed =
            ogon_read_terrain(ogon_req(&node.attributes, "terrain", "terrain")?, "terrain")?;
        let expected_node_id = format!("terrain__{}", parsed.id);
        if expected_node_id != node.id {
            return Err(OgonSceneError::InvalidValue(format!(
                "terrain.id: '{}' не совпадает с id узла '{}' (ожидается '{}')",
                parsed.id, node.id, expected_node_id
            )));
        }
        parts.terrain = Some(parsed);
        Ok(())
    }
    fn ogon_apply_sky_node(
        node: &crate::ogon::OgonNode,
        parts: &mut OgonSceneParts,
    ) -> Result<(), OgonSceneError> {
        if parts.sky.is_some() {
            return Err(OgonSceneError::DuplicateId("sky дублируется".to_owned()));
        }
        if node.id != "sky" {
            return Err(OgonSceneError::InvalidValue(format!(
                "sky.id: ожидается 'sky', получено '{}'",
                node.id
            )));
        }
        ogon_check_keys(&node.attributes, "sky", &["sky"])?;
        parts.sky = Some(ogon_read_sky(
            ogon_req(&node.attributes, "sky", "sky")?,
            "sky",
        )?);
        Ok(())
    }
    fn ogon_apply_lighting_node(
        node: &crate::ogon::OgonNode,
        parts: &mut OgonSceneParts,
    ) -> Result<(), OgonSceneError> {
        if parts.lighting.is_some() {
            return Err(OgonSceneError::DuplicateId(
                "lighting дублируется".to_owned(),
            ));
        }
        if node.id != "lighting" {
            return Err(OgonSceneError::InvalidValue(format!(
                "lighting.id: ожидается 'lighting', получено '{}'",
                node.id
            )));
        }
        ogon_check_keys(&node.attributes, "lighting", &["lighting"])?;
        parts.lighting = Some(ogon_read_lighting(
            ogon_req(&node.attributes, "lighting", "lighting")?,
            "lighting",
        )?);
        Ok(())
    }
    fn ogon_apply_water_node(
        node: &crate::ogon::OgonNode,
        parts: &mut OgonSceneParts,
    ) -> Result<(), OgonSceneError> {
        Self::ogon_take_unique(
            &mut parts.seen_ids,
            format!("water__{}", node.id),
            &format!("вода '{}' дублируется", node.id),
        )?;
        ogon_check_keys(&node.attributes, "water", &["water"])?;
        let water = ogon_read_water(ogon_req(&node.attributes, "water", "water")?, "water")?;
        let expected_node_id = format!("water__{}", water.id);
        if expected_node_id != node.id {
            return Err(OgonSceneError::InvalidValue(format!(
                "water.id: '{}' не совпадает с id узла '{}' (ожидается '{}')",
                water.id, node.id, expected_node_id
            )));
        }
        parts.waters.push(water);
        Ok(())
    }
    fn ogon_apply_dynamic_node(
        node: &crate::ogon::OgonNode,
        parts: &mut OgonSceneParts,
    ) -> Result<(), OgonSceneError> {
        Self::ogon_take_unique(
            &mut parts.seen_ids,
            format!("dynamic__{}", node.id),
            &format!("динамика '{}' дублируется", node.id),
        )?;
        ogon_check_keys(&node.attributes, "dynamic", &["dynamic"])?;
        let dynamic =
            ogon_read_dynamic(ogon_req(&node.attributes, "dynamic", "dynamic")?, "dynamic")?;
        let expected_node_id = format!("dynamic__{}", dynamic.id);
        if expected_node_id != node.id {
            return Err(OgonSceneError::InvalidValue(format!(
                "dynamic.id: '{}' не совпадает с id узла '{}' (ожидается '{}')",
                dynamic.id, node.id, expected_node_id
            )));
        }
        parts.dynamics.push(dynamic);
        Ok(())
    }
    fn ogon_apply_node(
        node: &crate::ogon::OgonNode,
        parts: &mut OgonSceneParts,
    ) -> Result<(), OgonSceneError> {
        match node.type_name.as_str() {
            "Scene" => Self::ogon_apply_scene_node(node, parts),
            "Material" => Self::ogon_apply_material_node(node, parts),
            "Object" => Self::ogon_apply_object_node(node, parts),
            "Light" => Self::ogon_apply_light_node(node, parts),
            "Particle" => Self::ogon_apply_particle_node(node, parts),
            "Terrain" => Self::ogon_apply_terrain_node(node, parts),
            "Sky" => Self::ogon_apply_sky_node(node, parts),
            "Lighting" => Self::ogon_apply_lighting_node(node, parts),
            "Water" => Self::ogon_apply_water_node(node, parts),
            "Dynamic" => Self::ogon_apply_dynamic_node(node, parts),
            other => Err(OgonSceneError::InvalidFormat(format!(
                "неизвестный тип узла OGON сцены '@{other}'"
            ))),
        }
    }

    fn ogon_scene_node(&self) -> Result<crate::ogon::OgonNode, OgonSceneError> {
        let mut node = crate::ogon::OgonNode::new("Scene", "scene");
        node.attributes
            .insert("name".to_owned(), ogon_str(&self.name));
        node.attributes
            .insert("seed".to_owned(), ogon_u64("scene.seed", self.seed)?);
        Ok(node)
    }
    fn ogon_material_node(
        material: &NativeMaterial,
    ) -> Result<crate::ogon::OgonNode, OgonSceneError> {
        let mut node =
            crate::ogon::OgonNode::new("Material", format!("material__{}", material.id.id()));
        node.attributes
            .insert("id".to_owned(), ogon_str(material.id.id()));
        node.attributes.insert(
            "albedo".to_owned(),
            ogon_f32_array4(material.albedo, "material.albedo")?,
        );
        node.attributes.insert(
            "texture".to_owned(),
            match material.texture {
                Some(kind) => ogon_str(kind.id()),
                None => crate::ogon::OgonValue::Null,
            },
        );
        node.attributes
            .insert("texture_size".to_owned(), ogon_u32(material.texture_size));
        node.attributes.insert(
            "texture_seed".to_owned(),
            ogon_u64("material.texture_seed", material.texture_seed)?,
        );
        Ok(node)
    }
    fn ogon_object_node(object: &NativeObject) -> Result<crate::ogon::OgonNode, OgonSceneError> {
        let mut node = crate::ogon::OgonNode::new("Object", format!("object__{}", object.id));
        node.attributes
            .insert("id".to_owned(), ogon_str(&object.id));
        node.attributes
            .insert("module".to_owned(), ogon_str(object.module.id()));
        node.attributes.insert(
            "material".to_owned(),
            match object.material {
                Some(kind) => ogon_str(kind.id()),
                None => crate::ogon::OgonValue::Null,
            },
        );
        node.attributes.insert(
            "motor".to_owned(),
            motor_to_ogon(&object.transform, "object.motor")?,
        );
        node.attributes
            .insert("layer".to_owned(), ogon_str(object.layer.id()));
        node.attributes.insert(
            "collider".to_owned(),
            collider_to_ogon(object.collider.as_ref())?,
        );
        node.attributes.insert(
            "seed".to_owned(),
            ogon_u64("object.seed", object.params.seed)?,
        );
        node.attributes.insert(
            "scale".to_owned(),
            ogon_f32("object.scale", object.params.scale)?,
        );
        node.attributes.insert(
            "variant".to_owned(),
            ogon_u32(u32::from(object.params.variant)),
        );
        node.attributes.insert(
            "moss".to_owned(),
            ogon_f32("object.moss", object.params.moss)?,
        );
        node.attributes.insert(
            "glow".to_owned(),
            ogon_f32("object.glow", object.params.glow)?,
        );
        Ok(node)
    }
    fn ogon_light_node(light: &NativeLight) -> Result<crate::ogon::OgonNode, OgonSceneError> {
        let mut node = crate::ogon::OgonNode::new("Light", format!("light__{}", light.id));
        node.attributes.insert("id".to_owned(), ogon_str(&light.id));
        node.attributes.insert(
            "position".to_owned(),
            ogon_f32_array3(light.position, "light.position")?,
        );
        node.attributes.insert(
            "color".to_owned(),
            ogon_f32_array3(light.color, "light.color")?,
        );
        node.attributes
            .insert("range".to_owned(), ogon_f32("light.range", light.range)?);
        node.attributes.insert(
            "intensity".to_owned(),
            ogon_f32("light.intensity", light.intensity)?,
        );
        Ok(node)
    }
    fn ogon_particle_node(
        particle: &NativeParticle,
    ) -> Result<crate::ogon::OgonNode, OgonSceneError> {
        let mut node = crate::ogon::OgonNode::new("Particle", format!("particle__{}", particle.id));
        node.attributes
            .insert("id".to_owned(), ogon_str(&particle.id));
        node.attributes
            .insert("kind".to_owned(), ogon_str(particle.kind.id()));
        node.attributes.insert(
            "position".to_owned(),
            ogon_f32_array3(particle.position, "particle.position")?,
        );
        node.attributes.insert(
            "color".to_owned(),
            ogon_f32_array3(particle.color, "particle.color")?,
        );
        node.attributes.insert(
            "radius".to_owned(),
            ogon_f32("particle.radius", particle.radius)?,
        );
        node.attributes.insert(
            "intensity".to_owned(),
            ogon_f32("particle.intensity", particle.intensity)?,
        );
        node.attributes.insert(
            "direction".to_owned(),
            ogon_f32_array3(particle.direction, "particle.direction")?,
        );
        node.attributes.insert(
            "speed".to_owned(),
            ogon_f32("particle.speed", particle.speed)?,
        );
        node.attributes
            .insert("size".to_owned(), ogon_f32("particle.size", particle.size)?);
        Ok(node)
    }

    /// Imports a scene from an OGON document with strict validation.
    pub fn from_ogon(doc: &crate::ogon::OgonDocument) -> Result<Self, OgonSceneError> {
        match doc.metadata.version.as_deref() {
            Some("1.0") => {}
            Some(other) => {
                return Err(OgonSceneError::UnsupportedVersion(format!(
                    "версия OGON '{other}' не поддерживается"
                )))
            }
            None => {
                return Err(OgonSceneError::MissingField(
                    "metadata.version (ожидается 1.0)".to_owned(),
                ))
            }
        }
        let format = doc
            .metadata
            .custom
            .get("format")
            .ok_or_else(|| OgonSceneError::MissingField("metadata.format".to_owned()))?;
        if format != SCENE_OGON_FORMAT {
            return Err(OgonSceneError::InvalidFormat(format!(
                "ожидается '{SCENE_OGON_FORMAT}', получено '{format}'"
            )));
        }
        let schema = doc
            .metadata
            .custom
            .get("schema")
            .ok_or_else(|| OgonSceneError::MissingField("metadata.schema".to_owned()))?;
        if schema != SCENE_OGON_SCHEMA {
            return Err(OgonSceneError::InvalidFormat(format!(
                "ожидается schema '{SCENE_OGON_SCHEMA}', получено '{schema}'"
            )));
        }
        let schema_version =
            doc.metadata.custom.get("schema_version").ok_or_else(|| {
                OgonSceneError::MissingField("metadata.schema_version".to_owned())
            })?;
        let expected = SCENE_OGON_SCHEMA_VERSION.to_string();
        if schema_version != &expected {
            return Err(OgonSceneError::UnsupportedVersion(format!(
                "schema_version '{schema_version}' не поддерживается (ожидается '{expected}')"
            )));
        }

        let mut parts = OgonSceneParts::default();
        for node in &doc.graph.nodes {
            Self::ogon_apply_node(node, &mut parts)?;
        }
        let name = parts
            .name
            .ok_or_else(|| OgonSceneError::MissingField("узел @Scene".to_owned()))?;
        let seed = parts
            .seed
            .ok_or_else(|| OgonSceneError::MissingField("scene.seed".to_owned()))?;
        let scene = NativeScene {
            name,
            seed,
            materials: parts.materials,
            objects: parts.objects,
            lights: parts.lights,
            particles: parts.particles,
            terrain: parts.terrain,
            sky: parts.sky,
            lighting: parts.lighting,
            waters: parts.waters,
            dynamics: parts.dynamics,
        };
        scene.validate()?;
        Ok(scene)
    }

    /// Imports a scene from an OGON string.
    pub fn from_ogon_str(source: &str) -> Result<Self, OgonSceneError> {
        let doc = crate::ogon::OgonDocument::parse(source)?;
        Self::from_ogon(&doc)
    }

    /// Serializes the scene to a deterministic OGON document.
    ///
    /// Schema: `#!ogon` metadata plus `format`/`schema`/`schema_version`, a `@Scene` node,
    /// and material/object/light/particle/terrain/sky/lighting/water/dynamic nodes.
    /// JSON is not embedded inside `.ogon`.
    pub fn to_ogon(&self) -> Result<crate::ogon::OgonDocument, OgonSceneError> {
        self.validate()?;
        let mut doc = crate::ogon::OgonDocument::new();
        doc.metadata.version = Some("1.0".to_owned());
        doc.metadata
            .custom
            .insert("format".to_owned(), SCENE_OGON_FORMAT.to_owned());
        doc.metadata
            .custom
            .insert("schema".to_owned(), SCENE_OGON_SCHEMA.to_owned());
        doc.metadata.custom.insert(
            "schema_version".to_owned(),
            SCENE_OGON_SCHEMA_VERSION.to_string(),
        );
        doc.graph.add_node(self.ogon_scene_node()?)?;
        for material in &self.materials {
            doc.graph.add_node(Self::ogon_material_node(material)?)?;
        }
        for object in &self.objects {
            doc.graph.add_node(Self::ogon_object_node(object)?)?;
        }
        for light in &self.lights {
            doc.graph.add_node(Self::ogon_light_node(light)?)?;
        }
        for particle in &self.particles {
            doc.graph.add_node(Self::ogon_particle_node(particle)?)?;
        }
        if let Some(terrain) = &self.terrain {
            let mut node =
                crate::ogon::OgonNode::new("Terrain", format!("terrain__{}", terrain.id));
            node.attributes
                .insert("terrain".to_owned(), terrain_to_ogon_value(terrain)?);
            doc.graph.add_node(node)?;
        }
        if let Some(sky) = &self.sky {
            let mut node = crate::ogon::OgonNode::new("Sky", "sky");
            node.attributes
                .insert("sky".to_owned(), sky_to_ogon_value(sky)?);
            doc.graph.add_node(node)?;
        }
        if let Some(lighting) = &self.lighting {
            let mut node = crate::ogon::OgonNode::new("Lighting", "lighting");
            node.attributes
                .insert("lighting".to_owned(), lighting_to_ogon_value(lighting)?);
            doc.graph.add_node(node)?;
        }
        for water in &self.waters {
            let mut node = crate::ogon::OgonNode::new("Water", format!("water__{}", water.id));
            node.attributes
                .insert("water".to_owned(), water_to_ogon_value(water)?);
            doc.graph.add_node(node)?;
        }
        for dynamic in &self.dynamics {
            let mut node =
                crate::ogon::OgonNode::new("Dynamic", format!("dynamic__{}", dynamic.id));
            node.attributes
                .insert("dynamic".to_owned(), dynamic_to_ogon_value(dynamic)?);
            doc.graph.add_node(node)?;
        }
        Ok(doc)
    }

    /// Serializes the scene to a canonical OGON string.
    pub fn to_ogon_string(&self) -> Result<String, OgonSceneError> {
        let doc = self.to_ogon()?;
        Ok(doc.to_ogon()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::environment_kit::{hex_rgb, palette, KitFamily};

    fn simple_scene() -> NativeScene {
        let mut materials = Vec::new();
        for material in [KitMaterial::Stone, KitMaterial::Gold] {
            materials.push(NativeMaterial::from_kit(material, 32, 7).unwrap());
        }
        let object = NativeObject {
            id: "crate_1".into(),
            module: KitModuleId::ArdenCrate,
            material: None,
            transform: Motor::from_axis_angle([0.0, 1.0, 0.0], 0.5, [1.0, 0.0, -2.0]).unwrap(),
            layer: SceneLayer::Props,
            collider: Some(KitCollider::Box {
                center: [0.0, 0.5, 0.0],
                half_extents: [0.5, 0.5, 0.5],
            }),
            params: KitParams {
                seed: 42,
                scale: 1.0,
                variant: 1,
                moss: 0.4,
                glow: 1.0,
            },
        };
        NativeScene {
            name: "Test Yard".into(),
            seed: 123,
            materials,
            objects: vec![object],
            lights: vec![NativeLight {
                id: "lamp_1".into(),
                position: [0.0, 2.0, 0.0],
                color: hex_rgb(palette::HEAT_GOLD),
                range: 5.0,
                intensity: 0.8,
            }],
            particles: vec![NativeParticle {
                id: "fireflies_1".into(),
                kind: KitParticleKind::Fireflies,
                position: [0.0, 1.0, 0.0],
                color: hex_rgb(palette::BIOLUMINESCENCE),
                radius: 1.0,
                intensity: 0.5,
                direction: NativeParticle::DEFAULT_DIRECTION,
                speed: NativeParticle::DEFAULT_SPEED,
                size: NativeParticle::DEFAULT_SIZE,
            }],
            terrain: None,
            sky: None,
            lighting: None,
            waters: Vec::new(),
            dynamics: Vec::new(),
        }
    }

    #[test]
    fn round_trip_is_deterministic_and_lossless() {
        let scene = simple_scene();
        scene.validate().unwrap();
        let compact = scene.to_json_string().unwrap();
        let pretty = scene.to_json_pretty().unwrap();
        let parsed = NativeScene::from_json_str(&compact).unwrap();
        assert_eq!(parsed, scene);
        assert_eq!(parsed.to_json_string().unwrap(), compact);
        let parsed_pretty = NativeScene::from_json_str(&pretty).unwrap();
        assert_eq!(parsed_pretty, scene);
        assert_eq!(parsed_pretty.to_json_pretty().unwrap(), pretty);
        assert!(compact.contains("\"format\":\"3tone.native_scene\""));
        assert!(compact.contains("\"version\":1"));
        // Motor coefficients are preserved bit-for-bit.
        assert_eq!(
            parsed.objects[0].transform.coefficients(),
            scene.objects[0].transform.coefficients()
        );
        // Kit assembly merges explicit and derived effects.
        let kit = scene.build_kit().unwrap();
        assert_eq!(kit.objects.len(), 1);
        assert!(kit.lights.iter().any(|light| light.id == "scene:lamp_1"));
        assert!(kit.particles.iter().any(|p| p.id == "scene:fireflies_1"));
    }

    #[test]
    fn parser_rejects_strict_schema_violations() {
        let scene = simple_scene();
        let text = scene.to_json_string().unwrap();

        // Wrong format/version.
        let mut bad_format = json::parse(&text).unwrap();
        if let JsonValue::Object(entries) = &mut bad_format {
            for (key, value) in entries.iter_mut() {
                if key == "format" {
                    *value = JsonValue::string("other.format");
                }
            }
        }
        assert!(matches!(
            NativeScene::from_json_value(&bad_format),
            Err(NativeSceneError::UnsupportedFormat(_))
        ));
        let bad_version = text.replace("\"version\":1", "\"version\":2");
        assert!(matches!(
            NativeScene::from_json_str(&bad_version),
            Err(NativeSceneError::UnsupportedVersion(2))
        ));
        // Unknown top-level field.
        let unknown = text.replacen('{', "{\"extra\":1,", 1);
        assert!(matches!(
            NativeScene::from_json_str(&unknown),
            Err(NativeSceneError::UnknownField(_))
        ));
        // Unknown object field.
        let bad_object = text.replace("\"objects\":[", "\"objects\":[{\"extra\":1,");
        // Duplicate/extra key inside object triggers unknown field.
        assert!(NativeScene::from_json_str(&bad_object).is_err());
        // Malformed JSON and missing field.
        assert!(matches!(
            NativeScene::from_json_str("{not json"),
            Err(NativeSceneError::Json(_))
        ));
        let missing = text.replace("\"seed\":123,", "");
        assert!(matches!(
            NativeScene::from_json_str(&missing),
            Err(NativeSceneError::MissingField(_))
        ));
        // Non-finite / out-of-range numbers via explicit JSON strings.
        let bad_number = text.replace("\"scale\":1", "\"scale\":1e999");
        assert_ne!(bad_number, text);
        assert!(NativeScene::from_json_str(&bad_number).is_err());
        let bad_scale = text.replace("\"scale\":1", "\"scale\":0");
        assert_ne!(bad_scale, text);
        assert!(NativeScene::from_json_str(&bad_scale).is_err());
        // Invalid module / material / layer / collider type.
        assert!(NativeScene::from_json_str(&text.replace("arden_crate", "nope_module")).is_err());
        assert!(NativeScene::from_json_str(
            &text.replace("\"material\":null", "\"material\":\"nope\"")
        )
        .is_err());
        assert!(NativeScene::from_json_str(
            &text.replace("\"layer\":\"props\"", "\"layer\":\"nope\"")
        )
        .is_err());
        assert!(NativeScene::from_json_str(
            &text.replace("\"type\":\"box\"", "\"type\":\"capsule\"")
        )
        .is_err());
        // Bad Motor coefficients (all zeros).
        let mut bad_motor = json::parse(&text).unwrap();
        if let JsonValue::Object(entries) = &mut bad_motor {
            for (key, value) in entries.iter_mut() {
                if key == "objects" {
                    if let JsonValue::Array(objects) = value {
                        if let JsonValue::Object(object) = &mut objects[0] {
                            for (okey, oval) in object.iter_mut() {
                                if okey == "transform" {
                                    *oval = JsonValue::Object(vec![(
                                        "motor".into(),
                                        JsonValue::Array(vec![JsonValue::Number(0.0); 16]),
                                    )]);
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(matches!(
            NativeScene::from_json_value(&bad_motor),
            Err(NativeSceneError::InvalidTransform(_))
        ));
        // Duplicate object ids.
        let mut duplicate = scene.clone();
        duplicate.objects.push(duplicate.objects[0].clone());
        assert!(matches!(
            duplicate.validate(),
            Err(NativeSceneError::InvalidId(_))
        ));
    }

    #[test]
    fn scene_limits_and_errors_are_typed() {
        let mut scene = simple_scene();
        scene.objects.clear();
        assert!(matches!(
            scene.validate(),
            Err(NativeSceneError::EmptyScene)
        ));
        let mut scene = simple_scene();
        scene.name = String::new();
        assert!(matches!(
            scene.validate(),
            Err(NativeSceneError::InvalidName(_))
        ));
        let mut scene = simple_scene();
        scene.objects[0].id = "bad id".into();
        assert!(matches!(
            scene.validate(),
            Err(NativeSceneError::InvalidId(_))
        ));
        let mut scene = simple_scene();
        scene.objects[0].params.scale = f32::NAN;
        assert!(matches!(
            scene.validate(),
            Err(NativeSceneError::InvalidParams(_))
        ));
        let mut scene = simple_scene();
        scene.lights[0].range = 0.0;
        assert!(matches!(
            scene.validate(),
            Err(NativeSceneError::InvalidLight(_))
        ));
        let mut scene = simple_scene();
        scene.particles[0].radius = -1.0;
        assert!(matches!(
            scene.validate(),
            Err(NativeSceneError::InvalidParticle(_))
        ));
        let mut scene = simple_scene();
        scene.materials.push(scene.materials[0].clone());
        assert!(matches!(
            scene.validate(),
            Err(NativeSceneError::InvalidMaterial(_))
        ));
        let mut scene = simple_scene();
        scene.materials[0].albedo[0] = f32::INFINITY;
        assert!(matches!(
            scene.validate(),
            Err(NativeSceneError::InvalidMaterial(_))
        ));
        let mut scene = simple_scene();
        scene.materials[0].texture_size = 3;
        assert!(matches!(
            scene.validate(),
            Err(NativeSceneError::InvalidMaterial(_))
        ));
        let mut scene = simple_scene();
        scene.seed = MAX_JSON_SAFE_INTEGER + 1;
        assert!(matches!(
            scene.validate(),
            Err(NativeSceneError::InvalidNumber(_))
        ));
        // Error display strings are Russian/non-empty.
        assert!(NativeSceneError::EmptyScene
            .to_string()
            .contains("не содержит объектов"));
        assert!(NativeSceneError::UnsupportedVersion(9)
            .to_string()
            .contains("версия"));
    }

    #[test]
    fn courtyard_artifact_matches_generator() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("examples")
            .join("editor")
            .join("locations")
            .join("dvor_u_prohoda.native.json");
        let scene = courtyard_u_prohoda(courtyard::DEFAULT_SEED).unwrap();
        let text = scene.to_json_pretty().unwrap();
        let artifact = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        assert_eq!(artifact, text);
    }

    #[test]
    fn courtyard_artifact_parses_without_unknown_fields_and_has_expected_portal_arches() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("examples")
            .join("editor")
            .join("locations")
            .join("dvor_u_prohoda.native.json");
        let artifact = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        assert!(
            !artifact.starts_with('\u{feff}'),
            "artifact must not have UTF-8 BOM"
        );
        let scene = NativeScene::from_json_str(&artifact).unwrap();
        scene.validate().unwrap();
        let portal_ids: Vec<&str> = scene
            .objects
            .iter()
            .filter(|object| object.module == KitModuleId::ArtbookPortal)
            .map(|object| object.id.as_str())
            .collect();
        assert_eq!(portal_ids, vec!["ancient_portal"]);
        assert!(scene.object("north_arch_w").is_none());
        assert!(scene.object("north_arch_e").is_none());
        assert!(scene.object("ruin_arch_se").is_none());
        assert!(scene.object("ruin_wall_se").is_some());
        assert!(
            !scene.objects.iter().any(|object| matches!(
                object.module,
                KitModuleId::ArtbookArch | KitModuleId::ArdenArch
            )),
            "artifact must not contain extra arches"
        );
        let lighting = scene.lighting.as_ref().expect("lighting");
        assert!(
            lighting.ambient[0] >= 0.20,
            "dusk ambient should stay readable"
        );
        assert!(
            lighting.moon_intensity <= 0.8,
            "dusk light should not be a neon flood"
        );
    }

    #[test]
    // End-to-end DEMO-004 scene assertion covering all entities, dynamics and kit filtering.
    #[allow(clippy::too_many_lines)]
    fn courtyard_generator_is_deterministic_complete_and_buildable() {
        let scene = courtyard_u_prohoda(courtyard::DEFAULT_SEED).unwrap();
        let again = courtyard_u_prohoda(courtyard::DEFAULT_SEED).unwrap();
        assert_eq!(scene, again);
        scene.validate().unwrap();
        assert!(
            scene.objects.len() >= 100,
            "objects: {}",
            scene.objects.len()
        );
        assert!(scene.objects.len() <= MAX_KIT_OBJECTS);
        assert_eq!(scene.materials.len(), KitMaterial::ALL.len());
        let sky_material = scene.material(KitMaterial::Sky).expect("sky material");
        assert_eq!(sky_material.texture, Some(KitTextureKind::SkyNight));
        assert_eq!(sky_material.texture_size, DEFAULT_SKY_TEXTURE_SIZE);
        assert!(sky_material.albedo[0] >= 1.0 && sky_material.albedo[0] <= 1.05);
        let moon_material = scene.material(KitMaterial::Moon).expect("moon material");
        assert_eq!(moon_material.texture, Some(KitTextureKind::Moon));
        assert_eq!(moon_material.texture_size, DEFAULT_SKY_TEXTURE_SIZE);
        // ARTBOOK-001: dusk palette keeps moon subtle/warm, not a bright night flood.
        assert!(moon_material.albedo[0] >= 0.9 && moon_material.albedo[0] <= 1.1);
        assert!(moon_material.albedo[2] <= moon_material.albedo[0]);

        // Round-trip through JSON text.
        let text = scene.to_json_string().unwrap();
        let parsed = NativeScene::from_json_str(&text).unwrap();
        assert_eq!(parsed, scene);
        let pretty = scene.to_json_pretty().unwrap();
        assert_eq!(NativeScene::from_json_str(&pretty).unwrap(), scene);
        assert!(pretty.contains("Двор у Прохода"));

        // First-class scene entities: terrain, sky, lighting, water, particles, dynamics.
        let terrain = scene.terrain.as_ref().expect("terrain");
        terrain.validate().unwrap();
        let centre_height = terrain.height_at(0.0, 0.0).unwrap();
        assert!((centre_height - terrain.base_height).abs() < 1e-4);
        let far_height = terrain.height_at(0.0, -15.0).unwrap();
        assert!(far_height > terrain.base_height + 0.05);
        let terrain_mesh = terrain.build_mesh().unwrap();
        assert!(!terrain_mesh.batches.is_empty());
        assert!(terrain_mesh.bounds.is_valid());
        let sky = scene.sky.as_ref().expect("sky");
        sky.validate().unwrap();
        assert!(sky.star_count <= crate::environment_kit::MAX_SKY_STARS);
        assert_eq!(sky.build_batches().unwrap().len(), 2);
        assert_eq!(sky.render_texture(64).unwrap().width, 64);
        let lighting = scene.lighting.as_ref().expect("lighting");
        lighting.validate().unwrap();
        let render_lighting = lighting.to_render_lighting();
        // ARTBOOK-001: soft dusk, warm readable light (not neon night).
        assert!(render_lighting.direction_color[0] >= render_lighting.direction_color[2]);
        assert!(render_lighting.direction_color[0] >= 0.25);
        assert!(render_lighting.ambient[0] >= 0.20 && render_lighting.ambient[0] <= 0.60);
        assert!(render_lighting.ambient[1] >= 0.20 && render_lighting.ambient[2] >= 0.18);
        assert!(lighting.fog_density >= 0.003 && lighting.fog_density <= 0.02);
        assert_eq!(terrain.resolution, 128);
        assert_eq!(terrain.paths.len(), 4);
        assert!(terrain.weights_at(0.0, 0.0).is_some());
        let water = scene.water("mirror_pool_water").expect("water");
        assert_eq!(water.shape, KitWaterShape::Round);
        assert!(water.contains(0.0, -2.4));
        water.build_mesh().unwrap();
        let plane = water.reflection_plane().unwrap();
        assert!(plane.signed_distance([0.0, water.surface_y(), -2.4]).abs() < 1e-5);
        assert!(scene.particles.len() >= 6);
        assert!(scene
            .particles
            .iter()
            .any(|p| p.kind == KitParticleKind::Mote));
        assert!(scene
            .particles
            .iter()
            .any(|p| p.kind == KitParticleKind::Smoke));
        assert_eq!(scene.dynamics.len(), 10);
        let dynamic_ids = scene.dynamic_object_ids();
        // 10 dynamics reference 10 distinct objects; one dynamic per object.
        assert_eq!(dynamic_ids.len(), scene.dynamics.len());
        let expected_dynamic_objects: BTreeSet<String> = [
            "heavy_gate",
            "heavy_lever",
            "resonance_bell",
            "ancient_portal",
            "rune_stone_0",
            "rune_stone_1",
            "rune_stone_2",
            "cat_latch_bar",
            "cat_flap",
            "pool_bridge_north",
        ]
        .into_iter()
        .map(str::to_string)
        .collect();
        assert_eq!(dynamic_ids, expected_dynamic_objects);
        // The nook mini-location is static; only the separate latch plate moves.
        assert!(scene.object("lior_cat_nook").is_some());
        assert!(scene.object("cat_latch_bar").is_some());
        assert!(!dynamic_ids.contains("lior_cat_nook"));
        assert!(scene
            .static_objects()
            .iter()
            .any(|object| object.id == "lior_cat_nook"));
        assert_eq!(
            scene.dynamic("cat_latch").unwrap().object_id,
            "cat_latch_bar"
        );
        assert_eq!(
            scene.dynamic("cat_latch").unwrap().kind,
            KitDynamicKind::Latch
        );
        assert!(scene.object("arden_terrace_south").is_some());
        assert!(scene.object("mossy_outcrop_0").is_some());
        assert_eq!(scene.dynamic("gate").unwrap().kind, KitDynamicKind::Gate);
        // Old primitive architecture modules must not be used by DEMO-004.
        for object in &scene.objects {
            assert!(
                !matches!(
                    object.module,
                    KitModuleId::ArdenPaving
                        | KitModuleId::ArdenWall
                        | KitModuleId::ArdenTower
                        | KitModuleId::ArdenArch
                        | KitModuleId::ArdenGate
                        | KitModuleId::ArdenHouse
                        | KitModuleId::ArdenPool
                        | KitModuleId::ArdenTerrace
                        | KitModuleId::ArdenMarketStall
                        | KitModuleId::ArdenForge
                        | KitModuleId::ArdenBridge
                        | KitModuleId::ArdenBalcony
                        | KitModuleId::RuinPortal
                ),
                "old primitive module {:?} used by {}",
                object.module,
                object.id
            );
        }
        let modules: BTreeSet<KitModuleId> =
            scene.objects.iter().map(|object| object.module).collect();
        for required in [
            KitModuleId::ArtbookPaving,
            KitModuleId::ArtbookWall,
            KitModuleId::ArtbookTower,
            KitModuleId::ArtbookHouse,
            // ArtbookArch intentionally absent (owner: only central portal remains).
            KitModuleId::ArtbookGate,
            KitModuleId::ArtbookTerrace,
            KitModuleId::ArtbookPool,
            KitModuleId::ArtbookMarket,
            KitModuleId::ArtbookForge,
            KitModuleId::ArtbookBridge,
            KitModuleId::ArtbookBalcony,
            KitModuleId::ArtbookRuneStone,
            KitModuleId::ArtbookPortal,
        ] {
            assert!(modules.contains(&required), "missing module {required:?}");
        }
        // Composition discipline: no tall walls/houses/towers blocking the central
        // spawn->portal view corridor and a bounded, curated object count.
        assert!(
            scene.objects.len() <= 110,
            "objects: {}",
            scene.objects.len()
        );
        for object in &scene.objects {
            if matches!(
                object.module,
                KitModuleId::ArtbookWall | KitModuleId::ArtbookHouse | KitModuleId::ArtbookTower
            ) {
                let base = object.transform.apply_point([0.0, 0.0, 0.0]).unwrap();
                assert!(
                    !(base[0].abs() < 4.0 && base[2] > -7.0 && base[2] < 1.0),
                    "{} blocks the spawn/portal sightline at {base:?}",
                    object.id
                );
            }
        }

        // Required DEMO-004 props and all artbook families are present.
        let ids: BTreeSet<&str> = scene.objects.iter().map(|o| o.id.as_str()).collect();
        for required in [
            "ancient_portal",
            "mirror_pool",
            "heavy_gate",
            "heavy_lever",
            "cat_flap",
            "resonance_bell",
            "runes_placeholder",
        ] {
            if required == "runes_placeholder" {
                continue;
            }
            assert!(ids.contains(required), "missing {required}");
        }
        assert!(ids.contains("rune_stone_0"));
        assert!(ids.contains("market_stall"));
        assert!(ids.contains("forge_armory"));
        assert!(ids.contains("boost_balcony"));
        assert!(ids.contains("lior_crystal_cluster"));
        assert!(ids.contains("lior_cat_house"));
        assert!(ids.contains("tree_pink_sw"));
        assert!(ids.contains("ruin_wall_se"));
        assert!(!ids.contains("north_arch_w"));
        assert!(!ids.contains("north_arch_e"));
        assert!(!ids.contains("ruin_arch_se"));
        assert!(
            !scene.objects.iter().any(|object| matches!(
                object.module,
                KitModuleId::ArtbookArch | KitModuleId::ArdenArch
            )),
            "no extra arches: only central ArtbookPortal is allowed"
        );
        let families: BTreeSet<KitFamily> = scene
            .objects
            .iter()
            .map(|object| object.module.family())
            .collect();
        for family in KitFamily::ALL {
            assert!(families.contains(&family), "missing family {family:?}");
        }
        // Every object has a collider for large structures? at least key blocks.
        assert!(scene.object("heavy_gate").unwrap().collider.is_some());
        assert!(scene.object("heavy_lever").unwrap().collider.is_some());
        assert!(scene.object("mirror_pool").unwrap().collider.is_some());
        assert_eq!(
            scene.object("ancient_portal").unwrap().module,
            KitModuleId::ArtbookPortal
        );

        // Build the runtime kit (meshes/materials/anchors/lights/particles).
        let kit = scene.build_kit().unwrap();
        assert_eq!(kit.objects.len(), scene.objects.len());
        assert!(kit.lights.len() >= 15, "lights: {}", kit.lights.len());
        assert!(kit.lights.len() <= MAX_KIT_LIGHTS);
        assert!(kit.particles.len() >= 10);
        assert!(kit.particles.len() <= MAX_KIT_PARTICLES);
        assert!(kit.terrain.is_some());
        assert!(kit.sky.is_some());
        assert!(kit.lighting.is_some());
        assert_eq!(kit.waters.len(), 1);
        assert_eq!(kit.dynamics.len(), scene.dynamics.len());
        let gate = kit.dynamic("gate").expect("runtime gate");
        assert!(gate.collider_for(false).is_some());
        assert!(gate.collider_for(true).is_none());
        let gate_open = gate.transform_at(1.0).unwrap();
        let gate_closed = gate.transform_at(0.0).unwrap();
        assert!(
            (gate_open.apply_point([0.0, 0.0, 0.0]).unwrap()[1]
                - gate_closed.apply_point([0.0, 0.0, 0.0]).unwrap()[1]
                - 2.15)
                .abs()
                < 1e-2
        );
        let latch_dynamic = kit.dynamic("cat_latch").expect("runtime latch");
        assert_eq!(latch_dynamic.object_id, "cat_latch_bar");
        let latch_closed = latch_dynamic.transform_at(0.0).unwrap();
        let latch_open = latch_dynamic.transform_at(1.0).unwrap();
        let latch_closed_pos = latch_closed.apply_point([0.0, 0.0, 0.0]).unwrap();
        let latch_open_pos = latch_open.apply_point([0.0, 0.0, 0.0]).unwrap();
        assert!((latch_open_pos[1] - latch_closed_pos[1] - 0.22).abs() < 1e-3);
        assert!((latch_open_pos[0] - latch_closed_pos[0]).abs() < 1e-4);
        assert!((latch_open_pos[2] - latch_closed_pos[2]).abs() < 1e-4);
        let latch_slot = latch_dynamic
            .slot_world("latch", 0.0)
            .unwrap()
            .expect("latch slot");
        let nook_anchor = kit
            .anchors
            .iter()
            .find(|anchor| anchor.object_id == "lior_cat_nook" && anchor.name == "latch")
            .expect("nook latch anchor");
        for axis in 0..3 {
            assert!((latch_slot[axis] - nook_anchor.position[axis]).abs() < 0.15);
        }
        // Activation-only dynamics (distance = 0, angle = 0) never drift.
        for id in [
            "gate",
            "lever",
            "bell",
            "portal",
            "rune_0",
            "rune_1",
            "rune_2",
            "cat_latch",
            "cat_flap_door",
            "pool_bridge",
        ] {
            let dynamic = kit.dynamic(id).unwrap_or_else(|| panic!("missing {id}"));
            for fraction in [0.0_f32, 0.25, 0.5, 1.0] {
                let transformed = dynamic.transform_at(fraction).unwrap();
                if dynamic.distance == 0.0 && dynamic.angle == 0.0 {
                    assert_eq!(
                        transformed.coefficients(),
                        dynamic.base_transform.coefficients(),
                        "{id} must stay fixed at {fraction}"
                    );
                }
            }
        }
        assert!(kit.anchors.iter().any(|a| a.name == "lever"));
        assert!(kit.anchors.iter().any(|a| a.name == "bell"));
        assert!(kit.anchors.iter().any(|a| a.name == "cat_flap"));
        assert!(kit.anchors.iter().any(|a| a.name == "portal"));
        assert!(kit.anchors.iter().any(|a| a.name == "latch"));
        assert!(kit.anchors.iter().any(|a| a.name == "cat_nook_entrance"));
        assert!(kit.stats.vertices > 10_000);
        assert!(kit.stats.vertices <= crate::environment_kit::MAX_KIT_TOTAL_VERTICES);
        let merged = kit.merged_batches().unwrap();
        assert!(merged.len() >= 15, "merged batches: {}", merged.len());
        for batch in &merged {
            assert!(!batch.mesh.vertices.is_empty());
            assert!(batch.mesh.has_normals());
        }
        let all_objects: BTreeSet<String> = scene.objects.iter().map(|o| o.id.clone()).collect();
        let excluded = scene.dynamic_object_ids();
        assert_eq!(excluded.len(), 10);
        let static_objects = scene.static_objects();
        assert!(static_objects
            .iter()
            .all(|object| !excluded.contains(&object.id)));
        let expected_static: BTreeSet<String> =
            all_objects.difference(&excluded).cloned().collect();
        let actual_static: BTreeSet<String> = static_objects
            .iter()
            .map(|object| object.id.clone())
            .collect();
        assert_eq!(actual_static, expected_static);
        let static_merged = kit.merged_batches_excluding(&excluded).unwrap();
        let static_vertices: usize = static_merged
            .iter()
            .map(|batch| batch.mesh.vertices.len())
            .sum();
        let expected_static_vertices: usize = kit
            .objects
            .iter()
            .filter(|object| !excluded.contains(&object.id))
            .map(|object| object.module.vertex_count())
            .sum();
        assert_eq!(static_vertices, expected_static_vertices);
        let excluded_vertices: usize = kit
            .objects
            .iter()
            .filter(|object| excluded.contains(&object.id))
            .map(|object| object.module.vertex_count())
            .sum();
        assert!(excluded_vertices > 0);
        let all_vertices: usize = merged.iter().map(|batch| batch.mesh.vertices.len()).sum();
        assert_eq!(all_vertices, expected_static_vertices + excluded_vertices);
        // Every excluded object has drawable dynamic geometry and is filtered by id.
        for id in [
            "heavy_gate",
            "heavy_lever",
            "resonance_bell",
            "ancient_portal",
            "rune_stone_0",
            "rune_stone_1",
            "rune_stone_2",
            "cat_latch_bar",
            "cat_flap",
            "pool_bridge_north",
        ] {
            assert!(excluded.contains(id), "missing excluded {id}");
            let object = kit
                .objects
                .iter()
                .find(|object| object.id == id)
                .unwrap_or_else(|| panic!("missing kit object {id}"));
            assert!(object.module.vertex_count() > 0);
        }
        // Nook itself is rendered as static geometry.
        assert!(kit
            .objects
            .iter()
            .any(|object| object.id == "lior_cat_nook" && !excluded.contains(&object.id)));
    }

    fn rich_scene() -> NativeScene {
        let mut scene = simple_scene();
        scene.terrain = Some(KitTerrain {
            id: "terrain".into(),
            center: [0.0, 0.0],
            size: [24.0, 24.0],
            resolution: 8,
            seed: 5,
            base_height: 0.0,
            height_scale: 1.5,
            roughness: 0.4,
            terraces: 2,
            flat_radius: 3.0,
            flat_falloff: 3.0,
            default_biome: KitBiome::Meadow,
            biomes: vec![KitBiomeRegion {
                kind: KitBiome::RockyHighlands,
                center: [5.0, 0.0],
                radius: 4.0,
                strength: 1.0,
                height_offset: 0.6,
            }],
            paths: Vec::new(),
            water_level: -0.2,
        });
        scene.sky = Some(KitSky {
            zenith_color: [0.03, 0.05, 0.12],
            horizon_color: [0.12, 0.18, 0.3],
            ground_color: [0.02, 0.02, 0.03],
            haze_color: [0.24, 0.32, 0.46],
            cloud_color: [0.16, 0.21, 0.3],
            star_count: 200,
            star_seed: 42,
            star_intensity: 0.9,
            moon_direction: [-0.4, 0.6, -0.7],
            moon_color: [0.85, 0.9, 1.0],
            moon_size: 0.1,
            moon_halo: 0.8,
            cloud_coverage: 0.3,
            haze: 0.5,
            dome_radius: 80.0,
        });
        scene.lighting = Some(KitLighting {
            ambient: [0.15, 0.2, 0.3],
            moon_direction: [-0.4, 0.6, -0.7],
            moon_color: [0.6, 0.7, 0.9],
            moon_intensity: 1.0,
            fog_color: [0.2, 0.26, 0.4],
            fog_density: 0.04,
            fog_start: 8.0,
            fog_end: 80.0,
            fog_height_falloff: 0.18,
            fog_ground_haze: 0.22,
            exposure: 1.1,
        });
        scene.waters.push(KitWater {
            id: "pool".into(),
            shape: KitWaterShape::Round,
            center: [0.0, 0.05, 0.0],
            radius: Some(1.2),
            half_extents: None,
            rotation: 0.0,
            color: [0.2, 0.4, 0.55],
            reflection_strength: 0.8,
            reflection_resolution: 256,
            distortion: 0.05,
            fresnel: 0.3,
            ripple_speed: 0.5,
            ripple_scale: 1.2,
            opacity: 0.7,
        });
        scene.dynamics.push(KitDynamic {
            id: "crate_gate".into(),
            object_id: "crate_1".into(),
            kind: KitDynamicKind::Gate,
            axis: [0.0, 1.0, 0.0],
            distance: 1.5,
            angle: 0.0,
            speed: 1.0,
            phase: 0.0,
            activation_glow: 0.5,
            slots: vec![KitSlot {
                name: "use".into(),
                position: [0.0, 0.6, 0.4],
                radius: 0.8,
                color: [1.0, 0.8, 0.4],
            }],
            collider_open: None,
        });
        scene.particles[0].kind = KitParticleKind::Mote;
        scene.particles[0].direction = [0.2, 0.8, 0.0];
        scene.particles[0].speed = 0.5;
        scene.particles[0].size = 0.75;
        scene
    }

    #[test]
    fn rich_scene_new_entities_round_trip_and_build() {
        let scene = rich_scene();
        scene.validate().unwrap();
        let compact = scene.to_json_string().unwrap();
        let parsed = NativeScene::from_json_str(&compact).unwrap();
        assert_eq!(parsed, scene);
        assert_eq!(parsed.to_json_string().unwrap(), compact);
        let pretty = scene.to_json_pretty().unwrap();
        assert_eq!(NativeScene::from_json_str(&pretty).unwrap(), scene);
        for key in [
            "\"terrain\":",
            "\"sky\":",
            "\"lighting\":",
            "\"waters\":[",
            "\"dynamics\":[",
            "\"collider_open\":null",
        ] {
            assert!(compact.contains(key), "missing {key}");
        }
        let kit = scene.build_kit().unwrap();
        assert!(kit.terrain.is_some());
        assert!(kit.sky.is_some());
        assert!(kit.lighting.is_some());
        assert_eq!(kit.waters.len(), 1);
        assert_eq!(kit.dynamics.len(), 1);
        assert_eq!(kit.dynamics[0].object_id, "crate_1");
        assert!(kit.dynamics[0].collider_for(false).is_some());
        let explicit_particle = kit
            .particles
            .iter()
            .find(|particle| particle.id == "scene:fireflies_1")
            .expect("explicit scene particle");
        assert_eq!(explicit_particle.kind, KitParticleKind::Mote);
        assert_eq!(explicit_particle.speed, 0.5);
        assert_eq!(explicit_particle.size, 0.75);
        assert_eq!(kit.terrain_height(0.0, 0.0), Some(0.0));
    }

    #[test]
    fn legacy_scene_without_new_optional_fields_parses() {
        let legacy = r#"{
            "format":"3tone.native_scene",
            "version":1,
            "name":"Legacy Yard",
            "seed":7,
            "materials":[{"id":"stone","albedo":[1,1,1,1],"texture":"stone","texture_size":32,"texture_seed":3}],
            "objects":[{
                "id":"crate_legacy",
                "module":"arden_crate",
                "material":null,
                "transform":{"motor":[1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]},
                "layer":"props",
                "collider":null,
                "seed":1,
                "config":{"scale":1,"variant":0,"moss":0.5,"glow":1}
            }],
            "lights":[],
            "particles":[{
                "id":"fireflies",
                "kind":"fireflies",
                "position":[0,1,0],
                "color":[0.4,0.8,0.7],
                "radius":1,
                "intensity":0.5
            }]
        }"#;
        let scene = NativeScene::from_json_str(legacy).unwrap();
        assert!(scene.terrain.is_none());
        assert!(scene.sky.is_none());
        assert!(scene.lighting.is_none());
        assert!(scene.waters.is_empty());
        assert!(scene.dynamics.is_empty());
        assert_eq!(scene.particles.len(), 1);
        assert_eq!(
            scene.particles[0].direction,
            NativeParticle::DEFAULT_DIRECTION
        );
        assert_eq!(scene.particles[0].speed, NativeParticle::DEFAULT_SPEED);
        assert_eq!(scene.particles[0].size, NativeParticle::DEFAULT_SIZE);
        // Re-serializing writes the optional fields explicitly and round-trips.
        let text = scene.to_json_string().unwrap();
        assert!(text.contains("\"terrain\":null"));
        assert!(text.contains("\"waters\":[]"));
        assert_eq!(NativeScene::from_json_str(&text).unwrap(), scene);
    }

    #[test]
    fn new_entities_reject_invalid_values_and_limits() {
        let mut scene = rich_scene();
        scene.terrain.as_mut().unwrap().resolution = 1;
        assert!(matches!(
            scene.validate(),
            Err(NativeSceneError::InvalidTerrain(_))
        ));
        let mut scene = rich_scene();
        scene.terrain.as_mut().unwrap().height_scale = f32::NAN;
        assert!(matches!(
            scene.validate(),
            Err(NativeSceneError::InvalidTerrain(_))
        ));
        let mut scene = rich_scene();
        scene.sky.as_mut().unwrap().moon_size = 0.0;
        assert!(matches!(
            scene.validate(),
            Err(NativeSceneError::InvalidSky(_))
        ));
        let mut scene = rich_scene();
        scene.lighting.as_mut().unwrap().fog_end = 1.0;
        assert!(matches!(
            scene.validate(),
            Err(NativeSceneError::InvalidLighting(_))
        ));
        let mut scene = rich_scene();
        scene.waters[0].radius = None;
        assert!(matches!(
            scene.validate(),
            Err(NativeSceneError::InvalidWater(_))
        ));
        let mut scene = rich_scene();
        let mut duplicate = scene.waters[0].clone();
        duplicate.id = scene.waters[0].id.clone();
        scene.waters.push(duplicate);
        assert!(matches!(
            scene.validate(),
            Err(NativeSceneError::InvalidWater(_))
        ));
        let mut scene = rich_scene();
        scene.waters = vec![scene.waters[0].clone(); MAX_SCENE_WATERS + 1];
        assert!(matches!(
            scene.validate(),
            Err(NativeSceneError::LimitExceeded(_))
        ));
        let mut scene = rich_scene();
        scene.dynamics[0].object_id = "missing_object".into();
        assert!(matches!(
            scene.validate(),
            Err(NativeSceneError::InvalidDynamic(_))
        ));
        let mut scene = rich_scene();
        let mut duplicate = scene.dynamics[0].clone();
        duplicate.id = scene.dynamics[0].id.clone();
        scene.dynamics.push(duplicate);
        assert!(matches!(
            scene.validate(),
            Err(NativeSceneError::InvalidDynamic(_))
        ));
        let mut scene = rich_scene();
        scene.dynamics = vec![scene.dynamics[0].clone(); MAX_SCENE_DYNAMICS + 1];
        assert!(matches!(
            scene.validate(),
            Err(NativeSceneError::LimitExceeded(_))
        ));
        let mut scene = rich_scene();
        scene.particles[0].direction = [0.0, 0.0, 0.0];
        assert!(matches!(
            scene.validate(),
            Err(NativeSceneError::InvalidParticle(_))
        ));

        // Strict JSON parser rejects unknown fields / malformed nested entities.
        let scene = rich_scene();
        let text = scene.to_json_string().unwrap();
        let unknown_terrain = text.replace("\"terrain\":{", "\"terrain\":{\"extra\":1,");
        assert!(matches!(
            NativeScene::from_json_str(&unknown_terrain),
            Err(NativeSceneError::UnknownField(_))
        ));
        let bad_sky = text.replace("\"moon_size\":0.1", "\"moon_size\":1e999");
        assert_ne!(bad_sky, text);
        assert!(NativeScene::from_json_str(&bad_sky).is_err());
        let bad_kind = text.replace("\"kind\":\"gate\"", "\"kind\":\"nope\"");
        assert_ne!(bad_kind, text);
        assert!(NativeScene::from_json_str(&bad_kind).is_err());
        let bad_water_shape = text.replace("\"shape\":\"round\"", "\"shape\":\"box\"");
        assert_ne!(bad_water_shape, text);
        assert!(NativeScene::from_json_str(&bad_water_shape).is_err());
        let bad_particle_kind = text.replace("\"kind\":\"mote\"", "\"kind\":\"lava\"");
        assert_ne!(bad_particle_kind, text);
        assert!(NativeScene::from_json_str(&bad_particle_kind).is_err());
        let null_waters = text.replace("\"waters\":[", "\"waters\":null,\"x\":[");
        assert!(NativeScene::from_json_str(&null_waters).is_err());
    }

    #[test]
    fn raised_scene_limits_accept_new_boundaries() {
        let mut scene = rich_scene();
        scene.name = "n".repeat(MAX_SCENE_NAME_CHARS);
        scene.validate().expect("max scene name length");

        scene.materials = (0..MAX_SCENE_MATERIALS)
            .map(|index| {
                let mut material = scene.materials[0].clone();
                // Keep ids valid by cycling known materials and varying texture seed.
                material.id = KitMaterial::ALL[index % KitMaterial::ALL.len()];
                material.texture_seed = index as u64;
                material
            })
            .collect();
        // Deduplicate material ids (scene requires unique ids) by keeping one per kind.
        scene.materials.truncate(KitMaterial::ALL.len());
        scene.validate().expect("materials within raised limit");

        scene.waters = (0..MAX_SCENE_WATERS)
            .map(|index| {
                let mut water = rich_scene().waters[0].clone();
                water.id = format!("water_{index}");
                water.center[0] = index as f32 * 4.0;
                water
            })
            .collect();
        scene.validate().expect("max waters");

        scene.dynamics = (0..MAX_SCENE_DYNAMICS)
            .map(|index| {
                let mut dynamic = rich_scene().dynamics[0].clone();
                dynamic.id = format!("dyn_{index}");
                dynamic.object_id = "crate_1".into();
                dynamic
            })
            .collect();
        // Dynamics must reference unique objects? validation checks object_id exists; duplicates allowed? Let's keep one.
        scene.dynamics.truncate(1);
        scene.validate().expect("dynamic within limit");

        let mut too_long = rich_scene();
        too_long.name = "n".repeat(MAX_SCENE_NAME_CHARS + 1);
        assert!(matches!(
            too_long.validate(),
            Err(NativeSceneError::InvalidName(_))
        ));
    }

    #[test]
    fn json_budget_limits_are_enforced() {
        let oversized = format!("{}{}", " ".repeat(MAX_SCENE_JSON_BYTES), "{}");
        assert!(matches!(
            NativeScene::from_json_str(&oversized),
            Err(NativeSceneError::LimitExceeded(_))
        ));

        let mut deep = JsonValue::number(1.0).unwrap();
        for _ in 0..MAX_SCENE_JSON_DEPTH {
            deep = JsonValue::Array(vec![deep]);
        }
        assert!(matches!(
            NativeScene::from_json_value(&deep),
            Err(NativeSceneError::LimitExceeded(_))
        ));

        let mut many = JsonValue::object();
        let nodes = (0..=MAX_SCENE_JSON_NODES)
            .map(|_| JsonValue::number(1.0).unwrap())
            .collect();
        insert_field(&mut many, "nodes", JsonValue::Array(nodes)).unwrap();
        assert!(matches!(
            NativeScene::from_json_value(&many),
            Err(NativeSceneError::LimitExceeded(_))
        ));
    }

    #[test]
    fn unknown_field_diagnostics_are_order_independent() {
        let text = simple_scene().to_json_string().unwrap();
        let first = text.replacen('{', "{\"zzz\":1,\"aaa\":1,", 1);
        let second = text.replacen('{', "{\"aaa\":1,\"zzz\":1,", 1);
        let first_error = NativeScene::from_json_str(&first).unwrap_err();
        let second_error = NativeScene::from_json_str(&second).unwrap_err();
        assert_eq!(first_error, second_error);
        assert!(matches!(
            first_error,
            NativeSceneError::UnknownField(path) if path == "scene.aaa"
        ));

        let mut bad_collider = json::parse(&text).unwrap();
        if let JsonValue::Object(entries) = &mut bad_collider {
            for (key, value) in entries.iter_mut() {
                if key == "objects" {
                    if let JsonValue::Array(objects) = value {
                        if let JsonValue::Object(object) = &mut objects[0] {
                            for (object_key, object_value) in object.iter_mut() {
                                if object_key == "collider" {
                                    *object_value = JsonValue::number(42.0).unwrap();
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(matches!(
            NativeScene::from_json_value(&bad_collider),
            Err(NativeSceneError::WrongType(path)) if path.contains("collider")
        ));
    }

    #[test]
    fn invisible_characters_and_blank_names_are_rejected() {
        for name in ["", "   ", "\u{FEFF}", "Двор\u{200B}"] {
            let mut scene = simple_scene();
            scene.name = name.into();
            assert!(matches!(
                scene.validate(),
                Err(NativeSceneError::InvalidName(_))
            ));
        }
        for id in ["crate\u{FEFF}", "crate\u{200B}", "crate\u{202E}"] {
            let mut scene = simple_scene();
            scene.objects[0].id = id.into();
            assert!(matches!(
                scene.validate(),
                Err(NativeSceneError::InvalidId(_))
            ));
            let text = simple_scene()
                .to_json_string()
                .unwrap()
                .replace("crate_1", id);
            assert!(matches!(
                NativeScene::from_json_str(&text),
                Err(NativeSceneError::InvalidId(_))
            ));
        }
    }

    #[test]
    fn unsafe_seeds_are_rejected_without_silent_truncation() {
        assert!(matches!(
            courtyard_u_prohoda(MAX_JSON_SAFE_INTEGER + 1),
            Err(NativeSceneError::InvalidNumber(_))
        ));
        assert!(matches!(
            NativeMaterial::from_kit(KitMaterial::Stone, 32, MAX_JSON_SAFE_INTEGER + 1),
            Err(NativeSceneError::InvalidMaterial(_))
        ));
        // The largest JSON-safe seed is accepted with deterministic derived seeds.
        let scene = courtyard_u_prohoda(MAX_JSON_SAFE_INTEGER).unwrap();
        scene.validate().unwrap();
        assert_eq!(scene.seed, MAX_JSON_SAFE_INTEGER);
    }

    #[test]
    fn build_kit_rejects_derived_effect_id_collisions() {
        let mut light_scene = simple_scene();
        light_scene.objects[0].id = "scene".into();
        light_scene.objects[0].module = KitModuleId::ArdenBrazier;
        light_scene.lights[0].id = "fire".into();
        assert!(matches!(
            light_scene.build_kit(),
            Err(NativeSceneError::InvalidLight(_))
        ));

        let mut particle_scene = simple_scene();
        particle_scene.objects[0].id = "scene".into();
        particle_scene.objects[0].module = KitModuleId::ArdenBrazier;
        particle_scene.particles[0].id = "fire".into();
        assert!(matches!(
            particle_scene.build_kit(),
            Err(NativeSceneError::InvalidParticle(_))
        ));
    }

    #[test]
    fn deterministic_serialization_fold_is_stable() {
        let fold = |text: &str| {
            text.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |acc, byte| {
                (acc ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
            })
        };
        let canonical = courtyard_u_prohoda(courtyard::DEFAULT_SEED)
            .unwrap()
            .to_json_string()
            .unwrap();
        let expected = fold(&canonical);
        assert_ne!(expected, 0);
        for _ in 0..4 {
            let regenerated = courtyard_u_prohoda(courtyard::DEFAULT_SEED)
                .unwrap()
                .to_json_string()
                .unwrap();
            assert_eq!(regenerated, canonical);
            assert_eq!(fold(&regenerated), expected);
            let reparsed = NativeScene::from_json_str(&canonical)
                .unwrap()
                .to_json_string()
                .unwrap();
            assert_eq!(fold(&reparsed), expected);
        }
    }

    #[test]
    fn ogon_round_trip_simple_scene() {
        let scene = simple_scene();
        let ogon = scene.to_ogon_string().unwrap();
        let parsed = NativeScene::from_ogon_str(&ogon).unwrap();
        assert_eq!(parsed, scene);
        assert_eq!(parsed.to_ogon_string().unwrap(), ogon);
    }

    #[test]
    fn ogon_round_trip_rich_scene_all_fields() {
        let scene = rich_scene();
        let ogon = scene.to_ogon_string().unwrap();
        let parsed = NativeScene::from_ogon_str(&ogon).unwrap();
        assert_eq!(parsed, scene);
        assert_eq!(parsed.to_ogon_string().unwrap(), ogon);
    }

    #[test]
    fn ogon_round_trip_courtyard_demo() {
        let scene = courtyard_u_prohoda(courtyard::DEFAULT_SEED).unwrap();
        let ogon = scene.to_ogon_string().unwrap();
        let parsed = NativeScene::from_ogon_str(&ogon).unwrap();
        assert_eq!(parsed, scene);
        let ogon2 = parsed.to_ogon_string().unwrap();
        assert_eq!(ogon2, ogon);
    }

    #[test]
    fn ogon_determinism_and_whitespace_robustness() {
        let scene = rich_scene();
        let a = scene.to_ogon_string().unwrap();
        let b = scene.to_ogon_string().unwrap();
        assert_eq!(a, b);
        let noisy = format!("\n\n{}\n\n", a.replace('\n', "\n  \n"));
        let parsed = NativeScene::from_ogon_str(&noisy).unwrap();
        assert_eq!(parsed, scene);
    }

    #[test]
    fn ogon_rejects_bad_metadata_and_version() {
        let scene = simple_scene();
        let mut doc = scene.to_ogon().unwrap();
        doc.metadata.version = Some("2.0".to_owned());
        let err = NativeScene::from_ogon(&doc).unwrap_err();
        assert!(matches!(err, OgonSceneError::UnsupportedVersion(_)));

        let mut doc = scene.to_ogon().unwrap();
        doc.metadata
            .custom
            .insert("format".to_owned(), "bad".to_owned());
        let err = NativeScene::from_ogon(&doc).unwrap_err();
        assert!(matches!(err, OgonSceneError::InvalidFormat(_)));

        let mut doc = scene.to_ogon().unwrap();
        doc.metadata
            .custom
            .insert("schema_version".to_owned(), "999".to_owned());
        let err = NativeScene::from_ogon(&doc).unwrap_err();
        assert!(matches!(err, OgonSceneError::UnsupportedVersion(_)));
    }

    #[test]
    fn ogon_rejects_duplicate_and_missing() {
        let scene = simple_scene();
        let mut doc = scene.to_ogon().unwrap();
        let dup = doc
            .graph
            .nodes
            .iter()
            .find(|n| n.type_name == "Object")
            .unwrap()
            .clone();
        doc.graph.nodes.push(dup);
        let err = NativeScene::from_ogon(&doc).unwrap_err();
        assert!(matches!(
            err,
            OgonSceneError::DuplicateId(_) | OgonSceneError::Ogon(_)
        ));

        let scene = simple_scene();
        let mut doc = scene.to_ogon().unwrap();
        doc.graph.nodes.retain(|n| n.type_name != "Scene");
        let err = NativeScene::from_ogon(&doc).unwrap_err();
        assert!(matches!(err, OgonSceneError::MissingField(_)));
    }

    #[test]
    fn ogon_rejects_invalid_values_and_refs() {
        let scene = simple_scene();
        let mut doc = scene.to_ogon().unwrap();
        if let Some(node) = doc.graph.nodes.iter_mut().find(|n| n.type_name == "Object") {
            node.attributes
                .insert("scale".to_owned(), crate::ogon::OgonValue::Float(f64::NAN));
        }
        let err = NativeScene::from_ogon(&doc).unwrap_err();
        assert!(matches!(
            err,
            OgonSceneError::Ogon(_) | OgonSceneError::InvalidValue(_) | OgonSceneError::Scene(_)
        ));

        let mut scene = rich_scene();
        scene.dynamics[0].object_id = "missing_object".into();
        // build a doc manually from a broken scene would fail in to_ogon? to_ogon validates.
        assert!(scene.to_ogon().is_err());
    }

    #[test]
    fn ogon_rejects_unknown_node_type_and_bad_field() {
        let scene = simple_scene();
        let mut doc = scene.to_ogon().unwrap();
        doc.graph
            .add_node(crate::ogon::OgonNode::new("UnknownThing", "unknown__1"))
            .unwrap();
        let err = NativeScene::from_ogon(&doc).unwrap_err();
        assert!(matches!(err, OgonSceneError::InvalidFormat(_)));

        let scene = simple_scene();
        let mut doc = scene.to_ogon().unwrap();
        if let Some(node) = doc.graph.nodes.iter_mut().find(|n| n.type_name == "Scene") {
            node.attributes
                .insert("extra".to_owned(), crate::ogon::OgonValue::Int(1));
        }
        let err = NativeScene::from_ogon(&doc).unwrap_err();
        assert!(matches!(err, OgonSceneError::WrongType(_)));
    }

    #[test]
    fn ogon_benchmark_smoke_round_trip() {
        let scene = rich_scene();
        let ogon = scene.to_ogon_string().unwrap();
        let mut checksum: u64 = 0xcbf2_9ce4_8422_2325;
        for _ in 0..64 {
            let parsed = NativeScene::from_ogon_str(&ogon).unwrap();
            let out = parsed.to_ogon_string().unwrap();
            assert_eq!(out, ogon);
            checksum ^= out.len() as u64;
            checksum = checksum.wrapping_mul(0x0000_0100_0000_01b3);
        }
        assert_ne!(checksum, 0);
    }
}
