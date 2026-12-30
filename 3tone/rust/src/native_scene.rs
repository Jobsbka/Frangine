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

use std::collections::BTreeSet;
use std::fmt;

use crate::environment_kit::{
    EnvironmentKit, KitCollider, KitError, KitLight, KitMaterial, KitModuleId, KitParams,
    KitParticleEmitter, KitParticleKind, KitPlacement, KitTextureKind, SceneLayer, MAX_ID_CHARS,
    MAX_KIT_LIGHTS, MAX_KIT_OBJECTS, MAX_KIT_PARTICLES, MAX_TEXTURE_SIZE, MIN_TEXTURE_SIZE,
};
use crate::ga::Motor;
use crate::json::{self, Value as JsonValue};

/// Required top-level format tag.
pub const SCENE_FORMAT: &str = "3tone.native_scene";
/// Supported native scene schema version.
pub const SCENE_VERSION: u64 = 1;
/// Maximum name length in Unicode scalar values.
pub const MAX_SCENE_NAME_CHARS: usize = 128;
/// Maximum material declarations in one scene.
pub const MAX_SCENE_MATERIALS: usize = 128;
/// Maximum explicit lights in one scene.
pub const MAX_SCENE_LIGHTS: usize = MAX_KIT_LIGHTS;
/// Maximum explicit particle emitters in one scene.
pub const MAX_SCENE_PARTICLES: usize = MAX_KIT_PARTICLES;
/// Largest integer that round-trips exactly through the engine JSON number (`f64`).
pub const MAX_JSON_SAFE_INTEGER: u64 = (1_u64 << 53) - 1;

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
            texture_seed: texture_seed & MAX_JSON_SAFE_INTEGER,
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
    pub id: String,
    pub position: [f32; 3],
    pub color: [f32; 3],
    pub range: f32,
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
    pub id: String,
    pub kind: KitParticleKind,
    pub position: [f32; 3],
    pub color: [f32; 3],
    pub radius: f32,
    pub intensity: f32,
}

impl NativeParticle {
    fn validate(&self) -> Result<(), NativeSceneError> {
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
        Ok(())
    }
}

/// Complete native scene/location document.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeScene {
    pub name: String,
    pub seed: u64,
    pub materials: Vec<NativeMaterial>,
    pub objects: Vec<NativeObject>,
    pub lights: Vec<NativeLight>,
    pub particles: Vec<NativeParticle>,
}

// ---------------------------------------------------------------------------
// Validation helpers
// ---------------------------------------------------------------------------

fn validate_id(path: &str, id: &str) -> Result<(), NativeSceneError> {
    if id.is_empty() || id.chars().count() > MAX_ID_CHARS {
        return Err(NativeSceneError::InvalidId(format!(
            "{path}: '{id}' пустой или длиннее {MAX_ID_CHARS} символов"
        )));
    }
    if id.chars().any(|ch| ch.is_control() || ch.is_whitespace()) {
        return Err(NativeSceneError::InvalidId(format!(
            "{path}: '{id}' содержит пробел или управляющий символ"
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
    for (key, _) in entries {
        if !required.contains(&key.as_str()) && !optional.contains(&key.as_str()) {
            return Err(NativeSceneError::UnknownField(format!("{path}.{key}")));
        }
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
    pub fn validate(&self) -> Result<(), NativeSceneError> {
        if self.name.is_empty() || self.name.chars().count() > MAX_SCENE_NAME_CHARS {
            return Err(NativeSceneError::InvalidName(format!(
                "имя сцены пустое или длиннее {MAX_SCENE_NAME_CHARS} символов"
            )));
        }
        if self.name.chars().any(char::is_control) {
            return Err(NativeSceneError::InvalidName(
                "имя сцены содержит управляющий символ".into(),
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
        for light in &self.lights {
            if kit.lights.len() >= MAX_KIT_LIGHTS {
                return Err(NativeSceneError::LimitExceeded(format!(
                    "точек света больше лимита {MAX_KIT_LIGHTS}"
                )));
            }
            kit.lights.push(KitLight {
                id: format!("scene:{}", light.id),
                position: light.position,
                color: light.color,
                range: light.range,
                intensity: light.intensity,
            });
        }
        for particle in &self.particles {
            if kit.particles.len() >= MAX_KIT_PARTICLES {
                return Err(NativeSceneError::LimitExceeded(format!(
                    "эмиттеров частиц больше лимита {MAX_KIT_PARTICLES}"
                )));
            }
            kit.particles.push(KitParticleEmitter {
                id: format!("scene:{}", particle.id),
                kind: particle.kind,
                position: particle.position,
                color: particle.color,
                radius: particle.radius,
                intensity: particle.intensity,
            });
        }
        kit.stats.lights = kit.lights.len();
        kit.stats.particles = kit.particles.len();
        Ok(kit)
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
            particles.push(record);
        }
        insert_field(&mut root, "particles", JsonValue::Array(particles))?;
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
        let value = json::parse(text).map_err(|error| NativeSceneError::Json(error.to_string()))?;
        Self::from_json_value(&value)
    }

    /// Parse a `json::Value` document into a validated native scene.
    pub fn from_json_value(root: &JsonValue) -> Result<Self, NativeSceneError> {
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
            &[],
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

        let scene = Self {
            name,
            seed,
            materials,
            objects,
            lights,
            particles,
        };
        scene.validate()?;
        Ok(scene)
    }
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
        &[],
    )?;
    let kind_text = json_string(require(value, "kind", path)?, &format!("{path}.kind"))?;
    let kind = KitParticleKind::parse(kind_text)
        .map_err(|error| NativeSceneError::InvalidParticle(error.to_string()))?;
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
    };
    particle.validate()?;
    Ok(particle)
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
    /// Resonance bell position.
    pub const BELL_POS: [f32; 3] = [-6.4, 0.0, -1.9];
    /// Rune stone positions.
    pub const RUNE_POS: [[f32; 3]; 3] = [[-5.8, 0.0, -5.8], [5.8, 0.0, -5.8], [0.0, 0.0, 5.9]];
    /// Brazier positions.
    pub const BRAZIERS: [[f32; 3]; 2] = [[-3.3, 0.0, -1.2], [3.3, 0.0, -1.2]];
    /// Wall torch positions on the portal columns.
    pub const TORCHES: [[f32; 3]; 2] = [[-3.8, 2.0, -7.75], [3.8, 2.0, -7.75]];
    /// Lior crystal cluster center.
    pub const CRYSTAL_CENTER: [f32; 3] = [-6.4, 0.0, -4.6];
    /// Boost zone / balcony anchor.
    pub const BOOST_ZONE: [f32; 3] = [6.2, 0.0, 1.7];
    /// Balcony platform position.
    pub const BALCONY_POS: [f32; 3] = [7.3, 0.0, 1.7];
    /// Market stall placement.
    pub const MARKET_POS: [f32; 3] = [-4.2, 0.0, 3.1];
    /// Forge/armory placement.
    pub const FORGE_POS: [f32; 3] = [5.4, 0.0, 4.4];
    /// Lior corner anchor (gallery / cat house / shop).
    pub const LIOR_CORNER: [f32; 3] = [-6.2, 0.0, 0.4];
    /// Seed used by the canonical generated scene.
    pub const DEFAULT_SEED: u64 = 20_261_230;
}

/// Deterministic scene generator for DEMO-004 «Двор у Прохода».
///
/// The scene combines an Arden courtyard (paving, battlements, towers, gate/lever,
/// portal, mirror pool, runes, market stall, forge/armory, banners, braziers/torches,
/// cat statue, well, fountain, cart, crates, training dummy), a Lior corner
/// (crystals, root arch/tree, tiered cat house, gallery, cat steps, hanging lanterns,
/// potion shop, cat flap, bell, banners) and nature/ruins accents (trees, bushes,
/// flowers, grass, mushrooms, ivy/vines, rocks, ruin arch/wall/column/stairs).
#[allow(clippy::too_many_lines)]
pub fn courtyard_u_prohoda(seed: u64) -> Result<NativeScene, NativeSceneError> {
    use courtyard as c;

    let seed = seed & MAX_JSON_SAFE_INTEGER;
    let mut objects: Vec<NativeObject> = Vec::new();
    let mut next_index = 0_u32;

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

    // ----- Ground: paving grid + moss/grass patches -------------------------
    let tile = 4.2_f32;
    for gx in 0..4 {
        for gz in 0..4 {
            let x = -6.3 + gx as f32 * tile;
            let z = -6.3 + gz as f32 * tile;
            add(
                &format!("paving_{gx}_{gz}"),
                KitModuleId::ArdenPaving,
                [x, 0.0, z],
                0.0,
                SceneLayer::Ground,
                KitParams {
                    scale: tile / 4.0,
                    moss: 0.45,
                    variant: ((gx + gz) % 3) as u8,
                    ..KitParams::default()
                },
                None,
            )?;
        }
    }
    add(
        "moss_center_west",
        KitModuleId::MossPatch,
        [-6.8, 0.02, 4.6],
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
        [6.8, 0.02, -5.0],
        1.1,
        SceneLayer::Ground,
        KitParams {
            moss: 0.9,
            ..KitParams::default()
        },
        None,
    )?;

    // ----- Perimeter walls, towers and battlements --------------------------
    // North wall segments flanking the portal.
    for (index, x) in [-6.55_f32, -3.85, 3.85, 6.55].into_iter().enumerate() {
        add(
            &format!("north_wall_{index}"),
            KitModuleId::ArdenWall,
            [x, 0.0, -8.32],
            0.0,
            SceneLayer::Structures,
            KitParams {
                scale: 0.82,
                moss: 0.75,
                variant: (index % 2) as u8,
                ..KitParams::default()
            },
            box_collider([0.0, 1.25, 0.0], [1.72, 1.25, 0.3]),
        )?;
    }
    // South wall (three battlements) with small gaps at corners.
    for (index, x) in [-5.4_f32, 0.0, 5.4].into_iter().enumerate() {
        add(
            &format!("south_wall_{index}"),
            KitModuleId::ArdenWall,
            [x, 0.0, 8.32],
            std::f32::consts::PI,
            SceneLayer::Structures,
            KitParams {
                scale: 1.0,
                moss: 0.65,
                variant: (index % 2) as u8,
                ..KitParams::default()
            },
            box_collider([0.0, 1.3, 0.0], [2.0, 1.3, 0.32]),
        )?;
    }
    // West wall (rotated) and east wall segments around the gate.
    for (index, z) in [-6.0_f32, -2.0, 2.0, 6.0].into_iter().enumerate() {
        add(
            &format!("west_wall_{index}"),
            KitModuleId::ArdenWall,
            [-8.32, 0.0, z],
            std::f32::consts::FRAC_PI_2,
            SceneLayer::Structures,
            KitParams {
                scale: 0.95,
                moss: 0.8,
                variant: (index % 2) as u8,
                ..KitParams::default()
            },
            box_collider([0.0, 1.25, 0.0], [1.9, 1.25, 0.3]),
        )?;
    }
    for (index, z) in [-6.3_f32, 1.9, 6.1].into_iter().enumerate() {
        add(
            &format!("east_wall_{index}"),
            KitModuleId::ArdenWall,
            [8.32, 0.0, z],
            std::f32::consts::FRAC_PI_2,
            SceneLayer::Structures,
            KitParams {
                scale: if index == 1 { 1.05 } else { 0.95 },
                moss: 0.6,
                variant: (index % 2) as u8,
                ..KitParams::default()
            },
            box_collider([0.0, 1.25, 0.0], [1.9, 1.25, 0.3]),
        )?;
    }
    // Corner towers with conical slate roofs and weathervanes.
    let corner_towers = [
        (-7.75_f32, -7.75_f32),
        (7.75, -7.75),
        (-7.75, 7.75),
        (7.75, 7.75),
    ];
    for (index, (x, z)) in corner_towers.into_iter().enumerate() {
        add(
            &format!("corner_tower_{index}"),
            KitModuleId::ArdenTower,
            [x, 0.0, z],
            (index as f32) * 0.7,
            SceneLayer::Structures,
            KitParams {
                scale: 1.05,
                moss: 0.55,
                ..KitParams::default()
            },
            sphere_collider([0.0, 1.1, 0.0], 1.15),
        )?;
    }
    // Background houses outside the walls for depth / Arden silhouette.
    add(
        "tavern_backdrop",
        KitModuleId::ArdenHouse,
        [-3.4, 0.0, 11.4],
        std::f32::consts::PI,
        SceneLayer::Structures,
        KitParams {
            scale: 1.15,
            variant: 2,
            moss: 0.5,
            ..KitParams::default()
        },
        box_collider([0.0, 1.8, 0.0], [2.4, 1.8, 1.8]),
    )?;
    add(
        "house_west_backdrop",
        KitModuleId::ArdenHouse,
        [-11.2, 0.0, -2.6],
        std::f32::consts::FRAC_PI_2,
        SceneLayer::Structures,
        KitParams {
            scale: 1.0,
            variant: 0,
            moss: 0.4,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "house_east_backdrop",
        KitModuleId::ArdenHouse,
        [11.4, 0.0, 3.0],
        -std::f32::consts::FRAC_PI_2,
        SceneLayer::Structures,
        KitParams {
            scale: 1.0,
            variant: 1,
            moss: 0.45,
            ..KitParams::default()
        },
        None,
    )?;

    // ----- Ancient portal and courtyard centre ------------------------------
    add(
        "ancient_portal",
        KitModuleId::RuinPortal,
        c::PORTAL_POS,
        0.0,
        SceneLayer::Interactive,
        KitParams {
            scale: 1.0,
            moss: 0.65,
            glow: 1.15,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "mirror_pool",
        KitModuleId::ArdenPool,
        c::POOL_CENTER,
        0.0,
        SceneLayer::Interactive,
        KitParams {
            scale: 1.0,
            moss: 0.35,
            glow: 1.1,
            ..KitParams::default()
        },
        sphere_collider([0.0, 0.15, 0.0], 1.6),
    )?;
    add(
        "pool_bridge_north",
        KitModuleId::ArdenBridge,
        [0.0, 0.0, -6.15],
        0.0,
        SceneLayer::Structures,
        KitParams {
            scale: 0.72,
            moss: 0.6,
            ..KitParams::default()
        },
        box_collider([0.0, 0.45, 0.0], [1.8, 0.45, 0.55]),
    )?;
    add(
        "portal_steps_left",
        KitModuleId::ArdenStairs,
        [-3.6, 0.0, -6.75],
        0.0,
        SceneLayer::Structures,
        KitParams {
            scale: 0.7,
            moss: 0.5,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "portal_steps_right",
        KitModuleId::ArdenStairs,
        [3.6, 0.0, -6.75],
        0.0,
        SceneLayer::Structures,
        KitParams {
            scale: 0.7,
            moss: 0.5,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "gatestone_arch_north",
        KitModuleId::ArdenArch,
        [-6.9, 0.0, -7.75],
        0.0,
        SceneLayer::Structures,
        KitParams {
            scale: 0.8,
            moss: 0.7,
            ..KitParams::default()
        },
        None,
    )?;

    // Rune stones.
    for (index, pos) in c::RUNE_POS.into_iter().enumerate() {
        add(
            &format!("rune_stone_{index}"),
            KitModuleId::ArdenRuneStone,
            pos,
            index as f32 * 0.5,
            SceneLayer::Interactive,
            KitParams {
                glow: 1.0,
                moss: 0.4,
                ..KitParams::default()
            },
            box_collider([0.0, 0.9, 0.0], [0.32, 0.9, 0.32]),
        )?;
    }
    // Gate + lever + balcony on the east wall.
    add(
        "heavy_gate",
        KitModuleId::ArdenGate,
        c::GATE_POS,
        std::f32::consts::FRAC_PI_2,
        SceneLayer::Interactive,
        KitParams {
            scale: 0.9,
            moss: 0.5,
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
        KitModuleId::ArdenBalcony,
        c::BALCONY_POS,
        -std::f32::consts::FRAC_PI_2,
        SceneLayer::Interactive,
        KitParams {
            scale: 0.95,
            moss: 0.4,
            ..KitParams::default()
        },
        box_collider([0.0, 1.1, 0.0], [1.2, 1.1, 1.25]),
    )?;
    // Cat flap flush with the west wall.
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
    // Resonance bell in the Lior corner.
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

    // ----- Braziers / torches / lamps ---------------------------------------
    for (index, pos) in c::BRAZIERS.into_iter().enumerate() {
        add(
            &format!("brazier_{index}"),
            KitModuleId::ArdenBrazier,
            pos,
            0.25 * index as f32,
            SceneLayer::Props,
            KitParams {
                scale: 1.0,
                glow: 1.15,
                ..KitParams::default()
            },
            box_collider([0.0, 0.5, 0.0], [0.4, 0.5, 0.4]),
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
                scale: 1.05,
                glow: 1.15,
                ..KitParams::default()
            },
            None,
        )?;
    }
    for (index, (x, z, yaw)) in [
        (-7.2_f32, 5.2_f32, 0.6_f32),
        (7.1, 5.4, -0.6),
        (7.1, -5.4, -2.3),
        (-2.2, 6.2, 0.2),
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
                scale: 1.0,
                glow: 1.05,
                ..KitParams::default()
            },
            box_collider([0.0, 1.2, 0.0], [0.14, 1.2, 0.14]),
        )?;
    }

    // ----- Market corner, forge/armory, props -------------------------------
    add(
        "market_stall",
        KitModuleId::ArdenMarketStall,
        c::MARKET_POS,
        0.38,
        SceneLayer::Props,
        KitParams {
            scale: 1.0,
            variant: 0,
            moss: 0.3,
            glow: 1.0,
            ..KitParams::default()
        },
        box_collider([0.0, 1.2, 0.0], [1.7, 1.2, 1.15]),
    )?;
    add(
        "market_signpost",
        KitModuleId::ArdenSignpost,
        [-4.9, 0.0, 5.1],
        0.7,
        SceneLayer::Props,
        KitParams {
            scale: 0.95,
            moss: 0.3,
            ..KitParams::default()
        },
        box_collider([0.0, 1.3, 0.0], [0.2, 1.3, 0.2]),
    )?;
    add(
        "forge_armory",
        KitModuleId::ArdenForge,
        c::FORGE_POS,
        std::f32::consts::PI,
        SceneLayer::Props,
        KitParams {
            scale: 1.05,
            moss: 0.35,
            glow: 1.2,
            ..KitParams::default()
        },
        box_collider([0.0, 1.2, 0.0], [1.35, 1.2, 0.8]),
    )?;
    add(
        "weapon_rack",
        KitModuleId::ArdenWeaponRack,
        [6.7, 0.0, 2.6],
        -2.2,
        SceneLayer::Props,
        KitParams {
            scale: 0.95,
            moss: 0.2,
            ..KitParams::default()
        },
        box_collider([0.0, 0.8, 0.0], [0.9, 0.8, 0.25]),
    )?;
    add(
        "training_dummy",
        KitModuleId::ArdenTrainingDummy,
        [3.0, 0.0, 5.2],
        0.6,
        SceneLayer::Props,
        KitParams {
            scale: 1.0,
            variant: 0,
            moss: 0.2,
            ..KitParams::default()
        },
        sphere_collider([0.0, 0.9, 0.0], 0.35),
    )?;
    add(
        "courtyard_cart",
        KitModuleId::ArdenCart,
        [-3.1, 0.0, 6.5],
        0.45,
        SceneLayer::Props,
        KitParams {
            scale: 0.9,
            moss: 0.4,
            ..KitParams::default()
        },
        box_collider([0.0, 0.55, 0.0], [1.1, 0.55, 0.65]),
    )?;
    add(
        "crate_stack",
        KitModuleId::ArdenCrate,
        [5.3, 0.0, 5.9],
        0.3,
        SceneLayer::Props,
        KitParams {
            scale: 1.0,
            moss: 0.35,
            ..KitParams::default()
        },
        box_collider([0.0, 0.5, 0.0], [0.7, 0.5, 0.6]),
    )?;
    add(
        "barrel_stack",
        KitModuleId::ArdenBarrel,
        [4.3, 0.0, 6.4],
        0.8,
        SceneLayer::Props,
        KitParams {
            scale: 1.0,
            moss: 0.2,
            ..KitParams::default()
        },
        box_collider([0.0, 0.45, 0.0], [0.65, 0.45, 0.6]),
    )?;
    add(
        "cat_statue",
        KitModuleId::ArdenCatStatue,
        [2.5, 0.0, 4.4],
        -0.85,
        SceneLayer::Decor,
        KitParams {
            scale: 0.95,
            moss: 0.35,
            ..KitParams::default()
        },
        box_collider([0.0, 0.5, 0.0], [0.5, 0.5, 0.5]),
    )?;
    add(
        "arden_well",
        KitModuleId::ArdenWell,
        [-5.5, 0.0, 6.1],
        0.5,
        SceneLayer::Props,
        KitParams {
            scale: 0.95,
            moss: 0.6,
            ..KitParams::default()
        },
        sphere_collider([0.0, 0.6, 0.0], 0.75),
    )?;
    add(
        "arden_fountain",
        KitModuleId::ArdenFountain,
        [6.2, 0.0, -6.4],
        0.9,
        SceneLayer::Props,
        KitParams {
            scale: 0.82,
            moss: 0.4,
            glow: 1.0,
            ..KitParams::default()
        },
        sphere_collider([0.0, 0.6, 0.0], 1.15),
    )?;
    // Arden banners on the north wall and near the gate.
    add(
        "banner_arden_north_west",
        KitModuleId::ArdenBanner,
        [-6.6, 0.0, -8.0],
        0.0,
        SceneLayer::Decor,
        KitParams {
            scale: 1.0,
            moss: 0.2,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "banner_arden_north_east",
        KitModuleId::ArdenBanner,
        [6.6, 0.0, -8.0],
        0.0,
        SceneLayer::Decor,
        KitParams {
            scale: 1.0,
            moss: 0.2,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "banner_arden_south",
        KitModuleId::ArdenBanner,
        [1.6, 0.0, 8.0],
        std::f32::consts::PI,
        SceneLayer::Decor,
        KitParams {
            scale: 1.0,
            moss: 0.2,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "banner_arden_east",
        KitModuleId::ArdenBanner,
        [7.95, 0.0, -0.4],
        -std::f32::consts::FRAC_PI_2,
        SceneLayer::Decor,
        KitParams {
            scale: 0.95,
            moss: 0.2,
            ..KitParams::default()
        },
        None,
    )?;

    // ----- Lior corner -------------------------------------------------------
    add(
        "lior_crystal_cluster",
        KitModuleId::LiorCrystalCluster,
        c::CRYSTAL_CENTER,
        0.3,
        SceneLayer::Nature,
        KitParams {
            scale: 1.15,
            variant: 1,
            glow: 1.2,
            ..KitParams::default()
        },
        sphere_collider([0.0, 0.7, 0.0], 0.75),
    )?;
    add(
        "lior_root_arch",
        KitModuleId::LiorRootArch,
        [-4.4, 0.0, -3.1],
        0.75,
        SceneLayer::Structures,
        KitParams {
            scale: 0.95,
            moss: 0.7,
            glow: 1.0,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "lior_root_tree",
        KitModuleId::LiorRootTree,
        [-7.0, 0.0, 1.8],
        0.0,
        SceneLayer::Nature,
        KitParams {
            scale: 0.85,
            variant: 1,
            moss: 0.7,
            glow: 1.1,
            ..KitParams::default()
        },
        box_collider([0.0, 1.5, 0.0], [0.35, 1.5, 0.35]),
    )?;
    add(
        "lior_cat_house",
        KitModuleId::LiorCatHouse,
        [-6.9, 0.0, 4.2],
        0.95,
        SceneLayer::Structures,
        KitParams {
            scale: 0.62,
            moss: 0.6,
            glow: 1.0,
            ..KitParams::default()
        },
        box_collider([0.0, 2.1, 0.0], [1.1, 2.1, 0.9]),
    )?;
    add(
        "lior_gallery",
        KitModuleId::LiorGallery,
        [-5.5, 0.0, 0.6],
        0.65,
        SceneLayer::Structures,
        KitParams {
            scale: 0.8,
            moss: 0.6,
            glow: 1.0,
            ..KitParams::default()
        },
        box_collider([0.0, 1.2, 0.0], [1.25, 1.2, 0.65]),
    )?;
    add(
        "lior_cat_steps",
        KitModuleId::LiorCatSteps,
        [-4.25, 0.0, -0.7],
        0.85,
        SceneLayer::Structures,
        KitParams {
            scale: 0.8,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "lior_hanging_lantern",
        KitModuleId::LiorHangingLantern,
        [-4.0, 0.0, -1.9],
        0.2,
        SceneLayer::Decor,
        KitParams {
            scale: 1.0,
            glow: 1.1,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "lior_potion_shop",
        KitModuleId::LiorPotionShop,
        [-5.7, 0.0, 3.3],
        -0.35,
        SceneLayer::Props,
        KitParams {
            scale: 0.78,
            moss: 0.5,
            glow: 1.1,
            ..KitParams::default()
        },
        box_collider([0.0, 1.1, 0.0], [1.3, 1.1, 0.8]),
    )?;
    add(
        "banner_lior_west",
        KitModuleId::LiorBanner,
        [-8.0, 0.0, 2.9],
        std::f32::consts::FRAC_PI_2,
        SceneLayer::Decor,
        KitParams {
            scale: 0.95,
            moss: 0.2,
            glow: 1.0,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "banner_lior_south",
        KitModuleId::LiorBanner,
        [-1.4, 0.0, 8.0],
        std::f32::consts::PI,
        SceneLayer::Decor,
        KitParams {
            scale: 0.95,
            moss: 0.2,
            glow: 1.0,
            ..KitParams::default()
        },
        None,
    )?;

    // ----- Nature ------------------------------------------------------------
    add(
        "tree_pink_sw",
        KitModuleId::TreePink,
        [6.6, 0.0, 6.9],
        0.4,
        SceneLayer::Nature,
        KitParams {
            scale: 1.0,
            variant: 0,
            moss: 0.6,
            ..KitParams::default()
        },
        box_collider([0.0, 1.4, 0.0], [0.32, 1.4, 0.32]),
    )?;
    add(
        "tree_gold_nw",
        KitModuleId::TreeGold,
        [-7.5, 0.0, -6.8],
        1.2,
        SceneLayer::Nature,
        KitParams {
            scale: 0.95,
            variant: 1,
            moss: 0.6,
            ..KitParams::default()
        },
        box_collider([0.0, 1.4, 0.0], [0.32, 1.4, 0.32]),
    )?;
    add(
        "tree_spruce_east",
        KitModuleId::TreeSpruce,
        [10.0, 0.0, 6.6],
        0.0,
        SceneLayer::Nature,
        KitParams {
            scale: 1.15,
            variant: 0,
            moss: 0.5,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "tree_birch_west",
        KitModuleId::TreeBirch,
        [-10.2, 0.0, 4.0],
        0.5,
        SceneLayer::Nature,
        KitParams {
            scale: 1.0,
            variant: 1,
            moss: 0.5,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "tree_pink_south",
        KitModuleId::TreePink,
        [0.8, 0.0, 10.6],
        1.7,
        SceneLayer::Nature,
        KitParams {
            scale: 1.05,
            variant: 2,
            moss: 0.6,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "tree_gold_south_east",
        KitModuleId::TreeGold,
        [8.8, 0.0, 8.8],
        2.4,
        SceneLayer::Nature,
        KitParams {
            scale: 0.95,
            variant: 2,
            moss: 0.5,
            ..KitParams::default()
        },
        None,
    )?;
    let bushes = [
        (-6.0_f32, 6.9_f32),
        (5.3, 7.3),
        (6.9, -3.4),
        (-6.7, -5.4),
        (2.2, -7.3),
        (-1.9, -7.2),
    ];
    for (index, (x, z)) in bushes.into_iter().enumerate() {
        add(
            &format!("bush_{index}"),
            KitModuleId::Bush,
            [x, 0.0, z],
            index as f32 * 0.8,
            SceneLayer::Nature,
            KitParams {
                scale: 0.8 + (index % 3) as f32 * 0.1,
                variant: (index % 3) as u8,
                moss: 0.7,
                ..KitParams::default()
            },
            None,
        )?;
    }
    let flower_spots = [
        [-7.3_f32, 0.0, 3.1_f32],
        [-3.6, 0.0, 7.4],
        [3.9, 0.0, 7.4],
        [7.5, 0.0, -4.3],
        [-2.2, 0.0, -7.2],
        [2.0, 0.0, -7.3],
    ];
    for (index, pos) in flower_spots.into_iter().enumerate() {
        add(
            &format!("flowers_{index}"),
            KitModuleId::Flowers,
            pos,
            index as f32 * 0.7,
            SceneLayer::Nature,
            KitParams {
                scale: 0.85 + (index % 2) as f32 * 0.15,
                glow: 0.8,
                ..KitParams::default()
            },
            None,
        )?;
    }
    let grass_spots = [
        [-7.6_f32, 0.0, 1.2_f32],
        [3.4, 0.0, 7.8],
        [-5.9, 0.0, 7.2],
        [7.7, 0.0, -6.9],
        [-7.7, 0.0, -5.3],
        [1.8, 0.0, 7.8],
    ];
    for (index, pos) in grass_spots.into_iter().enumerate() {
        add(
            &format!("grass_{index}"),
            KitModuleId::GrassTuft,
            pos,
            index as f32 * 0.9,
            SceneLayer::Nature,
            KitParams {
                scale: 1.0,
                variant: (index % 3) as u8,
                ..KitParams::default()
            },
            None,
        )?;
    }
    let mushroom_spots = [
        [-7.3_f32, 0.0, -4.2_f32],
        [-5.6, 0.0, -6.5],
        [7.1, 0.0, 7.0],
    ];
    for (index, pos) in mushroom_spots.into_iter().enumerate() {
        add(
            &format!("mushrooms_{index}"),
            KitModuleId::Mushrooms,
            pos,
            index as f32,
            SceneLayer::Nature,
            KitParams {
                scale: 0.85,
                glow: 1.0,
                ..KitParams::default()
            },
            None,
        )?;
    }
    let fern_spots = [
        [-7.2_f32, 0.0, -2.9_f32],
        [6.9, 0.0, -7.1],
        [-6.8, 0.0, 5.3],
    ];
    for (index, pos) in fern_spots.into_iter().enumerate() {
        add(
            &format!("fern_{index}"),
            KitModuleId::Fern,
            pos,
            index as f32 * 1.1,
            SceneLayer::Nature,
            KitParams {
                scale: 0.9,
                ..KitParams::default()
            },
            None,
        )?;
    }
    add(
        "ivy_west_wall",
        KitModuleId::Ivy,
        [-8.0, 0.2, -0.8],
        std::f32::consts::FRAC_PI_2,
        SceneLayer::Nature,
        KitParams {
            scale: 0.9,
            moss: 0.8,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "ivy_south_wall",
        KitModuleId::Ivy,
        [-2.2, 0.2, 8.05],
        std::f32::consts::PI,
        SceneLayer::Nature,
        KitParams {
            scale: 0.85,
            moss: 0.8,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "vines_arch",
        KitModuleId::Vines,
        [-6.9, 0.0, -7.5],
        0.0,
        SceneLayer::Nature,
        KitParams {
            scale: 0.8,
            moss: 0.6,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "rock_small_a",
        KitModuleId::RockSmall,
        [7.3, 0.0, 4.3],
        0.5,
        SceneLayer::Nature,
        KitParams {
            scale: 0.8,
            moss: 0.6,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "rock_large_a",
        KitModuleId::RockLarge,
        [-7.4, 0.0, -7.2],
        1.1,
        SceneLayer::Nature,
        KitParams {
            scale: 0.7,
            moss: 0.7,
            ..KitParams::default()
        },
        None,
    )?;
    add(
        "rock_small_b",
        KitModuleId::RockSmall,
        [-6.2, 0.0, 7.4],
        2.1,
        SceneLayer::Nature,
        KitParams {
            scale: 0.65,
            moss: 0.6,
            ..KitParams::default()
        },
        None,
    )?;

    // ----- Ruins -------------------------------------------------------------
    add(
        "ruin_arch_se",
        KitModuleId::RuinArch,
        [6.6, 0.0, 7.4],
        -2.3,
        SceneLayer::Nature,
        KitParams {
            scale: 0.95,
            moss: 0.8,
            ..KitParams::default()
        },
        box_collider([0.0, 0.9, 0.0], [1.4, 0.9, 0.35]),
    )?;
    add(
        "ruin_wall_south",
        KitModuleId::RuinWall,
        [-2.8, 0.0, 7.9],
        -0.2,
        SceneLayer::Nature,
        KitParams {
            scale: 1.0,
            moss: 0.85,
            ..KitParams::default()
        },
        box_collider([0.0, 0.7, 0.0], [2.1, 0.7, 0.35]),
    )?;
    add(
        "ruin_column_ne",
        KitModuleId::RuinColumn,
        [6.9, 0.0, -7.3],
        -0.5,
        SceneLayer::Nature,
        KitParams {
            scale: 1.0,
            moss: 0.8,
            ..KitParams::default()
        },
        sphere_collider([0.0, 0.9, 0.0], 0.4),
    )?;
    add(
        "ruin_stairs_sw",
        KitModuleId::RuinStairs,
        [-5.9, 0.0, 7.1],
        0.3,
        SceneLayer::Nature,
        KitParams {
            scale: 0.85,
            moss: 0.8,
            ..KitParams::default()
        },
        box_collider([0.0, 0.5, 0.0], [1.0, 0.5, 1.0]),
    )?;
    add(
        "ruin_bridge_east",
        KitModuleId::RuinBridge,
        [9.5, 0.0, -5.8],
        std::f32::consts::FRAC_PI_2,
        SceneLayer::Nature,
        KitParams {
            scale: 0.85,
            moss: 0.75,
            ..KitParams::default()
        },
        None,
    )?;

    // Material declarations for every artbook material (deterministic seeds).
    let mut materials = Vec::with_capacity(KitMaterial::ALL.len());
    for material in KitMaterial::ALL {
        let material_seed = (seed
            ^ (material.id().bytes().fold(0_u64, |acc, byte| {
                acc.wrapping_mul(131).wrapping_add(u64::from(byte))
            })))
            & MAX_JSON_SAFE_INTEGER;
        materials.push(NativeMaterial::from_kit(material, 64, material_seed)?);
    }

    let scene = NativeScene {
        name: "Двор у Прохода".to_string(),
        seed,
        materials,
        objects,
        lights: Vec::new(),
        particles: Vec::new(),
    };
    scene.validate()?;
    Ok(scene)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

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
            }],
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

        // Round-trip through JSON text.
        let text = scene.to_json_string().unwrap();
        let parsed = NativeScene::from_json_str(&text).unwrap();
        assert_eq!(parsed, scene);
        let pretty = scene.to_json_pretty().unwrap();
        assert_eq!(NativeScene::from_json_str(&pretty).unwrap(), scene);
        assert!(pretty.contains("Двор у Прохода"));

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
        assert!(ids.contains("ruin_arch_se"));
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
        assert!(scene.object("ancient_portal").unwrap().module == KitModuleId::RuinPortal);

        // Build the runtime kit (meshes/materials/anchors/lights/particles).
        let kit = scene.build_kit().unwrap();
        assert_eq!(kit.objects.len(), scene.objects.len());
        assert!(kit.lights.len() >= 15, "lights: {}", kit.lights.len());
        assert!(kit.lights.len() <= MAX_KIT_LIGHTS);
        assert!(kit.particles.len() >= 10);
        assert!(kit.anchors.iter().any(|a| a.name == "lever"));
        assert!(kit.anchors.iter().any(|a| a.name == "bell"));
        assert!(kit.anchors.iter().any(|a| a.name == "cat_flap"));
        assert!(kit.anchors.iter().any(|a| a.name == "portal"));
        assert!(kit.stats.vertices > 10_000);
        assert!(kit.stats.vertices <= crate::environment_kit::MAX_KIT_TOTAL_VERTICES);
        let merged = kit.merged_batches().unwrap();
        assert!(merged.len() >= 15, "merged batches: {}", merged.len());
        for batch in &merged {
            assert!(!batch.mesh.vertices.is_empty());
            assert!(batch.mesh.has_normals());
        }
    }
}
