//! Typed deterministic location operations for co-op session editing.
//!
//! This module is the typed layer between [`crate::native_scene::NativeScene`]
//! and [`crate::collab`]: it defines [`crate::location_ops::LocationOp`], a
//! strict binary codec (`3LOC` v1, little-endian), transactional
//! validation/application ([`crate::location_ops::apply_to_scene`]), local undo
//! via inverses ([`crate::location_ops::invert`] and
//! [`crate::location_ops::apply_with_inverse`]) and
//! [`crate::location_ops::LocationDocument`] implementing
//! [`crate::collab::CollabDocument`].
//!
//! Contract and invariants:
//! - The codec is canonical: an operation always encodes to the same bytes and
//!   decoding rejects bad magic/version, truncated or trailing bytes, unknown
//!   tags/identifiers, oversized fields and non-finite numbers.
//! - [`crate::location_ops::apply_to_scene`] is transactional: all checks run
//!   before the new scene is committed, so any error leaves the caller scene
//!   byte-for-byte unchanged.
//! - Host-only operations (`ResetScene`) are marked by
//!   [`crate::location_ops::LocationOp::is_host_only`]; session/editor code must
//!   call [`crate::location_ops::LocationOp::ensure_role_allowed`] before
//!   submitting an edit. The document layer itself accepts host-committed
//!   resets, because clients must be able to apply the authoritative `Commit`.
//! - [`crate::location_ops::invert`] and
//!   [`crate::location_ops::apply_with_inverse`] treat the supplied scene as the
//!   state *before* applying the operation and return an operation restoring
//!   that state.

use std::fmt;

use crate::collab::{CollabDocument, PeerRole};
use crate::environment_kit::{
    KitCollider, KitMaterial, KitModuleId, KitParams, SceneLayer, MAX_ID_CHARS, MAX_KIT_OBJECTS,
    MAX_PARAMS_GLOW, MAX_PARAMS_SCALE, MIN_PARAMS_SCALE,
};
use crate::ga::Motor;
use crate::native_scene::{
    NativeObject, NativeScene, NativeSceneError, OgonSceneError, MAX_JSON_SAFE_INTEGER,
    MAX_SCENE_NAME_CHARS,
};

/// Magic prefix of the canonical binary location operation (`3LOC`).
pub const LOCATION_OP_MAGIC: [u8; 4] = *b"3LOC";
/// Supported binary format version.
pub const LOCATION_OP_VERSION: u16 = 1;
/// Size of the fixed operation header: magic, version, tag, payload length.
pub const LOCATION_OP_HEADER_SIZE: usize = 11;
/// Maximum size of an embedded scene snapshot in a `ResetScene` operation.
pub const MAX_RESET_SNAPSHOT_BYTES: usize = 4 * 1024 * 1024;
/// Maximum encoded operation size in bytes.
///
/// Sized for a `ResetScene` carrying a full [`MAX_RESET_SNAPSHOT_BYTES`]
/// snapshot plus framing/header overhead. Interactive collaboration edits are
/// still limited separately by `collab::MAX_OP_BYTES` (16 KiB).
pub const MAX_LOCATION_OP_BYTES: usize = MAX_RESET_SNAPSHOT_BYTES + 64 * 1024;
/// Maximum accepted scene snapshot size for [`LocationDocument::from_snapshot`].
pub const MAX_LOCATION_SNAPSHOT_BYTES: usize = 4 * 1024 * 1024;
/// Maximum UTF-8 byte length of a string field inside an encoded operation.
pub const MAX_OP_STRING_BYTES: usize = 512;

const TAG_SET_TRANSFORM: u8 = 1;
const TAG_SET_OBJECT_CONFIG: u8 = 2;
const TAG_CREATE_OBJECT: u8 = 3;
const TAG_DELETE_OBJECT: u8 = 4;
const TAG_SET_SCENE_META: u8 = 5;
const TAG_RESET_SCENE: u8 = 6;
const TAG_SET_OBJECT_LAYER: u8 = 7;

const CONFIG_FLAG_SCALE: u8 = 1;
const CONFIG_FLAG_MOSS: u8 = 2;
const CONFIG_FLAG_GLOW: u8 = 4;
const CONFIG_FLAG_VARIANT: u8 = 8;

const META_FLAG_NAME: u8 = 1;
const META_FLAG_SEED: u8 = 2;

const OPTION_NONE: u8 = 0;
const OPTION_SOME: u8 = 1;

const COLLIDER_NONE: u8 = 0;
const COLLIDER_BOX: u8 = 1;
const COLLIDER_SPHERE: u8 = 2;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Typed errors for location operation validation, codec and application.
#[derive(Clone, Debug, PartialEq)]
pub enum LocationOpError {
    /// Binary magic prefix does not match [`LOCATION_OP_MAGIC`].
    InvalidMagic,
    /// Binary version is not supported.
    UnsupportedVersion {
        /// Version found in the header.
        found: u16,
        /// Supported version ([`LOCATION_OP_VERSION`]).
        expected: u16,
    },
    /// Input ended before the expected data.
    Truncated {
        /// Number of bytes required for the next read/frame.
        needed: usize,
        /// Number of bytes actually available.
        available: usize,
    },
    /// Input has extra bytes after the declared operation payload.
    TrailingBytes {
        /// Number of unconsumed bytes.
        remaining: usize,
    },
    /// Operation exceeds the encoded size limit.
    OpTooLarge {
        /// Actual or declared size.
        size: usize,
        /// Configured limit.
        max: usize,
    },
    /// Unknown operation tag in the header.
    UnknownOpTag(u8),
    /// Wire-level format violation (flags, option tags, UTF-8, enum spelling).
    Malformed(String),
    /// Object identifier is empty, too long or contains forbidden characters.
    InvalidId(String),
    /// Scene name is empty, too long or contains forbidden characters.
    InvalidName(String),
    /// Numeric field is non-finite or outside its contract range.
    InvalidNumber(String),
    /// Transform is not a valid rigid `Motor`.
    InvalidTransform(String),
    /// Operation has an invalid field combination (for example empty config).
    InvalidConfig(String),
    /// Embedded `NativeObject` or collider is invalid.
    InvalidObject(String),
    /// Scene metadata edit is empty or invalid.
    InvalidMeta(String),
    /// Reset snapshot is empty, too large or not canonical.
    InvalidReset(String),
    /// Object with this identifier already exists in the scene.
    DuplicateObject(String),
    /// Object with this identifier is missing from the scene.
    ObjectNotFound(String),
    /// A configured limit was exceeded.
    LimitExceeded(String),
    /// Operation is allowed only for the host peer.
    HostOnly,
    /// Underlying native scene validation failed on the candidate scene.
    Scene(NativeSceneError),
    /// Underlying OGON scene snapshot parsing/serialization failed.
    Snapshot(OgonSceneError),
}

impl fmt::Display for LocationOpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic => f.write_str("некорректная сигнатура бинарной операции локации"),
            Self::UnsupportedVersion { found, expected } => write!(
                f,
                "неподдерживаемая версия операции локации {found} (ожидается {expected})"
            ),
            Self::Truncated { needed, available } => write!(
                f,
                "усечённые данные операции локации: нужно {needed} байт, доступно {available}"
            ),
            Self::TrailingBytes { remaining } => {
                write!(f, "лишние байты в конце операции локации: {remaining}")
            }
            Self::OpTooLarge { size, max } => write!(
                f,
                "операция локации размером {size} байт превышает лимит {max}"
            ),
            Self::UnknownOpTag(tag) => {
                write!(f, "неизвестный тип операции локации: {tag}")
            }
            Self::Malformed(reason) => {
                write!(f, "некорректный формат операции локации: {reason}")
            }
            Self::InvalidId(reason) => write!(f, "некорректный идентификатор: {reason}"),
            Self::InvalidName(reason) => write!(f, "некорректное имя сцены: {reason}"),
            Self::InvalidNumber(reason) => write!(f, "некорректное число: {reason}"),
            Self::InvalidTransform(reason) => {
                write!(f, "некорректный трансформ объекта: {reason}")
            }
            Self::InvalidConfig(reason) => {
                write!(f, "некорректная конфигурация объекта: {reason}")
            }
            Self::InvalidObject(reason) => write!(f, "некорректный объект: {reason}"),
            Self::InvalidMeta(reason) => write!(f, "некорректные метаданные сцены: {reason}"),
            Self::InvalidReset(reason) => write!(f, "некорректный сброс сцены: {reason}"),
            Self::DuplicateObject(id) => write!(f, "объект '{id}' уже существует в сцене"),
            Self::ObjectNotFound(id) => write!(f, "объект '{id}' отсутствует в сцене"),
            Self::LimitExceeded(reason) => write!(f, "превышен лимит: {reason}"),
            Self::HostOnly => f.write_str("операция разрешена только хосту сессии"),
            Self::Scene(error) => write!(f, "ошибка сцены: {error}"),
            Self::Snapshot(error) => write!(f, "ошибка OGON-снимка сцены: {error}"),
        }
    }
}

impl std::error::Error for LocationOpError {}

impl From<NativeSceneError> for LocationOpError {
    fn from(error: NativeSceneError) -> Self {
        Self::Scene(error)
    }
}

impl From<OgonSceneError> for LocationOpError {
    fn from(error: OgonSceneError) -> Self {
        Self::Snapshot(error)
    }
}

// ---------------------------------------------------------------------------
// Operation model
// ---------------------------------------------------------------------------

/// Reason for a host-only full scene reset.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum ResetReason {
    /// Host procedurally generated a new location.
    HostGenerate,
    /// Host applied a preset location.
    HostPreset,
    /// Host re-generated with a new seed.
    HostSeed,
}

impl ResetReason {
    /// Stable numeric code used by the binary codec.
    #[must_use]
    pub const fn code(self) -> u8 {
        match self {
            Self::HostGenerate => 1,
            Self::HostPreset => 2,
            Self::HostSeed => 3,
        }
    }

    /// Stable textual identifier for logs and diagnostics.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::HostGenerate => "host_generate",
            Self::HostPreset => "host_preset",
            Self::HostSeed => "host_seed",
        }
    }

    /// Parses a numeric code produced by [`Self::code`].
    pub fn from_code(code: u8) -> Result<Self, LocationOpError> {
        match code {
            1 => Ok(Self::HostGenerate),
            2 => Ok(Self::HostPreset),
            3 => Ok(Self::HostSeed),
            other => Err(LocationOpError::Malformed(format!(
                "неизвестная причина сброса сцены: {other}"
            ))),
        }
    }
}

impl fmt::Display for ResetReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::HostGenerate => "генерация хостом",
            Self::HostPreset => "пресет хоста",
            Self::HostSeed => "новый seed хоста",
        };
        f.write_str(text)
    }
}

/// Typed mutation of a location scene.
///
/// All variants are deterministic values: applying the same operation to the same
/// valid scene always yields the same result.
#[derive(Clone, Debug, PartialEq)]
pub enum LocationOp {
    /// Sets an object's rigid `Motor` transform and uniform kit scale.
    SetTransform {
        /// Target object identifier.
        object_id: String,
        /// New exact rigid `PGA3D` motor.
        transform: Motor,
        /// New uniform scale in `MIN_PARAMS_SCALE..=MAX_PARAMS_SCALE`.
        scale: f32,
    },
    /// Updates selected per-object kit parameters; `None` leaves a field intact.
    SetObjectConfig {
        /// Target object identifier.
        object_id: String,
        /// New uniform scale, if changed.
        scale: Option<f32>,
        /// New moss amount in `0..=1`, if changed.
        moss: Option<f32>,
        /// New glow multiplier in `0..=MAX_PARAMS_GLOW`, if changed.
        glow: Option<f32>,
        /// New module variant selector (any `u8`), if changed.
        variant: Option<u8>,
    },
    /// Adds a complete native object with a unique identifier.
    CreateObject {
        /// Validated native object to append to the scene.
        object: NativeObject,
        /// Optional client-side temporary reference for UI correlation.
        client_ref: Option<u32>,
    },
    /// Deletes an object by identifier.
    DeleteObject {
        /// Target object identifier.
        object_id: String,
    },
    /// Updates scene metadata fields; `None` leaves a field intact.
    SetSceneMeta {
        /// New scene name, if changed.
        name: Option<String>,
        /// New scene seed (must fit the JSON-safe integer range), if changed.
        seed: Option<u64>,
    },
    /// Host-only full scene replacement with a canonical OGON snapshot.
    ResetScene {
        /// Reason recorded for the reset.
        reason: ResetReason,
        /// Canonical UTF-8 OGON snapshot of the replacement scene.
        snapshot: Vec<u8>,
    },
    /// Updates an object's render/gameplay layer.
    SetObjectLayer {
        /// Target object identifier.
        object_id: String,
        /// New scene layer.
        layer: SceneLayer,
    },
}

impl LocationOp {
    /// Returns `true` only for operations that the host must initiate.
    #[must_use]
    pub fn is_host_only(&self) -> bool {
        matches!(self, Self::ResetScene { .. })
    }

    /// Checks that `role` may submit this operation.
    ///
    /// Session/editor code must call this before sending an edit; in particular
    /// `ResetScene` is rejected for [`PeerRole::Editor`] and [`PeerRole::Viewer`]
    /// with [`LocationOpError::HostOnly`].
    pub fn ensure_role_allowed(&self, role: PeerRole) -> Result<(), LocationOpError> {
        if self.is_host_only() && !matches!(role, PeerRole::Host) {
            return Err(LocationOpError::HostOnly);
        }
        Ok(())
    }
}

/// Observable effect of an applied operation (for logs, UI and undo bookkeeping).
#[derive(Clone, Debug, PartialEq)]
pub enum OpEffect {
    /// Object transform, config or layer was modified.
    Changed {
        /// Modified object identifier.
        object_id: String,
    },
    /// A new object was appended to the scene.
    Created {
        /// Created object identifier.
        object_id: String,
        /// Client correlation reference copied from the operation.
        client_ref: Option<u32>,
    },
    /// An object was removed from the scene.
    Deleted {
        /// Removed object identifier.
        object_id: String,
        /// Removed object data captured before deletion.
        previous: NativeObject,
    },
    /// Scene metadata was modified.
    MetaChanged {
        /// Whether the scene name was written.
        name: bool,
        /// Whether the scene seed was written.
        seed: bool,
    },
    /// The whole scene was replaced by a host reset.
    Reset {
        /// Reason recorded on the reset operation.
        reason: ResetReason,
    },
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

fn validate_id(field: &str, id: &str) -> Result<(), LocationOpError> {
    if id.is_empty() || id.chars().count() > MAX_ID_CHARS {
        return Err(LocationOpError::InvalidId(format!(
            "{field}: '{id}' пустой или длиннее {MAX_ID_CHARS} символов"
        )));
    }
    if id
        .chars()
        .any(|ch| ch.is_control() || ch.is_whitespace() || is_format_char(ch))
    {
        return Err(LocationOpError::InvalidId(format!(
            "{field}: '{id}' содержит пробел или невидимый/управляющий символ"
        )));
    }
    Ok(())
}

fn validate_name(name: &str) -> Result<(), LocationOpError> {
    if name.trim().is_empty() || name.chars().count() > MAX_SCENE_NAME_CHARS {
        return Err(LocationOpError::InvalidName(format!(
            "имя сцены пустое или длиннее {MAX_SCENE_NAME_CHARS} символов"
        )));
    }
    if name.chars().any(|ch| ch.is_control() || is_format_char(ch)) {
        return Err(LocationOpError::InvalidName(
            "имя сцены содержит управляющий или невидимый символ".to_owned(),
        ));
    }
    Ok(())
}

fn validate_seed(seed: u64) -> Result<(), LocationOpError> {
    if seed > MAX_JSON_SAFE_INTEGER {
        return Err(LocationOpError::InvalidNumber(format!(
            "seed {seed} превышает безопасный целый лимит {MAX_JSON_SAFE_INTEGER}"
        )));
    }
    Ok(())
}

fn validate_scale(field: &str, scale: f32) -> Result<(), LocationOpError> {
    if !scale.is_finite() {
        return Err(LocationOpError::InvalidNumber(format!(
            "{field}: значение не является конечным числом"
        )));
    }
    if !(MIN_PARAMS_SCALE..=MAX_PARAMS_SCALE).contains(&scale) {
        return Err(LocationOpError::InvalidNumber(format!(
            "{field}: {scale} вне диапазона {MIN_PARAMS_SCALE}..={MAX_PARAMS_SCALE}"
        )));
    }
    Ok(())
}

fn validate_moss(moss: f32) -> Result<(), LocationOpError> {
    if !moss.is_finite() {
        return Err(LocationOpError::InvalidNumber(
            "moss: значение не является конечным числом".to_owned(),
        ));
    }
    if !(0.0..=1.0).contains(&moss) {
        return Err(LocationOpError::InvalidNumber(format!(
            "moss: {moss} вне диапазона 0..=1"
        )));
    }
    Ok(())
}

fn validate_glow(glow: f32) -> Result<(), LocationOpError> {
    if !glow.is_finite() {
        return Err(LocationOpError::InvalidNumber(
            "glow: значение не является конечным числом".to_owned(),
        ));
    }
    if !(0.0..=MAX_PARAMS_GLOW).contains(&glow) {
        return Err(LocationOpError::InvalidNumber(format!(
            "glow: {glow} вне диапазона 0..={MAX_PARAMS_GLOW}"
        )));
    }
    Ok(())
}

fn validate_motor(motor: &Motor) -> Result<(), LocationOpError> {
    if !motor.coefficients().iter().all(|value| value.is_finite()) {
        return Err(LocationOpError::InvalidTransform(
            "коэффициенты Motor должны быть конечными".to_owned(),
        ));
    }
    if motor.apply_point([0.0, 0.0, 0.0]).is_err() {
        return Err(LocationOpError::InvalidTransform(
            "Motor не является корректным жёстким преобразованием".to_owned(),
        ));
    }
    Ok(())
}

fn validate_params(params: &KitParams) -> Result<(), LocationOpError> {
    validate_scale("params.scale", params.scale)?;
    validate_moss(params.moss)?;
    validate_glow(params.glow)?;
    validate_seed(params.seed)?;
    Ok(())
}

fn validate_object(object: &NativeObject) -> Result<(), LocationOpError> {
    validate_id("object.id", &object.id)?;
    validate_motor(&object.transform)?;
    validate_params(&object.params)?;
    if let Some(collider) = &object.collider {
        collider
            .validate()
            .map_err(|error| LocationOpError::InvalidObject(format!("коллайдер: {error}")))?;
    }
    object.validate().map_err(LocationOpError::from)?;
    Ok(())
}

fn parse_scene_snapshot(bytes: &[u8]) -> Result<NativeScene, LocationOpError> {
    if bytes.is_empty() {
        return Err(LocationOpError::InvalidReset(
            "снимок сцены не может быть пустым".to_owned(),
        ));
    }
    if bytes.len() > MAX_RESET_SNAPSHOT_BYTES {
        return Err(LocationOpError::LimitExceeded(format!(
            "снимок сцены {} байт превышает лимит {MAX_RESET_SNAPSHOT_BYTES}",
            bytes.len()
        )));
    }
    let text = std::str::from_utf8(bytes).map_err(|_| {
        LocationOpError::InvalidReset("снимок сцены не является корректным UTF-8".to_owned())
    })?;
    let scene = NativeScene::from_ogon_str(text).map_err(LocationOpError::from)?;
    let canonical = scene.to_ogon_string().map_err(LocationOpError::from)?;
    if canonical.as_bytes() != bytes {
        return Err(LocationOpError::InvalidReset(
            "снимок сцены не является каноническим OGON".to_owned(),
        ));
    }
    Ok(scene)
}

/// Validates an operation independently of the target scene.
///
/// Scene-dependent checks (object existence, identifier uniqueness, object limit,
/// cross-references) are performed by [`apply_to_scene`].
pub fn validate_op(op: &LocationOp) -> Result<(), LocationOpError> {
    match op {
        LocationOp::SetTransform {
            object_id,
            transform,
            scale,
        } => {
            validate_id("object_id", object_id)?;
            validate_motor(transform)?;
            validate_scale("scale", *scale)
        }
        LocationOp::SetObjectConfig {
            object_id,
            scale,
            moss,
            glow,
            variant,
        } => {
            validate_id("object_id", object_id)?;
            if scale.is_none() && moss.is_none() && glow.is_none() && variant.is_none() {
                return Err(LocationOpError::InvalidConfig(
                    "должно быть задано хотя бы одно поле".to_owned(),
                ));
            }
            if let Some(value) = scale {
                validate_scale("scale", *value)?;
            }
            if let Some(value) = moss {
                validate_moss(*value)?;
            }
            if let Some(value) = glow {
                validate_glow(*value)?;
            }
            Ok(())
        }
        LocationOp::CreateObject { object, .. } => validate_object(object),
        LocationOp::DeleteObject { object_id } | LocationOp::SetObjectLayer { object_id, .. } => {
            validate_id("object_id", object_id)
        }
        LocationOp::SetSceneMeta { name, seed } => {
            if name.is_none() && seed.is_none() {
                return Err(LocationOpError::InvalidMeta(
                    "должно быть задано хотя бы одно поле".to_owned(),
                ));
            }
            if let Some(name) = name {
                validate_name(name)?;
            }
            if let Some(seed) = seed {
                validate_seed(*seed)?;
            }
            Ok(())
        }
        LocationOp::ResetScene { snapshot, .. } => {
            parse_scene_snapshot(snapshot)?;
            Ok(())
        }
    }
}

// ---------------------------------------------------------------------------
// Binary codec
// ---------------------------------------------------------------------------

fn push_string(out: &mut Vec<u8>, field: &str, text: &str) -> Result<(), LocationOpError> {
    let bytes = text.as_bytes();
    if bytes.len() > MAX_OP_STRING_BYTES {
        return Err(LocationOpError::LimitExceeded(format!(
            "{field}: строка {} байт превышает лимит {MAX_OP_STRING_BYTES}",
            bytes.len()
        )));
    }
    let len = u16::try_from(bytes.len()).map_err(|_| {
        LocationOpError::LimitExceeded(format!("{field}: длина строки не помещается в u16"))
    })?;
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(bytes);
    Ok(())
}

fn push_f32(out: &mut Vec<u8>, field: &str, value: f32) -> Result<(), LocationOpError> {
    if !value.is_finite() {
        return Err(LocationOpError::InvalidNumber(format!(
            "{field}: значение не является конечным числом"
        )));
    }
    out.extend_from_slice(&value.to_le_bytes());
    Ok(())
}

fn push_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn encode_motor(out: &mut Vec<u8>, motor: &Motor) -> Result<(), LocationOpError> {
    for value in motor.coefficients() {
        push_f32(out, "transform.motor", *value)?;
    }
    Ok(())
}

fn encode_collider(
    out: &mut Vec<u8>,
    collider: Option<&KitCollider>,
) -> Result<(), LocationOpError> {
    match collider {
        None => {
            out.push(COLLIDER_NONE);
            Ok(())
        }
        Some(KitCollider::Box {
            center,
            half_extents,
        }) => {
            out.push(COLLIDER_BOX);
            for value in center {
                push_f32(out, "collider.center", *value)?;
            }
            for value in half_extents {
                push_f32(out, "collider.half_extents", *value)?;
            }
            Ok(())
        }
        Some(KitCollider::Sphere { center, radius }) => {
            out.push(COLLIDER_SPHERE);
            for value in center {
                push_f32(out, "collider.center", *value)?;
            }
            push_f32(out, "collider.radius", *radius)
        }
    }
}

fn encode_object(out: &mut Vec<u8>, object: &NativeObject) -> Result<(), LocationOpError> {
    push_string(out, "object.id", &object.id)?;
    push_string(out, "object.module", object.module.id())?;
    match object.material {
        Some(material) => {
            out.push(OPTION_SOME);
            push_string(out, "object.material", material.id())?;
        }
        None => out.push(OPTION_NONE),
    }
    encode_motor(out, &object.transform)?;
    push_string(out, "object.layer", object.layer.id())?;
    encode_collider(out, object.collider.as_ref())?;
    push_u64(out, object.params.seed);
    push_f32(out, "object.scale", object.params.scale)?;
    out.push(object.params.variant);
    push_f32(out, "object.moss", object.params.moss)?;
    push_f32(out, "object.glow", object.params.glow)?;
    Ok(())
}

fn encode_config_body(
    out: &mut Vec<u8>,
    scale: Option<f32>,
    moss: Option<f32>,
    glow: Option<f32>,
    variant: Option<u8>,
) -> Result<(), LocationOpError> {
    let mut flags = 0_u8;
    if scale.is_some() {
        flags |= CONFIG_FLAG_SCALE;
    }
    if moss.is_some() {
        flags |= CONFIG_FLAG_MOSS;
    }
    if glow.is_some() {
        flags |= CONFIG_FLAG_GLOW;
    }
    if variant.is_some() {
        flags |= CONFIG_FLAG_VARIANT;
    }
    out.push(flags);
    if let Some(value) = scale {
        push_f32(out, "config.scale", value)?;
    }
    if let Some(value) = moss {
        push_f32(out, "config.moss", value)?;
    }
    if let Some(value) = glow {
        push_f32(out, "config.glow", value)?;
    }
    if let Some(value) = variant {
        out.push(value);
    }
    Ok(())
}

fn encode_body(op: &LocationOp) -> Result<(u8, Vec<u8>), LocationOpError> {
    let mut out = Vec::new();
    let tag = match op {
        LocationOp::SetTransform {
            object_id,
            transform,
            scale,
        } => {
            push_string(&mut out, "object_id", object_id)?;
            encode_motor(&mut out, transform)?;
            push_f32(&mut out, "transform.scale", *scale)?;
            TAG_SET_TRANSFORM
        }
        LocationOp::SetObjectConfig {
            object_id,
            scale,
            moss,
            glow,
            variant,
        } => {
            push_string(&mut out, "object_id", object_id)?;
            encode_config_body(&mut out, *scale, *moss, *glow, *variant)?;
            TAG_SET_OBJECT_CONFIG
        }
        LocationOp::CreateObject { object, client_ref } => {
            encode_object(&mut out, object)?;
            match client_ref {
                Some(value) => {
                    out.push(OPTION_SOME);
                    push_u32(&mut out, *value);
                }
                None => out.push(OPTION_NONE),
            }
            TAG_CREATE_OBJECT
        }
        LocationOp::DeleteObject { object_id } => {
            push_string(&mut out, "object_id", object_id)?;
            TAG_DELETE_OBJECT
        }
        LocationOp::SetSceneMeta { name, seed } => {
            let mut flags = 0_u8;
            if name.is_some() {
                flags |= META_FLAG_NAME;
            }
            if seed.is_some() {
                flags |= META_FLAG_SEED;
            }
            out.push(flags);
            if let Some(name) = name {
                push_string(&mut out, "meta.name", name)?;
            }
            if let Some(seed) = seed {
                push_u64(&mut out, *seed);
            }
            TAG_SET_SCENE_META
        }
        LocationOp::ResetScene { reason, snapshot } => {
            if snapshot.len() > MAX_RESET_SNAPSHOT_BYTES {
                return Err(LocationOpError::LimitExceeded(format!(
                    "снимок сцены {} байт превышает лимит {MAX_RESET_SNAPSHOT_BYTES}",
                    snapshot.len()
                )));
            }
            let len = u32::try_from(snapshot.len()).map_err(|_| {
                LocationOpError::LimitExceeded("длина снимка сцены не помещается в u32".to_owned())
            })?;
            out.push(reason.code());
            push_u32(&mut out, len);
            out.extend_from_slice(snapshot);
            TAG_RESET_SCENE
        }
        LocationOp::SetObjectLayer { object_id, layer } => {
            push_string(&mut out, "object_id", object_id)?;
            push_string(&mut out, "layer", layer.id())?;
            TAG_SET_OBJECT_LAYER
        }
    };
    Ok((tag, out))
}

/// Encodes an operation into the canonical binary `3LOC` v1 format.
///
/// The operation is validated first; a non-finite number, out-of-range value,
/// invalid identifier/object, non-canonical reset snapshot or oversized result is
/// rejected with a typed [`LocationOpError`].
pub fn encode(op: &LocationOp) -> Result<Vec<u8>, LocationOpError> {
    validate_op(op)?;
    let (tag, payload) = encode_body(op)?;
    let total = LOCATION_OP_HEADER_SIZE
        .checked_add(payload.len())
        .ok_or_else(|| {
            LocationOpError::LimitExceeded("переполнение размера операции".to_owned())
        })?;
    if total > MAX_LOCATION_OP_BYTES {
        return Err(LocationOpError::OpTooLarge {
            size: total,
            max: MAX_LOCATION_OP_BYTES,
        });
    }
    let payload_len = u32::try_from(payload.len()).map_err(|_| {
        LocationOpError::LimitExceeded("длина операции не помещается в u32".to_owned())
    })?;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&LOCATION_OP_MAGIC);
    out.extend_from_slice(&LOCATION_OP_VERSION.to_le_bytes());
    out.push(tag);
    out.extend_from_slice(&payload_len.to_le_bytes());
    out.extend_from_slice(&payload);
    Ok(out)
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, count: usize) -> Result<&'a [u8], LocationOpError> {
        let available = self.remaining();
        if count > available {
            return Err(LocationOpError::Truncated {
                needed: count,
                available,
            });
        }
        let end = self.pos.checked_add(count).ok_or_else(|| {
            LocationOpError::LimitExceeded("переполнение позиции чтения".to_owned())
        })?;
        let slice = self.data.get(self.pos..end).ok_or_else(|| {
            LocationOpError::Malformed("внутренняя ошибка чтения буфера операции".to_owned())
        })?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, LocationOpError> {
        let bytes = self.read_bytes(1)?;
        bytes.first().copied().ok_or_else(|| {
            LocationOpError::Malformed("не удалось прочитать байт операции".to_owned())
        })
    }

    fn read_u16(&mut self) -> Result<u16, LocationOpError> {
        let bytes = self.read_bytes(2)?;
        let array: [u8; 2] = bytes.try_into().map_err(|_| {
            LocationOpError::Malformed("не удалось прочитать u16 операции".to_owned())
        })?;
        Ok(u16::from_le_bytes(array))
    }

    fn read_u32(&mut self) -> Result<u32, LocationOpError> {
        let bytes = self.read_bytes(4)?;
        let array: [u8; 4] = bytes.try_into().map_err(|_| {
            LocationOpError::Malformed("не удалось прочитать u32 операции".to_owned())
        })?;
        Ok(u32::from_le_bytes(array))
    }

    fn read_u64(&mut self) -> Result<u64, LocationOpError> {
        let bytes = self.read_bytes(8)?;
        let array: [u8; 8] = bytes.try_into().map_err(|_| {
            LocationOpError::Malformed("не удалось прочитать u64 операции".to_owned())
        })?;
        Ok(u64::from_le_bytes(array))
    }

    fn read_f32(&mut self, field: &str) -> Result<f32, LocationOpError> {
        let bits = self.read_u32()?;
        let value = f32::from_bits(bits);
        if !value.is_finite() {
            return Err(LocationOpError::InvalidNumber(format!(
                "{field}: декодировано нефинитное число"
            )));
        }
        Ok(value)
    }

    fn read_string(&mut self, field: &str) -> Result<String, LocationOpError> {
        let len = usize::from(self.read_u16()?);
        if len > MAX_OP_STRING_BYTES {
            return Err(LocationOpError::LimitExceeded(format!(
                "{field}: строка {len} байт превышает лимит {MAX_OP_STRING_BYTES}"
            )));
        }
        let bytes = self.read_bytes(len)?;
        let text = std::str::from_utf8(bytes).map_err(|_| {
            LocationOpError::Malformed(format!("{field}: строка не является корректным UTF-8"))
        })?;
        Ok(text.to_owned())
    }
}

fn decode_option_tag(reader: &mut Reader<'_>, field: &str) -> Result<bool, LocationOpError> {
    match reader.read_u8()? {
        OPTION_NONE => Ok(false),
        OPTION_SOME => Ok(true),
        other => Err(LocationOpError::Malformed(format!(
            "{field}: неизвестный тег опции {other}"
        ))),
    }
}

fn decode_motor(reader: &mut Reader<'_>) -> Result<Motor, LocationOpError> {
    let mut coefficients = [0.0_f32; 16];
    for (index, slot) in coefficients.iter_mut().enumerate() {
        *slot = reader.read_f32(&format!("transform.motor[{index}]"))?;
    }
    Motor::from_coefficients(coefficients)
        .map_err(|error| LocationOpError::InvalidTransform(format!("некорректный Motor: {error}")))
}

fn decode_collider(reader: &mut Reader<'_>) -> Result<Option<KitCollider>, LocationOpError> {
    match reader.read_u8()? {
        COLLIDER_NONE => Ok(None),
        COLLIDER_BOX => {
            let mut center = [0.0_f32; 3];
            for slot in &mut center {
                *slot = reader.read_f32("collider.center")?;
            }
            let mut half_extents = [0.0_f32; 3];
            for slot in &mut half_extents {
                *slot = reader.read_f32("collider.half_extents")?;
            }
            let collider = KitCollider::Box {
                center,
                half_extents,
            };
            collider
                .validate()
                .map_err(|error| LocationOpError::InvalidObject(format!("коллайдер: {error}")))?;
            Ok(Some(collider))
        }
        COLLIDER_SPHERE => {
            let mut center = [0.0_f32; 3];
            for slot in &mut center {
                *slot = reader.read_f32("collider.center")?;
            }
            let radius = reader.read_f32("collider.radius")?;
            let collider = KitCollider::Sphere { center, radius };
            collider
                .validate()
                .map_err(|error| LocationOpError::InvalidObject(format!("коллайдер: {error}")))?;
            Ok(Some(collider))
        }
        other => Err(LocationOpError::Malformed(format!(
            "неизвестный тип коллайдера: {other}"
        ))),
    }
}

fn decode_object(reader: &mut Reader<'_>) -> Result<NativeObject, LocationOpError> {
    let id = reader.read_string("object.id")?;
    let module_text = reader.read_string("object.module")?;
    let module = KitModuleId::parse(&module_text)
        .map_err(|error| LocationOpError::InvalidObject(format!("модуль: {error}")))?;
    let material = if decode_option_tag(reader, "object.material")? {
        let text = reader.read_string("object.material")?;
        Some(
            KitMaterial::parse(&text)
                .map_err(|error| LocationOpError::InvalidObject(format!("материал: {error}")))?,
        )
    } else {
        None
    };
    let transform = decode_motor(reader)?;
    let layer_text = reader.read_string("object.layer")?;
    let layer = SceneLayer::parse(&layer_text)
        .map_err(|error| LocationOpError::InvalidObject(format!("слой: {error}")))?;
    let collider = decode_collider(reader)?;
    let seed = reader.read_u64()?;
    let scale = reader.read_f32("object.scale")?;
    let variant = reader.read_u8()?;
    let moss = reader.read_f32("object.moss")?;
    let glow = reader.read_f32("object.glow")?;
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
    validate_object(&object)?;
    Ok(object)
}

fn decode_config_body(reader: &mut Reader<'_>) -> Result<LocationOp, LocationOpError> {
    let object_id = reader.read_string("object_id")?;
    let flags = reader.read_u8()?;
    if flags & !(CONFIG_FLAG_SCALE | CONFIG_FLAG_MOSS | CONFIG_FLAG_GLOW | CONFIG_FLAG_VARIANT) != 0
    {
        return Err(LocationOpError::Malformed(format!(
            "неизвестные биты маски конфигурации: {flags:#04x}"
        )));
    }
    if flags == 0 {
        return Err(LocationOpError::InvalidConfig(
            "должно быть задано хотя бы одно поле".to_owned(),
        ));
    }
    let scale = if flags & CONFIG_FLAG_SCALE != 0 {
        Some(reader.read_f32("config.scale")?)
    } else {
        None
    };
    let moss = if flags & CONFIG_FLAG_MOSS != 0 {
        Some(reader.read_f32("config.moss")?)
    } else {
        None
    };
    let glow = if flags & CONFIG_FLAG_GLOW != 0 {
        Some(reader.read_f32("config.glow")?)
    } else {
        None
    };
    let variant = if flags & CONFIG_FLAG_VARIANT != 0 {
        Some(reader.read_u8()?)
    } else {
        None
    };
    Ok(LocationOp::SetObjectConfig {
        object_id,
        scale,
        moss,
        glow,
        variant,
    })
}

fn decode_reset_body(reader: &mut Reader<'_>) -> Result<LocationOp, LocationOpError> {
    let reason = ResetReason::from_code(reader.read_u8()?)?;
    let len = reader.read_u32()?;
    let len = usize::try_from(len).map_err(|_| {
        LocationOpError::LimitExceeded("длина снимка сцены вне диапазона usize".to_owned())
    })?;
    if len > MAX_RESET_SNAPSHOT_BYTES {
        return Err(LocationOpError::LimitExceeded(format!(
            "снимок сцены {len} байт превышает лимит {MAX_RESET_SNAPSHOT_BYTES}"
        )));
    }
    let snapshot = reader.read_bytes(len)?.to_vec();
    Ok(LocationOp::ResetScene { reason, snapshot })
}

fn decode_body(tag: u8, reader: &mut Reader<'_>) -> Result<LocationOp, LocationOpError> {
    match tag {
        TAG_SET_TRANSFORM => {
            let object_id = reader.read_string("object_id")?;
            let transform = decode_motor(reader)?;
            let scale = reader.read_f32("transform.scale")?;
            Ok(LocationOp::SetTransform {
                object_id,
                transform,
                scale,
            })
        }
        TAG_SET_OBJECT_CONFIG => decode_config_body(reader),
        TAG_CREATE_OBJECT => {
            let object = decode_object(reader)?;
            let client_ref = if decode_option_tag(reader, "client_ref")? {
                Some(reader.read_u32()?)
            } else {
                None
            };
            Ok(LocationOp::CreateObject { object, client_ref })
        }
        TAG_DELETE_OBJECT => Ok(LocationOp::DeleteObject {
            object_id: reader.read_string("object_id")?,
        }),
        TAG_SET_SCENE_META => {
            let flags = reader.read_u8()?;
            if flags & !(META_FLAG_NAME | META_FLAG_SEED) != 0 {
                return Err(LocationOpError::Malformed(format!(
                    "неизвестные биты маски метаданных: {flags:#04x}"
                )));
            }
            if flags == 0 {
                return Err(LocationOpError::InvalidMeta(
                    "должно быть задано хотя бы одно поле".to_owned(),
                ));
            }
            let name = if flags & META_FLAG_NAME != 0 {
                Some(reader.read_string("meta.name")?)
            } else {
                None
            };
            let seed = if flags & META_FLAG_SEED != 0 {
                Some(reader.read_u64()?)
            } else {
                None
            };
            Ok(LocationOp::SetSceneMeta { name, seed })
        }
        TAG_RESET_SCENE => decode_reset_body(reader),
        TAG_SET_OBJECT_LAYER => {
            let object_id = reader.read_string("object_id")?;
            let layer_text = reader.read_string("layer")?;
            let layer = SceneLayer::parse(&layer_text)
                .map_err(|error| LocationOpError::InvalidObject(format!("слой: {error}")))?;
            Ok(LocationOp::SetObjectLayer { object_id, layer })
        }
        other => Err(LocationOpError::UnknownOpTag(other)),
    }
}

/// Decodes a strict canonical binary `3LOC` v1 operation.
///
/// Rejects wrong magic/version, short or oversized input, trailing bytes, unknown
/// tags/identifiers, non-finite numbers and semantically invalid operations.
pub fn decode(bytes: &[u8]) -> Result<LocationOp, LocationOpError> {
    if bytes.len() > MAX_LOCATION_OP_BYTES {
        return Err(LocationOpError::OpTooLarge {
            size: bytes.len(),
            max: MAX_LOCATION_OP_BYTES,
        });
    }
    if bytes.len() < LOCATION_OP_HEADER_SIZE {
        return Err(LocationOpError::Truncated {
            needed: LOCATION_OP_HEADER_SIZE,
            available: bytes.len(),
        });
    }
    let mut header = Reader::new(bytes);
    let magic = header.read_bytes(4)?;
    if magic != LOCATION_OP_MAGIC {
        return Err(LocationOpError::InvalidMagic);
    }
    let version = header.read_u16()?;
    if version != LOCATION_OP_VERSION {
        return Err(LocationOpError::UnsupportedVersion {
            found: version,
            expected: LOCATION_OP_VERSION,
        });
    }
    let tag = header.read_u8()?;
    let payload_len = usize::try_from(header.read_u32()?).map_err(|_| {
        LocationOpError::LimitExceeded("длина операции вне диапазона usize".to_owned())
    })?;
    if payload_len > MAX_LOCATION_OP_BYTES - LOCATION_OP_HEADER_SIZE {
        return Err(LocationOpError::OpTooLarge {
            size: LOCATION_OP_HEADER_SIZE.saturating_add(payload_len),
            max: MAX_LOCATION_OP_BYTES,
        });
    }
    let expected_total = LOCATION_OP_HEADER_SIZE
        .checked_add(payload_len)
        .ok_or_else(|| {
            LocationOpError::LimitExceeded("переполнение размера операции".to_owned())
        })?;
    if bytes.len() < expected_total {
        return Err(LocationOpError::Truncated {
            needed: expected_total,
            available: bytes.len(),
        });
    }
    if bytes.len() > expected_total {
        return Err(LocationOpError::TrailingBytes {
            remaining: bytes.len() - expected_total,
        });
    }
    let payload = bytes
        .get(LOCATION_OP_HEADER_SIZE..expected_total)
        .ok_or_else(|| {
            LocationOpError::Malformed("не удалось выделить полезную нагрузку операции".to_owned())
        })?;
    let mut reader = Reader::new(payload);
    let op = decode_body(tag, &mut reader)?;
    if reader.remaining() != 0 {
        return Err(LocationOpError::TrailingBytes {
            remaining: reader.remaining(),
        });
    }
    validate_op(&op)?;
    Ok(op)
}

// ---------------------------------------------------------------------------
// Scene application and inverses
// ---------------------------------------------------------------------------

fn object_not_found(id: &str) -> LocationOpError {
    LocationOpError::ObjectNotFound(id.to_owned())
}

fn find_object_mut<'a>(
    scene: &'a mut NativeScene,
    object_id: &str,
) -> Result<&'a mut NativeObject, LocationOpError> {
    let index = scene
        .objects
        .iter()
        .position(|object| object.id == object_id)
        .ok_or_else(|| object_not_found(object_id))?;
    scene
        .objects
        .get_mut(index)
        .ok_or_else(|| object_not_found(object_id))
}

fn apply_to_candidate(
    scene: &mut NativeScene,
    op: &LocationOp,
) -> Result<OpEffect, LocationOpError> {
    match op {
        LocationOp::SetTransform {
            object_id,
            transform,
            scale,
        } => {
            let object = find_object_mut(scene, object_id)?;
            object.transform = *transform;
            object.params.scale = *scale;
            Ok(OpEffect::Changed {
                object_id: object_id.clone(),
            })
        }
        LocationOp::SetObjectConfig {
            object_id,
            scale,
            moss,
            glow,
            variant,
        } => {
            let object = find_object_mut(scene, object_id)?;
            if let Some(value) = scale {
                object.params.scale = *value;
            }
            if let Some(value) = moss {
                object.params.moss = *value;
            }
            if let Some(value) = glow {
                object.params.glow = *value;
            }
            if let Some(value) = variant {
                object.params.variant = *value;
            }
            Ok(OpEffect::Changed {
                object_id: object_id.clone(),
            })
        }
        LocationOp::SetObjectLayer { object_id, layer } => {
            let object = find_object_mut(scene, object_id)?;
            object.layer = *layer;
            Ok(OpEffect::Changed {
                object_id: object_id.clone(),
            })
        }
        LocationOp::CreateObject { object, client_ref } => {
            if scene
                .objects
                .iter()
                .any(|existing| existing.id == object.id)
            {
                return Err(LocationOpError::DuplicateObject(object.id.clone()));
            }
            if scene.objects.len() >= MAX_KIT_OBJECTS {
                return Err(LocationOpError::LimitExceeded(format!(
                    "объектов уже {} при лимите {MAX_KIT_OBJECTS}",
                    scene.objects.len()
                )));
            }
            scene.objects.push(object.clone());
            Ok(OpEffect::Created {
                object_id: object.id.clone(),
                client_ref: *client_ref,
            })
        }
        LocationOp::DeleteObject { object_id } => {
            let index = scene
                .objects
                .iter()
                .position(|object| object.id == *object_id)
                .ok_or_else(|| object_not_found(object_id))?;
            let previous = scene.objects.remove(index);
            Ok(OpEffect::Deleted {
                object_id: object_id.clone(),
                previous,
            })
        }
        LocationOp::SetSceneMeta { name, seed } => {
            if let Some(name) = name {
                scene.name.clone_from(name);
            }
            if let Some(seed) = seed {
                scene.seed = *seed;
            }
            Ok(OpEffect::MetaChanged {
                name: name.is_some(),
                seed: seed.is_some(),
            })
        }
        LocationOp::ResetScene { reason, snapshot } => {
            let replacement = parse_scene_snapshot(snapshot)?;
            *scene = replacement;
            Ok(OpEffect::Reset { reason: *reason })
        }
    }
}

/// Applies an operation to a scene transactionally.
///
/// The operation and resulting scene are fully validated on a private candidate
/// copy; the caller scene is committed only after validation succeeds. Any error
/// leaves the original scene unchanged.
///
/// Role policy is not checked here: host-only enforcement belongs to the session
/// layer via [`LocationOp::ensure_role_allowed`].
pub fn apply_to_scene(
    scene: &mut NativeScene,
    op: &LocationOp,
) -> Result<OpEffect, LocationOpError> {
    validate_op(op)?;
    let mut candidate = scene.clone();
    let effect = apply_to_candidate(&mut candidate, op)?;
    candidate.validate().map_err(LocationOpError::from)?;
    *scene = candidate;
    Ok(effect)
}

/// Builds the inverse operation for local undo.
///
/// `before_scene` must be the scene state **before** applying `op`. The function
/// does not mutate the scene and validates the resulting inverse operation.
///
/// Known contract details:
/// - `SetTransform`, `SetObjectConfig`, `SetObjectLayer` and `SetSceneMeta` restore
///   the previous field values from `before_scene`.
/// - `CreateObject` inverts to `DeleteObject`.
/// - `DeleteObject` inverts to `CreateObject`; it re-appends the deleted object, so
///   the original object order is preserved only when the deleted object was last.
/// - `ResetScene` inverts to another `ResetScene` carrying the canonical OGON
///   snapshot of `before_scene` (subject to the reset snapshot size limit).
pub fn invert(op: &LocationOp, before_scene: &NativeScene) -> Result<LocationOp, LocationOpError> {
    validate_op(op)?;
    match op {
        LocationOp::SetTransform { object_id, .. } => {
            let object = before_scene
                .object(object_id)
                .ok_or_else(|| object_not_found(object_id))?;
            Ok(LocationOp::SetTransform {
                object_id: object_id.clone(),
                transform: object.transform,
                scale: object.params.scale,
            })
        }
        LocationOp::SetObjectConfig {
            object_id,
            scale,
            moss,
            glow,
            variant,
        } => {
            let object = before_scene
                .object(object_id)
                .ok_or_else(|| object_not_found(object_id))?;
            let inverse = LocationOp::SetObjectConfig {
                object_id: object_id.clone(),
                scale: scale.map(|_| object.params.scale),
                moss: moss.map(|_| object.params.moss),
                glow: glow.map(|_| object.params.glow),
                variant: variant.map(|_| object.params.variant),
            };
            validate_op(&inverse)?;
            Ok(inverse)
        }
        LocationOp::SetObjectLayer { object_id, .. } => {
            let object = before_scene
                .object(object_id)
                .ok_or_else(|| object_not_found(object_id))?;
            let inverse = LocationOp::SetObjectLayer {
                object_id: object_id.clone(),
                layer: object.layer,
            };
            validate_op(&inverse)?;
            Ok(inverse)
        }
        LocationOp::CreateObject { object, .. } => {
            if before_scene
                .objects
                .iter()
                .any(|existing| existing.id == object.id)
            {
                return Err(LocationOpError::DuplicateObject(object.id.clone()));
            }
            Ok(LocationOp::DeleteObject {
                object_id: object.id.clone(),
            })
        }
        LocationOp::DeleteObject { object_id } => {
            let object = before_scene
                .object(object_id)
                .ok_or_else(|| object_not_found(object_id))?;
            let inverse = LocationOp::CreateObject {
                object: object.clone(),
                client_ref: None,
            };
            validate_op(&inverse)?;
            Ok(inverse)
        }
        LocationOp::SetSceneMeta { name, seed } => {
            let inverse = LocationOp::SetSceneMeta {
                name: name.as_ref().map(|_| before_scene.name.clone()),
                seed: seed.map(|_| before_scene.seed),
            };
            validate_op(&inverse)?;
            Ok(inverse)
        }
        LocationOp::ResetScene { reason, .. } => {
            let snapshot = before_scene
                .to_ogon_string()
                .map_err(LocationOpError::from)?
                .into_bytes();
            let inverse = LocationOp::ResetScene {
                reason: *reason,
                snapshot,
            };
            validate_op(&inverse)?;
            Ok(inverse)
        }
    }
}

/// Applies an operation and returns both its effect and its inverse.
///
/// The inverse is computed from the scene state before the operation. If the
/// operation fails, the scene is unchanged and no inverse is returned.
pub fn apply_with_inverse(
    scene: &mut NativeScene,
    op: &LocationOp,
) -> Result<(OpEffect, LocationOp), LocationOpError> {
    let inverse = invert(op, scene)?;
    let effect = apply_to_scene(scene, op)?;
    Ok((effect, inverse))
}

// ---------------------------------------------------------------------------
// Collaboration document wrapper
// ---------------------------------------------------------------------------

/// Collaboration document wrapping a validated [`NativeScene`].
///
/// The scene is validated on construction and on every applied operation, so
/// [`CollabDocument::snapshot`] always yields canonical UTF-8 OGON bytes for a
/// valid document.
#[derive(Clone, Debug, PartialEq)]
pub struct LocationDocument {
    scene: NativeScene,
}

impl LocationDocument {
    /// Creates a document from a scene, validating its invariants first.
    pub fn new(scene: NativeScene) -> Result<Self, LocationOpError> {
        scene.validate().map_err(LocationOpError::from)?;
        Ok(Self { scene })
    }

    /// Borrows the wrapped scene.
    #[must_use]
    pub fn scene(&self) -> &NativeScene {
        &self.scene
    }

    /// Consumes the document and returns the wrapped scene.
    #[must_use]
    pub fn into_scene(self) -> NativeScene {
        self.scene
    }

    /// Decodes and applies an encoded operation, returning its effect.
    pub fn apply_encoded(&mut self, op_bytes: &[u8]) -> Result<OpEffect, LocationOpError> {
        let op = decode(op_bytes)?;
        apply_to_scene(&mut self.scene, &op)
    }

    /// Applies a typed operation, returning its effect.
    pub fn apply_op(&mut self, op: &LocationOp) -> Result<OpEffect, LocationOpError> {
        apply_to_scene(&mut self.scene, op)
    }
}

impl CollabDocument for LocationDocument {
    fn apply(&mut self, op: &[u8]) -> Result<(), String> {
        self.apply_encoded(op)
            .map(|_effect| ())
            .map_err(|error| format!("операция локации отклонена: {error}"))
    }

    fn validate_op(&self, op: &[u8], role: PeerRole) -> Result<(), String> {
        let decoded = decode(op).map_err(|error| error.to_string())?;
        decoded
            .ensure_role_allowed(role)
            .map_err(|error| match error {
                LocationOpError::HostOnly => "host-only".to_owned(),
                other => other.to_string(),
            })
    }

    fn snapshot(&self) -> Vec<u8> {
        match self.scene.to_ogon_string() {
            Ok(text) => text.into_bytes(),
            // Unreachable for documents built through the validated API; an empty
            // snapshot is rejected by `from_snapshot` instead of panicking.
            Err(_) => Vec::new(),
        }
    }

    fn from_snapshot(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() > MAX_LOCATION_SNAPSHOT_BYTES {
            return Err(format!(
                "снимок сцены {} байт превышает лимит {MAX_LOCATION_SNAPSHOT_BYTES}",
                bytes.len()
            ));
        }
        let text = std::str::from_utf8(bytes)
            .map_err(|_| "снимок сцены не является корректным UTF-8".to_owned())?;
        let scene = NativeScene::from_ogon_str(text).map_err(|error| error.to_string())?;
        Self::new(scene).map_err(|error| error.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collab::{
        ClientEvent, CollabClient, CollabClientConfig, CollabError, CollabHost, CollabHostConfig,
        PeerRole, RejectCode, Revision, COLLAB_HEADER_SIZE, COLLAB_MAGIC, COLLAB_VERSION,
    };
    use crate::environment_kit::{KitMaterial, KitModuleId, KitParams, SceneLayer};
    use crate::native_scene::{NativeMaterial, NativeObject, NativeScene};
    use crate::net::{InMemoryNetwork, InMemoryTransport};
    use std::net::SocketAddr;

    type LocHost = CollabHost<InMemoryTransport, LocationDocument>;
    type LocClient = CollabClient<InMemoryTransport, LocationDocument>;

    fn test_motor() -> Motor {
        Motor::from_axis_angle([0.0, 1.0, 0.0], 0.5, [1.0, 0.0, -2.0]).unwrap()
    }

    fn test_object(id: &str) -> NativeObject {
        NativeObject {
            id: id.to_owned(),
            module: KitModuleId::ArdenCrate,
            material: Some(KitMaterial::Gold),
            transform: test_motor(),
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
        }
    }

    fn test_scene() -> NativeScene {
        NativeScene {
            name: "Двор у Прохода".to_owned(),
            seed: 123,
            materials: vec![NativeMaterial::from_kit(KitMaterial::Stone, 32, 7).unwrap()],
            objects: vec![test_object("crate_1"), test_object("crate_2")],
            lights: Vec::new(),
            particles: Vec::new(),
            terrain: None,
            sky: None,
            lighting: None,
            waters: Vec::new(),
            dynamics: Vec::new(),
        }
    }

    fn replacement_scene() -> NativeScene {
        let mut scene = test_scene();
        scene.name = "Новая локация".to_owned();
        scene.seed = 777;
        scene.objects = vec![test_object("tower_1")];
        scene
    }

    fn scene_snapshot(scene: &NativeScene) -> String {
        scene.to_ogon_string().unwrap()
    }

    fn reset_op(reason: ResetReason, scene: &NativeScene) -> LocationOp {
        LocationOp::ResetScene {
            reason,
            snapshot: scene.to_ogon_string().unwrap().into_bytes(),
        }
    }

    fn new_motor() -> Motor {
        Motor::from_axis_angle([1.0, 0.0, 0.0], 0.75, [3.0, -1.5, 2.0]).unwrap()
    }

    fn transform_op(object_id: &str) -> LocationOp {
        LocationOp::SetTransform {
            object_id: object_id.to_owned(),
            transform: new_motor(),
            scale: 1.5,
        }
    }

    fn config_op(object_id: &str) -> LocationOp {
        LocationOp::SetObjectConfig {
            object_id: object_id.to_owned(),
            scale: Some(2.0),
            moss: Some(0.75),
            glow: Some(2.5),
            variant: Some(7),
        }
    }

    fn codec_ops() -> Vec<LocationOp> {
        let sphere_object = NativeObject {
            id: "sphere_1".to_owned(),
            module: KitModuleId::ArdenWell,
            material: None,
            transform: new_motor(),
            layer: SceneLayer::Interactive,
            collider: Some(KitCollider::Sphere {
                center: [0.1, 0.2, 0.3],
                radius: 0.75,
            }),
            params: KitParams {
                seed: 9,
                scale: 0.5,
                variant: 3,
                moss: 0.1,
                glow: 2.0,
            },
        };
        vec![
            transform_op("crate_1"),
            config_op("crate_1"),
            LocationOp::SetObjectConfig {
                object_id: "crate_1".to_owned(),
                scale: None,
                moss: Some(0.2),
                glow: None,
                variant: None,
            },
            LocationOp::CreateObject {
                object: sphere_object,
                client_ref: Some(77),
            },
            LocationOp::CreateObject {
                object: test_object("box_2"),
                client_ref: None,
            },
            LocationOp::DeleteObject {
                object_id: "crate_2".to_owned(),
            },
            LocationOp::SetSceneMeta {
                name: Some("Новая локация".to_owned()),
                seed: Some(999),
            },
            LocationOp::SetSceneMeta {
                name: None,
                seed: Some(5),
            },
            LocationOp::SetObjectLayer {
                object_id: "crate_1".to_owned(),
                layer: SceneLayer::Interactive,
            },
            reset_op(ResetReason::HostSeed, &replacement_scene()),
        ]
    }

    fn write_u32_le(bytes: &mut [u8], offset: usize, value: u32) {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
        haystack
            .windows(needle.len())
            .position(|window| window == needle)
    }

    #[test]
    fn codec_round_trip_all_variants() {
        for op in codec_ops() {
            let bytes = encode(&op).unwrap();
            assert_eq!(&bytes[0..4], &LOCATION_OP_MAGIC);
            assert_eq!(
                u16::from_le_bytes([bytes[4], bytes[5]]),
                LOCATION_OP_VERSION
            );
            assert!(bytes.len() <= MAX_LOCATION_OP_BYTES);
            let decoded = decode(&bytes).unwrap();
            assert_eq!(decoded, op);
            assert_eq!(encode(&decoded).unwrap(), bytes);
        }
    }

    #[test]
    fn encode_is_deterministic_and_has_frame_length() {
        let op = transform_op("crate_1");
        let first = encode(&op).unwrap();
        let second = encode(&op).unwrap();
        assert_eq!(first, second);
        assert_eq!(
            first.len(),
            LOCATION_OP_HEADER_SIZE + transform_payload_len()
        );
        let payload_len = u32::from_le_bytes([first[7], first[8], first[9], first[10]]) as usize;
        assert_eq!(LOCATION_OP_HEADER_SIZE + payload_len, first.len());
        let decoded = decode(&first).unwrap();
        assert_eq!(decoded, op);
        assert_eq!(encode(&decoded).unwrap(), first);
    }

    fn transform_payload_len() -> usize {
        let id_bytes = "crate_1".len();
        2 + id_bytes + 16 * 4 + 4
    }

    #[test]
    fn decode_rejects_broken_headers_and_framing() {
        let valid = encode(&LocationOp::DeleteObject {
            object_id: "crate_1".to_owned(),
        })
        .unwrap();
        assert!(matches!(
            decode(&[]),
            Err(LocationOpError::Truncated { .. })
        ));
        assert!(matches!(
            decode(&valid[..valid.len() - 1]),
            Err(LocationOpError::Truncated { .. })
        ));
        let mut bad_magic = valid.clone();
        bad_magic[0] = b'X';
        assert_eq!(
            decode(&bad_magic).unwrap_err(),
            LocationOpError::InvalidMagic
        );
        let mut bad_version = valid.clone();
        bad_version[4] = 9;
        assert_eq!(
            decode(&bad_version).unwrap_err(),
            LocationOpError::UnsupportedVersion {
                found: 9,
                expected: LOCATION_OP_VERSION
            }
        );
        let mut bad_tag = valid.clone();
        bad_tag[6] = 99;
        assert_eq!(
            decode(&bad_tag).unwrap_err(),
            LocationOpError::UnknownOpTag(99)
        );
        let mut trailing = valid.clone();
        trailing.push(0);
        assert_eq!(
            decode(&trailing).unwrap_err(),
            LocationOpError::TrailingBytes { remaining: 1 }
        );
        let mut short_header_len = valid.clone();
        write_u32_le(&mut short_header_len, 7, 1);
        assert!(matches!(
            decode(&short_header_len),
            Err(LocationOpError::TrailingBytes { .. })
        ));
        let mut huge_len = valid.clone();
        write_u32_le(&mut huge_len, 7, u32::MAX);
        assert!(matches!(
            decode(&huge_len),
            Err(LocationOpError::OpTooLarge { .. })
        ));
        let oversized = vec![0_u8; MAX_LOCATION_OP_BYTES + 1];
        assert!(matches!(
            decode(&oversized),
            Err(LocationOpError::OpTooLarge { .. })
        ));
    }

    #[test]
    fn decode_rejects_non_finite_and_range_violations() {
        let op = LocationOp::SetObjectConfig {
            object_id: "crate_1".to_owned(),
            scale: Some(1.0),
            moss: None,
            glow: None,
            variant: None,
        };
        let bytes = encode(&op).unwrap();
        for bits in [
            f32::NAN.to_bits(),
            f32::INFINITY.to_bits(),
            f32::NEG_INFINITY.to_bits(),
        ] {
            let mut corrupt = bytes.clone();
            let len = corrupt.len();
            corrupt[len - 4..].copy_from_slice(&bits.to_le_bytes());
            assert!(matches!(
                decode(&corrupt),
                Err(LocationOpError::InvalidNumber(_))
            ));
        }
        let mut out_of_range = bytes.clone();
        let len = out_of_range.len();
        out_of_range[len - 4..].copy_from_slice(&(MIN_PARAMS_SCALE / 2.0).to_le_bytes());
        assert!(matches!(
            decode(&out_of_range),
            Err(LocationOpError::InvalidNumber(_))
        ));
    }

    #[test]
    fn decode_rejects_malformed_payloads() {
        let config = encode(&LocationOp::SetObjectConfig {
            object_id: "crate_1".to_owned(),
            scale: Some(1.0),
            moss: None,
            glow: None,
            variant: None,
        })
        .unwrap();
        let flags_offset = LOCATION_OP_HEADER_SIZE + 2 + "crate_1".len();
        let mut zero_flags = config.clone();
        zero_flags[flags_offset] = 0;
        assert!(matches!(
            decode(&zero_flags),
            Err(LocationOpError::InvalidConfig(_))
        ));
        let mut unknown_flag = config.clone();
        unknown_flag[flags_offset] = 0x80;
        assert!(matches!(
            decode(&unknown_flag),
            Err(LocationOpError::Malformed(_))
        ));

        let delete = encode(&LocationOp::DeleteObject {
            object_id: "crate_1".to_owned(),
        })
        .unwrap();
        let mut bad_utf8 = delete.clone();
        bad_utf8[LOCATION_OP_HEADER_SIZE + 2] = 0xFF;
        assert!(matches!(
            decode(&bad_utf8),
            Err(LocationOpError::Malformed(_))
        ));

        let create = encode(&LocationOp::CreateObject {
            object: test_object("box_9"),
            client_ref: None,
        })
        .unwrap();
        let module_offset = find_subslice(&create, b"arden_crate").unwrap();
        let mut bad_module = create.clone();
        bad_module[module_offset..module_offset + "arden_crate".len()]
            .copy_from_slice(b"arden_cratX");
        assert!(matches!(
            decode(&bad_module),
            Err(LocationOpError::InvalidObject(_))
        ));

        let meta = encode(&LocationOp::SetSceneMeta {
            name: Some("A".to_owned()),
            seed: Some(1),
        })
        .unwrap();
        let mut bad_meta_flags = meta.clone();
        bad_meta_flags[LOCATION_OP_HEADER_SIZE] = 0x80;
        assert!(matches!(
            decode(&bad_meta_flags),
            Err(LocationOpError::Malformed(_))
        ));

        let mut inner_trailing = delete.clone();
        let old_len = u32::from_le_bytes([
            inner_trailing[7],
            inner_trailing[8],
            inner_trailing[9],
            inner_trailing[10],
        ]);
        write_u32_le(&mut inner_trailing, 7, old_len + 1);
        inner_trailing.push(0);
        assert!(matches!(
            decode(&inner_trailing),
            Err(LocationOpError::TrailingBytes { remaining: 1 })
        ));
    }

    #[test]
    fn encode_rejects_invalid_operations() {
        for scale in [
            f32::NAN,
            f32::INFINITY,
            MIN_PARAMS_SCALE / 2.0,
            MAX_PARAMS_SCALE + 1.0,
        ] {
            let op = LocationOp::SetTransform {
                object_id: "crate_1".to_owned(),
                transform: test_motor(),
                scale,
            };
            assert!(matches!(
                encode(&op),
                Err(LocationOpError::InvalidNumber(_))
            ));
        }
        let bad_id = LocationOp::DeleteObject {
            object_id: "bad id".to_owned(),
        };
        assert!(matches!(
            encode(&bad_id),
            Err(LocationOpError::InvalidId(_))
        ));
        let too_long = LocationOp::DeleteObject {
            object_id: "a".repeat(MAX_ID_CHARS + 1),
        };
        assert!(matches!(
            encode(&too_long),
            Err(LocationOpError::InvalidId(_))
        ));

        let empty_config = LocationOp::SetObjectConfig {
            object_id: "crate_1".to_owned(),
            scale: None,
            moss: None,
            glow: None,
            variant: None,
        };
        assert!(matches!(
            encode(&empty_config),
            Err(LocationOpError::InvalidConfig(_))
        ));
        for moss in [f32::NAN, -0.1, 1.1] {
            let op = LocationOp::SetObjectConfig {
                object_id: "crate_1".to_owned(),
                scale: None,
                moss: Some(moss),
                glow: None,
                variant: None,
            };
            assert!(matches!(
                encode(&op),
                Err(LocationOpError::InvalidNumber(_))
            ));
        }
        for glow in [f32::INFINITY, -0.1, MAX_PARAMS_GLOW + 1.0] {
            let op = LocationOp::SetObjectConfig {
                object_id: "crate_1".to_owned(),
                scale: None,
                moss: None,
                glow: Some(glow),
                variant: None,
            };
            assert!(matches!(
                encode(&op),
                Err(LocationOpError::InvalidNumber(_))
            ));
        }
    }

    #[test]
    fn encode_rejects_invalid_meta_objects_and_reset() {
        let empty_meta = LocationOp::SetSceneMeta {
            name: None,
            seed: None,
        };
        assert!(matches!(
            encode(&empty_meta),
            Err(LocationOpError::InvalidMeta(_))
        ));
        for name in [
            String::new(),
            "   ".to_owned(),
            "bad\u{0007}name".to_owned(),
            "ж".repeat(MAX_SCENE_NAME_CHARS + 1),
        ] {
            let op = LocationOp::SetSceneMeta {
                name: Some(name),
                seed: None,
            };
            assert!(matches!(encode(&op), Err(LocationOpError::InvalidName(_))));
        }
        let bad_seed = LocationOp::SetSceneMeta {
            name: None,
            seed: Some(MAX_JSON_SAFE_INTEGER + 1),
        };
        assert!(matches!(
            encode(&bad_seed),
            Err(LocationOpError::InvalidNumber(_))
        ));

        let mut bad_object = test_object("bad_obj");
        bad_object.params.moss = f32::NAN;
        let create = LocationOp::CreateObject {
            object: bad_object,
            client_ref: None,
        };
        assert!(matches!(
            encode(&create),
            Err(LocationOpError::InvalidNumber(_))
        ));
        let mut bad_collider = test_object("bad_col");
        bad_collider.collider = Some(KitCollider::Sphere {
            center: [0.0, 0.0, 0.0],
            radius: 0.0,
        });
        let create_bad = LocationOp::CreateObject {
            object: bad_collider,
            client_ref: None,
        };
        assert!(matches!(
            encode(&create_bad),
            Err(LocationOpError::InvalidObject(_))
        ));

        let empty_reset = LocationOp::ResetScene {
            reason: ResetReason::HostGenerate,
            snapshot: Vec::new(),
        };
        assert!(matches!(
            encode(&empty_reset),
            Err(LocationOpError::InvalidReset(_))
        ));
        let garbage_reset = LocationOp::ResetScene {
            reason: ResetReason::HostGenerate,
            snapshot: b"not ogon".to_vec(),
        };
        assert!(matches!(
            encode(&garbage_reset),
            Err(LocationOpError::Snapshot(_))
        ));
        let oversized_reset = LocationOp::ResetScene {
            reason: ResetReason::HostGenerate,
            snapshot: vec![0_u8; MAX_RESET_SNAPSHOT_BYTES + 1],
        };
        assert!(matches!(
            encode(&oversized_reset),
            Err(LocationOpError::LimitExceeded(_))
        ));
        let mut noncanonical = scene_snapshot(&replacement_scene()).into_bytes();
        noncanonical.extend_from_slice(b" \n");
        let reset_noncanonical = LocationOp::ResetScene {
            reason: ResetReason::HostSeed,
            snapshot: noncanonical,
        };
        assert!(matches!(
            encode(&reset_noncanonical),
            Err(LocationOpError::InvalidReset(_))
        ));
    }

    #[test]
    fn apply_transform_config_and_layer_with_real_values() {
        let mut scene = test_scene();
        let untouched = scene.object("crate_2").unwrap().clone();
        let effect = apply_to_scene(&mut scene, &transform_op("crate_1")).unwrap();
        assert_eq!(
            effect,
            OpEffect::Changed {
                object_id: "crate_1".to_owned()
            }
        );
        let object = scene.object("crate_1").unwrap();
        assert_eq!(object.transform, new_motor());
        assert_eq!(object.transform.coefficients(), new_motor().coefficients());
        assert_eq!(object.params.scale, 1.5);
        assert_eq!(object.params.moss, 0.4);
        assert_eq!(scene.object("crate_2").unwrap(), &untouched);
        scene.validate().unwrap();

        let effect = apply_to_scene(&mut scene, &config_op("crate_1")).unwrap();
        assert_eq!(
            effect,
            OpEffect::Changed {
                object_id: "crate_1".to_owned()
            }
        );
        let object = scene.object("crate_1").unwrap();
        assert_eq!(object.params.scale, 2.0);
        assert_eq!(object.params.moss, 0.75);
        assert_eq!(object.params.glow, 2.5);
        assert_eq!(object.params.variant, 7);
        assert_eq!(object.params.seed, 42);
        assert_eq!(object.transform, new_motor());

        let partial = LocationOp::SetObjectConfig {
            object_id: "crate_1".to_owned(),
            scale: None,
            moss: Some(0.1),
            glow: None,
            variant: None,
        };
        apply_to_scene(&mut scene, &partial).unwrap();
        let object = scene.object("crate_1").unwrap();
        assert_eq!(object.params.moss, 0.1);
        assert_eq!(object.params.scale, 2.0);
        assert_eq!(object.params.glow, 2.5);
        assert_eq!(object.params.variant, 7);

        let layer_op = LocationOp::SetObjectLayer {
            object_id: "crate_1".to_owned(),
            layer: SceneLayer::Decor,
        };
        let effect = apply_to_scene(&mut scene, &layer_op).unwrap();
        assert_eq!(
            effect,
            OpEffect::Changed {
                object_id: "crate_1".to_owned()
            }
        );
        assert_eq!(scene.object("crate_1").unwrap().layer, SceneLayer::Decor);
        scene.validate().unwrap();
    }

    #[test]
    fn apply_create_delete_and_meta() {
        let mut scene = test_scene();
        let mut new_object = test_object("new_1");
        new_object.collider = Some(KitCollider::Sphere {
            center: [0.0, 0.25, 0.0],
            radius: 0.5,
        });
        new_object.params.variant = 4;
        let create = LocationOp::CreateObject {
            object: new_object.clone(),
            client_ref: Some(17),
        };
        let effect = apply_to_scene(&mut scene, &create).unwrap();
        assert_eq!(
            effect,
            OpEffect::Created {
                object_id: "new_1".to_owned(),
                client_ref: Some(17)
            }
        );
        assert_eq!(scene.objects.len(), 3);
        assert_eq!(scene.object("new_1").unwrap(), &new_object);

        let before = scene_snapshot(&scene);
        let duplicate = LocationOp::CreateObject {
            object: test_object("crate_1"),
            client_ref: None,
        };
        assert_eq!(
            apply_to_scene(&mut scene, &duplicate).unwrap_err(),
            LocationOpError::DuplicateObject("crate_1".to_owned())
        );
        assert_eq!(scene_snapshot(&scene), before);

        let delete = LocationOp::DeleteObject {
            object_id: "crate_2".to_owned(),
        };
        let previous = scene.object("crate_2").unwrap().clone();
        let effect = apply_to_scene(&mut scene, &delete).unwrap();
        assert_eq!(
            effect,
            OpEffect::Deleted {
                object_id: "crate_2".to_owned(),
                previous
            }
        );
        assert!(scene.object("crate_2").is_none());
        assert_eq!(scene.objects.len(), 2);
        let missing = LocationOp::DeleteObject {
            object_id: "missing".to_owned(),
        };
        assert_eq!(
            apply_to_scene(&mut scene, &missing).unwrap_err(),
            LocationOpError::ObjectNotFound("missing".to_owned())
        );

        let meta = LocationOp::SetSceneMeta {
            name: Some("Обновлённая сцена".to_owned()),
            seed: Some(456),
        };
        let effect = apply_to_scene(&mut scene, &meta).unwrap();
        assert_eq!(
            effect,
            OpEffect::MetaChanged {
                name: true,
                seed: true
            }
        );
        assert_eq!(scene.name, "Обновлённая сцена");
        assert_eq!(scene.seed, 456);
        let partial = LocationOp::SetSceneMeta {
            name: None,
            seed: Some(789),
        };
        apply_to_scene(&mut scene, &partial).unwrap();
        assert_eq!(scene.name, "Обновлённая сцена");
        assert_eq!(scene.seed, 789);
        scene.validate().unwrap();
    }

    #[test]
    fn apply_reset_replaces_scene_and_is_host_only() {
        let mut scene = test_scene();
        let replacement = replacement_scene();
        let reset = reset_op(ResetReason::HostPreset, &replacement);
        assert!(reset.is_host_only());
        assert!(!transform_op("crate_1").is_host_only());
        assert!(reset.ensure_role_allowed(PeerRole::Host).is_ok());
        assert_eq!(
            reset.ensure_role_allowed(PeerRole::Editor).unwrap_err(),
            LocationOpError::HostOnly
        );
        assert_eq!(
            reset.ensure_role_allowed(PeerRole::Viewer).unwrap_err(),
            LocationOpError::HostOnly
        );
        assert!(transform_op("crate_1")
            .ensure_role_allowed(PeerRole::Editor)
            .is_ok());
        let effect = apply_to_scene(&mut scene, &reset).unwrap();
        assert_eq!(
            effect,
            OpEffect::Reset {
                reason: ResetReason::HostPreset
            }
        );
        assert_eq!(scene, replacement);
        assert_eq!(scene_snapshot(&scene), scene_snapshot(&replacement));

        let before = scene_snapshot(&scene);
        let invalid = LocationOp::ResetScene {
            reason: ResetReason::HostGenerate,
            snapshot: b"broken".to_vec(),
        };
        assert!(matches!(
            apply_to_scene(&mut scene, &invalid),
            Err(LocationOpError::Snapshot(_))
        ));
        assert_eq!(scene_snapshot(&scene), before);
    }

    #[test]
    fn apply_is_transactional_on_scene_level_failures() {
        let mut single = test_scene();
        single.objects.truncate(1);
        let before_single = scene_snapshot(&single);
        let delete_only = LocationOp::DeleteObject {
            object_id: "crate_1".to_owned(),
        };
        assert_eq!(
            apply_to_scene(&mut single, &delete_only).unwrap_err(),
            LocationOpError::Scene(NativeSceneError::EmptyScene)
        );
        assert_eq!(scene_snapshot(&single), before_single);

        let mut scene = test_scene();
        let before = scene_snapshot(&scene);
        let missing_transform = transform_op("missing");
        assert_eq!(
            apply_to_scene(&mut scene, &missing_transform).unwrap_err(),
            LocationOpError::ObjectNotFound("missing".to_owned())
        );
        assert_eq!(scene_snapshot(&scene), before);
        let missing_config = config_op("missing");
        assert!(matches!(
            apply_to_scene(&mut scene, &missing_config),
            Err(LocationOpError::ObjectNotFound(_))
        ));
        assert_eq!(scene_snapshot(&scene), before);

        let mut invalid_object = test_object("bad_1");
        invalid_object.params.moss = f32::NAN;
        let invalid_create = LocationOp::CreateObject {
            object: invalid_object,
            client_ref: None,
        };
        assert!(matches!(
            apply_to_scene(&mut scene, &invalid_create),
            Err(LocationOpError::InvalidNumber(_))
        ));
        let bad_meta = LocationOp::SetSceneMeta {
            name: Some("  ".to_owned()),
            seed: Some(1),
        };
        assert!(matches!(
            apply_to_scene(&mut scene, &bad_meta),
            Err(LocationOpError::InvalidName(_))
        ));
        assert_eq!(scene_snapshot(&scene), before);
    }

    #[test]
    fn apply_enforces_object_limit_and_boundaries() {
        let mut scene = test_scene();
        let template = test_object("obj_0");
        scene.objects.clear();
        for index in 0..MAX_KIT_OBJECTS {
            let mut object = template.clone();
            object.id = format!("obj_{index}");
            scene.objects.push(object);
        }
        scene.validate().unwrap();
        let before = scene_snapshot(&scene);
        let extra = LocationOp::CreateObject {
            object: test_object("extra_1"),
            client_ref: None,
        };
        assert!(matches!(
            apply_to_scene(&mut scene, &extra),
            Err(LocationOpError::LimitExceeded(_))
        ));
        assert_eq!(scene_snapshot(&scene), before);

        let mut small = test_scene();
        let min_scale = LocationOp::SetObjectConfig {
            object_id: "crate_1".to_owned(),
            scale: Some(MIN_PARAMS_SCALE),
            moss: Some(0.0),
            glow: Some(0.0),
            variant: Some(u8::MAX),
        };
        apply_to_scene(&mut small, &min_scale).unwrap();
        let object = small.object("crate_1").unwrap();
        assert_eq!(object.params.scale, MIN_PARAMS_SCALE);
        assert_eq!(object.params.moss, 0.0);
        assert_eq!(object.params.glow, 0.0);
        assert_eq!(object.params.variant, u8::MAX);

        let max_scale = LocationOp::SetObjectConfig {
            object_id: "crate_1".to_owned(),
            scale: Some(MAX_PARAMS_SCALE),
            moss: Some(1.0),
            glow: Some(MAX_PARAMS_GLOW),
            variant: Some(0),
        };
        apply_to_scene(&mut small, &max_scale).unwrap();
        let object = small.object("crate_1").unwrap();
        assert_eq!(object.params.scale, MAX_PARAMS_SCALE);
        assert_eq!(object.params.moss, 1.0);
        assert_eq!(object.params.glow, MAX_PARAMS_GLOW);

        let before_bad = scene_snapshot(&small);
        let out_of_range = LocationOp::SetTransform {
            object_id: "crate_1".to_owned(),
            transform: test_motor(),
            scale: f32::NAN,
        };
        assert!(matches!(
            apply_to_scene(&mut small, &out_of_range),
            Err(LocationOpError::InvalidNumber(_))
        ));
        assert_eq!(scene_snapshot(&small), before_bad);
    }

    #[test]
    fn inverse_restores_original_scene_for_all_ops() {
        let replacement = replacement_scene();
        let ops = vec![
            transform_op("crate_1"),
            config_op("crate_1"),
            LocationOp::SetObjectConfig {
                object_id: "crate_1".to_owned(),
                scale: None,
                moss: Some(0.2),
                glow: None,
                variant: None,
            },
            LocationOp::SetObjectLayer {
                object_id: "crate_1".to_owned(),
                layer: SceneLayer::Triggers,
            },
            LocationOp::CreateObject {
                object: test_object("new_last"),
                client_ref: Some(3),
            },
            LocationOp::DeleteObject {
                object_id: "crate_2".to_owned(),
            },
            LocationOp::SetSceneMeta {
                name: Some("Изменённое имя".to_owned()),
                seed: Some(321),
            },
            reset_op(ResetReason::HostGenerate, &replacement),
        ];
        for op in ops {
            let mut scene = test_scene();
            let before = scene_snapshot(&scene);
            let inverse = invert(&op, &scene).unwrap();
            assert_eq!(scene_snapshot(&scene), before);
            let (effect, returned_inverse) = apply_with_inverse(&mut scene, &op).unwrap();
            assert_eq!(returned_inverse, inverse);
            let _ = effect;
            apply_to_scene(&mut scene, &inverse).unwrap();
            assert_eq!(scene_snapshot(&scene), before);
            scene.validate().unwrap();
        }
    }

    #[test]
    fn invert_rejects_inapplicable_operations() {
        let scene = test_scene();
        let reset = reset_op(ResetReason::HostSeed, &replacement_scene());
        assert!(invert(&reset, &scene).unwrap().is_host_only());
        let duplicate_create = LocationOp::CreateObject {
            object: test_object("crate_1"),
            client_ref: None,
        };
        assert_eq!(
            invert(&duplicate_create, &scene).unwrap_err(),
            LocationOpError::DuplicateObject("crate_1".to_owned())
        );
        let missing = transform_op("missing");
        assert_eq!(
            invert(&missing, &scene).unwrap_err(),
            LocationOpError::ObjectNotFound("missing".to_owned())
        );
        let delete_missing = LocationOp::DeleteObject {
            object_id: "missing".to_owned(),
        };
        assert_eq!(
            invert(&delete_missing, &scene).unwrap_err(),
            LocationOpError::ObjectNotFound("missing".to_owned())
        );
        let reset = reset_op(ResetReason::HostSeed, &replacement_scene());
        let inverse_reset = invert(&reset, &scene).unwrap();
        assert!(inverse_reset.is_host_only());
        assert!(matches!(
            inverse_reset,
            LocationOp::ResetScene {
                reason: ResetReason::HostSeed,
                ..
            }
        ));
    }

    #[test]
    fn apply_with_inverse_failure_does_not_mutate() {
        let mut scene = test_scene();
        let before = scene_snapshot(&scene);
        let missing = transform_op("missing");
        assert!(matches!(
            apply_with_inverse(&mut scene, &missing),
            Err(LocationOpError::ObjectNotFound(_))
        ));
        assert_eq!(scene_snapshot(&scene), before);
        let delete_only = LocationOp::DeleteObject {
            object_id: "crate_1".to_owned(),
        };
        let mut single = test_scene();
        single.objects.truncate(1);
        let single_before = scene_snapshot(&single);
        assert!(matches!(
            apply_with_inverse(&mut single, &delete_only),
            Err(LocationOpError::Scene(NativeSceneError::EmptyScene))
        ));
        assert_eq!(scene_snapshot(&single), single_before);
    }

    #[test]
    fn location_document_implements_collab_document() {
        let mut empty = test_scene();
        empty.objects.clear();
        assert_eq!(
            LocationDocument::new(empty).unwrap_err(),
            LocationOpError::Scene(NativeSceneError::EmptyScene)
        );
        let scene = test_scene();
        let mut doc = LocationDocument::new(scene.clone()).unwrap();
        assert_eq!(doc.scene(), &scene);
        assert_eq!(doc.clone().into_scene(), scene);
        let snapshot_a = CollabDocument::snapshot(&doc);
        let snapshot_b = CollabDocument::snapshot(&doc);
        assert_eq!(snapshot_a, snapshot_b);
        assert!(std::str::from_utf8(&snapshot_a).is_ok());
        let restored = LocationDocument::from_snapshot(&snapshot_a).unwrap();
        assert_eq!(restored, doc);
        assert_eq!(CollabDocument::snapshot(&restored), snapshot_a);

        let op_bytes = encode(&transform_op("crate_1")).unwrap();
        CollabDocument::apply(&mut doc, &op_bytes).unwrap();
        assert_eq!(
            doc.scene().object("crate_1").unwrap().transform,
            new_motor()
        );
        assert_eq!(doc.scene().object("crate_1").unwrap().params.scale, 1.5);
        let after_apply = CollabDocument::snapshot(&doc);
        assert!(CollabDocument::apply(&mut doc, b"broken").is_err());
        assert_eq!(CollabDocument::snapshot(&doc), after_apply);
        let missing = encode(&config_op("missing")).unwrap();
        let err = CollabDocument::apply(&mut doc, &missing).unwrap_err();
        assert!(err.contains("операция локации"));
        assert_eq!(CollabDocument::snapshot(&doc), after_apply);
        assert!(LocationDocument::from_snapshot(b"not ogon").is_err());
        assert!(LocationDocument::from_snapshot(&[0xFF, 0xFE]).is_err());
        assert!(
            LocationDocument::from_snapshot(&vec![0_u8; MAX_LOCATION_SNAPSHOT_BYTES + 1]).is_err()
        );
        let reset = reset_op(ResetReason::HostSeed, &replacement_scene());
        doc.apply_encoded(&encode(&reset).unwrap()).unwrap();
        assert_eq!(doc.scene(), &replacement_scene());
    }

    fn setup_host(net: &InMemoryNetwork) -> LocHost {
        let transport = net.endpoint(0).unwrap();
        let doc = LocationDocument::new(test_scene()).unwrap();
        CollabHost::new(transport, doc, CollabHostConfig::default()).unwrap()
    }

    fn setup_client(
        net: &InMemoryNetwork,
        host_addr: SocketAddr,
        name: &str,
        role: PeerRole,
        now_ms: u64,
    ) -> LocClient {
        let transport = net.endpoint(0).unwrap();
        let config = CollabClientConfig {
            name: name.to_owned(),
            requested_role: role,
            timeout_ms: 5_000,
            heartbeat_interval_ms: 1_000,
        };
        CollabClient::connect(transport, host_addr, config, now_ms).unwrap()
    }

    fn pump(host: &mut LocHost, clients: &mut [&mut LocClient], now_ms: u64) {
        for _ in 0..8 {
            let _ = host.poll(now_ms).unwrap();
            for client in clients.iter_mut() {
                let _ = client.poll(now_ms).unwrap();
            }
            let _ = host.poll(now_ms).unwrap();
        }
    }

    fn connect_two_clients() -> (InMemoryNetwork, LocHost, SocketAddr, LocClient, LocClient) {
        let net = InMemoryNetwork::new();
        let mut host = setup_host(&net);
        let host_addr = host.local_addr().unwrap();
        let mut first = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
        let mut second = setup_client(&net, host_addr, "bob", PeerRole::Editor, 0);
        pump(&mut host, &mut [&mut first, &mut second], 0);
        (net, host, host_addr, first, second)
    }

    #[test]
    fn collab_host_and_clients_converge_over_in_memory_network() {
        let (_net, mut host, _addr, mut first, mut second) = connect_two_clients();
        assert!(first.is_connected());
        assert!(second.is_connected());
        let initial = host.snapshot();
        assert_eq!(first.snapshot().unwrap(), initial);
        assert_eq!(second.snapshot().unwrap(), initial);

        let transform = transform_op("crate_1");
        first.send_edit(&encode(&transform).unwrap(), 10).unwrap();
        pump(&mut host, &mut [&mut first, &mut second], 10);
        assert_eq!(host.revision(), Revision(1));
        assert_eq!(first.revision(), Revision(1));
        assert_eq!(second.revision(), Revision(1));
        assert_eq!(
            host.document().scene().object("crate_1").unwrap().transform,
            new_motor()
        );
        assert_eq!(first.document().unwrap().scene(), host.document().scene());
        assert_eq!(second.document().unwrap().scene(), host.document().scene());
        assert_eq!(first.snapshot().unwrap(), host.snapshot());

        let config = config_op("crate_1");
        second.send_edit(&encode(&config).unwrap(), 20).unwrap();
        pump(&mut host, &mut [&mut first, &mut second], 20);
        assert_eq!(host.revision(), Revision(2));
        assert_eq!(first.revision(), Revision(2));
        assert_eq!(second.revision(), Revision(2));
        let object = host.document().scene().object("crate_1").unwrap();
        assert_eq!(object.params.moss, 0.75);
        assert_eq!(object.params.glow, 2.5);
        assert_eq!(object.params.variant, 7);
        assert_eq!(first.document().unwrap().scene(), host.document().scene());
        assert_eq!(second.document().unwrap().scene(), host.document().scene());

        let meta = LocationOp::SetSceneMeta {
            name: Some("Сетевая локация".to_owned()),
            seed: Some(4242),
        };
        first.send_edit(&encode(&meta).unwrap(), 30).unwrap();
        pump(&mut host, &mut [&mut first, &mut second], 30);
        assert_eq!(host.revision(), Revision(3));
        assert_eq!(host.document().scene().name, "Сетевая локация");
        assert_eq!(host.document().scene().seed, 4242);
        assert_eq!(first.snapshot().unwrap(), host.snapshot());
        assert_eq!(second.snapshot().unwrap(), host.snapshot());
    }

    #[test]
    fn collab_stale_edit_rejected_and_resynced_without_mutation() {
        let (_net, mut host, _addr, mut first, mut second) = connect_two_clients();
        let transform = transform_op("crate_1");
        first.send_edit(&encode(&transform).unwrap(), 10).unwrap();
        let host_events = host.poll(10).unwrap();
        assert!(host_events
            .iter()
            .any(|event| matches!(event, crate::collab::HostEvent::Committed { .. })));
        assert_eq!(host.revision(), Revision(1));
        let host_after_first = host.snapshot();
        assert_eq!(second.revision(), Revision(0));

        let stale_config = config_op("crate_1");
        second
            .send_edit(&encode(&stale_config).unwrap(), 11)
            .unwrap();
        let host_events = host.poll(11).unwrap();
        assert!(host_events
            .iter()
            .any(|event| matches!(event, crate::collab::HostEvent::Rejected { .. })));
        assert_eq!(host.revision(), Revision(1));
        assert_eq!(host.snapshot(), host_after_first);
        let object = host.document().scene().object("crate_1").unwrap();
        assert_eq!(object.params.moss, 0.4);
        assert_eq!(object.params.glow, 1.0);

        let first_events = first.poll(11).unwrap();
        assert!(first_events.iter().any(|event| matches!(
            event,
            ClientEvent::Committed { revision, .. } if *revision == Revision(1)
        )));
        let second_events = second.poll(11).unwrap();
        assert!(second_events.iter().any(|event| matches!(
            event,
            ClientEvent::Rejected {
                code: RejectCode::StaleRevision,
                has_snapshot: true,
                ..
            }
        )));
        pump(&mut host, &mut [&mut first, &mut second], 12);
        assert_eq!(host.snapshot(), host_after_first);
        assert_eq!(first.snapshot().unwrap(), host.snapshot());
        assert_eq!(second.snapshot().unwrap(), host.snapshot());
        assert_eq!(second.revision(), Revision(1));
        let object = second
            .document()
            .unwrap()
            .scene()
            .object("crate_1")
            .unwrap();
        assert_eq!(object.params.moss, 0.4);
    }

    #[test]
    fn collab_invalid_and_failing_edits_do_not_mutate() {
        let (_net, mut host, _addr, mut first, mut second) = connect_two_clients();
        let before = host.snapshot();
        first.send_edit(b"garbage", 10).unwrap();
        let host_events = host.poll(10).unwrap();
        assert!(host_events
            .iter()
            .any(|event| matches!(event, crate::collab::HostEvent::Rejected { .. })));
        assert_eq!(host.revision(), Revision(0));
        assert_eq!(host.snapshot(), before);
        let client_events = first.poll(10).unwrap();
        assert!(client_events.iter().any(|event| matches!(
            event,
            ClientEvent::Rejected {
                code: RejectCode::DocumentRejected,
                ..
            }
        )));
        pump(&mut host, &mut [&mut first, &mut second], 11);
        assert_eq!(host.snapshot(), before);
        assert_eq!(first.snapshot().unwrap(), before);
        assert_eq!(second.snapshot().unwrap(), before);

        let missing = encode(&config_op("missing")).unwrap();
        second.send_edit(&missing, 12).unwrap();
        let host_events = host.poll(12).unwrap();
        assert!(host_events
            .iter()
            .any(|event| matches!(event, crate::collab::HostEvent::Rejected { .. })));
        assert_eq!(host.revision(), Revision(0));
        assert_eq!(host.snapshot(), before);
        pump(&mut host, &mut [&mut first, &mut second], 13);
        assert_eq!(host.snapshot(), before);
        assert_eq!(first.snapshot().unwrap(), before);
        assert_eq!(second.snapshot().unwrap(), before);
    }

    #[test]
    fn collab_viewer_and_host_only_role_checks() {
        let net = InMemoryNetwork::new();
        let mut host = setup_host(&net);
        let host_addr = host.local_addr().unwrap();
        let mut viewer = setup_client(&net, host_addr, "watcher", PeerRole::Viewer, 0);
        pump(&mut host, &mut [&mut viewer], 0);
        let before = host.snapshot();
        let err = viewer
            .send_edit(&encode(&transform_op("crate_1")).unwrap(), 1)
            .unwrap_err();
        assert!(matches!(
            err,
            crate::collab::CollabError::PermissionDenied { .. }
        ));
        assert_eq!(host.snapshot(), before);

        let reset = reset_op(ResetReason::HostPreset, &replacement_scene());
        assert_eq!(
            reset.ensure_role_allowed(PeerRole::Viewer).unwrap_err(),
            LocationOpError::HostOnly
        );
        assert_eq!(
            reset.ensure_role_allowed(PeerRole::Editor).unwrap_err(),
            LocationOpError::HostOnly
        );
        assert!(reset.ensure_role_allowed(PeerRole::Host).is_ok());
        assert_eq!(host.snapshot(), before);
    }

    #[test]
    fn operations_are_deterministic_across_independent_clones() {
        let mut first = test_scene();
        let mut second = test_scene();
        let ops = vec![
            transform_op("crate_1"),
            config_op("crate_1"),
            LocationOp::SetObjectLayer {
                object_id: "crate_1".to_owned(),
                layer: SceneLayer::Nature,
            },
            LocationOp::CreateObject {
                object: test_object("new_det"),
                client_ref: Some(9),
            },
            LocationOp::DeleteObject {
                object_id: "crate_2".to_owned(),
            },
            LocationOp::SetSceneMeta {
                name: Some("Детерминизм".to_owned()),
                seed: Some(1001),
            },
        ];
        for op in ops {
            let bytes = encode(&op).unwrap();
            let decoded = decode(&bytes).unwrap();
            assert_eq!(decoded, op);
            let effect_first = apply_to_scene(&mut first, &decoded).unwrap();
            let effect_second = apply_to_scene(&mut second, &op).unwrap();
            assert_eq!(effect_first, effect_second);
            assert_eq!(scene_snapshot(&first), scene_snapshot(&second));
        }
        assert_eq!(first, second);
    }

    #[test]
    fn errors_have_russian_display_and_reason_helpers() {
        let errors = vec![
            LocationOpError::InvalidMagic,
            LocationOpError::UnknownOpTag(42),
            LocationOpError::HostOnly,
            LocationOpError::DuplicateObject("x".to_owned()),
            LocationOpError::Scene(NativeSceneError::EmptyScene),
        ];
        for error in errors {
            let text = error.to_string();
            assert!(!text.is_empty());
            assert!(text.chars().any(|ch| ch.is_ascii_alphabetic() || ch == ' '));
            assert!(!text.is_ascii());
            let _boxed: Box<dyn std::error::Error> = Box::new(error);
        }
        assert!(LocationOpError::HostOnly.to_string().contains("хосту"));
        assert_eq!(ResetReason::HostGenerate.code(), 1);
        assert_eq!(ResetReason::HostPreset.code(), 2);
        assert_eq!(ResetReason::HostSeed.code(), 3);
        assert_eq!(ResetReason::HostGenerate.id(), "host_generate");
        assert_eq!(ResetReason::from_code(2).unwrap(), ResetReason::HostPreset);
        assert!(matches!(
            ResetReason::from_code(0),
            Err(LocationOpError::Malformed(_))
        ));
        assert!(ResetReason::HostSeed.to_string().contains("seed"));
    }

    #[test]
    fn benchmark_smoke_without_instant() {
        const ITERATIONS: usize = 250;
        let base = test_scene();
        let base_snapshot = scene_snapshot(&base);
        let op = transform_op("crate_1");
        let op_bytes = encode(&op).unwrap();
        let mut checksum = 0_usize;
        for index in 0..ITERATIONS {
            let decoded = decode(&op_bytes).unwrap();
            assert_eq!(decoded, op);
            checksum = checksum.wrapping_add(op_bytes.len() + index);
            let mut scene = base.clone();
            let (effect, inverse) = apply_with_inverse(&mut scene, &decoded).unwrap();
            assert_eq!(
                effect,
                OpEffect::Changed {
                    object_id: "crate_1".to_owned()
                }
            );
            apply_to_scene(&mut scene, &inverse).unwrap();
            assert_eq!(scene_snapshot(&scene), base_snapshot);
            checksum = checksum.wrapping_add(scene.objects.len());
        }
        let reset = reset_op(ResetReason::HostPreset, &replacement_scene());
        let reset_bytes = encode(&reset).unwrap();
        for _ in 0..ITERATIONS {
            let decoded = decode(&reset_bytes).unwrap();
            assert_eq!(decoded, reset);
            checksum = checksum.wrapping_add(reset_bytes.len());
        }
        assert!(checksum > 0);
    }

    fn raw_edit_packet(peer_id: u32, base_revision: u64, op: &[u8]) -> Vec<u8> {
        let mut payload = Vec::new();
        payload.extend_from_slice(&peer_id.to_le_bytes());
        payload.extend_from_slice(&base_revision.to_le_bytes());
        payload.extend_from_slice(&u32::try_from(op.len()).unwrap().to_le_bytes());
        payload.extend_from_slice(op);
        let mut out = Vec::with_capacity(COLLAB_HEADER_SIZE + payload.len());
        out.extend_from_slice(&COLLAB_MAGIC);
        out.extend_from_slice(&COLLAB_VERSION.to_le_bytes());
        out.push(4); // MessageKind::Edit
        out.push(0);
        out.extend_from_slice(&u32::try_from(payload.len()).unwrap().to_le_bytes());
        assert_eq!(out.len(), COLLAB_HEADER_SIZE);
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn forged_host_only_reset_from_editor_and_viewer_is_rejected() {
        let net = InMemoryNetwork::new();
        let mut host = setup_host(&net);
        let host_addr = host.local_addr().unwrap();
        let mut editor = setup_client(&net, host_addr, "editor", PeerRole::Editor, 0);
        let mut viewer = setup_client(&net, host_addr, "viewer", PeerRole::Viewer, 0);
        let mut witness = setup_client(&net, host_addr, "witness", PeerRole::Editor, 0);
        pump(&mut host, &mut [&mut editor, &mut viewer, &mut witness], 0);
        let editor_id = editor.peer_id().unwrap();
        let viewer_id = viewer.peer_id().unwrap();
        let before_snapshot = host.snapshot();
        let before_scene = host.document().scene().clone();
        let reset = reset_op(ResetReason::HostPreset, &replacement_scene());
        let reset_bytes = encode(&reset).unwrap();

        // Editor forged host-only reset: client role guard allows sending the edit,
        // the host must reject it by document validation.
        editor.send_edit(&reset_bytes, 10).unwrap();
        let host_events = host.poll(10).unwrap();
        assert!(host_events.iter().any(|event| matches!(
            event,
            crate::collab::HostEvent::Rejected {
                peer_id,
                reason: CollabError::PermissionDenied { peer, role, action },
            } if *peer_id == editor_id
                && *peer == editor_id
                && *role == PeerRole::Editor
                && *action == "edit"
        )));
        assert!(!host_events
            .iter()
            .any(|event| matches!(event, crate::collab::HostEvent::Committed { .. })));
        assert_eq!(host.revision(), Revision::ZERO);
        assert_eq!(host.snapshot(), before_snapshot);
        assert_eq!(host.document().scene(), &before_scene);
        let editor_events = editor.poll(10).unwrap();
        assert!(editor_events.iter().any(|event| matches!(
            event,
            ClientEvent::Rejected {
                code: RejectCode::PermissionDenied,
                ..
            }
        )));
        let witness_events = witness.poll(10).unwrap();
        assert!(!witness_events
            .iter()
            .any(|event| matches!(event, ClientEvent::Committed { .. })));
        assert_eq!(witness.revision(), Revision::ZERO);
        assert_eq!(witness.snapshot().unwrap(), before_snapshot);

        // Viewer forged host-only reset bypassing the local client guard.
        let forged = raw_edit_packet(viewer_id.get(), host.revision().get(), &reset_bytes);
        net.inject(viewer.local_addr().unwrap(), host_addr, forged)
            .unwrap();
        let host_events = host.poll(20).unwrap();
        assert!(host_events.iter().any(|event| matches!(
            event,
            crate::collab::HostEvent::Rejected {
                peer_id,
                reason: CollabError::PermissionDenied { peer, role, action },
            } if *peer_id == viewer_id
                && *peer == viewer_id
                && *role == PeerRole::Viewer
                && *action == "edit"
        )));
        assert!(!host_events
            .iter()
            .any(|event| matches!(event, crate::collab::HostEvent::Committed { .. })));
        assert_eq!(host.revision(), Revision::ZERO);
        assert_eq!(host.snapshot(), before_snapshot);
        assert_eq!(host.document().scene(), &before_scene);
        let viewer_events = viewer.poll(20).unwrap();
        assert!(viewer_events.iter().any(|event| matches!(
            event,
            ClientEvent::Rejected {
                code: RejectCode::PermissionDenied,
                ..
            }
        )));
        let witness_events = witness.poll(20).unwrap();
        assert!(!witness_events
            .iter()
            .any(|event| matches!(event, ClientEvent::Committed { .. })));
        assert_eq!(witness.revision(), Revision::ZERO);
        assert_eq!(witness.snapshot().unwrap(), before_snapshot);
    }

    #[test]
    fn host_reset_scene_applies_via_document_path() {
        let replacement = replacement_scene();
        let reset = reset_op(ResetReason::HostSeed, &replacement);
        let encoded = encode(&reset).unwrap();
        assert!(LocationDocument::validate_op(
            &LocationDocument::new(test_scene()).unwrap(),
            &encoded,
            PeerRole::Host
        )
        .is_ok());
        assert_eq!(
            LocationDocument::validate_op(
                &LocationDocument::new(test_scene()).unwrap(),
                &encoded,
                PeerRole::Editor
            )
            .unwrap_err(),
            "host-only".to_owned()
        );

        let mut document = LocationDocument::new(test_scene()).unwrap();
        let effect = document.apply_op(&reset).unwrap();
        assert_eq!(
            effect,
            OpEffect::Reset {
                reason: ResetReason::HostSeed
            }
        );
        assert_eq!(document.scene(), &replacement);
        assert_eq!(
            CollabDocument::snapshot(&document),
            CollabDocument::snapshot(&LocationDocument::new(replacement.clone()).unwrap())
        );

        // Host path through the collab host document snapshot clone.
        let net = InMemoryNetwork::new();
        let host = setup_host(&net);
        let mut host_doc = host.document().clone();
        let effect = host_doc.apply_encoded(&encoded).unwrap();
        assert_eq!(
            effect,
            OpEffect::Reset {
                reason: ResetReason::HostSeed
            }
        );
        assert_eq!(host_doc.scene(), &replacement);
    }

    #[test]
    fn non_host_only_set_transform_from_editor_passes() {
        let (_net, mut host, _addr, mut first, mut second) = connect_two_clients();
        let before = host.snapshot();
        let op = transform_op("crate_1");
        let bytes = encode(&op).unwrap();
        assert!(LocationOp::ensure_role_allowed(&op, PeerRole::Editor).is_ok());
        assert!(LocationDocument::validate_op(
            &LocationDocument::new(test_scene()).unwrap(),
            &bytes,
            PeerRole::Editor
        )
        .is_ok());
        assert_ne!(host.snapshot(), {
            let mut doc = host.document().clone();
            doc.apply_op(&op).unwrap();
            CollabDocument::snapshot(&doc)
        });
        first.send_edit(&bytes, 10).unwrap();
        pump(&mut host, &mut [&mut first, &mut second], 10);
        assert_eq!(host.revision(), Revision(1));
        assert_eq!(first.revision(), Revision(1));
        assert_eq!(second.revision(), Revision(1));
        let object = host.document().scene().object("crate_1").unwrap();
        assert_eq!(object.transform, new_motor());
        assert_eq!(object.params.scale, 1.5);
        assert_ne!(host.snapshot(), before);
        assert_eq!(first.snapshot().unwrap(), host.snapshot());
        assert_eq!(second.snapshot().unwrap(), host.snapshot());
    }

    #[test]
    fn corrupt_and_invalid_ops_rejected_before_mutation() {
        let (_net, mut host, _addr, mut first, mut second) = connect_two_clients();
        let before_snapshot = host.snapshot();
        let before_scene = host.document().scene().clone();
        let before_revision = host.revision();

        // Garbage bytes.
        first.send_edit(b"\x00not-a-location-op", 10).unwrap();
        let host_events = host.poll(10).unwrap();
        assert!(host_events.iter().any(|event| matches!(
            event,
            crate::collab::HostEvent::Rejected {
                reason: CollabError::DocumentRejected(_),
                ..
            }
        )));
        assert!(!host_events
            .iter()
            .any(|event| matches!(event, crate::collab::HostEvent::Committed { .. })));
        let first_events = first.poll(10).unwrap();
        assert!(first_events.iter().any(|event| matches!(
            event,
            ClientEvent::Rejected {
                code: RejectCode::DocumentRejected,
                ..
            }
        )));

        // Truncated valid op.
        let full_transform = encode(&transform_op("crate_1")).unwrap();
        let truncated = &full_transform[..full_transform.len() - 1];
        first.send_edit(truncated, 11).unwrap();
        let host_events = host.poll(11).unwrap();
        assert!(host_events.iter().any(|event| matches!(
            event,
            crate::collab::HostEvent::Rejected {
                reason: CollabError::DocumentRejected(_),
                ..
            }
        )));
        let _ = first.poll(11).unwrap();

        // Valid encoding but scene-level failure (missing object).
        second
            .send_edit(&encode(&transform_op("missing")).unwrap(), 12)
            .unwrap();
        let host_events = host.poll(12).unwrap();
        assert!(host_events.iter().any(|event| matches!(
            event,
            crate::collab::HostEvent::Rejected {
                reason: CollabError::DocumentRejected(_),
                ..
            }
        )));
        let second_events = second.poll(12).unwrap();
        assert!(second_events.iter().any(|event| matches!(
            event,
            ClientEvent::Rejected {
                code: RejectCode::DocumentRejected,
                ..
            }
        )));

        assert_eq!(host.revision(), before_revision);
        assert_eq!(host.snapshot(), before_snapshot);
        assert_eq!(host.document().scene(), &before_scene);
        assert_eq!(first.revision(), before_revision);
        assert_eq!(second.revision(), before_revision);
        let witness_events = first.poll(12).unwrap();
        assert!(!witness_events
            .iter()
            .any(|event| matches!(event, ClientEvent::Committed { .. })));
    }

    #[test]
    fn validate_op_is_pure_and_deterministic() {
        let scene = test_scene();
        let before = scene_snapshot(&scene);

        let valid = transform_op("crate_1");
        assert_eq!(validate_op(&valid), validate_op(&valid));
        assert!(validate_op(&valid).is_ok());
        assert_eq!(scene_snapshot(&scene), before);

        let bad_id = LocationOp::DeleteObject {
            object_id: "bad id".to_owned(),
        };
        let first = validate_op(&bad_id);
        let second = validate_op(&bad_id);
        assert_eq!(first, second);
        assert!(matches!(first, Err(LocationOpError::InvalidId(_))));
        assert_eq!(scene_snapshot(&scene), before);

        let reset = reset_op(ResetReason::HostPreset, &replacement_scene());
        let reset_bytes = encode(&reset).unwrap();
        let document = LocationDocument::new(test_scene()).unwrap();
        let before_doc = CollabDocument::snapshot(&document);
        let editor_a = document.validate_op(&reset_bytes, PeerRole::Editor);
        let editor_b = document.validate_op(&reset_bytes, PeerRole::Editor);
        assert_eq!(editor_a, editor_b);
        assert_eq!(editor_a, Err("host-only".to_owned()));
        let viewer_a = document.validate_op(&reset_bytes, PeerRole::Viewer);
        assert_eq!(viewer_a, Err("host-only".to_owned()));
        let host_a = document.validate_op(&reset_bytes, PeerRole::Host);
        let host_b = document.validate_op(&reset_bytes, PeerRole::Host);
        assert_eq!(host_a, host_b);
        assert!(host_a.is_ok());
        let invalid_a = document.validate_op(b"broken", PeerRole::Editor);
        let invalid_b = document.validate_op(b"broken", PeerRole::Editor);
        assert_eq!(invalid_a, invalid_b);
        assert!(invalid_a.is_err());
        assert_eq!(CollabDocument::snapshot(&document), before_doc);
        assert_eq!(scene_snapshot(&scene), before);

        // Role policy helpers are deterministic and side-effect free.
        assert_eq!(
            reset.ensure_role_allowed(PeerRole::Editor),
            reset.ensure_role_allowed(PeerRole::Editor)
        );
        assert!(reset.ensure_role_allowed(PeerRole::Editor).is_err());
        assert!(reset.ensure_role_allowed(PeerRole::Host).is_ok());
        assert!(valid.ensure_role_allowed(PeerRole::Editor).is_ok());
        assert_eq!(scene_snapshot(&scene), before);
    }

    fn large_scene(tag: &str, count: usize) -> NativeScene {
        let mut scene = test_scene();
        scene.name = format!("Большая локация {tag}");
        scene.seed = 9_000;
        let padding = "x".repeat(48);
        let mut objects = Vec::with_capacity(count);
        for index in 0..count {
            let id = format!("{tag}_object_{index:04}_{padding}");
            let mut object = test_object(&id);
            object.params.seed = 1_000 + u64::try_from(index).unwrap();
            object.params.variant = u8::try_from(index % 251).unwrap();
            object.params.scale = 1.0 + (index % 8) as f32 * 0.25;
            object.params.moss = (index % 10) as f32 / 20.0;
            object.params.glow = (index % 5) as f32 * 0.5;
            objects.push(object);
        }
        scene.objects = objects;
        scene.validate().unwrap();
        scene
    }

    #[test]
    fn large_location_document_snapshot_and_reset_scene_roundtrip() {
        let scene = large_scene("alpha", 320);
        let snapshot = scene_snapshot(&scene);
        let snapshot_bytes = snapshot.as_bytes();
        assert!(snapshot_bytes.len() > 48 * 1024);
        assert!(snapshot_bytes.len() <= MAX_LOCATION_SNAPSHOT_BYTES);

        let document = LocationDocument::new(scene.clone()).unwrap();
        let doc_snapshot = CollabDocument::snapshot(&document);
        assert_eq!(doc_snapshot, snapshot_bytes);
        assert_eq!(
            CollabDocument::snapshot(&document),
            CollabDocument::snapshot(&document)
        );
        let restored = LocationDocument::from_snapshot(&doc_snapshot).unwrap();
        assert_eq!(restored, document);
        assert_eq!(CollabDocument::snapshot(&restored), snapshot_bytes);

        let reset = LocationOp::ResetScene {
            reason: ResetReason::HostPreset,
            snapshot: snapshot_bytes.to_vec(),
        };
        assert!(reset.is_host_only());
        assert!(reset.ensure_role_allowed(PeerRole::Host).is_ok());
        assert_eq!(
            reset.ensure_role_allowed(PeerRole::Editor).unwrap_err(),
            LocationOpError::HostOnly
        );
        assert_eq!(
            reset.ensure_role_allowed(PeerRole::Viewer).unwrap_err(),
            LocationOpError::HostOnly
        );
        validate_op(&reset).unwrap();
        let encoded = encode(&reset).unwrap();
        assert!(encoded.len() > 48 * 1024);
        assert!(encoded.len() <= MAX_LOCATION_OP_BYTES);
        let payload_len =
            u32::from_le_bytes([encoded[7], encoded[8], encoded[9], encoded[10]]) as usize;
        assert_eq!(encoded.len(), LOCATION_OP_HEADER_SIZE + payload_len);
        let decoded = decode(&encoded).unwrap();
        assert_eq!(decoded, reset);
        assert_eq!(encode(&decoded).unwrap(), encoded);

        let mut target = test_scene();
        let effect = apply_to_scene(&mut target, &reset).unwrap();
        assert_eq!(
            effect,
            OpEffect::Reset {
                reason: ResetReason::HostPreset
            }
        );
        assert_eq!(target, scene);
        let mut document_target = LocationDocument::new(test_scene()).unwrap();
        assert_eq!(document_target.apply_encoded(&encoded).unwrap(), effect);
        assert_eq!(document_target.scene(), &scene);

        // Declared reset snapshot above MAX_RESET_SNAPSHOT_BYTES is rejected
        // before any payload allocation.
        let mut crafted = Vec::new();
        crafted.extend_from_slice(&LOCATION_OP_MAGIC);
        crafted.extend_from_slice(&LOCATION_OP_VERSION.to_le_bytes());
        crafted.push(TAG_RESET_SCENE);
        crafted.extend_from_slice(&5_u32.to_le_bytes());
        crafted.push(ResetReason::HostGenerate.code());
        crafted.extend_from_slice(
            &u32::try_from(MAX_RESET_SNAPSHOT_BYTES + 1)
                .unwrap()
                .to_le_bytes(),
        );
        assert!(matches!(
            decode(&crafted),
            Err(LocationOpError::LimitExceeded(_))
        ));
        crafted[11] = ResetReason::HostGenerate.code();
        crafted[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            decode(&crafted),
            Err(LocationOpError::LimitExceeded(_))
        ));
    }

    #[test]
    fn large_location_collab_join_and_interactive_limits() {
        let initial_scene = large_scene("collab", 320);
        let initial_snapshot = scene_snapshot(&initial_scene).into_bytes();
        assert!(initial_snapshot.len() > 48 * 1024);
        let initial_doc = LocationDocument::new(initial_scene.clone()).unwrap();
        let net = InMemoryNetwork::new();
        let mut host = CollabHost::new(
            net.endpoint(0).unwrap(),
            initial_doc,
            CollabHostConfig::default(),
        )
        .unwrap();
        let host_addr = host.local_addr().unwrap();
        let mut first = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
        let mut second = setup_client(&net, host_addr, "bob", PeerRole::Editor, 0);
        pump(&mut host, &mut [&mut first, &mut second], 0);
        assert!(first.is_connected());
        assert!(second.is_connected());
        assert_eq!(first.snapshot().unwrap(), initial_snapshot);
        assert_eq!(second.snapshot().unwrap(), initial_snapshot);
        assert_eq!(host.revision(), Revision::ZERO);

        let first_object_id = initial_scene.objects[0].id.clone();
        let transform = encode(&transform_op(&first_object_id)).unwrap();
        first.send_edit(&transform, 10).unwrap();
        pump(&mut host, &mut [&mut first, &mut second], 10);
        assert_eq!(host.revision(), Revision(1));
        assert_eq!(first.revision(), Revision(1));
        assert_eq!(second.revision(), Revision(1));
        assert_eq!(
            host.document()
                .scene()
                .object(&first_object_id)
                .unwrap()
                .transform,
            new_motor()
        );
        assert_eq!(first.snapshot().unwrap(), host.snapshot());
        assert_eq!(second.snapshot().unwrap(), host.snapshot());

        let large_replacement_scene = large_scene("repl", 320);
        let large_reset = reset_op(ResetReason::HostPreset, &large_replacement_scene);
        let large_reset_bytes = encode(&large_reset).unwrap();
        assert!(large_reset_bytes.len() > crate::collab::MAX_OP_BYTES);
        assert!(large_reset_bytes.len() <= MAX_LOCATION_OP_BYTES);
        assert_eq!(
            LocationDocument::validate_op(host.document(), &large_reset_bytes, PeerRole::Editor)
                .unwrap_err(),
            "host-only".to_owned()
        );
        assert!(matches!(
            first.send_edit(&large_reset_bytes, 12),
            Err(CollabError::LimitExceeded(_))
        ));
        let before_local = host.snapshot();
        assert!(matches!(
            host.apply_local_edit(&large_reset_bytes, 12),
            Err(CollabError::LimitExceeded(_))
        ));
        assert_eq!(host.revision(), Revision(1));
        assert_eq!(host.snapshot(), before_local);
    }

    #[test]
    fn large_location_replace_leases_and_host_reset_commit() {
        let initial_scene = large_scene("collab", 320);
        let initial_doc = LocationDocument::new(initial_scene.clone()).unwrap();
        let net = InMemoryNetwork::new();
        let mut host = CollabHost::new(
            net.endpoint(0).unwrap(),
            initial_doc,
            CollabHostConfig::default(),
        )
        .unwrap();
        let host_addr = host.local_addr().unwrap();
        let mut first = setup_client(&net, host_addr, "alice", PeerRole::Editor, 0);
        let mut second = setup_client(&net, host_addr, "bob", PeerRole::Editor, 0);
        pump(&mut host, &mut [&mut first, &mut second], 0);

        let first_object_id = initial_scene.objects[0].id.clone();
        let first_id = first.peer_id().unwrap();
        first.request_lease(&first_object_id, 5_000, 15).unwrap();
        pump(&mut host, &mut [&mut first, &mut second], 15);
        assert_eq!(host.lease_holder(&first_object_id, 15), Some(first_id));

        let large_replacement_scene = large_scene("repl", 320);
        let replacement_snapshot = scene_snapshot(&large_replacement_scene).into_bytes();
        let replacement_doc = LocationDocument::new(large_replacement_scene.clone()).unwrap();
        let revision = host.replace_document(replacement_doc, 20).unwrap();
        assert_eq!(revision, Revision(1));
        let mut ev_first = Vec::new();
        let mut ev_second = Vec::new();
        for _ in 0..8 {
            let _ = host.poll(20).unwrap();
            ev_first.extend(first.poll(20).unwrap());
            ev_second.extend(second.poll(20).unwrap());
            let _ = host.poll(20).unwrap();
        }
        assert!(host.leases(20).is_empty());
        for (client, events) in [(&first, &ev_first), (&second, &ev_second)] {
            assert!(events.iter().any(|event| matches!(
                event,
                ClientEvent::LeaseReleased { key } if key == &first_object_id
            )));
            assert!(events.iter().any(|event| matches!(
                event,
                ClientEvent::Resynced { revision } if *revision == Revision(1)
            )));
            assert_eq!(client.revision(), Revision(1));
            assert_eq!(client.snapshot().unwrap(), replacement_snapshot);
            assert!(client.leases().is_empty());
        }
        assert_eq!(host.snapshot(), replacement_snapshot);

        let replacement_first_id = large_replacement_scene.objects[0].id.clone();
        second
            .send_edit(&encode(&transform_op(&replacement_first_id)).unwrap(), 30)
            .unwrap();
        pump(&mut host, &mut [&mut first, &mut second], 30);
        assert_eq!(host.revision(), Revision(2));
        assert_eq!(first.revision(), Revision(2));
        assert_eq!(second.revision(), Revision(2));
        assert_eq!(
            host.document()
                .scene()
                .object(&replacement_first_id)
                .unwrap()
                .transform,
            new_motor()
        );

        let small_scene = replacement_scene();
        let small_reset = reset_op(ResetReason::HostSeed, &small_scene);
        let small_reset_bytes = encode(&small_reset).unwrap();
        assert!(small_reset_bytes.len() <= crate::collab::MAX_OP_BYTES);
        let revision = host.apply_local_edit(&small_reset_bytes, 40).unwrap();
        assert_eq!(revision, Revision(3));
        pump(&mut host, &mut [&mut first, &mut second], 40);
        assert_eq!(host.revision(), Revision(3));
        assert_eq!(first.revision(), Revision(3));
        assert_eq!(second.revision(), Revision(3));
        assert_eq!(host.document().scene(), &small_scene);
        assert_eq!(first.document().unwrap().scene(), &small_scene);
        assert_eq!(second.document().unwrap().scene(), &small_scene);
    }
}
