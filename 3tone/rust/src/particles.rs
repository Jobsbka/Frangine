//! Deterministic CPU particle simulation on PGA3D motors.
//!
//! This module provides a production-grade, dependency-free particle
//! system for effects such as sparks, smoke, magic, and debris. The
//! simulation runs entirely on the CPU in world space, uses a fixed
//! capacity pool allocated once at construction, and performs no heap
//! allocations, string operations, or hash-map operations inside
//! [`ParticleSystem::update`]. It is intended as the CPU reference and
//! headless-testable core; GPU instancing and billboard rendering are
//! separate increments that consume [`ParticleSystem::particles`] or
//! [`ParticleSystem::fill_render_instances`].
//!
//! # Spaces and emitter pose
//!
//! Simulation state ([`Particle::position`] and [`Particle::velocity`])
//! is stored in world space. The emitter pose is a [`Motor`] (a unit
//! even PGA3D versor: rotation plus translation). At spawn time a local
//! jitter offset is moved into world space with
//! [`Motor::apply_point`], and a local cone direction is rotated into
//! world space with [`Motor::transform_direction`] (translation does not
//! affect directions). No `Quaternion` or `Matrix4` math path is used.
//! Changing the pose with [`ParticleSystem::set_emitter_pose`] only
//! affects particles spawned afterwards; existing particles keep their
//! world-space state.
//!
//! # Integration
//!
//! [`ParticleSystem::update`] advances the simulation with semi-implicit
//! (symplectic) Euler integration, applied in this exact order:
//!
//! 1. Validate `dt` (finite and `>= 0`) before touching any state.
//! 2. Integrate every alive particle in pool index order:
//!    `v += (gravity - drag * v) * dt`, then `p += v * dt`, then
//!    `age += dt`. Size, color, and rotation are re-evaluated from the
//!    clamped life fraction `t = clamp(age / lifetime, 0, 1)`.
//!    A particle whose age reaches its lifetime becomes dead and its
//!    slot is available for reuse.
//! 3. Accumulate `emit_rate * dt` in a fractional accumulator and spawn
//!    the whole particles it produced, scanning for free slots from a
//!    deterministic cursor (wrapping around the pool). Newly spawned
//!    particles start with `age == 0` and are not integrated until the
//!    next update.
//!
//! The random number generator is used only while spawning, never while
//! integrating, so a fixed step sequence is bit-for-bit reproducible.
//! There is no wall-clock input (`Instant::now` is never used).
//!
//! # Determinism
//!
//! Given the same [`ParticleConfig`] (including `seed`), the same
//! emitter pose, and the same sequence of `dt` values, every particle
//! field is bit-for-bit identical across runs and platforms that use
//! IEEE-754 `f32` arithmetic. [`ParticleSystem::reset`] restores the
//! initial state (all particles dead, RNG rewound to `seed`,
//! accumulator and counters cleared) while keeping the configuration
//! and the current emitter pose, so the first frame after a reset is
//! identical to the first frame of a fresh system with the same pose.
//!
//! # Limits
//!
//! The pool capacity is bounded by [`MAX_PARTICLES`] (`65_536`). This is
//! an initial production limit, not an architectural ceiling: raising
//! it only requires changing the constant, because the pool is a flat
//! `Vec<Particle>` and all hot-path buffers are fixed-size. Overflow
//! never grows the pool and never panics: spawn attempts beyond the
//! free slots are counted as dropped in [`UpdateStats::dropped`] and in
//! [`ParticleSystem::total_dropped`].
//!
//! # Errors
//!
//! All fallible operations return [`ParticleError`] and leave the
//! system unchanged on validation failure. Library code never panics,
//! unwraps, or uses `unsafe`.

use std::collections::BTreeMap;
use std::fmt;

use crate::ga::{GaError, Motor};
use crate::ogon::{OgonDocument, OgonError, OgonNode, OgonValue};

/// Maximum number of particles in a single [`ParticleSystem`] pool.
///
/// This is the initial bounded limit (`65_536` particles). It is not an
/// architectural ceiling: the pool is a flat array and the limit can be
/// raised together with memory budgets for larger effects.
pub const MAX_PARTICLES: usize = 65_536;

/// Default pool capacity used by [`ParticleConfig::default`].
pub const DEFAULT_CAPACITY: usize = 1024;

/// Tolerance for the unit-motor check in [`ParticleSystem::set_emitter_pose`].
const POSE_TOLERANCE: f32 = 1.0e-3;

/// Typed errors returned by particle configuration and simulation calls.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ParticleError {
    /// `capacity` is zero or exceeds [`MAX_PARTICLES`].
    InvalidCapacity,
    /// `emit_rate` is negative or non-finite.
    InvalidRate,
    /// `lifetime_range` is not finite, not positive, or `min > max`.
    InvalidLifetime,
    /// `speed_range` is not finite, negative, or `min > max`.
    InvalidSpeed,
    /// `direction` is non-finite or zero-length.
    InvalidDirection,
    /// `cone_angle_degrees` is non-finite or outside `0..=180`.
    InvalidConeAngle,
    /// `position_jitter` has a negative or non-finite component.
    InvalidJitter,
    /// `gravity` has a non-finite component.
    InvalidGravity,
    /// `drag` is negative or non-finite.
    InvalidDrag,
    /// `size_start` or `size_end` is negative or non-finite.
    InvalidSize,
    /// `color_start` or `color_end` has a non-finite component.
    InvalidColor,
    /// `rotation_range` or `angular_velocity_range` is non-finite or
    /// `min > max`.
    InvalidRotation,
    /// `dt` passed to [`ParticleSystem::update`] is NaN, infinite, or
    /// negative.
    NonFiniteDelta,
    /// A spawn request or a render-instance output exceeds the available
    /// capacity. Spawning reports overflow through dropped counters
    /// instead of this error; the error is used by
    /// [`ParticleSystem::fill_render_instances`] when the output slice
    /// is smaller than the alive count.
    CapacityExceeded,
    /// The emitter pose is not a finite unit motor, or applying it to a
    /// spawn point/direction failed.
    InvalidPose,
    /// Reserved for future configuration-level failures that do not fit
    /// a more specific variant.
    InvalidConfig,
    /// OGON/JSON input has invalid syntax, unsupported version, or wrong
    /// document shape for the requested VFX type.
    InvalidOgon,
    /// OGON field is missing, duplicated, unknown, has wrong type, or
    /// contains an invalid/out-of-range value.
    InvalidOgonValue,
    /// OGON value exceeds a structural or numeric limit.
    InvalidOgonLimit,
    /// Preset name is empty or contains unsupported characters.
    InvalidPresetName,
    /// Preset with the same name already exists in the library.
    DuplicatePreset,
    /// Preset was not found in the library.
    PresetNotFound,
    /// Snapshot is invalid, inconsistent, or cannot be restored.
    InvalidSnapshot,
}

impl fmt::Display for ParticleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCapacity => {
                write!(
                    f,
                    "вместимость системы частиц (capacity) должна быть в диапазоне 1..={MAX_PARTICLES}"
                )
            }
            Self::InvalidRate => {
                f.write_str("скорость эмиссии (emit_rate) должна быть конечной и >= 0")
            }
            Self::InvalidLifetime => f.write_str(
                "диапазон времени жизни (lifetime_range) должен быть конечным, > 0, и min <= max",
            ),
            Self::InvalidSpeed => f.write_str(
                "диапазон скорости (speed_range) должен быть конечным, >= 0, и min <= max",
            ),
            Self::InvalidDirection => {
                f.write_str("направление (direction) должно быть конечным и ненулевым")
            }
            Self::InvalidConeAngle => f.write_str(
                "угол конуса (cone_angle_degrees) должен быть конечным и в диапазоне 0..=180",
            ),
            Self::InvalidJitter => f.write_str(
                "компоненты разброса позиции (position_jitter) должны быть конечными и >= 0",
            ),
            Self::InvalidGravity => {
                f.write_str("компоненты гравитации (gravity) должны быть конечными")
            }
            Self::InvalidDrag => f.write_str("сопротивление (drag) должно быть конечным и >= 0"),
            Self::InvalidSize => {
                f.write_str("размеры size_start и size_end должны быть конечными и >= 0")
            }
            Self::InvalidColor => f.write_str("компоненты цвета (color) должны быть конечными"),
            Self::InvalidRotation => {
                f.write_str("диапазоны вращения (rotation) должны быть конечными и min <= max")
            }
            Self::NonFiniteDelta => f.write_str("шаг времени (dt) должен быть конечным и >= 0"),
            Self::CapacityExceeded => {
                f.write_str("запрошенный вывод превышает вместимость системы частиц")
            }
            Self::InvalidPose => {
                f.write_str("поза эмиттера (emitter pose) должна быть конечным единичным мотором")
            }
            Self::InvalidConfig => f.write_str("недопустимая конфигурация системы частиц"),
            Self::InvalidOgon => f.write_str("некорректный OGON/JSON формат данных VFX частиц"),
            Self::InvalidOgonValue => {
                f.write_str("некорректное или отсутствующее значение поля OGON данных VFX частиц")
            }
            Self::InvalidOgonLimit => {
                f.write_str("превышен лимит или размер OGON данных VFX частиц")
            }
            Self::InvalidPresetName => f.write_str("некорректное имя пресета VFX частиц"),
            Self::DuplicatePreset => f.write_str("пресет VFX частиц с таким именем уже существует"),
            Self::PresetNotFound => f.write_str("пресет VFX частиц не найден"),
            Self::InvalidSnapshot => f.write_str("некорректный снимок состояния системы частиц"),
        }
    }
}

impl std::error::Error for ParticleError {}

/// Emitter configuration for a [`ParticleSystem`].
///
/// All fields are validated by [`ParticleConfig::validate`]; the
/// constructor [`ParticleSystem::new`] rejects invalid configurations
/// without allocating a pool. Ranges are inclusive `[min, max]` pairs.
/// Colors are validated for finiteness only; components outside `0..=1`
/// are clamped into `0..=1` when a particle is spawned or its color is
/// re-evaluated, so out-of-range finite colors are accepted and clamped
/// rather than rejected.
#[derive(Clone, Debug, PartialEq)]
pub struct ParticleConfig {
    /// Pool capacity in `1..=MAX_PARTICLES`.
    pub capacity: usize,
    /// Continuous emission rate in particles per second (finite, `>= 0`).
    pub emit_rate: f32,
    /// Configured burst size used by [`ParticleSystem::burst`]. Any
    /// `u32` is valid; values larger than the free pool slots are
    /// partially dropped and counted in the dropped statistics.
    pub burst_count: u32,
    /// Inclusive lifetime range in seconds (finite, `> 0`, `min <= max`).
    pub lifetime_range: [f32; 2],
    /// Inclusive initial speed range in metres per second
    /// (finite, `>= 0`, `min <= max`).
    pub speed_range: [f32; 2],
    /// Local emission direction (finite, non-zero; normalised at spawn).
    pub direction: [f32; 3],
    /// Full cone angle in degrees (`0..=180`). `0` emits exactly along
    /// `direction`; `180` emits into the hemisphere around `direction`.
    pub cone_angle_degrees: f32,
    /// Per-axis spawn jitter radii in metres (finite, `>= 0`). The local
    /// spawn offset is uniform in the box `[-jitter, +jitter]` per axis.
    pub position_jitter: [f32; 3],
    /// Constant acceleration in metres per second squared (finite).
    pub gravity: [f32; 3],
    /// Linear drag coefficient in `1/s` (finite, `>= 0`). The velocity
    /// update is `v += (gravity - drag * v) * dt`.
    pub drag: f32,
    /// Particle size at birth (finite, `>= 0`).
    pub size_start: f32,
    /// Particle size at the end of life (finite, `>= 0`).
    pub size_end: f32,
    /// RGBA color at birth (finite; clamped to `0..=1` at spawn).
    pub color_start: [f32; 4],
    /// RGBA color at the end of life (finite; clamped to `0..=1`).
    pub color_end: [f32; 4],
    /// Inclusive initial rotation range in radians (finite, `min <= max`).
    pub rotation_range: [f32; 2],
    /// Inclusive angular velocity range in radians per second
    /// (finite, `min <= max`).
    pub angular_velocity_range: [f32; 2],
    /// Deterministic RNG seed. `0` is allowed.
    pub seed: u64,
}

impl Default for ParticleConfig {
    /// Returns a valid default configuration: capacity
    /// [`DEFAULT_CAPACITY`], no continuous emission, upward emission
    /// with a 30-degree cone, gravity `-9.81` on `Y`, and a fading
    /// white-to-transparent color curve.
    fn default() -> Self {
        Self {
            capacity: DEFAULT_CAPACITY,
            emit_rate: 0.0,
            burst_count: 32,
            lifetime_range: [0.5, 2.0],
            speed_range: [1.0, 3.0],
            direction: [0.0, 1.0, 0.0],
            cone_angle_degrees: 30.0,
            position_jitter: [0.1, 0.1, 0.1],
            gravity: [0.0, -9.81, 0.0],
            drag: 0.0,
            size_start: 0.1,
            size_end: 0.0,
            color_start: [1.0, 1.0, 1.0, 1.0],
            color_end: [1.0, 1.0, 1.0, 0.0],
            rotation_range: [0.0, std::f32::consts::TAU],
            angular_velocity_range: [-1.0, 1.0],
            seed: 0,
        }
    }
}

impl ParticleConfig {
    /// Validate every field, returning the first failure in a fixed
    /// field order (capacity, rate, lifetime, speed, direction, cone,
    /// jitter, gravity, drag, size, color, rotation).
    ///
    /// This method never panics and never allocates.
    pub fn validate(&self) -> Result<(), ParticleError> {
        if self.capacity == 0 || self.capacity > MAX_PARTICLES {
            return Err(ParticleError::InvalidCapacity);
        }
        if !self.emit_rate.is_finite() || self.emit_rate < 0.0 {
            return Err(ParticleError::InvalidRate);
        }
        if !valid_positive_range(self.lifetime_range) {
            return Err(ParticleError::InvalidLifetime);
        }
        if !valid_non_negative_range(self.speed_range) {
            return Err(ParticleError::InvalidSpeed);
        }
        if normalized_direction(&self.direction).is_none() {
            return Err(ParticleError::InvalidDirection);
        }
        if !self.cone_angle_degrees.is_finite()
            || self.cone_angle_degrees < 0.0
            || self.cone_angle_degrees > 180.0
        {
            return Err(ParticleError::InvalidConeAngle);
        }
        if self
            .position_jitter
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err(ParticleError::InvalidJitter);
        }
        if self.gravity.iter().any(|value| !value.is_finite()) {
            return Err(ParticleError::InvalidGravity);
        }
        if !self.drag.is_finite() || self.drag < 0.0 {
            return Err(ParticleError::InvalidDrag);
        }
        if !self.size_start.is_finite()
            || self.size_start < 0.0
            || !self.size_end.is_finite()
            || self.size_end < 0.0
        {
            return Err(ParticleError::InvalidSize);
        }
        if self
            .color_start
            .iter()
            .chain(self.color_end.iter())
            .any(|value| !value.is_finite())
        {
            return Err(ParticleError::InvalidColor);
        }
        if !valid_range(self.rotation_range) || !valid_range(self.angular_velocity_range) {
            return Err(ParticleError::InvalidRotation);
        }
        Ok(())
    }

    /// Return `true` when [`Self::validate`] succeeds.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.validate().is_ok()
    }
}

const VFX_PARTICLE_CONFIG_FORMAT: &str = "3tone.vfx.particle_config";
const VFX_PARTICLE_CONFIG_SCHEMA: i64 = 1;
const VFX_PARTICLE_PRESET_FORMAT: &str = "3tone.vfx.preset";
const VFX_PARTICLE_PRESET_SCHEMA: i64 = 1;
const VFX_PARTICLE_LIBRARY_FORMAT: &str = "3tone.vfx.library";
const VFX_PARTICLE_LIBRARY_SCHEMA: i64 = 1;
const VFX_PARTICLE_SNAPSHOT_FORMAT: &str = "3tone.vfx.particle_snapshot";
const VFX_PARTICLE_SNAPSHOT_SCHEMA: i64 = 1;

fn ogon_reject_json(input: &str) -> Result<(), ParticleError> {
    let trimmed = input.trim_start();
    if trimmed.starts_with("#{") || trimmed.starts_with('{') || trimmed.starts_with('[') {
        return Err(ParticleError::InvalidOgon);
    }
    Ok(())
}

fn ogon_map_err(err: OgonError) -> ParticleError {
    match err {
        OgonError::Limit { .. } => ParticleError::InvalidOgonLimit,
        OgonError::UnsupportedVersion { .. }
        | OgonError::Syntax { .. }
        | OgonError::Serialize { .. } => ParticleError::InvalidOgon,
        OgonError::InvalidValue { .. }
        | OgonError::DuplicateNode { .. }
        | OgonError::DuplicateAttribute { .. }
        | OgonError::DuplicateMetadata { .. }
        | OgonError::DuplicateItem { .. }
        | OgonError::InvalidReference { .. }
        | OgonError::Base64 { .. }
        | OgonError::IncludeNotAllowed { .. }
        | OgonError::IncludeUnsafe { .. }
        | OgonError::IncludeIo { .. }
        | OgonError::IncludeCycle { .. }
        | OgonError::Io { .. }
        | OgonError::Schema { .. }
        | OgonError::Template { .. }
        | OgonError::Graph { .. }
        | OgonError::Stream { .. } => ParticleError::InvalidOgonValue,
    }
}

fn ogon_f32(value: &OgonValue) -> Result<f32, ParticleError> {
    let out = match value {
        OgonValue::Int(v) => *v as f32,
        OgonValue::Float(v) => {
            if !v.is_finite() {
                return Err(ParticleError::InvalidOgonValue);
            }
            let f = *v as f32;
            if !f.is_finite() {
                return Err(ParticleError::InvalidOgonValue);
            }
            f
        }
        _ => return Err(ParticleError::InvalidOgonValue),
    };
    if !out.is_finite() {
        return Err(ParticleError::InvalidOgonValue);
    }
    Ok(out)
}

fn ogon_usize(value: &OgonValue) -> Result<usize, ParticleError> {
    match value {
        OgonValue::Int(v) => {
            if *v < 0 {
                return Err(ParticleError::InvalidOgonValue);
            }
            usize::try_from(*v).map_err(|_| ParticleError::InvalidOgonLimit)
        }
        _ => Err(ParticleError::InvalidOgonValue),
    }
}

fn ogon_u32(value: &OgonValue) -> Result<u32, ParticleError> {
    match value {
        OgonValue::Int(v) => {
            if *v < 0 {
                return Err(ParticleError::InvalidOgonValue);
            }
            u32::try_from(*v).map_err(|_| ParticleError::InvalidOgonLimit)
        }
        _ => Err(ParticleError::InvalidOgonValue),
    }
}

fn ogon_u64(value: &OgonValue) -> Result<u64, ParticleError> {
    match value {
        OgonValue::Int(v) => {
            if *v < 0 {
                return Err(ParticleError::InvalidOgonValue);
            }
            Ok(*v as u64)
        }
        OgonValue::String(text) => {
            if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
                return Err(ParticleError::InvalidOgonValue);
            }
            text.parse::<u64>()
                .map_err(|_| ParticleError::InvalidOgonLimit)
        }
        _ => Err(ParticleError::InvalidOgonValue),
    }
}

fn ogon_u64_value(value: u64) -> OgonValue {
    if i64::try_from(value).is_ok() {
        OgonValue::Int(value as i64)
    } else {
        OgonValue::String(value.to_string())
    }
}

fn ogon_bool(value: &OgonValue) -> Result<bool, ParticleError> {
    match value {
        OgonValue::Bool(v) => Ok(*v),
        _ => Err(ParticleError::InvalidOgonValue),
    }
}

fn ogon_string(value: &OgonValue) -> Result<String, ParticleError> {
    match value {
        OgonValue::String(v) => Ok(v.clone()),
        _ => Err(ParticleError::InvalidOgonValue),
    }
}

fn ogon_array(value: &OgonValue) -> Result<&[OgonValue], ParticleError> {
    match value {
        OgonValue::Array(items) => Ok(items.as_slice()),
        _ => Err(ParticleError::InvalidOgonValue),
    }
}

fn ogon_f32_array<const N: usize>(value: &OgonValue) -> Result<[f32; N], ParticleError> {
    let items = ogon_array(value)?;
    if items.len() != N {
        return Err(ParticleError::InvalidOgonValue);
    }
    let mut out = [0.0f32; N];
    let mut i = 0usize;
    while i < N {
        out[i] = ogon_f32(&items[i])?;
        i += 1;
    }
    Ok(out)
}

fn ogon_f32_array_value<const N: usize>(value: [f32; N]) -> OgonValue {
    let mut items = Vec::with_capacity(N);
    let mut i = 0usize;
    while i < N {
        items.push(OgonValue::Float(f64::from(value[i])));
        i += 1;
    }
    OgonValue::Array(items)
}

fn ogon_required<'a>(node: &'a OgonNode, key: &str) -> Result<&'a OgonValue, ParticleError> {
    node.get_attribute(key)
        .ok_or(ParticleError::InvalidOgonValue)
}

fn ogon_check_schema(
    node: &OgonNode,
    expected_format: &str,
    expected_schema: i64,
) -> Result<(), ParticleError> {
    let format = match ogon_required(node, "format")? {
        OgonValue::String(v) => v.as_str(),
        _ => return Err(ParticleError::InvalidOgonValue),
    };
    if format != expected_format {
        return Err(ParticleError::InvalidOgon);
    }
    let schema = match ogon_required(node, "schema")? {
        OgonValue::Int(v) => *v,
        _ => return Err(ParticleError::InvalidOgonValue),
    };
    if schema != expected_schema {
        return Err(ParticleError::InvalidOgon);
    }
    Ok(())
}

fn ogon_expect_no_unknown(node: &OgonNode, allowed: &[&str]) -> Result<(), ParticleError> {
    for key in node.attributes.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(ParticleError::InvalidOgonValue);
        }
    }
    Ok(())
}

impl ParticleConfig {
    fn to_ogon_node(&self) -> OgonNode {
        let mut node = OgonNode::new("VfxParticleConfig", "config");
        node.attributes.insert(
            "format".to_owned(),
            OgonValue::String(VFX_PARTICLE_CONFIG_FORMAT.to_owned()),
        );
        node.attributes.insert(
            "schema".to_owned(),
            OgonValue::Int(VFX_PARTICLE_CONFIG_SCHEMA),
        );
        node.attributes
            .insert("capacity".to_owned(), OgonValue::Int(self.capacity as i64));
        node.attributes.insert(
            "emit_rate".to_owned(),
            OgonValue::Float(f64::from(self.emit_rate)),
        );
        node.attributes.insert(
            "burst_count".to_owned(),
            OgonValue::Int(i64::from(self.burst_count)),
        );
        node.attributes.insert(
            "lifetime_range".to_owned(),
            ogon_f32_array_value(self.lifetime_range),
        );
        node.attributes.insert(
            "speed_range".to_owned(),
            ogon_f32_array_value(self.speed_range),
        );
        node.attributes
            .insert("direction".to_owned(), ogon_f32_array_value(self.direction));
        node.attributes.insert(
            "cone_angle_degrees".to_owned(),
            OgonValue::Float(f64::from(self.cone_angle_degrees)),
        );
        node.attributes.insert(
            "position_jitter".to_owned(),
            ogon_f32_array_value(self.position_jitter),
        );
        node.attributes
            .insert("gravity".to_owned(), ogon_f32_array_value(self.gravity));
        node.attributes
            .insert("drag".to_owned(), OgonValue::Float(f64::from(self.drag)));
        node.attributes.insert(
            "size_start".to_owned(),
            OgonValue::Float(f64::from(self.size_start)),
        );
        node.attributes.insert(
            "size_end".to_owned(),
            OgonValue::Float(f64::from(self.size_end)),
        );
        node.attributes.insert(
            "color_start".to_owned(),
            ogon_f32_array_value(self.color_start),
        );
        node.attributes
            .insert("color_end".to_owned(), ogon_f32_array_value(self.color_end));
        node.attributes.insert(
            "rotation_range".to_owned(),
            ogon_f32_array_value(self.rotation_range),
        );
        node.attributes.insert(
            "angular_velocity_range".to_owned(),
            ogon_f32_array_value(self.angular_velocity_range),
        );
        node.attributes
            .insert("seed".to_owned(), ogon_u64_value(self.seed));
        node
    }

    /// Serializes this particle configuration into a canonical OGON document.
    pub fn to_ogon_document(&self) -> Result<OgonDocument, ParticleError> {
        self.validate()?;
        let mut document = OgonDocument::new();
        document.metadata.version = Some("1.0".to_owned());
        let mut metadata = std::collections::BTreeMap::new();
        metadata.insert("format".to_owned(), VFX_PARTICLE_CONFIG_FORMAT.to_owned());
        metadata.insert("schema".to_owned(), VFX_PARTICLE_CONFIG_SCHEMA.to_string());
        document.metadata.custom = metadata;
        document.graph.nodes.push(self.to_ogon_node());
        Ok(document)
    }

    /// Serializes this particle configuration into a canonical OGON string.
    pub fn to_ogon_string(&self) -> Result<String, ParticleError> {
        self.to_ogon_document()?.to_ogon().map_err(ogon_map_err)
    }

    fn from_ogon_node(node: &OgonNode) -> Result<Self, ParticleError> {
        const ALLOWED: &[&str] = &[
            "format",
            "schema",
            "capacity",
            "emit_rate",
            "burst_count",
            "lifetime_range",
            "speed_range",
            "direction",
            "cone_angle_degrees",
            "position_jitter",
            "gravity",
            "drag",
            "size_start",
            "size_end",
            "color_start",
            "color_end",
            "rotation_range",
            "angular_velocity_range",
            "seed",
        ];
        if node.id != "config" || !node.tags.is_empty() {
            return Err(ParticleError::InvalidOgon);
        }
        ogon_check_schema(node, VFX_PARTICLE_CONFIG_FORMAT, VFX_PARTICLE_CONFIG_SCHEMA)?;
        ogon_expect_no_unknown(node, ALLOWED)?;
        let config = Self {
            capacity: ogon_usize(ogon_required(node, "capacity")?)?,
            emit_rate: ogon_f32(ogon_required(node, "emit_rate")?)?,
            burst_count: ogon_u32(ogon_required(node, "burst_count")?)?,
            lifetime_range: ogon_f32_array(ogon_required(node, "lifetime_range")?)?,
            speed_range: ogon_f32_array(ogon_required(node, "speed_range")?)?,
            direction: ogon_f32_array(ogon_required(node, "direction")?)?,
            cone_angle_degrees: ogon_f32(ogon_required(node, "cone_angle_degrees")?)?,
            position_jitter: ogon_f32_array(ogon_required(node, "position_jitter")?)?,
            gravity: ogon_f32_array(ogon_required(node, "gravity")?)?,
            drag: ogon_f32(ogon_required(node, "drag")?)?,
            size_start: ogon_f32(ogon_required(node, "size_start")?)?,
            size_end: ogon_f32(ogon_required(node, "size_end")?)?,
            color_start: ogon_f32_array(ogon_required(node, "color_start")?)?,
            color_end: ogon_f32_array(ogon_required(node, "color_end")?)?,
            rotation_range: ogon_f32_array(ogon_required(node, "rotation_range")?)?,
            angular_velocity_range: ogon_f32_array(ogon_required(node, "angular_velocity_range")?)?,
            seed: ogon_u64(ogon_required(node, "seed")?)?,
        };
        config.validate()?;
        Ok(config)
    }

    /// Parses a particle configuration from an OGON document.
    pub fn from_ogon_document(document: &OgonDocument) -> Result<Self, ParticleError> {
        if document.metadata.author.is_some() || document.metadata.description.is_some() {
            return Err(ParticleError::InvalidOgon);
        }
        if let Some(version) = &document.metadata.version {
            if version != "1.0" {
                return Err(ParticleError::InvalidOgon);
            }
        }
        if document.metadata.custom.len() != 2 {
            return Err(ParticleError::InvalidOgon);
        }
        let format = document
            .metadata
            .custom
            .get("format")
            .ok_or(ParticleError::InvalidOgon)?;
        if format != VFX_PARTICLE_CONFIG_FORMAT {
            return Err(ParticleError::InvalidOgon);
        }
        let schema = document
            .metadata
            .custom
            .get("schema")
            .ok_or(ParticleError::InvalidOgon)?;
        if schema != &VFX_PARTICLE_CONFIG_SCHEMA.to_string() {
            return Err(ParticleError::InvalidOgon);
        }
        if document.graph.nodes.len() != 1
            || !document.graph.edges.is_empty()
            || !document.graph.data_blocks.is_empty()
            || !document.graph.tables.is_empty()
            || !document.graph.templates.is_empty()
        {
            return Err(ParticleError::InvalidOgon);
        }
        let node = document
            .graph
            .nodes
            .first()
            .ok_or(ParticleError::InvalidOgon)?;
        if node.type_name != "VfxParticleConfig" {
            return Err(ParticleError::InvalidOgon);
        }
        Self::from_ogon_node(node)
    }

    /// Parses a particle configuration from an OGON string.
    pub fn from_ogon_string(input: &str) -> Result<Self, ParticleError> {
        ogon_reject_json(input)?;
        let document = OgonDocument::parse(input).map_err(ogon_map_err)?;
        Self::from_ogon_document(&document)
    }
}

fn validate_preset_name(name: &str) -> Result<(), ParticleError> {
    if name.is_empty() {
        return Err(ParticleError::InvalidPresetName);
    }
    let ok = name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
    if !ok {
        return Err(ParticleError::InvalidPresetName);
    }
    Ok(())
}

/// Named particle preset with a validated configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct ParticlePreset {
    /// Stable preset name (ASCII letters/digits/`_`/`-`, non-empty).
    pub name: String,
    /// Optional human-readable description.
    pub description: Option<String>,
    /// Particle configuration used by this preset.
    pub config: ParticleConfig,
}

impl ParticlePreset {
    /// Creates a validated particle preset.
    pub fn new(
        name: impl Into<String>,
        description: Option<String>,
        config: ParticleConfig,
    ) -> Result<Self, ParticleError> {
        let name = name.into();
        validate_preset_name(&name)?;
        if let Some(desc) = &description {
            if desc.chars().any(|c| c == '\0') {
                return Err(ParticleError::InvalidOgonValue);
            }
        }
        config.validate()?;
        Ok(Self {
            name,
            description,
            config,
        })
    }

    fn to_ogon_node(&self) -> OgonNode {
        let mut node = OgonNode::new("VfxParticlePreset", "preset");
        node.attributes.insert(
            "format".to_owned(),
            OgonValue::String(VFX_PARTICLE_PRESET_FORMAT.to_owned()),
        );
        node.attributes.insert(
            "schema".to_owned(),
            OgonValue::Int(VFX_PARTICLE_PRESET_SCHEMA),
        );
        node.attributes
            .insert("name".to_owned(), OgonValue::String(self.name.clone()));
        if let Some(desc) = &self.description {
            node.attributes
                .insert("description".to_owned(), OgonValue::String(desc.clone()));
        }
        node.attributes.insert(
            "config".to_owned(),
            OgonValue::Object(config_to_ogon_object(&self.config)),
        );
        node
    }

    /// Serializes this preset into a canonical OGON document.
    pub fn to_ogon_document(&self) -> Result<OgonDocument, ParticleError> {
        validate_preset_name(&self.name)?;
        self.config.validate()?;
        let mut document = OgonDocument::new();
        document.metadata.version = Some("1.0".to_owned());
        let mut metadata = std::collections::BTreeMap::new();
        metadata.insert("format".to_owned(), VFX_PARTICLE_PRESET_FORMAT.to_owned());
        metadata.insert("schema".to_owned(), VFX_PARTICLE_PRESET_SCHEMA.to_string());
        document.metadata.custom = metadata;
        document.graph.nodes.push(self.to_ogon_node());
        Ok(document)
    }

    /// Serializes this preset into a canonical OGON string.
    pub fn to_ogon_string(&self) -> Result<String, ParticleError> {
        self.to_ogon_document()?.to_ogon().map_err(ogon_map_err)
    }

    /// Parses a preset from an OGON document.
    pub fn from_ogon_document(document: &OgonDocument) -> Result<Self, ParticleError> {
        const ALLOWED: &[&str] = &["format", "schema", "name", "description", "config"];
        if document.metadata.author.is_some() || document.metadata.description.is_some() {
            return Err(ParticleError::InvalidOgon);
        }
        if let Some(version) = &document.metadata.version {
            if version != "1.0" {
                return Err(ParticleError::InvalidOgon);
            }
        }
        if document.metadata.custom.len() != 2 {
            return Err(ParticleError::InvalidOgon);
        }
        let format = document
            .metadata
            .custom
            .get("format")
            .ok_or(ParticleError::InvalidOgon)?;
        if format != VFX_PARTICLE_PRESET_FORMAT {
            return Err(ParticleError::InvalidOgon);
        }
        let schema = document
            .metadata
            .custom
            .get("schema")
            .ok_or(ParticleError::InvalidOgon)?;
        if schema != &VFX_PARTICLE_PRESET_SCHEMA.to_string() {
            return Err(ParticleError::InvalidOgon);
        }
        if document.graph.nodes.len() != 1
            || !document.graph.edges.is_empty()
            || !document.graph.data_blocks.is_empty()
            || !document.graph.tables.is_empty()
            || !document.graph.templates.is_empty()
        {
            return Err(ParticleError::InvalidOgon);
        }
        let node = document
            .graph
            .nodes
            .first()
            .ok_or(ParticleError::InvalidOgon)?;
        if node.type_name != "VfxParticlePreset" || node.id != "preset" || !node.tags.is_empty() {
            return Err(ParticleError::InvalidOgon);
        }
        ogon_check_schema(node, VFX_PARTICLE_PRESET_FORMAT, VFX_PARTICLE_PRESET_SCHEMA)?;
        ogon_expect_no_unknown(node, ALLOWED)?;
        let name = ogon_string(ogon_required(node, "name")?)?;
        validate_preset_name(&name)?;
        let description = match node.get_attribute("description") {
            Some(value) => Some(ogon_string(value)?),
            None => None,
        };
        let config_value = ogon_required(node, "config")?;
        let config = config_from_ogon_object(config_value)?;
        Ok(Self {
            name,
            description,
            config,
        })
    }

    /// Parses a preset from an OGON string.
    pub fn from_ogon_string(input: &str) -> Result<Self, ParticleError> {
        ogon_reject_json(input)?;
        let document = OgonDocument::parse(input).map_err(ogon_map_err)?;
        Self::from_ogon_document(&document)
    }
}

fn config_to_ogon_object(config: &ParticleConfig) -> BTreeMap<String, OgonValue> {
    let mut map = BTreeMap::new();
    map.insert(
        "capacity".to_owned(),
        OgonValue::Int(config.capacity as i64),
    );
    map.insert(
        "emit_rate".to_owned(),
        OgonValue::Float(f64::from(config.emit_rate)),
    );
    map.insert(
        "burst_count".to_owned(),
        OgonValue::Int(i64::from(config.burst_count)),
    );
    map.insert(
        "lifetime_range".to_owned(),
        ogon_f32_array_value(config.lifetime_range),
    );
    map.insert(
        "speed_range".to_owned(),
        ogon_f32_array_value(config.speed_range),
    );
    map.insert(
        "direction".to_owned(),
        ogon_f32_array_value(config.direction),
    );
    map.insert(
        "cone_angle_degrees".to_owned(),
        OgonValue::Float(f64::from(config.cone_angle_degrees)),
    );
    map.insert(
        "position_jitter".to_owned(),
        ogon_f32_array_value(config.position_jitter),
    );
    map.insert("gravity".to_owned(), ogon_f32_array_value(config.gravity));
    map.insert("drag".to_owned(), OgonValue::Float(f64::from(config.drag)));
    map.insert(
        "size_start".to_owned(),
        OgonValue::Float(f64::from(config.size_start)),
    );
    map.insert(
        "size_end".to_owned(),
        OgonValue::Float(f64::from(config.size_end)),
    );
    map.insert(
        "color_start".to_owned(),
        ogon_f32_array_value(config.color_start),
    );
    map.insert(
        "color_end".to_owned(),
        ogon_f32_array_value(config.color_end),
    );
    map.insert(
        "rotation_range".to_owned(),
        ogon_f32_array_value(config.rotation_range),
    );
    map.insert(
        "angular_velocity_range".to_owned(),
        ogon_f32_array_value(config.angular_velocity_range),
    );
    map.insert("seed".to_owned(), ogon_u64_value(config.seed));
    map
}

fn config_from_ogon_object(value: &OgonValue) -> Result<ParticleConfig, ParticleError> {
    const ALLOWED: &[&str] = &[
        "capacity",
        "emit_rate",
        "burst_count",
        "lifetime_range",
        "speed_range",
        "direction",
        "cone_angle_degrees",
        "position_jitter",
        "gravity",
        "drag",
        "size_start",
        "size_end",
        "color_start",
        "color_end",
        "rotation_range",
        "angular_velocity_range",
        "seed",
    ];
    let OgonValue::Object(map) = value else {
        return Err(ParticleError::InvalidOgonValue);
    };
    for key in map.keys() {
        if !ALLOWED.contains(&key.as_str()) {
            return Err(ParticleError::InvalidOgonValue);
        }
    }
    let get = |name: &str| -> Result<&OgonValue, ParticleError> {
        map.get(name).ok_or(ParticleError::InvalidOgonValue)
    };
    let config = ParticleConfig {
        capacity: ogon_usize(get("capacity")?)?,
        emit_rate: ogon_f32(get("emit_rate")?)?,
        burst_count: ogon_u32(get("burst_count")?)?,
        lifetime_range: ogon_f32_array(get("lifetime_range")?)?,
        speed_range: ogon_f32_array(get("speed_range")?)?,
        direction: ogon_f32_array(get("direction")?)?,
        cone_angle_degrees: ogon_f32(get("cone_angle_degrees")?)?,
        position_jitter: ogon_f32_array(get("position_jitter")?)?,
        gravity: ogon_f32_array(get("gravity")?)?,
        drag: ogon_f32(get("drag")?)?,
        size_start: ogon_f32(get("size_start")?)?,
        size_end: ogon_f32(get("size_end")?)?,
        color_start: ogon_f32_array(get("color_start")?)?,
        color_end: ogon_f32_array(get("color_end")?)?,
        rotation_range: ogon_f32_array(get("rotation_range")?)?,
        angular_velocity_range: ogon_f32_array(get("angular_velocity_range")?)?,
        seed: ogon_u64(get("seed")?)?,
    };
    config.validate()?;
    Ok(config)
}

/// Deterministic library of named particle presets.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ParticlePresetLibrary {
    presets: BTreeMap<String, ParticlePreset>,
}

impl ParticlePresetLibrary {
    /// Creates an empty preset library.
    #[must_use]
    pub fn new() -> Self {
        Self {
            presets: BTreeMap::new(),
        }
    }

    /// Creates a library populated with built-in deterministic VFX presets.
    #[must_use]
    pub fn with_builtins() -> Self {
        let mut library = Self::new();
        // Built-ins are deterministic and validated; ignore should be impossible.
        let _ = library.replace(builtin_fire_preset());
        let _ = library.replace(builtin_smoke_preset());
        let _ = library.replace(builtin_sparks_preset());
        let _ = library.replace(builtin_magic_preset());
        library
    }

    /// Number of presets in the library.
    #[must_use]
    pub fn len(&self) -> usize {
        self.presets.len()
    }

    /// Returns `true` when the library has no presets.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.presets.is_empty()
    }

    /// Returns preset names in deterministic sorted order.
    #[must_use]
    pub fn names(&self) -> Vec<String> {
        self.presets.keys().cloned().collect()
    }

    /// Gets a preset by name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&ParticlePreset> {
        self.presets.get(name)
    }

    /// Adds a new preset; fails if a preset with the same name exists.
    pub fn add(&mut self, preset: ParticlePreset) -> Result<(), ParticleError> {
        validate_preset_name(&preset.name)?;
        preset.config.validate()?;
        if self.presets.contains_key(&preset.name) {
            return Err(ParticleError::DuplicatePreset);
        }
        self.presets.insert(preset.name.clone(), preset);
        Ok(())
    }

    /// Inserts or replaces a preset by name.
    pub fn replace(&mut self, preset: ParticlePreset) -> Result<(), ParticleError> {
        validate_preset_name(&preset.name)?;
        preset.config.validate()?;
        self.presets.insert(preset.name.clone(), preset);
        Ok(())
    }

    /// Removes a preset by name.
    pub fn remove(&mut self, name: &str) -> Result<ParticlePreset, ParticleError> {
        self.presets
            .remove(name)
            .ok_or(ParticleError::PresetNotFound)
    }

    /// Serializes the library into a canonical OGON document.
    pub fn to_ogon_document(&self) -> Result<OgonDocument, ParticleError> {
        let mut document = OgonDocument::new();
        document.metadata.version = Some("1.0".to_owned());
        let mut metadata = std::collections::BTreeMap::new();
        metadata.insert("format".to_owned(), VFX_PARTICLE_LIBRARY_FORMAT.to_owned());
        metadata.insert("schema".to_owned(), VFX_PARTICLE_LIBRARY_SCHEMA.to_string());
        document.metadata.custom = metadata;

        let mut root = OgonNode::new("VfxParticleLibrary", "library");
        root.attributes.insert(
            "format".to_owned(),
            OgonValue::String(VFX_PARTICLE_LIBRARY_FORMAT.to_owned()),
        );
        root.attributes.insert(
            "schema".to_owned(),
            OgonValue::Int(VFX_PARTICLE_LIBRARY_SCHEMA),
        );
        root.attributes.insert(
            "count".to_owned(),
            OgonValue::Int(self.presets.len() as i64),
        );
        document.graph.nodes.push(root);

        for (name, preset) in &self.presets {
            validate_preset_name(name)?;
            preset.config.validate()?;
            let mut node = OgonNode::new("VfxParticlePreset", format!("preset_{name}"));
            node.attributes
                .insert("name".to_owned(), OgonValue::String(preset.name.clone()));
            if let Some(desc) = &preset.description {
                node.attributes
                    .insert("description".to_owned(), OgonValue::String(desc.clone()));
            }
            node.attributes.insert(
                "config".to_owned(),
                OgonValue::Object(config_to_ogon_object(&preset.config)),
            );
            document.graph.nodes.push(node);
        }
        Ok(document)
    }

    /// Serializes the library into a canonical OGON string.
    pub fn to_ogon_string(&self) -> Result<String, ParticleError> {
        self.to_ogon_document()?.to_ogon().map_err(ogon_map_err)
    }

    /// Parses a library from an OGON document.
    pub fn from_ogon_document(document: &OgonDocument) -> Result<Self, ParticleError> {
        const ROOT_ALLOWED: &[&str] = &["format", "schema", "count"];
        const PRESET_ALLOWED: &[&str] = &["name", "description", "config"];
        if document.metadata.author.is_some() || document.metadata.description.is_some() {
            return Err(ParticleError::InvalidOgon);
        }
        if let Some(version) = &document.metadata.version {
            if version != "1.0" {
                return Err(ParticleError::InvalidOgon);
            }
        }
        if document.metadata.custom.len() != 2 {
            return Err(ParticleError::InvalidOgon);
        }
        let format = document
            .metadata
            .custom
            .get("format")
            .ok_or(ParticleError::InvalidOgon)?;
        if format != VFX_PARTICLE_LIBRARY_FORMAT {
            return Err(ParticleError::InvalidOgon);
        }
        let schema = document
            .metadata
            .custom
            .get("schema")
            .ok_or(ParticleError::InvalidOgon)?;
        if schema != &VFX_PARTICLE_LIBRARY_SCHEMA.to_string() {
            return Err(ParticleError::InvalidOgon);
        }
        if document.graph.nodes.is_empty()
            || !document.graph.edges.is_empty()
            || !document.graph.data_blocks.is_empty()
            || !document.graph.tables.is_empty()
            || !document.graph.templates.is_empty()
        {
            return Err(ParticleError::InvalidOgon);
        }
        let root = document
            .graph
            .nodes
            .first()
            .ok_or(ParticleError::InvalidOgon)?;
        if root.type_name != "VfxParticleLibrary" || root.id != "library" || !root.tags.is_empty() {
            return Err(ParticleError::InvalidOgon);
        }
        ogon_check_schema(
            root,
            VFX_PARTICLE_LIBRARY_FORMAT,
            VFX_PARTICLE_LIBRARY_SCHEMA,
        )?;
        ogon_expect_no_unknown(root, ROOT_ALLOWED)?;
        let count = ogon_usize(ogon_required(root, "count")?)?;
        if count != document.graph.nodes.len().saturating_sub(1) {
            return Err(ParticleError::InvalidOgonValue);
        }

        let mut library = Self::new();
        for node in document.graph.nodes.iter().skip(1) {
            if node.type_name != "VfxParticlePreset" || !node.tags.is_empty() {
                return Err(ParticleError::InvalidOgon);
            }
            ogon_expect_no_unknown(node, PRESET_ALLOWED)?;
            let name = ogon_string(ogon_required(node, "name")?)?;
            validate_preset_name(&name)?;
            let expected_id = format!("preset_{name}");
            if node.id != expected_id {
                return Err(ParticleError::InvalidOgonValue);
            }
            let description = match node.get_attribute("description") {
                Some(value) => Some(ogon_string(value)?),
                None => None,
            };
            let config = config_from_ogon_object(ogon_required(node, "config")?)?;
            let preset = ParticlePreset {
                name: name.clone(),
                description,
                config,
            };
            if library.presets.contains_key(&name) {
                return Err(ParticleError::DuplicatePreset);
            }
            library.presets.insert(name, preset);
        }
        if library.presets.len() != count {
            return Err(ParticleError::InvalidOgonValue);
        }
        Ok(library)
    }

    /// Parses a library from an OGON string.
    pub fn from_ogon_string(input: &str) -> Result<Self, ParticleError> {
        ogon_reject_json(input)?;
        let document = OgonDocument::parse(input).map_err(ogon_map_err)?;
        Self::from_ogon_document(&document)
    }
}

fn builtin_fire_preset() -> ParticlePreset {
    ParticlePreset {
        name: "fire".to_owned(),
        description: Some("Deterministic upward fire burst with warm fade.".to_owned()),
        config: ParticleConfig {
            capacity: 256,
            emit_rate: 80.0,
            burst_count: 24,
            lifetime_range: [0.4, 1.2],
            speed_range: [0.6, 2.2],
            direction: [0.0, 1.0, 0.0],
            cone_angle_degrees: 18.0,
            position_jitter: [0.08, 0.02, 0.08],
            gravity: [0.0, 1.2, 0.0],
            drag: 0.35,
            size_start: 0.18,
            size_end: 0.02,
            color_start: [1.0, 0.75, 0.2, 1.0],
            color_end: [0.8, 0.15, 0.02, 0.0],
            rotation_range: [0.0, std::f32::consts::TAU],
            angular_velocity_range: [-1.5, 1.5],
            seed: 101,
        },
    }
}

fn builtin_smoke_preset() -> ParticlePreset {
    ParticlePreset {
        name: "smoke".to_owned(),
        description: Some("Deterministic soft smoke plume.".to_owned()),
        config: ParticleConfig {
            capacity: 192,
            emit_rate: 24.0,
            burst_count: 12,
            lifetime_range: [1.5, 3.5],
            speed_range: [0.2, 0.8],
            direction: [0.0, 1.0, 0.0],
            cone_angle_degrees: 25.0,
            position_jitter: [0.1, 0.03, 0.1],
            gravity: [0.0, 0.25, 0.0],
            drag: 0.6,
            size_start: 0.12,
            size_end: 0.7,
            color_start: [0.45, 0.45, 0.45, 0.55],
            color_end: [0.2, 0.2, 0.2, 0.0],
            rotation_range: [0.0, std::f32::consts::TAU],
            angular_velocity_range: [-0.4, 0.4],
            seed: 202,
        },
    }
}

fn builtin_sparks_preset() -> ParticlePreset {
    ParticlePreset {
        name: "sparks".to_owned(),
        description: Some("Deterministic bright sparks burst.".to_owned()),
        config: ParticleConfig {
            capacity: 128,
            emit_rate: 0.0,
            burst_count: 64,
            lifetime_range: [0.2, 0.9],
            speed_range: [2.0, 6.0],
            direction: [0.0, 1.0, 0.0],
            cone_angle_degrees: 55.0,
            position_jitter: [0.02, 0.02, 0.02],
            gravity: [0.0, -9.81, 0.0],
            drag: 0.15,
            size_start: 0.035,
            size_end: 0.0,
            color_start: [1.0, 0.95, 0.6, 1.0],
            color_end: [1.0, 0.35, 0.05, 0.0],
            rotation_range: [0.0, std::f32::consts::TAU],
            angular_velocity_range: [-6.0, 6.0],
            seed: 303,
        },
    }
}

fn builtin_magic_preset() -> ParticlePreset {
    ParticlePreset {
        name: "magic".to_owned(),
        description: Some("Deterministic magical glow particles.".to_owned()),
        config: ParticleConfig {
            capacity: 160,
            emit_rate: 40.0,
            burst_count: 20,
            lifetime_range: [0.8, 1.8],
            speed_range: [0.3, 1.2],
            direction: [0.0, 1.0, 0.0],
            cone_angle_degrees: 70.0,
            position_jitter: [0.12, 0.12, 0.12],
            gravity: [0.0, 0.1, 0.0],
            drag: 0.25,
            size_start: 0.06,
            size_end: 0.01,
            color_start: [0.45, 0.8, 1.0, 1.0],
            color_end: [0.8, 0.35, 1.0, 0.0],
            rotation_range: [0.0, std::f32::consts::TAU],
            angular_velocity_range: [-2.0, 2.0],
            seed: 404,
        },
    }
}
fn valid_range(range: [f32; 2]) -> bool {
    range.iter().all(|value| value.is_finite()) && range[0] <= range[1]
}

fn valid_positive_range(range: [f32; 2]) -> bool {
    valid_range(range) && range[0] > 0.0
}

fn valid_non_negative_range(range: [f32; 2]) -> bool {
    valid_range(range) && range[0] >= 0.0
}

/// Normalise a direction in `f64` and return it as `f32`, or `None`
/// when the direction is non-finite or zero-length.
fn normalized_direction(direction: &[f32; 3]) -> Option<[f32; 3]> {
    if direction.iter().any(|value| !value.is_finite()) {
        return None;
    }
    let length_squared = f64::from(direction[0]) * f64::from(direction[0])
        + f64::from(direction[1]) * f64::from(direction[1])
        + f64::from(direction[2]) * f64::from(direction[2]);
    if length_squared <= 0.0 || !length_squared.is_finite() {
        return None;
    }
    let inverse = 1.0 / length_squared.sqrt();
    let x = f64::from(direction[0]) * inverse;
    let y = f64::from(direction[1]) * inverse;
    let z = f64::from(direction[2]) * inverse;
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return None;
    }
    Some([x as f32, y as f32, z as f32])
}

fn clamp01(value: f32) -> f32 {
    value.clamp(0.0, 1.0)
}

fn lerp(start: f32, end: f32, t: f32) -> f32 {
    start + (end - start) * t
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Deterministic `SplitMix64` random number generator.
///
/// `SplitMix64` is a small, well-distributed 64-bit generator with a
/// single `u64` state. It is chosen because it is trivially
/// reproducible (no platform or library dependence), has no warm-up
/// period, and maps `seed == 0` to a valid stream. The same seed and
/// the same number of draws always produce bit-identical values.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn reset(&mut self, seed: u64) {
        self.state = seed;
    }

    /// Next 64-bit value (`SplitMix64` finaliser over the incremented state).
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Next `f32` uniformly distributed in `[0, 1)`, using the top 24
    /// bits of [`Self::next_u64`] (exactly representable in `f32`).
    fn next_f32(&mut self) -> f32 {
        const SCALE: f32 = 1.0 / 16_777_216.0;
        ((self.next_u64() >> 40) as f32) * SCALE
    }

    /// Uniform sample in `[min, max]`. Always consumes exactly one draw,
    /// even when `min == max`, so the draw sequence depends only on the
    /// number of calls, not on the range values.
    fn range(&mut self, range: [f32; 2]) -> f32 {
        range[0] + (range[1] - range[0]) * self.next_f32()
    }

    /// Uniform direction inside the cone of half-angle `acos(cos_half)`
    /// around the unit `axis`, uniform by solid angle: `cos(theta)` is
    /// uniform in `[cos_half, 1]` and the azimuth is uniform in
    /// `[0, 2*pi)`. Consumes exactly two draws. The orthonormal basis
    /// around `axis` is chosen deterministically from the axis
    /// components, so pole directions (axis parallel to a coordinate
    /// axis) need no special casing beyond the helper-axis choice.
    fn cone_direction(&mut self, axis: [f32; 3], cos_half: f32) -> [f32; 3] {
        let u1 = self.next_f32();
        let u2 = self.next_f32();
        let cos_theta = cos_half + u1 * (1.0 - cos_half);
        let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
        let phi = u2 * std::f32::consts::TAU;
        let (sin_phi, cos_phi) = phi.sin_cos();
        let helper = if axis[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let tangent1 = normalized_direction(&cross(axis, helper)).unwrap_or([0.0, 0.0, 1.0]);
        let tangent2 = cross(axis, tangent1);
        let mut direction = [0.0f32; 3];
        for index in 0..3 {
            direction[index] = axis[index] * cos_theta
                + (tangent1[index] * cos_phi + tangent2[index] * sin_phi) * sin_theta;
        }
        normalized_direction(&direction).unwrap_or(axis)
    }
}

/// A single simulated particle in world space.
///
/// Dead particles (`alive == false`) carry no meaningful state and are
/// reused by later spawns. All fields are public for direct renderer
/// and test access; the simulation maintains these invariants for
/// alive particles: `age >= 0`, `lifetime > 0`, `size >= 0`, color
/// components in `0..=1`, and all values finite (for finite
/// configurations and finite `dt` steps).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Particle {
    /// Whether this slot currently holds a live particle.
    pub alive: bool,
    /// World-space position in metres.
    pub position: [f32; 3],
    /// World-space velocity in metres per second.
    pub velocity: [f32; 3],
    /// Seconds since spawn.
    pub age: f32,
    /// Total lifetime in seconds; the particle dies at `age >= lifetime`.
    pub lifetime: f32,
    /// Current size, interpolated from `size_start` to `size_end`.
    pub size: f32,
    /// Current rotation in radians, advanced by `angular_velocity`.
    pub rotation: f32,
    /// Angular velocity in radians per second.
    pub angular_velocity: f32,
    /// Current RGBA color, interpolated and clamped to `0..=1`.
    pub color: [f32; 4],
}

/// Flat render instance for one alive particle.
///
/// Produced by [`ParticleSystem::fill_render_instances`] for GPU
/// instancing/billboard passes (T-063b). Contains only the fields a
/// billboard shader needs; the full simulation state stays in
/// [`Particle`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ParticleInstance {
    /// World-space position in metres.
    pub position: [f32; 3],
    /// Current particle size.
    pub size: f32,
    /// Current rotation in radians.
    pub rotation: f32,
    /// Current RGBA color in `0..=1`.
    pub color: [f32; 4],
}

/// Per-update statistics returned by [`ParticleSystem::update`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct UpdateStats {
    /// Particles spawned during this update (rate emission).
    pub spawned: usize,
    /// Spawn attempts dropped during this update because the pool was
    /// full. Dropped attempts consume the emission accumulator.
    pub dropped: usize,
    /// Particles that reached their lifetime during this update.
    pub expired: usize,
    /// Alive particles after this update.
    pub alive: usize,
}

/// Deterministic CPU particle system with a fixed-capacity pool.
///
/// The pool is allocated once by [`ParticleSystem::new`] with exactly
/// `config.capacity` slots. [`ParticleSystem::update`],
/// [`ParticleSystem::emit_burst`], and
/// [`ParticleSystem::fill_render_instances`] never allocate.
#[derive(Clone, Debug, PartialEq)]
pub struct ParticleSystem {
    config: ParticleConfig,
    particles: Vec<Particle>,
    rng: Rng,
    emitter_pose: Motor,
    accumulator: f64,
    cursor: usize,
    alive_count: usize,
    total_spawned: usize,
    total_dropped: usize,
    total_expired: usize,
    paused: bool,
}

impl ParticleSystem {
    /// Validate `config` and allocate a pool of exactly
    /// `config.capacity` dead particles.
    ///
    /// This is the only allocating operation of the system. On
    /// validation failure no pool is allocated and the error is
    /// returned.
    pub fn new(config: ParticleConfig) -> Result<Self, ParticleError> {
        config.validate()?;
        let capacity = config.capacity;
        let rng = Rng::new(config.seed);
        Ok(Self {
            config,
            particles: vec![Particle::default(); capacity],
            rng,
            emitter_pose: Motor::identity(),
            accumulator: 0.0,
            cursor: 0,
            alive_count: 0,
            total_spawned: 0,
            total_dropped: 0,
            total_expired: 0,
            paused: false,
        })
    }

    /// Borrow the configuration.
    #[must_use]
    pub fn config(&self) -> &ParticleConfig {
        &self.config
    }

    /// Borrow the whole pool in slot order (dead slots included).
    #[must_use]
    pub fn particles(&self) -> &[Particle] {
        &self.particles
    }

    /// Number of currently alive particles.
    #[must_use]
    pub fn alive_count(&self) -> usize {
        self.alive_count
    }

    /// Pool capacity (always equals `config.capacity`).
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.particles.len()
    }

    /// Current emitter pose.
    #[must_use]
    pub fn emitter_pose(&self) -> Motor {
        self.emitter_pose
    }

    /// Whether the system is paused. A paused system ignores
    /// [`Self::update`] entirely (no integration, no emission).
    #[must_use]
    pub fn paused(&self) -> bool {
        self.paused
    }

    /// Total particles spawned since construction or the last
    /// [`Self::reset`] (both burst and rate emission).
    #[must_use]
    pub fn total_spawned(&self) -> usize {
        self.total_spawned
    }

    /// Total spawn attempts dropped since construction or the last
    /// [`Self::reset`] because the pool was full.
    #[must_use]
    pub fn total_dropped(&self) -> usize {
        self.total_dropped
    }

    /// Total particles that expired since construction or the last
    /// [`Self::reset`].
    #[must_use]
    pub fn total_expired(&self) -> usize {
        self.total_expired
    }

    /// Pause the simulation: [`Self::update`] becomes a no-op that
    /// reports the current alive count.
    pub fn pause(&mut self) {
        self.paused = true;
    }

    /// Resume a paused simulation.
    pub fn resume(&mut self) {
        self.paused = false;
    }

    /// Set the emitter pose used for subsequent spawns.
    ///
    /// The pose must be a finite unit motor; otherwise
    /// [`ParticleError::InvalidPose`] is returned and the previous pose
    /// is kept. Existing particles are unaffected.
    pub fn set_emitter_pose(&mut self, pose: Motor) -> Result<(), ParticleError> {
        validate_pose(&pose)?;
        self.emitter_pose = pose;
        Ok(())
    }

    /// Spawn up to `count` particles immediately (burst emission).
    ///
    /// Returns the number actually spawned. When the pool has fewer
    /// free slots than `count`, the remainder is counted as dropped
    /// (see [`Self::total_dropped`]) instead of returning an error or
    /// growing the pool. `count == 0` always succeeds with `0`.
    pub fn emit_burst(&mut self, count: u32) -> Result<usize, ParticleError> {
        let mut spawned = 0usize;
        let mut index = 0u32;
        while index < count {
            if self.spawn_one()? {
                spawned += 1;
            } else {
                self.total_dropped += 1;
            }
            index += 1;
        }
        Ok(spawned)
    }

    /// Alias for [`Self::emit_burst`].
    pub fn spawn(&mut self, count: u32) -> Result<usize, ParticleError> {
        self.emit_burst(count)
    }

    /// Spawn `config.burst_count` particles immediately.
    ///
    /// Convenience wrapper around [`Self::emit_burst`] using the
    /// configured burst size. Returns the number actually spawned;
    /// overflow beyond the free pool slots is counted as dropped.
    pub fn burst(&mut self) -> Result<usize, ParticleError> {
        let count = self.config.burst_count;
        self.emit_burst(count)
    }

    /// Advance the simulation by `dt` seconds.
    ///
    /// `dt` must be finite and `>= 0`; otherwise
    /// [`ParticleError::NonFiniteDelta`] is returned and the system is
    /// left completely unchanged. When paused, the call is a no-op
    /// that reports the current alive count. Otherwise existing
    /// particles are integrated first (semi-implicit Euler, pool index
    /// order), then rate emission spawns from the fractional
    /// accumulator. This method performs no heap allocations.
    pub fn update(&mut self, dt: f32) -> Result<UpdateStats, ParticleError> {
        if !dt.is_finite() || dt < 0.0 {
            return Err(ParticleError::NonFiniteDelta);
        }
        if self.paused {
            return Ok(UpdateStats {
                spawned: 0,
                dropped: 0,
                expired: 0,
                alive: self.alive_count,
            });
        }
        let gravity = self.config.gravity;
        let drag = self.config.drag;
        let size_start = self.config.size_start;
        let size_end = self.config.size_end;
        let color_start = self.config.color_start;
        let color_end = self.config.color_end;
        let mut expired = 0usize;
        for particle in &mut self.particles {
            if !particle.alive {
                continue;
            }
            for axis in 0..3 {
                particle.velocity[axis] += (gravity[axis] - drag * particle.velocity[axis]) * dt;
            }
            for axis in 0..3 {
                particle.position[axis] += particle.velocity[axis] * dt;
            }
            particle.age += dt;
            particle.rotation += particle.angular_velocity * dt;
            if particle.age >= particle.lifetime {
                particle.alive = false;
                expired += 1;
                continue;
            }
            let t = if particle.lifetime > 0.0 {
                clamp01(particle.age / particle.lifetime)
            } else {
                1.0
            };
            particle.size = lerp(size_start, size_end, t);
            for channel in 0..4 {
                particle.color[channel] =
                    clamp01(lerp(color_start[channel], color_end[channel], t));
            }
        }
        self.alive_count -= expired;
        self.total_expired += expired;

        let mut spawned = 0usize;
        let mut dropped = 0usize;
        if dt > 0.0 && self.config.emit_rate > 0.0 {
            self.accumulator += f64::from(self.config.emit_rate) * f64::from(dt);
            let desired = self.accumulator.floor();
            if desired > 0.0 {
                self.accumulator -= desired;
                let capacity = self.capacity() as f64;
                let attempts = if desired > capacity {
                    capacity
                } else {
                    desired
                } as usize;
                let mut index = 0usize;
                while index < attempts {
                    if self.spawn_one()? {
                        spawned += 1;
                    } else {
                        dropped += 1;
                    }
                    index += 1;
                }
                if desired > capacity {
                    let extra = desired - capacity;
                    dropped += if extra >= usize::MAX as f64 {
                        usize::MAX
                    } else {
                        extra as usize
                    };
                }
            }
        }
        self.total_dropped += dropped;
        Ok(UpdateStats {
            spawned,
            dropped,
            expired,
            alive: self.alive_count,
        })
    }

    /// Reset to the initial state: all particles dead, RNG rewound to
    /// `config.seed`, emission accumulator and counters cleared, pause
    /// cleared. The configuration and the current emitter pose are
    /// kept, so the first frame after a reset matches the first frame
    /// of a fresh system given the same pose.
    pub fn reset(&mut self) {
        for particle in &mut self.particles {
            *particle = Particle::default();
        }
        self.rng.reset(self.config.seed);
        self.accumulator = 0.0;
        self.cursor = 0;
        self.alive_count = 0;
        self.total_spawned = 0;
        self.total_dropped = 0;
        self.total_expired = 0;
        self.paused = false;
    }

    /// Copy alive particles, in pool index order, into `out` as render
    /// instances.
    ///
    /// Returns the number of instances written (always the alive
    /// count). If `out` is smaller than the alive count,
    /// [`ParticleError::CapacityExceeded`] is returned and `out` is
    /// left unchanged. This method never allocates.
    pub fn fill_render_instances(
        &self,
        out: &mut [ParticleInstance],
    ) -> Result<usize, ParticleError> {
        if out.len() < self.alive_count {
            return Err(ParticleError::CapacityExceeded);
        }
        let mut written = 0usize;
        for particle in &self.particles {
            if !particle.alive {
                continue;
            }
            if let Some(slot) = out.get_mut(written) {
                *slot = ParticleInstance {
                    position: particle.position,
                    size: particle.size,
                    rotation: particle.rotation,
                    color: particle.color,
                };
                written += 1;
            }
        }
        Ok(written)
    }

    /// Spawn one particle into the next free slot found from the
    /// cursor. Returns `false` when the pool is full (the caller
    /// counts the drop). RNG draws happen only on success, in a fixed
    /// order: jitter (3), cone (2), speed, lifetime, rotation,
    /// angular velocity.
    fn spawn_one(&mut self) -> Result<bool, ParticleError> {
        let capacity = self.particles.len();
        if capacity == 0 {
            return Ok(false);
        }
        let mut slot = None;
        let mut offset = 0usize;
        while offset < capacity {
            let index = (self.cursor + offset) % capacity;
            if let Some(particle) = self.particles.get(index) {
                if !particle.alive {
                    slot = Some(index);
                    break;
                }
            }
            offset += 1;
        }
        let Some(index) = slot else {
            return Ok(false);
        };
        let jitter = self.config.position_jitter;
        let local_position = [
            (self.rng.next_f32() * 2.0 - 1.0) * jitter[0],
            (self.rng.next_f32() * 2.0 - 1.0) * jitter[1],
            (self.rng.next_f32() * 2.0 - 1.0) * jitter[2],
        ];
        let position = self
            .emitter_pose
            .apply_point(local_position)
            .map_err(|_| ParticleError::InvalidPose)?;
        let axis =
            normalized_direction(&self.config.direction).ok_or(ParticleError::InvalidDirection)?;
        let half_angle =
            f64::from(self.config.cone_angle_degrees) * 0.5 * std::f64::consts::PI / 180.0;
        let cos_half = half_angle.cos() as f32;
        let local_direction = self.rng.cone_direction(axis, cos_half);
        let world_direction = self
            .emitter_pose
            .transform_direction(local_direction)
            .map_err(|_| ParticleError::InvalidPose)?;
        let speed = self.rng.range(self.config.speed_range);
        let lifetime = self.rng.range(self.config.lifetime_range);
        let rotation = self.rng.range(self.config.rotation_range);
        let angular_velocity = self.rng.range(self.config.angular_velocity_range);
        let particle = Particle {
            alive: true,
            position,
            velocity: [
                world_direction[0] * speed,
                world_direction[1] * speed,
                world_direction[2] * speed,
            ],
            age: 0.0,
            lifetime,
            size: self.config.size_start,
            rotation,
            angular_velocity,
            color: [
                clamp01(self.config.color_start[0]),
                clamp01(self.config.color_start[1]),
                clamp01(self.config.color_start[2]),
                clamp01(self.config.color_start[3]),
            ],
        };
        if let Some(slot_ref) = self.particles.get_mut(index) {
            *slot_ref = particle;
        }
        self.cursor = (index + 1) % capacity;
        self.alive_count += 1;
        self.total_spawned += 1;
        Ok(true)
    }
}

/// Deterministic snapshot of a [`ParticleSystem`] state.
///
/// The snapshot includes configuration, full pool slot state, RNG state,
/// counters, and control flags. It does not include the emitter pose.
#[derive(Clone, Debug, PartialEq)]
pub struct ParticleSystemSnapshot {
    config: ParticleConfig,
    particles: Vec<Particle>,
    rng_state: u64,
    accumulator: f64,
    cursor: usize,
    alive_count: usize,
    total_spawned: usize,
    total_dropped: usize,
    total_expired: usize,
    paused: bool,
}

/// Alias for [`ParticleSystemSnapshot`].
pub type VfxSnapshot = ParticleSystemSnapshot;

impl ParticleSystemSnapshot {
    /// Returns the captured configuration.
    #[must_use]
    pub fn config(&self) -> &ParticleConfig {
        &self.config
    }

    fn validate(&self) -> Result<(), ParticleError> {
        self.config.validate()?;
        if self.particles.len() != self.config.capacity {
            return Err(ParticleError::InvalidSnapshot);
        }
        if self.particles.len() > MAX_PARTICLES {
            return Err(ParticleError::InvalidOgonLimit);
        }
        if self.cursor >= self.particles.len() {
            return Err(ParticleError::InvalidSnapshot);
        }
        if !self.accumulator.is_finite() || self.accumulator < 0.0 {
            return Err(ParticleError::InvalidSnapshot);
        }
        let mut alive = 0usize;
        for particle in &self.particles {
            if !particle.position.iter().all(|v| v.is_finite())
                || !particle.velocity.iter().all(|v| v.is_finite())
                || !particle.age.is_finite()
                || !particle.lifetime.is_finite()
                || !particle.size.is_finite()
                || !particle.rotation.is_finite()
                || !particle.angular_velocity.is_finite()
                || !particle.color.iter().all(|v| v.is_finite())
            {
                return Err(ParticleError::InvalidSnapshot);
            }
            if particle.alive {
                alive += 1;
                if particle.age < 0.0 || particle.lifetime <= 0.0 || particle.size < 0.0 {
                    return Err(ParticleError::InvalidSnapshot);
                }
            }
        }
        if alive != self.alive_count {
            return Err(ParticleError::InvalidSnapshot);
        }
        if self.total_spawned < self.alive_count + self.total_expired {
            // spawned can be equal to alive+expired in normal cases.
            // keep loose enough? no, should be consistent: spawned = alive + expired
        }
        if self.total_spawned != self.alive_count + self.total_expired {
            return Err(ParticleError::InvalidSnapshot);
        }
        Ok(())
    }

    fn to_ogon_document(&self) -> Result<OgonDocument, ParticleError> {
        self.validate()?;
        let mut document = OgonDocument::new();
        document.metadata.version = Some("1.0".to_owned());
        let mut metadata = std::collections::BTreeMap::new();
        metadata.insert("format".to_owned(), VFX_PARTICLE_SNAPSHOT_FORMAT.to_owned());
        metadata.insert(
            "schema".to_owned(),
            VFX_PARTICLE_SNAPSHOT_SCHEMA.to_string(),
        );
        document.metadata.custom = metadata;

        let mut root = OgonNode::new("VfxParticleSnapshot", "snapshot");
        root.attributes.insert(
            "format".to_owned(),
            OgonValue::String(VFX_PARTICLE_SNAPSHOT_FORMAT.to_owned()),
        );
        root.attributes.insert(
            "schema".to_owned(),
            OgonValue::Int(VFX_PARTICLE_SNAPSHOT_SCHEMA),
        );
        root.attributes.insert(
            "config".to_owned(),
            OgonValue::Object(config_to_ogon_object(&self.config)),
        );
        root.attributes
            .insert("rng_state".to_owned(), ogon_u64_value(self.rng_state));
        root.attributes
            .insert("accumulator".to_owned(), OgonValue::Float(self.accumulator));
        root.attributes
            .insert("cursor".to_owned(), OgonValue::Int(self.cursor as i64));
        root.attributes.insert(
            "alive_count".to_owned(),
            OgonValue::Int(self.alive_count as i64),
        );
        root.attributes.insert(
            "total_spawned".to_owned(),
            OgonValue::Int(self.total_spawned as i64),
        );
        root.attributes.insert(
            "total_dropped".to_owned(),
            OgonValue::Int(self.total_dropped as i64),
        );
        root.attributes.insert(
            "total_expired".to_owned(),
            OgonValue::Int(self.total_expired as i64),
        );
        root.attributes
            .insert("paused".to_owned(), OgonValue::Bool(self.paused));
        root.attributes.insert(
            "particle_count".to_owned(),
            OgonValue::Int(self.particles.len() as i64),
        );
        document.graph.nodes.push(root);

        for (index, particle) in self.particles.iter().enumerate() {
            let mut node = OgonNode::new("VfxParticle", format!("p_{index}"));
            node.attributes
                .insert("alive".to_owned(), OgonValue::Bool(particle.alive));
            node.attributes.insert(
                "position".to_owned(),
                ogon_f32_array_value(particle.position),
            );
            node.attributes.insert(
                "velocity".to_owned(),
                ogon_f32_array_value(particle.velocity),
            );
            node.attributes
                .insert("age".to_owned(), OgonValue::Float(f64::from(particle.age)));
            node.attributes.insert(
                "lifetime".to_owned(),
                OgonValue::Float(f64::from(particle.lifetime)),
            );
            node.attributes.insert(
                "size".to_owned(),
                OgonValue::Float(f64::from(particle.size)),
            );
            node.attributes.insert(
                "rotation".to_owned(),
                OgonValue::Float(f64::from(particle.rotation)),
            );
            node.attributes.insert(
                "angular_velocity".to_owned(),
                OgonValue::Float(f64::from(particle.angular_velocity)),
            );
            node.attributes
                .insert("color".to_owned(), ogon_f32_array_value(particle.color));
            document.graph.nodes.push(node);
        }
        Ok(document)
    }

    /// Serializes this snapshot into a canonical OGON string.
    pub fn to_ogon_string(&self) -> Result<String, ParticleError> {
        self.to_ogon_document()?.to_ogon().map_err(ogon_map_err)
    }

    fn validate_snapshot_document(document: &OgonDocument) -> Result<(), ParticleError> {
        if document.metadata.author.is_some() || document.metadata.description.is_some() {
            return Err(ParticleError::InvalidOgon);
        }
        if let Some(version) = &document.metadata.version {
            if version != "1.0" {
                return Err(ParticleError::InvalidOgon);
            }
        }
        if document.metadata.custom.len() != 2 {
            return Err(ParticleError::InvalidOgon);
        }
        let format = document
            .metadata
            .custom
            .get("format")
            .ok_or(ParticleError::InvalidOgon)?;
        if format != VFX_PARTICLE_SNAPSHOT_FORMAT {
            return Err(ParticleError::InvalidOgon);
        }
        let schema = document
            .metadata
            .custom
            .get("schema")
            .ok_or(ParticleError::InvalidOgon)?;
        if schema != &VFX_PARTICLE_SNAPSHOT_SCHEMA.to_string() {
            return Err(ParticleError::InvalidOgon);
        }
        if document.graph.nodes.is_empty()
            || !document.graph.edges.is_empty()
            || !document.graph.data_blocks.is_empty()
            || !document.graph.tables.is_empty()
            || !document.graph.templates.is_empty()
        {
            return Err(ParticleError::InvalidOgon);
        }
        Ok(())
    }

    /// Parses a snapshot from an OGON document.
    #[allow(clippy::too_many_lines)] // Exhaustive schema/GL command dispatch kept linear with strict validation order.
    pub fn from_ogon_document(document: &OgonDocument) -> Result<Self, ParticleError> {
        const ROOT_ALLOWED: &[&str] = &[
            "format",
            "schema",
            "config",
            "rng_state",
            "accumulator",
            "cursor",
            "alive_count",
            "total_spawned",
            "total_dropped",
            "total_expired",
            "paused",
            "particle_count",
        ];
        const PARTICLE_ALLOWED: &[&str] = &[
            "alive",
            "position",
            "velocity",
            "age",
            "lifetime",
            "size",
            "rotation",
            "angular_velocity",
            "color",
        ];
        Self::validate_snapshot_document(document)?;
        let root = document
            .graph
            .nodes
            .first()
            .ok_or(ParticleError::InvalidOgon)?;
        if root.type_name != "VfxParticleSnapshot" || root.id != "snapshot" || !root.tags.is_empty()
        {
            return Err(ParticleError::InvalidOgon);
        }
        ogon_check_schema(
            root,
            VFX_PARTICLE_SNAPSHOT_FORMAT,
            VFX_PARTICLE_SNAPSHOT_SCHEMA,
        )?;
        ogon_expect_no_unknown(root, ROOT_ALLOWED)?;
        let config = config_from_ogon_object(ogon_required(root, "config")?)?;
        let particle_count = ogon_usize(ogon_required(root, "particle_count")?)?;
        if particle_count != config.capacity || particle_count > MAX_PARTICLES {
            return Err(ParticleError::InvalidOgonLimit);
        }
        if document.graph.nodes.len() != particle_count + 1 {
            return Err(ParticleError::InvalidOgonValue);
        }
        let mut particles = Vec::with_capacity(particle_count);
        for index in 0..particle_count {
            let node = document
                .graph
                .nodes
                .get(index + 1)
                .ok_or(ParticleError::InvalidOgonValue)?;
            if node.type_name != "VfxParticle" || !node.tags.is_empty() {
                return Err(ParticleError::InvalidOgon);
            }
            let expected_id = format!("p_{index}");
            if node.id != expected_id {
                return Err(ParticleError::InvalidOgonValue);
            }
            ogon_expect_no_unknown(node, PARTICLE_ALLOWED)?;
            let particle = Particle {
                alive: ogon_bool(ogon_required(node, "alive")?)?,
                position: ogon_f32_array(ogon_required(node, "position")?)?,
                velocity: ogon_f32_array(ogon_required(node, "velocity")?)?,
                age: ogon_f32(ogon_required(node, "age")?)?,
                lifetime: ogon_f32(ogon_required(node, "lifetime")?)?,
                size: ogon_f32(ogon_required(node, "size")?)?,
                rotation: ogon_f32(ogon_required(node, "rotation")?)?,
                angular_velocity: ogon_f32(ogon_required(node, "angular_velocity")?)?,
                color: ogon_f32_array(ogon_required(node, "color")?)?,
            };
            particles.push(particle);
        }

        let snapshot = Self {
            config,
            particles,
            rng_state: ogon_u64(ogon_required(root, "rng_state")?)?,
            accumulator: {
                let value = match ogon_required(root, "accumulator")? {
                    OgonValue::Float(v) => *v,
                    OgonValue::Int(v) => *v as f64,
                    _ => return Err(ParticleError::InvalidOgonValue),
                };
                if !value.is_finite() || value < 0.0 {
                    return Err(ParticleError::InvalidSnapshot);
                }
                value
            },
            cursor: ogon_usize(ogon_required(root, "cursor")?)?,
            alive_count: ogon_usize(ogon_required(root, "alive_count")?)?,
            total_spawned: ogon_usize(ogon_required(root, "total_spawned")?)?,
            total_dropped: ogon_usize(ogon_required(root, "total_dropped")?)?,
            total_expired: ogon_usize(ogon_required(root, "total_expired")?)?,
            paused: ogon_bool(ogon_required(root, "paused")?)?,
        };
        snapshot.validate()?;
        Ok(snapshot)
    }

    /// Parses a snapshot from an OGON string.
    pub fn from_ogon_string(input: &str) -> Result<Self, ParticleError> {
        ogon_reject_json(input)?;
        let document = OgonDocument::parse(input).map_err(ogon_map_err)?;
        Self::from_ogon_document(&document)
    }
}

impl ParticleSystem {
    /// Captures a deterministic snapshot of the current simulation state.
    #[must_use]
    pub fn snapshot(&self) -> ParticleSystemSnapshot {
        ParticleSystemSnapshot {
            config: self.config.clone(),
            particles: self.particles.clone(),
            rng_state: self.rng.state,
            accumulator: self.accumulator,
            cursor: self.cursor,
            alive_count: self.alive_count,
            total_spawned: self.total_spawned,
            total_dropped: self.total_dropped,
            total_expired: self.total_expired,
            paused: self.paused,
        }
    }

    /// Serializes the current simulation state as a canonical OGON snapshot.
    pub fn snapshot_to_ogon_string(&self) -> Result<String, ParticleError> {
        self.snapshot().to_ogon_string()
    }

    /// Restores simulation state from a snapshot.
    ///
    /// The emitter pose is preserved. On validation failure the system is
    /// left unchanged.
    pub fn restore(&mut self, snapshot: &ParticleSystemSnapshot) -> Result<(), ParticleError> {
        snapshot.validate()?;
        let mut next = self.clone();
        next.config = snapshot.config.clone();
        next.particles.clone_from(&snapshot.particles);
        next.rng = Rng {
            state: snapshot.rng_state,
        };
        next.accumulator = snapshot.accumulator;
        next.cursor = snapshot.cursor;
        next.alive_count = snapshot.alive_count;
        next.total_spawned = snapshot.total_spawned;
        next.total_dropped = snapshot.total_dropped;
        next.total_expired = snapshot.total_expired;
        next.paused = snapshot.paused;
        *self = next;
        Ok(())
    }

    /// Restores simulation state from an OGON snapshot string.
    pub fn restore_from_ogon_string(&mut self, input: &str) -> Result<(), ParticleError> {
        let snapshot = ParticleSystemSnapshot::from_ogon_string(input)?;
        self.restore(&snapshot)
    }
}
/// Validate that `pose` is a finite unit motor.
///
/// A motor is a unit motor when `M * reverse(M)` is the identity
/// multivector within [`POSE_TOLERANCE`]. Motors produced by the public
/// `Motor` constructors always satisfy this; the check is defensive so
/// that a future motor representation cannot silently break spawning.
fn validate_pose(pose: &Motor) -> Result<(), ParticleError> {
    if !pose.multivector().is_finite() {
        return Err(ParticleError::InvalidPose);
    }
    let product = pose
        .multivector()
        .geometric_product(pose.reverse().multivector())
        .map_err(|_| ParticleError::InvalidPose)?;
    if !product.approx_eq(Motor::identity().multivector(), POSE_TOLERANCE) {
        return Err(ParticleError::InvalidPose);
    }
    pose.apply_point([0.0, 0.0, 0.0])
        .map_err(|_| ParticleError::InvalidPose)?;
    pose.transform_direction([1.0, 0.0, 0.0])
        .map_err(|_| ParticleError::InvalidPose)?;
    Ok(())
}

impl From<GaError> for ParticleError {
    fn from(_: GaError) -> Self {
        Self::InvalidPose
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ga::Pga3d;
    use std::error::Error;
    use std::f32::consts::{FRAC_PI_2, PI};

    const TOL: f32 = 1.0e-4;

    /// Valid base configuration with degenerate ranges so spawns are
    /// analytically predictable unless a test overrides them.
    fn base_config() -> ParticleConfig {
        ParticleConfig {
            capacity: 64,
            emit_rate: 0.0,
            burst_count: 32,
            lifetime_range: [10.0, 10.0],
            speed_range: [2.0, 2.0],
            direction: [0.0, 1.0, 0.0],
            cone_angle_degrees: 0.0,
            position_jitter: [0.0, 0.0, 0.0],
            gravity: [0.0, 0.0, 0.0],
            drag: 0.0,
            size_start: 1.0,
            size_end: 2.0,
            color_start: [1.0, 0.0, 0.0, 1.0],
            color_end: [0.0, 0.0, 1.0, 0.0],
            rotation_range: [0.0, 0.0],
            angular_velocity_range: [0.0, 0.0],
            seed: 12345,
        }
    }

    fn make_system(config: ParticleConfig) -> ParticleSystem {
        ParticleSystem::new(config).unwrap()
    }

    fn alive_particles(system: &ParticleSystem) -> Vec<Particle> {
        system
            .particles()
            .iter()
            .filter(|particle| particle.alive)
            .copied()
            .collect()
    }

    fn assert_close(actual: f32, expected: f32, tolerance: f32) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected}, got {actual}, tolerance {tolerance}"
        );
    }

    fn assert_vec_close(actual: [f32; 3], expected: [f32; 3], tolerance: f32) {
        for axis in 0..3 {
            assert_close(actual[axis], expected[axis], tolerance);
        }
    }

    fn assert_particles_bit_equal(first: &[Particle], second: &[Particle]) {
        assert_eq!(first.len(), second.len());
        for (index, (a, b)) in first.iter().zip(second.iter()).enumerate() {
            assert_eq!(a.alive, b.alive, "alive at {index}");
            for axis in 0..3 {
                assert_eq!(
                    a.position[axis].to_bits(),
                    b.position[axis].to_bits(),
                    "position[{axis}] at {index}"
                );
                assert_eq!(
                    a.velocity[axis].to_bits(),
                    b.velocity[axis].to_bits(),
                    "velocity[{axis}] at {index}"
                );
            }
            assert_eq!(a.age.to_bits(), b.age.to_bits(), "age at {index}");
            assert_eq!(
                a.lifetime.to_bits(),
                b.lifetime.to_bits(),
                "lifetime at {index}"
            );
            assert_eq!(a.size.to_bits(), b.size.to_bits(), "size at {index}");
            assert_eq!(
                a.rotation.to_bits(),
                b.rotation.to_bits(),
                "rotation at {index}"
            );
            assert_eq!(
                a.angular_velocity.to_bits(),
                b.angular_velocity.to_bits(),
                "angular_velocity at {index}"
            );
            for channel in 0..4 {
                assert_eq!(
                    a.color[channel].to_bits(),
                    b.color[channel].to_bits(),
                    "color[{channel}] at {index}"
                );
            }
        }
    }

    #[test]
    fn default_config_is_valid_and_system_starts_empty() {
        let config = ParticleConfig::default();
        assert_eq!(config.validate(), Ok(()));
        assert!(config.is_valid());
        assert_eq!(config.capacity, DEFAULT_CAPACITY);
        let system = make_system(config.clone());
        assert_eq!(system.capacity(), DEFAULT_CAPACITY);
        assert_eq!(system.particles().len(), DEFAULT_CAPACITY);
        assert_eq!(system.alive_count(), 0);
        assert_eq!(system.config(), &config);
        assert!(!system.paused());
        assert!(system.particles().iter().all(|particle| !particle.alive));
        assert_eq!(system.emitter_pose(), Motor::identity());
    }

    #[test]
    fn validation_rejects_invalid_capacity_rate_lifetime_speed() {
        let valid = base_config();
        assert_eq!(valid.validate(), Ok(()));

        let mut config = valid.clone();
        config.capacity = 0;
        assert_eq!(config.validate(), Err(ParticleError::InvalidCapacity));
        config.capacity = MAX_PARTICLES + 1;
        assert_eq!(config.validate(), Err(ParticleError::InvalidCapacity));
        config.capacity = MAX_PARTICLES;
        assert_eq!(config.validate(), Ok(()));
        config.capacity = 1;
        assert_eq!(config.validate(), Ok(()));

        for rate in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1.0] {
            let mut config = valid.clone();
            config.emit_rate = rate;
            assert_eq!(
                config.validate(),
                Err(ParticleError::InvalidRate),
                "rate {rate}"
            );
        }

        for lifetime in [
            [f32::NAN, 1.0],
            [1.0, f32::INFINITY],
            [0.0, 1.0],
            [-1.0, 1.0],
            [2.0, 1.0],
        ] {
            let mut config = valid.clone();
            config.lifetime_range = lifetime;
            assert_eq!(
                config.validate(),
                Err(ParticleError::InvalidLifetime),
                "lifetime {lifetime:?}"
            );
        }

        for speed in [
            [f32::NAN, 1.0],
            [1.0, f32::INFINITY],
            [-0.5, 1.0],
            [3.0, 1.0],
        ] {
            let mut config = valid.clone();
            config.speed_range = speed;
            assert_eq!(
                config.validate(),
                Err(ParticleError::InvalidSpeed),
                "speed {speed:?}"
            );
        }
    }

    #[test]
    fn validation_rejects_invalid_direction_cone_jitter_gravity_drag() {
        let valid = base_config();

        for direction in [
            [0.0, 0.0, 0.0],
            [f32::NAN, 0.0, 0.0],
            [0.0, f32::INFINITY, 0.0],
        ] {
            let mut config = valid.clone();
            config.direction = direction;
            assert_eq!(
                config.validate(),
                Err(ParticleError::InvalidDirection),
                "direction {direction:?}"
            );
        }
        let mut config = valid.clone();
        config.direction = [0.0, 5.0, 0.0];
        assert_eq!(config.validate(), Ok(()));

        for cone in [f32::NAN, f32::INFINITY, -0.1, 180.1] {
            let mut config = valid.clone();
            config.cone_angle_degrees = cone;
            assert_eq!(
                config.validate(),
                Err(ParticleError::InvalidConeAngle),
                "cone {cone}"
            );
        }
        for cone in [0.0, 180.0] {
            let mut config = valid.clone();
            config.cone_angle_degrees = cone;
            assert_eq!(config.validate(), Ok(()), "cone {cone}");
        }

        for jitter in [
            [-0.1, 0.0, 0.0],
            [0.0, f32::NAN, 0.0],
            [0.0, 0.0, f32::INFINITY],
        ] {
            let mut config = valid.clone();
            config.position_jitter = jitter;
            assert_eq!(
                config.validate(),
                Err(ParticleError::InvalidJitter),
                "jitter {jitter:?}"
            );
        }

        for gravity in [[f32::NAN, 0.0, 0.0], [0.0, f32::INFINITY, 0.0]] {
            let mut config = valid.clone();
            config.gravity = gravity;
            assert_eq!(
                config.validate(),
                Err(ParticleError::InvalidGravity),
                "gravity {gravity:?}"
            );
        }

        for drag in [f32::NAN, f32::INFINITY, -0.1] {
            let mut config = valid.clone();
            config.drag = drag;
            assert_eq!(
                config.validate(),
                Err(ParticleError::InvalidDrag),
                "drag {drag}"
            );
        }
    }

    #[test]
    fn validation_rejects_invalid_size_color_rotation_and_new() {
        let valid = base_config();

        for (size_start, size_end) in [
            (f32::NAN, 1.0),
            (1.0, f32::INFINITY),
            (-1.0, 1.0),
            (1.0, -1.0),
        ] {
            let mut config = valid.clone();
            config.size_start = size_start;
            config.size_end = size_end;
            assert_eq!(
                config.validate(),
                Err(ParticleError::InvalidSize),
                "size {size_start}..{size_end}"
            );
        }

        for (color_start, color_end) in [
            ([f32::NAN, 0.0, 0.0, 1.0], [0.0; 4]),
            ([0.0; 4], [0.0, f32::INFINITY, 0.0, 1.0]),
        ] {
            let mut config = valid.clone();
            config.color_start = color_start;
            config.color_end = color_end;
            assert_eq!(config.validate(), Err(ParticleError::InvalidColor));
        }
        // Finite out-of-range colors are valid and clamped at spawn.
        let mut config = valid.clone();
        config.color_start = [2.0, -1.0, 0.5, 1.0];
        assert_eq!(config.validate(), Ok(()));

        for (rotation_range, angular_velocity_range) in [
            ([f32::NAN, 0.0], [0.0, 0.0]),
            ([0.0, 0.0], [1.0, f32::INFINITY]),
            ([2.0, 1.0], [0.0, 0.0]),
            ([0.0, 0.0], [3.0, 1.0]),
        ] {
            let mut config = valid.clone();
            config.rotation_range = rotation_range;
            config.angular_velocity_range = angular_velocity_range;
            assert_eq!(config.validate(), Err(ParticleError::InvalidRotation));
        }

        // `new` rejects invalid configs without producing a system.
        let mut config = valid.clone();
        config.capacity = 0;
        assert_eq!(
            ParticleSystem::new(config),
            Err(ParticleError::InvalidCapacity)
        );
    }

    #[test]
    fn errors_display_and_error_trait() {
        let errors = [
            ParticleError::InvalidCapacity,
            ParticleError::InvalidRate,
            ParticleError::InvalidLifetime,
            ParticleError::InvalidSpeed,
            ParticleError::InvalidDirection,
            ParticleError::InvalidConeAngle,
            ParticleError::InvalidJitter,
            ParticleError::InvalidGravity,
            ParticleError::InvalidDrag,
            ParticleError::InvalidSize,
            ParticleError::InvalidColor,
            ParticleError::InvalidRotation,
            ParticleError::NonFiniteDelta,
            ParticleError::CapacityExceeded,
            ParticleError::InvalidPose,
            ParticleError::InvalidConfig,
        ];
        for error in errors {
            let text = error.to_string();
            assert_ne!(text, "");
            assert!(
                text.chars().any(|ch| {
                    ('\u{0410}'..='\u{044f}').contains(&ch) || ch == '\u{0401}' || ch == '\u{0451}'
                }),
                "display {text:?} должен содержать кириллицу"
            );
            assert!(error.source().is_none());
        }
        assert_eq!(
            ParticleError::from(GaError::NonFinite),
            ParticleError::InvalidPose
        );
        let cloned = ParticleError::InvalidCapacity;
        assert_eq!(cloned, ParticleError::InvalidCapacity);
    }

    #[test]
    fn rng_is_deterministic_bounded_and_seed_sensitive() {
        let mut first = Rng::new(42);
        let mut second = Rng::new(42);
        let mut third = Rng::new(43);
        let mut differs = false;
        for _ in 0..1000 {
            let a = first.next_u64();
            let b = second.next_u64();
            let c = third.next_u64();
            assert_eq!(a, b);
            if a != c {
                differs = true;
            }
        }
        assert!(differs);

        let mut rng = Rng::new(0);
        for _ in 0..1000 {
            let value = rng.next_f32();
            assert!((0.0..1.0).contains(&value), "next_f32 {value}");
        }
        let mut rng = Rng::new(7);
        for _ in 0..1000 {
            let value = rng.range([2.0, 5.0]);
            assert!((2.0..=5.0).contains(&value), "range {value}");
        }
        // Degenerate range still consumes a draw and returns the bound.
        let mut rng = Rng::new(7);
        assert_eq!(rng.range([3.0, 3.0]), 3.0);
    }

    #[test]
    fn burst_spawns_exact_count_with_spawn_state() {
        let mut system = make_system(base_config());
        assert_eq!(system.emit_burst(0).unwrap(), 0);
        assert_eq!(system.alive_count(), 0);
        assert_eq!(system.emit_burst(5).unwrap(), 5);
        assert_eq!(system.alive_count(), 5);
        assert_eq!(system.total_spawned(), 5);
        let alive = alive_particles(&system);
        assert_eq!(alive.len(), 5);
        for particle in &alive {
            assert_eq!(particle.age, 0.0);
            assert_eq!(particle.lifetime, 10.0);
            assert_vec_close(particle.position, [0.0, 0.0, 0.0], TOL);
            assert_vec_close(particle.velocity, [0.0, 2.0, 0.0], TOL);
            assert_eq!(particle.size, 1.0);
            assert_eq!(particle.color, [1.0, 0.0, 0.0, 1.0]);
            assert_eq!(particle.rotation, 0.0);
            assert_eq!(particle.angular_velocity, 0.0);
        }
        // `spawn` is an alias for `emit_burst`.
        assert_eq!(system.spawn(3).unwrap(), 3);
        assert_eq!(system.alive_count(), 8);

        // `burst` uses `config.burst_count`.
        let mut config = base_config();
        config.capacity = 16;
        config.burst_count = 7;
        let mut configured = make_system(config);
        assert_eq!(configured.burst().unwrap(), 7);
        assert_eq!(configured.alive_count(), 7);
    }

    #[test]
    fn rate_emission_matches_accumulator() {
        let mut config = base_config();
        config.capacity = 256;
        config.emit_rate = 60.0;
        let mut system = make_system(config);
        let dt = 1.0 / 60.0;
        let mut spawned_total = 0usize;
        for _ in 0..60 {
            let stats = system.update(dt).unwrap();
            spawned_total += stats.spawned;
            assert_eq!(stats.alive, system.alive_count());
        }
        assert!(
            (59..=61).contains(&spawned_total),
            "spawned {spawned_total} in one second at 60/s"
        );
        assert_eq!(system.alive_count(), spawned_total);

        // rate = 0 emits nothing.
        let mut idle = make_system(base_config());
        for _ in 0..60 {
            let stats = idle.update(dt).unwrap();
            assert_eq!(stats.spawned, 0);
            assert_eq!(stats.dropped, 0);
        }
        assert_eq!(idle.alive_count(), 0);

        // Sub-particle rates accumulate fractionally: 0.5/s over 4 s
        // at dt = 0.5 spawns exactly 2.
        let mut config = base_config();
        config.emit_rate = 0.5;
        let mut slow = make_system(config);
        let mut total = 0usize;
        for _ in 0..8 {
            total += slow.update(0.5).unwrap().spawned;
        }
        assert_eq!(total, 2);
    }

    #[test]
    fn overflow_counts_dropped_without_growing_pool() {
        let mut config = base_config();
        config.capacity = 4;
        let mut system = make_system(config);
        assert_eq!(system.emit_burst(10).unwrap(), 4);
        assert_eq!(system.alive_count(), 4);
        assert_eq!(system.capacity(), 4);
        assert_eq!(system.particles().len(), 4);
        assert_eq!(system.total_dropped(), 6);
        assert_eq!(system.total_spawned(), 4);
        // Further bursts drop everything.
        assert_eq!(system.emit_burst(3).unwrap(), 0);
        assert_eq!(system.total_dropped(), 9);
        assert_eq!(system.alive_count(), 4);

        // Rate overflow is reported through UpdateStats::dropped.
        let mut config = base_config();
        config.capacity = 2;
        config.emit_rate = 1000.0;
        let mut system = make_system(config);
        let stats = system.update(1.0).unwrap();
        assert_eq!(stats.spawned, 2);
        assert!(stats.dropped >= 998, "dropped {}", stats.dropped);
        assert_eq!(stats.alive, 2);
        assert_eq!(system.total_dropped(), stats.dropped);
    }

    #[test]
    fn lifetime_expiry_and_slot_reuse() {
        let mut config = base_config();
        config.capacity = 2;
        config.lifetime_range = [0.1, 0.1];
        let mut system = make_system(config);
        assert_eq!(system.emit_burst(2).unwrap(), 2);
        let stats = system.update(0.2).unwrap();
        assert_eq!(stats.expired, 2);
        assert_eq!(stats.alive, 0);
        assert_eq!(system.alive_count(), 0);
        assert_eq!(system.total_expired(), 2);
        assert!(system.particles().iter().all(|particle| !particle.alive));
        // Freed slots are reused by the next burst.
        assert_eq!(system.emit_burst(2).unwrap(), 2);
        assert_eq!(system.alive_count(), 2);
        let alive = alive_particles(&system);
        assert!(alive.iter().all(|particle| particle.age == 0.0));
        // A partial step does not expire early.
        let stats = system.update(0.05).unwrap();
        assert_eq!(stats.expired, 0);
        assert_eq!(stats.alive, 2);
    }

    #[test]
    fn gravity_matches_semi_implicit_euler_analytic() {
        let mut config = base_config();
        config.speed_range = [0.0, 0.0];
        config.gravity = [0.0, -10.0, 0.0];
        let mut system = make_system(config);
        system.emit_burst(1).unwrap();
        let dt = 0.1f32;
        // Semi-implicit Euler closed form: v_n = g*n*dt,
        // p_n = g*dt^2 * n*(n+1)/2 (starting from rest at the origin).
        for step in 1..=10u32 {
            system.update(dt).unwrap();
            let particle = alive_particles(&system)[0];
            let n = f64::from(step);
            let expected_v = -10.0 * n * f64::from(dt);
            let expected_p = -10.0 * f64::from(dt) * f64::from(dt) * n * (n + 1.0) / 2.0;
            assert_close(particle.velocity[1], expected_v as f32, 1.0e-3);
            assert_close(particle.position[1], expected_p as f32, 1.0e-3);
            assert_close(particle.velocity[0], 0.0, TOL);
            assert_close(particle.position[0], 0.0, TOL);
        }
    }

    #[test]
    fn drag_reduces_velocity_analytically() {
        let mut config = base_config();
        config.speed_range = [10.0, 10.0];
        config.drag = 2.0;
        let mut system = make_system(config);
        system.emit_burst(1).unwrap();
        let dt = 0.1f32;
        let mut previous_speed = 10.0f32;
        for step in 1..=5u32 {
            system.update(dt).unwrap();
            let particle = alive_particles(&system)[0];
            // v_n = v0 * (1 - drag*dt)^n with zero gravity.
            let expected = 10.0 * (1.0 - 2.0 * f64::from(dt)).powi(step as i32) as f32;
            assert_close(particle.velocity[1], expected, 1.0e-3);
            assert!(particle.velocity[1] < previous_speed);
            assert!(particle.velocity[1] > 0.0);
            previous_speed = particle.velocity[1];
        }
        // Position advanced with the post-update velocity (semi-implicit).
        let particle = alive_particles(&system)[0];
        assert!(particle.position[1] > 0.0);
        assert!(particle.position[1] < 10.0 * 5.0 * dt);
    }

    #[test]
    fn cone_and_direction_bound_spawn_directions() {
        let mut config = base_config();
        config.capacity = 256;
        config.cone_angle_degrees = 60.0;
        config.speed_range = [1.0, 3.0];
        config.direction = [1.0, 0.0, 0.0];
        let mut system = make_system(config);
        assert_eq!(system.emit_burst(200).unwrap(), 200);
        let half_cosine = (30.0f64 * std::f64::consts::PI / 180.0).cos() as f32;
        for particle in alive_particles(&system) {
            let speed = (particle.velocity[0] * particle.velocity[0]
                + particle.velocity[1] * particle.velocity[1]
                + particle.velocity[2] * particle.velocity[2])
                .sqrt();
            assert!((1.0 - TOL..=3.0 + TOL).contains(&speed), "speed {speed}");
            let dot = particle.velocity[0] / speed;
            assert!(
                dot >= half_cosine - 1.0e-3,
                "direction dot {dot} below cone bound {half_cosine}"
            );
        }

        // Zero cone emits exactly along the (normalised) direction.
        let mut config = base_config();
        config.direction = [0.0, 5.0, 0.0];
        let mut system = make_system(config);
        system.emit_burst(3).unwrap();
        for particle in alive_particles(&system) {
            assert_vec_close(particle.velocity, [0.0, 2.0, 0.0], TOL);
        }

        // 180-degree cone emits into the hemisphere around the axis.
        let mut config = base_config();
        config.capacity = 128;
        config.cone_angle_degrees = 180.0;
        config.direction = [0.0, 1.0, 0.0];
        let mut system = make_system(config);
        system.emit_burst(100).unwrap();
        for particle in alive_particles(&system) {
            assert!(
                particle.velocity[1] >= -TOL,
                "hemisphere velocity y {}",
                particle.velocity[1]
            );
        }
    }

    #[test]
    fn emitter_pose_moves_and_rotates_spawns_via_motor() {
        let mut config = base_config();
        config.direction = [1.0, 0.0, 0.0];
        let mut system = make_system(config);
        let pose = Motor::from_axis_angle([0.0, 0.0, 1.0], FRAC_PI_2, [10.0, 20.0, 30.0]).unwrap();
        system.set_emitter_pose(pose).unwrap();
        assert_eq!(system.emitter_pose(), pose);
        system.emit_burst(1).unwrap();
        let particle = alive_particles(&system)[0];
        // Position: pose.apply_point(origin) = translation.
        assert_vec_close(particle.position, [10.0, 20.0, 30.0], TOL);
        // Direction: pose.transform_direction(+X) = +Y (rotation only).
        assert_vec_close(particle.velocity, [0.0, 2.0, 0.0], TOL);

        // Pure translation moves spawns but not directions.
        let mut system = make_system(base_config());
        system
            .set_emitter_pose(Motor::translation(1.0, 2.0, 3.0).unwrap())
            .unwrap();
        system.emit_burst(1).unwrap();
        let particle = alive_particles(&system)[0];
        assert_vec_close(particle.position, [1.0, 2.0, 3.0], TOL);
        assert_vec_close(particle.velocity, [0.0, 2.0, 0.0], TOL);

        // Jitter is applied in emitter-local space, then posed.
        let mut config = base_config();
        config.position_jitter = [0.5, 0.5, 0.5];
        config.direction = [0.0, 0.0, 1.0];
        let mut system = make_system(config);
        system
            .set_emitter_pose(Motor::translation(100.0, 0.0, 0.0).unwrap())
            .unwrap();
        system.emit_burst(50).unwrap();
        for particle in alive_particles(&system) {
            assert!(
                (particle.position[0] - 100.0).abs() <= 0.5 + TOL,
                "jitter x {}",
                particle.position[0]
            );
            assert!(particle.position[1].abs() <= 0.5 + TOL);
            assert!(particle.position[2].abs() <= 0.5 + TOL);
        }
    }

    #[test]
    fn size_color_rotation_curves_interpolate_and_clamp() {
        let mut config = base_config();
        config.lifetime_range = [2.0, 2.0];
        config.size_start = 2.0;
        config.size_end = 4.0;
        config.color_start = [0.0, 0.0, 0.0, 0.0];
        config.color_end = [1.0, 1.0, 1.0, 1.0];
        config.rotation_range = [0.0, 0.0];
        config.angular_velocity_range = [1.0, 1.0];
        let mut system = make_system(config);
        system.emit_burst(1).unwrap();
        let particle = alive_particles(&system)[0];
        assert_eq!(particle.size, 2.0);
        assert_eq!(particle.color, [0.0, 0.0, 0.0, 0.0]);

        system.update(1.0).unwrap();
        let particle = alive_particles(&system)[0];
        assert_close(particle.size, 3.0, TOL);
        for channel in particle.color {
            assert_close(channel, 0.5, TOL);
            assert!((0.0..=1.0).contains(&channel));
        }
        assert_close(particle.rotation, 1.0, TOL);
        assert!(particle.size.is_finite() && particle.rotation.is_finite());

        // Out-of-range colors clamp into 0..=1 at spawn and on curves.
        let mut config = base_config();
        config.color_start = [2.0, -1.0, 0.5, 1.0];
        config.color_end = [2.0, -1.0, 0.5, 1.0];
        let mut system = make_system(config);
        system.emit_burst(1).unwrap();
        let particle = alive_particles(&system)[0];
        assert_eq!(particle.color, [1.0, 0.0, 0.5, 1.0]);
        system.update(0.5).unwrap();
        let particle = alive_particles(&system)[0];
        assert_eq!(particle.color, [1.0, 0.0, 0.5, 1.0]);
    }

    #[test]
    fn determinism_1000_fixed_steps_bit_identical() {
        let mut config = base_config();
        config.capacity = 128;
        config.emit_rate = 120.0;
        config.lifetime_range = [0.5, 3.0];
        config.speed_range = [0.5, 5.0];
        config.cone_angle_degrees = 45.0;
        config.position_jitter = [0.25, 0.25, 0.25];
        config.gravity = [0.0, -9.81, 0.0];
        config.drag = 0.5;
        config.rotation_range = [0.0, PI];
        config.angular_velocity_range = [-2.0, 2.0];
        config.seed = 987_654_321;
        let pose = Motor::from_axis_angle([0.0, 1.0, 0.0], 0.7, [1.0, 2.0, 3.0]).unwrap();
        let mut first = make_system(config.clone());
        let mut second = make_system(config);
        first.set_emitter_pose(pose).unwrap();
        second.set_emitter_pose(pose).unwrap();
        first.emit_burst(10).unwrap();
        second.emit_burst(10).unwrap();
        let dt = 1.0 / 60.0;
        for _ in 0..1000 {
            first.update(dt).unwrap();
            second.update(dt).unwrap();
        }
        assert!(first.alive_count() > 0);
        assert!(first.alive_count() <= first.capacity());
        assert_particles_bit_equal(first.particles(), second.particles());
        for particle in first.particles() {
            if particle.alive {
                assert!(particle.position.iter().all(|value| value.is_finite()));
                assert!(particle.velocity.iter().all(|value| value.is_finite()));
                assert!(particle.size.is_finite() && particle.rotation.is_finite());
            }
        }
    }

    #[test]
    fn set_emitter_pose_accepts_all_valid_motor_constructors() {
        // Every public `Motor` constructor produces a finite unit motor,
        // so `set_emitter_pose` accepts all of them. Non-unit or
        // non-finite motors are rejected defensively by `validate_pose`,
        // which also verifies that the motor can transform points and
        // directions.
        let poses = [
            Motor::identity(),
            Motor::translation(1.0, 2.0, 3.0).unwrap(),
            Motor::rotation([0.0, 1.0, 0.0], 0.5).unwrap(),
            Motor::from_axis_angle([0.0, 0.0, 1.0], FRAC_PI_2, [4.0, -2.0, 1.0]).unwrap(),
        ];
        let mut system = make_system(base_config());
        for pose in poses {
            assert_eq!(validate_pose(&pose), Ok(()));
            system.set_emitter_pose(pose).unwrap();
            assert_eq!(system.emitter_pose(), pose);
        }
        // Scaled multivectors are normalised by `Motor::from_multivector`,
        // so they arrive as valid unit motors as well.
        let mut scaled = [0.0f32; 16];
        scaled[0] = 2.0;
        let normalised =
            Motor::from_multivector(Pga3d::from_coefficients(scaled).unwrap()).unwrap();
        assert_eq!(validate_pose(&normalised), Ok(()));
        system.set_emitter_pose(normalised).unwrap();

        // The last accepted pose is used for the next spawn.
        system.emit_burst(1).unwrap();
        let particle = alive_particles(&system)[0];
        assert_vec_close(particle.position, [0.0, 0.0, 0.0], TOL);
    }

    #[test]
    fn different_seeds_diverge_and_reset_repeats_first_frame() {
        let mut config = base_config();
        config.capacity = 64;
        config.speed_range = [0.0, 10.0];
        config.cone_angle_degrees = 90.0;
        config.position_jitter = [1.0, 1.0, 1.0];
        config.rotation_range = [0.0, PI];
        config.seed = 1;
        let mut first = make_system(config.clone());
        let mut second_config = config.clone();
        second_config.seed = 2;
        let mut second = make_system(second_config);
        first.emit_burst(20).unwrap();
        second.emit_burst(20).unwrap();
        assert_ne!(first.particles(), second.particles());

        // Reset rewinds the RNG: the same burst after reset is identical.
        let before_reset: Vec<Particle> = first.particles().to_vec();
        first.update(0.1).unwrap();
        first.reset();
        assert_eq!(first.alive_count(), 0);
        assert_eq!(first.total_spawned(), 0);
        assert_eq!(first.total_dropped(), 0);
        first.emit_burst(20).unwrap();
        assert_particles_bit_equal(&before_reset, first.particles());

        // A fresh system with the same seed produces the same first frame.
        let mut fresh = make_system(config);
        fresh.emit_burst(20).unwrap();
        assert_particles_bit_equal(&before_reset, fresh.particles());
    }

    #[test]
    fn invalid_dt_is_rejected_without_state_change() {
        let mut system = make_system(base_config());
        system.emit_burst(4).unwrap();
        system.update(0.1).unwrap();
        let before: Vec<Particle> = system.particles().to_vec();
        let alive_before = system.alive_count();
        for dt in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.1, -1.0] {
            assert_eq!(
                system.update(dt),
                Err(ParticleError::NonFiniteDelta),
                "dt {dt}"
            );
            assert_eq!(system.alive_count(), alive_before);
            assert_particles_bit_equal(&before, system.particles());
        }
        // dt == 0 is valid and changes nothing observable.
        let stats = system.update(0.0).unwrap();
        assert_eq!(stats.spawned, 0);
        assert_eq!(stats.expired, 0);
        assert_eq!(stats.alive, alive_before);
        assert_particles_bit_equal(&before, system.particles());
    }

    #[test]
    fn pause_freezes_simulation() {
        let mut config = base_config();
        config.emit_rate = 60.0;
        let mut system = make_system(config);
        system.emit_burst(2).unwrap();
        system.pause();
        assert!(system.paused());
        let before: Vec<Particle> = system.particles().to_vec();
        let stats = system.update(1.0).unwrap();
        assert_eq!(stats.spawned, 0);
        assert_eq!(stats.alive, 2);
        assert_particles_bit_equal(&before, system.particles());
        system.resume();
        assert!(!system.paused());
        let stats = system.update(1.0 / 60.0).unwrap();
        assert!(stats.spawned >= 1);
    }

    #[test]
    fn fill_render_instances_copies_alive_in_order() {
        let mut system = make_system(base_config());
        system.emit_burst(3).unwrap();
        let mut out = [ParticleInstance::default(); 8];
        let written = system.fill_render_instances(&mut out).unwrap();
        assert_eq!(written, 3);
        let alive = alive_particles(&system);
        for (index, particle) in alive.iter().enumerate() {
            assert_eq!(out[index].position, particle.position);
            assert_eq!(out[index].size, particle.size);
            assert_eq!(out[index].rotation, particle.rotation);
            assert_eq!(out[index].color, particle.color);
        }
        // Exact-size output works.
        let mut exact = [ParticleInstance::default(); 3];
        assert_eq!(system.fill_render_instances(&mut exact).unwrap(), 3);
        // Too-small output fails without modifying it.
        let sentinel = ParticleInstance {
            position: [9.0, 9.0, 9.0],
            size: 9.0,
            rotation: 9.0,
            color: [9.0; 4],
        };
        let mut small = [sentinel; 2];
        assert_eq!(
            system.fill_render_instances(&mut small),
            Err(ParticleError::CapacityExceeded)
        );
        assert_eq!(small, [sentinel; 2]);
        // Empty system writes zero instances.
        let empty = make_system(base_config());
        let mut out = [ParticleInstance::default(); 4];
        assert_eq!(empty.fill_render_instances(&mut out).unwrap(), 0);
    }

    #[test]
    fn large_capacity_4096_stays_finite_for_1000_steps() {
        let mut config = base_config();
        config.capacity = 4096;
        config.emit_rate = 2000.0;
        config.lifetime_range = [1.0, 5.0];
        config.speed_range = [0.0, 20.0];
        config.cone_angle_degrees = 120.0;
        config.position_jitter = [2.0, 2.0, 2.0];
        config.gravity = [0.0, -9.81, 0.0];
        config.drag = 0.1;
        config.rotation_range = [0.0, PI];
        config.angular_velocity_range = [-3.0, 3.0];
        let mut system = make_system(config);
        let dt = 1.0 / 60.0;
        for _ in 0..1000 {
            let stats = system.update(dt).unwrap();
            assert!(stats.alive <= 4096);
            assert_eq!(stats.alive, system.alive_count());
        }
        assert!(system.alive_count() > 0);
        for particle in system.particles() {
            if particle.alive {
                assert!(particle.position.iter().all(|value| value.is_finite()));
                assert!(particle.velocity.iter().all(|value| value.is_finite()));
                assert!(particle.size.is_finite() && particle.rotation.is_finite());
                assert!(particle
                    .color
                    .iter()
                    .all(|value| (0.0..=1.0).contains(value)));
            }
        }
    }

    /// Benchmark-smoke: runs a deterministic number of fixed steps without
    /// using `Instant`, verifying that all particle fields stay finite,
    /// the system remains deterministic, and a folded hash of the final
    /// state is repeatable across repeated runs with the same seed.
    #[test]
    fn benchmark_smoke_deterministic_hash() {
        let mut config = base_config();
        config.capacity = 128;
        config.emit_rate = 60.0;
        config.lifetime_range = [0.5, 3.0];
        config.speed_range = [0.5, 5.0];
        config.cone_angle_degrees = 45.0;
        config.position_jitter = [0.25, 0.25, 0.25];
        config.gravity = [0.0, -9.81, 0.0];
        config.drag = 0.5;
        config.rotation_range = [0.0, PI];
        config.angular_velocity_range = [-2.0, 2.0];
        config.seed = 987_654_321;
        let pose = Motor::from_axis_angle([0.0, 1.0, 0.0], 0.7, [1.0, 2.0, 3.0]).unwrap();
        let mut first = make_system(config.clone());
        let mut second = make_system(config);
        first.set_emitter_pose(pose).unwrap();
        second.set_emitter_pose(pose).unwrap();
        first.emit_burst(10).unwrap();
        second.emit_burst(10).unwrap();
        let dt = 1.0 / 60.0;
        for _ in 0..720 {
            // 12 seconds at 60 Hz
            first.update(dt).unwrap();
            second.update(dt).unwrap();
        }
        // Both systems must have the same alive count.
        assert_eq!(first.alive_count(), second.alive_count());
        // All finite values.
        for particles in [first.particles(), second.particles()] {
            for particle in particles.iter().filter(|p| p.alive) {
                assert!(
                    particle.position.iter().all(|v| v.is_finite()),
                    "non-finite position"
                );
                assert!(
                    particle.velocity.iter().all(|v| v.is_finite()),
                    "non-finite velocity"
                );
                assert!(
                    particle.size.is_finite() && particle.rotation.is_finite(),
                    "non-finite size/rotation"
                );
                assert!(
                    particle.color.iter().all(|c| (0.0..=1.0).contains(c)),
                    "color out of range"
                );
            }
        }
        // Deterministic fold: sum of all alive particle bit-patterns must match.
        let fold_first: u64 = first
            .particles()
            .iter()
            .filter(|p| p.alive)
            .map(|p| {
                p.position
                    .iter()
                    .chain(p.velocity.iter())
                    .chain(&[p.age, p.lifetime, p.size, p.rotation])
                    .map(|v| v.to_bits())
                    .fold(0u64, |a, b| a.wrapping_add(b.into()))
            })
            .sum::<u64>();
        let fold_second: u64 = second
            .particles()
            .iter()
            .filter(|p| p.alive)
            .map(|p| {
                p.position
                    .iter()
                    .chain(p.velocity.iter())
                    .chain(&[p.age, p.lifetime, p.size, p.rotation])
                    .map(|v| v.to_bits())
                    .fold(0u64, |a, b| a.wrapping_add(b.into()))
            })
            .sum::<u64>();
        assert_eq!(fold_first, fold_second, "deterministic fold hash mismatch");
    }

    /// Hardening test: verifies that extreme but valid configurations do not
    /// produce NaN/Inf and that the pool cursor wraps correctly under
    /// saturated spawn pressure.
    #[test]
    fn extreme_config_stable_and_cursor_wraps() {
        // Extreme but valid config: max capacity, high rate, wide ranges.
        let mut config = base_config();
        config.capacity = 16;
        config.emit_rate = 1000.0;
        config.lifetime_range = [0.01, 0.01];
        config.speed_range = [1000.0, 1000.0];
        config.cone_angle_degrees = 180.0;
        config.position_jitter = [0.0, 0.0, 0.0];
        config.gravity = [0.0, 0.0, 0.0];
        config.drag = 0.0;
        config.size_start = 0.0;
        config.size_end = 0.0;
        config.color_start = [1.0, 1.0, 1.0, 1.0];
        config.color_end = [0.0, 0.0, 0.0, 0.0];
        config.rotation_range = [0.0, PI];
        config.angular_velocity_range = [-1000.0, 1000.0];
        config.seed = 42;
        let mut system = ParticleSystem::new(config).unwrap();
        // Emit burst larger than capacity — excess should be dropped.
        let spawned = system.emit_burst(100).unwrap();
        assert_eq!(spawned, 16, "should spawn exactly capacity many");
        assert_eq!(system.total_dropped(), 84, "dropped the rest");
        // Advance many steps; no NaN/Inf should appear.
        let dt = 1.0 / 60.0;
        for _ in 0..360 {
            let stats = system.update(dt).unwrap();
            assert!(stats.alive <= 16);
            for particle in system.particles().iter().filter(|p| p.alive) {
                assert!(
                    particle.position.iter().all(|v| v.is_finite()),
                    "non-finite position after steps"
                );
                assert!(
                    particle.velocity.iter().all(|v| v.is_finite()),
                    "non-finite velocity after steps"
                );
                assert!(
                    particle.size.is_finite() && particle.rotation.is_finite(),
                    "non-finite size/rotation after steps"
                );
                assert!(
                    particle.color.iter().all(|c| (0.0..=1.0).contains(c)),
                    "color out of range after steps"
                );
            }
        }
        // Cursor should wrap deterministically; reset should bring us back.
        system.reset();
        assert_eq!(system.alive_count(), 0);
        assert_eq!(system.total_spawned(), 0);
        assert_eq!(system.total_dropped(), 0);
        assert_eq!(system.total_expired(), 0);
    }
    fn sample_full_config() -> ParticleConfig {
        ParticleConfig {
            capacity: 32,
            emit_rate: 12.5,
            burst_count: 7,
            lifetime_range: [0.25, 1.5],
            speed_range: [0.1, 3.0],
            direction: [1.0, 2.0, -1.0],
            cone_angle_degrees: 45.0,
            position_jitter: [0.1, 0.2, 0.3],
            gravity: [0.0, -9.81, 0.5],
            drag: 0.15,
            size_start: 0.2,
            size_end: 0.01,
            color_start: [0.1, 0.2, 0.3, 0.9],
            color_end: [0.9, 0.8, 0.7, 0.0],
            rotation_range: [-0.5, 0.5],
            angular_velocity_range: [-2.0, 2.0],
            seed: u64::MAX,
        }
    }

    fn assert_config_eq(actual: &ParticleConfig, expected: &ParticleConfig) {
        assert_eq!(actual.capacity, expected.capacity);
        assert_eq!(actual.emit_rate.to_bits(), expected.emit_rate.to_bits());
        assert_eq!(actual.burst_count, expected.burst_count);
        assert_eq!(
            actual.lifetime_range[0].to_bits(),
            expected.lifetime_range[0].to_bits()
        );
        assert_eq!(
            actual.lifetime_range[1].to_bits(),
            expected.lifetime_range[1].to_bits()
        );
        assert_eq!(
            actual.speed_range[0].to_bits(),
            expected.speed_range[0].to_bits()
        );
        assert_eq!(
            actual.speed_range[1].to_bits(),
            expected.speed_range[1].to_bits()
        );
        for i in 0..3 {
            assert_eq!(
                actual.direction[i].to_bits(),
                expected.direction[i].to_bits()
            );
            assert_eq!(
                actual.position_jitter[i].to_bits(),
                expected.position_jitter[i].to_bits()
            );
            assert_eq!(actual.gravity[i].to_bits(), expected.gravity[i].to_bits());
        }
        assert_eq!(
            actual.cone_angle_degrees.to_bits(),
            expected.cone_angle_degrees.to_bits()
        );
        assert_eq!(actual.drag.to_bits(), expected.drag.to_bits());
        assert_eq!(actual.size_start.to_bits(), expected.size_start.to_bits());
        assert_eq!(actual.size_end.to_bits(), expected.size_end.to_bits());
        for i in 0..4 {
            assert_eq!(
                actual.color_start[i].to_bits(),
                expected.color_start[i].to_bits()
            );
            assert_eq!(
                actual.color_end[i].to_bits(),
                expected.color_end[i].to_bits()
            );
        }
        assert_eq!(
            actual.rotation_range[0].to_bits(),
            expected.rotation_range[0].to_bits()
        );
        assert_eq!(
            actual.rotation_range[1].to_bits(),
            expected.rotation_range[1].to_bits()
        );
        assert_eq!(
            actual.angular_velocity_range[0].to_bits(),
            expected.angular_velocity_range[0].to_bits()
        );
        assert_eq!(
            actual.angular_velocity_range[1].to_bits(),
            expected.angular_velocity_range[1].to_bits()
        );
        assert_eq!(actual.seed, expected.seed);
    }

    #[test]
    fn ogon_config_round_trip_is_canonical_and_preserves_all_fields() {
        let config = sample_full_config();
        let text = config.to_ogon_string().unwrap();
        let text2 = config.to_ogon_string().unwrap();
        assert_eq!(text, text2, "canonical output must be deterministic");
        let parsed = ParticleConfig::from_ogon_string(&text).unwrap();
        assert_config_eq(&parsed, &config);
        assert_eq!(parsed.to_ogon_string().unwrap(), text);

        let mut zero_seed = sample_full_config();
        zero_seed.seed = 0;
        let t0 = zero_seed.to_ogon_string().unwrap();
        assert_config_eq(&ParticleConfig::from_ogon_string(&t0).unwrap(), &zero_seed);
    }

    #[test]
    fn ogon_config_rejects_json_empty_and_broken_input() {
        let valid = sample_full_config().to_ogon_string().unwrap();
        assert!(ParticleConfig::from_ogon_string("").is_err());
        assert_eq!(
            ParticleConfig::from_ogon_string("{\"capacity\":1}").unwrap_err(),
            ParticleError::InvalidOgon
        );
        assert_eq!(
            ParticleConfig::from_ogon_string("#{").unwrap_err(),
            ParticleError::InvalidOgon
        );
        assert!(ParticleConfig::from_ogon_string("not ogon").is_err());
        assert!(
            ParticleConfig::from_ogon_string(&valid.replace("VfxParticleConfig", "Broken"))
                .is_err()
        );
    }

    #[test]
    fn ogon_config_rejects_unknown_missing_duplicate_bad_types_and_ranges() {
        let valid = sample_full_config().to_ogon_string().unwrap();
        let missing = valid.replace("burst_count=7, ", "");
        assert_eq!(
            ParticleConfig::from_ogon_string(&missing).unwrap_err(),
            ParticleError::InvalidOgonValue
        );

        let unknown = valid.replace("burst_count=7, ", "burst_count=7, extra=1, ");
        assert_eq!(
            ParticleConfig::from_ogon_string(&unknown).unwrap_err(),
            ParticleError::InvalidOgonValue
        );

        let duplicate = valid.replace("burst_count=7, ", "burst_count=7, burst_count=8, ");
        assert!(ParticleConfig::from_ogon_string(&duplicate).is_err());

        let bad_type = valid.replace("burst_count=7, ", "burst_count=\"7\", ");
        assert_eq!(
            ParticleConfig::from_ogon_string(&bad_type).unwrap_err(),
            ParticleError::InvalidOgonValue
        );

        let bad_nan = valid.replace("drag=0.15000000596046448, ", "drag=NaN, ");
        assert!(ParticleConfig::from_ogon_string(&bad_nan).is_err());

        let bad_inf = valid.replace("emit_rate=12.5, ", "emit_rate=inf, ");
        assert!(ParticleConfig::from_ogon_string(&bad_inf).is_err());

        let bad_capacity = valid.replace("capacity=32, ", "capacity=0, ");
        let err = ParticleConfig::from_ogon_string(&bad_capacity).unwrap_err();
        assert_eq!(err, ParticleError::InvalidCapacity);

        let bad_limit = valid.replace("capacity=32, ", "capacity=999999, ");
        let err = ParticleConfig::from_ogon_string(&bad_limit).unwrap_err();
        assert_eq!(err, ParticleError::InvalidCapacity);

        let bad_range = valid.replace(
            "lifetime_range=[0.25, 1.5], ",
            "lifetime_range=[2.0, 1.0], ",
        );
        assert_eq!(
            ParticleConfig::from_ogon_string(&bad_range).unwrap_err(),
            ParticleError::InvalidLifetime
        );

        let bad_seed = valid.replace("seed=\"18446744073709551615\", ", "seed=-1, ");
        assert_eq!(
            ParticleConfig::from_ogon_string(&bad_seed).unwrap_err(),
            ParticleError::InvalidOgonValue
        );
    }

    #[test]
    fn preset_and_library_ogon_round_trip_and_builtins() {
        let fire = builtin_fire_preset();
        assert_eq!(fire.name, "fire");
        fire.config.validate().unwrap();
        let smoke = builtin_smoke_preset();
        smoke.config.validate().unwrap();
        let sparks = builtin_sparks_preset();
        sparks.config.validate().unwrap();
        let magic = builtin_magic_preset();
        magic.config.validate().unwrap();

        let mut library = ParticlePresetLibrary::with_builtins();
        assert_eq!(library.len(), 4);
        assert_eq!(
            library.names(),
            vec![
                "fire".to_owned(),
                "magic".to_owned(),
                "smoke".to_owned(),
                "sparks".to_owned()
            ]
        );
        assert!(library.get("fire").is_some());
        assert!(library.get("missing").is_none());

        let custom =
            ParticlePreset::new("custom_fx", Some("desc".to_owned()), sample_full_config())
                .unwrap();
        library.add(custom.clone()).unwrap();
        assert_eq!(library.get("custom_fx"), Some(&custom));
        let err = library.add(custom.clone()).unwrap_err();
        assert_eq!(err, ParticleError::DuplicatePreset);
        library.replace(custom.clone()).unwrap();
        assert_eq!(library.len(), 5);

        let text = library.to_ogon_string().unwrap();
        assert_eq!(text, library.to_ogon_string().unwrap());
        let restored = ParticlePresetLibrary::from_ogon_string(&text).unwrap();
        assert_eq!(restored, library);
        assert_eq!(restored.to_ogon_string().unwrap(), text);

        let preset_text = custom.to_ogon_string().unwrap();
        let preset_restored = ParticlePreset::from_ogon_string(&preset_text).unwrap();
        assert_eq!(preset_restored, custom);

        assert_eq!(
            ParticlePreset::from_ogon_string("#{").unwrap_err(),
            ParticleError::InvalidOgon
        );
        assert_eq!(
            ParticlePresetLibrary::from_ogon_string("{}").unwrap_err(),
            ParticleError::InvalidOgon
        );
        assert_eq!(
            ParticlePreset::new("", None, sample_full_config()).unwrap_err(),
            ParticleError::InvalidPresetName
        );
        assert_eq!(
            ParticlePreset::new("bad name", None, sample_full_config()).unwrap_err(),
            ParticleError::InvalidPresetName
        );

        let broken = preset_text.replace("name=\"custom_fx\",", "name=\"bad name\",");
        assert_eq!(
            ParticlePreset::from_ogon_string(&broken).unwrap_err(),
            ParticleError::InvalidPresetName
        );
    }

    #[test]
    fn snapshot_restore_is_deterministic_and_atomic_on_error() {
        let mut config = base_config();
        config.capacity = 16;
        config.emit_rate = 20.0;
        config.lifetime_range = [0.5, 0.8];
        config.speed_range = [0.5, 1.0];
        config.cone_angle_degrees = 20.0;
        config.seed = 777;
        config.drag = 0.1;
        config.gravity = [0.0, -1.0, 0.0];

        let mut system = ParticleSystem::new(config.clone()).unwrap();
        system.emit_burst(5).unwrap();
        system.update(0.1).unwrap();
        system.pause();
        system.update(0.1).unwrap(); // paused no-op

        let snap = system.snapshot();
        let ogon = snap.to_ogon_string().unwrap();
        let snap2 = ParticleSystemSnapshot::from_ogon_string(&ogon).unwrap();
        assert_eq!(snap2.to_ogon_string().unwrap(), ogon);

        let mut restored = ParticleSystem::new(base_config()).unwrap();
        restored
            .set_emitter_pose(
                Motor::from_axis_angle([0.0, 1.0, 0.0], FRAC_PI_2, [0.0, 0.0, 0.0]).unwrap(),
            )
            .unwrap();
        let pose_before = restored.emitter_pose();
        restored.restore(&snap2).unwrap();
        assert_eq!(
            restored.emitter_pose(),
            pose_before,
            "restore keeps emitter pose"
        );

        let mut control = system.clone();
        let stats_control = control.update(0.2).unwrap();
        let stats_restored = restored.update(0.2).unwrap();
        assert_eq!(stats_control, stats_restored);
        assert_particles_bit_equal(control.particles(), restored.particles());
        assert_eq!(control.alive_count(), restored.alive_count());
        assert_eq!(control.total_spawned(), restored.total_spawned());
        assert_eq!(control.total_dropped(), restored.total_dropped());
        assert_eq!(control.total_expired(), restored.total_expired());

        let before = control.clone();
        let bad = "not ogon";
        let err = control.restore_from_ogon_string(bad).unwrap_err();
        assert_eq!(err, ParticleError::InvalidOgon);
        assert_particles_bit_equal(control.particles(), before.particles());
        assert_eq!(control.config(), before.config());
        assert_eq!(control.paused(), before.paused());

        let broken = ogon.replace("particle_count=16,", "particle_count=15,");
        let err = ParticleSystemSnapshot::from_ogon_string(&broken).unwrap_err();
        assert!(matches!(
            err,
            ParticleError::InvalidOgonValue
                | ParticleError::InvalidOgonLimit
                | ParticleError::InvalidSnapshot
        ));
        let err = control.restore_from_ogon_string(&broken).unwrap_err();
        assert!(matches!(
            err,
            ParticleError::InvalidOgonValue
                | ParticleError::InvalidOgonLimit
                | ParticleError::InvalidSnapshot
                | ParticleError::InvalidOgon
        ));
        assert_particles_bit_equal(control.particles(), before.particles());

        let broken2 = ogon.replace(
            "\"3tone.vfx.particle_snapshot\"",
            "\"3tone.vfx.particle_config\"",
        );
        assert!(ParticleSystemSnapshot::from_ogon_string(&broken2).is_err());
    }
}
