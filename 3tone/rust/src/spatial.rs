//! Mono-to-stereo 3D spatialization backed by `PGA3D` motors (`crate::ga`).
//!
//! # Conventions
//!
//! The listener pose is a [`Motor`] mapping the listener-local frame to world
//! space: `+X` is right, `+Y` is up, and `-Z` is forward. The default listener
//! pose is the identity motor (origin, facing `-Z`). The source pose is a
//! [`Motor`] whose origin (`apply_point([0, 0, 0])`) is the source position;
//! source rotation is preserved but does not affect mono spatialization.
//!
//! All relative geometry is derived through GA operations: the source is
//! transformed into the listener-local frame with the inverse listener motor,
//! distance is the `PGA3D` vector norm, the unit direction is the normalized
//! `PGA3D` vector, and pan/rear projections are scalar parts of geometric
//! products with the local right/forward axes. No duplicate vector math is
//! used for the audio gains.
//!
//! Processing uses caller-owned [`AudioBuffer`]s and performs no allocation. Distance
//! attenuation follows an inverse model with a minimum distance clamp (`0.1`);
//! stereo panning is constant-power based on the source direction projected onto
//! the listener's right axis (`pan = +1` fully right, `-1` fully left, `0`
//! centered), and sources behind the listener (forward projection `< 0`) are
//! attenuated by a factor of `0.7`.
//!
//! # Doppler model
//!
//! Positions are in metres and velocities in metres per second in world space;
//! the speed of sound is in metres per second (`DEFAULT_SPEED_OF_SOUND` is
//! `343.0`, accepted range `MIN_SPEED_OF_SOUND..=MAX_SPEED_OF_SOUND`). Doppler
//! is disabled by default. [`Spatializer::doppler_factor`] returns `1.0` when
//! Doppler is disabled, both velocities are zero, or listener and source
//! positions coincide (`|d| <= 1e-6`). Otherwise `u` is the unit `PGA3D` vector
//! from listener to source (world positions from `apply_point([0, 0, 0])`) and
//! the classical Doppler factor is
//!
//! ```text
//! factor = (c + v_l . u) / (c + v_s . u)
//! ```
//!
//! where `c` is the speed of sound and `v_l . u` / `v_s . u` are the scalar
//! parts of the `PGA3D` geometric products of the listener/source velocity
//! vectors with `u`. Because `u` points from listener to source, a source or
//! listener moving towards the other has a negative/positive projection that
//! yields `factor > 1`, while receding motion yields `factor < 1`. A
//! non-positive denominator (`<= 1e-6`, e.g. a source approaching at or above
//! the speed of sound) returns [`SpatialError::InvalidVelocity`]. The result is
//! clamped to `MIN_DOPPLER_FACTOR..=MAX_DOPPLER_FACTOR` and verified finite.
//! The factor is a pure query for the host/source playback rate: audio
//! processing remains gain-only and does not resample or pitch-shift.

use std::fmt;

use crate::audio::{AudioBuffer, AudioError, AudioSpec};
use crate::audio_nodes::{AudioNodeError, AudioProcessor};
use crate::ga::{Motor, Pga3d};

/// 3D point or vector in metres.
pub type Point3 = [f32; 3];

const DEFAULT_FORWARD: Point3 = [0.0, 0.0, -1.0];
const DEFAULT_UP: Point3 = [0.0, 1.0, 0.0];
const DEFAULT_RIGHT: Point3 = [1.0, 0.0, 0.0];
const LOCAL_FORWARD: [f32; 3] = [0.0, 0.0, -1.0];
const MIN_DISTANCE: f32 = 0.1;
const DISTANCE_FALLOFF: f32 = 0.5;
const REAR_ATTENUATION: f32 = 0.7;
const DOPPLER_DENOMINATOR_EPSILON: f64 = 1.0e-6;
const DIRECTION_EPSILON: f32 = 1.0e-6;

/// Default speed of sound in air (metres per second).
pub const DEFAULT_SPEED_OF_SOUND: f32 = 343.0;
/// Minimum accepted speed of sound (metres per second).
pub const MIN_SPEED_OF_SOUND: f32 = 1.0;
/// Maximum accepted speed of sound (metres per second).
pub const MAX_SPEED_OF_SOUND: f32 = 100_000.0;
/// Lower clamp bound for the Doppler frequency/rate factor.
pub const MIN_DOPPLER_FACTOR: f32 = 0.05;
/// Upper clamp bound for the Doppler frequency/rate factor.
pub const MAX_DOPPLER_FACTOR: f32 = 20.0;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
/// Errors produced by spatial audio pose and Doppler operations.
pub enum SpatialError {
    /// Position contains non-finite components.
    InvalidPosition,
    /// Orientation vectors are zero, parallel, or non-finite.
    InvalidOrientation,
    /// Speed of sound was non-finite or outside
    /// `MIN_SPEED_OF_SOUND..=MAX_SPEED_OF_SOUND`.
    InvalidSpeedOfSound,
    /// A velocity was non-finite, or the Doppler configuration is singular
    /// (denominator `<= 1e-6`) or non-finite.
    InvalidVelocity,
    /// Audio buffer format is incompatible with stereo spatialization.
    SpecMismatch,
}
impl fmt::Display for SpatialError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPosition => {
                f.write_str("ошибка пространственного аудио: некорректная позиция")
            }
            Self::InvalidOrientation => {
                f.write_str("ошибка пространственного аудио: некорректная ориентация")
            }
            Self::InvalidSpeedOfSound => {
                f.write_str("ошибка пространственного аудио: некорректная скорость звука")
            }
            Self::InvalidVelocity => {
                f.write_str("ошибка пространственного аудио: некорректная скорость")
            }
            Self::SpecMismatch => {
                f.write_str("ошибка пространственного аудио: несовпадение аудиоформата")
            }
        }
    }
}
impl std::error::Error for SpatialError {}
impl From<AudioError> for SpatialError {
    fn from(_: AudioError) -> Self {
        Self::SpecMismatch
    }
}

fn is_finite_point(point: Point3) -> bool {
    point.iter().all(|value| value.is_finite())
}

fn is_zero_point(point: Point3) -> bool {
    point.iter().all(|value| *value == 0.0)
}

fn validate_speed_of_sound(value: f32) -> Result<(), SpatialError> {
    if !value.is_finite() || !(MIN_SPEED_OF_SOUND..=MAX_SPEED_OF_SOUND).contains(&value) {
        return Err(SpatialError::InvalidSpeedOfSound);
    }
    Ok(())
}

fn validate_velocity(velocity: Point3) -> Result<(), SpatialError> {
    if !is_finite_point(velocity) {
        return Err(SpatialError::InvalidVelocity);
    }
    Ok(())
}

fn cross(a: Point3, b: Point3) -> Point3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize(vector: Point3) -> Option<Point3> {
    let length = (vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]).sqrt();
    if !length.is_finite() || length <= 1.0e-6 {
        None
    } else {
        Some([vector[0] / length, vector[1] / length, vector[2] / length])
    }
}

/// Listener pose backed by a `PGA3D` motor. Defaults to the origin facing `-Z`
/// with `+Y` up and `+X` right.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpatialListener {
    pose: Motor,
}

impl Default for SpatialListener {
    fn default() -> Self {
        Self {
            pose: Motor::identity(),
        }
    }
}

impl SpatialListener {
    #[must_use]
    /// Create a default listener at the origin facing `-Z`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Listener pose motor mapping listener-local coordinates to world space.
    #[must_use]
    pub fn pose(&self) -> Motor {
        self.pose
    }

    #[must_use]
    /// Return the listener position in metres.
    pub fn position(&self) -> Point3 {
        pose_position(&self.pose)
    }

    #[must_use]
    /// Return the listener forward unit vector.
    pub fn forward(&self) -> Point3 {
        pose_direction(&self.pose, DEFAULT_FORWARD)
    }

    #[must_use]
    /// Return the listener up unit vector.
    pub fn up(&self) -> Point3 {
        pose_direction(&self.pose, DEFAULT_UP)
    }

    #[must_use]
    /// Return the listener right unit vector.
    pub fn right(&self) -> Point3 {
        pose_direction(&self.pose, DEFAULT_RIGHT)
    }

    /// Replace the listener pose atomically after validating its finite rigid
    /// transform. On error the previous pose is unchanged.
    pub fn set_pose(&mut self, pose: Motor) -> Result<(), SpatialError> {
        validate_listener_pose(&pose)?;
        self.pose = pose;
        Ok(())
    }

    /// Replace the listener position while preserving orientation.
    pub fn set_position(&mut self, position: Point3) -> Result<(), SpatialError> {
        if !is_finite_point(position) {
            return Err(SpatialError::InvalidPosition);
        }
        let rotation = self
            .pose
            .to_quaternion()
            .map_err(|_| SpatialError::InvalidOrientation)?;
        let rotation =
            Motor::from_quaternion(rotation).map_err(|_| SpatialError::InvalidOrientation)?;
        let translation = Motor::translation(position[0], position[1], position[2])
            .map_err(|_| SpatialError::InvalidPosition)?;
        let pose = translation
            .compose(&rotation)
            .map_err(|_| SpatialError::InvalidPosition)?;
        validate_listener_pose(&pose)?;
        self.pose = pose;
        Ok(())
    }

    /// Set the view orientation from forward/up vectors. Both are normalized and `up` is
    /// re-orthogonalized against forward, then the orthonormal frame is converted to a
    /// rotation motor while preserving the listener position. Fails without mutating on
    /// zero, parallel, or non-finite axes.
    pub fn set_orientation(&mut self, forward: Point3, up: Point3) -> Result<(), SpatialError> {
        let pose = listener_pose_from_orientation(forward, up, self.position())?;
        validate_listener_pose(&pose)?;
        self.pose = pose;
        Ok(())
    }
}

fn listener_pose_from_orientation(
    forward: Point3,
    up: Point3,
    position: Point3,
) -> Result<Motor, SpatialError> {
    if !is_finite_point(forward) || !is_finite_point(up) || !is_finite_point(position) {
        return Err(SpatialError::InvalidOrientation);
    }
    let forward = normalize(forward).ok_or(SpatialError::InvalidOrientation)?;
    let up = normalize(up).ok_or(SpatialError::InvalidOrientation)?;
    let right = normalize(cross(forward, up)).ok_or(SpatialError::InvalidOrientation)?;
    let orthogonal_up = normalize(cross(right, forward)).ok_or(SpatialError::InvalidOrientation)?;
    // Column-major matrix mapping listener-local axes (+X right, +Y up, -Z forward)
    // into world space, with the listener position as the translation column.
    let matrix = [
        right[0],
        right[1],
        right[2],
        0.0,
        orthogonal_up[0],
        orthogonal_up[1],
        orthogonal_up[2],
        0.0,
        -forward[0],
        -forward[1],
        -forward[2],
        0.0,
        position[0],
        position[1],
        position[2],
        1.0,
    ];
    Motor::from_matrix(matrix).map_err(|_| SpatialError::InvalidOrientation)
}

fn pose_position(pose: &Motor) -> Point3 {
    // Poses stored in this module are validated on construction; the fallback
    // keeps public getters panic-free even for unreachable GA failures.
    pose.apply_point([0.0, 0.0, 0.0]).unwrap_or([0.0, 0.0, 0.0])
}

fn pose_direction(pose: &Motor, direction: Point3) -> Point3 {
    pose.transform_direction(direction).unwrap_or(direction)
}

fn validate_listener_pose(pose: &Motor) -> Result<(), SpatialError> {
    if !pose.multivector().is_finite() {
        return Err(SpatialError::InvalidPosition);
    }
    let position = pose
        .apply_point([0.0, 0.0, 0.0])
        .map_err(|_| SpatialError::InvalidPosition)?;
    if !is_finite_point(position) {
        return Err(SpatialError::InvalidPosition);
    }
    for axis in [DEFAULT_FORWARD, DEFAULT_UP, DEFAULT_RIGHT] {
        let direction = pose
            .transform_direction(axis)
            .map_err(|_| SpatialError::InvalidOrientation)?;
        if !is_finite_point(direction) || normalize(direction).is_none() {
            return Err(SpatialError::InvalidOrientation);
        }
    }
    Ok(())
}

fn validate_source_pose(pose: &Motor) -> Result<(), SpatialError> {
    if !pose.multivector().is_finite() {
        return Err(SpatialError::InvalidPosition);
    }
    let position = pose
        .apply_point([0.0, 0.0, 0.0])
        .map_err(|_| SpatialError::InvalidPosition)?;
    if !is_finite_point(position) {
        return Err(SpatialError::InvalidPosition);
    }
    Ok(())
}

/// Final linear gains for one source/listener configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpatialGains {
    /// Gain applied to the left channel (includes pan, rear and distance attenuation).
    pub left: f32,
    /// Gain applied to the right channel (includes pan, rear and distance attenuation).
    pub right: f32,
    /// Distance attenuation only.
    pub distance_attenuation: f32,
    /// Right-projection pan in `-1..=1` before rear/distance attenuation.
    pub pan: f32,
}

/// Listener and source poses used to spatialize mono input into stereo output.
#[derive(Clone, Debug, PartialEq)]
pub struct Spatializer {
    listener: SpatialListener,
    source_pose: Motor,
    speed_of_sound: f32,
    doppler_enabled: bool,
    listener_velocity: Point3,
    source_velocity: Point3,
}

impl Default for Spatializer {
    fn default() -> Self {
        Self {
            listener: SpatialListener::default(),
            source_pose: Motor::identity(),
            speed_of_sound: DEFAULT_SPEED_OF_SOUND,
            doppler_enabled: false,
            listener_velocity: [0.0, 0.0, 0.0],
            source_velocity: [0.0, 0.0, 0.0],
        }
    }
}

impl Spatializer {
    #[must_use]
    /// Create a default spatializer at the origin with Doppler disabled.
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    /// Return the current spatial listener.
    pub const fn listener(&self) -> &SpatialListener {
        &self.listener
    }

    /// Listener pose motor (listener-local to world).
    #[must_use]
    pub fn listener_pose(&self) -> Motor {
        self.listener.pose()
    }

    /// Source pose motor; its origin is the source world position.
    #[must_use]
    pub fn source_pose(&self) -> Motor {
        self.source_pose
    }

    #[must_use]
    /// Return the source position in metres.
    pub fn source_position(&self) -> Point3 {
        pose_position(&self.source_pose)
    }

    /// Set the listener position in metres.
    pub fn set_listener_position(&mut self, position: Point3) -> Result<(), SpatialError> {
        self.listener.set_position(position)
    }

    /// Set the listener orientation from forward and up vectors.
    pub fn set_listener_orientation(
        &mut self,
        forward: Point3,
        up: Point3,
    ) -> Result<(), SpatialError> {
        self.listener.set_orientation(forward, up)
    }

    /// Set the full listener pose motor atomically. Rejects non-finite or
    /// degenerate poses without changing the previous pose.
    pub fn set_listener_pose(&mut self, pose: Motor) -> Result<(), SpatialError> {
        self.listener.set_pose(pose)
    }

    /// Set the source position in metres.
    pub fn set_source_position(&mut self, position: Point3) -> Result<(), SpatialError> {
        if !is_finite_point(position) {
            return Err(SpatialError::InvalidPosition);
        }
        let pose = Motor::translation(position[0], position[1], position[2])
            .map_err(|_| SpatialError::InvalidPosition)?;
        validate_source_pose(&pose)?;
        self.source_pose = pose;
        Ok(())
    }

    /// Set the full source pose motor atomically. The source origin is the
    /// spatialized position; rejects non-finite or degenerate poses without
    /// changing the previous pose.
    pub fn set_source_pose(&mut self, pose: Motor) -> Result<(), SpatialError> {
        validate_source_pose(&pose)?;
        self.source_pose = pose;
        Ok(())
    }

    /// Set the speed of sound in metres per second. The value must be finite
    /// and within `MIN_SPEED_OF_SOUND..=MAX_SPEED_OF_SOUND`; on error the
    /// previous value is preserved.
    pub fn set_speed_of_sound(&mut self, speed: f32) -> Result<(), SpatialError> {
        validate_speed_of_sound(speed)?;
        self.speed_of_sound = speed;
        Ok(())
    }

    /// Current speed of sound in metres per second.
    #[must_use]
    pub const fn speed_of_sound(&self) -> f32 {
        self.speed_of_sound
    }

    /// Enable or disable Doppler computation. Disabled Doppler always yields
    /// a factor of `1.0`; audio processing is unaffected either way.
    pub fn set_doppler_enabled(&mut self, enabled: bool) {
        self.doppler_enabled = enabled;
    }

    /// Whether Doppler computation is enabled (default `false`).
    #[must_use]
    pub const fn doppler_enabled(&self) -> bool {
        self.doppler_enabled
    }

    /// Set the listener world-space velocity in metres per second. Rejects
    /// non-finite values with [`SpatialError::InvalidVelocity`] without
    /// mutating the previous velocity.
    pub fn set_listener_velocity(&mut self, velocity: Point3) -> Result<(), SpatialError> {
        validate_velocity(velocity)?;
        self.listener_velocity = velocity;
        Ok(())
    }

    /// Listener world-space velocity in metres per second.
    #[must_use]
    pub const fn listener_velocity(&self) -> Point3 {
        self.listener_velocity
    }

    /// Set the source world-space velocity in metres per second. Rejects
    /// non-finite values with [`SpatialError::InvalidVelocity`] without
    /// mutating the previous velocity.
    pub fn set_source_velocity(&mut self, velocity: Point3) -> Result<(), SpatialError> {
        validate_velocity(velocity)?;
        self.source_velocity = velocity;
        Ok(())
    }

    /// Source world-space velocity in metres per second.
    #[must_use]
    pub const fn source_velocity(&self) -> Point3 {
        self.source_velocity
    }

    /// Classical Doppler frequency/playback-rate factor for the current
    /// listener/source positions and velocities.
    ///
    /// Returns `1.0` when Doppler is disabled, both velocities are zero, or
    /// the listener and source positions coincide (`|d| <= 1e-6`). Otherwise
    /// `u` is the unit `PGA3D` direction from listener to source and
    ///
    /// ```text
    /// factor = (c + v_l . u) / (c + v_s . u)
    /// ```
    ///
    /// with speeds in metres per second and projections taken as the scalar
    /// part of the `PGA3D` geometric product. Approaching motion yields a
    /// factor `> 1`; receding motion yields a factor `< 1`. The result is
    /// clamped to `MIN_DOPPLER_FACTOR..=MAX_DOPPLER_FACTOR`. A denominator
    /// `<= 1e-6` (source approaching at or above the speed of sound) or a
    /// non-finite result returns [`SpatialError::InvalidVelocity`]. Performs
    /// no allocation.
    pub fn doppler_factor(&self) -> Result<f32, SpatialError> {
        if !self.doppler_enabled
            || (is_zero_point(self.listener_velocity) && is_zero_point(self.source_velocity))
        {
            return Ok(1.0);
        }
        let listener_position = self.listener.position();
        let source_position = self.source_position();
        let dx = (f64::from(source_position[0]) - f64::from(listener_position[0])) as f32;
        let dy = (f64::from(source_position[1]) - f64::from(listener_position[1])) as f32;
        let dz = (f64::from(source_position[2]) - f64::from(listener_position[2])) as f32;
        let offset = Pga3d::vector(dx, dy, dz).map_err(|_| SpatialError::InvalidPosition)?;
        let distance = offset.norm().map_err(|_| SpatialError::InvalidPosition)?;
        if !distance.is_finite() || distance <= DIRECTION_EPSILON {
            return Ok(1.0);
        }
        let direction = offset
            .normalize()
            .map_err(|_| SpatialError::InvalidPosition)?;
        let listener_velocity = Pga3d::vector(
            self.listener_velocity[0],
            self.listener_velocity[1],
            self.listener_velocity[2],
        )
        .map_err(|_| SpatialError::InvalidVelocity)?;
        let source_velocity = Pga3d::vector(
            self.source_velocity[0],
            self.source_velocity[1],
            self.source_velocity[2],
        )
        .map_err(|_| SpatialError::InvalidVelocity)?;
        let listener_projection = listener_velocity
            .geometric_product(&direction)
            .map_err(|_| SpatialError::InvalidVelocity)?
            .scalar_part();
        let source_projection = source_velocity
            .geometric_product(&direction)
            .map_err(|_| SpatialError::InvalidVelocity)?
            .scalar_part();
        if !listener_projection.is_finite() || !source_projection.is_finite() {
            return Err(SpatialError::InvalidVelocity);
        }
        let c = f64::from(self.speed_of_sound);
        let numerator = c + f64::from(listener_projection);
        let denominator = c + f64::from(source_projection);
        if !numerator.is_finite()
            || !denominator.is_finite()
            || denominator <= DOPPLER_DENOMINATOR_EPSILON
        {
            return Err(SpatialError::InvalidVelocity);
        }
        let factor = numerator / denominator;
        if !factor.is_finite() {
            return Err(SpatialError::InvalidVelocity);
        }
        let factor =
            factor.clamp(f64::from(MIN_DOPPLER_FACTOR), f64::from(MAX_DOPPLER_FACTOR)) as f32;
        if factor.is_finite() {
            Ok(factor)
        } else {
            Err(SpatialError::InvalidVelocity)
        }
    }

    fn try_gains(&self) -> Result<SpatialGains, crate::ga::GaError> {
        let relative_pose = self.listener.pose.inverse()?.compose(&self.source_pose)?;
        let local_point = relative_pose.apply_point([0.0, 0.0, 0.0])?;
        let relative = Pga3d::vector(local_point[0], local_point[1], local_point[2])?;
        let distance = relative.norm()?;
        if !distance.is_finite() {
            return Err(crate::ga::GaError::NonFinite);
        }
        let clamped_distance = distance.max(MIN_DISTANCE);
        let distance_attenuation = 1.0 / (1.0 + clamped_distance * DISTANCE_FALLOFF);
        if !distance_attenuation.is_finite() {
            return Err(crate::ga::GaError::NonFinite);
        }
        let direction = if distance > DIRECTION_EPSILON {
            let normalized = relative.normalize()?;
            if !normalized.is_finite() {
                return Err(crate::ga::GaError::NonFinite);
            }
            normalized
        } else {
            Pga3d::zero()
        };
        let right_axis = Pga3d::vector(1.0, 0.0, 0.0)?;
        let forward_axis = Pga3d::vector(LOCAL_FORWARD[0], LOCAL_FORWARD[1], LOCAL_FORWARD[2])?;
        let pan = direction
            .geometric_product(&right_axis)?
            .scalar_part()
            .clamp(-1.0, 1.0);
        if !pan.is_finite() {
            return Err(crate::ga::GaError::NonFinite);
        }
        let forward_projection = direction.geometric_product(&forward_axis)?.scalar_part();
        if !forward_projection.is_finite() {
            return Err(crate::ga::GaError::NonFinite);
        }
        let behind = if forward_projection < 0.0 {
            REAR_ATTENUATION
        } else {
            1.0
        };
        let angle = (pan + 1.0) * std::f32::consts::FRAC_PI_4;
        let scale = behind * distance_attenuation;
        let left = angle.cos() * scale;
        let right = angle.sin() * scale;
        if !left.is_finite() || !right.is_finite() || !scale.is_finite() {
            return Err(crate::ga::GaError::NonFinite);
        }
        Ok(SpatialGains {
            left,
            right,
            distance_attenuation,
            pan,
        })
    }

    /// Compute current stereo and distance gains for the configured pose.
    ///
    /// Uses only fixed-size GA operations (no allocation). If an extreme pose
    /// causes an internal GA overflow, returns silent zero gains instead of
    /// panicking.
    #[must_use]
    pub fn gains(&self) -> SpatialGains {
        self.try_gains().unwrap_or(SpatialGains {
            left: 0.0,
            right: 0.0,
            distance_attenuation: 0.0,
            pan: 0.0,
        })
    }

    /// Spatialize the first channel of `input` into a stereo `output` buffer. Both buffers
    /// must have the same frame count and sample rate; `output` must have two channels.
    /// No heap allocation occurs on this path.
    pub fn process_mono_to_stereo(
        &self,
        input: &AudioBuffer,
        output: &mut AudioBuffer,
    ) -> Result<(), SpatialError> {
        let input_spec = input.spec();
        let output_spec = output.spec();
        if output_spec.channels != 2
            || input.spec().channels == 0
            || input.frames() != output.frames()
            || input_spec.sample_rate != output_spec.sample_rate
        {
            return Err(SpatialError::SpecMismatch);
        }
        let gains = self.gains();
        let input_channels = usize::from(input_spec.channels);
        let input_samples = input.samples();
        let output_samples = output.samples_mut();
        // Defensive bounds checks: AudioBuffer invariants already guarantee these,
        // but extreme/corrupt states must not panic.
        let input_needed = input.frames().checked_mul(input_channels);
        let output_needed = input.frames().checked_mul(2);
        if input_needed.is_none()
            || output_needed.is_none()
            || input_samples.len() < input_needed.unwrap_or(usize::MAX)
            || output_samples.len() < output_needed.unwrap_or(usize::MAX)
        {
            return Err(SpatialError::SpecMismatch);
        }
        for frame in 0..input.frames() {
            let sample = input_samples[frame * input_channels];
            output_samples[frame * 2] = sample * gains.left;
            output_samples[frame * 2 + 1] = sample * gains.right;
        }
        Ok(())
    }
}

/// In-place [`AudioProcessor`] wrapper: downmixes any interleaved input layout to mono,
/// spatializes it with the configured listener/source pose, and writes stereo (or averaged
/// mono when the output spec has one channel) without allocating during `process`.
pub struct SpatialProcessor {
    spatializer: Spatializer,
    spec: Option<AudioSpec>,
}

impl SpatialProcessor {
    #[must_use]
    /// Create a spatial processor from a configured spatializer.
    pub fn new(spatializer: Spatializer) -> Self {
        Self {
            spatializer,
            spec: None,
        }
    }

    #[must_use]
    /// Return the configured spatializer.
    pub const fn spatializer(&self) -> &Spatializer {
        &self.spatializer
    }

    /// Set the listener position in metres.
    pub fn set_listener_position(&mut self, position: Point3) -> Result<(), SpatialError> {
        self.spatializer.set_listener_position(position)
    }

    /// Set the listener orientation from forward and up vectors.
    pub fn set_listener_orientation(
        &mut self,
        forward: Point3,
        up: Point3,
    ) -> Result<(), SpatialError> {
        self.spatializer.set_listener_orientation(forward, up)
    }

    /// Set the full listener pose motor.
    pub fn set_listener_pose(&mut self, pose: Motor) -> Result<(), SpatialError> {
        self.spatializer.set_listener_pose(pose)
    }

    /// Set the source position in metres.
    pub fn set_source_position(&mut self, position: Point3) -> Result<(), SpatialError> {
        self.spatializer.set_source_position(position)
    }

    /// Set the full source pose motor.
    pub fn set_source_pose(&mut self, pose: Motor) -> Result<(), SpatialError> {
        self.spatializer.set_source_pose(pose)
    }

    /// Set the speed of sound in metres per second.
    pub fn set_speed_of_sound(&mut self, speed: f32) -> Result<(), SpatialError> {
        self.spatializer.set_speed_of_sound(speed)
    }

    #[must_use]
    /// Return the speed of sound in metres per second.
    pub const fn speed_of_sound(&self) -> f32 {
        self.spatializer.speed_of_sound()
    }

    /// Enable or disable Doppler computation.
    pub fn set_doppler_enabled(&mut self, enabled: bool) {
        self.spatializer.set_doppler_enabled(enabled);
    }

    #[must_use]
    /// Whether Doppler computation is enabled.
    pub const fn doppler_enabled(&self) -> bool {
        self.spatializer.doppler_enabled()
    }

    /// Set the listener world velocity in metres per second.
    pub fn set_listener_velocity(&mut self, velocity: Point3) -> Result<(), SpatialError> {
        self.spatializer.set_listener_velocity(velocity)
    }

    #[must_use]
    /// Return the listener world velocity in metres per second.
    pub const fn listener_velocity(&self) -> Point3 {
        self.spatializer.listener_velocity()
    }

    /// Set the source world velocity in metres per second.
    pub fn set_source_velocity(&mut self, velocity: Point3) -> Result<(), SpatialError> {
        self.spatializer.set_source_velocity(velocity)
    }

    #[must_use]
    /// Return the source world velocity in metres per second.
    pub const fn source_velocity(&self) -> Point3 {
        self.spatializer.source_velocity()
    }

    /// Compute the clamped Doppler factor for the current poses and velocities.
    pub fn doppler_factor(&self) -> Result<f32, SpatialError> {
        self.spatializer.doppler_factor()
    }
}

impl AudioProcessor for SpatialProcessor {
    fn prepare(&mut self, spec: AudioSpec) -> Result<(), AudioNodeError> {
        let spec = spec.validate()?;
        self.spec = Some(spec);
        Ok(())
    }

    fn process(&mut self, buffer: &mut AudioBuffer) -> Result<(), AudioNodeError> {
        let spec = self.spec.ok_or(AudioNodeError::NotPrepared)?;
        if buffer.spec() != spec {
            return Err(AudioNodeError::SpecMismatch);
        }
        let channels = usize::from(spec.channels);
        if channels == 0 {
            return Err(AudioNodeError::SpecMismatch);
        }
        let expected_samples = buffer.frames().checked_mul(channels);
        if expected_samples.is_none() || buffer.samples().len() != expected_samples.unwrap_or(0) {
            return Err(AudioNodeError::SpecMismatch);
        }
        let gains = self.spatializer.gains();
        for row in buffer.samples_mut().chunks_exact_mut(channels) {
            let mono = row.iter().sum::<f32>() / channels as f32;
            if !mono.is_finite() {
                // Keep processing deterministic: replace non-finite mono with zero.
                if channels >= 2 {
                    row[0] = 0.0;
                    row[1] = 0.0;
                    row[2..].fill(0.0);
                } else {
                    row[0] = 0.0;
                }
                continue;
            }
            if channels >= 2 {
                row[0] = mono * gains.left;
                row[1] = mono * gains.right;
                row[2..].fill(0.0);
            } else {
                row[0] = (mono * gains.left + mono * gains.right) * 0.5;
            }
        }
        Ok(())
    }

    fn reset(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::AudioSpec;

    fn buffer(spec: AudioSpec, frames: usize) -> AudioBuffer {
        AudioBuffer::new(spec, frames).unwrap()
    }

    fn mono_spec() -> AudioSpec {
        AudioSpec {
            sample_rate: 48_000,
            channels: 1,
            block_size: 64,
        }
    }

    fn stereo_spec() -> AudioSpec {
        AudioSpec {
            sample_rate: 48_000,
            channels: 2,
            block_size: 64,
        }
    }

    fn close(left: f32, right: f32) -> bool {
        (left - right).abs() < 1.0e-5
    }

    fn close_point(actual: Point3, expected: Point3) -> bool {
        actual
            .iter()
            .zip(expected)
            .all(|(left, right)| (left - right).abs() < 1.0e-5)
    }

    #[test]
    fn centered_source_uses_constant_power_gains() {
        let spatializer = Spatializer::new();
        let gains = spatializer.gains();
        let attenuation = 1.0 / 1.05;
        assert!(close(gains.distance_attenuation, attenuation));
        assert!(close(gains.pan, 0.0));
        assert!(close(
            gains.left,
            std::f32::consts::FRAC_1_SQRT_2 * attenuation
        ));
        assert!(close(
            gains.right,
            std::f32::consts::FRAC_1_SQRT_2 * attenuation
        ));
    }

    #[test]
    fn source_on_right_pans_right_and_attenuates_with_distance() {
        let mut spatializer = Spatializer::new();
        spatializer.set_source_position([3.0, 0.0, 0.0]).unwrap();
        let gains = spatializer.gains();
        assert!(close(gains.distance_attenuation, 0.4));
        assert!(close(gains.pan, 1.0));
        assert!(close(gains.left, 0.0));
        assert!(close(gains.right, 0.4));
    }

    #[test]
    fn source_behind_listener_is_attenuated() {
        let mut spatializer = Spatializer::new();
        spatializer.set_source_position([0.0, 0.0, 1.0]).unwrap();
        let gains = spatializer.gains();
        let expected = std::f32::consts::FRAC_1_SQRT_2 * 0.7 / 1.5;
        assert!(close(gains.left, expected));
        assert!(close(gains.right, expected));
        assert!(close(gains.pan, 0.0));
    }

    #[test]
    fn listener_orientation_rotates_pan_axis() {
        let mut spatializer = Spatializer::new();
        spatializer.set_source_position([1.0, 0.0, 0.0]).unwrap();
        // Turn the listener to face +X with +Y up: right becomes +Z.
        spatializer
            .set_listener_orientation([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
            .unwrap();
        let gains = spatializer.gains();
        assert!(close(gains.pan, 0.0));
        assert!(close(gains.left, gains.right));
        // A source at +Z is now on the listener's right.
        spatializer.set_source_position([0.0, 0.0, 2.0]).unwrap();
        let gains = spatializer.gains();
        assert!(close(gains.pan, 1.0));
        assert!(close(gains.left, 0.0));
    }

    #[test]
    fn invalid_pose_is_rejected_without_mutation() {
        let mut listener = SpatialListener::new();
        let original = listener;
        assert_eq!(
            listener.set_position([f32::NAN, 0.0, 0.0]),
            Err(SpatialError::InvalidPosition)
        );
        assert_eq!(
            listener.set_orientation([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            Err(SpatialError::InvalidOrientation)
        );
        assert_eq!(
            listener.set_orientation([0.0, 1.0, 0.0], [0.0, 2.0, 0.0]),
            Err(SpatialError::InvalidOrientation)
        );
        assert_eq!(listener, original);
        let mut spatializer = Spatializer::new();
        assert_eq!(
            spatializer.set_source_position([0.0, f32::INFINITY, 0.0]),
            Err(SpatialError::InvalidPosition)
        );
        assert_eq!(spatializer.source_position(), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn pose_setters_match_position_and_orientation_setters() {
        let listener_pose = Motor::from_axis_angle(
            [0.0, 1.0, 0.0],
            -std::f32::consts::FRAC_PI_2,
            [1.0, 2.0, -3.0],
        )
        .unwrap();
        let forward = listener_pose.transform_direction([0.0, 0.0, -1.0]).unwrap();
        let up = listener_pose.transform_direction([0.0, 1.0, 0.0]).unwrap();

        let mut positional = Spatializer::new();
        positional.set_listener_position([1.0, 2.0, -3.0]).unwrap();
        positional.set_listener_orientation(forward, up).unwrap();
        positional.set_source_position([4.0, 0.0, -1.0]).unwrap();

        let source_pose = Motor::translation(4.0, 0.0, -1.0).unwrap();
        let mut posed = Spatializer::new();
        posed.set_listener_pose(listener_pose).unwrap();
        posed.set_source_pose(source_pose).unwrap();

        assert!(close_point(posed.listener().position(), [1.0, 2.0, -3.0]));
        assert!(close_point(
            posed.listener().forward(),
            positional.listener().forward()
        ));
        assert!(close_point(
            posed.listener().up(),
            positional.listener().up()
        ));
        assert!(close_point(
            posed.listener().right(),
            positional.listener().right()
        ));
        assert!(close_point(
            posed.source_position(),
            positional.source_position()
        ));
        assert!(posed
            .listener_pose()
            .approx_eq(&positional.listener_pose(), 1.0e-5));
        assert!(posed
            .source_pose()
            .approx_eq(&positional.source_pose(), 1.0e-5));

        let posed_gains = posed.gains();
        let positional_gains = positional.gains();
        assert!(close(posed_gains.left, positional_gains.left));
        assert!(close(posed_gains.right, positional_gains.right));
        assert!(close(posed_gains.pan, positional_gains.pan));
        assert!(close(
            posed_gains.distance_attenuation,
            positional_gains.distance_attenuation
        ));
    }

    #[test]
    fn composed_rotation_and_translation_spatialize_in_listener_frame() {
        // Listener at (1, 0, 0) facing +X; the right axis becomes +Z.
        let listener_pose = Motor::from_axis_angle(
            [0.0, 1.0, 0.0],
            -std::f32::consts::FRAC_PI_2,
            [1.0, 0.0, 0.0],
        )
        .unwrap();
        let mut spatializer = Spatializer::new();
        spatializer.set_listener_pose(listener_pose).unwrap();
        assert!(close_point(
            spatializer.listener().forward(),
            [1.0, 0.0, 0.0]
        ));
        assert!(close_point(spatializer.listener().right(), [0.0, 0.0, 1.0]));
        assert!(close_point(spatializer.listener().up(), [0.0, 1.0, 0.0]));

        // Source pose with its own rotation still places the origin at (1, 0, 2).
        let source_pose = Motor::from_axis_angle(
            [0.0, 0.0, 1.0],
            std::f32::consts::FRAC_PI_2,
            [1.0, 0.0, 2.0],
        )
        .unwrap();
        spatializer.set_source_pose(source_pose).unwrap();
        assert!(close_point(spatializer.source_position(), [1.0, 0.0, 2.0]));

        let gains = spatializer.gains();
        assert!(close(gains.pan, 1.0));
        assert!(close(gains.left, 0.0));
        assert!(close(gains.distance_attenuation, 0.5));
        assert!(close(gains.right, 0.5));

        // A transformed direction is independent of the motor translation.
        let source_rotation = Motor::translation(9.0, 8.0, 7.0).unwrap();
        assert!(close_point(
            source_rotation
                .transform_direction([0.0, 0.0, -1.0])
                .unwrap(),
            [0.0, 0.0, -1.0]
        ));
    }

    #[test]
    fn spatializer_pose_errors_are_atomic() {
        let mut spatializer = Spatializer::new();
        spatializer
            .set_listener_pose(
                Motor::from_axis_angle(
                    [0.0, 1.0, 0.0],
                    -std::f32::consts::FRAC_PI_2,
                    [1.0, 0.0, 0.0],
                )
                .unwrap(),
            )
            .unwrap();
        spatializer
            .set_source_pose(Motor::translation(1.0, 0.0, 2.0).unwrap())
            .unwrap();
        let original_listener = spatializer.listener_pose();
        let original_source = spatializer.source_pose();
        let original_gains = spatializer.gains();

        assert_eq!(
            spatializer.set_listener_position([f32::NAN, 0.0, 0.0]),
            Err(SpatialError::InvalidPosition)
        );
        assert_eq!(
            spatializer.set_listener_orientation([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            Err(SpatialError::InvalidOrientation)
        );
        assert_eq!(
            spatializer.set_listener_orientation([0.0, 1.0, 0.0], [0.0, 2.0, 0.0]),
            Err(SpatialError::InvalidOrientation)
        );
        assert_eq!(
            spatializer.set_listener_orientation([0.0, f32::INFINITY, 0.0], [0.0, 1.0, 0.0]),
            Err(SpatialError::InvalidOrientation)
        );
        assert_eq!(
            spatializer.set_source_position([0.0, 0.0, f32::NAN]),
            Err(SpatialError::InvalidPosition)
        );

        assert_eq!(spatializer.listener_pose(), original_listener);
        assert_eq!(spatializer.source_pose(), original_source);
        assert_eq!(spatializer.gains(), original_gains);
    }

    #[test]
    fn process_spatializes_samples_without_changing_other_channels() {
        let mut spatializer = Spatializer::new();
        spatializer.set_source_position([2.0, 0.0, 0.0]).unwrap();
        let mut input = buffer(mono_spec(), 3);
        for (index, sample) in input.samples_mut().iter_mut().enumerate() {
            *sample = [0.5, -0.25, 1.0][index];
        }
        let mut output = buffer(stereo_spec(), 3);
        spatializer
            .process_mono_to_stereo(&input, &mut output)
            .unwrap();
        let gains = spatializer.gains();
        for frame in 0..3 {
            let expected = input.channel_sample(0, frame).unwrap();
            assert!(close(
                output.channel_sample(0, frame).unwrap(),
                expected * gains.left
            ));
            assert!(close(
                output.channel_sample(1, frame).unwrap(),
                expected * gains.right
            ));
        }
    }

    #[test]
    fn process_rejects_mismatched_buffers() {
        let spatializer = Spatializer::new();
        let input = buffer(mono_spec(), 4);
        let mut short_output = buffer(stereo_spec(), 3);
        assert_eq!(
            spatializer.process_mono_to_stereo(&input, &mut short_output),
            Err(SpatialError::SpecMismatch)
        );
        let mut mono_output = buffer(mono_spec(), 4);
        assert_eq!(
            spatializer.process_mono_to_stereo(&input, &mut mono_output),
            Err(SpatialError::SpecMismatch)
        );
        let other_rate = AudioSpec {
            sample_rate: 44_100,
            ..stereo_spec()
        };
        let mut wrong_rate = buffer(other_rate, 4);
        assert_eq!(
            spatializer.process_mono_to_stereo(&input, &mut wrong_rate),
            Err(SpatialError::SpecMismatch)
        );
    }

    #[test]
    fn spatial_processor_handles_stereo_and_mono_outputs_deterministically() {
        let mut spatializer = Spatializer::new();
        spatializer.set_source_position([2.0, 0.0, 0.0]).unwrap();
        let gains = spatializer.gains();

        // Stereo output downmixes interleaved stereo input to mono first.
        let mut stereo = SpatialProcessor::new(spatializer.clone());
        assert!(matches!(
            stereo.process(&mut buffer(stereo_spec(), 2)),
            Err(AudioNodeError::NotPrepared)
        ));
        stereo.prepare(stereo_spec()).unwrap();
        let mut stereo_buffer = buffer(stereo_spec(), 2);
        stereo_buffer
            .samples_mut()
            .copy_from_slice(&[1.0, 3.0, -1.0, 1.0]);
        stereo.process(&mut stereo_buffer).unwrap();
        assert!(close(stereo_buffer.samples()[0], 2.0 * gains.left));
        assert!(close(stereo_buffer.samples()[1], 2.0 * gains.right));
        assert!(close(stereo_buffer.samples()[2], 0.0));
        assert!(close(stereo_buffer.samples()[3], 0.0));

        let mut wrong_spec = buffer(mono_spec(), 2);
        assert!(matches!(
            stereo.process(&mut wrong_spec),
            Err(AudioNodeError::SpecMismatch)
        ));

        // Mono output averages left and right gains.
        let mut mono = SpatialProcessor::new(spatializer);
        mono.prepare(mono_spec()).unwrap();
        let mut mono_buffer = buffer(mono_spec(), 2);
        mono_buffer.samples_mut().copy_from_slice(&[2.0, 4.0]);
        mono.process(&mut mono_buffer).unwrap();
        let mono_gain = (gains.left + gains.right) * 0.5;
        assert!(close(mono_buffer.samples()[0], 2.0 * mono_gain));
        assert!(close(mono_buffer.samples()[1], 4.0 * mono_gain));

        // reset is a no-op: processing again yields identical output.
        let mut repeated = buffer(mono_spec(), 2);
        repeated.samples_mut().copy_from_slice(&[2.0, 4.0]);
        mono.reset();
        mono.process(&mut repeated).unwrap();
        assert_eq!(mono_buffer.samples(), repeated.samples());
    }

    #[test]
    fn doppler_disabled_ignores_positions_and_velocities() {
        let mut spatializer = Spatializer::new();
        assert!(!spatializer.doppler_enabled());
        assert_eq!(spatializer.speed_of_sound(), DEFAULT_SPEED_OF_SOUND);
        assert_eq!(spatializer.listener_velocity(), [0.0, 0.0, 0.0]);
        assert_eq!(spatializer.source_velocity(), [0.0, 0.0, 0.0]);
        spatializer.set_source_position([10.0, 0.0, 0.0]).unwrap();
        spatializer.set_source_velocity([-30.0, 0.0, 0.0]).unwrap();
        spatializer.set_listener_velocity([20.0, 0.0, 0.0]).unwrap();
        assert!(close(spatializer.doppler_factor().unwrap(), 1.0));
    }

    #[test]
    fn doppler_x_axis_signs_match_classical_formula() {
        let mut spatializer = Spatializer::new();
        spatializer.set_speed_of_sound(340.0).unwrap();
        spatializer.set_source_position([10.0, 0.0, 0.0]).unwrap();
        spatializer.set_doppler_enabled(true);
        assert!(spatializer.doppler_enabled());
        assert!(close(spatializer.doppler_factor().unwrap(), 1.0));

        // u = +X. Source approaching listener (-X) -> c / (c - 10) > 1.
        spatializer.set_source_velocity([-10.0, 0.0, 0.0]).unwrap();
        assert!(close(spatializer.doppler_factor().unwrap(), 340.0 / 330.0));
        assert!(spatializer.doppler_factor().unwrap() > 1.0);

        // Source receding (+X) -> c / (c + 10) < 1.
        spatializer.set_source_velocity([10.0, 0.0, 0.0]).unwrap();
        assert!(close(spatializer.doppler_factor().unwrap(), 340.0 / 350.0));
        assert!(spatializer.doppler_factor().unwrap() < 1.0);

        spatializer.set_source_velocity([0.0, 0.0, 0.0]).unwrap();

        // Listener approaching source (+X) -> (c + 10) / c > 1.
        spatializer.set_listener_velocity([10.0, 0.0, 0.0]).unwrap();
        assert!(close(spatializer.doppler_factor().unwrap(), 350.0 / 340.0));

        // Listener receding from source (-X) -> (c - 10) / c < 1.
        spatializer
            .set_listener_velocity([-10.0, 0.0, 0.0])
            .unwrap();
        assert!(close(spatializer.doppler_factor().unwrap(), 330.0 / 340.0));

        // Both moving: listener +X and source -X -> (c + 10) / (c - 10).
        spatializer.set_listener_velocity([10.0, 0.0, 0.0]).unwrap();
        spatializer.set_source_velocity([-10.0, 0.0, 0.0]).unwrap();
        assert!(close(spatializer.doppler_factor().unwrap(), 350.0 / 330.0));

        // Source on -X: u = -X, so approaching velocity is +X.
        let mut left = Spatializer::new();
        left.set_speed_of_sound(340.0).unwrap();
        left.set_source_position([-10.0, 0.0, 0.0]).unwrap();
        left.set_doppler_enabled(true);
        left.set_source_velocity([10.0, 0.0, 0.0]).unwrap();
        assert!(close(left.doppler_factor().unwrap(), 340.0 / 330.0));
        left.set_source_velocity([-10.0, 0.0, 0.0]).unwrap();
        assert!(close(left.doppler_factor().unwrap(), 340.0 / 350.0));
    }

    #[test]
    fn doppler_transverse_velocity_is_neutral() {
        let mut spatializer = Spatializer::new();
        spatializer.set_source_position([10.0, 0.0, 0.0]).unwrap();
        spatializer.set_doppler_enabled(true);
        spatializer.set_source_velocity([0.0, 7.0, 0.0]).unwrap();
        assert!(close(spatializer.doppler_factor().unwrap(), 1.0));
        spatializer.set_listener_velocity([0.0, 0.0, -3.0]).unwrap();
        assert!(close(spatializer.doppler_factor().unwrap(), 1.0));
        spatializer.set_source_velocity([0.0, -4.0, 9.0]).unwrap();
        spatializer.set_listener_velocity([0.0, 5.0, -2.0]).unwrap();
        assert!(close(spatializer.doppler_factor().unwrap(), 1.0));
    }

    #[test]
    fn doppler_oblique_direction_uses_ga_projection_and_world_positions() {
        let mut spatializer = Spatializer::new();
        spatializer.set_speed_of_sound(340.0).unwrap();
        spatializer.set_listener_position([1.0, 2.0, -1.0]).unwrap();
        spatializer.set_source_position([4.0, 6.0, -1.0]).unwrap();
        spatializer.set_doppler_enabled(true);
        // u = (0.6, 0.8, 0), speed 10 along -u is (-6, -8, 0).
        spatializer.set_source_velocity([-6.0, -8.0, 0.0]).unwrap();
        assert!(close(spatializer.doppler_factor().unwrap(), 340.0 / 330.0));
        spatializer.set_source_velocity([6.0, 8.0, 0.0]).unwrap();
        assert!(close(spatializer.doppler_factor().unwrap(), 340.0 / 350.0));
        // Velocity (8, -6, 0) is perpendicular to u: dot = 0.
        spatializer.set_source_velocity([8.0, -6.0, 0.0]).unwrap();
        assert!(close(spatializer.doppler_factor().unwrap(), 1.0));
        spatializer.set_source_velocity([0.0, 0.0, 0.0]).unwrap();
        // Listener velocity (3, 4, 0) projects to +5 along u -> (c + 5) / c.
        spatializer.set_listener_velocity([3.0, 4.0, 0.0]).unwrap();
        assert!(close(spatializer.doppler_factor().unwrap(), 345.0 / 340.0));
        spatializer
            .set_listener_velocity([-6.0, -8.0, 0.0])
            .unwrap();
        assert!(close(spatializer.doppler_factor().unwrap(), 330.0 / 340.0));
    }

    #[test]
    fn speed_of_sound_validation_boundaries_and_effect() {
        let mut spatializer = Spatializer::new();
        spatializer.set_source_position([10.0, 0.0, 0.0]).unwrap();
        spatializer.set_doppler_enabled(true);
        spatializer.set_source_velocity([-10.0, 0.0, 0.0]).unwrap();
        assert!(close(
            spatializer.doppler_factor().unwrap(),
            DEFAULT_SPEED_OF_SOUND / (DEFAULT_SPEED_OF_SOUND - 10.0)
        ));

        spatializer.set_speed_of_sound(340.0).unwrap();
        assert_eq!(spatializer.speed_of_sound(), 340.0);
        assert!(close(spatializer.doppler_factor().unwrap(), 340.0 / 330.0));

        for invalid in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -1.0,
            MIN_SPEED_OF_SOUND - 0.5,
            MAX_SPEED_OF_SOUND + 1.0,
        ] {
            assert_eq!(
                spatializer.set_speed_of_sound(invalid),
                Err(SpatialError::InvalidSpeedOfSound)
            );
            assert_eq!(spatializer.speed_of_sound(), 340.0);
        }

        spatializer.set_speed_of_sound(MIN_SPEED_OF_SOUND).unwrap();
        assert_eq!(spatializer.speed_of_sound(), MIN_SPEED_OF_SOUND);
        spatializer.set_speed_of_sound(MAX_SPEED_OF_SOUND).unwrap();
        assert_eq!(spatializer.speed_of_sound(), MAX_SPEED_OF_SOUND);
        spatializer.set_speed_of_sound(340.0).unwrap();
        assert!(close(spatializer.doppler_factor().unwrap(), 340.0 / 330.0));
    }

    #[test]
    fn velocity_validation_rejects_non_finite_without_mutation() {
        let mut spatializer = Spatializer::new();
        spatializer.set_listener_velocity([1.0, 2.0, 3.0]).unwrap();
        spatializer.set_source_velocity([-4.0, 5.0, -6.0]).unwrap();
        assert_eq!(spatializer.listener_velocity(), [1.0, 2.0, 3.0]);
        assert_eq!(spatializer.source_velocity(), [-4.0, 5.0, -6.0]);

        for invalid in [
            [f32::NAN, 0.0, 0.0],
            [0.0, f32::INFINITY, 0.0],
            [0.0, 0.0, f32::NEG_INFINITY],
        ] {
            assert_eq!(
                spatializer.set_listener_velocity(invalid),
                Err(SpatialError::InvalidVelocity)
            );
            assert_eq!(
                spatializer.set_source_velocity(invalid),
                Err(SpatialError::InvalidVelocity)
            );
        }
        assert_eq!(spatializer.listener_velocity(), [1.0, 2.0, 3.0]);
        assert_eq!(spatializer.source_velocity(), [-4.0, 5.0, -6.0]);
    }

    #[test]
    fn doppler_coincident_positions_return_one() {
        let mut spatializer = Spatializer::new();
        spatializer.set_speed_of_sound(340.0).unwrap();
        spatializer.set_doppler_enabled(true);
        spatializer.set_source_velocity([-10.0, 0.0, 0.0]).unwrap();
        spatializer.set_listener_velocity([10.0, 0.0, 0.0]).unwrap();
        assert!(close(spatializer.doppler_factor().unwrap(), 1.0));

        spatializer.set_source_position([1.0e-7, 0.0, 0.0]).unwrap();
        assert!(close(spatializer.doppler_factor().unwrap(), 1.0));

        spatializer.set_source_position([1.0e-5, 0.0, 0.0]).unwrap();
        assert!(close(spatializer.doppler_factor().unwrap(), 350.0 / 330.0));
    }

    #[test]
    fn doppler_clamps_and_rejects_supersonic_approach() {
        let mut spatializer = Spatializer::new();
        spatializer.set_speed_of_sound(340.0).unwrap();
        spatializer.set_source_position([10.0, 0.0, 0.0]).unwrap();
        spatializer.set_doppler_enabled(true);

        // Source approaching at c - 1: factor c / 1 = 340 -> clamped to MAX.
        spatializer.set_source_velocity([-339.0, 0.0, 0.0]).unwrap();
        assert!(close(
            spatializer.doppler_factor().unwrap(),
            MAX_DOPPLER_FACTOR
        ));

        // Listener moving very fast towards the source also clamps to MAX.
        spatializer.set_source_velocity([0.0, 0.0, 0.0]).unwrap();
        spatializer
            .set_listener_velocity([10_000.0, 0.0, 0.0])
            .unwrap();
        assert!(close(
            spatializer.doppler_factor().unwrap(),
            MAX_DOPPLER_FACTOR
        ));

        // Source receding very fast: factor < 0.05 -> clamped to MIN.
        spatializer.set_listener_velocity([0.0, 0.0, 0.0]).unwrap();
        spatializer
            .set_source_velocity([10_000.0, 0.0, 0.0])
            .unwrap();
        assert!(close(
            spatializer.doppler_factor().unwrap(),
            MIN_DOPPLER_FACTOR
        ));

        // Source approaching at or above c is singular/non-physical.
        for velocity in [-340.0, -341.0, -1.0e9] {
            spatializer
                .set_source_velocity([velocity, 0.0, 0.0])
                .unwrap();
            assert_eq!(
                spatializer.doppler_factor(),
                Err(SpatialError::InvalidVelocity)
            );
        }
    }

    #[test]
    fn spatial_processor_delegates_doppler_and_process_stays_gain_only() {
        let mut processor = SpatialProcessor::new(Spatializer::new());
        assert_eq!(processor.speed_of_sound(), DEFAULT_SPEED_OF_SOUND);
        assert!(!processor.doppler_enabled());
        assert_eq!(processor.listener_velocity(), [0.0, 0.0, 0.0]);
        assert_eq!(processor.source_velocity(), [0.0, 0.0, 0.0]);
        assert_eq!(
            processor.set_speed_of_sound(f32::NAN),
            Err(SpatialError::InvalidSpeedOfSound)
        );
        assert_eq!(processor.speed_of_sound(), DEFAULT_SPEED_OF_SOUND);

        processor.set_speed_of_sound(340.0).unwrap();
        processor.set_doppler_enabled(true);
        processor.set_source_position([10.0, 0.0, 0.0]).unwrap();
        processor.set_source_velocity([-10.0, 0.0, 0.0]).unwrap();
        processor.set_listener_velocity([2.0, 0.0, 0.0]).unwrap();
        assert!(processor.doppler_enabled());
        assert_eq!(processor.speed_of_sound(), 340.0);
        assert_eq!(processor.source_velocity(), [-10.0, 0.0, 0.0]);
        assert_eq!(processor.listener_velocity(), [2.0, 0.0, 0.0]);
        assert!(close(processor.doppler_factor().unwrap(), 342.0 / 330.0));

        let mut expected = Spatializer::new();
        expected.set_speed_of_sound(340.0).unwrap();
        expected.set_doppler_enabled(true);
        expected.set_source_position([10.0, 0.0, 0.0]).unwrap();
        expected.set_source_velocity([-10.0, 0.0, 0.0]).unwrap();
        expected.set_listener_velocity([2.0, 0.0, 0.0]).unwrap();
        assert!(close(
            processor.doppler_factor().unwrap(),
            expected.doppler_factor().unwrap()
        ));

        assert_eq!(
            processor.set_source_velocity([f32::NAN, 0.0, 0.0]),
            Err(SpatialError::InvalidVelocity)
        );
        processor.set_source_velocity([-340.0, 0.0, 0.0]).unwrap();
        assert_eq!(
            processor.doppler_factor(),
            Err(SpatialError::InvalidVelocity)
        );

        // Doppler configuration does not alter gain-only processing.
        processor.set_source_velocity([-10.0, 0.0, 0.0]).unwrap();
        let gains = processor.spatializer().gains();
        processor.prepare(stereo_spec()).unwrap();
        let mut output = buffer(stereo_spec(), 2);
        output.samples_mut().copy_from_slice(&[1.0, 3.0, -2.0, 2.0]);
        processor.process(&mut output).unwrap();
        assert!(close(output.samples()[0], 2.0 * gains.left));
        assert!(close(output.samples()[1], 2.0 * gains.right));
        assert!(close(output.samples()[2], 0.0));
        assert!(close(output.samples()[3], 0.0));
    }

    #[test]
    fn spatial_error_display_and_error_trait_cover_new_variants() {
        let speed = SpatialError::InvalidSpeedOfSound;
        let velocity = SpatialError::InvalidVelocity;
        let speed_text = speed.to_string();
        let velocity_text = velocity.to_string();
        assert!(speed_text.contains("скорость звука"));
        assert!(velocity_text.contains("скорость"));
        assert!(speed_text
            .chars()
            .any(|ch| ('\u{0400}'..='\u{04FF}').contains(&ch)));
        assert!(velocity_text
            .chars()
            .any(|ch| ('\u{0400}'..='\u{04FF}').contains(&ch)));
        let boxed_speed: Box<dyn std::error::Error> = Box::new(speed);
        let boxed_velocity: Box<dyn std::error::Error> = Box::new(velocity);
        assert!(!boxed_speed.to_string().is_empty());
        assert!(!boxed_velocity.to_string().is_empty());
    }

    #[test]
    fn benchmark_smoke_spatial_deterministic_checksum() {
        // Deterministic smoke workload (no wall-clock time): poses, gains, Doppler, process.
        fn checksum_gains(gains: SpatialGains) -> u64 {
            fn mix(acc: &mut u64, bytes: &[u8]) {
                for &b in bytes {
                    *acc ^= u64::from(b);
                    *acc = acc.wrapping_mul(1_099_511_628_211u64);
                }
            }
            let mut acc: u64 = 14_695_981_039_346_656_037u64;
            mix(&mut acc, &gains.left.to_bits().to_le_bytes());
            mix(&mut acc, &gains.right.to_bits().to_le_bytes());
            mix(
                &mut acc,
                &gains.distance_attenuation.to_bits().to_le_bytes(),
            );
            mix(&mut acc, &gains.pan.to_bits().to_le_bytes());
            acc
        }

        let mut spatializer = Spatializer::new();
        spatializer.set_listener_position([1.0, 2.0, -3.0]).unwrap();
        spatializer
            .set_listener_orientation([0.0, 0.0, -1.0], [0.0, 1.0, 0.0])
            .unwrap();
        spatializer.set_source_position([4.0, 0.0, -1.0]).unwrap();
        spatializer.set_speed_of_sound(343.0).unwrap();
        spatializer.set_doppler_enabled(true);
        spatializer.set_source_velocity([-5.0, 1.0, 2.0]).unwrap();
        spatializer.set_listener_velocity([3.0, -1.0, 0.5]).unwrap();

        let gains = spatializer.gains();
        let c1 = checksum_gains(gains);
        // Repeated gains are deterministic.
        let c2 = checksum_gains(spatializer.gains());
        assert_eq!(c1, c2);
        assert!(gains.left.is_finite());
        assert!(gains.right.is_finite());
        assert!(gains.distance_attenuation.is_finite());
        assert!(gains.pan.is_finite() && (-1.0..=1.0).contains(&gains.pan));

        let factor = spatializer.doppler_factor().unwrap();
        assert!(factor.is_finite());
        assert!((MIN_DOPPLER_FACTOR..=MAX_DOPPLER_FACTOR).contains(&factor));

        // Processing determinism.
        let mut input = AudioBuffer::new(mono_spec(), 8).unwrap();
        for (i, s) in input.samples_mut().iter_mut().enumerate() {
            *s = (i as f32) * 0.125 - 0.5;
        }
        let mut out_a = AudioBuffer::new(stereo_spec(), 8).unwrap();
        let mut out_b = AudioBuffer::new(stereo_spec(), 8).unwrap();
        spatializer
            .process_mono_to_stereo(&input, &mut out_a)
            .unwrap();
        spatializer
            .process_mono_to_stereo(&input, &mut out_b)
            .unwrap();
        assert_eq!(out_a.samples(), out_b.samples());

        // SpatialProcessor round-trip determinism.
        let mut processor = SpatialProcessor::new(spatializer.clone());
        processor.prepare(stereo_spec()).unwrap();
        let mut buf = AudioBuffer::new(stereo_spec(), 4).unwrap();
        buf.samples_mut()
            .copy_from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        processor.process(&mut buf).unwrap();
        let first = buf.samples().to_vec();
        let mut buf2 = AudioBuffer::new(stereo_spec(), 4).unwrap();
        buf2.samples_mut()
            .copy_from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        processor.process(&mut buf2).unwrap();
        assert_eq!(first, buf2.samples());

        // Extreme finite positions must not panic and must yield finite or zero gains.
        let mut extreme = Spatializer::new();
        extreme
            .set_source_position([1.0e20, -1.0e20, 1.0e20])
            .unwrap();
        let g = extreme.gains();
        assert!(g.left.is_finite() || g.left == 0.0);
        assert!(g.right.is_finite() || g.right == 0.0);
        assert!(g.distance_attenuation.is_finite() || g.distance_attenuation == 0.0);

        // Coincident positions yield centered finite gains.
        let coincident = Spatializer::new();
        let gc = coincident.gains();
        assert!(gc.pan.is_finite());
        assert!(gc.left.is_finite() && gc.right.is_finite());

        // Invalid inputs are rejected without panic.
        assert!(spatializer
            .set_source_position([f32::NAN, 0.0, 0.0])
            .is_err());
        assert!(spatializer.set_speed_of_sound(0.0).is_err());
        assert!(spatializer
            .set_listener_velocity([f32::INFINITY, 0.0, 0.0])
            .is_err());
        assert!(spatializer.doppler_factor().is_ok() || spatializer.doppler_factor().is_err());
    }

    #[test]
    fn spatial_hardening_extreme_and_invalid_paths() {
        // Gains remain finite for very large but finite coordinates.
        let mut s = Spatializer::new();
        s.set_source_position([1.0e10, 0.0, 0.0]).unwrap();
        let g = s.gains();
        assert!(g.left.is_finite());
        assert!(g.right.is_finite());
        assert!(g.distance_attenuation.is_finite());
        assert!(g.pan.is_finite());

        // Zero-distance source yields centered gains (distance clamped to MIN_DISTANCE).
        let c = Spatializer::new();
        let gc = c.gains();
        assert!(close(gc.pan, 0.0));
        assert!(gc.left.is_finite() && gc.right.is_finite());

        // Listener orientation rejects parallel/zero axes.
        let mut l = SpatialListener::new();
        assert_eq!(
            l.set_orientation([1.0, 0.0, 0.0], [2.0, 0.0, 0.0]),
            Err(SpatialError::InvalidOrientation)
        );
        assert_eq!(
            l.set_orientation([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            Err(SpatialError::InvalidOrientation)
        );

        // set_listener_pose rejects non-finite motor.
        let bad_motor = Motor::translation(f32::NAN, 0.0, 0.0);
        // translation may reject NaN; if it succeeds, set_pose must reject.
        if let Ok(m) = bad_motor {
            let mut sp = Spatializer::new();
            assert!(sp.set_listener_pose(m).is_err());
        }

        // process_mono_to_stereo rejects empty? zero frames allowed.
        let spatializer = Spatializer::new();
        let input = AudioBuffer::new(mono_spec(), 0).unwrap();
        let mut output = AudioBuffer::new(stereo_spec(), 0).unwrap();
        assert!(spatializer
            .process_mono_to_stereo(&input, &mut output)
            .is_ok());

        // process_mono_to_stereo rejects channel count mismatch.
        let input2 = AudioBuffer::new(mono_spec(), 2).unwrap();
        let mut bad_out = AudioBuffer::new(mono_spec(), 2).unwrap();
        assert_eq!(
            spatializer.process_mono_to_stereo(&input2, &mut bad_out),
            Err(SpatialError::SpecMismatch)
        );

        // SpatialProcessor not prepared.
        let mut proc = SpatialProcessor::new(Spatializer::new());
        let mut b = AudioBuffer::new(stereo_spec(), 2).unwrap();
        assert!(matches!(
            proc.process(&mut b),
            Err(AudioNodeError::NotPrepared)
        ));

        // Prepare and process mono output.
        proc.prepare(mono_spec()).unwrap();
        let mut mb = AudioBuffer::new(mono_spec(), 2).unwrap();
        mb.samples_mut().copy_from_slice(&[1.0, 2.0]);
        proc.process(&mut mb).unwrap();
        assert!(mb.samples()[0].is_finite() && mb.samples()[1].is_finite());

        // Doppler: coincident positions return 1.0 even with velocities.
        let mut d = Spatializer::new();
        d.set_speed_of_sound(340.0).unwrap();
        d.set_doppler_enabled(true);
        d.set_source_velocity([-10.0, 0.0, 0.0]).unwrap();
        d.set_listener_velocity([10.0, 0.0, 0.0]).unwrap();
        assert!(close(d.doppler_factor().unwrap(), 1.0));

        // Doppler: invalid speed rejected.
        let mut d2 = Spatializer::new();
        assert_eq!(
            d2.set_speed_of_sound(f32::NAN),
            Err(SpatialError::InvalidSpeedOfSound)
        );

        // Determinism: repeated gains identical.
        let mut det = Spatializer::new();
        det.set_source_position([2.0, -1.0, 3.0]).unwrap();
        assert_eq!(det.gains(), det.gains());
    }
}
