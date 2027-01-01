//! Third-person / first-person collision-aware camera for Knight and Kitten (CAM-001).
//!
//! Design goals:
//! - Deterministic, fixed-`dt` friendly updates (no system time).
//! - No heap allocations in [`CharacterCamera::update`].
//! - Typed errors with Russian `Display` messages; invalid input does not mutate state.
//! - Collision-aware distance via [`CameraCollider`] (raycast from pivot to desired eye).
//!   A [`Scene`] adapter is provided; tests can use a lightweight collider.
//! - Knight supports both first-person and third-person (fallback/cutscenes). Kitten uses
//!   third-person presets/modes (Climbing/Riding).
//!
//! Coordinate convention matches [`crate::render::Camera`]: world up is `+Y`, camera local
//! forward is `-Z`, right is `+X`.

use crate::cga::CgaRay;
use crate::ga::{GaError, Motor};
use crate::ga_scene::{Scene, SceneQuery, SceneShape};
use crate::render::{Camera, CameraError};
use std::fmt;

const DEFAULT_EPSILON: f32 = 1e-5;
const MAX_DT: f32 = 1.0;
const MAX_DISTANCE: f32 = 100.0;
const MIN_DISTANCE_LIMIT: f32 = 0.05;
const MAX_FOV_Y_DEGREES: f32 = 170.0;
const MIN_FOV_Y_DEGREES: f32 = 10.0;
const MAX_PITCH_DEGREES: f32 = 89.0;
const MIN_PIVOT_HEIGHT: f32 = 0.0;
const MAX_PIVOT_HEIGHT: f32 = 10.0;
const MAX_SMOOTHING: f32 = 100.0;
const MIN_SMOOTHING: f32 = 0.0;
const MIN_NEAR: f32 = 0.001;
const MAX_NEAR: f32 = 1.0;
const MAX_HEAD_OFFSET: f32 = 0.5;
const MAX_BOB_AMPLITUDE: f32 = 0.2;
const MAX_BOB_FREQUENCY: f32 = 30.0;
const MAX_SHAKE_AMPLITUDE: f32 = 1.0;
const MAX_STRIDE: f32 = 1.0;
/// Smoothing rate for locomotion-driven FP bob/sway blend (1/s).
const STRIDE_SMOOTHING: f32 = 12.0;
/// Below this residual blend walking motion snaps to exact zero while standing.
const STRIDE_EPSILON: f32 = 1.0e-4;

/// Typed camera errors.
#[derive(Clone, Debug, PartialEq)]
pub enum CameraRigError {
    /// A numeric parameter is NaN/Inf or out of allowed range.
    InvalidParameter(&'static str),
    /// Target pose/motor cannot be used as a finite SE(3) pose.
    InvalidTargetPose,
    /// Collision query failed.
    CollisionQuery(String),
    /// Render camera rejected the computed pose/projection.
    RenderCamera(CameraError),
}

impl fmt::Display for CameraRigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter(name) => {
                write!(f, "некорректный параметр камеры: {name}")
            }
            Self::InvalidTargetPose => {
                f.write_str("некорректная целевая поза для камеры (ожидалась конечная SE(3)-поза)")
            }
            Self::CollisionQuery(message) => {
                write!(f, "ошибка запроса коллизии камеры: {message}")
            }
            Self::RenderCamera(error) => {
                write!(f, "ошибка применения позы/проекции render-камеры: {error}")
            }
        }
    }
}

impl std::error::Error for CameraRigError {}

impl From<CameraError> for CameraRigError {
    fn from(value: CameraError) -> Self {
        Self::RenderCamera(value)
    }
}

impl From<GaError> for CameraRigError {
    fn from(_: GaError) -> Self {
        Self::InvalidTargetPose
    }
}

/// Preset selector.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CameraPresetKind {
    /// Knight third-person and first-person preset.
    Knight,
    /// Kitten third-person and first-person preset.
    Kitten,
    /// User-defined camera preset.
    Custom,
}

/// Camera mode. Climbing/Riding adjust limits and smoothing to keep the target readable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CameraMode {
    /// Default exploration mode.
    Normal,
    /// Climbing mode with adjusted limits.
    Climbing,
    /// Riding mounted mode with adjusted limits.
    Riding,
}

/// View style.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CameraStyle {
    /// Orbiting third-person camera style.
    ThirdPerson,
    /// First-person eye camera style.
    FirstPerson,
}

/// Per-frame input. Values are interpreted as deltas/targets for this update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraInput {
    /// Yaw delta in radians.
    pub yaw_delta: f32,
    /// Pitch delta in radians (positive looks up).
    pub pitch_delta: f32,
    /// Zoom delta in meters (positive increases distance away from target, third-person only).
    pub zoom_delta: f32,
    /// Optional mode switch. `None` keeps current mode.
    pub mode: Option<CameraMode>,
    /// Optional style switch. `None` keeps current style.
    pub style: Option<CameraStyle>,
    /// Reset smoothed state to desired state immediately.
    pub reset: bool,
    /// Optional shake trauma in [0, 1] to add (deterministic accumulator).
    pub shake_trauma: f32,
    /// Normalized locomotion stride intensity in `[0, 1]` (`0` while standing,
    /// `1` at full walking speed). Drives FP view bob/step sway; stationary
    /// values keep the head motion at exact zero.
    pub stride: f32,
}

impl Default for CameraInput {
    fn default() -> Self {
        Self {
            yaw_delta: 0.0,
            pitch_delta: 0.0,
            zoom_delta: 0.0,
            mode: None,
            style: None,
            reset: false,
            shake_trauma: 0.0,
            stride: 0.0,
        }
    }
}

impl CameraInput {
    fn validate(&self) -> Result<(), CameraRigError> {
        ensure_finite(self.yaw_delta, "yaw_delta")?;
        ensure_finite(self.pitch_delta, "pitch_delta")?;
        ensure_finite(self.zoom_delta, "zoom_delta")?;
        ensure_finite(self.shake_trauma, "shake_trauma")?;
        if !(0.0..=1.0).contains(&self.shake_trauma) {
            return Err(CameraRigError::InvalidParameter("shake_trauma"));
        }
        ensure_finite(self.stride, "stride")?;
        if !(0.0..=MAX_STRIDE).contains(&self.stride) {
            return Err(CameraRigError::InvalidParameter("stride"));
        }
        Ok(())
    }
}

/// Head motion config for first-person. All effects can be disabled.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeadMotionConfig {
    /// Whether walking head bob is enabled.
    pub bob_enabled: bool,
    /// Vertical bob amplitude in metres.
    pub bob_amplitude: f32,
    /// Bob cycles per second.
    pub bob_frequency_hz: f32,
    /// Whether lateral step sway is enabled.
    pub sway_enabled: bool,
    /// Lateral sway amplitude in metres.
    pub sway_amplitude: f32,
    /// Sway cycles per second.
    pub sway_frequency_hz: f32,
    /// Whether camera shake is enabled.
    pub shake_enabled: bool,
    /// Shake amplitude in metres.
    pub shake_amplitude: f32,
    /// Exponential trauma decay per second.
    pub shake_decay: f32,
}

impl Default for HeadMotionConfig {
    fn default() -> Self {
        Self {
            bob_enabled: false,
            bob_amplitude: 0.015,
            bob_frequency_hz: 1.8,
            sway_enabled: false,
            sway_amplitude: 0.008,
            sway_frequency_hz: 1.2,
            shake_enabled: false,
            shake_amplitude: 0.02,
            shake_decay: 4.0,
        }
    }
}

impl HeadMotionConfig {
    fn validate(&self) -> Result<(), CameraRigError> {
        ensure_finite(self.bob_amplitude, "bob_amplitude")?;
        ensure_finite(self.bob_frequency_hz, "bob_frequency_hz")?;
        ensure_finite(self.sway_amplitude, "sway_amplitude")?;
        ensure_finite(self.sway_frequency_hz, "sway_frequency_hz")?;
        ensure_finite(self.shake_amplitude, "shake_amplitude")?;
        ensure_finite(self.shake_decay, "shake_decay")?;
        if !(0.0..=MAX_BOB_AMPLITUDE).contains(&self.bob_amplitude)
            || !(0.0..=MAX_BOB_FREQUENCY).contains(&self.bob_frequency_hz)
            || !(0.0..=MAX_BOB_AMPLITUDE).contains(&self.sway_amplitude)
            || !(0.0..=MAX_BOB_FREQUENCY).contains(&self.sway_frequency_hz)
            || !(0.0..=MAX_SHAKE_AMPLITUDE).contains(&self.shake_amplitude)
            || !(0.0..=MAX_SMOOTHING).contains(&self.shake_decay)
        {
            return Err(CameraRigError::InvalidParameter("head_motion"));
        }
        Ok(())
    }
}

/// Viewmodel anchor/socket identifiers (no rendering, just stable hooks).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ViewmodelAnchors {
    /// Socket name for the right-hand weapon viewmodel.
    pub socket_weapon_r: &'static str,
    /// Socket name for the left-hand weapon viewmodel.
    pub socket_weapon_l: &'static str,
    /// Socket name for the shield viewmodel.
    pub socket_shield: &'static str,
    /// Socket name for the left interaction hand.
    pub socket_hand_interaction_l: &'static str,
    /// Socket name for the right interaction hand.
    pub socket_hand_interaction_r: &'static str,
    /// Socket name for the visor viewmodel.
    pub socket_visor: &'static str,
}

impl ViewmodelAnchors {
    #[must_use]
    /// Return default viewmodel anchors for the Knight character.
    pub const fn knight_defaults() -> Self {
        Self {
            socket_weapon_r: "socket_weapon_r",
            socket_weapon_l: "socket_weapon_l",
            socket_shield: "socket_shield",
            socket_hand_interaction_l: "socket_hand_interaction_l",
            socket_hand_interaction_r: "socket_hand_interaction_r",
            socket_visor: "socket_visor",
        }
    }
}

/// Preset/configuration values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraPreset {
    /// Preset identity kind.
    pub kind: CameraPresetKind,
    /// Third-person pivot height above target origin (meters).
    pub pivot_height: f32,
    /// First-person eye height above target origin/head base (meters).
    pub first_person_eye_height: f32,
    /// Horizontal forward offset of the first-person eye from the pivot (meters).
    /// Prevents the camera from sitting inside the character's neck/body.
    pub first_person_forward_offset: f32,
    /// Default/desired third-person distance (meters).
    pub distance: f32,
    /// Minimum third-person distance (meters).
    pub min_distance: f32,
    /// Maximum third-person distance (meters).
    pub max_distance: f32,
    /// Third-person FOV (degrees).
    pub fov_y_degrees: f32,
    /// First-person FOV (degrees).
    pub first_person_fov_y_degrees: f32,
    /// Minimum FOV for dynamic adjustment (degrees).
    pub min_fov_y_degrees: f32,
    /// Maximum FOV for dynamic adjustment (degrees).
    pub max_fov_y_degrees: f32,
    /// Minimum third-person pitch in radians.
    pub min_pitch_radians: f32,
    /// Maximum third-person pitch in radians.
    pub max_pitch_radians: f32,
    /// Minimum first-person pitch in radians.
    pub first_person_min_pitch_radians: f32,
    /// Maximum first-person pitch in radians.
    pub first_person_max_pitch_radians: f32,
    /// Exponential distance smoothing rate.
    pub distance_smoothing: f32,
    /// Exponential rotation smoothing rate.
    pub rotation_smoothing: f32,
    /// Exponential FOV smoothing rate.
    pub fov_smoothing: f32,
    /// Exponential pivot smoothing rate.
    pub pivot_smoothing: f32,
    /// Obstacle avoidance margin in metres.
    pub collision_margin: f32,
    /// Camera collision sphere radius in metres.
    pub collision_radius: f32,
    /// Minimum boom distance after collision in metres.
    pub min_collision_distance: f32,
    /// First-person near clip plane in metres.
    pub first_person_near: f32,
    /// First-person head motion configuration.
    pub head_motion: HeadMotionConfig,
    /// Viewmodel anchor names.
    pub viewmodel: ViewmodelAnchors,
}

impl CameraPreset {
    /// Knight preset. Third-person values follow GDD §36.1; first-person follows §3.5.1 addendum.
    #[must_use]
    pub fn knight() -> Self {
        Self {
            kind: CameraPresetKind::Knight,
            pivot_height: 1.65,
            first_person_eye_height: 1.86,
            first_person_forward_offset: 0.16,
            distance: 4.0,
            min_distance: 3.0,
            max_distance: 5.0,
            fov_y_degrees: 72.0,
            first_person_fov_y_degrees: 85.0,
            min_fov_y_degrees: 65.0,
            max_fov_y_degrees: 90.0,
            min_pitch_radians: -0.75,
            max_pitch_radians: 0.95,
            first_person_min_pitch_radians: -1.45,
            first_person_max_pitch_radians: 1.45,
            distance_smoothing: 10.0,
            rotation_smoothing: 14.0,
            fov_smoothing: 6.0,
            pivot_smoothing: 12.0,
            collision_margin: 0.25,
            collision_radius: 0.20,
            min_collision_distance: 0.60,
            first_person_near: 0.05,
            head_motion: HeadMotionConfig {
                bob_enabled: true,
                bob_amplitude: 0.012,
                bob_frequency_hz: 1.8,
                sway_enabled: true,
                sway_amplitude: 0.006,
                sway_frequency_hz: 0.9,
                ..HeadMotionConfig::default()
            },
            viewmodel: ViewmodelAnchors::knight_defaults(),
        }
    }

    /// Kitten preset (GDD §36.2). First-person fields remain valid but kitten defaults to third-person.
    #[must_use]
    pub fn kitten() -> Self {
        Self {
            kind: CameraPresetKind::Kitten,
            pivot_height: 0.50,
            first_person_eye_height: 0.45,
            first_person_forward_offset: 0.0,
            distance: 1.8,
            min_distance: 1.2,
            max_distance: 2.5,
            fov_y_degrees: 80.0,
            first_person_fov_y_degrees: 85.0,
            min_fov_y_degrees: 70.0,
            max_fov_y_degrees: 95.0,
            min_pitch_radians: -0.85,
            max_pitch_radians: 1.05,
            first_person_min_pitch_radians: -1.35,
            first_person_max_pitch_radians: 1.35,
            distance_smoothing: 12.0,
            rotation_smoothing: 16.0,
            fov_smoothing: 8.0,
            pivot_smoothing: 14.0,
            collision_margin: 0.12,
            collision_radius: 0.12,
            min_collision_distance: 0.35,
            first_person_near: 0.05,
            head_motion: HeadMotionConfig::default(),
            viewmodel: ViewmodelAnchors::knight_defaults(),
        }
    }

    fn limits_for_mode(&self, mode: CameraMode, style: CameraStyle) -> ModeLimits {
        match style {
            CameraStyle::FirstPerson => ModeLimits {
                min_distance: 0.0,
                max_distance: 0.0,
                min_fov_y_degrees: 80.0,
                max_fov_y_degrees: 90.0,
                min_pitch_radians: self.first_person_min_pitch_radians,
                max_pitch_radians: self.first_person_max_pitch_radians,
                min_collision_distance: 0.0,
            },
            CameraStyle::ThirdPerson => match mode {
                CameraMode::Normal => ModeLimits {
                    min_distance: self.min_distance,
                    max_distance: self.max_distance,
                    min_fov_y_degrees: self.min_fov_y_degrees,
                    max_fov_y_degrees: self.max_fov_y_degrees.min(90.0),
                    min_pitch_radians: self.min_pitch_radians,
                    max_pitch_radians: self.max_pitch_radians,
                    min_collision_distance: self.min_collision_distance,
                },
                CameraMode::Climbing => ModeLimits {
                    min_distance: self.min_distance.max(self.min_collision_distance),
                    max_distance: (self.min_distance + 0.6).min(self.max_distance),
                    min_fov_y_degrees: self.min_fov_y_degrees,
                    max_fov_y_degrees: self
                        .max_fov_y_degrees
                        .min(self.fov_y_degrees + 5.0)
                        .min(95.0),
                    min_pitch_radians: -1.15,
                    max_pitch_radians: 1.15,
                    min_collision_distance: self.min_collision_distance,
                },
                CameraMode::Riding => ModeLimits {
                    min_distance: self.min_distance,
                    max_distance: (self.distance + 0.8).min(self.max_distance),
                    min_fov_y_degrees: self.min_fov_y_degrees,
                    max_fov_y_degrees: self.max_fov_y_degrees.min(95.0),
                    min_pitch_radians: -0.65,
                    max_pitch_radians: 0.75,
                    min_collision_distance: self.min_collision_distance,
                },
            },
        }
    }

    /// Validates preset values.
    pub fn validate(&self) -> Result<(), CameraRigError> {
        ensure_finite(self.pivot_height, "pivot_height")?;
        ensure_finite(self.first_person_eye_height, "first_person_eye_height")?;
        ensure_finite(
            self.first_person_forward_offset,
            "first_person_forward_offset",
        )?;
        if !(MIN_PIVOT_HEIGHT..=MAX_PIVOT_HEIGHT).contains(&self.pivot_height) {
            return Err(CameraRigError::InvalidParameter("pivot_height"));
        }
        if !(0.1..=MAX_PIVOT_HEIGHT).contains(&self.first_person_eye_height) {
            return Err(CameraRigError::InvalidParameter("first_person_eye_height"));
        }
        if self.kind == CameraPresetKind::Knight
            && !(1.0..=2.5).contains(&self.first_person_eye_height)
        {
            return Err(CameraRigError::InvalidParameter("first_person_eye_height"));
        }
        if !(0.0..=0.30).contains(&self.first_person_forward_offset) {
            return Err(CameraRigError::InvalidParameter(
                "first_person_forward_offset",
            ));
        }
        ensure_finite(self.distance, "distance")?;
        ensure_finite(self.min_distance, "min_distance")?;
        ensure_finite(self.max_distance, "max_distance")?;
        ensure_finite(self.fov_y_degrees, "fov_y_degrees")?;
        ensure_finite(
            self.first_person_fov_y_degrees,
            "first_person_fov_y_degrees",
        )?;
        ensure_finite(self.min_fov_y_degrees, "min_fov_y_degrees")?;
        ensure_finite(self.max_fov_y_degrees, "max_fov_y_degrees")?;
        ensure_finite(self.min_pitch_radians, "min_pitch_radians")?;
        ensure_finite(self.max_pitch_radians, "max_pitch_radians")?;
        ensure_finite(
            self.first_person_min_pitch_radians,
            "first_person_min_pitch_radians",
        )?;
        ensure_finite(
            self.first_person_max_pitch_radians,
            "first_person_max_pitch_radians",
        )?;
        ensure_finite(self.distance_smoothing, "distance_smoothing")?;
        ensure_finite(self.rotation_smoothing, "rotation_smoothing")?;
        ensure_finite(self.fov_smoothing, "fov_smoothing")?;
        ensure_finite(self.pivot_smoothing, "pivot_smoothing")?;
        ensure_finite(self.collision_margin, "collision_margin")?;
        ensure_finite(self.collision_radius, "collision_radius")?;
        ensure_finite(self.min_collision_distance, "min_collision_distance")?;
        ensure_finite(self.first_person_near, "first_person_near")?;
        if self.min_distance < MIN_DISTANCE_LIMIT
            || self.max_distance > MAX_DISTANCE
            || self.min_distance > self.max_distance
            || !(self.min_distance..=self.max_distance).contains(&self.distance)
        {
            return Err(CameraRigError::InvalidParameter("distance"));
        }
        if self.min_fov_y_degrees < MIN_FOV_Y_DEGREES
            || self.max_fov_y_degrees > MAX_FOV_Y_DEGREES
            || self.min_fov_y_degrees > self.max_fov_y_degrees
            || !(self.min_fov_y_degrees..=self.max_fov_y_degrees).contains(&self.fov_y_degrees)
            || !(MIN_FOV_Y_DEGREES..=MAX_FOV_Y_DEGREES).contains(&self.first_person_fov_y_degrees)
        {
            return Err(CameraRigError::InvalidParameter("fov_y_degrees"));
        }
        let pitch_limit = MAX_PITCH_DEGREES.to_radians();
        for (min_p, max_p) in [
            (self.min_pitch_radians, self.max_pitch_radians),
            (
                self.first_person_min_pitch_radians,
                self.first_person_max_pitch_radians,
            ),
        ] {
            if min_p < -pitch_limit || max_p > pitch_limit || min_p > max_p {
                return Err(CameraRigError::InvalidParameter("pitch"));
            }
        }
        for smoothing in [
            self.distance_smoothing,
            self.rotation_smoothing,
            self.fov_smoothing,
            self.pivot_smoothing,
        ] {
            if !(MIN_SMOOTHING..=MAX_SMOOTHING).contains(&smoothing) {
                return Err(CameraRigError::InvalidParameter("smoothing"));
            }
        }
        if self.collision_margin < 0.0
            || self.collision_radius < 0.0
            || self.min_collision_distance < MIN_DISTANCE_LIMIT
            || self.min_collision_distance > self.max_distance
            || !(MIN_NEAR..=MAX_NEAR).contains(&self.first_person_near)
        {
            return Err(CameraRigError::InvalidParameter("collision"));
        }
        self.head_motion.validate()?;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
struct ModeLimits {
    min_distance: f32,
    max_distance: f32,
    min_fov_y_degrees: f32,
    max_fov_y_degrees: f32,
    min_pitch_radians: f32,
    max_pitch_radians: f32,
    min_collision_distance: f32,
}

/// Camera ray hit for collision.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraRayHit {
    /// Distance from ray origin along normalized direction.
    pub distance: f32,
    /// World-space hit point.
    pub point: [f32; 3],
    /// World-space surface normal.
    pub normal: [f32; 3],
}

/// Collision abstraction for camera queries.
///
/// Implementations must not panic. The camera update calls this without allocating.
pub trait CameraCollider {
    /// Returns nearest hit in `(0, max_distance]` along the ray.
    fn raycast(
        &self,
        origin: [f32; 3],
        direction: [f32; 3],
        max_distance: f32,
    ) -> Result<Option<CameraRayHit>, CameraRigError>;

    /// Corrects camera position if it penetrates sphere-shaped obstacles.
    fn correct_sphere_penetration(
        &self,
        position: [f32; 3],
        camera_radius: f32,
    ) -> Result<[f32; 3], CameraRigError> {
        let _ = camera_radius;
        Ok(position)
    }
}

/// No-op collider (empty world).
impl CameraCollider for () {
    fn raycast(
        &self,
        _origin: [f32; 3],
        _direction: [f32; 3],
        _max_distance: f32,
    ) -> Result<Option<CameraRayHit>, CameraRigError> {
        Ok(None)
    }
}

impl CameraCollider for Scene {
    fn raycast(
        &self,
        origin: [f32; 3],
        direction: [f32; 3],
        max_distance: f32,
    ) -> Result<Option<CameraRayHit>, CameraRigError> {
        ensure_finite3(origin, "ray_origin")?;
        ensure_finite3(direction, "ray_direction")?;
        ensure_finite(max_distance, "ray_max_distance")?;
        if max_distance <= 0.0 {
            return Ok(None);
        }
        let ray = CgaRay::new(origin, direction)
            .map_err(|e| CameraRigError::CollisionQuery(e.to_string()))?;
        let hit = SceneQuery::new(self)
            .nearest_hit(&ray)
            .map_err(|e| CameraRigError::CollisionQuery(e.to_string()))?;
        let Some(hit) = hit else {
            return Ok(None);
        };
        if !hit.t.is_finite() || hit.t <= DEFAULT_EPSILON || hit.t > max_distance {
            return Ok(None);
        }
        if !is_finite3(hit.point) || !is_finite3(hit.normal) {
            return Err(CameraRigError::CollisionQuery(
                "результат raycast содержит нечисловые значения".to_owned(),
            ));
        }
        Ok(Some(CameraRayHit {
            distance: hit.t,
            point: hit.point,
            normal: hit.normal,
        }))
    }

    fn correct_sphere_penetration(
        &self,
        position: [f32; 3],
        camera_radius: f32,
    ) -> Result<[f32; 3], CameraRigError> {
        ensure_finite3(position, "camera_position")?;
        ensure_finite(camera_radius, "camera_radius")?;
        if camera_radius < 0.0 {
            return Err(CameraRigError::InvalidParameter("camera_radius"));
        }
        let mut corrected = position;
        for object in self.objects() {
            if let SceneShape::Sphere { radius } = object.shape {
                if !radius.is_finite() || radius < 0.0 {
                    return Err(CameraRigError::CollisionQuery(
                        "сфера сцены имеет некорректный радиус".to_owned(),
                    ));
                }
                let center = object.pose.apply_point([0.0, 0.0, 0.0]).map_err(|_| {
                    CameraRigError::CollisionQuery("поза сферы сцены некорректна".to_owned())
                })?;
                let offset = sub3(corrected, center);
                let dist_sq = dot3(offset, offset);
                let min_dist = radius + camera_radius;
                if dist_sq < min_dist * min_dist {
                    let dist = dist_sq.sqrt();
                    if dist > DEFAULT_EPSILON {
                        let scale = min_dist / dist;
                        corrected = [
                            center[0] + offset[0] * scale,
                            center[1] + offset[1] * scale,
                            center[2] + offset[2] * scale,
                        ];
                    } else {
                        corrected = [center[0], center[1] + min_dist, center[2]];
                    }
                }
            }
        }
        if !is_finite3(corrected) {
            return Err(CameraRigError::CollisionQuery(
                "коррекция проникновения камеры дала нечисловую позицию".to_owned(),
            ));
        }
        Ok(corrected)
    }
}

/// Output state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraState {
    /// World-space eye position in metres.
    pub eye: [f32; 3],
    /// World-space look-at target in metres.
    pub target: [f32; 3],
    /// World-space up vector.
    pub up: [f32; 3],
    /// Vertical field of view in degrees.
    pub fov_y_degrees: f32,
    /// Near clip plane in metres.
    pub near: f32,
    /// Desired third-person boom length in metres.
    pub desired_distance: f32,
    /// Final boom length after collision in metres.
    pub distance: f32,
    /// Fraction of desired distance after collision in `0..=1`.
    pub collision_fraction: f32,
    /// Active camera mode.
    pub mode: CameraMode,
    /// Active view style.
    pub style: CameraStyle,
    /// Whether collision shortened the boom.
    pub collided: bool,
    /// First-person head motion offset in metres.
    pub head_offset: [f32; 3],
    /// Resolved viewmodel anchors.
    pub viewmodel: ViewmodelAnchors,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct HeadMotionState {
    bob_phase: f32,
    sway_phase: f32,
    shake_phase: f32,
    shake_trauma: f32,
}

impl Default for HeadMotionState {
    fn default() -> Self {
        Self {
            bob_phase: 0.0,
            sway_phase: 0.0,
            shake_phase: 0.0,
            shake_trauma: 0.0,
        }
    }
}

/// Third-person/first-person camera state.
#[derive(Clone, Debug, PartialEq)]
pub struct CharacterCamera {
    preset: CameraPreset,
    mode: CameraMode,
    style: CameraStyle,
    yaw: f32,
    pitch: f32,
    desired_distance: f32,
    desired_fov_y_degrees: f32,
    smoothed_distance: f32,
    /// Actual third-person boom length after obstacle avoidance (pull-in snaps
    /// to avoid clipping; recovery/zoom interpolates smoothly).
    current_distance: f32,
    smoothed_fov_y_degrees: f32,
    smoothed_pivot: [f32; 3],
    has_smoothed_pivot: bool,
    near: f32,
    stride_blend: f32,
    head_motion_state: HeadMotionState,
    last_state: CameraState,
}

/// Backwards-compatible alias for `CharacterCamera`.
pub type ThirdPersonCamera = CharacterCamera;

impl CharacterCamera {
    /// Creates a camera from a preset.
    pub fn new(preset: CameraPreset) -> Result<Self, CameraRigError> {
        preset.validate()?;
        let style = CameraStyle::ThirdPerson;
        let state = CameraState {
            eye: [0.0, preset.pivot_height, preset.distance],
            target: [0.0, preset.pivot_height, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_y_degrees: preset.fov_y_degrees,
            near: preset.first_person_near,
            desired_distance: preset.distance,
            distance: preset.distance,
            collision_fraction: 1.0,
            mode: CameraMode::Normal,
            style,
            collided: false,
            head_offset: [0.0, 0.0, 0.0],
            viewmodel: preset.viewmodel,
        };
        Ok(Self {
            preset,
            mode: CameraMode::Normal,
            style,
            yaw: 0.0,
            pitch: 0.0,
            desired_distance: preset.distance,
            desired_fov_y_degrees: preset.fov_y_degrees,
            smoothed_distance: preset.distance,
            current_distance: preset.distance,
            smoothed_fov_y_degrees: preset.fov_y_degrees,
            smoothed_pivot: [0.0, preset.pivot_height, 0.0],
            has_smoothed_pivot: false,
            near: preset.first_person_near,
            stride_blend: 0.0,
            head_motion_state: HeadMotionState::default(),
            last_state: state,
        })
    }

    #[must_use]
    /// Return the active camera preset.
    pub fn preset(&self) -> CameraPreset {
        self.preset
    }
    #[must_use]
    /// Return the active camera mode.
    pub fn mode(&self) -> CameraMode {
        self.mode
    }
    #[must_use]
    /// Return the active view style.
    pub fn style(&self) -> CameraStyle {
        self.style
    }
    #[must_use]
    /// Return current yaw in radians.
    pub fn yaw(&self) -> f32 {
        self.yaw
    }
    #[must_use]
    /// Return current pitch in radians.
    pub fn pitch(&self) -> f32 {
        self.pitch
    }
    #[must_use]
    /// Return desired third-person distance in metres.
    pub fn desired_distance(&self) -> f32 {
        self.desired_distance
    }
    #[must_use]
    /// Return smoothed third-person distance in metres.
    pub fn smoothed_distance(&self) -> f32 {
        self.smoothed_distance
    }
    #[must_use]
    /// Return smoothed vertical field of view in degrees.
    pub fn smoothed_fov_y_degrees(&self) -> f32 {
        self.smoothed_fov_y_degrees
    }
    #[must_use]
    /// Return near clip plane in metres.
    pub fn near(&self) -> f32 {
        self.near
    }
    #[must_use]
    /// Return the last computed camera state.
    pub fn last_state(&self) -> CameraState {
        self.last_state
    }
    #[must_use]
    /// Return the last computed camera pose state.
    pub fn last_pose(&self) -> CameraState {
        self.last_state
    }

    /// Replaces preset, keeping current orientation where valid.
    pub fn set_preset(&mut self, preset: CameraPreset) -> Result<(), CameraRigError> {
        preset.validate()?;
        let limits = preset.limits_for_mode(self.mode, self.style);
        self.preset = preset;
        self.near = preset.first_person_near;
        self.desired_distance = clamp(
            self.desired_distance,
            limits.min_distance.max(0.0),
            limits.max_distance.max(self.desired_distance),
        );
        if self.style == CameraStyle::ThirdPerson {
            self.desired_distance = clamp(
                self.desired_distance,
                limits.min_distance,
                limits.max_distance,
            );
            self.smoothed_distance = clamp(
                self.smoothed_distance,
                limits.min_distance,
                limits.max_distance,
            );
        }
        let (min_fov, max_fov) = self.fov_bounds();
        self.desired_fov_y_degrees = clamp(self.desired_fov_y_degrees, min_fov, max_fov);
        self.smoothed_fov_y_degrees = clamp(self.smoothed_fov_y_degrees, min_fov, max_fov);
        self.pitch = clamp(
            self.pitch,
            limits.min_pitch_radians,
            limits.max_pitch_radians,
        );
        self.last_state.viewmodel = preset.viewmodel;
        self.last_state.near = self.near;
        Ok(())
    }

    /// Change camera mode and clamp distance, pitch, and FOV to the mode limits.
    pub fn set_mode(&mut self, mode: CameraMode) -> Result<(), CameraRigError> {
        let limits = self.preset.limits_for_mode(mode, self.style);
        self.mode = mode;
        if self.style == CameraStyle::ThirdPerson {
            self.desired_distance = clamp(
                self.desired_distance,
                limits.min_distance,
                limits.max_distance,
            );
            self.smoothed_distance = clamp(
                self.smoothed_distance,
                limits.min_distance,
                limits.max_distance,
            );
        }
        self.pitch = clamp(
            self.pitch,
            limits.min_pitch_radians,
            limits.max_pitch_radians,
        );
        let (min_fov, max_fov) = self.fov_bounds();
        self.desired_fov_y_degrees = clamp(self.desired_fov_y_degrees, min_fov, max_fov);
        self.smoothed_fov_y_degrees = clamp(self.smoothed_fov_y_degrees, min_fov, max_fov);
        Ok(())
    }

    /// Change view style and clamp pitch and FOV to the style limits.
    pub fn set_style(&mut self, style: CameraStyle) -> Result<(), CameraRigError> {
        self.style = style;
        let limits = self.preset.limits_for_mode(self.mode, self.style);
        self.pitch = clamp(
            self.pitch,
            limits.min_pitch_radians,
            limits.max_pitch_radians,
        );
        let (min_fov, max_fov) = self.fov_bounds();
        if style == CameraStyle::FirstPerson {
            self.desired_fov_y_degrees =
                clamp(self.preset.first_person_fov_y_degrees, min_fov, max_fov);
            self.smoothed_fov_y_degrees = clamp(self.smoothed_fov_y_degrees, min_fov, max_fov);
        } else {
            self.desired_fov_y_degrees = clamp(self.desired_fov_y_degrees, min_fov, max_fov);
            self.smoothed_fov_y_degrees = clamp(self.smoothed_fov_y_degrees, min_fov, max_fov);
        }
        Ok(())
    }

    fn fov_bounds(&self) -> (f32, f32) {
        match self.style {
            CameraStyle::FirstPerson => (80.0, 90.0),
            CameraStyle::ThirdPerson => {
                let limits = self.preset.limits_for_mode(self.mode, self.style);
                (limits.min_fov_y_degrees, limits.max_fov_y_degrees)
            }
        }
    }

    /// Updates camera state from target motor and input.
    /// On error, state is not mutated.
    pub fn update(
        &mut self,
        dt: f32,
        input: CameraInput,
        target: &Motor,
        collider: &dyn CameraCollider,
    ) -> Result<CameraState, CameraRigError> {
        ensure_finite(dt, "dt")?;
        if dt <= 0.0 || dt > MAX_DT {
            return Err(CameraRigError::InvalidParameter("dt"));
        }
        input.validate()?;
        validate_target(target)?;

        let mut next = self.clone();
        let style_before = next.style;
        next.apply_input(input)?;
        next.update_stride(input.stride, input.reset, dt);
        let limits = next.preset.limits_for_mode(next.mode, next.style);
        let target_origin = target.apply_point([0.0, 0.0, 0.0])?;
        next.update_smoothed_pivot(target_origin, input.reset, dt);
        if input.reset || next.style != style_before {
            next.current_distance = next.smoothed_distance;
        }
        let (forward, up, right) = basis_from_yaw_pitch(next.yaw, next.pitch);
        let state = match next.style {
            CameraStyle::ThirdPerson => {
                next.compute_third_person(dt, target_origin, forward, up, limits, collider)?
            }
            CameraStyle::FirstPerson => {
                next.compute_first_person(forward, up, right, dt, input.shake_trauma, collider)?
            }
        };
        validate_state(&state)?;
        *self = next;
        self.last_state = state;
        Ok(state)
    }

    fn apply_input(&mut self, input: CameraInput) -> Result<(), CameraRigError> {
        if let Some(mode) = input.mode {
            self.set_mode(mode)?;
        }
        if let Some(style) = input.style {
            self.set_style(style)?;
        }
        let limits = self.preset.limits_for_mode(self.mode, self.style);
        let (min_fov, max_fov) = self.fov_bounds();
        self.yaw = wrap_angle(self.yaw + input.yaw_delta);
        self.pitch = clamp(
            self.pitch + input.pitch_delta,
            limits.min_pitch_radians,
            limits.max_pitch_radians,
        );
        if self.style == CameraStyle::ThirdPerson {
            self.desired_distance = clamp(
                self.desired_distance + input.zoom_delta,
                limits.min_distance,
                limits.max_distance,
            );
        }
        self.desired_fov_y_degrees = clamp(self.desired_fov_y_degrees, min_fov, max_fov);
        Ok(())
    }

    fn update_stride(&mut self, target: f32, reset: bool, dt: f32) {
        let target = clamp(target, 0.0, MAX_STRIDE);
        if reset {
            self.stride_blend = target;
            return;
        }
        let factor = smooth_factor(STRIDE_SMOOTHING, dt);
        let next = self.stride_blend + (target - self.stride_blend) * factor;
        self.stride_blend = if target <= 0.0 && next < STRIDE_EPSILON {
            0.0
        } else {
            clamp(next, 0.0, MAX_STRIDE)
        };
    }

    fn update_smoothed_pivot(&mut self, target_origin: [f32; 3], reset: bool, dt: f32) {
        let pivot = [
            target_origin[0],
            target_origin[1]
                + match self.style {
                    CameraStyle::ThirdPerson => self.preset.pivot_height,
                    CameraStyle::FirstPerson => self.preset.first_person_eye_height,
                },
            target_origin[2],
        ];
        if reset || !self.has_smoothed_pivot {
            self.smoothed_pivot = pivot;
            self.smoothed_distance = self.desired_distance;
            self.smoothed_fov_y_degrees = self.desired_fov_y_degrees;
            self.head_motion_state = HeadMotionState::default();
            self.has_smoothed_pivot = true;
        } else {
            self.smoothed_pivot = lerp3(
                self.smoothed_pivot,
                pivot,
                smooth_factor(self.preset.pivot_smoothing, dt),
            );
            self.smoothed_distance = lerp(
                self.smoothed_distance,
                self.desired_distance,
                smooth_factor(self.preset.distance_smoothing, dt),
            );
            self.smoothed_fov_y_degrees = lerp(
                self.smoothed_fov_y_degrees,
                self.desired_fov_y_degrees,
                smooth_factor(self.preset.fov_smoothing, dt),
            );
        }
    }

    fn compute_third_person(
        &mut self,
        dt: f32,
        target_origin: [f32; 3],
        forward: [f32; 3],
        up: [f32; 3],
        limits: ModeLimits,
        collider: &dyn CameraCollider,
    ) -> Result<CameraState, CameraRigError> {
        let eye_dir = [-forward[0], -forward[1], -forward[2]];
        let requested = self.smoothed_distance;
        let mut safe_limit = requested;
        let mut collided = false;
        if requested > DEFAULT_EPSILON {
            if let Some(hit) = collider.raycast(self.smoothed_pivot, eye_dir, requested)? {
                validate_ray_hit(hit, requested)?;
                let safe = (hit.distance - self.preset.collision_margin)
                    .max(limits.min_collision_distance.min(requested))
                    .min(requested);
                if safe < requested {
                    safe_limit = safe;
                    collided = true;
                }
            }
        }
        let target_distance = requested.min(safe_limit);
        let previous = self.current_distance;
        // Obstacle push-in snaps so the eye never passes through geometry;
        // zoom and post-collision recovery interpolate smoothly.
        self.current_distance = if collided && safe_limit < previous {
            safe_limit
        } else {
            let factor = smooth_factor(self.preset.distance_smoothing, dt);
            let next = previous + (target_distance - previous) * factor;
            if (next - target_distance).abs() < 1.0e-5 {
                target_distance
            } else {
                clamp(next, 0.0, requested.max(previous))
            }
        };
        let final_distance = self.current_distance;
        let mut eye = [
            self.smoothed_pivot[0] + eye_dir[0] * final_distance,
            self.smoothed_pivot[1] + eye_dir[1] * final_distance,
            self.smoothed_pivot[2] + eye_dir[2] * final_distance,
        ];
        eye = collider.correct_sphere_penetration(eye, self.preset.collision_radius)?;
        ensure_finite3(eye, "camera_position")?;
        let min_eye_y = target_origin[1] + 0.05;
        if eye[1] < min_eye_y {
            eye[1] = min_eye_y;
        }
        if length3(sub3(self.smoothed_pivot, eye)) <= DEFAULT_EPSILON {
            eye[2] += limits.min_collision_distance.max(0.1);
        }
        let collision_fraction = if requested > DEFAULT_EPSILON {
            clamp(final_distance / requested, 0.0, 1.0)
        } else {
            1.0
        };
        Ok(CameraState {
            eye,
            target: self.smoothed_pivot,
            up,
            fov_y_degrees: self.smoothed_fov_y_degrees,
            near: self.preset.first_person_near,
            desired_distance: self.desired_distance,
            distance: final_distance,
            collision_fraction,
            mode: self.mode,
            style: self.style,
            collided,
            head_offset: [0.0, 0.0, 0.0],
            viewmodel: self.preset.viewmodel,
        })
    }

    fn compute_first_person(
        &mut self,
        forward: [f32; 3],
        up: [f32; 3],
        right: [f32; 3],
        dt: f32,
        shake_trauma: f32,
        collider: &dyn CameraCollider,
    ) -> Result<CameraState, CameraRigError> {
        let mut head_offset = [0.0, 0.0, 0.0];
        let stride = self.stride_blend;
        self.head_motion_state = advance_head_motion(
            self.head_motion_state,
            self.preset.head_motion,
            dt,
            shake_trauma,
            stride,
        );
        if stride > 0.0 {
            if self.preset.head_motion.bob_enabled && self.preset.head_motion.bob_frequency_hz > 0.0
            {
                head_offset[1] += self.head_motion_state.bob_phase.sin()
                    * self.preset.head_motion.bob_amplitude
                    * stride;
            }
            if self.preset.head_motion.sway_enabled
                && self.preset.head_motion.sway_frequency_hz > 0.0
            {
                let sway = self.head_motion_state.sway_phase.sin()
                    * self.preset.head_motion.sway_amplitude
                    * stride;
                head_offset[0] += right[0] * sway;
                head_offset[2] += right[2] * sway;
            }
        }
        if self.preset.head_motion.shake_enabled && self.head_motion_state.shake_trauma > 0.0 {
            let amount = self.head_motion_state.shake_trauma * self.head_motion_state.shake_trauma;
            let p = self.head_motion_state.shake_phase;
            let shake = amount * self.preset.head_motion.shake_amplitude;
            head_offset[0] += (p * 1.7).sin() * shake * 0.5;
            head_offset[1] += (p * 2.3).sin() * shake;
            head_offset[2] += (p * 1.9).cos() * shake * 0.2;
        }
        for v in &mut head_offset {
            *v = clamp(*v, -MAX_HEAD_OFFSET, MAX_HEAD_OFFSET);
        }
        let mut eye = [
            self.smoothed_pivot[0] + head_offset[0],
            self.smoothed_pivot[1] + head_offset[1],
            self.smoothed_pivot[2] + head_offset[2],
        ];
        // Push the eye forward in the horizontal yaw direction so the first-person
        // camera sits in front of the neck/torso instead of inside it (T-100).
        let mut flat_forward = [forward[0], 0.0, forward[2]];
        let flat_len_sq = flat_forward[0] * flat_forward[0] + flat_forward[2] * flat_forward[2];
        if flat_len_sq.is_finite() && flat_len_sq > DEFAULT_EPSILON * DEFAULT_EPSILON {
            let flat_len = flat_len_sq.sqrt();
            flat_forward[0] /= flat_len;
            flat_forward[2] /= flat_len;
            let offset = clamp(self.preset.first_person_forward_offset, 0.0, 0.30);
            eye[0] += flat_forward[0] * offset;
            eye[2] += flat_forward[2] * offset;
        }
        let mut near = clamp(self.preset.first_person_near, 0.05, 0.1);
        let fp_probe = near + 0.05;
        if let Some(hit) = collider.raycast(eye, forward, fp_probe)? {
            validate_ray_hit(hit, fp_probe)?;
            let safe_near = clamp(hit.distance * 0.5, 0.01, near);
            let push_back = clamp((near + 0.02) - hit.distance, 0.0, 0.08);
            eye[0] -= forward[0] * push_back;
            eye[1] -= forward[1] * push_back;
            eye[2] -= forward[2] * push_back;
            near = safe_near;
        }
        self.near = near;
        let look_target = [
            eye[0] + forward[0],
            eye[1] + forward[1],
            eye[2] + forward[2],
        ];
        Ok(CameraState {
            eye,
            target: look_target,
            up,
            fov_y_degrees: self.smoothed_fov_y_degrees,
            near,
            desired_distance: 0.0,
            distance: 0.0,
            collision_fraction: 1.0,
            mode: self.mode,
            style: self.style,
            collided: false,
            head_offset,
            viewmodel: self.preset.viewmodel,
        })
    }

    /// Applies a computed state/projection to render camera. Does not mutate camera state.
    pub fn apply_to_camera(
        &self,
        camera: &mut Camera,
        aspect: f32,
        near: f32,
        far: f32,
    ) -> Result<(), CameraRigError> {
        self.apply_state_to_camera(self.last_state, camera, aspect, near, far)
    }

    /// Validate state and apply look-at and perspective projection to a render camera.
    pub fn apply_state_to_camera(
        &self,
        state: CameraState,
        camera: &mut Camera,
        aspect: f32,
        _near: f32,
        far: f32,
    ) -> Result<(), CameraRigError> {
        validate_state(&state)?;
        ensure_finite(aspect, "aspect")?;
        ensure_finite(far, "far")?;
        camera.look_at(state.eye, state.target, state.up)?;
        // Use state's near for FP anti-clipping control; caller-provided far.
        let near = clamp(state.near, MIN_NEAR, 0.5);
        camera.set_perspective(state.fov_y_degrees.to_radians(), aspect, near, far)?;
        Ok(())
    }
}

fn advance_head_motion(
    mut state: HeadMotionState,
    cfg: HeadMotionConfig,
    dt: f32,
    add_trauma: f32,
    stride: f32,
) -> HeadMotionState {
    let two_pi = std::f32::consts::TAU;
    if stride > 0.0 && cfg.bob_enabled && cfg.bob_frequency_hz > 0.0 {
        state.bob_phase = (state.bob_phase + dt * cfg.bob_frequency_hz * two_pi) % two_pi;
    }
    if stride > 0.0 && cfg.sway_enabled && cfg.sway_frequency_hz > 0.0 {
        state.sway_phase = (state.sway_phase + dt * cfg.sway_frequency_hz * two_pi) % two_pi;
    }
    if cfg.shake_enabled {
        state.shake_phase = (state.shake_phase + dt * 18.0 * two_pi) % two_pi;
        state.shake_trauma = clamp(state.shake_trauma + add_trauma, 0.0, 1.0);
        let decay = (-cfg.shake_decay * dt).exp();
        state.shake_trauma *= if decay.is_finite() {
            clamp(decay, 0.0, 1.0)
        } else {
            0.0
        };
        if state.shake_trauma < 0.0001 {
            state.shake_trauma = 0.0;
        }
    } else {
        state.shake_trauma = 0.0;
    }
    state
}

fn validate_state(state: &CameraState) -> Result<(), CameraRigError> {
    ensure_finite3(state.eye, "eye")?;
    ensure_finite3(state.target, "target")?;
    ensure_finite3(state.up, "up")?;
    ensure_finite3(state.head_offset, "head_offset")?;
    ensure_finite(state.fov_y_degrees, "fov_y_degrees")?;
    ensure_finite(state.near, "near")?;
    ensure_finite(state.desired_distance, "desired_distance")?;
    ensure_finite(state.distance, "distance")?;
    ensure_finite(state.collision_fraction, "collision_fraction")?;
    if state.fov_y_degrees < MIN_FOV_Y_DEGREES || state.fov_y_degrees > MAX_FOV_Y_DEGREES {
        return Err(CameraRigError::InvalidParameter("fov_y_degrees"));
    }
    if !(MIN_NEAR..=MAX_NEAR).contains(&state.near) {
        return Err(CameraRigError::InvalidParameter("near"));
    }
    if state.desired_distance < 0.0
        || state.distance < 0.0
        || !(0.0..=1.0).contains(&state.collision_fraction)
    {
        return Err(CameraRigError::InvalidParameter("distance"));
    }
    if length3(state.up) <= DEFAULT_EPSILON
        || length3(sub3(state.target, state.eye)) <= DEFAULT_EPSILON
    {
        return Err(CameraRigError::InvalidParameter("eye_target"));
    }
    for value in state.head_offset {
        if value.abs() > MAX_HEAD_OFFSET + 0.001 {
            return Err(CameraRigError::InvalidParameter("head_offset"));
        }
    }
    Ok(())
}

fn validate_ray_hit(hit: CameraRayHit, max_distance: f32) -> Result<(), CameraRigError> {
    ensure_finite(hit.distance, "ray_hit_distance")?;
    ensure_finite3(hit.point, "ray_hit_point")?;
    ensure_finite3(hit.normal, "ray_hit_normal")?;
    if hit.distance <= DEFAULT_EPSILON || hit.distance > max_distance {
        return Err(CameraRigError::CollisionQuery(
            "raycast вернул некорректное попадание".to_owned(),
        ));
    }
    Ok(())
}

fn validate_target(target: &Motor) -> Result<(), CameraRigError> {
    let point = target
        .apply_point([0.0, 0.0, 0.0])
        .map_err(|_| CameraRigError::InvalidTargetPose)?;
    ensure_finite3(point, "target_position")?;
    Ok(())
}

fn basis_from_yaw_pitch(yaw: f32, pitch: f32) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    let forward = normalize3([-sy * cp, sp, -cy * cp]).unwrap_or([0.0, 0.0, -1.0]);
    let world_up = [0.0, 1.0, 0.0];
    let right = normalize3(cross3(forward, world_up)).unwrap_or([1.0, 0.0, 0.0]);
    let up = normalize3(cross3(right, forward)).unwrap_or(world_up);
    (forward, up, right)
}

fn smooth_factor(sharpness: f32, dt: f32) -> f32 {
    if sharpness <= 0.0 {
        return 1.0;
    }
    let x = (-sharpness * dt).clamp(-100.0, 0.0);
    clamp(1.0 - x.exp(), 0.0, 1.0)
}

fn wrap_angle(angle: f32) -> f32 {
    let pi = std::f32::consts::PI;
    let two_pi = std::f32::consts::TAU;
    if !angle.is_finite() {
        return 0.0;
    }
    let mut a = (angle + pi) % two_pi;
    if a < 0.0 {
        a += two_pi;
    }
    a - pi
}

fn clamp(value: f32, min: f32, max: f32) -> f32 {
    value.max(min).min(max)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        lerp(a[0], b[0], t),
        lerp(a[1], b[1], t),
        lerp(a[2], b[2], t),
    ]
}

fn ensure_finite(value: f32, name: &'static str) -> Result<(), CameraRigError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(CameraRigError::InvalidParameter(name))
    }
}

fn ensure_finite3(value: [f32; 3], name: &'static str) -> Result<(), CameraRigError> {
    if is_finite3(value) {
        Ok(())
    } else {
        Err(CameraRigError::InvalidParameter(name))
    }
}

fn is_finite3(v: [f32; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn length3(v: [f32; 3]) -> f32 {
    dot3(v, v).sqrt()
}

fn normalize3(v: [f32; 3]) -> Option<[f32; 3]> {
    let len = length3(v);
    if !len.is_finite() || len <= DEFAULT_EPSILON {
        None
    } else {
        Some([v[0] / len, v[1] / len, v[2] / len])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ga_scene::{GeometryId, Scene};

    fn motor_at(x: f32, y: f32, z: f32) -> Motor {
        Motor::translation(x, y, z).expect("translation")
    }

    #[test]
    fn presets_validate_and_have_expected_ranges() {
        let knight = CameraPreset::knight();
        let kitten = CameraPreset::kitten();
        knight.validate().expect("knight preset");
        kitten.validate().expect("kitten preset");
        assert!((1.50..=1.75).contains(&knight.pivot_height));
        assert!((3.0..=5.0).contains(&knight.distance));
        assert!((65.0..=80.0).contains(&knight.fov_y_degrees));
        assert!((0.35..=0.65).contains(&kitten.pivot_height));
        assert!((1.2..=2.5).contains(&kitten.distance));
        assert!((70.0..=90.0).contains(&kitten.fov_y_degrees));
        assert!((1.84..=1.88).contains(&knight.first_person_eye_height));
        assert!((0.14..=0.20).contains(&knight.first_person_forward_offset));
        assert!((80.0..=90.0).contains(&knight.first_person_fov_y_degrees));
        assert!((0.05..=0.1).contains(&knight.first_person_near));
        assert!(knight.head_motion.bob_enabled && knight.head_motion.sway_enabled);
        assert!((0.005..=0.015).contains(&knight.head_motion.bob_amplitude));
        assert!((0.003..=0.008).contains(&knight.head_motion.sway_amplitude));
    }

    #[test]
    fn rejects_invalid_inputs_without_mutating_state() {
        let mut cam = CharacterCamera::new(CameraPreset::knight()).expect("camera");
        let before = cam.clone();
        let target = motor_at(0.0, 0.0, 0.0);
        let err = cam
            .update(f32::NAN, CameraInput::default(), &target, &())
            .expect_err("nan dt must fail");
        assert!(matches!(err, CameraRigError::InvalidParameter("dt")));
        assert_eq!(cam, before);

        let err = cam
            .update(
                0.016,
                CameraInput {
                    yaw_delta: f32::INFINITY,
                    ..CameraInput::default()
                },
                &target,
                &(),
            )
            .expect_err("bad input");
        assert!(matches!(err, CameraRigError::InvalidParameter("yaw_delta")));
        assert_eq!(cam, before);
        for stride in [f32::NAN, f32::INFINITY, -0.1, 1.1] {
            let err = cam
                .update(
                    0.016,
                    CameraInput {
                        stride,
                        ..CameraInput::default()
                    },
                    &target,
                    &(),
                )
                .expect_err("bad stride");
            assert!(matches!(err, CameraRigError::InvalidParameter("stride")));
            assert_eq!(cam, before);
        }
    }

    #[test]
    fn yaw_pitch_zoom_clamp_and_wrap() {
        let mut cam = CharacterCamera::new(CameraPreset::kitten()).expect("camera");
        let target = motor_at(0.0, 0.0, 0.0);
        let pose = cam
            .update(
                0.1,
                CameraInput {
                    yaw_delta: std::f32::consts::PI * 3.0,
                    pitch_delta: 10.0,
                    zoom_delta: 100.0,
                    ..CameraInput::default()
                },
                &target,
                &(),
            )
            .expect("update");
        assert!(cam.yaw() >= -std::f32::consts::PI && cam.yaw() <= std::f32::consts::PI);
        assert!(cam.pitch() <= 1.06);
        assert!(pose.distance <= 2.5 + 0.001);
        assert!(pose.desired_distance <= 2.5 + 0.001);
    }

    #[test]
    fn smoothing_is_deterministic() {
        let target = motor_at(1.0, 0.0, 2.0);
        let mut a = CharacterCamera::new(CameraPreset::knight()).expect("a");
        let mut b = CharacterCamera::new(CameraPreset::knight()).expect("b");
        let input = CameraInput {
            yaw_delta: 0.2,
            pitch_delta: 0.1,
            zoom_delta: -0.5,
            ..CameraInput::default()
        };
        let p1 = a.update(1.0 / 60.0, input, &target, &()).expect("p1");
        let p2 = b.update(1.0 / 60.0, input, &target, &()).expect("p2");
        assert_eq!(p1, p2);
        assert!(p1.distance > 0.0);
    }

    #[test]
    fn collision_reduces_distance_and_recovers() {
        let mut scene = Scene::new();
        // Wall/obstacle behind target: a sphere centered on camera ray.
        // Default knight yaw=0 => camera looks toward -Z, so camera is at +Z from pivot.
        scene
            .add_sphere(GeometryId(1), motor_at(0.0, 1.65, 2.0), 0.5)
            .expect("sphere");
        let mut cam = CharacterCamera::new(CameraPreset::knight()).expect("camera");
        let target = motor_at(0.0, 0.0, 0.0);
        let blocked = cam
            .update(0.1, CameraInput::default(), &target, &scene)
            .expect("blocked");
        assert!(blocked.collided);
        assert!(blocked.distance < blocked.desired_distance);
        assert!(blocked.collision_fraction < 1.0);
        assert!(blocked.eye[2] < 2.0); // camera pulled in front of obstacle

        scene.remove(GeometryId(1)).expect("remove");
        let recovered = cam
            .update(0.2, CameraInput::default(), &target, &scene)
            .expect("recovered");
        assert!(recovered.distance >= blocked.distance);
        assert!(
            recovered.distance < recovered.desired_distance - 1e-3,
            "recovery must interpolate instead of popping"
        );
        let mut last = recovered;
        for _ in 0..120 {
            last = cam
                .update(1.0 / 60.0, CameraInput::default(), &target, &scene)
                .expect("settle");
        }
        assert!((last.distance - last.desired_distance).abs() < 1e-3);
        assert!(!last.collided);
    }

    #[test]
    fn third_person_zoom_is_smooth_monotonic_and_deterministic() {
        let target = motor_at(2.0, 0.0, -1.0);
        let mut a = CharacterCamera::new(CameraPreset::knight()).expect("a");
        let mut b = CharacterCamera::new(CameraPreset::knight()).expect("b");
        let dt = 1.0 / 60.0;
        let first_a = a.update(dt, CameraInput::default(), &target, &()).unwrap();
        let first_b = b.update(dt, CameraInput::default(), &target, &()).unwrap();
        assert_eq!(first_a, first_b);
        let mut previous = first_a.distance;
        for frame in 0..90 {
            let input = CameraInput {
                zoom_delta: if frame < 30 { 0.75 } else { -0.5 },
                ..CameraInput::default()
            };
            let sa = a.update(dt, input, &target, &()).expect("zoom a");
            let sb = b.update(dt, input, &target, &()).expect("zoom b");
            assert_eq!(sa, sb, "zoom sequence must be deterministic");
            assert!(sa.distance.is_finite() && sa.distance > 0.0);
            if frame < 30 {
                assert!(sa.distance >= previous - 1e-4, "zoom-out must be monotonic");
                assert!(
                    sa.distance <= sa.desired_distance + 1e-4,
                    "distance must not overshoot desired"
                );
            } else {
                assert!(sa.distance <= previous + 1e-4, "zoom-in must be monotonic");
            }
            previous = sa.distance;
        }
        let final_state = a.update(dt, CameraInput::default(), &target, &()).unwrap();
        assert!(final_state.desired_distance >= 3.0 - 1e-4);
        assert!(final_state.desired_distance <= 5.0 + 1e-4);
    }

    #[test]
    fn third_person_running_jump_crouch_stays_finite_and_deterministic() {
        let mut scene = Scene::new();
        scene
            .add_sphere(GeometryId(1), motor_at(0.0, 1.65, 2.0), 0.5)
            .expect("sphere");
        let mut a = CharacterCamera::new(CameraPreset::knight()).expect("a");
        let mut b = CharacterCamera::new(CameraPreset::knight()).expect("b");
        let dt = 1.0 / 60.0;
        for frame in 0..180 {
            let t = frame as f32 * dt;
            // Fast run across the pivot obstacle with a jump arc and crouch dip.
            let x = -6.0 + 12.0 * (t / 3.0);
            let jump = if (0.8..1.3).contains(&t) {
                0.55 * ((t - 0.8) / 0.5 * std::f32::consts::PI).sin()
            } else {
                0.0
            };
            let crouch = if (1.5..2.1).contains(&t) { -0.45 } else { 0.0 };
            let target = motor_at(x, jump + crouch, 0.0);
            let input = CameraInput {
                yaw_delta: 0.003,
                pitch_delta: -0.001,
                stride: 1.0,
                ..CameraInput::default()
            };
            let sa = a.update(dt, input, &target, &scene).expect("a");
            let sb = b.update(dt, input, &target, &scene).expect("b");
            assert_eq!(sa, sb, "moving camera must be deterministic");
            assert!(sa.eye.iter().all(|v| v.is_finite()));
            assert!(sa.eye[1] >= jump + crouch + 0.049);
            assert!(sa.distance >= 0.0 && sa.distance <= sa.desired_distance + 1e-4);
        }
    }

    #[test]
    fn point_shape_does_not_break_update_and_empty_scene_is_safe() {
        let mut scene = Scene::new();
        scene
            .add_point(GeometryId(9), motor_at(0.0, 1.0, 1.0))
            .expect("point");
        let mut cam = CharacterCamera::new(CameraPreset::knight()).expect("camera");
        let target = motor_at(0.0, 0.0, 0.0);
        let pose = cam
            .update(0.016, CameraInput::default(), &target, &scene)
            .expect("pose");
        assert!(!pose.collided);
        assert!(pose.distance > 0.0);
    }

    #[test]
    fn climbing_and_riding_modes_adjust_limits() {
        let mut cam = CharacterCamera::new(CameraPreset::kitten()).expect("camera");
        let target = motor_at(0.0, 0.0, 0.0);
        let climbing = cam
            .update(
                0.1,
                CameraInput {
                    mode: Some(CameraMode::Climbing),
                    zoom_delta: 10.0,
                    ..CameraInput::default()
                },
                &target,
                &(),
            )
            .expect("climbing");
        assert_eq!(climbing.mode, CameraMode::Climbing);
        assert!(climbing.distance <= 1.8 + 0.01);

        let riding = cam
            .update(
                0.1,
                CameraInput {
                    mode: Some(CameraMode::Riding),
                    ..CameraInput::default()
                },
                &target,
                &(),
            )
            .expect("riding");
        assert_eq!(riding.mode, CameraMode::Riding);
        assert!(riding.distance <= 2.6 + 0.01);
    }

    #[test]
    fn first_person_pose_clamps_and_has_expected_eye_height() {
        let mut cam = CharacterCamera::new(CameraPreset::knight()).expect("camera");
        cam.set_style(CameraStyle::FirstPerson).expect("fp");
        let target = motor_at(0.0, 0.0, 0.0);
        let state = cam
            .update(
                0.016,
                CameraInput {
                    pitch_delta: 10.0,
                    yaw_delta: 0.5,
                    ..CameraInput::default()
                },
                &target,
                &(),
            )
            .expect("fp");
        assert_eq!(state.style, CameraStyle::FirstPerson);
        let preset = CameraPreset::knight();
        assert!((1.84..=1.88).contains(&preset.first_person_eye_height));
        assert!(
            state.eye[1] >= preset.first_person_eye_height - 0.05
                && state.eye[1] <= preset.first_person_eye_height + 0.05
        );
        assert!(state.fov_y_degrees >= 80.0 && state.fov_y_degrees <= 90.0);
        assert!(cam.pitch() <= 1.46);
        assert!(state.near >= 0.05 - 0.001 && state.near <= 0.1 + 0.001);
        assert!(length3(sub3(state.target, state.eye)) > 0.5);
    }

    #[test]
    fn first_person_anti_clip_adjusts_near_without_third_person_boom() {
        let mut scene = Scene::new();
        // Wall directly in front of FP camera.
        // Default FP yaw=0 looks toward -Z, eye around y=1.86.
        scene
            .add_sphere(GeometryId(2), motor_at(0.0, 1.86, -0.2), 0.1)
            .expect("sphere");
        let mut cam = CharacterCamera::new(CameraPreset::knight()).expect("camera");
        cam.set_style(CameraStyle::FirstPerson).expect("fp");
        let target = motor_at(0.0, 0.0, 0.0);
        let state = cam
            .update(0.016, CameraInput::default(), &target, &scene)
            .expect("state");
        assert_eq!(state.style, CameraStyle::FirstPerson);
        assert!(state.near <= 0.1);
        assert!(state.near >= 0.01);
        // Still near head position, not a third-person boom.
        assert!(state.eye[1] > 1.5);
        assert!(state.eye[2].abs() < 0.5);
    }

    #[test]
    fn switching_styles_and_characters_is_deterministic_and_safe() {
        let target = motor_at(2.0, 0.0, -1.0);
        let mut knight = CharacterCamera::new(CameraPreset::knight()).expect("knight");
        let mut kitten = CharacterCamera::new(CameraPreset::kitten()).expect("kitten");

        let k1 = knight
            .update(
                0.016,
                CameraInput {
                    style: Some(CameraStyle::FirstPerson),
                    yaw_delta: 0.1,
                    ..CameraInput::default()
                },
                &target,
                &(),
            )
            .expect("k1");
        assert_eq!(k1.style, CameraStyle::FirstPerson);
        let k2 = knight
            .update(
                0.016,
                CameraInput {
                    style: Some(CameraStyle::ThirdPerson),
                    ..CameraInput::default()
                },
                &target,
                &(),
            )
            .expect("k2");
        assert_eq!(k2.style, CameraStyle::ThirdPerson);
        assert!(k2.distance > 0.0);

        let c1 = kitten
            .update(
                0.016,
                CameraInput {
                    mode: Some(CameraMode::Riding),
                    yaw_delta: -0.2,
                    ..CameraInput::default()
                },
                &target,
                &(),
            )
            .expect("c1");
        assert_eq!(c1.mode, CameraMode::Riding);
        assert_eq!(c1.style, CameraStyle::ThirdPerson);
        assert!(c1.eye[1] < 2.0);
    }

    #[test]
    fn viewmodel_hooks_and_bob_shake_disable() {
        let mut preset = CameraPreset::knight();
        preset.head_motion.bob_enabled = false;
        preset.head_motion.sway_enabled = false;
        preset.head_motion.shake_enabled = false;
        let mut cam = CharacterCamera::new(preset).expect("cam");
        cam.set_style(CameraStyle::FirstPerson).expect("fp");
        let target = motor_at(0.0, 0.0, 0.0);
        let a = cam
            .update(
                0.016,
                CameraInput {
                    shake_trauma: 1.0,
                    ..CameraInput::default()
                },
                &target,
                &(),
            )
            .expect("a");
        let b = cam
            .update(
                0.016,
                CameraInput {
                    shake_trauma: 1.0,
                    ..CameraInput::default()
                },
                &target,
                &(),
            )
            .expect("b");
        assert_eq!(a.head_offset, [0.0, 0.0, 0.0]);
        assert_eq!(b.head_offset, [0.0, 0.0, 0.0]);
        assert_eq!(a.viewmodel.socket_weapon_r, "socket_weapon_r");
        assert_eq!(a.viewmodel.socket_shield, "socket_shield");
        assert_eq!(a.viewmodel.socket_visor, "socket_visor");
        assert_eq!(
            a.viewmodel.socket_hand_interaction_l,
            "socket_hand_interaction_l"
        );
    }

    #[test]
    fn first_person_step_bob_is_zero_standing_and_bounded_walking() {
        let preset = CameraPreset::knight();
        let motion = preset.head_motion;
        let dt = 1.0 / 60.0;
        let target = motor_at(0.0, 0.0, 0.0);
        let mut cam = CharacterCamera::new(preset).expect("cam");
        cam.set_style(CameraStyle::FirstPerson).expect("fp");
        // Standing: exact zero offset and no phase advancement.
        for frame in 0..120 {
            let state = cam
                .update(
                    dt,
                    CameraInput {
                        reset: frame == 0,
                        ..CameraInput::default()
                    },
                    &target,
                    &(),
                )
                .expect("standing");
            assert_eq!(state.head_offset, [0.0, 0.0, 0.0]);
            assert!((state.eye[1] - preset.first_person_eye_height).abs() < 1e-4);
        }
        // Walking: small, bounded, deterministic bob/sway.
        let mut max_y = 0.0_f32;
        let mut max_x = 0.0_f32;
        let mut seen_y = false;
        let mut other = CharacterCamera::new(preset).expect("other");
        other.set_style(CameraStyle::FirstPerson).expect("other fp");
        for _ in 0..120 {
            let input = CameraInput {
                stride: 1.0,
                ..CameraInput::default()
            };
            let state = cam.update(dt, input, &target, &()).expect("walk");
            let twin = other.update(dt, input, &target, &()).expect("twin");
            assert_eq!(state, twin);
            max_y = max_y.max(state.head_offset[1].abs());
            max_x = max_x.max(state.head_offset[0].abs());
            if state.head_offset[1].abs() > 1e-4 {
                seen_y = true;
            }
            assert!(state.head_offset.iter().all(|value| value.is_finite()));
        }
        assert!(seen_y, "walking must produce a visible vertical bob");
        assert!(max_y > 0.002 && max_y <= motion.bob_amplitude + 1e-4);
        assert!(max_x > 0.001 && max_x <= motion.sway_amplitude + 1e-4);
        // Stop walking: the blend decays to exact zero (no residual sway).
        let mut last = [1.0_f32; 3];
        for _ in 0..240 {
            let state = cam
                .update(dt, CameraInput::default(), &target, &())
                .expect("stop");
            last = state.head_offset;
            assert!(state.head_offset.iter().all(|value| value.is_finite()));
        }
        assert_eq!(last, [0.0, 0.0, 0.0]);
        let settled = cam
            .update(dt, CameraInput::default(), &target, &())
            .expect("settled");
        assert!((settled.eye[1] - preset.first_person_eye_height).abs() < 1e-3);
    }

    #[test]
    fn collision_query_error_does_not_mutate_state() {
        struct BadCollider;
        impl CameraCollider for BadCollider {
            fn raycast(
                &self,
                _origin: [f32; 3],
                _direction: [f32; 3],
                _max_distance: f32,
            ) -> Result<Option<CameraRayHit>, CameraRigError> {
                Err(CameraRigError::CollisionQuery("boom".to_owned()))
            }
        }
        let mut cam = CharacterCamera::new(CameraPreset::knight()).expect("cam");
        let target = motor_at(0.0, 0.0, 0.0);
        cam.update(0.016, CameraInput::default(), &target, &())
            .expect("ok");
        let before = cam.clone();
        let err = cam
            .update(0.016, CameraInput::default(), &target, &BadCollider)
            .expect_err("err");
        assert!(matches!(err, CameraRigError::CollisionQuery(_)));
        assert_eq!(cam, before);
    }

    #[test]
    fn apply_to_render_camera_works() {
        let mut cam = CharacterCamera::new(CameraPreset::knight()).expect("cam");
        let target = motor_at(0.0, 0.0, 0.0);
        let state = cam
            .update(0.016, CameraInput::default(), &target, &())
            .expect("state");
        let mut render = Camera::default();
        cam.apply_state_to_camera(state, &mut render, 16.0 / 9.0, 0.1, 100.0)
            .expect("apply");
        assert!(render.view()[0].is_finite());
        assert!(render.projection()[0].is_finite());
    }

    #[test]
    fn first_person_eye_is_attached_to_head_with_small_face_offset() {
        let preset = CameraPreset::knight();
        assert!((0.14..=0.20).contains(&preset.first_person_forward_offset));
        assert!((1.84..=1.88).contains(&preset.first_person_eye_height));
        let kitten = CameraPreset::kitten();
        assert!((kitten.first_person_forward_offset - 0.0).abs() < 1e-6);

        let mut cam = CharacterCamera::new(preset).expect("cam");
        cam.set_style(CameraStyle::FirstPerson).expect("fp");
        let scene = Scene::new();
        let target = Motor::identity();
        let state = cam
            .update(
                1.0 / 60.0,
                CameraInput {
                    yaw_delta: 0.0,
                    pitch_delta: 0.0,
                    zoom_delta: 0.0,
                    mode: None,
                    style: None,
                    reset: true,
                    shake_trauma: 0.0,
                    stride: 0.0,
                },
                &target,
                &scene,
            )
            .expect("state");
        // Eye stays attached to the player-origin head target with only the small
        // face-plane forward offset: p' = R*p + translation (yaw=0 looks along -Z).
        let forward = basis_from_yaw_pitch(0.0, 0.0).0;
        let expected = [
            forward[0] * preset.first_person_forward_offset,
            preset.first_person_eye_height,
            forward[2] * preset.first_person_forward_offset,
        ];
        let d = ((state.eye[0] - expected[0]).powi(2)
            + (state.eye[1] - expected[1]).powi(2)
            + (state.eye[2] - expected[2]).powi(2))
        .sqrt();
        assert!(
            d < 1e-4,
            "FP eye must stay attached to head/eye target, d={d}"
        );
        assert!((state.eye[1] - preset.first_person_eye_height).abs() < 1e-3);
        assert!(
            (state.target[1] - state.eye[1]).abs() < 1e-4,
            "level look direction keeps eye height"
        );

        let mut bad = preset;
        bad.first_person_forward_offset = 2.0;
        assert!(matches!(
            bad.validate(),
            Err(CameraRigError::InvalidParameter(
                "first_person_forward_offset"
            ))
        ));
        bad.first_person_forward_offset = 0.5;
        assert!(matches!(
            bad.validate(),
            Err(CameraRigError::InvalidParameter(
                "first_person_forward_offset"
            ))
        ));
        bad.first_person_forward_offset = f32::NAN;
        assert!(matches!(
            bad.validate(),
            Err(CameraRigError::InvalidParameter(
                "first_person_forward_offset"
            ))
        ));
    }

    #[test]
    fn preset_validation_rejects_knight_eye_height_out_of_range() {
        let mut bad = CameraPreset::knight();
        bad.first_person_eye_height = 0.9;
        let err = bad.validate().expect_err("knight eye height too low");
        assert!(matches!(
            err,
            CameraRigError::InvalidParameter("first_person_eye_height")
        ));

        let mut bad = CameraPreset::knight();
        bad.first_person_eye_height = 2.6;
        let err = bad.validate().expect_err("knight eye height too high");
        assert!(matches!(
            err,
            CameraRigError::InvalidParameter("first_person_eye_height")
        ));

        let mut kitten = CameraPreset::kitten();
        kitten.first_person_eye_height = 0.45;
        kitten
            .validate()
            .expect("kitten keeps its own eye height range");
    }

    #[test]
    fn collision_bad_hit_does_not_mutate_state() {
        struct BadHitCollider;
        impl CameraCollider for BadHitCollider {
            fn raycast(
                &self,
                _origin: [f32; 3],
                _direction: [f32; 3],
                max_distance: f32,
            ) -> Result<Option<CameraRayHit>, CameraRigError> {
                let _ = max_distance;
                Ok(Some(CameraRayHit {
                    distance: f32::NAN,
                    point: [0.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                }))
            }
        }

        let mut cam = CharacterCamera::new(CameraPreset::knight()).expect("cam");
        let target = motor_at(0.0, 0.0, 0.0);
        cam.update(0.016, CameraInput::default(), &target, &())
            .expect("ok");
        let before = cam.clone();

        for hit in [
            CameraRayHit {
                distance: f32::NAN,
                point: [0.0, 0.0, 0.0],
                normal: [0.0, 1.0, 0.0],
            },
            CameraRayHit {
                distance: f32::INFINITY,
                point: [0.0, 0.0, 0.0],
                normal: [0.0, 1.0, 0.0],
            },
            CameraRayHit {
                distance: -1.0,
                point: [0.0, 0.0, 0.0],
                normal: [0.0, 1.0, 0.0],
            },
            CameraRayHit {
                distance: 0.5,
                point: [f32::NAN, 0.0, 0.0],
                normal: [0.0, 1.0, 0.0],
            },
            CameraRayHit {
                distance: 10.0,
                point: [0.0, 0.0, 0.0],
                normal: [0.0, 1.0, 0.0],
            },
        ] {
            struct OneHit(CameraRayHit);
            impl CameraCollider for OneHit {
                fn raycast(
                    &self,
                    _origin: [f32; 3],
                    _direction: [f32; 3],
                    _max_distance: f32,
                ) -> Result<Option<CameraRayHit>, CameraRigError> {
                    Ok(Some(self.0))
                }
            }
            let err = cam
                .update(0.016, CameraInput::default(), &target, &OneHit(hit))
                .expect_err("bad hit must fail");
            assert!(matches!(
                err,
                CameraRigError::CollisionQuery(_) | CameraRigError::InvalidParameter(_)
            ));
            assert_eq!(cam, before);
        }

        let err = cam
            .update(0.016, CameraInput::default(), &target, &BadHitCollider)
            .expect_err("nan hit must fail");
        assert!(matches!(
            err,
            CameraRigError::CollisionQuery(_) | CameraRigError::InvalidParameter(_)
        ));
        assert_eq!(cam, before);
    }

    #[test]
    fn collision_bad_penetration_does_not_mutate_state() {
        struct BadPenetration;
        impl CameraCollider for BadPenetration {
            fn raycast(
                &self,
                _origin: [f32; 3],
                _direction: [f32; 3],
                _max_distance: f32,
            ) -> Result<Option<CameraRayHit>, CameraRigError> {
                Ok(None)
            }
            fn correct_sphere_penetration(
                &self,
                _position: [f32; 3],
                _camera_radius: f32,
            ) -> Result<[f32; 3], CameraRigError> {
                Ok([f32::NAN, 0.0, 0.0])
            }
        }

        let mut cam = CharacterCamera::new(CameraPreset::knight()).expect("cam");
        let target = motor_at(0.0, 0.0, 0.0);
        cam.update(0.016, CameraInput::default(), &target, &())
            .expect("ok");
        let before = cam.clone();
        let err = cam
            .update(0.016, CameraInput::default(), &target, &BadPenetration)
            .expect_err("bad penetration must fail");
        assert!(matches!(err, CameraRigError::InvalidParameter(_)));
        assert_eq!(cam, before);
    }

    #[test]
    fn update_benchmark_smoke_is_deterministic() {
        fn run() -> f32 {
            let mut cam = CharacterCamera::new(CameraPreset::knight()).expect("cam");
            let mut checksum = 0.0_f32;
            let dt = 1.0 / 60.0;
            for frame in 0..2_000 {
                let t = frame as f32 * dt;
                let target = motor_at((t * 0.7).sin() * 2.0, (t * 1.3).sin() * 0.2, t * 0.5);
                let input = CameraInput {
                    yaw_delta: 0.001 * ((frame % 7) as f32 - 3.0),
                    pitch_delta: 0.0005 * ((frame % 5) as f32 - 2.0),
                    zoom_delta: if frame % 200 < 100 { 0.01 } else { -0.01 },
                    stride: if frame % 120 < 80 { 1.0 } else { 0.0 },
                    ..CameraInput::default()
                };
                let state = cam.update(dt, input, &target, &()).expect("update");
                checksum += state.eye[0] * 0.1 + state.eye[1] * 0.2 + state.eye[2] * 0.3;
                checksum += state.distance * 0.01 + state.fov_y_degrees * 0.001;
            }
            checksum
        }

        let a = run();
        let b = run();
        assert!(a.is_finite());
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "camera update must be deterministic"
        );
    }
}
