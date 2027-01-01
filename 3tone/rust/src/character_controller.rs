use crate::collision3d::{
    closest_points_shapes, overlap_shapes, sweep_shape, Capsule, ColliderId, CollisionError,
    CollisionFilter, CollisionWorld, Shape, COLLISION_EPSILON,
};
use std::fmt;

/// Maximum simulation delta time accepted by [`CharacterController::update`] (seconds).
/// Larger values must be split by the caller to keep sweep/step behavior stable.
pub const MAX_DT_SECONDS: f32 = 0.1;
/// Minimum positive dt accepted by update (seconds). Smaller non-zero values are treated as invalid
/// to avoid denorm/unstable integration.
pub const MIN_DT_SECONDS: f32 = 1.0e-6;
/// Maximum sub-steps for a single update to prevent tunneling on fast motion.
pub const MAX_SUBSTEPS: usize = 8;
/// Small skin distance kept from contact surfaces to avoid self-overlap jitter.
pub const CONTACT_SKIN: f32 = 0.002;
/// Allowed numerical tolerance for ground/slope checks.
pub const GROUND_NORMAL_EPSILON: f32 = 1.0e-4;
/// Maximum speed magnitude (m/s) accepted by config/input-derived motion.
pub const MAX_SPEED: f32 = 100.0;
/// Maximum acceleration (m/s^2).
pub const MAX_ACCELERATION: f32 = 500.0;
/// Maximum gravity magnitude (m/s^2).
pub const MAX_GRAVITY: f32 = 200.0;
/// Maximum jump/impulse speed (m/s).
pub const MAX_JUMP_SPEED: f32 = 100.0;
/// Maximum step/ledge/climb height (m).
pub const MAX_STEP_HEIGHT: f32 = 3.0;
/// Maximum capsule dimension (m).
pub const MAX_CHARACTER_SIZE: f32 = 10.0;
/// Maximum coyote/jump buffer time (s).
pub const MAX_TIME_WINDOW: f32 = 1.0;

/// Typed errors returned by character controller operations.
#[derive(Clone, Debug, PartialEq)]
pub enum CharacterControllerError {
    /// Non-finite or out-of-range numeric parameter.
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Invalid parameter value.
        value: f32,
    },
    /// Move direction is invalid (NaN/Inf). Zero direction is allowed.
    InvalidDirection {
        /// Direction parameter name.
        axis: &'static str,
        /// Invalid direction vector.
        value: [f32; 3],
    },
    /// Delta time is invalid for deterministic simulation.
    InvalidDt {
        /// Invalid delta time in seconds.
        dt: f32,
    },
    /// Collision query/shape operation failed.
    Collision(CollisionError),
    /// World contains an invalid collider shape relevant to the query.
    InvalidWorldShape {
        /// Identifier of the invalid collider.
        collider_id: u32,
        /// Validation error returned by the collider shape.
        source: CollisionError,
    },
    /// Numeric overflow while integrating/sweeping.
    NumericOverflow(&'static str),
}

impl fmt::Display for CharacterControllerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter { name, value } => {
                write!(
                    f,
                    "Р Р…Р ВµР С”Р С•РЎР‚РЎР‚Р ВµР С”РЎвЂљР Р…РЎвЂ№Р в„– Р С—Р В°РЎР‚Р В°Р СР ВµРЎвЂљРЎР‚ Р С”Р С•Р Р…РЎвЂљРЎР‚Р С•Р В»Р В»Р ВµРЎР‚Р В° Р С—Р ВµРЎР‚РЎРѓР С•Р Р…Р В°Р В¶Р В° `{name}`: {value}"
                )
            }
            Self::InvalidDirection { axis, value } => write!(
                f,
                "Р Р…Р ВµР С”Р С•РЎР‚РЎР‚Р ВµР С”РЎвЂљР Р…Р С•Р Вµ Р Р…Р В°Р С—РЎР‚Р В°Р Р†Р В»Р ВµР Р…Р С‘Р Вµ `{axis}`: [{}, {}, {}]",
                value[0], value[1], value[2]
            ),
            Self::InvalidDt { dt } => {
                write!(f, "Р Р…Р ВµР С”Р С•РЎР‚РЎР‚Р ВµР С”РЎвЂљР Р…РЎвЂ№Р в„– РЎв‚¬Р В°Р С– РЎРѓР С‘Р СРЎС“Р В»РЎРЏРЎвЂ Р С‘Р С‘ Р С—Р ВµРЎР‚РЎРѓР С•Р Р…Р В°Р В¶Р В° dt={dt} (Р С•Р В¶Р С‘Р Т‘Р В°Р ВµРЎвЂљРЎРѓРЎРЏ Р С”Р С•Р Р…Р ВµРЎвЂЎР Р…Р С•Р Вµ Р В·Р Р…Р В°РЎвЂЎР ВµР Р…Р С‘Р Вµ Р Р† Р Т‘Р С‘Р В°Р С—Р В°Р В·Р С•Р Р…Р Вµ {MIN_DT_SECONDS}..={MAX_DT_SECONDS})")
            }
            Self::Collision(err) => write!(
                f,
                "Р С•РЎв‚¬Р С‘Р В±Р С”Р В° Р С”Р С•Р В»Р В»Р С‘Р В·Р С‘Р С‘ Р С”Р С•Р Р…РЎвЂљРЎР‚Р С•Р В»Р В»Р ВµРЎР‚Р В° Р С—Р ВµРЎР‚РЎРѓР С•Р Р…Р В°Р В¶Р В°: {err}"
            ),
            Self::InvalidWorldShape {
                collider_id,
                source,
            } => {
                write!(
                    f,
                    "Р Р…Р ВµР С”Р С•РЎР‚РЎР‚Р ВµР С”РЎвЂљР Р…Р В°РЎРЏ РЎвЂћР С•РЎР‚Р СР В° Р С”Р С•Р В»Р В»Р В°Р в„–Р Т‘Р ВµРЎР‚Р В° #{collider_id} Р Р† Р СР С‘РЎР‚Р Вµ: {source}"
                )
            }
            Self::NumericOverflow(ctx) => {
                write!(f, "РЎвЂЎР С‘РЎРѓР В»Р С•Р Р†Р С•Р Вµ Р С—Р ВµРЎР‚Р ВµР С—Р С•Р В»Р Р…Р ВµР Р…Р С‘Р Вµ Р Р† Р С”Р С•Р Р…РЎвЂљРЎР‚Р С•Р В»Р В»Р ВµРЎР‚Р Вµ Р С—Р ВµРЎР‚РЎРѓР С•Р Р…Р В°Р В¶Р В°: {ctx}")
            }
        }
    }
}

impl std::error::Error for CharacterControllerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Collision(err) | Self::InvalidWorldShape { source: err, .. } => Some(err),
            _ => None,
        }
    }
}

impl From<CollisionError> for CharacterControllerError {
    fn from(value: CollisionError) -> Self {
        Self::Collision(value)
    }
}

fn ensure_finite_param(name: &'static str, value: f32) -> Result<f32, CharacterControllerError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(CharacterControllerError::InvalidParameter { name, value })
    }
}

fn ensure_positive_param(name: &'static str, value: f32) -> Result<f32, CharacterControllerError> {
    let value = ensure_finite_param(name, value)?;
    if value > 0.0 {
        Ok(value)
    } else {
        Err(CharacterControllerError::InvalidParameter { name, value })
    }
}

fn ensure_non_negative_param(
    name: &'static str,
    value: f32,
) -> Result<f32, CharacterControllerError> {
    let value = ensure_finite_param(name, value)?;
    if value >= 0.0 {
        Ok(value)
    } else {
        Err(CharacterControllerError::InvalidParameter { name, value })
    }
}

fn ensure_finite_vec3(
    axis: &'static str,
    value: [f32; 3],
) -> Result<[f32; 3], CharacterControllerError> {
    if value[0].is_finite() && value[1].is_finite() && value[2].is_finite() {
        Ok(value)
    } else {
        Err(CharacterControllerError::InvalidDirection { axis, value })
    }
}

fn vec_add(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn vec_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn vec_scale(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn vec_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn vec_len_sq(a: [f32; 3]) -> f32 {
    vec_dot(a, a)
}
fn vec_len(a: [f32; 3]) -> f32 {
    vec_len_sq(a).sqrt()
}
fn vec_norm_or_zero(a: [f32; 3]) -> [f32; 3] {
    let n = vec_len(a);
    if n.is_finite() && n > COLLISION_EPSILON {
        vec_scale(a, 1.0 / n)
    } else {
        [0.0, 0.0, 0.0]
    }
}
fn clamp_f32(v: f32, lo: f32, hi: f32) -> f32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}
fn is_finite_vec3(v: [f32; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}
/// Character preset from GDD Р’В§26.2 / Р’В§38.6.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CharacterPreset {
    /// Knight: taller/heavier capsule, lower jump, can push through normal doors.
    Knight,
    /// Kitten: small capsule, faster sprint, higher jump, can pass narrow gaps.
    Kitten,
    /// User-provided configuration; all fields are validated by [`CharacterConfig::validate`].
    Custom,
}

/// Movement mode. `Climbing` is a lightweight ledge/ladder mode where gravity can be
/// reduced/disabled by caller policy; this module provides state/contract and a basic ledge-climb
/// helper.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CharacterMode {
    /// Normal walking/falling movement with gravity and ground projection.
    Walking,
    /// Climbing/ledge mode. Caller may drive velocity directly; gravity is not auto-applied.
    Climbing,
}

/// Character configuration.
///
/// Contract:
/// - All scalar fields must be finite and within documented limits.
/// - `radius` and `half_height` describe the capsule around the vertical centerline.
///   Full collider height is `2 * half_height + 2 * radius`.
/// - `position` used by [`CharacterController`] is the feet point (center of capsule bottom cap).
/// - Speeds are horizontal target magnitudes in m/s for walk/run/sprint.
/// - `jump_height` is converted to initial vertical speed as `sqrt(2 * gravity * jump_height)`.
/// - `max_step_height` is the automatic step-up limit used during horizontal movement.
/// - `max_ledge_height` is the maximum ledge/climb grab height exposed for gameplay hooks.
/// - `max_slope_degrees` limits walkable ground; steeper contacts are treated as walls/slide.
/// - `skin_width` is reserved for depenetration/contact spacing and must be small.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CharacterConfig {
    /// Preset kind the configuration was created from.
    pub preset: CharacterPreset,
    /// Capsule radius (m).
    pub radius: f32,
    /// Capsule inner segment half-height (m). Total height = `2*radius + 2*half_height`.
    pub half_height: f32,
    /// Walk speed (m/s).
    pub walk_speed: f32,
    /// Run speed (m/s).
    pub run_speed: f32,
    /// Sprint speed (m/s).
    pub sprint_speed: f32,
    /// Jump apex height (m).
    pub jump_height: f32,
    /// Gravity magnitude (m/s^2, positive).
    pub gravity: f32,
    /// Ground horizontal acceleration (m/s^2).
    pub ground_acceleration: f32,
    /// Ground horizontal deceleration when no input (m/s^2).
    pub ground_deceleration: f32,
    /// Air horizontal acceleration (m/s^2).
    pub air_acceleration: f32,
    /// Air horizontal deceleration when no input (m/s^2).
    pub air_deceleration: f32,
    /// Fraction of horizontal control retained in air [0..=1].
    pub air_control: f32,
    /// Automatic step-up height (m).
    pub max_step_height: f32,
    /// Maximum ledge/climb grab height (m), used by ledge hook.
    pub max_ledge_height: f32,
    /// Maximum walkable slope angle in degrees [0..=80].
    pub max_slope_degrees: f32,
    /// Coyote time after leaving ground where jump is still allowed (s).
    pub coyote_time: f32,
    /// Jump buffer time while airborne before landing (s).
    pub jump_buffer_time: f32,
    /// Maximum horizontal speed clamp (m/s).
    pub max_horizontal_speed: f32,
    /// Maximum vertical speed clamp magnitude (m/s).
    pub max_vertical_speed: f32,
    /// Contact skin width (m).
    pub skin_width: f32,
    /// Mass-like scalar for gameplay systems (kg-equivalent, not used by kinematic solver).
    pub mass: f32,
    /// Rotation speed for facing direction (rad/s). Not applied to physics, only exposed as contract.
    pub turn_speed: f32,
}

impl CharacterConfig {
    /// Knight preset (GDD Р’В§26.2): height ~1.98m, radius 0.36m.
    pub fn knight() -> Self {
        Self {
            preset: CharacterPreset::Knight,
            radius: 0.36,
            half_height: 0.63, // total = 2*0.36 + 2*0.63 = 1.98
            walk_speed: 2.0,
            run_speed: 4.5,
            sprint_speed: 6.5,
            jump_height: 0.6,
            gravity: 20.0,
            ground_acceleration: 40.0,
            ground_deceleration: 45.0,
            air_acceleration: 14.0,
            air_deceleration: 2.0,
            air_control: 0.65,
            max_step_height: 0.45,
            max_ledge_height: 1.4,
            max_slope_degrees: 50.0,
            coyote_time: 0.10,
            jump_buffer_time: 0.10,
            max_horizontal_speed: 12.0,
            max_vertical_speed: 30.0,
            skin_width: CONTACT_SKIN,
            mass: 90.0,
            turn_speed: 10.0,
        }
    }

    /// Kitten preset (GDD Р’В§26.2): height ~0.30m, radius 0.10m.
    pub fn kitten() -> Self {
        Self {
            preset: CharacterPreset::Kitten,
            radius: 0.10,
            half_height: 0.05, // total = 2*0.10 + 2*0.05 = 0.30
            walk_speed: 1.8,
            run_speed: 5.0,
            sprint_speed: 8.0,
            jump_height: 1.2,
            gravity: 22.0,
            ground_acceleration: 55.0,
            ground_deceleration: 60.0,
            air_acceleration: 22.0,
            air_deceleration: 2.0,
            air_control: 0.85,
            max_step_height: 0.35,
            max_ledge_height: 1.8,
            max_slope_degrees: 55.0,
            coyote_time: 0.12,
            jump_buffer_time: 0.10,
            max_horizontal_speed: 16.0,
            max_vertical_speed: 30.0,
            skin_width: CONTACT_SKIN,
            mass: 4.0,
            turn_speed: 16.0,
        }
    }

    /// Validates config invariants. Returns a typed error for any invalid field.
    #[allow(clippy::too_many_lines)] // Explicit field-by-field validation keeps error names precise.
    pub fn validate(&self) -> Result<(), CharacterControllerError> {
        let radius = ensure_positive_param("radius", self.radius)?;
        let half_height = ensure_non_negative_param("half_height", self.half_height)?;
        let total_height = radius * 2.0 + half_height * 2.0;
        if !total_height.is_finite() || total_height <= 0.0 || total_height > MAX_CHARACTER_SIZE {
            return Err(CharacterControllerError::InvalidParameter {
                name: "total_height",
                value: total_height,
            });
        }
        if radius > MAX_CHARACTER_SIZE || half_height > MAX_CHARACTER_SIZE {
            return Err(CharacterControllerError::InvalidParameter {
                name: "radius/half_height",
                value: radius.max(half_height),
            });
        }
        let walk = ensure_non_negative_param("walk_speed", self.walk_speed)?;
        let run = ensure_non_negative_param("run_speed", self.run_speed)?;
        let sprint = ensure_non_negative_param("sprint_speed", self.sprint_speed)?;
        if walk > MAX_SPEED || run > MAX_SPEED || sprint > MAX_SPEED {
            return Err(CharacterControllerError::InvalidParameter {
                name: "speed",
                value: sprint.max(run).max(walk),
            });
        }
        if !(walk <= run && run <= sprint) {
            return Err(CharacterControllerError::InvalidParameter {
                name: "walk/run/sprint ordering",
                value: sprint,
            });
        }
        let jump_h = ensure_non_negative_param("jump_height", self.jump_height)?;
        if jump_h > MAX_CHARACTER_SIZE {
            return Err(CharacterControllerError::InvalidParameter {
                name: "jump_height",
                value: jump_h,
            });
        }
        let gravity = ensure_positive_param("gravity", self.gravity)?;
        if gravity > MAX_GRAVITY {
            return Err(CharacterControllerError::InvalidParameter {
                name: "gravity",
                value: gravity,
            });
        }
        for (name, value) in [
            ("ground_acceleration", self.ground_acceleration),
            ("ground_deceleration", self.ground_deceleration),
            ("air_acceleration", self.air_acceleration),
            ("air_deceleration", self.air_deceleration),
        ] {
            let v = ensure_non_negative_param(name, value)?;
            if v > MAX_ACCELERATION {
                return Err(CharacterControllerError::InvalidParameter { name, value: v });
            }
        }
        let air_control = ensure_finite_param("air_control", self.air_control)?;
        if !(0.0..=1.0).contains(&air_control) {
            return Err(CharacterControllerError::InvalidParameter {
                name: "air_control",
                value: air_control,
            });
        }
        let step = ensure_non_negative_param("max_step_height", self.max_step_height)?;
        if step > MAX_STEP_HEIGHT {
            return Err(CharacterControllerError::InvalidParameter {
                name: "max_step_height",
                value: step,
            });
        }
        let ledge = ensure_non_negative_param("max_ledge_height", self.max_ledge_height)?;
        if ledge > MAX_STEP_HEIGHT {
            return Err(CharacterControllerError::InvalidParameter {
                name: "max_ledge_height",
                value: ledge,
            });
        }
        let slope = ensure_finite_param("max_slope_degrees", self.max_slope_degrees)?;
        if !(0.0..=80.0).contains(&slope) {
            return Err(CharacterControllerError::InvalidParameter {
                name: "max_slope_degrees",
                value: slope,
            });
        }
        let coyote = ensure_non_negative_param("coyote_time", self.coyote_time)?;
        let buffer = ensure_non_negative_param("jump_buffer_time", self.jump_buffer_time)?;
        if coyote > MAX_TIME_WINDOW || buffer > MAX_TIME_WINDOW {
            return Err(CharacterControllerError::InvalidParameter {
                name: "coyote/buffer_time",
                value: coyote.max(buffer),
            });
        }
        let max_h = ensure_positive_param("max_horizontal_speed", self.max_horizontal_speed)?;
        let max_v = ensure_positive_param("max_vertical_speed", self.max_vertical_speed)?;
        if max_h > MAX_SPEED || max_v > MAX_SPEED {
            return Err(CharacterControllerError::InvalidParameter {
                name: "max_speed",
                value: max_h.max(max_v),
            });
        }
        let skin = ensure_non_negative_param("skin_width", self.skin_width)?;
        if skin >= radius || skin > 0.1 {
            return Err(CharacterControllerError::InvalidParameter {
                name: "skin_width",
                value: skin,
            });
        }
        let mass = ensure_positive_param("mass", self.mass)?;
        if mass > 1_000_000.0 {
            return Err(CharacterControllerError::InvalidParameter {
                name: "mass",
                value: mass,
            });
        }
        let turn = ensure_non_negative_param("turn_speed", self.turn_speed)?;
        if turn > 100.0 {
            return Err(CharacterControllerError::InvalidParameter {
                name: "turn_speed",
                value: turn,
            });
        }
        // jump speed must be representable and not NaN/Inf.
        let jump_speed = Self::jump_speed_from(self.gravity, self.jump_height);
        if !jump_speed.is_finite() || jump_speed > MAX_JUMP_SPEED {
            return Err(CharacterControllerError::InvalidParameter {
                name: "jump_height/gravity",
                value: jump_speed,
            });
        }
        // slope cos must be sane and finite
        let cos = slope.to_radians().cos();
        if !cos.is_finite() {
            return Err(CharacterControllerError::InvalidParameter {
                name: "max_slope_degrees",
                value: slope,
            });
        }
        // Explicit finiteness guards for all stored scalars (defensive, in case
        // validation is ever bypassed or fields are set programmatically).
        if !self.radius.is_finite()
            || !self.half_height.is_finite()
            || !self.walk_speed.is_finite()
            || !self.run_speed.is_finite()
            || !self.sprint_speed.is_finite()
            || !self.jump_height.is_finite()
            || !self.gravity.is_finite()
            || !self.ground_acceleration.is_finite()
            || !self.ground_deceleration.is_finite()
            || !self.air_acceleration.is_finite()
            || !self.air_deceleration.is_finite()
            || !self.air_control.is_finite()
            || !self.max_step_height.is_finite()
            || !self.max_ledge_height.is_finite()
            || !self.max_slope_degrees.is_finite()
            || !self.coyote_time.is_finite()
            || !self.jump_buffer_time.is_finite()
            || !self.max_horizontal_speed.is_finite()
            || !self.max_vertical_speed.is_finite()
            || !self.skin_width.is_finite()
            || !self.mass.is_finite()
            || !self.turn_speed.is_finite()
        {
            return Err(CharacterControllerError::InvalidParameter {
                name: "config scalar",
                value: 0.0, // value field is required; use name above for diagnosis
            });
        }
        // total_height and jump_h finiteness (computed from fields)
        let total_height = self.radius * 2.0 + self.half_height * 2.0;
        if !total_height.is_finite() || total_height <= 0.0 || total_height > MAX_CHARACTER_SIZE {
            return Err(CharacterControllerError::InvalidParameter {
                name: "total_height",
                value: total_height,
            });
        }
        let jump_h = self.jump_height;
        if !jump_h.is_finite() || jump_h <= 0.0 || jump_h > MAX_CHARACTER_SIZE {
            return Err(CharacterControllerError::InvalidParameter {
                name: "jump_height",
                value: jump_h,
            });
        }
        Ok(())
    }

    fn jump_speed_from(gravity: f32, jump_height: f32) -> f32 {
        (2.0 * gravity * jump_height).sqrt()
    }

    /// Initial vertical speed for a jump (m/s).
    pub fn jump_speed(&self) -> f32 {
        Self::jump_speed_from(self.gravity, self.jump_height)
    }

    /// Total capsule height (m).
    pub fn total_height(&self) -> f32 {
        self.radius * 2.0 + self.half_height * 2.0
    }

    /// Cosine of maximum walkable slope angle.
    pub fn min_ground_normal_y(&self) -> f32 {
        self.max_slope_degrees.to_radians().cos()
    }
}
/// Desired speed selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeedMode {
    /// Slow walk.
    Walk,
    /// Default run.
    Run,
    /// Sprint.
    Sprint,
}

/// Input for one simulation step.
///
/// Contract:
/// - `move_axis` is world-space desired direction; Y is ignored for horizontal locomotion.
///   Magnitude is clamped to 1.0.
/// - `desired_facing` is optional world-space horizontal direction used for facing state.
/// - `jump_pressed` is an edge trigger (consume jump this step / buffer it).
/// - `jump_held` can be used by gameplay later; controller currently uses `jump_pressed`/buffer.
/// - `crouch` is reserved (no collider shrink in this base implementation).
#[allow(clippy::struct_excessive_bools)] // Input flags are independent gameplay booleans.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CharacterInput {
    /// World-space desired movement direction; Y is ignored.
    pub move_axis: [f32; 3],
    /// Optional desired facing direction.
    pub desired_facing: Option<[f32; 3]>,
    /// Jump edge trigger for this step.
    pub jump_pressed: bool,
    /// Whether jump is held.
    pub jump_held: bool,
    /// Sprint modifier.
    pub sprint: bool,
    /// Walk modifier.
    pub walk: bool,
    /// Crouch modifier (reserved).
    pub crouch: bool,
}

impl Default for CharacterInput {
    fn default() -> Self {
        Self {
            move_axis: [0.0, 0.0, 0.0],
            desired_facing: None,
            jump_pressed: false,
            jump_held: false,
            sprint: false,
            walk: false,
            crouch: false,
        }
    }
}

impl CharacterInput {
    /// Validate finite movement and facing vectors.
    pub fn validate(&self) -> Result<(), CharacterControllerError> {
        ensure_finite_vec3("move_axis", self.move_axis)?;
        if let Some(facing) = self.desired_facing {
            ensure_finite_vec3("desired_facing", facing)?;
        }
        Ok(())
    }

    fn speed_mode(&self) -> SpeedMode {
        if self.sprint {
            SpeedMode::Sprint
        } else if self.walk {
            SpeedMode::Walk
        } else {
            SpeedMode::Run
        }
    }

    fn horizontal_move_dir(&self) -> [f32; 3] {
        let mut v = [self.move_axis[0], 0.0, self.move_axis[2]];
        let len = vec_len(v);
        if !len.is_finite() || len <= COLLISION_EPSILON {
            return [0.0, 0.0, 0.0];
        }
        if len > 1.0 {
            v = vec_scale(v, 1.0 / len);
        }
        v
    }
}

/// Contact/surface info for the current ground.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroundInfo {
    /// Whether the character is grounded.
    pub grounded: bool,
    /// Ground contact normal.
    pub normal: [f32; 3],
    /// Identifier of the ground collider.
    pub collider_id: Option<ColliderId>,
    /// Distance to the ground surface in metres.
    pub distance: f32,
}

impl Default for GroundInfo {
    fn default() -> Self {
        Self {
            grounded: false,
            normal: [0.0, 1.0, 0.0],
            collider_id: None,
            distance: f32::INFINITY,
        }
    }
}

/// Events produced by one update step.
#[allow(clippy::struct_excessive_bools)] // Event flags are independent simulation outcomes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CharacterStepEvents {
    /// A jump started this step.
    pub jumped: bool,
    /// Character landed this step.
    pub landed: bool,
    /// Character left the ground this step.
    pub left_ground: bool,
    /// Automatic step-up occurred.
    pub stepped_up: bool,
    /// Horizontal motion hit a wall.
    pub hit_wall: bool,
    /// Vertical motion hit a ceiling.
    pub hit_ceiling: bool,
}

/// Snapshot of controller state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CharacterState {
    /// Feet position in metres.
    pub position_feet: [f32; 3],
    /// World-space velocity in metres per second.
    pub velocity: [f32; 3],
    /// World-space facing direction.
    pub facing: [f32; 3],
    /// Active character mode.
    pub mode: CharacterMode,
    /// Current ground contact info.
    pub ground: GroundInfo,
    /// Remaining coyote time in seconds.
    pub coyote_timer: f32,
    /// Remaining jump buffer time in seconds.
    pub jump_buffer_timer: f32,
    /// Vertical speed in metres per second.
    pub vertical_speed: f32,
}

impl Default for CharacterState {
    fn default() -> Self {
        Self {
            position_feet: [0.0, 0.0, 0.0],
            velocity: [0.0, 0.0, 0.0],
            facing: [0.0, 0.0, 1.0],
            mode: CharacterMode::Walking,
            ground: GroundInfo::default(),
            coyote_timer: 0.0,
            jump_buffer_timer: 0.0,
            vertical_speed: 0.0,
        }
    }
}

/// Relative motion from a moving platform/attachment.
/// Apply platform delta before character simulation, or pass its velocity for carry.
/// All values are world-space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlatformMotion {
    /// Linear velocity of the platform at the character contact point (m/s).
    pub linear_velocity: [f32; 3],
    /// Optional world-space delta to apply directly (m). Use for deterministic attach/carry.
    pub delta_translation: [f32; 3],
}

impl Default for PlatformMotion {
    fn default() -> Self {
        Self {
            linear_velocity: [0.0, 0.0, 0.0],
            delta_translation: [0.0, 0.0, 0.0],
        }
    }
}

impl PlatformMotion {
    /// Validate finite platform motion vectors.
    pub fn validate(&self) -> Result<(), CharacterControllerError> {
        ensure_finite_vec3("platform.linear_velocity", self.linear_velocity)?;
        ensure_finite_vec3("platform.delta_translation", self.delta_translation)?;
        Ok(())
    }
}

/// Result of a ledge climb probe.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LedgeClimbProbe {
    /// Whether a ledge climb is possible.
    pub can_climb: bool,
    /// Height of the detected ledge in metres.
    pub ledge_height: f32,
    /// Target feet position after climbing.
    pub target_position_feet: [f32; 3],
    /// Wall collider used by the climb.
    pub wall_collider: Option<ColliderId>,
    /// Ledge collider used by the climb.
    pub ledge_collider: Option<ColliderId>,
}

/// Kinematic character controller.
///
/// Invariants:
/// - State is finite after any successful update.
/// - `update` does not allocate and does not mutate state on error.
/// - Uses [`CollisionWorld`] queries/shapes; only physics-colliding layers should be passed by filter.
#[derive(Clone, Debug, PartialEq)]
pub struct CharacterController {
    config: CharacterConfig,
    state: CharacterState,
}
impl CharacterController {
    /// Creates a controller with validated config and initial feet position.
    pub fn new(
        config: CharacterConfig,
        position_feet: [f32; 3],
    ) -> Result<Self, CharacterControllerError> {
        config.validate()?;
        let position_feet = ensure_finite_vec3("position_feet", position_feet)?;
        let state = CharacterState {
            position_feet,
            ..CharacterState::default()
        };
        Ok(Self { config, state })
    }

    /// Return the active controller configuration.
    pub fn config(&self) -> &CharacterConfig {
        &self.config
    }

    /// Return the current controller state.
    pub fn state(&self) -> &CharacterState {
        &self.state
    }

    /// Return the active character preset.
    pub fn preset(&self) -> CharacterPreset {
        self.config.preset
    }

    /// Replaces config after validation. Does not mutate state.
    pub fn set_config(&mut self, config: CharacterConfig) -> Result<(), CharacterControllerError> {
        config.validate()?;
        self.config = config;
        Ok(())
    }

    /// Replaces full state after validation. Does not mutate on error.
    pub fn set_state(&mut self, state: CharacterState) -> Result<(), CharacterControllerError> {
        validate_state(&state, &self.config)?;
        self.state = state;
        Ok(())
    }

    /// Teleports feet position after validation. Velocity/ground state is preserved.
    pub fn set_position_feet(
        &mut self,
        position_feet: [f32; 3],
    ) -> Result<(), CharacterControllerError> {
        let position_feet = ensure_finite_vec3("position_feet", position_feet)?;
        let mut next = self.state;
        next.position_feet = position_feet;
        validate_state(&next, &self.config)?;
        self.state = next;
        Ok(())
    }

    /// Sets velocity after validation.
    pub fn set_velocity(&mut self, velocity: [f32; 3]) -> Result<(), CharacterControllerError> {
        let velocity = ensure_finite_vec3("velocity", velocity)?;
        if vec_len(velocity) > MAX_SPEED + MAX_SPEED {
            return Err(CharacterControllerError::InvalidParameter {
                name: "velocity",
                value: vec_len(velocity),
            });
        }
        let mut next = self.state;
        next.velocity = velocity;
        next.vertical_speed = velocity[1];
        validate_state(&next, &self.config)?;
        self.state = next;
        Ok(())
    }

    /// Whether the character is currently grounded.
    pub fn is_grounded(&self) -> bool {
        self.state.ground.grounded
    }

    /// Return the current character mode.
    pub fn mode(&self) -> CharacterMode {
        self.state.mode
    }

    /// Change mode and clear ground/coyote state when entering climbing.
    pub fn set_mode(&mut self, mode: CharacterMode) {
        self.state.mode = mode;
        if matches!(mode, CharacterMode::Climbing) {
            self.state.ground.grounded = false;
            self.state.coyote_timer = 0.0;
        }
    }

    /// Capsule shape at a given feet position.
    pub fn capsule_at_feet(
        &self,
        position_feet: [f32; 3],
    ) -> Result<Capsule, CharacterControllerError> {
        let position_feet = ensure_finite_vec3("position_feet", position_feet)?;
        let center = [
            position_feet[0],
            position_feet[1] + self.config.radius + self.config.half_height,
            position_feet[2],
        ];
        Capsule::vertical(center, self.config.half_height, self.config.radius)
            .map_err(CharacterControllerError::from)
    }

    /// Current capsule shape.
    pub fn capsule(&self) -> Result<Capsule, CharacterControllerError> {
        self.capsule_at_feet(self.state.position_feet)
    }

    /// Applies a platform/attachment motion delta to the current state.
    ///
    /// This does not run collision resolution; call before `update` when carrying the character on a
    /// moving platform. Invalid input leaves state unchanged.
    pub fn apply_platform_motion(
        &mut self,
        motion: PlatformMotion,
    ) -> Result<(), CharacterControllerError> {
        motion.validate()?;
        let mut next = self.state;
        next.position_feet = vec_add(next.position_feet, motion.delta_translation);
        // Carry velocity contribution is exposed through motion.linear_velocity for caller policy.
        validate_state(&next, &self.config)?;
        self.state = next;
        Ok(())
    }

    /// Updates character with fixed dt and world collision.
    pub fn update(
        &mut self,
        dt: f32,
        input: CharacterInput,
        world: &CollisionWorld,
        filter: CollisionFilter,
    ) -> Result<CharacterStepEvents, CharacterControllerError> {
        self.update_with_platform(dt, input, world, filter, PlatformMotion::default())
    }

    /// Updates character with fixed dt, world collision and moving-platform carry.
    ///
    /// `platform_motion.delta_translation` is applied first as a deterministic carry.
    /// `platform_motion.linear_velocity` is added as external velocity reference for ground carry
    /// (horizontal component) when grounded.
    #[allow(clippy::too_many_lines)] // Single-step deterministic simulation keeps state transitions local.
    pub fn update_with_platform(
        &mut self,
        dt: f32,
        input: CharacterInput,
        world: &CollisionWorld,
        filter: CollisionFilter,
        platform_motion: PlatformMotion,
    ) -> Result<CharacterStepEvents, CharacterControllerError> {
        validate_dt(dt)?;
        input.validate()?;
        platform_motion.validate()?;
        self.config.validate()?;

        let mut next = self.state;
        let mut events = CharacterStepEvents::default();

        // Apply deterministic platform carry first.
        next.position_feet = vec_add(next.position_feet, platform_motion.delta_translation);
        if !is_finite_vec3(next.position_feet) {
            return Err(CharacterControllerError::NumericOverflow("platform carry"));
        }

        // Facing.
        if let Some(facing) = input.desired_facing {
            let f = [facing[0], 0.0, facing[2]];
            let n = vec_norm_or_zero(f);
            if vec_len_sq(n) > 0.0 {
                next.facing = n;
            }
        } else {
            let m = input.horizontal_move_dir();
            if vec_len_sq(m) > 0.0 {
                next.facing = m;
            }
        }

        if matches!(next.mode, CharacterMode::Climbing) {
            // Climbing mode: no auto gravity/jump. Move by velocity/input directly.
            let dir = input.horizontal_move_dir();
            let speed = self.target_speed(input.speed_mode());
            let mut desired = vec_scale(dir, speed);
            // In climbing mode allow vertical input axis as climb velocity.
            desired[1] = clamp_f32(input.move_axis[1], -1.0, 1.0) * speed;
            next.velocity = desired;
            next.vertical_speed = desired[1];
            let delta = vec_scale(next.velocity, dt);
            next.position_feet = resolve_translation(
                next.position_feet,
                delta,
                &self.config,
                world,
                filter,
                false,
                &mut events,
            )?;
            next.ground = probe_ground(next.position_feet, &self.config, world, filter)?;
            validate_state(&next, &self.config)?;
            self.state = next;
            return Ok(events);
        }

        // Jump buffer.
        if input.jump_pressed {
            next.jump_buffer_timer = self.config.jump_buffer_time;
        } else {
            next.jump_buffer_timer = (next.jump_buffer_timer - dt).max(0.0);
        }

        // Ground check before movement integration.
        let ground_before = probe_ground(next.position_feet, &self.config, world, filter)?;
        next.ground = ground_before;
        if ground_before.grounded {
            next.coyote_timer = self.config.coyote_time;
            if next.vertical_speed < 0.0 {
                next.vertical_speed = 0.0;
            }
        } else {
            next.coyote_timer = (next.coyote_timer - dt).max(0.0);
        }

        // Horizontal velocity.
        let move_dir = input.horizontal_move_dir();
        let target_speed = self.target_speed(input.speed_mode());
        let mut desired_h = vec_scale(move_dir, target_speed);
        // Add platform carry to desired frame of reference for stable standing.
        if ground_before.grounded {
            desired_h[0] += platform_motion.linear_velocity[0];
            desired_h[2] += platform_motion.linear_velocity[2];
        }
        let desired_h = [
            clamp_f32(
                desired_h[0],
                -self.config.max_horizontal_speed,
                self.config.max_horizontal_speed,
            ),
            0.0,
            clamp_f32(
                desired_h[2],
                -self.config.max_horizontal_speed,
                self.config.max_horizontal_speed,
            ),
        ];
        let (accel, decel) = if ground_before.grounded {
            (
                self.config.ground_acceleration,
                self.config.ground_deceleration,
            )
        } else {
            (
                self.config.air_acceleration * self.config.air_control,
                self.config.air_deceleration,
            )
        };
        let mut horiz = [next.velocity[0], 0.0, next.velocity[2]];
        if vec_len_sq(move_dir) > COLLISION_EPSILON {
            horiz = approach_vec3(horiz, desired_h, accel * dt);
        } else {
            // Decelerate to platform velocity (or zero).
            let target_stop = if ground_before.grounded {
                [
                    clamp_f32(
                        platform_motion.linear_velocity[0],
                        -self.config.max_horizontal_speed,
                        self.config.max_horizontal_speed,
                    ),
                    0.0,
                    clamp_f32(
                        platform_motion.linear_velocity[2],
                        -self.config.max_horizontal_speed,
                        self.config.max_horizontal_speed,
                    ),
                ]
            } else {
                [0.0, 0.0, 0.0]
            };
            horiz = approach_vec3(horiz, target_stop, decel * dt);
        }
        horiz[0] = clamp_f32(
            horiz[0],
            -self.config.max_horizontal_speed,
            self.config.max_horizontal_speed,
        );
        horiz[2] = clamp_f32(
            horiz[2],
            -self.config.max_horizontal_speed,
            self.config.max_horizontal_speed,
        );
        next.velocity[0] = horiz[0];
        next.velocity[2] = horiz[2];

        // Jump.
        let can_jump = next.ground.grounded || next.coyote_timer > 0.0;
        if next.jump_buffer_timer > 0.0 && can_jump {
            next.vertical_speed = self.config.jump_speed();
            next.velocity[1] = next.vertical_speed;
            next.ground.grounded = false;
            next.ground.collider_id = None;
            next.ground.distance = f32::INFINITY;
            next.coyote_timer = 0.0;
            next.jump_buffer_timer = 0.0;
            events.jumped = true;
        }

        // Gravity.
        if !next.ground.grounded || events.jumped {
            next.vertical_speed -= self.config.gravity * dt;
        } else {
            // Keep a small downward stick to remain grounded on shallow slopes/steps.
            next.vertical_speed = next.vertical_speed.min(0.0);
        }
        next.vertical_speed = clamp_f32(
            next.vertical_speed,
            -self.config.max_vertical_speed,
            self.config.max_vertical_speed,
        );
        next.velocity[1] = next.vertical_speed;

        // Substepped movement.
        let total_delta = vec_scale(next.velocity, dt);
        let planar =
            ((total_delta[0] * total_delta[0] + total_delta[2] * total_delta[2]).sqrt()).abs();
        let vertical = total_delta[1].abs();
        let max_disp = planar.max(vertical);
        let mut substeps =
            ((max_disp / (self.config.radius * 0.5).max(0.05)).ceil() as usize).max(1);
        if substeps > MAX_SUBSTEPS {
            substeps = MAX_SUBSTEPS;
        }
        let step_delta = vec_scale(total_delta, 1.0 / substeps as f32);
        let was_grounded = ground_before.grounded;
        for _ in 0..substeps {
            let mut sd = step_delta;
            // Don't inject downward stick if moving upward from jump.
            if next.ground.grounded && !events.jumped && sd[1] > -0.0001 {
                sd[1] = -0.002_f32.min(self.config.max_step_height * 0.25);
            }
            next.position_feet = resolve_translation(
                next.position_feet,
                sd,
                &self.config,
                world,
                filter,
                next.ground.grounded || was_grounded,
                &mut events,
            )?;
            // Update grounded after substep to allow stepping off edges naturally.
            let g = probe_ground(next.position_feet, &self.config, world, filter)?;
            if g.grounded && next.vertical_speed <= 0.0 {
                next.ground = g;
                next.vertical_speed = 0.0;
                next.velocity[1] = 0.0;
            } else {
                next.ground = g;
            }
        }

        // Final ground probe / landing event.
        let ground_after = probe_ground(next.position_feet, &self.config, world, filter)?;
        if ground_after.grounded && next.vertical_speed <= COLLISION_EPSILON {
            if !was_grounded {
                events.landed = true;
            }
            next.ground = ground_after;
            next.vertical_speed = 0.0;
            next.velocity[1] = 0.0;
            next.coyote_timer = self.config.coyote_time;
        } else {
            if was_grounded && !ground_after.grounded {
                events.left_ground = true;
            }
            next.ground = ground_after;
        }

        // Keep horizontal velocity consistent with blocked movement? We keep velocity (arcade-style)
        // but zero components that were obviously blocked by walls/ceiling would be nicer; handle in resolve.
        // Ensure finite.
        validate_state(&next, &self.config)?;
        self.state = next;
        Ok(events)
    }

    fn target_speed(&self, mode: SpeedMode) -> f32 {
        match mode {
            SpeedMode::Walk => self.config.walk_speed,
            SpeedMode::Run => self.config.run_speed,
            SpeedMode::Sprint => self.config.sprint_speed,
        }
    }
}

fn validate_dt(dt: f32) -> Result<(), CharacterControllerError> {
    if !dt.is_finite() || !(MIN_DT_SECONDS..=MAX_DT_SECONDS).contains(&dt) {
        return Err(CharacterControllerError::InvalidDt { dt });
    }
    Ok(())
}

fn validate_state(
    state: &CharacterState,
    config: &CharacterConfig,
) -> Result<(), CharacterControllerError> {
    ensure_finite_vec3("position_feet", state.position_feet)?;
    ensure_finite_vec3("velocity", state.velocity)?;
    ensure_finite_vec3("facing", state.facing)?;
    ensure_finite_vec3("ground.normal", state.ground.normal)?;
    if !state.ground.distance.is_finite() && state.ground.distance != f32::INFINITY {
        return Err(CharacterControllerError::InvalidParameter {
            name: "ground.distance",
            value: state.ground.distance,
        });
    }
    if state.ground.distance.is_nan() || state.ground.distance < 0.0 {
        return Err(CharacterControllerError::InvalidParameter {
            name: "ground.distance",
            value: state.ground.distance,
        });
    }
    ensure_non_negative_param("coyote_timer", state.coyote_timer)?;
    ensure_non_negative_param("jump_buffer_timer", state.jump_buffer_timer)?;
    ensure_finite_param("vertical_speed", state.vertical_speed)?;
    let max_h = config.max_horizontal_speed + MAX_SPEED;
    if state.velocity[0].abs() > max_h
        || state.velocity[2].abs() > max_h
        || state.velocity[1].abs() > config.max_vertical_speed + MAX_SPEED
    {
        return Err(CharacterControllerError::InvalidParameter {
            name: "velocity",
            value: vec_len(state.velocity),
        });
    }
    let facing_len = vec_len(state.facing);
    if !(0.99..=1.01).contains(&facing_len) && facing_len > COLLISION_EPSILON {
        // allow non-normalized but finite; normalize lazily would mutate, so reject extremes.
        if !facing_len.is_finite() {
            return Err(CharacterControllerError::InvalidParameter {
                name: "facing",
                value: facing_len,
            });
        }
    }
    Ok(())
}

fn approach_vec3(current: [f32; 3], target: [f32; 3], delta: f32) -> [f32; 3] {
    let diff = vec_sub(target, current);
    let dist = vec_len(diff);
    if !dist.is_finite() || dist <= COLLISION_EPSILON || delta <= 0.0 {
        return if dist <= delta { target } else { current };
    }
    if dist <= delta {
        target
    } else {
        vec_add(current, vec_scale(diff, delta / dist))
    }
}

#[derive(Clone, Copy, Debug)]
struct CastHit {
    toi: f32,
    normal: [f32; 3],
    collider_id: ColliderId,
}

fn shape_cast_world(
    shape: &Shape,
    direction: [f32; 3],
    max_distance: f32,
    world: &CollisionWorld,
    filter: CollisionFilter,
    ignore_inside: bool,
) -> Result<Option<CastHit>, CharacterControllerError> {
    let dir_len = vec_len(direction);
    if !dir_len.is_finite()
        || dir_len <= COLLISION_EPSILON
        || !max_distance.is_finite()
        || max_distance <= 0.0
    {
        return Ok(None);
    }
    let dir = vec_scale(direction, 1.0 / dir_len);
    let mut best: Option<CastHit> = None;
    // Manual broadphase + narrowphase to avoid allocations in world.sweep().
    let start_aabb = shape.bounding_aabb();
    let end_shape = translate_shape_local(shape, vec_scale(dir, max_distance));
    let end_aabb = end_shape.bounding_aabb();
    let query_aabb = crate::collision3d::Aabb {
        min: [
            start_aabb.min[0].min(end_aabb.min[0]),
            start_aabb.min[1].min(end_aabb.min[1]),
            start_aabb.min[2].min(end_aabb.min[2]),
        ],
        max: [
            start_aabb.max[0].max(end_aabb.max[0]),
            start_aabb.max[1].max(end_aabb.max[1]),
            start_aabb.max[2].max(end_aabb.max[2]),
        ],
    };
    for collider in world.iter() {
        if !collider.enabled || !filter.should_collide(collider.filter) {
            continue;
        }
        let caabb = collider.shape.bounding_aabb();
        if !(query_aabb.min[0] <= caabb.max[0]
            && query_aabb.max[0] >= caabb.min[0]
            && query_aabb.min[1] <= caabb.max[1]
            && query_aabb.max[1] >= caabb.min[1]
            && query_aabb.min[2] <= caabb.max[2]
            && query_aabb.max[2] >= caabb.min[2])
        {
            continue;
        }
        let hit = sweep_shape(shape, dir, max_distance, &collider.shape).map_err(|err| {
            CharacterControllerError::InvalidWorldShape {
                collider_id: collider.id.0,
                source: err,
            }
        })?;
        if let Some(mut hit) = hit {
            if ignore_inside && hit.toi <= COLLISION_EPSILON {
                // If initially overlapping, try to ignore this collider for this cast.
                continue;
            }
            // Ensure normal points against movement direction (away from obstacle).
            if vec_dot(hit.normal, dir) > 0.0 {
                hit.normal = vec_scale(hit.normal, -1.0);
            }
            let nlen = vec_len(hit.normal);
            if nlen > COLLISION_EPSILON {
                hit.normal = vec_scale(hit.normal, 1.0 / nlen);
            } else {
                hit.normal = vec_scale(dir, -1.0);
            }
            let cand = CastHit {
                toi: clamp_f32(hit.toi, 0.0, 1.0),
                normal: hit.normal,
                collider_id: collider.id,
            };
            let better = match best {
                None => true,
                Some(cur) => {
                    cand.toi < cur.toi - 1.0e-6
                        || ((cand.toi - cur.toi).abs() <= 1.0e-6
                            && cand.collider_id.0 < cur.collider_id.0)
                }
            };
            if better {
                best = Some(cand);
            }
        }
    }
    Ok(best)
}

fn translate_shape_local(shape: &Shape, delta: [f32; 3]) -> Shape {
    match *shape {
        Shape::Sphere(s) => Shape::Sphere(crate::collision3d::Sphere {
            center: vec_add(s.center, delta),
            radius: s.radius,
        }),
        Shape::Capsule(c) => Shape::Capsule(Capsule {
            a: vec_add(c.a, delta),
            b: vec_add(c.b, delta),
            radius: c.radius,
        }),
        Shape::Aabb(b) => Shape::Aabb(crate::collision3d::Aabb {
            min: vec_add(b.min, delta),
            max: vec_add(b.max, delta),
        }),
        Shape::Obb(o) => Shape::Obb(crate::collision3d::Obb {
            center: vec_add(o.center, delta),
            half_extents: o.half_extents,
            axes: o.axes,
        }),
    }
}

fn overlaps_world(
    shape: &Shape,
    world: &CollisionWorld,
    filter: CollisionFilter,
) -> Result<Option<ColliderId>, CharacterControllerError> {
    let query_aabb = shape.bounding_aabb();
    let mut best: Option<ColliderId> = None;
    for collider in world.iter() {
        if !collider.enabled || !filter.should_collide(collider.filter) {
            continue;
        }
        let caabb = collider.shape.bounding_aabb();
        if !(query_aabb.min[0] <= caabb.max[0]
            && query_aabb.max[0] >= caabb.min[0]
            && query_aabb.min[1] <= caabb.max[1]
            && query_aabb.max[1] >= caabb.min[1]
            && query_aabb.min[2] <= caabb.max[2]
            && query_aabb.max[2] >= caabb.min[2])
        {
            continue;
        }
        let ov = overlap_shapes(shape, &collider.shape).map_err(|err| {
            CharacterControllerError::InvalidWorldShape {
                collider_id: collider.id.0,
                source: err,
            }
        })?;
        if ov && best.map_or(true, |id| collider.id.0 < id.0) {
            best = Some(collider.id);
        }
    }
    Ok(best)
}

fn is_walkable_normal(normal: [f32; 3], min_ground_normal_y: f32) -> bool {
    normal[1] >= min_ground_normal_y - GROUND_NORMAL_EPSILON
}

fn probe_ground(
    position_feet: [f32; 3],
    config: &CharacterConfig,
    world: &CollisionWorld,
    filter: CollisionFilter,
) -> Result<GroundInfo, CharacterControllerError> {
    let capsule = capsule_for(config, position_feet)?;
    // Probe slightly down to detect ground contact.
    let probe_dist = (config.skin_width + 0.06).max(0.06);
    let hit = shape_cast_world(
        &Shape::Capsule(capsule),
        [0.0, -1.0, 0.0],
        probe_dist,
        world,
        filter,
        false,
    )?;
    if let Some(hit) = hit {
        if is_walkable_normal(hit.normal, config.min_ground_normal_y()) {
            return Ok(GroundInfo {
                grounded: true,
                normal: hit.normal,
                collider_id: Some(hit.collider_id),
                distance: hit.toi * probe_dist,
            });
        }
        // On steep slope, not grounded but report contact.
        return Ok(GroundInfo {
            grounded: false,
            normal: hit.normal,
            collider_id: Some(hit.collider_id),
            distance: hit.toi * probe_dist,
        });
    }
    // Also consider already-overlapping floor as grounded fallback.
    let overlap = overlaps_world(&Shape::Capsule(capsule), world, filter)?;
    if let Some(id) = overlap {
        // Can't know normal reliably; keep not grounded but record collider.
        return Ok(GroundInfo {
            grounded: false,
            normal: [0.0, 1.0, 0.0],
            collider_id: Some(id),
            distance: 0.0,
        });
    }
    Ok(GroundInfo::default())
}

fn capsule_for(
    config: &CharacterConfig,
    position_feet: [f32; 3],
) -> Result<Capsule, CharacterControllerError> {
    let position_feet = ensure_finite_vec3("position_feet", position_feet)?;
    let center = [
        position_feet[0],
        position_feet[1] + config.radius + config.half_height,
        position_feet[2],
    ];
    Capsule::vertical(center, config.half_height, config.radius)
        .map_err(CharacterControllerError::from)
}

fn resolve_translation(
    mut position_feet: [f32; 3],
    delta: [f32; 3],
    config: &CharacterConfig,
    world: &CollisionWorld,
    filter: CollisionFilter,
    allow_step: bool,
    events: &mut CharacterStepEvents,
) -> Result<[f32; 3], CharacterControllerError> {
    let mut remaining = delta;
    if !is_finite_vec3(remaining) {
        return Err(CharacterControllerError::NumericOverflow(
            "translation delta",
        ));
    }

    // Horizontal first (XZ), then vertical (Y).
    let horizontal = [remaining[0], 0.0, remaining[2]];
    let vertical = [0.0, remaining[1], 0.0];

    position_feet = resolve_horizontal(
        position_feet,
        horizontal,
        config,
        world,
        filter,
        allow_step,
        events,
    )?;
    position_feet = resolve_vertical(position_feet, vertical, config, world, filter, events)?;

    // Small depenetration pass: if ended up overlapping, try to push up slightly.
    position_feet = depenetrate_up(position_feet, config, world, filter, events)?;
    let _ = &mut remaining;
    Ok(position_feet)
}

fn resolve_vertical(
    mut position_feet: [f32; 3],
    delta: [f32; 3],
    config: &CharacterConfig,
    world: &CollisionWorld,
    filter: CollisionFilter,
    events: &mut CharacterStepEvents,
) -> Result<[f32; 3], CharacterControllerError> {
    let dist = delta[1];
    if dist.abs() <= COLLISION_EPSILON {
        return Ok(position_feet);
    }
    let dir = if dist > 0.0 {
        [0.0, 1.0, 0.0]
    } else {
        [0.0, -1.0, 0.0]
    };
    let max_dist = dist.abs();
    let capsule = capsule_for(config, position_feet)?;
    let hit = shape_cast_world(
        &Shape::Capsule(capsule),
        dir,
        max_dist + config.skin_width,
        world,
        filter,
        false,
    )?;
    if let Some(hit) = hit {
        let travel = (hit.toi * (max_dist + config.skin_width) - config.skin_width).max(0.0);
        position_feet[1] += dir[1] * travel;
        if dist > 0.0 {
            events.hit_ceiling = true;
        }
        // On downward hit, grounding is handled by probe; don't embed.
        return Ok(position_feet);
    }
    position_feet[1] += dist;
    Ok(position_feet)
}
fn resolve_horizontal(
    mut position_feet: [f32; 3],
    delta: [f32; 3],
    config: &CharacterConfig,
    world: &CollisionWorld,
    filter: CollisionFilter,
    allow_step: bool,
    events: &mut CharacterStepEvents,
) -> Result<[f32; 3], CharacterControllerError> {
    let mut remaining = [delta[0], 0.0, delta[2]];
    let total_len = vec_len(remaining);
    if total_len <= COLLISION_EPSILON {
        return Ok(position_feet);
    }
    if !is_finite_vec3(remaining) {
        return Err(CharacterControllerError::NumericOverflow(
            "horizontal delta",
        ));
    }

    // Up to 3 slide iterations for corners.
    for _ in 0..3 {
        let len = vec_len(remaining);
        if len <= COLLISION_EPSILON {
            break;
        }
        let dir = vec_scale(remaining, 1.0 / len);
        let capsule = capsule_for(config, position_feet)?;
        let cast_dist = len + config.skin_width;
        let hit = shape_cast_world(
            &Shape::Capsule(capsule),
            dir,
            cast_dist,
            world,
            filter,
            false,
        )?;
        if let Some(hit) = hit {
            let travel = (hit.toi * cast_dist - config.skin_width).max(0.0);
            if travel > COLLISION_EPSILON {
                position_feet = vec_add(position_feet, vec_scale(dir, travel));
                remaining = vec_sub(remaining, vec_scale(dir, travel));
            }

            let normal = hit.normal;
            let walkable = is_walkable_normal(normal, config.min_ground_normal_y());
            if walkable {
                // On walkable slope, project movement along slope plane.
                // (handled by slide below too)
            } else {
                events.hit_wall = true;
                // Try step-up if enabled and we are blocked by wall-ish surface.
                if allow_step && config.max_step_height > COLLISION_EPSILON {
                    if let Some(stepped) =
                        try_step_up(position_feet, remaining, config, world, filter)?
                    {
                        position_feet = stepped;
                        events.stepped_up = true;
                        return Ok(position_feet);
                    }
                }
            }

            // Slide remaining along surface.
            let n = normal;
            let dot = vec_dot(remaining, n);
            remaining = vec_sub(remaining, vec_scale(n, dot));
            // Prevent pushing into surface.
            let into = vec_dot(remaining, n);
            if into < 0.0 {
                remaining = vec_sub(remaining, vec_scale(n, into));
            }
            // If slope is too steep, also remove uphill component.
            if !walkable && remaining[1] > 0.0 {
                remaining[1] = 0.0;
            }
            // Stop if remaining is tiny or pointing back.
            if vec_len(remaining) <= COLLISION_EPSILON {
                break;
            }
        } else {
            position_feet = vec_add(position_feet, remaining);
            break;
        }
    }

    // Safety: if ended overlapping, try small depenetration in XZ by backing off.
    let cap = capsule_for(config, position_feet)?;
    if overlaps_world(&Shape::Capsule(cap), world, filter)?.is_some() {
        // back off a tiny bit
        let back = vec_norm_or_zero([delta[0], 0.0, delta[2]]);
        if vec_len_sq(back) > 0.0 {
            position_feet = vec_sub(position_feet, vec_scale(back, config.skin_width));
        }
    }

    Ok(position_feet)
}

fn try_step_up(
    position_feet: [f32; 3],
    remaining_horizontal: [f32; 3],
    config: &CharacterConfig,
    world: &CollisionWorld,
    filter: CollisionFilter,
) -> Result<Option<[f32; 3]>, CharacterControllerError> {
    let step_h = config.max_step_height;
    if step_h <= COLLISION_EPSILON {
        return Ok(None);
    }
    let rem_len = vec_len([remaining_horizontal[0], 0.0, remaining_horizontal[2]]);
    if rem_len <= COLLISION_EPSILON {
        return Ok(None);
    }

    // 1) lift up
    let up_capsule = capsule_for(config, position_feet)?;
    let up_hit = shape_cast_world(
        &Shape::Capsule(up_capsule),
        [0.0, 1.0, 0.0],
        step_h + config.skin_width,
        world,
        filter,
        false,
    )?;
    let up_travel = match up_hit {
        Some(hit) => (hit.toi * (step_h + config.skin_width) - config.skin_width).max(0.0),
        None => step_h,
    };
    if up_travel < 0.02 {
        return Ok(None);
    }
    let raised = [
        position_feet[0],
        position_feet[1] + up_travel,
        position_feet[2],
    ];

    // 2) move horizontally at raised height
    let raised_capsule = capsule_for(config, raised)?;
    let dir = vec_scale(
        [remaining_horizontal[0], 0.0, remaining_horizontal[2]],
        1.0 / rem_len,
    );
    let forward_dist = rem_len + config.skin_width + 0.02;
    let forward_hit = shape_cast_world(
        &Shape::Capsule(raised_capsule),
        dir,
        forward_dist,
        world,
        filter,
        false,
    )?;
    let forward_travel = match forward_hit {
        Some(hit) => (hit.toi * forward_dist - config.skin_width).max(0.0),
        None => rem_len + 0.02,
    };
    if forward_travel <= config.skin_width + 0.001 {
        return Ok(None);
    }
    let moved = vec_add(raised, vec_scale(dir, forward_travel.min(rem_len + 0.02)));

    // 3) snap down
    let moved_capsule = capsule_for(config, moved)?;
    let down_hit = shape_cast_world(
        &Shape::Capsule(moved_capsule),
        [0.0, -1.0, 0.0],
        up_travel + config.skin_width + 0.02,
        world,
        filter,
        false,
    )?;
    let Some(down_hit) = down_hit else {
        return Ok(None);
    };
    if !is_walkable_normal(down_hit.normal, config.min_ground_normal_y()) {
        return Ok(None);
    }
    let down_travel =
        (down_hit.toi * (up_travel + config.skin_width + 0.02) - config.skin_width).max(0.0);
    let landed = [moved[0], moved[1] - down_travel, moved[2]];
    let step_actual = landed[1] - position_feet[1];
    if step_actual < 0.01 || step_actual > step_h + 0.02 {
        return Ok(None);
    }
    // Ensure the resulting position is not overlapping.
    let landed_capsule = capsule_for(config, landed)?;
    if overlaps_world(&Shape::Capsule(landed_capsule), world, filter)?.is_some() {
        return Ok(None);
    }
    // Ensure we actually made progress.
    let progressed = vec_len([
        landed[0] - position_feet[0],
        0.0,
        landed[2] - position_feet[2],
    ]);
    if progressed <= 0.001 {
        return Ok(None);
    }
    Ok(Some(landed))
}
fn depenetrate_up(
    mut position_feet: [f32; 3],
    config: &CharacterConfig,
    world: &CollisionWorld,
    filter: CollisionFilter,
    _events: &mut CharacterStepEvents,
) -> Result<[f32; 3], CharacterControllerError> {
    // Bounded small fixup: try a few upward nudges.
    for _ in 0..4 {
        let capsule = capsule_for(config, position_feet)?;
        let shape = Shape::Capsule(capsule);
        let Some(_collider_id) = overlaps_world(&shape, world, filter)? else {
            return Ok(position_feet);
        };
        // Prefer upward push for character controllers.
        let mut pushed = false;
        for nudge in [config.skin_width, 0.01, 0.05, 0.1] {
            let candidate = [position_feet[0], position_feet[1] + nudge, position_feet[2]];
            let cand_shape = Shape::Capsule(capsule_for(config, candidate)?);
            if overlaps_world(&cand_shape, world, filter)?.is_none() {
                position_feet = candidate;
                pushed = true;
                break;
            }
        }
        if !pushed {
            // Try horizontal push away using closest points against first overlap.
            let capsule = capsule_for(config, position_feet)?;
            let shape = Shape::Capsule(capsule);
            let mut resolved = false;
            for collider in world.iter() {
                if !collider.enabled || !filter.should_collide(collider.filter) {
                    continue;
                }
                let ov = overlap_shapes(&shape, &collider.shape).map_err(|err| {
                    CharacterControllerError::InvalidWorldShape {
                        collider_id: collider.id.0,
                        source: err,
                    }
                })?;
                if !ov {
                    continue;
                }
                let cp = closest_points_shapes(&shape, &collider.shape).map_err(|err| {
                    CharacterControllerError::InvalidWorldShape {
                        collider_id: collider.id.0,
                        source: err,
                    }
                })?;
                // normal points from A(character) to B(world) in our closest_points_shapes convention? Wait.
                // closest_points_shapes returns normal from A toward B.
                // We want to move character away from world => opposite of normal (from B to A) = -normal.
                let mut push = vec_scale(cp.normal, -1.0);
                if vec_len_sq(push) <= COLLISION_EPSILON {
                    push = [0.0, 1.0, 0.0];
                }
                let push = vec_norm_or_zero(push);
                let candidate = vec_add(position_feet, vec_scale(push, config.skin_width + 0.01));
                let cand_shape = Shape::Capsule(capsule_for(config, candidate)?);
                if overlaps_world(&cand_shape, world, filter)?.is_none() {
                    position_feet = candidate;
                    resolved = true;
                    break;
                }
            }
            if !resolved {
                // Last resort: small upward.
                position_feet[1] += 0.01;
            }
        }
    }
    // Final validation: if still overlapping, keep position but report no panic (controller remains finite).
    // Caller can inspect via overlap query.
    Ok(position_feet)
}

impl CharacterController {
    /// Simple ledge-climb probe/snap (GDD: Kitten can grab ledges up to `max_ledge_height`).
    ///
    /// Contract:
    /// - Does not mutate controller state.
    /// - Returns a deterministic probe result.
    /// - `forward` is horizontal world direction toward the ledge.
    /// - If successful, `target_position_feet` is a snapped position on top of the ledge.
    #[allow(clippy::too_many_lines)] // Probe is linear and deterministic; splitting would obscure ordering.
    pub fn try_ledge_climb(
        &self,
        forward: [f32; 3],
        world: &CollisionWorld,
        filter: CollisionFilter,
    ) -> Result<LedgeClimbProbe, CharacterControllerError> {
        let forward = ensure_finite_vec3("forward", forward)?;
        let mut dir = [forward[0], 0.0, forward[2]];
        let dlen = vec_len(dir);
        if dlen <= COLLISION_EPSILON {
            return Err(CharacterControllerError::InvalidDirection {
                axis: "forward",
                value: forward,
            });
        }
        dir = vec_scale(dir, 1.0 / dlen);

        let pos = self.state.position_feet;
        let max_ledge = self.config.max_ledge_height;
        let radius = self.config.radius;
        let probe_dist = (radius + 0.9).max(self.config.max_step_height + radius + 0.2);

        // 1) find wall in front around chest/upper body height
        let chest_y = pos[1] + self.config.radius + self.config.half_height;
        let chest = [pos[0], chest_y, pos[2]];
        let chest_capsule = Capsule::vertical(
            chest,
            (self.config.half_height * 0.5).max(0.02),
            (radius * 0.85).max(0.05),
        )
        .map_err(CharacterControllerError::from)?;
        let wall_hit = shape_cast_world(
            &Shape::Capsule(chest_capsule),
            dir,
            probe_dist,
            world,
            filter,
            false,
        )?;
        let Some(wall_hit) = wall_hit else {
            return Ok(LedgeClimbProbe {
                can_climb: false,
                ledge_height: 0.0,
                target_position_feet: pos,
                wall_collider: None,
                ledge_collider: None,
            });
        };
        if is_walkable_normal(wall_hit.normal, self.config.min_ground_normal_y()) {
            // It's a slope/floor, not a ledge wall.
            return Ok(LedgeClimbProbe {
                can_climb: false,
                ledge_height: 0.0,
                target_position_feet: pos,
                wall_collider: Some(wall_hit.collider_id),
                ledge_collider: None,
            });
        }

        // 2) probe downward from above max ledge height in front of wall
        let wall_dist = wall_hit.toi * probe_dist;
        let front_xz = vec_add(
            [pos[0], 0.0, pos[2]],
            vec_scale(dir, wall_dist + radius + 0.05),
        );
        let top_probe_start = [front_xz[0], pos[1] + max_ledge + radius + 0.05, front_xz[2]];
        let probe_capsule = Capsule::vertical(top_probe_start, 0.01, radius * 0.9)
            .map_err(CharacterControllerError::from)?;
        let down_hit = shape_cast_world(
            &Shape::Capsule(probe_capsule),
            [0.0, -1.0, 0.0],
            max_ledge + radius + 0.2,
            world,
            filter,
            false,
        )?;
        let Some(down_hit) = down_hit else {
            return Ok(LedgeClimbProbe {
                can_climb: false,
                ledge_height: 0.0,
                target_position_feet: pos,
                wall_collider: Some(wall_hit.collider_id),
                ledge_collider: None,
            });
        };
        if !is_walkable_normal(down_hit.normal, self.config.min_ground_normal_y()) {
            return Ok(LedgeClimbProbe {
                can_climb: false,
                ledge_height: 0.0,
                target_position_feet: pos,
                wall_collider: Some(wall_hit.collider_id),
                ledge_collider: Some(down_hit.collider_id),
            });
        }
        let ledge_top_y =
            top_probe_start[1] - down_hit.toi * (max_ledge + radius + 0.2) - 0.01 - radius * 0.9;
        let ledge_height = ledge_top_y - pos[1];
        if ledge_height < 0.05 || ledge_height > max_ledge + COLLISION_EPSILON {
            return Ok(LedgeClimbProbe {
                can_climb: false,
                ledge_height,
                target_position_feet: pos,
                wall_collider: Some(wall_hit.collider_id),
                ledge_collider: Some(down_hit.collider_id),
            });
        }

        // 3) ensure target capsule fits
        let target = [
            front_xz[0],
            ledge_top_y + self.config.skin_width,
            front_xz[2],
        ];
        let target_capsule = self.capsule_at_feet(target)?;
        if overlaps_world(&Shape::Capsule(target_capsule), world, filter)?.is_some() {
            return Ok(LedgeClimbProbe {
                can_climb: false,
                ledge_height,
                target_position_feet: pos,
                wall_collider: Some(wall_hit.collider_id),
                ledge_collider: Some(down_hit.collider_id),
            });
        }

        Ok(LedgeClimbProbe {
            can_climb: true,
            ledge_height,
            target_position_feet: target,
            wall_collider: Some(wall_hit.collider_id),
            ledge_collider: Some(down_hit.collider_id),
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::collision3d::{Aabb, Collider, ColliderKind, CollisionWorld};

    fn v3(x: f32, y: f32, z: f32) -> [f32; 3] {
        [x, y, z]
    }

    fn approx(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    fn world_with_floor() -> CollisionWorld {
        let mut world = CollisionWorld::new();
        world
            .insert(Collider {
                id: ColliderId(1),
                shape: Shape::Aabb(Aabb::new(v3(-50.0, -1.0, -50.0), v3(50.0, 0.0, 50.0)).unwrap()),
                filter: CollisionFilter::physics_world(),
                kind: ColliderKind::Static,
                enabled: true,
            })
            .unwrap();
        world
    }

    #[test]
    fn presets_are_valid_and_match_gdd_ranges() {
        let knight = CharacterConfig::knight();
        let kitten = CharacterConfig::kitten();
        knight.validate().unwrap();
        kitten.validate().unwrap();
        assert!(knight.total_height() >= 1.95 && knight.total_height() <= 2.0);
        assert!(knight.radius >= 0.32 && knight.radius <= 0.40);
        assert!(kitten.total_height() >= 0.28 && kitten.total_height() <= 0.32);
        assert!(kitten.radius >= 0.09 && kitten.radius <= 0.11);
        assert!(approx(knight.walk_speed, 2.0, 1e-6));
        assert!(approx(knight.run_speed, 4.5, 1e-6));
        assert!(approx(knight.sprint_speed, 6.5, 1e-6));
        assert!(approx(knight.jump_height, 0.6, 1e-6));
        assert!(approx(knight.max_ledge_height, 1.4, 1e-6));
        assert!(approx(kitten.walk_speed, 1.8, 1e-6));
        assert!(approx(kitten.run_speed, 5.0, 1e-6));
        assert!(approx(kitten.sprint_speed, 8.0, 1e-6));
        assert!(approx(kitten.jump_height, 1.2, 1e-6));
        assert!(approx(kitten.max_ledge_height, 1.8, 1e-6));
    }

    #[test]
    fn invalid_config_is_rejected() {
        let mut bad = CharacterConfig::knight();
        bad.radius = 0.0;
        assert!(bad.validate().is_err());
        bad = CharacterConfig::knight();
        bad.walk_speed = f32::NAN;
        assert!(bad.validate().is_err());
        bad = CharacterConfig::knight();
        bad.sprint_speed = 1.0; // breaks ordering
        assert!(bad.validate().is_err());
        bad = CharacterConfig::knight();
        bad.max_slope_degrees = 120.0;
        assert!(bad.validate().is_err());
        bad = CharacterConfig::knight();
        bad.gravity = -9.8;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn walk_run_sprint_and_braking() {
        let mut c = CharacterController::new(CharacterConfig::knight(), v3(0.0, 0.0, 0.0)).unwrap();
        let world = world_with_floor();
        let filter = CollisionFilter::physics_world();
        // settle on floor
        for _ in 0..10 {
            c.update(1.0 / 60.0, CharacterInput::default(), &world, filter)
                .unwrap();
        }
        // run
        let input_run = CharacterInput {
            move_axis: v3(1.0, 0.0, 0.0),
            ..Default::default()
        };
        for _ in 0..60 {
            c.update(1.0 / 60.0, input_run, &world, filter).unwrap();
        }
        let speed_run = c.state().velocity[0];
        assert!(speed_run > 4.0 && speed_run <= 4.6, "run speed={speed_run}");

        // sprint
        let input_sprint = CharacterInput {
            move_axis: v3(1.0, 0.0, 0.0),
            sprint: true,
            ..Default::default()
        };
        for _ in 0..60 {
            c.update(1.0 / 60.0, input_sprint, &world, filter).unwrap();
        }
        let speed_sprint = c.state().velocity[0];
        assert!(
            speed_sprint > 6.0 && speed_sprint <= 6.6,
            "sprint speed={speed_sprint}"
        );

        // walk
        let input_walk = CharacterInput {
            move_axis: v3(1.0, 0.0, 0.0),
            walk: true,
            ..Default::default()
        };
        for _ in 0..120 {
            c.update(1.0 / 60.0, input_walk, &world, filter).unwrap();
        }
        let speed_walk = c.state().velocity[0];
        assert!(
            speed_walk > 1.8 && speed_walk <= 2.2,
            "walk speed={speed_walk}"
        );

        // brake
        for _ in 0..120 {
            c.update(1.0 / 60.0, CharacterInput::default(), &world, filter)
                .unwrap();
        }
        assert!(
            c.state().velocity[0].abs() < 0.1,
            "brake vel={}",
            c.state().velocity[0]
        );
    }

    #[test]
    fn jump_lands_and_gravity_works() {
        let mut c = CharacterController::new(CharacterConfig::knight(), v3(0.0, 0.0, 0.0)).unwrap();
        let world = world_with_floor();
        let filter = CollisionFilter::physics_world();
        for _ in 0..10 {
            c.update(1.0 / 60.0, CharacterInput::default(), &world, filter)
                .unwrap();
        }
        assert!(c.is_grounded());
        let events = c
            .update(
                1.0 / 60.0,
                CharacterInput {
                    jump_pressed: true,
                    ..Default::default()
                },
                &world,
                filter,
            )
            .unwrap();
        assert!(events.jumped);
        let mut max_y = c.state().position_feet[1];
        let mut landed = false;
        for _ in 0..240 {
            let ev = c
                .update(1.0 / 60.0, CharacterInput::default(), &world, filter)
                .unwrap();
            max_y = max_y.max(c.state().position_feet[1]);
            if ev.landed {
                landed = true;
                break;
            }
        }
        assert!(max_y > 0.4 && max_y < 0.9, "max_y={max_y}");
        assert!(landed, "should land");
        assert!(c.is_grounded());
        assert!(
            c.state().position_feet[1].abs() < 0.05,
            "y={}",
            c.state().position_feet[1]
        );
    }

    #[test]
    fn wall_blocks_and_slides() {
        let mut world = world_with_floor();
        world
            .insert(Collider {
                id: ColliderId(2),
                shape: Shape::Aabb(Aabb::new(v3(2.0, -1.0, -1.0), v3(2.5, 3.0, 1.0)).unwrap()),
                filter: CollisionFilter::physics_world(),
                kind: ColliderKind::Static,
                enabled: true,
            })
            .unwrap();
        let mut c = CharacterController::new(CharacterConfig::knight(), v3(0.0, 0.0, 0.0)).unwrap();
        let filter = CollisionFilter::physics_world();
        for _ in 0..10 {
            c.update(1.0 / 60.0, CharacterInput::default(), &world, filter)
                .unwrap();
        }
        let mut hit_wall = false;
        for _ in 0..180 {
            let ev = c
                .update(
                    1.0 / 60.0,
                    CharacterInput {
                        move_axis: v3(1.0, 0.0, 0.0),
                        sprint: true,
                        ..Default::default()
                    },
                    &world,
                    filter,
                )
                .unwrap();
            hit_wall |= ev.hit_wall;
        }
        assert!(hit_wall);
        assert!(
            c.state().position_feet[0] < 1.8,
            "x={}",
            c.state().position_feet[0]
        );
        // Slide along diagonal wall movement: move toward wall+Z, should still advance in Z.
        let mut c2 =
            CharacterController::new(CharacterConfig::knight(), v3(0.0, 0.0, -2.0)).unwrap();
        for _ in 0..10 {
            c2.update(1.0 / 60.0, CharacterInput::default(), &world, filter)
                .unwrap();
        }
        for _ in 0..180 {
            c2.update(
                1.0 / 60.0,
                CharacterInput {
                    move_axis: v3(1.0, 0.0, 1.0),
                    sprint: true,
                    ..Default::default()
                },
                &world,
                filter,
            )
            .unwrap();
        }
        assert!(
            c2.state().position_feet[2] > -1.0,
            "should slide in Z, z={}",
            c2.state().position_feet[2]
        );
    }

    #[test]
    fn step_up_and_slope() {
        let mut world = world_with_floor();
        // step
        world
            .insert(Collider {
                id: ColliderId(2),
                shape: Shape::Aabb(Aabb::new(v3(1.0, 0.0, -1.0), v3(50.0, 0.30, 1.0)).unwrap()),
                filter: CollisionFilter::physics_world(),
                kind: ColliderKind::Static,
                enabled: true,
            })
            .unwrap();
        let mut c = CharacterController::new(CharacterConfig::knight(), v3(0.0, 0.0, 0.0)).unwrap();
        let filter = CollisionFilter::physics_world();
        for _ in 0..10 {
            c.update(1.0 / 60.0, CharacterInput::default(), &world, filter)
                .unwrap();
        }
        let mut stepped = false;
        for _ in 0..180 {
            let ev = c
                .update(
                    1.0 / 60.0,
                    CharacterInput {
                        move_axis: v3(1.0, 0.0, 0.0),
                        ..Default::default()
                    },
                    &world,
                    filter,
                )
                .unwrap();
            stepped |= ev.stepped_up;
        }
        assert!(
            c.state().position_feet[0] > 1.2,
            "x={}",
            c.state().position_feet[0]
        );
        assert!(
            c.state().position_feet[1] >= 0.25,
            "y={}",
            c.state().position_feet[1]
        );
        assert!(stepped || c.state().position_feet[1] > 0.2);

        // Slope: gentle OBB ramp should be walkable (no fall-through/block).
        let mut world2 = world_with_floor();
        let rot = crate::ga::Motor::rotation(v3(0.0, 0.0, 1.0), 0.20).unwrap(); // gentle uphill +X
        let ramp = crate::collision3d::Obb::from_motor(v3(4.0, 0.0, 0.0), v3(4.0, 0.15, 2.0), &rot)
            .unwrap();
        world2
            .insert(Collider {
                id: ColliderId(3),
                shape: Shape::Obb(ramp),
                filter: CollisionFilter::physics_world(),
                kind: ColliderKind::Static,
                enabled: true,
            })
            .unwrap();
        let mut c2 =
            CharacterController::new(CharacterConfig::knight(), v3(1.0, 0.5, 0.0)).unwrap();
        for _ in 0..40 {
            c2.update(1.0 / 60.0, CharacterInput::default(), &world2, filter)
                .unwrap();
        }
        let _y0 = c2.state().position_feet[1];
        for _ in 0..180 {
            c2.update(
                1.0 / 60.0,
                CharacterInput {
                    move_axis: v3(1.0, 0.0, 0.0),
                    ..Default::default()
                },
                &world2,
                filter,
            )
            .unwrap();
        }
        assert!(
            c2.state().position_feet[1] >= -0.1,
            "fell through slope/floor: {}",
            c2.state().position_feet[1]
        );
        assert!(
            c2.state().position_feet[0] > 2.0,
            "blocked on slope: x={}",
            c2.state().position_feet[0]
        );
    }

    #[test]
    fn ceiling_blocks_jump() {
        let mut world = world_with_floor();
        // low ceiling above knight
        world
            .insert(Collider {
                id: ColliderId(2),
                shape: Shape::Aabb(Aabb::new(v3(-2.0, 2.2, -2.0), v3(2.0, 2.5, 2.0)).unwrap()),
                filter: CollisionFilter::physics_world(),
                kind: ColliderKind::Static,
                enabled: true,
            })
            .unwrap();
        let mut c = CharacterController::new(CharacterConfig::knight(), v3(0.0, 0.0, 0.0)).unwrap();
        let filter = CollisionFilter::physics_world();
        for _ in 0..10 {
            c.update(1.0 / 60.0, CharacterInput::default(), &world, filter)
                .unwrap();
        }
        let mut hit_ceiling = false;
        c.update(
            1.0 / 60.0,
            CharacterInput {
                jump_pressed: true,
                ..Default::default()
            },
            &world,
            filter,
        )
        .unwrap();
        for _ in 0..120 {
            let ev = c
                .update(1.0 / 60.0, CharacterInput::default(), &world, filter)
                .unwrap();
            hit_ceiling |= ev.hit_ceiling;
            assert!(
                c.state().position_feet[1] < 1.0,
                "should not pass ceiling, y={}",
                c.state().position_feet[1]
            );
        }
        assert!(hit_ceiling);
    }

    #[test]
    fn narrow_passage_kitten_yes_knight_no() {
        let mut world = world_with_floor();
        // narrow passage: two walls with 0.25m gap
        world
            .insert(Collider {
                id: ColliderId(2),
                shape: Shape::Aabb(Aabb::new(v3(1.0, 0.0, -2.0), v3(1.5, 2.0, -0.13)).unwrap()),
                filter: CollisionFilter::physics_world(),
                kind: ColliderKind::Static,
                enabled: true,
            })
            .unwrap();
        world
            .insert(Collider {
                id: ColliderId(3),
                shape: Shape::Aabb(Aabb::new(v3(1.0, 0.0, 0.13), v3(1.5, 2.0, 2.0)).unwrap()),
                filter: CollisionFilter::physics_world(),
                kind: ColliderKind::Static,
                enabled: true,
            })
            .unwrap();
        let filter = CollisionFilter::physics_world();

        let mut kitten =
            CharacterController::new(CharacterConfig::kitten(), v3(0.0, 0.0, 0.0)).unwrap();
        for _ in 0..10 {
            kitten
                .update(1.0 / 60.0, CharacterInput::default(), &world, filter)
                .unwrap();
        }
        for _ in 0..240 {
            kitten
                .update(
                    1.0 / 60.0,
                    CharacterInput {
                        move_axis: v3(1.0, 0.0, 0.0),
                        sprint: true,
                        ..Default::default()
                    },
                    &world,
                    filter,
                )
                .unwrap();
        }
        assert!(
            kitten.state().position_feet[0] > 1.6,
            "kitten should pass, x={}",
            kitten.state().position_feet[0]
        );

        let mut knight =
            CharacterController::new(CharacterConfig::knight(), v3(0.0, 0.0, 0.0)).unwrap();
        for _ in 0..10 {
            knight
                .update(1.0 / 60.0, CharacterInput::default(), &world, filter)
                .unwrap();
        }
        for _ in 0..240 {
            knight
                .update(
                    1.0 / 60.0,
                    CharacterInput {
                        move_axis: v3(1.0, 0.0, 0.0),
                        sprint: true,
                        ..Default::default()
                    },
                    &world,
                    filter,
                )
                .unwrap();
        }
        assert!(
            knight.state().position_feet[0] < 1.2,
            "knight should be blocked, x={}",
            knight.state().position_feet[0]
        );
    }
    #[test]
    fn invalid_inputs_do_not_mutate_state() {
        let mut c = CharacterController::new(CharacterConfig::knight(), v3(1.0, 2.0, 3.0)).unwrap();
        let world = world_with_floor();
        let filter = CollisionFilter::physics_world();
        let before = *c.state();

        let bad_inputs = [
            (f32::NAN, CharacterInput::default()),
            (-1.0, CharacterInput::default()),
            (0.0, CharacterInput::default()),
            (1.0, CharacterInput::default()), // dt too large
        ];
        for (dt, input) in bad_inputs {
            let err = c.update(dt, input, &world, filter).unwrap_err();
            assert!(matches!(err, CharacterControllerError::InvalidDt { .. }));
            assert_eq!(*c.state(), before);
        }

        let bad_move = CharacterInput {
            move_axis: v3(f32::NAN, 0.0, 0.0),
            ..Default::default()
        };
        let err = c.update(1.0 / 60.0, bad_move, &world, filter).unwrap_err();
        assert!(matches!(
            err,
            CharacterControllerError::InvalidDirection { .. }
        ));
        assert_eq!(*c.state(), before);

        let bad_motion = PlatformMotion {
            linear_velocity: v3(f32::INFINITY, 0.0, 0.0),
            ..Default::default()
        };
        let err = c
            .update_with_platform(
                1.0 / 60.0,
                CharacterInput::default(),
                &world,
                filter,
                bad_motion,
            )
            .unwrap_err();
        assert!(matches!(
            err,
            CharacterControllerError::InvalidDirection { .. }
        ));
        assert_eq!(*c.state(), before);

        let err = c.set_position_feet(v3(f32::NAN, 0.0, 0.0)).unwrap_err();
        assert!(matches!(
            err,
            CharacterControllerError::InvalidDirection { .. }
                | CharacterControllerError::InvalidParameter { .. }
        ));
        assert_eq!(*c.state(), before);
    }

    #[test]
    fn invalid_config_and_constructor_rejected() {
        let mut bad = CharacterConfig::knight();
        bad.radius = f32::NAN;
        assert!(CharacterController::new(bad, v3(0.0, 0.0, 0.0)).is_err());
        let mut bad2 = CharacterConfig::kitten();
        bad2.max_horizontal_speed = 9999.0;
        assert!(bad2.validate().is_err());
        let mut bad3 = CharacterConfig::knight();
        bad3.half_height = -1.0;
        assert!(bad3.validate().is_err());
    }

    #[test]
    fn moving_platform_carry_and_repeatability() {
        let world = world_with_floor();
        let filter = CollisionFilter::physics_world();
        let mut c = CharacterController::new(CharacterConfig::knight(), v3(0.0, 0.0, 0.0)).unwrap();
        for _ in 0..10 {
            c.update(1.0 / 60.0, CharacterInput::default(), &world, filter)
                .unwrap();
        }
        let motion = PlatformMotion {
            linear_velocity: v3(1.0, 0.0, 0.0),
            delta_translation: v3(0.1, 0.0, 0.0),
        };
        c.update_with_platform(
            1.0 / 60.0,
            CharacterInput::default(),
            &world,
            filter,
            motion,
        )
        .unwrap();
        assert!(
            c.state().position_feet[0] > 0.05,
            "carried x={}",
            c.state().position_feet[0]
        );

        // Repeatability: two identical runs produce identical state.
        let run = |start_x: f32| -> CharacterState {
            let mut ctrl =
                CharacterController::new(CharacterConfig::knight(), v3(start_x, 0.0, 0.0)).unwrap();
            let mut w = world_with_floor();
            w.insert(Collider {
                id: ColliderId(9),
                shape: Shape::Aabb(Aabb::new(v3(2.0, 0.0, -1.0), v3(2.4, 0.3, 1.0)).unwrap()),
                filter: CollisionFilter::physics_world(),
                kind: ColliderKind::Static,
                enabled: true,
            })
            .unwrap();
            for _ in 0..5 {
                ctrl.update(1.0 / 60.0, CharacterInput::default(), &w, filter)
                    .unwrap();
            }
            for i in 0..120 {
                let input = CharacterInput {
                    move_axis: v3(1.0, 0.0, 0.0),
                    jump_pressed: i == 20,
                    sprint: i > 40,
                    ..Default::default()
                };
                ctrl.update(1.0 / 60.0, input, &w, filter).unwrap();
            }
            *ctrl.state()
        };
        let a = run(0.0);
        let b = run(0.0);
        assert_eq!(a.position_feet, b.position_feet);
        assert_eq!(a.velocity, b.velocity);
        assert_eq!(a.ground.grounded, b.ground.grounded);
    }

    #[test]
    fn deterministic_across_substeps_and_dt_variants() {
        // Same total motion simulated with smaller dt should stay stable (not identical necessarily, but no tunneling/explosion).
        let world = {
            let mut w = world_with_floor();
            w.insert(Collider {
                id: ColliderId(2),
                shape: Shape::Aabb(Aabb::new(v3(3.0, -1.0, -2.0), v3(3.5, 3.0, 2.0)).unwrap()),
                filter: CollisionFilter::physics_world(),
                kind: ColliderKind::Static,
                enabled: true,
            })
            .unwrap();
            w
        };
        let filter = CollisionFilter::physics_world();
        let simulate = |dt: f32| -> CharacterState {
            let mut c =
                CharacterController::new(CharacterConfig::knight(), v3(0.0, 0.0, 0.0)).unwrap();
            let steps = (2.0 / dt).round() as usize;
            for _ in 0..5 {
                c.update(dt, CharacterInput::default(), &world, filter)
                    .unwrap();
            }
            for _ in 0..steps {
                c.update(
                    dt,
                    CharacterInput {
                        move_axis: v3(1.0, 0.0, 0.0),
                        sprint: true,
                        ..Default::default()
                    },
                    &world,
                    filter,
                )
                .unwrap();
            }
            *c.state()
        };
        let a = simulate(1.0 / 60.0);
        let b = simulate(1.0 / 30.0);
        // Both should be blocked by the wall, no tunneling.
        assert!(a.position_feet[0] < 2.8, "60fps x={}", a.position_feet[0]);
        assert!(b.position_feet[0] < 2.9, "30fps x={}", b.position_feet[0]);
        assert!(a.position_feet[1].abs() < 0.2);
        assert!(b.position_feet[1].abs() < 0.5);
    }

    // Benchmark-smoke test (hash/fold, no Instant)
    #[test]
    fn character_controller_benchmark_smoke_hash_fold() {
        let world = world_with_floor();
        let filter = CollisionFilter::physics_world();
        let mut hash_accumulator: u32 = 0;

        for preset_kind in [CharacterPreset::Knight, CharacterPreset::Kitten] {
            let config = match preset_kind {
                CharacterPreset::Knight | CharacterPreset::Custom => CharacterConfig::knight(),
                CharacterPreset::Kitten => CharacterConfig::kitten(),
            };
            let mut controller = CharacterController::new(config, v3(0.0, 0.0, 0.0)).unwrap();

            for step in 0..100 {
                let input = CharacterInput {
                    move_axis: v3((step as f32 * 0.1).sin(), 0.0, (step as f32 * 0.1).cos()),
                    jump_pressed: step % 25 == 0,
                    sprint: step % 2 == 0,
                    ..Default::default()
                };
                let dt = 1.0 / 60.0;
                let _ = controller.update(dt, input, &world, filter);

                let pos = controller.state().position_feet;
                let vel = controller.state().velocity;
                let bits_pos = pos[0].to_bits() ^ pos[1].to_bits() ^ pos[2].to_bits();
                let bits_vel = vel[0].to_bits() ^ vel[1].to_bits() ^ vel[2].to_bits();
                hash_accumulator = hash_accumulator.wrapping_add(bits_pos ^ bits_vel);
            }
        }
        assert_ne!(hash_accumulator, 0);
    }

    #[test]
    fn boundary_and_edge_inputs_validation() {
        // NaN/Inf inputs
        let mut c = CharacterController::new(CharacterConfig::knight(), v3(0.0, 0.0, 0.0)).unwrap();
        let world = world_with_floor();
        let filter = CollisionFilter::physics_world();

        let nan_input = CharacterInput {
            move_axis: v3(f32::NAN, 0.0, 0.0),
            ..Default::default()
        };
        assert!(c.update(1.0 / 60.0, nan_input, &world, filter).is_err());

        let inf_input = CharacterInput {
            move_axis: v3(0.0, 0.0, f32::INFINITY),
            desired_facing: Some(v3(f32::NEG_INFINITY, 0.0, 0.0)),
            ..Default::default()
        };
        assert!(c.update(1.0 / 60.0, inf_input, &world, filter).is_err());

        // Invalid dt extremes
        assert!(c
            .update(0.0, CharacterInput::default(), &world, filter)
            .is_err());
        assert!(c
            .update(-0.1, CharacterInput::default(), &world, filter)
            .is_err());
        assert!(c
            .update(1.5, CharacterInput::default(), &world, filter)
            .is_err());
        assert!(c
            .update(f32::NAN, CharacterInput::default(), &world, filter)
            .is_err());

        // Invalid platform motion
        let bad_pm = PlatformMotion {
            linear_velocity: v3(f32::NAN, 0.0, 0.0),
            ..Default::default()
        };
        assert!(c
            .update_with_platform(
                1.0 / 60.0,
                CharacterInput::default(),
                &world,
                filter,
                bad_pm
            )
            .is_err());
    }

    #[test]
    fn ledge_climb_probe_finds_walkable_ledge() {
        let mut world = world_with_floor();
        // ledge/wall: top at y=1.0
        world
            .insert(Collider {
                id: ColliderId(2),
                shape: Shape::Aabb(Aabb::new(v3(0.8, 0.0, -1.0), v3(2.0, 1.0, 1.0)).unwrap()),
                filter: CollisionFilter::physics_world(),
                kind: ColliderKind::Static,
                enabled: true,
            })
            .unwrap();
        let filter = CollisionFilter::physics_world();
        let mut kitten =
            CharacterController::new(CharacterConfig::kitten(), v3(0.0, 0.0, 0.0)).unwrap();
        for _ in 0..10 {
            kitten
                .update(1.0 / 60.0, CharacterInput::default(), &world, filter)
                .unwrap();
        }
        let probe = kitten
            .try_ledge_climb(v3(1.0, 0.0, 0.0), &world, filter)
            .unwrap();
        assert!(
            probe.can_climb,
            "kitten should be able to climb ledge: {probe:?}"
        );
        assert!(
            probe.ledge_height > 0.8 && probe.ledge_height < 1.2,
            "ledge_height={}",
            probe.ledge_height
        );

        // Knight also can climb 1.0m ledge (max_ledge_height 1.4)
        let mut knight =
            CharacterController::new(CharacterConfig::knight(), v3(0.0, 0.0, 0.0)).unwrap();
        for _ in 0..10 {
            knight
                .update(1.0 / 60.0, CharacterInput::default(), &world, filter)
                .unwrap();
        }
        let probe_k = knight
            .try_ledge_climb(v3(1.0, 0.0, 0.0), &world, filter)
            .unwrap();
        assert!(probe_k.can_climb);

        // Too high for knight (2.0m) but within kitten max? kitten max is 1.8 so 2.0 too high
        let mut world2 = world_with_floor();
        world2
            .insert(Collider {
                id: ColliderId(2),
                shape: Shape::Aabb(Aabb::new(v3(0.8, 0.0, -1.0), v3(2.0, 2.0, 1.0)).unwrap()),
                filter: CollisionFilter::physics_world(),
                kind: ColliderKind::Static,
                enabled: true,
            })
            .unwrap();
        let probe_high = knight
            .try_ledge_climb(v3(1.0, 0.0, 0.0), &world2, filter)
            .unwrap();
        assert!(!probe_high.can_climb, "2m ledge too high for knight");
    }
}
