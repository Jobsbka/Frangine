//! Deterministic HUD animation, spring physics, and data bindings.
//!
//! The module is a pure headless state model layered on [`crate::ui_hud`]. It
//! never reads a wall clock, spawns threads, allocates inside `update` beyond
//! bounded staging buffers, or depends on platform code. Frontends feed a
//! validated frame delta into [`HudAnimator::update`] and read the resulting
//! [`HudMotion`] per [`HudNodeId`].
//!
//! # Time and delta policy
//! - All durations are finite `f32` seconds `>= 0`. A zero-duration tween or
//!   sequence segment is an immediate transition applied synchronously at call
//!   time (or when reached by a sequence). Negative, `NaN`, or infinite
//!   durations fail with [`HudAnimError::InvalidDuration`].
//! - [`HudAnimator::update`] accepts a finite `dt` in `0.0..=0.5` seconds.
//!   Other values fail with [`HudAnimError::InvalidDeltaTime`] before any
//!   state mutation. `dt == 0.0` succeeds as a no-op. While paused, `update`
//!   still validates `dt` but does not advance any track.
//! - Tracks are stored in a `BTreeMap` keyed by `(HudNodeId, HudProperty)`, so
//!   updates always run in stable deterministic order.
//! - [`HudAnimator::update`] stages every track transition before committing,
//!   so a numeric failure leaves all tracks and motions untouched.
//!
//! # Property normalization
//! `Opacity` is clamped to `0.0..=1.0`; `Scale` is clamped to `0.01..=100.0`;
//! offsets must be finite with no range clamp. Non-finite inputs are rejected
//! with [`HudAnimError::NonFinite`]. [`HudMotion::set`] applies this
//! normalization, while [`HudMotion`] public fields can be constructed
//! directly and are validated by [`HudMotion::validate`] and
//! [`apply_motion`].
//!
//! # Tweens, sequences, and springs
//! - [`HudAnimator::tween`] starts from the node's current motion value, uses
//!   [`Easing::apply`] from [`crate::ga_animation`], and replaces any active
//!   track for the same node/property. A completed tween keeps its target as
//!   the node's current motion value and is removed from the active set.
//! - [`HudAnimator::sequence`] accepts 1..=[`MAX_SEQUENCE_STEPS`] segments
//!   `(target, duration, easing)`. Segments run in order; zero-duration
//!   segments apply immediately when reached.
//! - [`HudAnimator::spring`] uses semi-implicit Euler with a fixed internal
//!   substep of `1 / 120` seconds in `f64`. The fractional remainder is
//!   accumulated across `update` calls so equal total time produces the same
//!   substep count and deterministic state regardless of how `dt` is chunked.
//!   Stiffness and damping must be finite in `(0, 1000]`. A spring completes
//!   when `|value - target| < 0.001` and `|velocity| < 0.001`, snapping the
//!   value to the exact target. The number of substeps per update is bounded
//!   by [`MAX_SPRING_SUBSTEPS_PER_UPDATE`]; exceeding it fails with
//!   [`HudAnimError::InvalidDeltaTime`] before mutation.
//! - [`HudAnimator::clear_property`] removes the active track for a property
//!   and resets that property to its default (`opacity = 1`, offsets `= 0`,
//!   `scale = 1`). [`HudAnimator::reset_node`] removes all tracks and stored
//!   motion for a node. [`HudAnimator::clear`] removes all tracks and motions
//!   and resumes from pause.
//!
//! # Bounded state
//! At most [`MAX_ANIMATED_NODES`] distinct nodes retain motion values and at
//! most [`MAX_ACTIVE_TRACKS`] tracks can be active. [`HudData`] limits key
//! count ([`MAX_DATA_KEYS`]), key length ([`MAX_DATA_KEY_BYTES`]), and text
//! length ([`MAX_DATA_TEXT_BYTES`]). [`HudBinder`] holds at most
//! [`MAX_BINDINGS`] bindings, one per `(node, kind)`: rebinding the same
//! node/kind replaces the key idempotently.
//!
//! # Binding policy
//! - Missing data keys are no-ops for value application, but every bound
//!   node is still checked for liveness (unknown/stale nodes fail with
//!   [`HudAnimError::UnknownNode`]).
//! - `Text` bindings accept [`HudValue::Text`] verbatim and [`HudValue::Number`]
//!   formatted with Rust's `Display` (`format!("{value}")`, so integral
//!   values have no trailing `.0`); `Bool` is a type mismatch.
//! - `Visible` bindings require [`HudValue::Bool`]; any other value is a
//!   [`HudAnimError::BindingTypeMismatch`].
//! - [`HudBinder::apply`] validates every binding, key, type, and node before
//!   mutating the tree, so expected errors leave the tree unchanged.
//!
//! # Applying motion
//! [`apply_motion`] returns an [`AnimatedPlacement`] with the rectangle
//! scaled around its center, translated by the motion offset, and the opacity
//! exposed separately because [`HudPlacement`] has no opacity field.
//! [`motion_rect`] provides the rectangle-only helper. JSON serialization is
//! intentionally out of scope for this module.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use crate::ga_animation::Easing;
use crate::ui_core::{Rect, UiError, Vec2};
use crate::ui_hud::{HudError, HudNodeId, HudPlacement, HudTree, MAX_TEXT_BYTES};

// ---------------------------------------------------------------------------
// Limits
// ---------------------------------------------------------------------------

/// Largest accepted delta time per [`HudAnimator::update`] call in seconds.
pub const MAX_DELTA_TIME: f32 = 0.5;

/// Maximum accepted tween/sequence segment duration in seconds (24 hours).
pub const MAX_DURATION_SECONDS: f32 = 86_400.0;

/// Maximum number of segments in a HUD animation sequence.
pub const MAX_SEQUENCE_STEPS: usize = 64;

/// Maximum number of distinct nodes whose motion values are retained.
pub const MAX_ANIMATED_NODES: usize = 1024;

/// Maximum number of simultaneously active tracks.
pub const MAX_ACTIVE_TRACKS: usize = 4096;

/// Minimum allowed opacity value.
pub const OPACITY_MIN: f32 = 0.0;

/// Maximum allowed opacity value.
pub const OPACITY_MAX: f32 = 1.0;

/// Minimum allowed scale value.
pub const SCALE_MIN: f32 = 0.01;

/// Maximum allowed scale value.
pub const SCALE_MAX: f32 = 100.0;

/// Fixed internal spring substep documented in seconds.
pub const SPRING_FIXED_STEP: f32 = 1.0 / 120.0;

/// Maximum spring substeps executed in a single update.
pub const MAX_SPRING_SUBSTEPS_PER_UPDATE: usize = 256;

/// Position error threshold at which a spring completes.
pub const SPRING_POSITION_EPSILON: f32 = 0.001;

/// Velocity threshold at which a spring completes.
pub const SPRING_VELOCITY_EPSILON: f32 = 0.001;

/// Maximum accepted spring stiffness.
pub const MAX_SPRING_STIFFNESS: f32 = 1000.0;

/// Maximum accepted spring damping.
pub const MAX_SPRING_DAMPING: f32 = 1000.0;

/// Maximum number of keys in [`HudData`].
pub const MAX_DATA_KEYS: usize = 1024;

/// Maximum UTF-8 byte length of a [`HudData`] or binding key.
pub const MAX_DATA_KEY_BYTES: usize = 128;

/// Maximum UTF-8 byte length of a [`HudValue::Text`] value.
pub const MAX_DATA_TEXT_BYTES: usize = MAX_TEXT_BYTES;

/// Maximum number of bindings in [`HudBinder`].
pub const MAX_BINDINGS: usize = 1024;

const SPRING_STEP_F64: f64 = 1.0 / 120.0;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Typed errors produced by HUD animation and binding operations.
#[derive(Clone, Debug, PartialEq)]
pub enum HudAnimError {
    /// A floating-point input was `NaN` or infinite.
    NonFinite,
    /// A delta time was non-finite, negative, or greater than [`MAX_DELTA_TIME`].
    InvalidDeltaTime {
        /// Rejected delta time value.
        value: f32,
    },
    /// A duration was non-finite or negative.
    InvalidDuration {
        /// Rejected duration value.
        value: f32,
    },
    /// A parameter was outside its documented domain.
    InvalidParameter {
        /// Short English description of the rejected parameter.
        context: &'static str,
    },
    /// An animation node or track limit was exceeded.
    TooManyAnimations {
        /// Requested count.
        count: usize,
        /// Configured limit.
        limit: usize,
    },
    /// A bound, animated, or applied node id is unknown or stale.
    UnknownNode(HudNodeId),
    /// A binding value type did not match the binding kind.
    BindingTypeMismatch {
        /// Bound node id.
        node: HudNodeId,
        /// Data key bound to the node.
        key: String,
        /// Human-readable expected value description.
        expected: &'static str,
    },
    /// A floating-point computation overflowed or became non-finite.
    NumericOverflow,
    /// A [`HudData`] key limit was exceeded.
    TooManyDataKeys {
        /// Requested count.
        count: usize,
        /// Configured limit.
        limit: usize,
    },
    /// A [`HudBinder`] binding limit was exceeded.
    TooManyBindings {
        /// Requested count.
        count: usize,
        /// Configured limit.
        limit: usize,
    },
    /// A data or binding key exceeded [`MAX_DATA_KEY_BYTES`].
    DataKeyTooLong {
        /// Observed key length in UTF-8 bytes.
        len: usize,
        /// Configured limit.
        limit: usize,
    },
    /// A text value exceeded [`MAX_DATA_TEXT_BYTES`].
    DataTextTooLong {
        /// Observed text length in UTF-8 bytes.
        len: usize,
        /// Configured limit.
        limit: usize,
    },
    /// Underlying retained HUD tree error.
    Hud(HudError),
    /// Underlying UI geometry error.
    Ui(UiError),
}

impl fmt::Display for HudAnimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite => f.write_str("non-finite HUD animation value"),
            Self::InvalidDeltaTime { value } => write!(
                f,
                "invalid HUD animation delta time {value}; expected 0..={MAX_DELTA_TIME}"
            ),
            Self::InvalidDuration { value } => write!(
                f,
                "invalid HUD animation duration {value}; expected finite and non-negative"
            ),
            Self::InvalidParameter { context } => {
                write!(f, "invalid HUD animation parameter: {context}")
            }
            Self::TooManyAnimations { count, limit } => {
                write!(f, "HUD animation count {count} exceeds maximum {limit}")
            }
            Self::UnknownNode(id) => write!(f, "unknown HUD node {id}"),
            Self::BindingTypeMismatch {
                node,
                key,
                expected,
            } => write!(
                f,
                "HUD binding for node {node} key '{key}' expects {expected}"
            ),
            Self::NumericOverflow => f.write_str("numeric overflow in HUD animation"),
            Self::TooManyDataKeys { count, limit } => {
                write!(f, "HUD data key count {count} exceeds maximum {limit}")
            }
            Self::TooManyBindings { count, limit } => {
                write!(f, "HUD binding count {count} exceeds maximum {limit}")
            }
            Self::DataKeyTooLong { len, limit } => {
                write!(f, "HUD data key is {len} bytes; maximum is {limit}")
            }
            Self::DataTextTooLong { len, limit } => {
                write!(f, "HUD data text is {len} bytes; maximum is {limit}")
            }
            Self::Hud(error) => write!(f, "HUD animation tree error: {error}"),
            Self::Ui(error) => write!(f, "HUD animation UI error: {error}"),
        }
    }
}

impl std::error::Error for HudAnimError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Hud(error) => Some(error),
            Self::Ui(error) => Some(error),
            _ => None,
        }
    }
}

impl From<HudError> for HudAnimError {
    fn from(error: HudError) -> Self {
        match error {
            HudError::UnknownNode(id) | HudError::StaleNode(id) => Self::UnknownNode(id),
            other => Self::Hud(other),
        }
    }
}

impl From<UiError> for HudAnimError {
    fn from(error: UiError) -> Self {
        Self::Ui(error)
    }
}

// ---------------------------------------------------------------------------
// Properties and motion
// ---------------------------------------------------------------------------

/// Scalar HUD properties animatable by [`HudAnimator`].
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum HudProperty {
    /// Node opacity in `0.0..=1.0`.
    Opacity,
    /// Horizontal offset in logical pixels.
    OffsetX,
    /// Vertical offset in logical pixels.
    OffsetY,
    /// Uniform scale in `0.01..=100.0`.
    Scale,
}

impl HudProperty {
    /// Stable lowercase name of the property.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Opacity => "opacity",
            Self::OffsetX => "offset_x",
            Self::OffsetY => "offset_y",
            Self::Scale => "scale",
        }
    }

    /// Default value of the property.
    #[must_use]
    pub const fn default_value(self) -> f32 {
        match self {
            Self::Opacity | Self::Scale => 1.0,
            Self::OffsetX | Self::OffsetY => 0.0,
        }
    }
}

impl fmt::Display for HudProperty {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

fn normalize_property_value(property: HudProperty, value: f32) -> Result<f32, HudAnimError> {
    if !value.is_finite() {
        return Err(HudAnimError::NonFinite);
    }
    Ok(match property {
        HudProperty::Opacity => value.clamp(OPACITY_MIN, OPACITY_MAX),
        HudProperty::OffsetX | HudProperty::OffsetY => value,
        HudProperty::Scale => value.clamp(SCALE_MIN, SCALE_MAX),
    })
}

fn write_property(motion: &mut HudMotion, property: HudProperty, value: f32) {
    match property {
        HudProperty::Opacity => motion.opacity = value,
        HudProperty::OffsetX => motion.offset[0] = value,
        HudProperty::OffsetY => motion.offset[1] = value,
        HudProperty::Scale => motion.scale = value,
    }
}

fn reset_property(motion: &mut HudMotion, property: HudProperty) {
    write_property(motion, property, property.default_value());
}

/// Animatable scalar state of one HUD node.
///
/// The default value is fully visible (`opacity = 1`), unshifted
/// (`offset = [0, 0]`), and unscaled (`scale = 1`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HudMotion {
    /// Opacity in `0.0..=1.0`.
    pub opacity: f32,
    /// Logical-pixel offset `[x, y]`; components must be finite.
    pub offset: [f32; 2],
    /// Uniform scale in `0.01..=100.0`.
    pub scale: f32,
}

impl Default for HudMotion {
    fn default() -> Self {
        Self {
            opacity: 1.0,
            offset: [0.0, 0.0],
            scale: 1.0,
        }
    }
}

impl HudMotion {
    /// Read a property value.
    #[must_use]
    pub fn get(&self, property: HudProperty) -> f32 {
        match property {
            HudProperty::Opacity => self.opacity,
            HudProperty::OffsetX => self.offset[0],
            HudProperty::OffsetY => self.offset[1],
            HudProperty::Scale => self.scale,
        }
    }

    /// Set a property with normalization.
    ///
    /// `Opacity` is clamped to `0.0..=1.0` and `Scale` to `0.01..=100.0`.
    /// Offsets are stored as-is when finite. A non-finite value fails with
    /// [`HudAnimError::NonFinite`] and leaves the motion unchanged.
    pub fn set(&mut self, property: HudProperty, value: f32) -> Result<(), HudAnimError> {
        let normalized = normalize_property_value(property, value)?;
        write_property(self, property, normalized);
        Ok(())
    }

    /// Validate all fields for finiteness and documented ranges.
    ///
    /// Non-finite fields fail with [`HudAnimError::NonFinite`]; finite values
    /// outside the opacity or scale ranges fail with
    /// [`HudAnimError::InvalidParameter`].
    pub fn validate(&self) -> Result<(), HudAnimError> {
        if !self.opacity.is_finite()
            || !self.scale.is_finite()
            || self.offset.iter().any(|value| !value.is_finite())
        {
            return Err(HudAnimError::NonFinite);
        }
        if !(OPACITY_MIN..=OPACITY_MAX).contains(&self.opacity) {
            return Err(HudAnimError::InvalidParameter {
                context: "motion opacity",
            });
        }
        if !(SCALE_MIN..=SCALE_MAX).contains(&self.scale) {
            return Err(HudAnimError::InvalidParameter {
                context: "motion scale",
            });
        }
        Ok(())
    }

    fn is_default(&self) -> bool {
        self.opacity == 1.0 && self.offset == [0.0, 0.0] && self.scale == 1.0
    }
}

// ---------------------------------------------------------------------------
// Tracks
// ---------------------------------------------------------------------------

/// Read-only view of an active tween track.
#[derive(Clone, Debug, PartialEq)]
pub struct HudTween {
    node: HudNodeId,
    property: HudProperty,
    from: f32,
    to: f32,
    elapsed: f32,
    duration: f32,
    easing: Easing,
}

impl HudTween {
    /// Animated node.
    #[must_use]
    pub const fn node(&self) -> HudNodeId {
        self.node
    }

    /// Animated property.
    #[must_use]
    pub const fn property(&self) -> HudProperty {
        self.property
    }

    /// Start value of the tween.
    #[must_use]
    pub const fn from(&self) -> f32 {
        self.from
    }

    /// Target value of the tween.
    #[must_use]
    pub const fn to(&self) -> f32 {
        self.to
    }

    /// Elapsed tween time in seconds.
    #[must_use]
    pub const fn elapsed(&self) -> f32 {
        self.elapsed
    }

    /// Total tween duration in seconds.
    #[must_use]
    pub const fn duration(&self) -> f32 {
        self.duration
    }

    /// Easing curve applied to normalized progress.
    #[must_use]
    pub const fn easing(&self) -> Easing {
        self.easing
    }
}

#[derive(Clone, Debug, PartialEq)]
struct SequenceStep {
    target: f32,
    duration: f32,
    easing: Easing,
}

#[derive(Clone, Debug, PartialEq)]
struct SequenceState {
    steps: Arc<[SequenceStep]>,
    index: usize,
    from: f32,
    elapsed: f32,
}

#[derive(Clone, Debug, PartialEq)]
struct SpringState {
    target: f32,
    stiffness: f32,
    damping: f32,
    value: f32,
    velocity: f32,
    accumulator: f64,
}

#[derive(Clone, Debug, PartialEq)]
enum Track {
    Tween(HudTween),
    Sequence(SequenceState),
    Spring(SpringState),
}

#[derive(Clone, Debug)]
struct TrackOutcome {
    value: f32,
    track: Option<Track>,
}

fn node_has_tracks(tracks: &BTreeMap<(HudNodeId, HudProperty), Track>, node: HudNodeId) -> bool {
    tracks.keys().any(|(id, _)| *id == node)
}

fn sample_segment(
    from: f32,
    to: f32,
    elapsed: f32,
    duration: f32,
    easing: Easing,
) -> Result<f32, HudAnimError> {
    if !duration.is_finite() || duration <= 0.0 || duration > MAX_DURATION_SECONDS {
        return Err(HudAnimError::InvalidDuration { value: duration });
    }
    if !elapsed.is_finite() {
        return Err(HudAnimError::NumericOverflow);
    }
    let normalized = (f64::from(elapsed) / f64::from(duration)).clamp(0.0, 1.0);
    let eased = easing
        .apply(normalized as f32)
        .map_err(|_| HudAnimError::NumericOverflow)?;
    let delta = f64::from(to) - f64::from(from);
    let value64 = f64::from(from) + delta * f64::from(eased);
    if !value64.is_finite() {
        return Err(HudAnimError::NumericOverflow);
    }
    let value = value64 as f32;
    if !value.is_finite() {
        return Err(HudAnimError::NumericOverflow);
    }
    Ok(value)
}

fn step_tween(
    tween: &HudTween,
    property: HudProperty,
    dt: f32,
) -> Result<TrackOutcome, HudAnimError> {
    let mut updated = tween.clone();
    let elapsed = f64::from(updated.elapsed) + f64::from(dt);
    if !elapsed.is_finite() {
        return Err(HudAnimError::NumericOverflow);
    }
    updated.elapsed = elapsed as f32;
    if !updated.elapsed.is_finite() {
        return Err(HudAnimError::NumericOverflow);
    }
    if updated.elapsed >= updated.duration {
        return Ok(TrackOutcome {
            value: updated.to,
            track: None,
        });
    }
    let value = sample_segment(
        updated.from,
        updated.to,
        updated.elapsed,
        updated.duration,
        updated.easing,
    )?;
    let value = normalize_property_value(property, value)?;
    Ok(TrackOutcome {
        value,
        track: Some(Track::Tween(updated)),
    })
}

fn step_sequence(
    sequence: &SequenceState,
    property: HudProperty,
    current: f32,
    dt: f32,
) -> Result<TrackOutcome, HudAnimError> {
    let mut state = sequence.clone();
    let mut remaining = dt;
    let mut value = current;
    loop {
        let Some(step) = state.steps.get(state.index) else {
            return Ok(TrackOutcome { value, track: None });
        };
        if step.duration == 0.0 {
            value = normalize_property_value(property, step.target)?;
            state.index = state.index.saturating_add(1);
            state.from = value;
            state.elapsed = 0.0;
            if state.index >= state.steps.len() {
                return Ok(TrackOutcome { value, track: None });
            }
            continue;
        }
        let room = step.duration - state.elapsed;
        if !room.is_finite() {
            return Err(HudAnimError::NumericOverflow);
        }
        if room <= 0.0 {
            // Float boundary: elapsed reached/exceeded duration; treat as segment completion.
            value = normalize_property_value(property, step.target)?;
            state.index = state.index.saturating_add(1);
            state.from = value;
            state.elapsed = 0.0;
            if state.index >= state.steps.len() {
                return Ok(TrackOutcome { value, track: None });
            }
            if remaining <= 0.0 {
                return Ok(TrackOutcome {
                    value,
                    track: Some(Track::Sequence(state)),
                });
            }
            continue;
        }
        if remaining < room {
            let elapsed = state.elapsed + remaining;
            if !elapsed.is_finite() {
                return Err(HudAnimError::NumericOverflow);
            }
            state.elapsed = elapsed;
            let sampled =
                sample_segment(state.from, step.target, elapsed, step.duration, step.easing)?;
            value = normalize_property_value(property, sampled)?;
            return Ok(TrackOutcome {
                value,
                track: Some(Track::Sequence(state)),
            });
        }
        value = normalize_property_value(property, step.target)?;
        remaining -= room;
        if remaining < 0.0 {
            remaining = 0.0;
        }
        state.index = state.index.saturating_add(1);
        state.from = value;
        state.elapsed = 0.0;
        if state.index >= state.steps.len() {
            return Ok(TrackOutcome { value, track: None });
        }
        if remaining <= 0.0 {
            return Ok(TrackOutcome {
                value,
                track: Some(Track::Sequence(state)),
            });
        }
    }
}

fn step_spring(
    spring: &SpringState,
    property: HudProperty,
    dt: f32,
) -> Result<TrackOutcome, HudAnimError> {
    let mut state = spring.clone();
    state.accumulator += f64::from(dt);
    let steps_f64 = (state.accumulator / SPRING_STEP_F64).floor();
    if !steps_f64.is_finite() || steps_f64 < 0.0 {
        return Err(HudAnimError::NumericOverflow);
    }
    if steps_f64 > MAX_SPRING_SUBSTEPS_PER_UPDATE as f64 {
        return Err(HudAnimError::InvalidDeltaTime { value: dt });
    }
    let steps = steps_f64 as usize;
    state.accumulator -= steps_f64 * SPRING_STEP_F64;
    if state.accumulator < 0.0 {
        state.accumulator = 0.0;
    }
    if steps > 0 {
        let stiffness = f64::from(state.stiffness);
        let damping = f64::from(state.damping);
        let target = f64::from(state.target);
        let mut x = f64::from(state.value);
        let mut v = f64::from(state.velocity);
        for _ in 0..steps {
            let acceleration = -stiffness * (x - target) - damping * v;
            v += acceleration * SPRING_STEP_F64;
            x += v * SPRING_STEP_F64;
            if !x.is_finite() || !v.is_finite() {
                return Err(HudAnimError::NumericOverflow);
            }
        }
        let x32 = x as f32;
        let v32 = v as f32;
        if !x32.is_finite() || !v32.is_finite() {
            return Err(HudAnimError::NumericOverflow);
        }
        state.value = x32;
        state.velocity = v32;
        let position_ok = (f64::from(x32) - target).abs() < f64::from(SPRING_POSITION_EPSILON);
        let velocity_ok = f64::from(v32).abs() < f64::from(SPRING_VELOCITY_EPSILON);
        if position_ok && velocity_ok {
            return Ok(TrackOutcome {
                value: state.target,
                track: None,
            });
        }
    }
    let exposed = normalize_property_value(property, state.value)?;
    Ok(TrackOutcome {
        value: exposed,
        track: Some(Track::Spring(state)),
    })
}

// ---------------------------------------------------------------------------
// Animator
// ---------------------------------------------------------------------------

/// Deterministic animator storing scalar motion per [`HudNodeId`].
#[derive(Clone, Debug)]
pub struct HudAnimator {
    tracks: BTreeMap<(HudNodeId, HudProperty), Track>,
    motions: BTreeMap<HudNodeId, HudMotion>,
    paused: bool,
    // Reused scratch buffer for update() staging (cleared, capacity kept).
    staging: Vec<((HudNodeId, HudProperty), TrackOutcome)>,
}

impl Default for HudAnimator {
    fn default() -> Self {
        Self::new()
    }
}

impl PartialEq for HudAnimator {
    fn eq(&self, other: &Self) -> bool {
        self.tracks == other.tracks && self.motions == other.motions && self.paused == other.paused
    }
}

impl HudAnimator {
    /// Create an empty, unpaused animator.
    #[must_use]
    pub fn new() -> Self {
        Self {
            tracks: BTreeMap::new(),
            motions: BTreeMap::new(),
            paused: false,
            staging: Vec::with_capacity(MAX_ACTIVE_TRACKS),
        }
    }

    fn check_capacity(&self, node: HudNodeId, property: HudProperty) -> Result<(), HudAnimError> {
        let key = (node, property);
        if !self.tracks.contains_key(&key) && self.tracks.len() >= MAX_ACTIVE_TRACKS {
            return Err(HudAnimError::TooManyAnimations {
                count: self.tracks.len().saturating_add(1),
                limit: MAX_ACTIVE_TRACKS,
            });
        }
        if !self.motions.contains_key(&node) && self.motions.len() >= MAX_ANIMATED_NODES {
            return Err(HudAnimError::TooManyAnimations {
                count: self.motions.len().saturating_add(1),
                limit: MAX_ANIMATED_NODES,
            });
        }
        Ok(())
    }

    fn prune_idle_default_motion(&mut self, node: HudNodeId) {
        if !node_has_tracks(&self.tracks, node)
            && self.motions.get(&node).is_some_and(HudMotion::is_default)
        {
            self.motions.remove(&node);
        }
    }

    /// Start or replace a tween on `node`/`property`.
    ///
    /// The tween starts from the property's current motion value and replaces
    /// any active track for the same node/property. `duration == 0.0` applies
    /// `target` immediately and clears the active track. Non-finite `target`
    /// fails with [`HudAnimError::NonFinite`]; negative or non-finite duration
    /// fails with [`HudAnimError::InvalidDuration`].
    pub fn tween(
        &mut self,
        node: HudNodeId,
        property: HudProperty,
        target: f32,
        duration: f32,
        easing: Easing,
    ) -> Result<(), HudAnimError> {
        if !duration.is_finite() || !(0.0..=MAX_DURATION_SECONDS).contains(&duration) {
            return Err(HudAnimError::InvalidDuration { value: duration });
        }
        let target = normalize_property_value(property, target)?;
        self.check_capacity(node, property)?;
        let key = (node, property);
        let from;
        {
            let motion = self.motions.entry(node).or_default();
            from = motion.get(property);
            if duration == 0.0 {
                write_property(motion, property, target);
            }
        }
        if duration == 0.0 {
            self.tracks.remove(&key);
            self.prune_idle_default_motion(node);
            return Ok(());
        }
        let tween = HudTween {
            node,
            property,
            from,
            to: target,
            elapsed: 0.0,
            duration,
            easing,
        };
        self.tracks.insert(key, Track::Tween(tween));
        Ok(())
    }

    /// Start or replace a chain of tween segments on `node`/`property`.
    ///
    /// Each step is `(target, duration, easing)`. Validation covers all steps
    /// before any state changes. Leading zero-duration steps apply immediately;
    /// zero-duration steps reached later apply when the previous segment ends.
    pub fn sequence(
        &mut self,
        node: HudNodeId,
        property: HudProperty,
        steps: &[(f32, f32, Easing)],
    ) -> Result<(), HudAnimError> {
        if steps.is_empty() {
            return Err(HudAnimError::InvalidParameter {
                context: "empty sequence",
            });
        }
        if steps.len() > MAX_SEQUENCE_STEPS {
            return Err(HudAnimError::InvalidParameter {
                context: "sequence step limit exceeded",
            });
        }
        let mut validated = Vec::with_capacity(steps.len());
        for &(target, duration, easing) in steps {
            if !duration.is_finite() || !(0.0..=MAX_DURATION_SECONDS).contains(&duration) {
                return Err(HudAnimError::InvalidDuration { value: duration });
            }
            let target = normalize_property_value(property, target)?;
            validated.push(SequenceStep {
                target,
                duration,
                easing,
            });
        }
        self.check_capacity(node, property)?;
        let key = (node, property);
        let mut index = 0usize;
        let from;
        {
            let motion = self.motions.entry(node).or_default();
            while let Some(step) = validated.get(index) {
                if step.duration == 0.0 {
                    write_property(motion, property, step.target);
                    index = index.saturating_add(1);
                } else {
                    break;
                }
            }
            from = motion.get(property);
        }
        self.tracks.remove(&key);
        if index >= validated.len() {
            self.prune_idle_default_motion(node);
            return Ok(());
        }
        let state = SequenceState {
            steps: Arc::from(validated),
            index,
            from,
            elapsed: 0.0,
        };
        self.tracks.insert(key, Track::Sequence(state));
        Ok(())
    }

    /// Start or replace a deterministic spring on `node`/`property`.
    ///
    /// Stiffness and damping must be finite in `(0, 1000]`; the spring starts
    /// with zero velocity from the current motion value. If the initial value
    /// is already within the position threshold of `target`, the target is
    /// applied immediately.
    pub fn spring(
        &mut self,
        node: HudNodeId,
        property: HudProperty,
        target: f32,
        stiffness: f32,
        damping: f32,
    ) -> Result<(), HudAnimError> {
        let target = normalize_property_value(property, target)?;
        if !stiffness.is_finite() || !damping.is_finite() {
            return Err(HudAnimError::NonFinite);
        }
        if stiffness <= 0.0 || stiffness > MAX_SPRING_STIFFNESS {
            return Err(HudAnimError::InvalidParameter {
                context: "spring stiffness",
            });
        }
        if damping <= 0.0 || damping > MAX_SPRING_DAMPING {
            return Err(HudAnimError::InvalidParameter {
                context: "spring damping",
            });
        }
        self.check_capacity(node, property)?;
        let key = (node, property);
        let start;
        {
            let motion = self.motions.entry(node).or_default();
            start = motion.get(property);
            if (f64::from(start) - f64::from(target)).abs() < f64::from(SPRING_POSITION_EPSILON) {
                write_property(motion, property, target);
            }
        }
        self.tracks.remove(&key);
        if (f64::from(start) - f64::from(target)).abs() < f64::from(SPRING_POSITION_EPSILON) {
            self.prune_idle_default_motion(node);
            return Ok(());
        }
        let state = SpringState {
            target,
            stiffness,
            damping,
            value: start,
            velocity: 0.0,
            accumulator: 0.0,
        };
        self.tracks.insert(key, Track::Spring(state));
        Ok(())
    }

    /// Advance all active tracks by `dt` seconds (`0.0..=0.5`).
    ///
    /// `dt` is validated before any mutation, including while paused. When
    /// paused, a valid `dt` returns `Ok(())` without advancing state.
    pub fn update(&mut self, dt: f32) -> Result<(), HudAnimError> {
        if !dt.is_finite() || !(0.0..=MAX_DELTA_TIME).contains(&dt) {
            return Err(HudAnimError::InvalidDeltaTime { value: dt });
        }
        if self.paused || dt == 0.0 {
            return Ok(());
        }
        self.staging.clear();
        {
            let tracks = &self.tracks;
            let motions = &self.motions;
            let staging = &mut self.staging;
            for (&(node, property), track) in tracks {
                let current = motions
                    .get(&node)
                    .map_or_else(|| property.default_value(), |motion| motion.get(property));
                let outcome = match track {
                    Track::Tween(tween) => step_tween(tween, property, dt)?,
                    Track::Sequence(sequence) => step_sequence(sequence, property, current, dt)?,
                    Track::Spring(spring) => step_spring(spring, property, dt)?,
                };
                debug_assert!(staging.len() < staging.capacity());
                staging.push(((node, property), outcome));
            }
        }
        for index in 0..self.staging.len() {
            let ((node, property), value, next_track) = {
                let (key, outcome) = &mut self.staging[index];
                (*key, outcome.value, outcome.track.take())
            };
            debug_assert!(
                self.motions.contains_key(&node),
                "active track must have motion state for node"
            );
            let motion = self.motions.entry(node).or_default();
            write_property(motion, property, value);
            if let Some(track) = next_track {
                self.tracks.insert((node, property), track);
            } else {
                self.tracks.remove(&(node, property));
                if !node_has_tracks(&self.tracks, node)
                    && self.motions.get(&node).is_some_and(HudMotion::is_default)
                {
                    self.motions.remove(&node);
                }
            }
        }
        self.staging.clear();
        Ok(())
    }

    /// Stop the track for `node`/`property` and reset the property to default.
    pub fn clear_property(&mut self, node: HudNodeId, property: HudProperty) {
        self.tracks.remove(&(node, property));
        let remove_node = match self.motions.get_mut(&node) {
            Some(motion) => {
                reset_property(motion, property);
                motion.is_default()
            }
            None => false,
        };
        if remove_node {
            self.motions.remove(&node);
        }
    }

    /// Stop all tracks for `node` and reset its motion to default.
    pub fn reset_node(&mut self, node: HudNodeId) {
        self.tracks.retain(|(tracked, _), _| *tracked != node);
        self.motions.remove(&node);
    }

    /// Stop all tracks, clear stored motions, and reset pause state.
    pub fn clear(&mut self) {
        self.tracks.clear();
        self.motions.clear();
        self.paused = false;
    }

    /// Current motion of `node`, or [`HudMotion::default`] when untracked.
    #[must_use]
    pub fn motion(&self, node: HudNodeId) -> HudMotion {
        self.motions.get(&node).copied().unwrap_or_default()
    }

    /// Whether at least one track is active.
    #[must_use]
    pub fn is_animating(&self) -> bool {
        !self.tracks.is_empty()
    }

    /// Number of active tracks.
    #[must_use]
    pub fn active_count(&self) -> usize {
        self.tracks.len()
    }

    /// Pause track advancement; `update` still validates `dt`.
    pub fn pause(&mut self) {
        self.paused = true;
    }

    /// Resume track advancement.
    pub fn resume(&mut self) {
        self.paused = false;
    }

    /// Whether the animator is paused.
    #[must_use]
    pub const fn is_paused(&self) -> bool {
        self.paused
    }

    /// Read the active tween for `node`/`property`, if that track is a tween.
    #[must_use]
    pub fn active_tween(&self, node: HudNodeId, property: HudProperty) -> Option<&HudTween> {
        match self.tracks.get(&(node, property)) {
            Some(Track::Tween(tween)) => Some(tween),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Data and bindings
// ---------------------------------------------------------------------------

/// Typed HUD data value.
///
/// `Number` values stored through [`HudData`] are guaranteed finite; direct
/// construction is validated when inserted into [`HudData`].
#[derive(Clone, Debug, PartialEq)]
pub enum HudValue {
    /// Text value.
    Text(String),
    /// Finite numeric value.
    Number(f32),
    /// Boolean value.
    Bool(bool),
}

impl HudValue {
    /// Construct a finite numeric value.
    pub fn number(value: f32) -> Result<Self, HudAnimError> {
        if !value.is_finite() {
            return Err(HudAnimError::NonFinite);
        }
        Ok(Self::Number(value))
    }
}

/// Bounded typed key-value store for HUD bindings.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HudData {
    values: BTreeMap<String, HudValue>,
}

fn validate_data_key(key: &str) -> Result<(), HudAnimError> {
    if key.is_empty() {
        return Err(HudAnimError::InvalidParameter {
            context: "empty data key",
        });
    }
    if key.len() > MAX_DATA_KEY_BYTES {
        return Err(HudAnimError::DataKeyTooLong {
            len: key.len(),
            limit: MAX_DATA_KEY_BYTES,
        });
    }
    Ok(())
}

fn validate_value(value: &HudValue) -> Result<(), HudAnimError> {
    match value {
        HudValue::Text(text) => {
            if text.len() > MAX_DATA_TEXT_BYTES {
                Err(HudAnimError::DataTextTooLong {
                    len: text.len(),
                    limit: MAX_DATA_TEXT_BYTES,
                })
            } else {
                Ok(())
            }
        }
        HudValue::Number(number) => {
            if number.is_finite() {
                Ok(())
            } else {
                Err(HudAnimError::NonFinite)
            }
        }
        HudValue::Bool(_) => Ok(()),
    }
}

impl HudData {
    /// Create an empty data store.
    #[must_use]
    pub fn new() -> Self {
        Self {
            values: BTreeMap::new(),
        }
    }

    fn insert_value(&mut self, key: &str, value: HudValue) -> Result<(), HudAnimError> {
        if !self.values.contains_key(key) && self.values.len() >= MAX_DATA_KEYS {
            return Err(HudAnimError::TooManyDataKeys {
                count: self.values.len().saturating_add(1),
                limit: MAX_DATA_KEYS,
            });
        }
        self.values.insert(key.to_owned(), value);
        Ok(())
    }

    /// Set a typed value after validating key and value limits.
    pub fn set(&mut self, key: &str, value: HudValue) -> Result<(), HudAnimError> {
        validate_data_key(key)?;
        validate_value(&value)?;
        self.insert_value(key, value)
    }

    /// Set a text value.
    pub fn set_text(&mut self, key: &str, text: impl Into<String>) -> Result<(), HudAnimError> {
        validate_data_key(key)?;
        let text = text.into();
        if text.len() > MAX_DATA_TEXT_BYTES {
            return Err(HudAnimError::DataTextTooLong {
                len: text.len(),
                limit: MAX_DATA_TEXT_BYTES,
            });
        }
        self.insert_value(key, HudValue::Text(text))
    }

    /// Set a finite numeric value.
    pub fn set_number(&mut self, key: &str, value: f32) -> Result<(), HudAnimError> {
        validate_data_key(key)?;
        if !value.is_finite() {
            return Err(HudAnimError::NonFinite);
        }
        self.insert_value(key, HudValue::Number(value))
    }

    /// Set a boolean value.
    pub fn set_bool(&mut self, key: &str, value: bool) -> Result<(), HudAnimError> {
        validate_data_key(key)?;
        self.insert_value(key, HudValue::Bool(value))
    }

    /// Borrow a value by key.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&HudValue> {
        self.values.get(key)
    }

    /// Remove and return a value by key.
    pub fn remove(&mut self, key: &str) -> Option<HudValue> {
        self.values.remove(key)
    }

    /// Remove every value.
    pub fn clear(&mut self) {
        self.values.clear();
    }

    /// Number of stored keys.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether no keys are stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

/// Target kind of a HUD data binding.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum HudBindingKind {
    /// Write formatted text to the node's text field.
    Text,
    /// Write a boolean to the node's visibility.
    Visible,
}

/// One binding from a data key to a HUD node field.
#[derive(Clone, Debug, PartialEq)]
pub struct HudBinding {
    /// Bound node.
    pub node: HudNodeId,
    /// Data key read on [`HudBinder::apply`].
    pub key: String,
    /// Bound node field.
    pub kind: HudBindingKind,
}

/// Deterministic set of HUD data bindings.
///
/// At most one binding exists per `(node, kind)`; binding the same pair again
/// replaces its key. Binding order is the ascending `(node, kind)` order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HudBinder {
    bindings: BTreeMap<(HudNodeId, HudBindingKind), HudBinding>,
}

enum PlannedMutation {
    Text(HudNodeId, String),
    Visible(HudNodeId, bool),
}

impl HudBinder {
    /// Create an empty binder.
    #[must_use]
    pub fn new() -> Self {
        Self {
            bindings: BTreeMap::new(),
        }
    }

    /// Bind `node`/`kind` to `key`.
    ///
    /// The key must be non-empty and at most [`MAX_DATA_KEY_BYTES`]. Rebinding
    /// an existing `(node, kind)` replaces its key; adding a new binding past
    /// [`MAX_BINDINGS`] fails with [`HudAnimError::TooManyBindings`].
    pub fn bind(
        &mut self,
        node: HudNodeId,
        key: &str,
        kind: HudBindingKind,
    ) -> Result<(), HudAnimError> {
        validate_data_key(key)?;
        let slot = (node, kind);
        if !self.bindings.contains_key(&slot) && self.bindings.len() >= MAX_BINDINGS {
            return Err(HudAnimError::TooManyBindings {
                count: self.bindings.len().saturating_add(1),
                limit: MAX_BINDINGS,
            });
        }
        self.bindings.insert(
            slot,
            HudBinding {
                node,
                key: key.to_owned(),
                kind,
            },
        );
        Ok(())
    }

    /// Apply all bindings to `tree` using `data`.
    ///
    /// Every binding's node is validated first, then all data lookups, type
    /// checks, and text formatting are staged before any tree mutation. Missing
    /// keys are no-ops. Unknown or stale nodes fail with
    /// [`HudAnimError::UnknownNode`]; type mismatches fail with
    /// [`HudAnimError::BindingTypeMismatch`]. Expected errors leave `tree`
    /// unchanged.
    pub fn apply(&self, tree: &mut HudTree, data: &HudData) -> Result<(), HudAnimError> {
        let mut planned = Vec::with_capacity(self.bindings.len());
        for binding in self.bindings.values() {
            tree.node(binding.node)?;
            let Some(value) = data.get(&binding.key) else {
                continue;
            };
            match binding.kind {
                HudBindingKind::Text => {
                    let text = match value {
                        HudValue::Text(text) => {
                            if text.len() > MAX_TEXT_BYTES {
                                return Err(HudAnimError::Hud(HudError::InvalidText));
                            }
                            text.clone()
                        }
                        HudValue::Number(number) => {
                            if !number.is_finite() {
                                return Err(HudAnimError::NonFinite);
                            }
                            let formatted = format!("{number}");
                            if formatted.len() > MAX_TEXT_BYTES {
                                return Err(HudAnimError::Hud(HudError::InvalidText));
                            }
                            formatted
                        }
                        HudValue::Bool(_) => {
                            return Err(HudAnimError::BindingTypeMismatch {
                                node: binding.node,
                                key: binding.key.clone(),
                                expected: "text or number",
                            });
                        }
                    };
                    planned.push(PlannedMutation::Text(binding.node, text));
                }
                HudBindingKind::Visible => match value {
                    HudValue::Bool(flag) => {
                        planned.push(PlannedMutation::Visible(binding.node, *flag));
                    }
                    _ => {
                        return Err(HudAnimError::BindingTypeMismatch {
                            node: binding.node,
                            key: binding.key.clone(),
                            expected: "bool",
                        });
                    }
                },
            }
        }
        for mutation in planned {
            match mutation {
                PlannedMutation::Text(node, text) => {
                    tree.set_text(node, Some(text))?;
                }
                PlannedMutation::Visible(node, visible) => {
                    tree.set_visible(node, visible)?;
                }
            }
        }
        Ok(())
    }

    /// Number of bindings.
    #[must_use]
    pub fn len(&self) -> usize {
        self.bindings.len()
    }

    /// Whether no bindings are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bindings.is_empty()
    }

    /// Iterate over bindings in deterministic ascending `(node, kind)` order.
    pub fn iter(&self) -> impl Iterator<Item = &HudBinding> {
        self.bindings.values()
    }

    /// Remove every binding.
    pub fn clear(&mut self) {
        self.bindings.clear();
    }
}

// ---------------------------------------------------------------------------
// Placement helpers
// ---------------------------------------------------------------------------

/// Placement with its animated rectangle and separate opacity.
#[derive(Clone, Debug, PartialEq)]
pub struct AnimatedPlacement {
    /// Placement with the transformed rectangle and original metadata.
    pub placement: HudPlacement,
    /// Opacity in `0.0..=1.0` to apply during rendering.
    pub opacity: f32,
}

/// Apply a validated motion to a rectangle: scale around center, then offset.
///
/// The input rectangle must be finite with ordered corners (`max >= min`).
/// Zero-size rectangles are accepted and remain zero-size. Invalid motion
/// ranges fail with [`HudAnimError::InvalidParameter`]; non-finite inputs fail
/// with [`HudAnimError::NonFinite`]; geometry errors are wrapped as
/// [`HudAnimError::Ui`].
pub fn motion_rect(rect: Rect, motion: &HudMotion) -> Result<Rect, HudAnimError> {
    motion.validate()?;
    rect.validate()?;
    let offset = Vec2::new(motion.offset[0], motion.offset[1]);
    let center = rect.center();
    let scaled = rect.scale_around(center, motion.scale)?;
    let translated = scaled.translate(offset)?;
    Ok(translated)
}

/// Apply a validated motion to a HUD placement.
///
/// Returns the scaled/translated placement plus the motion opacity; node id,
/// text, style, and paint order are preserved.
pub fn apply_motion(
    placement: &HudPlacement,
    motion: &HudMotion,
) -> Result<AnimatedPlacement, HudAnimError> {
    let rect = motion_rect(placement.rect, motion)?;
    let mut transformed = placement.clone();
    transformed.rect = rect;
    Ok(AnimatedPlacement {
        placement: transformed,
        opacity: motion.opacity,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui_core::{Color, UiError};
    use crate::ui_hud::{HudAlign, HudError, HudLayout, HudNodeSpec, HudStyle};
    use std::error::Error;

    fn assert_close(actual: f32, expected: f32, tolerance: f32) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected}, got {actual}, tolerance {tolerance}"
        );
    }

    fn tree_with_nodes(count: usize) -> (HudTree, Vec<HudNodeId>) {
        let mut tree = HudTree::new();
        let mut ids = Vec::with_capacity(count);
        for index in 0..count {
            let spec = HudNodeSpec {
                text: Some(format!("node-{index}")),
                layout: HudLayout::Anchor {
                    horizontal: HudAlign::Start,
                    vertical: HudAlign::Start,
                    offset: [0.0, 0.0],
                    size: [10.0, 10.0],
                },
                ..HudNodeSpec::default()
            };
            ids.push(tree.add_node(None, spec).unwrap());
        }
        (tree, ids)
    }

    fn single_node() -> HudNodeId {
        let (_, ids) = tree_with_nodes(1);
        ids[0]
    }

    #[test]
    fn motion_default_get_set_clamps_and_validates() {
        let motion = HudMotion::default();
        assert_eq!(motion.opacity, 1.0);
        assert_eq!(motion.offset, [0.0, 0.0]);
        assert_eq!(motion.scale, 1.0);
        assert_eq!(motion.get(HudProperty::Opacity), 1.0);
        assert_eq!(motion.get(HudProperty::OffsetX), 0.0);
        assert_eq!(motion.get(HudProperty::OffsetY), 0.0);
        assert_eq!(motion.get(HudProperty::Scale), 1.0);
        assert_eq!(HudProperty::Opacity.as_str(), "opacity");
        assert_eq!(HudProperty::OffsetX.to_string(), "offset_x");
        assert_eq!(HudProperty::OffsetY.as_str(), "offset_y");
        assert_eq!(HudProperty::Scale.to_string(), "scale");
        assert_eq!(HudProperty::Opacity.default_value(), 1.0);
        assert_eq!(HudProperty::OffsetX.default_value(), 0.0);
        assert_eq!(HudProperty::Scale.default_value(), 1.0);

        let mut motion = HudMotion::default();
        motion.set(HudProperty::Opacity, 2.0).unwrap();
        assert_eq!(motion.opacity, 1.0);
        motion.set(HudProperty::Opacity, -0.5).unwrap();
        assert_eq!(motion.opacity, 0.0);
        motion.set(HudProperty::Opacity, 0.25).unwrap();
        assert_eq!(motion.opacity, 0.25);
        motion.set(HudProperty::Scale, 0.0).unwrap();
        assert_eq!(motion.scale, SCALE_MIN);
        motion.set(HudProperty::Scale, 1000.0).unwrap();
        assert_eq!(motion.scale, SCALE_MAX);
        motion.set(HudProperty::OffsetX, -12.5).unwrap();
        motion.set(HudProperty::OffsetY, 7.25).unwrap();
        assert_eq!(motion.get(HudProperty::OffsetX), -12.5);
        assert_eq!(motion.get(HudProperty::OffsetY), 7.25);

        let before = motion;
        for property in [
            HudProperty::Opacity,
            HudProperty::OffsetX,
            HudProperty::OffsetY,
            HudProperty::Scale,
        ] {
            for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                assert_eq!(motion.set(property, invalid), Err(HudAnimError::NonFinite));
                assert_eq!(motion, before);
            }
        }
        assert_eq!(motion.validate(), Ok(()));

        let bad_opacity = HudMotion {
            opacity: 1.5,
            ..HudMotion::default()
        };
        assert_eq!(
            bad_opacity.validate(),
            Err(HudAnimError::InvalidParameter {
                context: "motion opacity"
            })
        );
        let bad_scale = HudMotion {
            scale: 0.001,
            ..HudMotion::default()
        };
        assert_eq!(
            bad_scale.validate(),
            Err(HudAnimError::InvalidParameter {
                context: "motion scale"
            })
        );
        let negative_scale = HudMotion {
            scale: -1.0,
            ..HudMotion::default()
        };
        assert_eq!(
            negative_scale.validate(),
            Err(HudAnimError::InvalidParameter {
                context: "motion scale"
            })
        );
        let nan_opacity = HudMotion {
            opacity: f32::NAN,
            ..HudMotion::default()
        };
        assert_eq!(nan_opacity.validate(), Err(HudAnimError::NonFinite));
        let inf_offset = HudMotion {
            offset: [f32::INFINITY, 0.0],
            ..HudMotion::default()
        };
        assert_eq!(inf_offset.validate(), Err(HudAnimError::NonFinite));
    }

    #[test]
    fn tween_linear_midpoint_and_completion() {
        let node = single_node();
        let mut animator = HudAnimator::new();
        assert!(!animator.is_animating());
        assert_eq!(animator.active_count(), 0);
        assert_eq!(animator.motion(node), HudMotion::default());

        animator
            .tween(node, HudProperty::Opacity, 0.0, 1.0, Easing::Linear)
            .unwrap();
        assert!(animator.is_animating());
        assert_eq!(animator.active_count(), 1);
        let tween = animator.active_tween(node, HudProperty::Opacity).unwrap();
        assert_eq!(tween.node(), node);
        assert_eq!(tween.property(), HudProperty::Opacity);
        assert_eq!(tween.from(), 1.0);
        assert_eq!(tween.to(), 0.0);
        assert_eq!(tween.duration(), 1.0);
        assert_eq!(tween.easing(), Easing::Linear);
        assert_eq!(tween.elapsed(), 0.0);

        animator.update(0.5).unwrap();
        assert_close(animator.motion(node).opacity, 0.5, 1e-6);
        assert_close(
            animator
                .active_tween(node, HudProperty::Opacity)
                .unwrap()
                .elapsed(),
            0.5,
            1e-6,
        );
        animator.update(0.25).unwrap();
        assert_close(animator.motion(node).opacity, 0.25, 1e-6);
        animator.update(0.25).unwrap();
        assert_eq!(animator.motion(node).opacity, 0.0);
        assert_eq!(animator.active_count(), 0);
        assert!(!animator.is_animating());
        assert!(animator.active_tween(node, HudProperty::Opacity).is_none());
        // Further updates do not change the completed value.
        animator.update(0.5).unwrap();
        assert_eq!(animator.motion(node).opacity, 0.0);
    }

    #[test]
    fn tween_animates_offsets_and_scale_linearly() {
        let node = single_node();
        let mut animator = HudAnimator::new();
        animator
            .tween(node, HudProperty::OffsetX, 10.0, 1.0, Easing::Linear)
            .unwrap();
        animator
            .tween(node, HudProperty::OffsetY, -20.0, 1.0, Easing::Linear)
            .unwrap();
        animator
            .tween(node, HudProperty::Scale, 2.0, 1.0, Easing::Linear)
            .unwrap();
        assert_eq!(animator.active_count(), 3);
        animator.update(0.5).unwrap();
        let motion = animator.motion(node);
        assert_close(motion.offset[0], 5.0, 1e-6);
        assert_close(motion.offset[1], -10.0, 1e-6);
        assert_close(motion.scale, 1.5, 1e-6);
        animator.update(0.5).unwrap();
        let motion = animator.motion(node);
        assert_eq!(motion.offset, [10.0, -20.0]);
        assert_eq!(motion.scale, 2.0);
        assert_eq!(animator.active_count(), 0);
    }

    #[test]
    fn tween_uses_ga_animation_easing_curves() {
        let node = single_node();
        let mut animator = HudAnimator::new();
        animator
            .tween(node, HudProperty::OffsetX, 10.0, 1.0, Easing::EaseInQuad)
            .unwrap();
        animator.update(0.5).unwrap();
        let eased = Easing::EaseInQuad.apply(0.5).unwrap();
        assert_close(animator.motion(node).offset[0], 10.0 * eased, 1e-6);
        assert_close(animator.motion(node).offset[0], 2.5, 1e-6);

        let node2 = tree_with_nodes(2).1[1];
        animator
            .tween(node2, HudProperty::OffsetX, 10.0, 1.0, Easing::Smoothstep)
            .unwrap();
        animator.update(0.25).unwrap();
        let smooth = Easing::Smoothstep.apply(0.25).unwrap();
        assert_close(animator.motion(node2).offset[0], 10.0 * smooth, 1e-6);
        assert_close(animator.motion(node2).offset[0], 1.5625, 1e-6);
        animator.update(0.25).unwrap();
        assert_close(animator.motion(node2).offset[0], 5.0, 1e-6);

        let node3 = tree_with_nodes(3).1[2];
        animator
            .tween(node3, HudProperty::OffsetX, 10.0, 1.0, Easing::Step)
            .unwrap();
        animator.update(0.5).unwrap();
        assert_eq!(animator.motion(node3).offset[0], 0.0);
        animator.update(0.5).unwrap();
        assert_eq!(animator.motion(node3).offset[0], 10.0);
        assert_eq!(animator.active_count(), 0);
    }

    #[test]
    fn tween_replacement_and_retween_from_current_value() {
        let node = single_node();
        let mut animator = HudAnimator::new();
        animator
            .tween(node, HudProperty::OffsetX, 10.0, 1.0, Easing::Linear)
            .unwrap();
        animator.update(0.5).unwrap();
        assert_close(animator.motion(node).offset[0], 5.0, 1e-6);

        animator
            .tween(node, HudProperty::OffsetX, 20.0, 1.0, Easing::Linear)
            .unwrap();
        assert_eq!(animator.active_count(), 1);
        assert_close(animator.motion(node).offset[0], 5.0, 1e-6);
        let replaced = animator.active_tween(node, HudProperty::OffsetX).unwrap();
        assert_eq!(replaced.from(), 5.0);
        assert_eq!(replaced.to(), 20.0);
        assert_eq!(replaced.elapsed(), 0.0);
        animator.update(0.5).unwrap();
        assert_close(animator.motion(node).offset[0], 12.5, 1e-6);
        animator.update(0.5).unwrap();
        assert_eq!(animator.motion(node).offset[0], 20.0);
        assert_eq!(animator.active_count(), 0);

        animator
            .tween(node, HudProperty::OffsetX, 0.0, 1.0, Easing::Linear)
            .unwrap();
        assert_eq!(
            animator
                .active_tween(node, HudProperty::OffsetX)
                .unwrap()
                .from(),
            20.0
        );
        animator.update(0.5).unwrap();
        assert_close(animator.motion(node).offset[0], 10.0, 1e-6);
        animator.update(0.5).unwrap();
        assert_eq!(animator.motion(node).offset[0], 0.0);
    }

    #[test]
    fn tween_zero_duration_is_immediate_and_invalid_inputs_rejected() {
        let node = single_node();
        let mut animator = HudAnimator::new();
        animator
            .tween(node, HudProperty::Opacity, 0.25, 0.0, Easing::Linear)
            .unwrap();
        assert_eq!(animator.motion(node).opacity, 0.25);
        assert_eq!(animator.active_count(), 0);

        animator
            .tween(node, HudProperty::OffsetX, 10.0, 1.0, Easing::Linear)
            .unwrap();
        assert_eq!(animator.active_count(), 1);
        animator
            .tween(node, HudProperty::OffsetX, 3.0, 0.0, Easing::Linear)
            .unwrap();
        assert_eq!(animator.motion(node).offset[0], 3.0);
        assert_eq!(animator.active_count(), 0);

        let before = animator.motion(node);
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.1] {
            match animator.tween(node, HudProperty::Opacity, 0.5, invalid, Easing::Linear) {
                Err(HudAnimError::InvalidDuration { value }) => {
                    assert_eq!(value.is_nan(), invalid.is_nan());
                    if !invalid.is_nan() {
                        assert_eq!(value, invalid);
                    }
                }
                other => panic!("expected InvalidDuration, got {other:?}"),
            }
            assert_eq!(animator.motion(node), before);
            assert_eq!(animator.active_count(), 0);
        }
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(
                animator.tween(node, HudProperty::Opacity, invalid, 1.0, Easing::Linear),
                Err(HudAnimError::NonFinite)
            );
            assert_eq!(animator.motion(node), before);
            assert_eq!(animator.active_count(), 0);
        }
    }

    #[test]
    fn update_validates_delta_time_without_mutation() {
        let node = single_node();
        let mut animator = HudAnimator::new();
        animator
            .tween(node, HudProperty::OffsetX, 10.0, 1.0, Easing::Linear)
            .unwrap();
        animator.update(0.25).unwrap();
        let before_motion = animator.motion(node);
        let before_elapsed = animator
            .active_tween(node, HudProperty::OffsetX)
            .unwrap()
            .elapsed();
        for invalid in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.001,
            0.500_001,
            1.0,
        ] {
            match animator.update(invalid) {
                Err(HudAnimError::InvalidDeltaTime { value }) => {
                    assert_eq!(value.is_nan(), invalid.is_nan());
                    if !invalid.is_nan() {
                        assert_eq!(value, invalid);
                    }
                }
                other => panic!("expected InvalidDeltaTime, got {other:?}"),
            }
            assert_eq!(animator.motion(node), before_motion);
            assert_eq!(animator.active_count(), 1);
            assert_eq!(
                animator
                    .active_tween(node, HudProperty::OffsetX)
                    .unwrap()
                    .elapsed(),
                before_elapsed
            );
        }
        animator.update(0.0).unwrap();
        assert_eq!(animator.motion(node), before_motion);
        animator.update(0.25).unwrap();
        assert_close(animator.motion(node).offset[0], 5.0, 1e-6);
        animator.update(MAX_DELTA_TIME).unwrap();
        assert_eq!(animator.motion(node).offset[0], 10.0);
        assert_eq!(animator.active_count(), 0);
    }

    #[test]
    fn sequence_runs_segments_in_order_with_zero_duration_and_finishes() {
        let node = single_node();
        let mut animator = HudAnimator::new();
        animator
            .sequence(
                node,
                HudProperty::OffsetX,
                &[
                    (10.0, 1.0, Easing::Linear),
                    (20.0, 0.5, Easing::Linear),
                    (5.0, 0.5, Easing::Linear),
                ],
            )
            .unwrap();
        assert_eq!(animator.active_count(), 1);
        animator.update(0.5).unwrap();
        assert_close(animator.motion(node).offset[0], 5.0, 1e-6);
        animator.update(0.5).unwrap();
        assert_eq!(animator.motion(node).offset[0], 10.0);
        assert_eq!(animator.active_count(), 1);
        animator.update(0.25).unwrap();
        assert_close(animator.motion(node).offset[0], 15.0, 1e-6);
        animator.update(0.25).unwrap();
        assert_eq!(animator.motion(node).offset[0], 20.0);
        assert_eq!(animator.active_count(), 1);
        animator.update(0.25).unwrap();
        assert_close(animator.motion(node).offset[0], 12.5, 1e-6);
        animator.update(0.25).unwrap();
        assert_eq!(animator.motion(node).offset[0], 5.0);
        assert_eq!(animator.active_count(), 0);

        // Middle zero-duration gap is applied when reached and time continues.
        animator
            .sequence(
                node,
                HudProperty::OffsetY,
                &[
                    (10.0, 0.25, Easing::Linear),
                    (99.0, 0.0, Easing::Linear),
                    (20.0, 0.25, Easing::Linear),
                ],
            )
            .unwrap();
        animator.update(0.5).unwrap();
        assert_eq!(animator.motion(node).offset[1], 20.0);
        assert_eq!(animator.active_count(), 0);

        // Leading zero-duration steps apply at call time.
        animator
            .sequence(
                node,
                HudProperty::Scale,
                &[(3.0, 0.0, Easing::Linear), (8.0, 1.0, Easing::Linear)],
            )
            .unwrap();
        assert_eq!(animator.motion(node).scale, 3.0);
        animator.update(0.5).unwrap();
        assert_close(animator.motion(node).scale, 5.5, 1e-6);
        animator.update(0.5).unwrap();
        assert_eq!(animator.motion(node).scale, 8.0);
        assert_eq!(animator.active_count(), 0);
    }

    #[test]
    fn sequence_all_zero_duration_completes_immediately_and_errors_are_atomic() {
        let node = single_node();
        let mut animator = HudAnimator::new();
        animator
            .sequence(
                node,
                HudProperty::Opacity,
                &[(0.5, 0.0, Easing::Linear), (0.25, 0.0, Easing::Step)],
            )
            .unwrap();
        assert_eq!(animator.motion(node).opacity, 0.25);
        assert_eq!(animator.active_count(), 0);

        animator
            .tween(node, HudProperty::OffsetX, 10.0, 1.0, Easing::Linear)
            .unwrap();
        animator.update(0.5).unwrap();
        let before = animator.motion(node);
        assert_eq!(
            animator.sequence(node, HudProperty::OffsetX, &[]),
            Err(HudAnimError::InvalidParameter {
                context: "empty sequence"
            })
        );
        let mut too_many = Vec::new();
        for _ in 0..=MAX_SEQUENCE_STEPS {
            too_many.push((1.0, 1.0, Easing::Linear));
        }
        assert_eq!(
            animator.sequence(node, HudProperty::OffsetX, &too_many),
            Err(HudAnimError::InvalidParameter {
                context: "sequence step limit exceeded"
            })
        );
        assert!(matches!(
            animator.sequence(
                node,
                HudProperty::OffsetX,
                &[(1.0, f32::NAN, Easing::Linear)]
            ),
            Err(HudAnimError::InvalidDuration { value }) if value.is_nan()
        ));
        assert_eq!(
            animator.sequence(node, HudProperty::OffsetX, &[(1.0, -1.0, Easing::Linear)]),
            Err(HudAnimError::InvalidDuration { value: -1.0 })
        );
        assert_eq!(
            animator.sequence(
                node,
                HudProperty::OffsetX,
                &[(f32::INFINITY, 1.0, Easing::Linear)]
            ),
            Err(HudAnimError::NonFinite)
        );
        assert_eq!(animator.motion(node), before);
        assert_eq!(animator.active_count(), 1);
        assert!(animator.active_tween(node, HudProperty::OffsetX).is_some());
    }

    #[test]
    fn spring_converges_to_target_and_validates_parameters() {
        let node = single_node();
        let mut animator = HudAnimator::new();
        animator
            .spring(node, HudProperty::OffsetX, 10.0, 100.0, 20.0)
            .unwrap();
        assert_eq!(animator.active_count(), 1);
        let mut completed_at = None;
        for frame in 0..600 {
            animator.update(1.0 / 60.0).unwrap();
            let motion = animator.motion(node);
            assert!(motion.offset[0].is_finite());
            assert!(motion.validate().is_ok());
            if animator.active_count() == 0 {
                completed_at = Some(frame);
                break;
            }
        }
        assert!(
            completed_at.is_some(),
            "spring should converge within 10 seconds"
        );
        assert_eq!(animator.motion(node).offset[0], 10.0);
        assert_eq!(animator.active_count(), 0);
        // Further updates are no-ops after completion.
        animator.update(0.1).unwrap();
        assert_eq!(animator.motion(node).offset[0], 10.0);

        // Already at target completes immediately.
        animator
            .spring(node, HudProperty::OffsetY, 0.0, 100.0, 20.0)
            .unwrap();
        assert_eq!(animator.active_count(), 0);
        assert_eq!(animator.motion(node).offset[1], 0.0);

        let before = animator.motion(node);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(
                animator.spring(node, HudProperty::OffsetX, 1.0, bad, 10.0),
                Err(HudAnimError::NonFinite)
            );
            assert_eq!(
                animator.spring(node, HudProperty::OffsetX, 1.0, 10.0, bad),
                Err(HudAnimError::NonFinite)
            );
            assert_eq!(
                animator.spring(node, HudProperty::OffsetX, bad, 10.0, 10.0),
                Err(HudAnimError::NonFinite)
            );
        }
        for bad in [0.0, -1.0, MAX_SPRING_STIFFNESS + 0.5] {
            assert_eq!(
                animator.spring(node, HudProperty::OffsetX, 1.0, bad, 10.0),
                Err(HudAnimError::InvalidParameter {
                    context: "spring stiffness"
                })
            );
        }
        for bad in [0.0, -1.0, MAX_SPRING_DAMPING + 0.5] {
            assert_eq!(
                animator.spring(node, HudProperty::OffsetX, 1.0, 10.0, bad),
                Err(HudAnimError::InvalidParameter {
                    context: "spring damping"
                })
            );
        }
        assert_eq!(animator.motion(node), before);
        assert_eq!(animator.active_count(), 0);
    }

    #[test]
    fn spring_is_deterministic_across_dt_partitions_and_accumulates_residual() {
        let node = single_node();
        let mut whole = HudAnimator::new();
        let mut split = HudAnimator::new();
        whole
            .spring(node, HudProperty::OffsetX, 10.0, 100.0, 20.0)
            .unwrap();
        split
            .spring(node, HudProperty::OffsetX, 10.0, 100.0, 20.0)
            .unwrap();
        whole.update(0.5).unwrap();
        for _ in 0..5 {
            split.update(0.1).unwrap();
        }
        assert_eq!(whole.motion(node), split.motion(node));
        assert!(whole.motion(node).offset[0] > 0.0);

        // Sub-step residual accumulates across small updates.
        let mut residual_single = HudAnimator::new();
        let mut residual_split = HudAnimator::new();
        residual_single
            .spring(node, HudProperty::OffsetY, 5.0, 100.0, 20.0)
            .unwrap();
        residual_split
            .spring(node, HudProperty::OffsetY, 5.0, 100.0, 20.0)
            .unwrap();
        residual_single.update(0.004).unwrap();
        assert_eq!(residual_single.motion(node).offset[1], 0.0);
        residual_single.update(0.004).unwrap();
        assert_eq!(residual_single.motion(node).offset[1], 0.0);
        residual_single.update(0.004).unwrap();
        assert!(residual_single.motion(node).offset[1] > 0.0);
        residual_split.update(0.012).unwrap();
        assert_eq!(
            residual_single.motion(node).offset[1],
            residual_split.motion(node).offset[1]
        );
    }

    #[test]
    fn pause_resume_and_spring_pause() {
        let node = single_node();
        let mut animator = HudAnimator::new();
        animator
            .tween(node, HudProperty::OffsetX, 10.0, 1.0, Easing::Linear)
            .unwrap();
        animator
            .spring(node, HudProperty::OffsetY, 10.0, 100.0, 20.0)
            .unwrap();
        animator.update(0.25).unwrap();
        let paused_motion = animator.motion(node);
        assert!(paused_motion.offset[0] > 0.0);
        assert!(paused_motion.offset[1] > 0.0);
        animator.pause();
        assert!(animator.is_paused());
        animator.update(0.25).unwrap();
        assert_eq!(animator.motion(node), paused_motion);
        assert!(matches!(
            animator.update(f32::NAN),
            Err(HudAnimError::InvalidDeltaTime { value }) if value.is_nan()
        ));
        assert_eq!(
            animator.update(1.0),
            Err(HudAnimError::InvalidDeltaTime { value: 1.0 })
        );
        assert_eq!(animator.motion(node), paused_motion);
        animator.resume();
        assert!(!animator.is_paused());
        animator.update(0.25).unwrap();
        assert_close(animator.motion(node).offset[0], 5.0, 1e-6);
        assert!(animator.motion(node).offset[1] > paused_motion.offset[1]);
        animator.update(0.5).unwrap();
        assert_eq!(animator.motion(node).offset[0], 10.0);
        assert!(animator.active_tween(node, HudProperty::OffsetX).is_none());
    }

    #[test]
    fn clear_property_reset_node_and_clear() {
        let (_, nodes) = tree_with_nodes(2);
        let (node_a, node_b) = (nodes[0], nodes[1]);
        let mut animator = HudAnimator::new();
        animator
            .tween(node_a, HudProperty::Opacity, 0.0, 1.0, Easing::Linear)
            .unwrap();
        animator
            .tween(node_a, HudProperty::OffsetX, 10.0, 1.0, Easing::Linear)
            .unwrap();
        animator
            .tween(node_b, HudProperty::Scale, 2.0, 1.0, Easing::Linear)
            .unwrap();
        animator.update(0.5).unwrap();
        assert_eq!(animator.active_count(), 3);

        animator.clear_property(node_a, HudProperty::OffsetX);
        assert_eq!(animator.active_count(), 2);
        assert_eq!(animator.motion(node_a).offset[0], 0.0);
        assert_close(animator.motion(node_a).opacity, 0.5, 1e-6);
        // Clearing an untracked property is harmless.
        animator.clear_property(node_a, HudProperty::OffsetY);

        animator.pause();
        animator.reset_node(node_a);
        assert_eq!(animator.active_count(), 1);
        assert_eq!(animator.motion(node_a), HudMotion::default());
        assert!(animator.is_paused());
        animator.update(0.0).unwrap();

        animator.clear();
        assert_eq!(animator.active_count(), 0);
        assert_eq!(animator.motion(node_a), HudMotion::default());
        assert_eq!(animator.motion(node_b), HudMotion::default());
        assert!(!animator.is_paused());
        assert!(!animator.is_animating());
        animator.reset_node(node_b);
        animator.clear_property(node_b, HudProperty::Scale);
    }

    #[test]
    fn bindings_apply_text_number_bool_and_missing_is_noop() {
        let (mut tree, nodes) = tree_with_nodes(5);
        let (text_node, score_node, ratio_node, visible_node, missing_node) =
            (nodes[0], nodes[1], nodes[2], nodes[3], nodes[4]);
        let mut data = HudData::new();
        assert!(data.is_empty());
        data.set_text("label", "Health").unwrap();
        data.set_number("score", 7.0).unwrap();
        data.set_number("ratio", 1.5).unwrap();
        data.set_bool("visible", false).unwrap();
        assert_eq!(data.len(), 4);
        assert_eq!(data.get("score"), Some(&HudValue::Number(7.0)));
        assert_eq!(data.get("missing"), None);

        let mut binder = HudBinder::new();
        binder
            .bind(text_node, "label", HudBindingKind::Text)
            .unwrap();
        binder
            .bind(score_node, "score", HudBindingKind::Text)
            .unwrap();
        binder
            .bind(ratio_node, "ratio", HudBindingKind::Text)
            .unwrap();
        binder
            .bind(visible_node, "visible", HudBindingKind::Visible)
            .unwrap();
        binder
            .bind(missing_node, "missing", HudBindingKind::Text)
            .unwrap();
        assert_eq!(binder.len(), 5);
        assert!(!binder.is_empty());
        assert_eq!(binder.iter().count(), 5);
        binder.apply(&mut tree, &data).unwrap();

        assert_eq!(tree.node(text_node).unwrap().text(), Some("Health"));
        assert_eq!(tree.node(score_node).unwrap().text(), Some("7"));
        assert_eq!(tree.node(ratio_node).unwrap().text(), Some("1.5"));
        assert!(!tree.node(visible_node).unwrap().visible());
        assert_eq!(tree.node(missing_node).unwrap().text(), Some("node-4"));

        // Duplicate idempotent bind and replacement of existing node/kind.
        binder
            .bind(text_node, "label", HudBindingKind::Text)
            .unwrap();
        assert_eq!(binder.len(), 5);
        binder
            .bind(text_node, "score", HudBindingKind::Text)
            .unwrap();
        assert_eq!(binder.len(), 5);
        binder.apply(&mut tree, &data).unwrap();
        assert_eq!(tree.node(text_node).unwrap().text(), Some("7"));

        // Missing visible key leaves visibility unchanged.
        data.remove("visible");
        assert!(data.get("visible").is_none());
        data.set_bool("visible", true).unwrap();
        binder.apply(&mut tree, &data).unwrap();
        assert!(tree.node(visible_node).unwrap().visible());
        let len_before = data.len();
        data.clear();
        assert_eq!(data.len(), 0);
        assert_eq!(len_before, 4);
    }

    #[test]
    fn bindings_reject_type_mismatch_and_are_transactional() {
        let (mut tree, nodes) = tree_with_nodes(3);
        let (text_node, visible_node, other_node) = (nodes[0], nodes[1], nodes[2]);
        let mut data = HudData::new();
        data.set_text("label", "New").unwrap();
        data.set_bool("flag", true).unwrap();
        data.set_number("count", 3.0).unwrap();

        let mut binder = HudBinder::new();
        binder
            .bind(other_node, "count", HudBindingKind::Text)
            .unwrap();
        binder
            .bind(visible_node, "count", HudBindingKind::Visible)
            .unwrap();
        assert_eq!(
            binder.apply(&mut tree, &data),
            Err(HudAnimError::BindingTypeMismatch {
                node: visible_node,
                key: "count".to_owned(),
                expected: "bool",
            })
        );
        assert_eq!(tree.node(other_node).unwrap().text(), Some("node-2"));
        assert!(tree.node(visible_node).unwrap().visible());

        let mut binder = HudBinder::new();
        binder
            .bind(text_node, "label", HudBindingKind::Text)
            .unwrap();
        binder
            .bind(other_node, "flag", HudBindingKind::Text)
            .unwrap();
        assert_eq!(
            binder.apply(&mut tree, &data),
            Err(HudAnimError::BindingTypeMismatch {
                node: other_node,
                key: "flag".to_owned(),
                expected: "text or number",
            })
        );
        assert_eq!(tree.node(text_node).unwrap().text(), Some("node-0"));
    }

    #[test]
    fn bindings_map_unknown_and_stale_nodes_without_partial_mutation() {
        let (mut tree, nodes) = tree_with_nodes(2);
        let (first, second) = (nodes[0], nodes[1]);
        let mut data = HudData::new();
        data.set_text("label", "Updated").unwrap();

        let mut binder = HudBinder::new();
        binder.bind(first, "label", HudBindingKind::Text).unwrap();
        binder.bind(second, "label", HudBindingKind::Text).unwrap();
        tree.remove_node(second).unwrap();
        assert_eq!(
            binder.apply(&mut tree, &data),
            Err(HudAnimError::UnknownNode(second))
        );
        assert_eq!(tree.node(first).unwrap().text(), Some("node-0"));

        let mut empty_tree = HudTree::new();
        let mut unknown_binder = HudBinder::new();
        unknown_binder
            .bind(first, "label", HudBindingKind::Text)
            .unwrap();
        assert_eq!(
            unknown_binder.apply(&mut empty_tree, &data),
            Err(HudAnimError::UnknownNode(first))
        );

        assert_eq!(
            binder.bind(first, "", HudBindingKind::Text),
            Err(HudAnimError::InvalidParameter {
                context: "empty data key"
            })
        );
        let long_key = "k".repeat(MAX_DATA_KEY_BYTES + 1);
        assert_eq!(
            binder.bind(first, &long_key, HudBindingKind::Text),
            Err(HudAnimError::DataKeyTooLong {
                len: MAX_DATA_KEY_BYTES + 1,
                limit: MAX_DATA_KEY_BYTES,
            })
        );
    }

    #[test]
    fn data_limits_and_validation() {
        let mut data = HudData::new();
        assert_eq!(
            data.set_text("", "x"),
            Err(HudAnimError::InvalidParameter {
                context: "empty data key"
            })
        );
        let long_key = "k".repeat(MAX_DATA_KEY_BYTES + 1);
        assert_eq!(
            data.set_bool(&long_key, true),
            Err(HudAnimError::DataKeyTooLong {
                len: MAX_DATA_KEY_BYTES + 1,
                limit: MAX_DATA_KEY_BYTES,
            })
        );
        let long_text = "x".repeat(MAX_DATA_TEXT_BYTES + 1);
        assert_eq!(
            data.set_text("long", long_text.clone()),
            Err(HudAnimError::DataTextTooLong {
                len: MAX_DATA_TEXT_BYTES + 1,
                limit: MAX_DATA_TEXT_BYTES,
            })
        );
        assert_eq!(
            data.set("long", HudValue::Text(long_text)),
            Err(HudAnimError::DataTextTooLong {
                len: MAX_DATA_TEXT_BYTES + 1,
                limit: MAX_DATA_TEXT_BYTES,
            })
        );
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(data.set_number("n", invalid), Err(HudAnimError::NonFinite));
            assert_eq!(
                data.set("n", HudValue::Number(invalid)),
                Err(HudAnimError::NonFinite)
            );
            assert_eq!(HudValue::number(invalid), Err(HudAnimError::NonFinite));
        }
        assert_eq!(HudValue::number(1.0), Ok(HudValue::Number(1.0)));
        assert!(data.is_empty());

        // Exact limit accepted, one over rejected without changing the map.
        let max_text = "y".repeat(MAX_DATA_TEXT_BYTES);
        data.set_text("max", max_text).unwrap();
        for index in 0..MAX_DATA_KEYS - 1 {
            data.set_bool(&format!("key-{index}"), index % 2 == 0)
                .unwrap();
        }
        assert_eq!(data.len(), MAX_DATA_KEYS);
        assert_eq!(
            data.set_bool("overflow", true),
            Err(HudAnimError::TooManyDataKeys {
                count: MAX_DATA_KEYS + 1,
                limit: MAX_DATA_KEYS,
            })
        );
        assert_eq!(data.len(), MAX_DATA_KEYS);
        // Replacing an existing key at the limit succeeds.
        data.set_bool("overflow", true).unwrap_err();
        data.set_bool("key-0", false).unwrap();
        assert_eq!(data.get("key-0"), Some(&HudValue::Bool(false)));
        assert_eq!(data.remove("key-0"), Some(HudValue::Bool(false)));
        assert_eq!(data.get("key-0"), None);
        assert_eq!(data.len(), MAX_DATA_KEYS - 1);
    }

    #[test]
    fn binder_limit_is_enforced() {
        let (_, nodes) = tree_with_nodes(MAX_BINDINGS / 2 + 1);
        let mut binder = HudBinder::new();
        for node in &nodes[..MAX_BINDINGS / 2] {
            binder.bind(*node, "key", HudBindingKind::Text).unwrap();
            binder.bind(*node, "key", HudBindingKind::Visible).unwrap();
        }
        assert_eq!(binder.len(), MAX_BINDINGS);
        let overflow_node = nodes[MAX_BINDINGS / 2];
        assert_eq!(
            binder.bind(overflow_node, "extra", HudBindingKind::Text),
            Err(HudAnimError::TooManyBindings {
                count: MAX_BINDINGS + 1,
                limit: MAX_BINDINGS,
            })
        );
        assert_eq!(binder.len(), MAX_BINDINGS);
        // Replacing an existing binding at the limit still succeeds.
        binder
            .bind(nodes[0], "replacement", HudBindingKind::Text)
            .unwrap();
        assert_eq!(binder.len(), MAX_BINDINGS);
    }

    #[test]
    fn animator_node_limit_is_enforced() {
        let (_, nodes) = tree_with_nodes(MAX_ANIMATED_NODES + 1);
        let mut animator = HudAnimator::new();
        for node in &nodes[..MAX_ANIMATED_NODES] {
            animator
                .tween(*node, HudProperty::Opacity, 0.5, 1.0, Easing::Linear)
                .unwrap();
        }
        assert_eq!(animator.active_count(), MAX_ANIMATED_NODES);
        assert_eq!(
            animator.tween(
                nodes[MAX_ANIMATED_NODES],
                HudProperty::Opacity,
                0.5,
                1.0,
                Easing::Linear,
            ),
            Err(HudAnimError::TooManyAnimations {
                count: MAX_ANIMATED_NODES + 1,
                limit: MAX_ANIMATED_NODES,
            })
        );
        // Existing nodes can still animate all their properties.
        animator
            .tween(nodes[0], HudProperty::Scale, 2.0, 1.0, Easing::Linear)
            .unwrap();
        assert_eq!(animator.active_count(), MAX_ANIMATED_NODES + 1);
    }

    #[test]
    fn apply_motion_translates_scales_around_center_and_exposes_opacity() {
        let node = single_node();
        let style = HudStyle {
            background: Some(Color::rgb(1, 2, 3)),
            padding: 2.0,
            ..HudStyle::default()
        };
        let placement = HudPlacement {
            node,
            rect: Rect::from_pos_size(Vec2::new(10.0, 20.0), Vec2::new(20.0, 20.0)).unwrap(),
            text: Some("hp".to_owned()),
            style,
            z: 4,
        };
        let default_motion = HudMotion::default();
        let unchanged = apply_motion(&placement, &default_motion).unwrap();
        assert_eq!(unchanged.placement, placement);
        assert_eq!(unchanged.opacity, 1.0);

        let mut motion = HudMotion::default();
        motion.set(HudProperty::Opacity, 0.5).unwrap();
        motion.set(HudProperty::OffsetX, 3.0).unwrap();
        motion.set(HudProperty::OffsetY, -4.0).unwrap();
        motion.set(HudProperty::Scale, 2.0).unwrap();
        let animated = apply_motion(&placement, &motion).unwrap();
        assert_eq!(animated.opacity, 0.5);
        assert_eq!(animated.placement.node, node);
        assert_eq!(animated.placement.text.as_deref(), Some("hp"));
        assert_eq!(animated.placement.style, style);
        assert_eq!(animated.placement.z, 4);
        // Center (20, 30), scale x2 -> [0, 10]..[40, 50], offset (3, -4).
        assert_close(animated.placement.rect.min.x, 3.0, 1e-5);
        assert_close(animated.placement.rect.min.y, 6.0, 1e-5);
        assert_close(animated.placement.rect.max.x, 43.0, 1e-5);
        assert_close(animated.placement.rect.max.y, 46.0, 1e-5);
        assert_eq!(
            animated.placement.rect,
            motion_rect(placement.rect, &motion).unwrap()
        );

        // Zero-size rect remains valid and zero-size after scaling.
        let empty_rect = Rect::from_pos_size(Vec2::new(5.0, 5.0), Vec2::ZERO).unwrap();
        let scaled = motion_rect(
            empty_rect,
            &HudMotion {
                opacity: 1.0,
                offset: [1.0, 2.0],
                scale: 2.0,
            },
        )
        .unwrap();
        assert_eq!(scaled.min, Vec2::new(6.0, 7.0));
        assert_eq!(scaled.max, Vec2::new(6.0, 7.0));

        let nan_motion = HudMotion {
            opacity: f32::NAN,
            ..HudMotion::default()
        };
        assert_eq!(
            apply_motion(&placement, &nan_motion),
            Err(HudAnimError::NonFinite)
        );
        let inf_motion = HudMotion {
            offset: [0.0, f32::INFINITY],
            ..HudMotion::default()
        };
        assert_eq!(
            motion_rect(placement.rect, &inf_motion),
            Err(HudAnimError::NonFinite)
        );
        let negative_scale = HudMotion {
            scale: -2.0,
            ..HudMotion::default()
        };
        assert_eq!(
            apply_motion(&placement, &negative_scale),
            Err(HudAnimError::InvalidParameter {
                context: "motion scale"
            })
        );
        let zero_scale = HudMotion {
            scale: 0.0,
            ..HudMotion::default()
        };
        assert!(apply_motion(&placement, &zero_scale).is_err());

        let bad_rect = Rect {
            min: Vec2::new(10.0, 10.0),
            max: Vec2::new(5.0, 20.0),
        };
        assert!(matches!(
            motion_rect(bad_rect, &default_motion),
            Err(HudAnimError::Ui(UiError::InvalidGeometry { .. }))
        ));
    }

    #[test]
    fn error_display_source_and_conversions() {
        let node = single_node();
        let cases: [(HudAnimError, bool); 11] = [
            (HudAnimError::NonFinite, false),
            (HudAnimError::InvalidDeltaTime { value: 1.0 }, false),
            (HudAnimError::InvalidDuration { value: -1.0 }, false),
            (
                HudAnimError::InvalidParameter {
                    context: "motion scale",
                },
                false,
            ),
            (
                HudAnimError::TooManyAnimations { count: 5, limit: 4 },
                false,
            ),
            (HudAnimError::UnknownNode(node), false),
            (
                HudAnimError::BindingTypeMismatch {
                    node,
                    key: "score".to_owned(),
                    expected: "bool",
                },
                false,
            ),
            (HudAnimError::NumericOverflow, false),
            (HudAnimError::TooManyDataKeys { count: 2, limit: 1 }, false),
            (HudAnimError::TooManyBindings { count: 2, limit: 1 }, false),
            (HudAnimError::DataKeyTooLong { len: 2, limit: 1 }, false),
        ];
        for (error, has_source) in cases {
            let text = error.to_string();
            assert!(!text.is_empty());
            assert_eq!(error.source().is_some(), has_source);
            let dynamic: &dyn Error = &error;
            assert_eq!(dynamic.to_string(), text);
        }
        let hud_error = HudAnimError::from(HudError::InvalidLayout);
        assert!(hud_error.to_string().contains("HUD animation tree error"));
        assert!(hud_error.source().is_some());
        assert_eq!(
            HudAnimError::from(HudError::UnknownNode(node)),
            HudAnimError::UnknownNode(node)
        );
        assert_eq!(
            HudAnimError::from(HudError::StaleNode(node)),
            HudAnimError::UnknownNode(node)
        );
        let ui_error = HudAnimError::from(UiError::NonFiniteValue { context: "rect" });
        assert!(ui_error.source().is_some());
        assert!(ui_error.to_string().contains("HUD animation UI error"));
        let text_error = HudAnimError::DataTextTooLong { len: 9, limit: 4 };
        assert!(text_error.to_string().contains("9 bytes"));
    }

    #[test]
    fn animator_is_deterministic_for_identical_inputs() {
        let (_, nodes) = tree_with_nodes(2);
        let (node_a, node_b) = (nodes[0], nodes[1]);
        let mut first = HudAnimator::new();
        let mut second = HudAnimator::new();
        for animator in [&mut first, &mut second] {
            animator
                .tween(
                    node_a,
                    HudProperty::Opacity,
                    0.0,
                    0.75,
                    Easing::EaseInOutQuad,
                )
                .unwrap();
            animator
                .sequence(
                    node_a,
                    HudProperty::OffsetX,
                    &[(10.0, 0.4, Easing::Linear), (20.0, 0.6, Easing::Smoothstep)],
                )
                .unwrap();
            animator
                .spring(node_b, HudProperty::OffsetY, -5.0, 120.0, 18.0)
                .unwrap();
            animator
                .tween(node_b, HudProperty::Scale, 1.5, 0.5, Easing::EaseOutQuad)
                .unwrap();
        }
        for _ in 0..40 {
            first.update(0.05).unwrap();
            second.update(0.05).unwrap();
            assert_eq!(first.motion(node_a), second.motion(node_a));
            assert_eq!(first.motion(node_b), second.motion(node_b));
            assert_eq!(first.active_count(), second.active_count());
        }
        assert_eq!(first, second);
        assert_eq!(first.motion(node_a).opacity, 0.0);
        assert_eq!(first.motion(node_a).offset[0], 20.0);
    }

    #[test]
    fn zero_duration_non_default_tweens_respect_motion_node_limit() {
        let (_, ids) = tree_with_nodes(MAX_ANIMATED_NODES + 2);
        let mut animator = HudAnimator::new();
        for node in ids.iter().take(MAX_ANIMATED_NODES).copied() {
            animator
                .tween(node, HudProperty::Opacity, 0.5, 0.0, Easing::Linear)
                .unwrap();
        }
        assert_eq!(animator.active_count(), 0);

        let before = animator.clone();
        let extra = ids[MAX_ANIMATED_NODES];
        let err = animator
            .tween(extra, HudProperty::OffsetX, 10.0, 0.0, Easing::Linear)
            .unwrap_err();
        assert!(matches!(
            err,
            HudAnimError::TooManyAnimations {
                limit: MAX_ANIMATED_NODES,
                ..
            }
        ));
        // Failed call must not partially mutate state.
        assert_eq!(animator, before);
        assert_eq!(animator.motion(extra), HudMotion::default());
        assert_eq!(animator.motion(ids[0]).opacity, 0.5);
    }

    #[test]
    fn sequence_boundary_keeps_normalized_target() {
        let node = single_node();
        let mut animator = HudAnimator::new();
        animator
            .sequence(
                node,
                HudProperty::Opacity,
                &[(2.0, 0.1, Easing::Linear), (0.5, 0.1, Easing::Linear)],
            )
            .unwrap();
        // Crossing first segment boundary should keep normalized opacity (clamped to 1.0).
        animator.update(0.1).unwrap();
        let motion = animator.motion(node);
        assert_eq!(motion.opacity, 1.0);
        animator.update(0.1).unwrap();
        assert_eq!(animator.motion(node).opacity, 0.5);
    }

    #[test]
    fn sequence_float_boundary_does_not_overflow() {
        let node = single_node();
        let mut animator = HudAnimator::new();
        animator
            .sequence(
                node,
                HudProperty::OffsetX,
                &[
                    (1.0, 0.1, Easing::Linear),
                    (2.0, 0.1, Easing::Linear),
                    (3.0, 0.1, Easing::Linear),
                ],
            )
            .unwrap();
        // Accumulate float steps around a segment boundary.
        for _ in 0..3 {
            animator.update(0.1).unwrap();
        }
        // At/after first boundary this must continue deterministically (no NumericOverflow).
        assert!(animator.motion(node).offset[0].is_finite());
        animator.update(0.1).unwrap();
        animator.update(0.1).unwrap();
        animator.update(0.1).unwrap();
        assert_eq!(animator.motion(node).offset[0], 3.0);
        assert_eq!(animator.active_count(), 0);
    }

    #[test]
    fn rejects_huge_duration_and_invalid_dt_boundaries() {
        let node = single_node();
        let mut animator = HudAnimator::new();

        let err = animator
            .tween(
                node,
                HudProperty::Opacity,
                0.0,
                MAX_DURATION_SECONDS + 1.0,
                Easing::Linear,
            )
            .unwrap_err();
        assert!(matches!(err, HudAnimError::InvalidDuration { .. }));
        assert_eq!(animator.active_count(), 0);

        let err = animator
            .sequence(
                node,
                HudProperty::OffsetX,
                &[(10.0, f32::INFINITY, Easing::Linear)],
            )
            .unwrap_err();
        assert!(matches!(err, HudAnimError::InvalidDuration { .. }));

        animator
            .tween(node, HudProperty::Opacity, 0.0, 1.0, Easing::Linear)
            .unwrap();
        let before = animator.motion(node);
        for bad in [f32::NAN, f32::INFINITY, -0.001, MAX_DELTA_TIME + 0.001] {
            let err = animator.update(bad).unwrap_err();
            assert!(matches!(err, HudAnimError::InvalidDeltaTime { .. }));
            assert_eq!(animator.motion(node), before);
            assert_eq!(animator.active_count(), 1);
        }

        animator.update(0.0).unwrap();
        assert_eq!(animator.motion(node), before);
        animator.pause();
        animator.update(0.25).unwrap();
        assert_eq!(animator.motion(node), before);
        animator.resume();
        animator.update(0.5).unwrap();
        animator.update(0.5).unwrap();
        assert_eq!(animator.active_count(), 0);
        assert_close(animator.motion(node).opacity, 0.0, 0.0001);
    }

    #[test]
    fn hud_anim_benchmark_smoke_deterministic() {
        fn fold_bits(acc: u64, value: f32) -> u64 {
            let bits = u64::from(value.to_bits());
            acc.wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(bits ^ (bits.rotate_left(17)))
        }

        let (_tree, ids) = tree_with_nodes(64);
        let mut a = HudAnimator::new();
        let mut b = HudAnimator::new();
        for (index, node) in ids.iter().copied().enumerate() {
            let target = index as f32;
            a.tween(node, HudProperty::OffsetX, target, 0.5, Easing::Linear)
                .unwrap();
            b.tween(node, HudProperty::OffsetX, target, 0.5, Easing::Linear)
                .unwrap();
        }
        let mut fold_a = 0u64;
        let mut fold_b = 0u64;
        for _ in 0..64 {
            a.update(1.0 / 128.0).unwrap();
            b.update(1.0 / 128.0).unwrap();
            for node in &ids {
                let ma = a.motion(*node);
                let mb = b.motion(*node);
                assert_eq!(ma, mb);
                fold_a = fold_bits(fold_a, ma.offset[0]);
                fold_b = fold_bits(fold_b, mb.offset[0]);
                fold_a = fold_bits(fold_a, ma.opacity);
                fold_b = fold_bits(fold_b, mb.opacity);
                fold_a = fold_bits(fold_a, ma.scale);
                fold_b = fold_bits(fold_b, mb.scale);
            }
        }
        for (index, node) in ids.iter().copied().enumerate() {
            assert_close(a.motion(node).offset[0], index as f32, 0.001);
        }
        assert_eq!(a.active_count(), 0);
        assert_eq!(b.active_count(), 0);
        assert_eq!(fold_a, fold_b);
        assert_ne!(fold_a, 0);
    }

    #[test]
    fn binder_apply_validates_unknown_node_even_when_key_missing() {
        let (mut tree, nodes) = tree_with_nodes(1);
        let known = nodes[0];
        let (_other_tree, other_ids) = tree_with_nodes(2);
        let missing = other_ids[1];
        let mut data = HudData::new();
        data.set_text("present", "ok").unwrap();

        let mut binder = HudBinder::new();
        binder.bind(known, "present", HudBindingKind::Text).unwrap();
        binder
            .bind(missing, "absent", HudBindingKind::Text)
            .unwrap();
        let before = tree.node(known).unwrap().text().map(str::to_owned);
        let err = binder.apply(&mut tree, &data).unwrap_err();
        assert_eq!(err, HudAnimError::UnknownNode(missing));
        assert_eq!(tree.node(known).unwrap().text(), before.as_deref());
    }

    #[test]
    fn binder_bind_rejects_invalid_key_and_missing_node_reports_unknown() {
        let (mut tree, ids) = tree_with_nodes(1);
        let node = ids[0];
        let mut binder = HudBinder::new();
        assert_eq!(
            binder.bind(node, "", HudBindingKind::Text),
            Err(HudAnimError::InvalidParameter {
                context: "empty data key"
            })
        );
        let long_key = "k".repeat(MAX_DATA_KEY_BYTES + 1);
        assert_eq!(
            binder.bind(node, &long_key, HudBindingKind::Text),
            Err(HudAnimError::DataKeyTooLong {
                len: MAX_DATA_KEY_BYTES + 1,
                limit: MAX_DATA_KEY_BYTES,
            })
        );
        assert_eq!(binder.len(), 0);

        let (_other_tree, other_ids) = tree_with_nodes(2);
        let missing = other_ids[1];
        binder
            .bind(missing, "missing", HudBindingKind::Visible)
            .unwrap();
        let mut data = HudData::new();
        data.set_bool("missing", true).unwrap();
        assert_eq!(
            binder.apply(&mut tree, &data),
            Err(HudAnimError::UnknownNode(missing))
        );
    }

    #[test]
    fn animator_limits_cover_sequence_and_spring_node_capacity() {
        let (_, nodes) = tree_with_nodes(MAX_ANIMATED_NODES + 1);
        let mut animator = HudAnimator::new();
        for node in &nodes[..MAX_ANIMATED_NODES] {
            animator
                .spring(*node, HudProperty::Scale, 2.0, 100.0, 10.0)
                .unwrap();
        }
        assert_eq!(animator.active_count(), MAX_ANIMATED_NODES);
        assert_eq!(
            animator.sequence(
                nodes[MAX_ANIMATED_NODES],
                HudProperty::Opacity,
                &[(0.5, 1.0, Easing::Linear)]
            ),
            Err(HudAnimError::TooManyAnimations {
                count: MAX_ANIMATED_NODES + 1,
                limit: MAX_ANIMATED_NODES,
            })
        );
        assert_eq!(
            animator.spring(
                nodes[MAX_ANIMATED_NODES],
                HudProperty::OffsetX,
                1.0,
                100.0,
                10.0
            ),
            Err(HudAnimError::TooManyAnimations {
                count: MAX_ANIMATED_NODES + 1,
                limit: MAX_ANIMATED_NODES,
            })
        );
        animator
            .sequence(
                nodes[0],
                HudProperty::OffsetX,
                &[(1.0, 0.0, Easing::Step), (2.0, 1.0, Easing::Linear)],
            )
            .unwrap();
        assert_eq!(animator.motion(nodes[0]).offset[0], 1.0);
        assert_eq!(animator.active_count(), MAX_ANIMATED_NODES + 1);
    }

    #[test]
    fn sequence_zero_duration_middle_step_applies_when_reached() {
        let node = single_node();
        let mut animator = HudAnimator::new();
        animator
            .sequence(
                node,
                HudProperty::OffsetX,
                &[
                    (10.0, 1.0, Easing::Linear),
                    (20.0, 0.0, Easing::Step),
                    (30.0, 1.0, Easing::Linear),
                ],
            )
            .unwrap();
        animator.update(0.5).unwrap();
        animator.update(0.5).unwrap();
        // First segment completed at boundary; next update applies the zero-duration
        // middle step and then advances into the following segment with remaining dt.
        animator.update(0.1).unwrap();
        assert_close(animator.motion(node).offset[0], 21.0, 1e-4);
        assert_eq!(animator.active_count(), 1);
        animator.update(0.4).unwrap();
        assert_close(animator.motion(node).offset[0], 25.0, 1e-4);
        animator.update(0.5).unwrap();
        assert_eq!(animator.motion(node).offset[0], 30.0);
        assert_eq!(animator.active_count(), 0);
    }

    #[test]
    fn motion_rect_and_apply_motion_reject_non_finite_rect() {
        let node = single_node();
        let placement = HudPlacement {
            node,
            rect: Rect::from_pos_size(Vec2::new(0.0, 0.0), Vec2::new(10.0, 10.0)).unwrap(),
            text: None,
            style: HudStyle::default(),
            z: 0,
        };
        let motion = HudMotion::default();
        let bad_rect = Rect {
            min: Vec2::new(f32::NAN, 0.0),
            max: Vec2::new(1.0, 1.0),
        };
        assert!(matches!(
            motion_rect(bad_rect, &motion),
            Err(HudAnimError::Ui(UiError::NonFiniteValue { .. }))
        ));
        let bad_placement = HudPlacement {
            rect: bad_rect,
            ..placement
        };
        assert!(matches!(
            apply_motion(&bad_placement, &motion),
            Err(HudAnimError::Ui(UiError::NonFiniteValue { .. }))
        ));
    }

    #[test]
    fn hud_data_set_replaces_existing_and_clear_property_unknown_node_is_noop() {
        let mut data = HudData::new();
        data.set("k", HudValue::Bool(true)).unwrap();
        assert_eq!(data.get("k"), Some(&HudValue::Bool(true)));
        data.set("k", HudValue::Number(3.0)).unwrap();
        assert_eq!(data.get("k"), Some(&HudValue::Number(3.0)));
        assert_eq!(data.len(), 1);
        data.set_number("k", 4.0).unwrap();
        assert_eq!(data.get("k"), Some(&HudValue::Number(4.0)));
        data.set_text("k", "txt").unwrap();
        assert_eq!(data.get("k"), Some(&HudValue::Text("txt".to_owned())));
        data.set_bool("k", false).unwrap();
        assert_eq!(data.get("k"), Some(&HudValue::Bool(false)));
        assert_eq!(data.len(), 1);

        let mut animator = HudAnimator::new();
        let (_other_tree, other_ids) = tree_with_nodes(1);
        let missing = other_ids[0];
        animator.clear_property(missing, HudProperty::Opacity);
        animator.reset_node(missing);
        assert_eq!(animator.motion(missing), HudMotion::default());
        assert_eq!(animator.active_count(), 0);
    }

    #[test]
    fn duration_and_delta_boundaries_are_enforced() {
        let node = single_node();
        let mut animator = HudAnimator::new();
        assert_eq!(
            animator.tween(node, HudProperty::Opacity, 0.0, -0.001, Easing::Linear),
            Err(HudAnimError::InvalidDuration { value: -0.001 })
        );
        assert_eq!(
            animator.tween(
                node,
                HudProperty::Opacity,
                0.0,
                MAX_DURATION_SECONDS + 1.0,
                Easing::Linear
            ),
            Err(HudAnimError::InvalidDuration {
                value: MAX_DURATION_SECONDS + 1.0
            })
        );
        assert!(matches!(
            animator.tween(
                node,
                HudProperty::Opacity,
                0.0,
                f32::INFINITY,
                Easing::Linear
            ),
            Err(HudAnimError::InvalidDuration { .. })
        ));

        animator
            .tween(
                node,
                HudProperty::Opacity,
                0.0,
                MAX_DURATION_SECONDS,
                Easing::Linear,
            )
            .unwrap();
        assert_eq!(animator.active_count(), 1);
        assert_eq!(animator.update(-0.0), Ok(()));
        assert_eq!(
            animator.update(-0.001),
            Err(HudAnimError::InvalidDeltaTime { value: -0.001 })
        );
        assert_eq!(
            animator.update(MAX_DELTA_TIME + 0.001),
            Err(HudAnimError::InvalidDeltaTime {
                value: MAX_DELTA_TIME + 0.001
            })
        );
        assert_eq!(animator.active_count(), 1);
    }

    #[test]
    fn library_source_has_no_forbidden_patterns() {
        let source = include_str!("ui_hud_anim.rs");
        let production = source
            .split_once("#[cfg(test)]")
            .map_or(source, |(before, _)| before);
        for pattern in ["unwrap(", "expect(", "panic!", "#[allow", "unsafe"] {
            assert!(
                !production.contains(pattern),
                "forbidden pattern {pattern} in library code"
            );
        }
    }
}
