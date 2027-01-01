//! Animation controller: state machine, crossfade, blend 1D, layers, events,
//! root motion, and sockets (T-075).
//!
//! This module builds the runtime animation authority on top of the immutable
//! clip format from [`crate::animation`] and the preallocated pose from
//! [`crate::skeleton`]. It is deliberately free of `Quaternion`, `Matrix4`,
//! wall-clock time, string lookups in the frame path, and heap allocation in
//! [`AnimationController::update`].
//!
//! # Model
//!
//! - **States**: a state is either one clip ([`StateSource::Clip`]) or a 1D
//!   blend tree ([`StateSource::Blend1D`]). Every state owns its own
//!   [`AnimationPlayer`] cursors, allocated once by
//!   [`AnimationController::new`].
//! - **Transitions**: evaluated after the current state has advanced, in
//!   declaration order (first match wins). Conditions read bool, float, and
//!   trigger parameters; a trigger is latched until the end of the current
//!   [`AnimationController::update`] call and is then cleared, so it lives for
//!   exactly one tick.
//! - **Crossfade**: a snapshot crossfade. When a transition starts, the
//!   currently displayed base pose is copied into a fixed-size buffer and the
//!   incoming state is blended in with [`Motor::nlerp`] over the transition
//!   duration. Because the snapshot is the displayed pose, interrupting a fade
//!   never produces a pop; because the source is frozen, an interrupted fade
//!   cannot double-advance a clip.
//! - **Blend 1D**: entries are sorted strictly increasing thresholds on one
//!   float parameter; two neighbouring poses are combined with
//!   [`Motor::blend`] (normalized dual-quaternion blend).
//! - **Layers**: an ordered list of masked pose contributions applied after the
//!   base layer. `Override` layers blend towards the layer pose; `Additive`
//!   layers compose a masked delta in joint-local space
//!   (`base_j * delta_j`, see `docs/ANIMATION_RESEARCH.md` §4.3).
//! - **Events**: clip [`EventMarker`]s crossed by the advancing player are
//!   pushed into a fixed-capacity ring buffer. The dispatch window is
//!   `(previous, next]`, so a marker fires exactly once per crossing and
//!   markers authored at `0.0` fire on the state's first tick and at every loop
//!   wrap. A reverse tick dispatches nothing, a ping-pong state dispatches on
//!   the forward leg only, and a tick that spans more than one loop cycle
//!   coalesces the extra cycles. Only base states dispatch markers: layers never
//!   emit events.
//! - **Root motion**: `InPlace` states never report a delta (the game code
//!   drives the entity). `Extract` states accumulate the per-tick root delta in
//!   skeleton space; a loop wrap adds the clip's per-cycle stride when
//!   unwrapping is enabled, so a baked walk ramp accumulates monotonically
//!   instead of cancelling at the wrap.
//! - **Sockets**: named attachment points resolved to a joint index at build
//!   time; sampling is `world[joint] * local` with no string lookup.
//!
//! # Determinism and real-time safety
//!
//! [`AnimationController::update`] performs no heap allocation: parameters use
//! fixed arrays, the event queue is a fixed ring, and the blend buffers are
//! fixed `[Motor; MAX_JOINTS]` arrays. The output depends only on the
//! parameters, the tick count, and the caller-supplied `dt` (fixed step).
//! All public entry points validate their inputs and return
//! [`ControllerError`]; a failed call leaves the controller and the pose
//! unmodified.

use std::fmt;

use crate::animation::{AnimationClip, AnimationError, AnimationPlayer, EventMarker, LoopMode};
use crate::ga::{GaError, Motor};
use crate::skeleton::{Pose, SkeletonAsset, SkeletonError, MAX_JOINTS};

/// Controller schema version.
pub const CONTROLLER_VERSION: u32 = 1;

/// Maximum number of base-layer states. Extendable limit, not an architectural
/// ceiling.
pub const MAX_STATES: usize = 512;

/// Maximum number of transitions.
pub const MAX_TRANSITIONS: usize = 2048;

/// Maximum number of mask layers applied on top of the base layer.
pub const MAX_LAYERS: usize = 32;

/// Maximum number of entries in one 1D blend tree.
pub const MAX_BLEND_ENTRIES: usize = 64;

/// Maximum number of boolean parameters.
pub const MAX_BOOL_PARAMS: usize = 128;

/// Maximum number of float parameters.
pub const MAX_FLOAT_PARAMS: usize = 128;

/// Maximum number of trigger parameters.
pub const MAX_TRIGGER_PARAMS: usize = 64;

/// Maximum number of queued controller events.
pub const MAX_EVENT_BUFFER: usize = 256;

/// Maximum number of sockets.
pub const MAX_SOCKETS: usize = 64;

/// Maximum state name length in Unicode scalar values.
pub const MAX_STATE_NAME_LEN: usize = 256;

/// Maximum socket name length in Unicode scalar values.
pub const MAX_SOCKET_NAME_LEN: usize = 256;

/// Conventional clip event id for a gameplay "hit" marker.
pub const EVENT_ID_HIT: u32 = 1;

/// Conventional clip event id for a footstep marker.
pub const EVENT_ID_FOOTSTEP: u32 = 2;

/// Synthetic previous time used when a state is entered.
///
/// Event windows are open on the left, so entry uses a time below zero: markers
/// authored exactly at `0.0` fire on the first tick of the state and then once
/// per cycle.
const ENTRY_PREVIOUS_TIME: f64 = -1.0;

/// Root motion policy of a [`State`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum RootMotionMode {
    /// Root translation is not extracted; the game code moves the entity.
    #[default]
    InPlace,
    /// Per-tick root deltas are accumulated and can be consumed by the caller.
    Extract,
}

/// Blend mode of a mask [`Layer`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum LayerBlend {
    /// Blend towards the layer pose with the masked weight.
    #[default]
    Override,
    /// Compose the masked layer pose as a joint-local delta over the base pose.
    ///
    /// The weighted delta is `nlerp(identity, pose, weight * mask)` composed on
    /// the base pose, so a zero weight leaves the base joint untouched.
    Additive,
}

/// Typed errors returned by controller construction and runtime calls.
#[derive(Clone, Debug, PartialEq)]
pub enum ControllerError {
    /// The configuration contains no states.
    EmptyStates,
    /// The configuration exceeds [`MAX_STATES`].
    TooManyStates {
        /// Supplied state count.
        count: usize,
    },
    /// A state name is empty or whitespace-only.
    StateNameEmpty {
        /// Zero-based state index.
        state: usize,
    },
    /// A state name exceeds [`MAX_STATE_NAME_LEN`] characters.
    StateNameTooLong {
        /// Zero-based state index.
        state: usize,
        /// Name length in Unicode scalar values.
        len: usize,
    },
    /// A state name contains a control character.
    InvalidStateName {
        /// Zero-based state index.
        state: usize,
    },
    /// Two states share a name.
    DuplicateStateName {
        /// Zero-based index of the duplicate state.
        state: usize,
        /// Zero-based index of the first state with that name.
        original: usize,
    },
    /// A state index (initial state, forced state, or player slot) is invalid.
    InvalidStateIndex {
        /// Offending state index.
        state: u16,
    },
    /// A state references a clip index outside the supplied clip slice.
    InvalidStateClip {
        /// Zero-based state index.
        state: usize,
        /// Offending clip index.
        clip: u16,
    },
    /// A state playback speed is not finite.
    InvalidStateSpeed {
        /// Zero-based state index.
        state: usize,
    },
    /// A 1D blend state has no entries.
    EmptyBlendEntries {
        /// Zero-based state index.
        state: usize,
    },
    /// A 1D blend state exceeds [`MAX_BLEND_ENTRIES`].
    TooManyBlendEntries {
        /// Zero-based state index.
        state: usize,
        /// Supplied entry count.
        count: usize,
    },
    /// A 1D blend threshold is non-finite or not strictly increasing.
    InvalidBlendThreshold {
        /// Zero-based state index.
        state: usize,
        /// Zero-based entry index.
        entry: usize,
    },
    /// The configuration exceeds [`MAX_TRANSITIONS`].
    TooManyTransitions {
        /// Supplied transition count.
        count: usize,
    },
    /// A transition references an unknown state or targets its own source.
    InvalidTransitionState {
        /// Zero-based transition index.
        index: usize,
    },
    /// A transition duration is negative or non-finite.
    InvalidTransitionDuration {
        /// Zero-based transition index.
        index: usize,
    },
    /// A transition condition or blend parameter has an out-of-range index, or
    /// an invalid threshold (non-finite, or `min > max` for a range).
    InvalidCondition {
        /// Zero-based transition or state index.
        index: usize,
    },
    /// The configuration exceeds [`MAX_LAYERS`].
    TooManyLayers {
        /// Supplied layer count.
        count: usize,
    },
    /// A layer references a clip index outside the supplied clip slice.
    InvalidLayerClip {
        /// Zero-based layer index.
        layer: usize,
        /// Offending clip index.
        clip: u16,
    },
    /// A layer weight is non-finite or outside `0..=1`.
    InvalidLayerWeight {
        /// Zero-based layer index.
        layer: usize,
    },
    /// A layer playback speed is not finite.
    InvalidLayerSpeed {
        /// Zero-based layer index.
        layer: usize,
    },
    /// A mask joint index is outside `0..MAX_JOINTS`.
    MaskJoint {
        /// Offending joint index.
        joint: u16,
    },
    /// A mask length exceeds [`MAX_JOINTS`].
    TooManyMaskJoints {
        /// Supplied joint count.
        count: usize,
    },
    /// A mask weight is non-finite or outside `0..=1`.
    MaskWeight {
        /// Joint index the weight belongs to.
        joint: u16,
    },
    /// The configuration exceeds [`MAX_SOCKETS`].
    TooManySockets {
        /// Supplied socket count.
        count: usize,
    },
    /// A socket name is empty or whitespace-only.
    SocketNameEmpty {
        /// Zero-based socket index.
        socket: usize,
    },
    /// A socket name exceeds [`MAX_SOCKET_NAME_LEN`] characters.
    SocketNameTooLong {
        /// Zero-based socket index.
        socket: usize,
        /// Name length in Unicode scalar values.
        len: usize,
    },
    /// A socket name contains a control character.
    InvalidSocketName {
        /// Zero-based socket index.
        socket: usize,
    },
    /// Two sockets share a name.
    DuplicateSocketName {
        /// Zero-based index of the duplicate socket.
        socket: usize,
        /// Zero-based index of the first socket with that name.
        original: usize,
    },
    /// A socket references a joint outside the skeleton.
    InvalidSocketJoint {
        /// Zero-based socket index.
        socket: usize,
        /// Offending joint index.
        joint: u16,
    },
    /// A socket local transform is not finite.
    InvalidSocketTransform {
        /// Zero-based socket index.
        socket: usize,
    },
    /// The configured root joint is outside the skeleton.
    InvalidRootJoint {
        /// Offending joint index.
        joint: u16,
    },
    /// The event ring capacity is zero or exceeds [`MAX_EVENT_BUFFER`].
    InvalidEventCapacity {
        /// Supplied capacity.
        capacity: usize,
    },
    /// A clip index used at runtime is missing from the supplied clip slice.
    MissingClip {
        /// Offending clip index.
        clip: u16,
    },
    /// A layer index is outside the configured layer list.
    InvalidLayerIndex {
        /// Offending layer index.
        index: u16,
    },
    /// A layer sync group index/reference is invalid.
    InvalidLayerSync {
        /// Zero-based layer index.
        layer: usize,
        /// Offending group index.
        group: u16,
    },
    /// A sync group configuration is invalid.
    InvalidSyncGroup {
        /// Zero-based group index.
        index: usize,
        /// Stable reason code.
        reason: &'static str,
    },
    /// A layer sync phase offset is invalid.
    InvalidLayerPhaseOffset {
        /// Zero-based layer index.
        layer: usize,
    },
    /// NLA configuration is invalid (empty/limit/bounds/order/weights).
    InvalidNla {
        /// Stable reason code.
        reason: &'static str,
    },
    /// A socket index passed to the sampling API is out of range.
    InvalidSocketIndex {
        /// Offending socket index.
        index: u16,
    },
    /// A boolean parameter index is out of range.
    BoolParamOutOfRange {
        /// Offending parameter index.
        param: u16,
    },
    /// A float parameter index is out of range.
    FloatParamOutOfRange {
        /// Offending parameter index.
        param: u16,
    },
    /// A trigger parameter index is out of range.
    TriggerParamOutOfRange {
        /// Offending parameter index.
        param: u16,
    },
    /// A runtime input (`dt`, speed, parameter value) is non-finite.
    NonFiniteInput,
    /// A buffer length does not match the controller, skeleton, or clip slice.
    LengthMismatch {
        /// Required length.
        expected: usize,
        /// Supplied length.
        actual: usize,
    },
    /// Underlying clip sampling or validation failed.
    Animation(AnimationError),
    /// Underlying skeleton operation failed.
    Skeleton(SkeletonError),
    /// Underlying geometric algebra operation failed.
    Ga(GaError),
}

// The message table is deliberately exhaustive and kept in one place so the
// whole error contract is visible together; splitting it would only scatter
// the variants.
impl fmt::Display for ControllerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyStates => f.write_str("animation controller requires at least one state"),
            Self::TooManyStates { count } => write!(f, "animation controller has {count} states; maximum is {MAX_STATES}"),
            Self::StateNameEmpty { state } => write!(f, "animation state {state} name must not be empty"),
            Self::StateNameTooLong { state, len } => write!(f, "animation state {state} name has {len} characters; maximum is {MAX_STATE_NAME_LEN}"),
            Self::InvalidStateName { state } => write!(f, "animation state {state} name contains control characters"),
            Self::DuplicateStateName { state, original } => write!(f, "animation state {state} duplicates state {original} name"),
            Self::InvalidStateIndex { state } => write!(f, "animation state index {state} is out of range"),
            Self::InvalidStateClip { state, clip } => write!(f, "animation state {state} references missing clip {clip}"),
            Self::InvalidStateSpeed { state } => write!(f, "animation state {state} speed must be finite"),
            Self::EmptyBlendEntries { state } => write!(f, "animation state {state} 1D blend has no entries"),
            Self::TooManyBlendEntries { state, count } => write!(f, "animation state {state} 1D blend has {count} entries; maximum is {MAX_BLEND_ENTRIES}"),
            Self::InvalidBlendThreshold { state, entry } => write!(f, "animation state {state} 1D blend entry {entry} has an invalid threshold"),
            Self::TooManyTransitions { count } => write!(f, "animation controller has {count} transitions; maximum is {MAX_TRANSITIONS}"),
            Self::InvalidTransitionState { index } => write!(f, "animation transition {index} references an invalid or identical state"),
            Self::InvalidTransitionDuration { index } => write!(f, "animation transition {index} duration must be finite and non-negative"),
            Self::InvalidCondition { index } => write!(f, "animation condition of element {index} has an invalid parameter or threshold"),
            Self::TooManyLayers { count } => write!(f, "animation controller has {count} layers; maximum is {MAX_LAYERS}"),
            Self::InvalidLayerClip { layer, clip } => write!(f, "animation layer {layer} references missing clip {clip}"),
            Self::InvalidLayerWeight { layer } => write!(f, "animation layer {layer} weight must be finite and inside 0..=1"),
            Self::InvalidLayerSpeed { layer } => write!(f, "animation layer {layer} speed must be finite"),
            Self::MaskJoint { joint } => write!(f, "animation layer mask joint {joint} is out of range"),
            Self::TooManyMaskJoints { count } => write!(f, "animation layer mask has {count} joints; maximum is {MAX_JOINTS}"),
            Self::MaskWeight { joint } => write!(f, "animation layer mask weight for joint {joint} must be finite and inside 0..=1"),
            Self::TooManySockets { count } => write!(f, "animation controller has {count} sockets; maximum is {MAX_SOCKETS}"),
            Self::SocketNameEmpty { socket } => write!(f, "animation socket {socket} name must not be empty"),
            Self::SocketNameTooLong { socket, len } => write!(f, "animation socket {socket} name has {len} characters; maximum is {MAX_SOCKET_NAME_LEN}"),
            Self::InvalidSocketName { socket } => write!(f, "animation socket {socket} name contains control characters"),
            Self::DuplicateSocketName { socket, original } => write!(f, "animation socket {socket} duplicates socket {original} name"),
            Self::InvalidSocketJoint { socket, joint } => write!(f, "animation socket {socket} references invalid joint {joint}"),
            Self::InvalidSocketTransform { socket } => write!(f, "animation socket {socket} local transform is not finite"),
            Self::InvalidRootJoint { joint } => write!(f, "animation root motion joint {joint} is out of range"),
            Self::InvalidEventCapacity { capacity } => write!(f, "animation event capacity {capacity} must be inside 1..={MAX_EVENT_BUFFER}"),
            Self::MissingClip { clip } => write!(f, "animation controller clip {clip} is missing at runtime"),
            Self::InvalidLayerIndex { index } => write!(f, "animation controller layer index {index} is out of range"),
            Self::InvalidLayerSync { layer, group } => write!(f, "animation layer {layer} references invalid sync group {group}"),
            Self::InvalidSyncGroup { index, reason } => write!(f, "animation sync group {index} is invalid: {reason}"),
            Self::InvalidLayerPhaseOffset { layer } => write!(f, "animation layer {layer} phase offset must be finite and in 0..=1"),
            Self::InvalidNla { reason } => write!(f, "animation NLA configuration is invalid: {reason}"),
            Self::InvalidSocketIndex { index } => write!(f, "animation socket index {index} is out of range"),
            Self::BoolParamOutOfRange { param } => write!(f, "animation bool parameter {param} is out of range (limit {MAX_BOOL_PARAMS})"),
            Self::FloatParamOutOfRange { param } => write!(f, "animation float parameter {param} is out of range (limit {MAX_FLOAT_PARAMS})"),
            Self::TriggerParamOutOfRange { param } => write!(f, "animation trigger parameter {param} is out of range (limit {MAX_TRIGGER_PARAMS})"),
            Self::NonFiniteInput => f.write_str("animation controller input must be finite"),
            Self::LengthMismatch { expected, actual } => write!(f, "animation controller length mismatch: expected {expected}, got {actual}"),
            Self::Animation(error) => write!(f, "animation controller clip error: {error}"),
            Self::Skeleton(error) => write!(f, "animation controller skeleton error: {error}"),
            Self::Ga(error) => write!(f, "animation controller geometric algebra error: {error}")
        }
    }
}

impl std::error::Error for ControllerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Animation(error) => Some(error),
            Self::Skeleton(error) => Some(error),
            Self::Ga(error) => Some(error),
            _ => None,
        }
    }
}

impl From<AnimationError> for ControllerError {
    fn from(error: AnimationError) -> Self {
        Self::Animation(error)
    }
}

impl From<SkeletonError> for ControllerError {
    fn from(error: SkeletonError) -> Self {
        Self::Skeleton(error)
    }
}

impl From<GaError> for ControllerError {
    fn from(error: GaError) -> Self {
        Self::Ga(error)
    }
}

/// Typed animation parameters referenced by transitions and blend trees.
///
/// Parameters are addressed by index: string keys are intentionally absent from
/// the frame path (`docs/ANIMATION_RESEARCH.md` §4.4). All setters validate
/// their inputs and leave the parameter block unchanged on failure.
///
/// Triggers are latched by [`Params::set_trigger`] and cleared by
/// [`AnimationController::update`] at the end of the tick, so a trigger is
/// visible to exactly one update call.
#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    bools: [bool; MAX_BOOL_PARAMS],
    floats: [f32; MAX_FLOAT_PARAMS],
    triggers: [bool; MAX_TRIGGER_PARAMS],
}

impl Default for Params {
    fn default() -> Self {
        Self::new()
    }
}

impl Params {
    /// Create a parameter block with every bool `false`, float `0.0`, and
    /// trigger released.
    #[must_use]
    pub fn new() -> Self {
        Self {
            bools: [false; MAX_BOOL_PARAMS],
            floats: [0.0; MAX_FLOAT_PARAMS],
            triggers: [false; MAX_TRIGGER_PARAMS],
        }
    }

    /// Set a boolean parameter by index.
    pub fn set_bool(&mut self, param: u16, value: bool) -> Result<(), ControllerError> {
        let slot = usize::from(param);
        let target = self
            .bools
            .get_mut(slot)
            .ok_or(ControllerError::BoolParamOutOfRange { param })?;
        *target = value;
        Ok(())
    }

    /// Read a boolean parameter by index.
    pub fn bool(&self, param: u16) -> Result<bool, ControllerError> {
        self.bools
            .get(usize::from(param))
            .copied()
            .ok_or(ControllerError::BoolParamOutOfRange { param })
    }

    /// Set a float parameter by index; the value must be finite.
    pub fn set_float(&mut self, param: u16, value: f32) -> Result<(), ControllerError> {
        if !value.is_finite() {
            return Err(ControllerError::NonFiniteInput);
        }
        let slot = usize::from(param);
        let target = self
            .floats
            .get_mut(slot)
            .ok_or(ControllerError::FloatParamOutOfRange { param })?;
        *target = value;
        Ok(())
    }

    /// Read a float parameter by index.
    pub fn float(&self, param: u16) -> Result<f32, ControllerError> {
        self.floats
            .get(usize::from(param))
            .copied()
            .ok_or(ControllerError::FloatParamOutOfRange { param })
    }

    /// Latch a trigger parameter by index until the end of the current update.
    pub fn set_trigger(&mut self, param: u16) -> Result<(), ControllerError> {
        let slot = usize::from(param);
        let target = self
            .triggers
            .get_mut(slot)
            .ok_or(ControllerError::TriggerParamOutOfRange { param })?;
        *target = true;
        Ok(())
    }

    /// Read whether a trigger parameter is currently latched.
    pub fn trigger(&self, param: u16) -> Result<bool, ControllerError> {
        self.triggers
            .get(usize::from(param))
            .copied()
            .ok_or(ControllerError::TriggerParamOutOfRange { param })
    }

    /// Release every latched trigger.
    pub fn clear_triggers(&mut self) {
        self.triggers = [false; MAX_TRIGGER_PARAMS];
    }

    /// Return `true` when any trigger is latched.
    #[must_use]
    pub fn any_trigger(&self) -> bool {
        self.triggers.iter().any(|latched| *latched)
    }
}

/// Transition condition evaluated against [`Params`].
///
/// Comparison conditions are strict (`value > threshold`, `value < threshold`)
/// and [`Condition::FloatRange`] is inclusive on both ends. Conditions are
/// validated by [`AnimationController::new`]; [`Condition::evaluate`] on a
/// hand-built condition with an out-of-range parameter returns `false` instead
/// of panicking.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Condition {
    /// Always matches (fires every tick until the transition is taken).
    Always,
    /// Matches when the bool parameter equals `value`.
    Bool {
        /// Boolean parameter index.
        param: u16,
        /// Expected value.
        value: bool,
    },
    /// Matches when the float parameter is strictly greater than `threshold`.
    FloatGreater {
        /// Float parameter index.
        param: u16,
        /// Exclusive lower bound.
        threshold: f32,
    },
    /// Matches when the float parameter is strictly less than `threshold`.
    FloatLess {
        /// Float parameter index.
        param: u16,
        /// Exclusive upper bound.
        threshold: f32,
    },
    /// Matches when the float parameter is inside `min..=max`.
    FloatRange {
        /// Float parameter index.
        param: u16,
        /// Inclusive lower bound.
        min: f32,
        /// Inclusive upper bound.
        max: f32,
    },
    /// Matches while the trigger parameter is latched (one tick).
    Trigger {
        /// Trigger parameter index.
        param: u16,
    },
}

impl Condition {
    /// Evaluate the condition against the current parameter block.
    ///
    /// Out-of-range parameters evaluate to `false`; this cannot happen for
    /// conditions accepted by [`AnimationController::new`].
    #[must_use]
    pub fn evaluate(&self, params: &Params) -> bool {
        match self {
            Self::Always => true,
            Self::Bool { param, value } => {
                params.bool(*param).is_ok_and(|current| current == *value)
            }
            Self::FloatGreater { param, threshold } => params
                .float(*param)
                .is_ok_and(|current| current > *threshold),
            Self::FloatLess { param, threshold } => params
                .float(*param)
                .is_ok_and(|current| current < *threshold),
            Self::FloatRange { param, min, max } => params
                .float(*param)
                .is_ok_and(|current| current >= *min && current <= *max),
            Self::Trigger { param } => params.trigger(*param).unwrap_or(false),
        }
    }
}

/// A directed state transition with a crossfade duration.
///
/// `duration` is expressed in seconds of controller time (scaled by the
/// controller speed); `0.0` switches instantly. `interruptible` describes
/// whether the fade started by this transition may itself be interrupted by
/// another transition; a non-interruptible fade ignores new transitions until
/// it completes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transition {
    /// Source state index.
    pub from: u16,
    /// Target state index (must differ from `from`).
    pub to: u16,
    /// Condition that triggers the transition.
    pub condition: Condition,
    /// Crossfade duration in seconds (finite, `>= 0`).
    pub duration: f64,
    /// Whether this transition's fade may be interrupted.
    pub interruptible: bool,
}

impl Transition {
    /// Create an interruptible transition with the given crossfade duration.
    #[must_use]
    pub fn new(from: u16, to: u16, condition: Condition, duration: f64) -> Self {
        Self {
            from,
            to,
            condition,
            duration,
            interruptible: true,
        }
    }

    /// Set whether this transition's fade may be interrupted.
    #[must_use]
    pub fn with_interruptible(mut self, interruptible: bool) -> Self {
        self.interruptible = interruptible;
        self
    }
}

/// One entry of a 1D blend tree.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlendEntry {
    /// Position of this entry on the blend parameter axis.
    pub threshold: f32,
    /// Clip index sampled by this entry.
    pub clip: u16,
    /// Playback speed multiplier of this entry (finite).
    pub speed: f64,
}

impl BlendEntry {
    /// Create an entry with unit playback speed.
    #[must_use]
    pub fn new(threshold: f32, clip: u16) -> Self {
        Self {
            threshold,
            clip,
            speed: 1.0,
        }
    }

    /// Override the playback speed multiplier.
    #[must_use]
    pub fn with_speed(mut self, speed: f64) -> Self {
        self.speed = speed;
        self
    }
}

/// Pose source of a [`State`].
#[derive(Clone, Debug, PartialEq)]
pub enum StateSource {
    /// A single clip.
    Clip {
        /// Clip index inside the clip slice passed to the controller.
        clip: u16,
        /// Playback speed multiplier (finite).
        speed: f64,
    },
    /// A 1D blend tree over one float parameter.
    Blend1D {
        /// Float parameter index driving the blend.
        param: u16,
        /// Entries sorted by strictly increasing threshold.
        entries: Vec<BlendEntry>,
    },
}

/// A base-layer state.
#[derive(Clone, Debug, PartialEq)]
pub struct State {
    /// Unique, non-empty state name (debug/import only; never used in-frame).
    pub name: String,
    /// Pose source of the state.
    pub source: StateSource,
    /// Loop policy applied to every player of this state.
    pub loop_mode: LoopMode,
    /// Root motion policy of the state.
    pub root_motion: RootMotionMode,
}

impl State {
    /// Create a single-clip state with unit speed and `InPlace` root motion.
    #[must_use]
    pub fn clip(name: impl Into<String>, clip: u16, loop_mode: LoopMode) -> Self {
        Self {
            name: name.into(),
            source: StateSource::Clip { clip, speed: 1.0 },
            loop_mode,
            root_motion: RootMotionMode::InPlace,
        }
    }

    /// Create a 1D blend state with `InPlace` root motion.
    #[must_use]
    pub fn blend1d(
        name: impl Into<String>,
        param: u16,
        loop_mode: LoopMode,
        entries: Vec<BlendEntry>,
    ) -> Self {
        Self {
            name: name.into(),
            source: StateSource::Blend1D { param, entries },
            loop_mode,
            root_motion: RootMotionMode::InPlace,
        }
    }

    /// Set the root motion policy.
    #[must_use]
    pub fn with_root_motion(mut self, mode: RootMotionMode) -> Self {
        self.root_motion = mode;
        self
    }

    /// Set the playback speed of a [`StateSource::Clip`] state.
    ///
    /// Has no effect on [`StateSource::Blend1D`] states, whose speeds live on
    /// the individual [`BlendEntry`] values.
    #[must_use]
    pub fn with_speed(mut self, speed: f64) -> Self {
        if let StateSource::Clip {
            speed: ref mut current,
            ..
        } = self.source
        {
            *current = speed;
        }
        self
    }
}

/// Per-joint weight mask of a [`Layer`].
///
/// Weights are stored in a fixed `[f32; MAX_JOINTS]` array so applying a layer
/// performs no allocation. Every weight is finite and inside `0..=1`, enforced
/// by the setters and re-checked by [`AnimationController::new`].
#[derive(Clone, Debug, PartialEq)]
pub struct LayerMask {
    weights: [f32; MAX_JOINTS],
}

impl Default for LayerMask {
    fn default() -> Self {
        Self::full()
    }
}

impl LayerMask {
    /// Every joint fully affected.
    #[must_use]
    pub fn full() -> Self {
        Self {
            weights: [1.0; MAX_JOINTS],
        }
    }

    /// No joint affected.
    #[must_use]
    pub fn none() -> Self {
        Self {
            weights: [0.0; MAX_JOINTS],
        }
    }

    /// Build a mask from per-joint weights; joints past the slice stay `0.0`.
    pub fn from_slice(weights: &[f32]) -> Result<Self, ControllerError> {
        if weights.len() > MAX_JOINTS {
            return Err(ControllerError::TooManyMaskJoints {
                count: weights.len(),
            });
        }
        let mut mask = Self::none();
        for (joint, weight) in weights.iter().enumerate() {
            mask.set(joint as u16, *weight)?;
        }
        Ok(mask)
    }

    /// Set one joint weight; the value must be finite and inside `0..=1`.
    pub fn set(&mut self, joint: u16, weight: f32) -> Result<(), ControllerError> {
        if !weight.is_finite() || !(0.0..=1.0).contains(&weight) {
            return Err(ControllerError::MaskWeight { joint });
        }
        let slot = usize::from(joint);
        let target = self
            .weights
            .get_mut(slot)
            .ok_or(ControllerError::MaskJoint { joint })?;
        *target = weight;
        Ok(())
    }

    /// Set weights for a group of joints (bone group mask).
    ///
    /// All joint indices are validated before any weight is written, so a
    /// rejected call leaves the mask unchanged.
    pub fn set_group(&mut self, joints: &[u16], weight: f32) -> Result<(), ControllerError> {
        if joints.len() > MAX_JOINTS {
            return Err(ControllerError::TooManyMaskJoints {
                count: joints.len(),
            });
        }
        if !weight.is_finite() || !(0.0..=1.0).contains(&weight) {
            return Err(ControllerError::MaskWeight {
                joint: joints.first().copied().unwrap_or(0),
            });
        }
        for joint in joints {
            if usize::from(*joint) >= MAX_JOINTS {
                return Err(ControllerError::MaskJoint { joint: *joint });
            }
        }
        for joint in joints {
            self.set(*joint, weight)?;
        }
        Ok(())
    }

    /// Build a mask from selected joints (others remain 0.0).
    pub fn from_joints(joints: &[u16], weight: f32) -> Result<Self, ControllerError> {
        let mut mask = Self::none();
        mask.set_group(joints, weight)?;
        Ok(mask)
    }

    /// Weight of one joint (`0.0` for an out-of-range joint).
    #[must_use]
    pub fn weight(&self, joint: u16) -> f32 {
        self.weights.get(usize::from(joint)).copied().unwrap_or(0.0)
    }

    /// Return `true` when every joint weight is zero.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.weights.iter().all(|weight| *weight == 0.0)
    }
}

/// Sync group for deterministic cycle alignment across layers.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerSyncGroup {
    /// Normalized phase in `0..=1`.
    pub phase: f32,
    /// Playback speed multiplier (finite, >= 0).
    pub speed: f64,
    /// Whether the group clock advances.
    pub enabled: bool,
}

impl LayerSyncGroup {
    /// Create an enabled sync group at phase 0 and speed 1.
    #[must_use]
    pub fn new() -> Self {
        Self {
            phase: 0.0,
            speed: 1.0,
            enabled: true,
        }
    }

    fn validate(&self, index: usize) -> Result<(), ControllerError> {
        if !self.phase.is_finite() || !(0.0..=1.0).contains(&self.phase) {
            return Err(ControllerError::InvalidSyncGroup {
                index,
                reason: "phase must be finite and in 0..=1",
            });
        }
        if !self.speed.is_finite() || self.speed < 0.0 {
            return Err(ControllerError::InvalidSyncGroup {
                index,
                reason: "speed must be finite and >= 0",
            });
        }
        Ok(())
    }

    /// Serialize to JSON value.
    pub fn to_json_value(&self) -> crate::json::Value {
        let mut obj = crate::json::Value::object();
        let _ = obj.insert("phase", crate::json::Value::Number(f64::from(self.phase)));
        let _ = obj.insert("speed", crate::json::Value::Number(self.speed));
        let _ = obj.insert("enabled", crate::json::Value::Bool(self.enabled));
        obj
    }

    /// Parse from JSON value.
    pub fn from_json_value(value: &crate::json::Value) -> Result<Self, ControllerError> {
        let phase = value
            .get("phase")
            .and_then(|v| match v {
                crate::json::Value::Number(n) => Some(*n as f32),
                _ => None,
            })
            .ok_or(ControllerError::InvalidSyncGroup {
                index: 0,
                reason: "missing numeric phase",
            })?;
        let speed = value
            .get("speed")
            .and_then(|v| match v {
                crate::json::Value::Number(n) => Some(*n),
                _ => None,
            })
            .ok_or(ControllerError::InvalidSyncGroup {
                index: 0,
                reason: "missing numeric speed",
            })?;
        let enabled = value
            .get("enabled")
            .and_then(|v| match v {
                crate::json::Value::Bool(b) => Some(*b),
                _ => None,
            })
            .unwrap_or(true);
        let out = Self {
            phase,
            speed,
            enabled,
        };
        out.validate(0)?;
        Ok(out)
    }
}

impl Default for LayerSyncGroup {
    fn default() -> Self {
        Self::new()
    }
}

/// Per-layer sync binding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerSyncBinding {
    /// Sync group index.
    pub group: u16,
    /// Local phase offset in `0..=1`.
    pub phase_offset: f32,
}

impl LayerSyncBinding {
    /// Create a binding.
    #[must_use]
    pub fn new(group: u16, phase_offset: f32) -> Self {
        Self {
            group,
            phase_offset,
        }
    }
}

/// A masked pose contribution applied after the base layer.
///
/// A layer owns its own player and time base, starts at time `0` when the
/// controller is built, and advances with the same `dt` as the base state.
/// Joints not addressed by the layer clip keep the base transform: an
/// `Override` layer blends towards the base value (normalized, so within
/// floating-point tolerance of the base), an `Additive` layer composes an
/// identity delta.
#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    /// Clip index inside the clip slice passed to the controller.
    pub clip: u16,
    /// Loop policy of this layer's player.
    pub loop_mode: LoopMode,
    /// Playback speed multiplier (finite).
    pub speed: f64,
    /// Layer weight in `0..=1`.
    pub weight: f32,
    /// Per-joint mask multiplied into [`Layer::weight`].
    pub mask: LayerMask,
    /// How the masked pose is combined with the base pose.
    pub blend: LayerBlend,
    /// Optional sync-group binding for cycle phase/speed alignment.
    pub sync: Option<LayerSyncBinding>,
}

impl Layer {
    /// Create a full-mask `Override` layer at unit speed with `Loop` policy.
    #[must_use]
    pub fn new(clip: u16, weight: f32) -> Self {
        Self {
            clip,
            loop_mode: LoopMode::Loop,
            speed: 1.0,
            weight,
            mask: LayerMask::full(),
            blend: LayerBlend::Override,
            sync: None,
        }
    }

    /// Replace the mask.
    #[must_use]
    pub fn with_mask(mut self, mask: LayerMask) -> Self {
        self.mask = mask;
        self
    }

    /// Replace the blend mode.
    #[must_use]
    pub fn with_blend(mut self, blend: LayerBlend) -> Self {
        self.blend = blend;
        self
    }

    /// Replace the loop policy.
    #[must_use]
    pub fn with_loop_mode(mut self, loop_mode: LoopMode) -> Self {
        self.loop_mode = loop_mode;
        self
    }

    /// Replace the playback speed multiplier.
    #[must_use]
    pub fn with_speed(mut self, speed: f64) -> Self {
        self.speed = speed;
        self
    }

    /// Bind layer to a deterministic sync group.
    #[must_use]
    pub fn with_sync(mut self, group: u16, phase_offset: f32) -> Self {
        self.sync = Some(LayerSyncBinding {
            group,
            phase_offset,
        });
        self
    }
}

/// A named attachment point on the skeleton.
///
/// The joint index is resolved by the caller (typically once, from
/// [`SkeletonAsset::find_joint`]) and validated by
/// [`AnimationController::new`]; sampling is `world[joint] * local`.
#[derive(Clone, Debug, PartialEq)]
pub struct Socket {
    /// Unique, non-empty socket name.
    pub name: String,
    /// Joint the socket is attached to.
    pub joint: u16,
    /// Socket offset in joint-local space.
    pub local: Motor,
}

impl Socket {
    /// Create a socket with the given name, joint, and local offset.
    #[must_use]
    pub fn new(name: impl Into<String>, joint: u16, local: Motor) -> Self {
        Self {
            name: name.into(),
            joint,
            local,
        }
    }
}

/// Blend mode for an [`NlaStrip`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum NlaBlendMode {
    /// Replace lower tracks/pose contribution in strip range.
    #[default]
    Replace,
    /// Blend strip pose over lower result by strip weight.
    Blend,
    /// Add strip pose delta (relative to rest) over lower result by strip weight.
    Additive,
}

/// One non-linear animation strip (bounded NLA primitive).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NlaStrip {
    /// Clip index inside the clip slice passed to evaluation.
    pub clip: u16,
    /// Local clip start offset in seconds.
    pub source_in: f64,
    /// Strip start time on the NLA timeline in seconds.
    pub start: f64,
    /// Strip duration on the NLA timeline in seconds (must be > 0).
    pub duration: f64,
    /// Playback speed multiplier (finite, > 0).
    pub speed: f64,
    /// Strip blend weight in `0..=1`.
    pub weight: f32,
    /// How this strip is combined.
    pub blend_mode: NlaBlendMode,
    /// Loop policy for clip sampling.
    pub loop_mode: LoopMode,
}

impl NlaStrip {
    /// Create a replace strip with default weight/speed/loop.
    #[must_use]
    pub fn new(clip: u16, start: f64, duration: f64) -> Self {
        Self {
            clip,
            source_in: 0.0,
            start,
            duration,
            speed: 1.0,
            weight: 1.0,
            blend_mode: NlaBlendMode::Replace,
            loop_mode: LoopMode::Clamp,
        }
    }

    /// Set source-in offset.
    #[must_use]
    pub fn with_source_in(mut self, source_in: f64) -> Self {
        self.source_in = source_in;
        self
    }

    /// Set playback speed.
    #[must_use]
    pub fn with_speed(mut self, speed: f64) -> Self {
        self.speed = speed;
        self
    }

    /// Set strip weight.
    #[must_use]
    pub fn with_weight(mut self, weight: f32) -> Self {
        self.weight = weight;
        self
    }

    /// Set blend mode.
    #[must_use]
    pub fn with_blend_mode(mut self, blend_mode: NlaBlendMode) -> Self {
        self.blend_mode = blend_mode;
        self
    }

    /// Set loop mode.
    #[must_use]
    pub fn with_loop_mode(mut self, loop_mode: LoopMode) -> Self {
        self.loop_mode = loop_mode;
        self
    }

    fn validate(self, clip_count: usize) -> Result<Self, ControllerError> {
        if usize::from(self.clip) >= clip_count {
            return Err(ControllerError::InvalidNla {
                reason: "strip clip index out of range",
            });
        }
        if !self.start.is_finite() || self.start < 0.0 {
            return Err(ControllerError::InvalidNla {
                reason: "strip start must be finite and >= 0",
            });
        }
        if !self.duration.is_finite() || self.duration <= 0.0 {
            return Err(ControllerError::InvalidNla {
                reason: "strip duration must be finite and > 0",
            });
        }
        if !(self.start + self.duration).is_finite() {
            return Err(ControllerError::InvalidNla {
                reason: "strip end must be finite",
            });
        }
        if !self.source_in.is_finite() || self.source_in < 0.0 {
            return Err(ControllerError::InvalidNla {
                reason: "strip source_in must be finite and >= 0",
            });
        }
        if !self.speed.is_finite() || self.speed <= 0.0 {
            return Err(ControllerError::InvalidNla {
                reason: "strip speed must be finite and > 0",
            });
        }
        if !self.weight.is_finite() || !(0.0..=1.0).contains(&self.weight) {
            return Err(ControllerError::InvalidNla {
                reason: "strip weight must be finite and in 0..=1",
            });
        }
        Ok(self)
    }

    fn end(self) -> f64 {
        self.start + self.duration
    }

    fn active_at(self, time: f64) -> bool {
        time >= self.start && time < self.end()
    }
}

/// Maximum NLA strips in one track.
pub const MAX_NLA_STRIPS: usize = 1024;

/// Deterministic NLA track: ordered strips evaluated into a pose.
#[derive(Clone, Debug, PartialEq)]
pub struct NlaTrack {
    strips: Vec<NlaStrip>,
}

impl NlaTrack {
    /// Create an empty NLA track.
    #[must_use]
    pub fn new() -> Self {
        Self { strips: Vec::new() }
    }

    /// Create a track from strips.
    pub fn from_strips(mut strips: Vec<NlaStrip>) -> Result<Self, ControllerError> {
        if strips.len() > MAX_NLA_STRIPS {
            return Err(ControllerError::InvalidNla {
                reason: "too many NLA strips",
            });
        }
        strips.sort_by(|a, b| a.start.total_cmp(&b.start).then(a.clip.cmp(&b.clip)));
        Ok(Self { strips })
    }

    /// Push a strip (keeps deterministic order by start/clip).
    pub fn push(&mut self, strip: NlaStrip) -> Result<(), ControllerError> {
        if self.strips.len() >= MAX_NLA_STRIPS {
            return Err(ControllerError::InvalidNla {
                reason: "too many NLA strips",
            });
        }
        self.strips.push(strip);
        self.strips
            .sort_by(|a, b| a.start.total_cmp(&b.start).then(a.clip.cmp(&b.clip)));
        Ok(())
    }

    /// Strips in evaluation order.
    #[must_use]
    pub fn strips(&self) -> &[NlaStrip] {
        &self.strips
    }

    /// Evaluate active strips at `time` into `pose`.
    ///
    /// The pose is reset to rest before evaluation. Evaluation is deterministic:
    /// strips are sorted by start time then clip index; active strips are applied
    /// in that order.
    pub fn sample_pose(
        &self,
        time: f64,
        clips: &[&AnimationClip],
        skeleton: &SkeletonAsset,
        pose: &mut Pose,
    ) -> Result<(), ControllerError> {
        if !time.is_finite() {
            return Err(ControllerError::NonFiniteInput);
        }
        if pose.local().len() != skeleton.len() {
            return Err(ControllerError::LengthMismatch {
                expected: skeleton.len(),
                actual: pose.local().len(),
            });
        }
        for strip in self.strips.iter().copied() {
            strip.validate(clips.len())?;
        }
        pose.reset_to_rest(skeleton)?;
        let joint_count = skeleton.len();
        let mut base = [Motor::identity(); MAX_JOINTS];
        buffer_slice_mut(&mut base, joint_count)?.copy_from_slice(pose.local());
        let mut tmp = Pose::new(skeleton);
        let mut strip_pose = [Motor::identity(); MAX_JOINTS];

        for strip in self.strips.iter().copied() {
            if !strip.active_at(time) {
                continue;
            }
            let clip =
                clips
                    .get(usize::from(strip.clip))
                    .copied()
                    .ok_or(ControllerError::InvalidNla {
                        reason: "strip clip index out of range",
                    })?;
            let local_t = strip.source_in + (time - strip.start) * strip.speed;
            if !local_t.is_finite() {
                return Err(ControllerError::NonFiniteInput);
            }
            tmp.reset_to_rest(skeleton)?;
            clip.sample_pose_stateless(local_t, strip.loop_mode, &mut tmp, skeleton)?;
            buffer_slice_mut(&mut strip_pose, joint_count)?.copy_from_slice(tmp.local());
            match strip.blend_mode {
                NlaBlendMode::Replace => {
                    for j in 0..joint_count {
                        let b = base[j];
                        let s = strip_pose[j];
                        base[j] = b.nlerp(&s, strip.weight)?;
                    }
                }
                NlaBlendMode::Blend => {
                    for j in 0..joint_count {
                        let b = base[j];
                        let s = strip_pose[j];
                        let w = strip.weight;
                        base[j] = Motor::blend(&[(b, 1.0 - w), (s, w)])?;
                    }
                }
                NlaBlendMode::Additive => {
                    for j in 0..joint_count {
                        let b = base[j];
                        let s = strip_pose[j];
                        let rest = skeleton
                            .joint(j)
                            .map_or_else(Motor::identity, |joint| joint.rest_local);
                        let inv_rest = rest.inverse()?;
                        let delta = s.compose(&inv_rest)?;
                        let weighted = Motor::identity().nlerp(&delta, strip.weight)?;
                        base[j] = b.compose(&weighted)?;
                    }
                }
            }
        }
        let dst = pose.local_mut();
        dst[..joint_count].copy_from_slice(&base[..joint_count]);
        pose.update_world(skeleton)?;
        Ok(())
    }
}

impl Default for NlaTrack {
    fn default() -> Self {
        Self::new()
    }
}

/// Event emitted when a state transition is started.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ControllerTransitionEvent {
    /// Previous/current state before transition.
    pub from: u16,
    /// New state.
    pub to: u16,
}

impl ControllerTransitionEvent {
    const EMPTY: Self = Self { from: 0, to: 0 };
}

/// Event emitted from a layer clip marker.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerEvent {
    /// Layer index.
    pub layer: u16,
    /// Clip index.
    pub clip: u16,
    /// Marker id.
    pub id: u32,
    /// Marker time in clip seconds.
    pub time: f64,
}

impl LayerEvent {
    const EMPTY: Self = Self {
        layer: 0,
        clip: 0,
        id: 0,
        time: 0.0,
    };
}

/// A clip event popped from the controller ring buffer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ControllerEvent {
    /// State that produced the event.
    pub state: u16,
    /// Clip that owns the marker.
    pub clip: u16,
    /// Caller-defined marker id (see [`EVENT_ID_HIT`], [`EVENT_ID_FOOTSTEP`]).
    pub id: u32,
    /// Marker time inside the clip, in seconds.
    pub time: f64,
}

impl ControllerEvent {
    const EMPTY: Self = Self {
        state: 0,
        clip: 0,
        id: 0,
        time: 0.0,
    };
}

/// Complete, validated description of an [`AnimationController`].
#[derive(Clone, Debug, PartialEq)]
pub struct ControllerConfig {
    /// State entered at construction.
    pub initial_state: u16,
    /// Base-layer states (1..=[`MAX_STATES`]).
    pub states: Vec<State>,
    /// Transitions (0..=[`MAX_TRANSITIONS`]), evaluated in declaration order.
    pub transitions: Vec<Transition>,
    /// Mask layers applied after the base layer (0..=[`MAX_LAYERS`]).
    pub layers: Vec<Layer>,
    /// Deterministic sync groups for layer cycle alignment.
    pub layer_sync_groups: Vec<LayerSyncGroup>,
    /// Named sockets (0..=[`MAX_SOCKETS`]).
    pub sockets: Vec<Socket>,
    /// Joint whose world transform drives root motion.
    pub root_joint: u16,
    /// Whether a loop wrap adds the clip's per-cycle stride to the root delta.
    pub unwrap_loop_root_motion: bool,
    /// Event ring capacity (1..=[`MAX_EVENT_BUFFER`]).
    pub event_capacity: usize,
}

impl ControllerConfig {
    /// Create an empty configuration that starts in state `initial_state`.
    #[must_use]
    pub fn new(initial_state: u16) -> Self {
        Self {
            initial_state,
            states: Vec::new(),
            transitions: Vec::new(),
            layers: Vec::new(),
            layer_sync_groups: Vec::new(),
            sockets: Vec::new(),
            root_joint: 0,
            unwrap_loop_root_motion: true,
            event_capacity: MAX_EVENT_BUFFER,
        }
    }
}

/// Fixed-capacity FIFO ring of controller events.
#[derive(Clone, Debug, PartialEq)]
struct EventRing {
    slots: [ControllerEvent; MAX_EVENT_BUFFER],
    head: usize,
    len: usize,
    capacity: usize,
    dropped: u32,
}

impl EventRing {
    fn new(capacity: usize) -> Self {
        Self {
            slots: [ControllerEvent::EMPTY; MAX_EVENT_BUFFER],
            head: 0,
            len: 0,
            capacity,
            dropped: 0,
        }
    }

    fn push(&mut self, event: ControllerEvent) {
        if self.capacity == 0 {
            self.dropped = self.dropped.saturating_add(1);
            return;
        }
        if self.len >= self.capacity {
            self.head = (self.head + 1) % self.capacity;
            self.len -= 1;
            self.dropped = self.dropped.saturating_add(1);
        }
        let slot = (self.head + self.len) % self.capacity;
        if let Some(target) = self.slots.get_mut(slot) {
            *target = event;
        }
        self.len += 1;
    }

    fn pop(&mut self) -> Option<ControllerEvent> {
        if self.len == 0 {
            return None;
        }
        let event = self.slots.get(self.head).copied();
        self.head = (self.head + 1) % self.capacity;
        self.len -= 1;
        event
    }

    fn peek(&self) -> Option<&ControllerEvent> {
        if self.len == 0 {
            return None;
        }
        self.slots.get(self.head)
    }

    fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }
}

/// Fixed-capacity FIFO ring of transition events.
#[derive(Clone, Debug, PartialEq)]
struct TransitionRing {
    slots: [ControllerTransitionEvent; MAX_EVENT_BUFFER],
    head: usize,
    len: usize,
    capacity: usize,
    dropped: u32,
}

impl TransitionRing {
    fn new(capacity: usize) -> Self {
        Self {
            slots: [ControllerTransitionEvent::EMPTY; MAX_EVENT_BUFFER],
            head: 0,
            len: 0,
            capacity,
            dropped: 0,
        }
    }

    fn push(&mut self, event: ControllerTransitionEvent) {
        if self.capacity == 0 {
            self.dropped = self.dropped.saturating_add(1);
            return;
        }
        if self.len >= self.capacity {
            self.head = (self.head + 1) % self.capacity;
            self.len -= 1;
            self.dropped = self.dropped.saturating_add(1);
        }
        let slot = (self.head + self.len) % self.capacity;
        if let Some(target) = self.slots.get_mut(slot) {
            *target = event;
        }
        self.len += 1;
    }

    fn pop(&mut self) -> Option<ControllerTransitionEvent> {
        if self.len == 0 {
            return None;
        }
        let event = self.slots.get(self.head).copied();
        self.head = (self.head + 1) % self.capacity;
        self.len -= 1;
        event
    }

    fn peek(&self) -> Option<&ControllerTransitionEvent> {
        if self.len == 0 {
            return None;
        }
        self.slots.get(self.head)
    }

    fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }
}
/// Fixed-capacity FIFO ring of layer marker events.
#[derive(Clone, Debug, PartialEq)]
struct LayerEventRing {
    slots: [LayerEvent; MAX_EVENT_BUFFER],
    head: usize,
    len: usize,
    capacity: usize,
    dropped: u32,
}

impl LayerEventRing {
    fn new(capacity: usize) -> Self {
        Self {
            slots: [LayerEvent::EMPTY; MAX_EVENT_BUFFER],
            head: 0,
            len: 0,
            capacity,
            dropped: 0,
        }
    }

    fn push(&mut self, event: LayerEvent) {
        if self.capacity == 0 {
            self.dropped = self.dropped.saturating_add(1);
            return;
        }
        if self.len >= self.capacity {
            self.head = (self.head + 1) % self.capacity;
            self.len -= 1;
            self.dropped = self.dropped.saturating_add(1);
        }
        let slot = (self.head + self.len) % self.capacity;
        if let Some(target) = self.slots.get_mut(slot) {
            *target = event;
        }
        self.len += 1;
    }

    fn pop(&mut self) -> Option<LayerEvent> {
        if self.len == 0 {
            return None;
        }
        let event = self.slots.get(self.head).copied();
        self.head = (self.head + 1) % self.capacity;
        self.len -= 1;
        event
    }

    fn peek(&self) -> Option<&LayerEvent> {
        if self.len == 0 {
            return None;
        }
        self.slots.get(self.head)
    }

    fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }
}

/// One player plus the previous tick time of its clip.
#[derive(Clone, Debug, PartialEq)]
struct PlayerSlot {
    player: AnimationPlayer,
    previous_time: f64,
    track_count: usize,
}

impl PlayerSlot {
    fn new(clip: &AnimationClip, loop_mode: LoopMode, speed: f64) -> Result<Self, ControllerError> {
        let mut player = AnimationPlayer::new(clip);
        player.set_loop_mode(loop_mode);
        player.set_paused(false);
        player.set_speed(speed)?;
        Ok(Self {
            player,
            previous_time: ENTRY_PREVIOUS_TIME,
            track_count: clip.tracks().len(),
        })
    }

    fn restart(&mut self, loop_mode: LoopMode, speed: f64) -> Result<(), ControllerError> {
        self.player.set_loop_mode(loop_mode);
        self.player.set_speed(speed)?;
        self.player.restart();
        self.previous_time = ENTRY_PREVIOUS_TIME;
        Ok(())
    }
}

/// Runtime bookkeeping of one base state.
#[derive(Clone, Debug, PartialEq)]
struct StateRuntime {
    players: Vec<PlayerSlot>,
}

/// Playback settings shared by every player.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Playback {
    speed: f64,
    paused: bool,
}

impl Default for Playback {
    fn default() -> Self {
        Self {
            speed: 1.0,
            paused: false,
        }
    }
}

/// Active snapshot crossfade.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Fade {
    active: bool,
    interruptible: bool,
    duration: f64,
    elapsed: f64,
}

impl Default for Fade {
    fn default() -> Self {
        Self {
            active: false,
            interruptible: true,
            duration: 0.0,
            elapsed: 0.0,
        }
    }
}

/// Root motion extraction state.
#[derive(Clone, Copy, Debug, PartialEq)]
struct RootTracker {
    joint: u16,
    unwrap_loop: bool,
    has_last: bool,
    wrapped: bool,
    last_world: Motor,
    stride: Motor,
    accumulated: Motor,
}

impl RootTracker {
    fn new(joint: u16, unwrap_loop: bool) -> Self {
        Self {
            joint,
            unwrap_loop,
            has_last: false,
            wrapped: false,
            last_world: Motor::identity(),
            stride: Motor::identity(),
            accumulated: Motor::identity(),
        }
    }
}

/// Blend weights of one 1D blend tree evaluation.
struct BlendWeights {
    weights: [f32; MAX_BLEND_ENTRIES],
}

/// Clip event source metadata used by the dispatch helper.
struct EventSource<'a> {
    clip: &'a AnimationClip,
    clip_index: u16,
    state: u16,
    loop_mode: LoopMode,
    weight: f32,
}

/// Parameter-driven animation controller.
///
/// Construction validates the whole configuration ([`Self::new`]) and allocates
/// the per-state players, scratch poses, and the event ring once. Every later
/// call is allocation-free.
#[derive(Clone, Debug, PartialEq)]
pub struct AnimationController {
    version: u32,
    states: Vec<State>,
    runtime: Vec<StateRuntime>,
    transitions: Vec<Transition>,
    layers: Vec<Layer>,
    layer_players: Vec<PlayerSlot>,
    layer_sync_groups: Vec<LayerSyncGroup>,
    sync_group_phase: Vec<f32>,
    params: Params,
    sockets: Vec<Socket>,
    clip_count: usize,
    joint_count: usize,
    current: u16,
    fade: Fade,
    fade_from: [Motor; MAX_JOINTS],
    playback: Playback,
    events: EventRing,
    transition_events: TransitionRing,
    layer_events: LayerEventRing,
    root: RootTracker,
    scratch_a: Pose,
    scratch_b: Pose,
}

impl AnimationController {
    /// Validate `config` against `skeleton` and `clips` and build a controller.
    ///
    /// Validation order is deterministic: state count and names, state sources
    /// (clip indices, speeds, blend entries, and clip/skeleton compatibility),
    /// transitions, layers, sockets, root joint, event capacity, and finally the
    /// initial state. Nothing is allocated or mutated when validation fails.
    ///
    /// `clips` must contain every clip referenced by the configuration at the
    /// exact index used in the config; the same slice (same order, same length)
    /// must be passed back to [`Self::update`].
    pub fn new(
        skeleton: &SkeletonAsset,
        clips: &[&AnimationClip],
        config: ControllerConfig,
    ) -> Result<Self, ControllerError> {
        validate_states(&config.states, clips, skeleton)?;
        validate_transitions(&config.transitions, config.states.len())?;
        validate_layers(&config.layers, clips, skeleton)?;
        validate_layer_sync(&config.layers, &config.layer_sync_groups)?;
        validate_sockets(&config.sockets, skeleton)?;
        if usize::from(config.root_joint) >= skeleton.len() {
            return Err(ControllerError::InvalidRootJoint {
                joint: config.root_joint,
            });
        }
        if config.event_capacity == 0 || config.event_capacity > MAX_EVENT_BUFFER {
            return Err(ControllerError::InvalidEventCapacity {
                capacity: config.event_capacity,
            });
        }
        if usize::from(config.initial_state) >= config.states.len() {
            return Err(ControllerError::InvalidStateIndex {
                state: config.initial_state,
            });
        }

        let mut runtime = Vec::with_capacity(config.states.len());
        for state in &config.states {
            let mut players = Vec::new();
            match &state.source {
                StateSource::Clip { clip, speed } => {
                    let clip_ref = clip_at(clips, *clip)?;
                    players.push(PlayerSlot::new(clip_ref, state.loop_mode, *speed)?);
                }
                StateSource::Blend1D { entries, .. } => {
                    for entry in entries {
                        let clip_ref = clip_at(clips, entry.clip)?;
                        players.push(PlayerSlot::new(clip_ref, state.loop_mode, entry.speed)?);
                    }
                }
            }
            runtime.push(StateRuntime { players });
        }

        let mut layer_players = Vec::with_capacity(config.layers.len());
        for layer in &config.layers {
            let clip_ref = clip_at(clips, layer.clip)?;
            layer_players.push(PlayerSlot::new(clip_ref, layer.loop_mode, layer.speed)?);
        }

        let mut controller = Self {
            version: CONTROLLER_VERSION,
            states: config.states,
            runtime,
            transitions: config.transitions,
            layers: config.layers,
            layer_players,
            layer_sync_groups: config.layer_sync_groups.clone(),
            sync_group_phase: config.layer_sync_groups.iter().map(|g| g.phase).collect(),
            params: Params::new(),
            sockets: config.sockets,
            clip_count: clips.len(),
            joint_count: skeleton.len(),
            current: config.initial_state,
            fade: Fade::default(),
            fade_from: [Motor::identity(); MAX_JOINTS],
            playback: Playback::default(),
            events: EventRing::new(config.event_capacity),
            transition_events: TransitionRing::new(config.event_capacity),
            layer_events: LayerEventRing::new(config.event_capacity),
            root: RootTracker::new(config.root_joint, config.unwrap_loop_root_motion),
            scratch_a: Pose::new(skeleton),
            scratch_b: Pose::new(skeleton),
        };
        controller.enter_state(config.initial_state, clips, skeleton)?;
        Ok(controller)
    }

    /// Controller schema version ([`CONTROLLER_VERSION`]).
    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    /// Number of configured states.
    #[must_use]
    pub fn state_count(&self) -> usize {
        self.states.len()
    }

    /// Number of configured transitions.
    #[must_use]
    pub fn transition_count(&self) -> usize {
        self.transitions.len()
    }

    /// Number of configured layers.
    #[must_use]
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Number of configured sockets.
    #[must_use]
    pub fn socket_count(&self) -> usize {
        self.sockets.len()
    }

    /// Number of clips bound at construction.
    #[must_use]
    pub const fn clip_count(&self) -> usize {
        self.clip_count
    }

    /// Number of joints of the bound skeleton.
    #[must_use]
    pub const fn joint_count(&self) -> usize {
        self.joint_count
    }

    /// Name of a state, or `None` when the index is out of range.
    #[must_use]
    pub fn state_name(&self, state: u16) -> Option<&str> {
        self.states
            .get(usize::from(state))
            .map(|value| value.name.as_str())
    }

    /// Resolve a state name to its index.
    ///
    /// Linear scan for tooling and tests only: never call this from the frame
    /// path.
    #[must_use]
    pub fn state_index(&self, name: &str) -> Option<u16> {
        let index = self.states.iter().position(|state| state.name == name)?;
        u16::try_from(index).ok()
    }

    /// Resolve a socket name to its index.
    ///
    /// Linear scan for tooling and gameplay setup only: never call this from
    /// the frame path.
    #[must_use]
    pub fn socket_index(&self, name: &str) -> Option<u16> {
        let index = self.sockets.iter().position(|socket| socket.name == name)?;
        u16::try_from(index).ok()
    }

    /// Currently active base state.
    #[must_use]
    pub const fn current_state(&self) -> u16 {
        self.current
    }

    /// Whether a snapshot crossfade is in progress.
    #[must_use]
    pub const fn is_transitioning(&self) -> bool {
        self.fade.active
    }

    /// Progress of the active crossfade in `0..=1` (`1.0` when idle).
    #[must_use]
    pub fn transition_weight(&self) -> f32 {
        fade_weight(&self.fade)
    }

    /// Current controller speed multiplier.
    #[must_use]
    pub const fn speed(&self) -> f64 {
        self.playback.speed
    }

    /// Whether playback is paused.
    #[must_use]
    pub const fn paused(&self) -> bool {
        self.playback.paused
    }

    /// Set the controller speed multiplier (must be finite).
    ///
    /// The multiplier scales the caller `dt` for every state and layer player;
    /// `0.0` freezes animation without changing the pause flag.
    pub fn set_speed(&mut self, speed: f64) -> Result<(), ControllerError> {
        if !speed.is_finite() {
            return Err(ControllerError::NonFiniteInput);
        }
        self.playback.speed = speed;
        Ok(())
    }

    /// Pause or resume playback.
    ///
    /// A paused controller keeps sampling the current pose but advances no
    /// player, so no event marker can fire while paused
    /// (`docs/ANIMATION_RESEARCH.md` §4.9).
    pub fn set_paused(&mut self, paused: bool) {
        self.playback.paused = paused;
    }

    /// Set runtime weight for a configured layer.
    pub fn set_layer_weight(&mut self, layer: u16, weight: f32) -> Result<(), ControllerError> {
        if !weight.is_finite() || !(0.0..=1.0).contains(&weight) {
            return Err(ControllerError::InvalidLayerWeight {
                layer: usize::from(layer),
            });
        }
        let slot = self
            .layers
            .get_mut(usize::from(layer))
            .ok_or(ControllerError::InvalidLayerIndex { index: layer })?;
        slot.weight = weight;
        Ok(())
    }

    /// Set runtime playback speed for a configured layer.
    pub fn set_layer_speed(&mut self, layer: u16, speed: f64) -> Result<(), ControllerError> {
        if !speed.is_finite() || speed <= 0.0 {
            return Err(ControllerError::InvalidLayerSpeed {
                layer: usize::from(layer),
            });
        }
        let slot = self
            .layers
            .get_mut(usize::from(layer))
            .ok_or(ControllerError::InvalidLayerIndex { index: layer })?;
        slot.speed = speed;
        if let Some(player) = self.layer_players.get_mut(usize::from(layer)) {
            player.player.set_speed(speed)?;
        }
        Ok(())
    }

    /// Borrow the parameter block.
    #[must_use]
    pub const fn params(&self) -> &Params {
        &self.params
    }

    /// Set a boolean parameter.
    pub fn set_bool(&mut self, param: u16, value: bool) -> Result<(), ControllerError> {
        self.params.set_bool(param, value)
    }

    /// Set a float parameter.
    pub fn set_float(&mut self, param: u16, value: f32) -> Result<(), ControllerError> {
        self.params.set_float(param, value)
    }

    /// Latch a trigger parameter for the next update only.
    pub fn set_trigger(&mut self, param: u16) -> Result<(), ControllerError> {
        self.params.set_trigger(param)
    }

    /// Release every latched trigger.
    pub fn clear_triggers(&mut self) {
        self.params.clear_triggers();
    }

    /// Number of queued events.
    #[must_use]
    pub const fn event_count(&self) -> usize {
        self.events.len
    }

    /// Number of events dropped because the ring was full.
    #[must_use]
    pub const fn dropped_events(&self) -> u32 {
        self.events.dropped
    }

    /// Borrow the oldest queued event.
    #[must_use]
    pub fn peek_event(&self) -> Option<&ControllerEvent> {
        self.events.peek()
    }

    /// Pop the oldest queued event.
    pub fn pop_event(&mut self) -> Option<ControllerEvent> {
        self.events.pop()
    }

    /// Drop every queued event.
    pub fn clear_events(&mut self) {
        self.events.clear();
    }

    /// Number of queued transition events.
    #[must_use]
    pub const fn transition_event_count(&self) -> usize {
        self.transition_events.len
    }

    /// Number of dropped transition events because the ring was full.
    #[must_use]
    pub const fn dropped_transition_events(&self) -> u32 {
        self.transition_events.dropped
    }

    /// Pop the oldest transition event.
    pub fn pop_transition_event(&mut self) -> Option<ControllerTransitionEvent> {
        self.transition_events.pop()
    }

    /// Borrow the oldest transition event.
    #[must_use]
    pub fn peek_transition_event(&self) -> Option<&ControllerTransitionEvent> {
        self.transition_events.peek()
    }

    /// Drop every queued transition event.
    pub fn clear_transition_events(&mut self) {
        self.transition_events.clear();
    }

    /// Number of queued layer marker events.
    #[must_use]
    pub const fn layer_event_count(&self) -> usize {
        self.layer_events.len
    }

    /// Number of dropped layer marker events.
    #[must_use]
    pub const fn dropped_layer_events(&self) -> u32 {
        self.layer_events.dropped
    }

    /// Pop the oldest layer marker event.
    pub fn pop_layer_event(&mut self) -> Option<LayerEvent> {
        self.layer_events.pop()
    }

    /// Borrow the oldest layer marker event.
    #[must_use]
    pub fn peek_layer_event(&self) -> Option<&LayerEvent> {
        self.layer_events.peek()
    }

    /// Clear queued layer marker events.
    pub fn clear_layer_events(&mut self) {
        self.layer_events.clear();
    }

    /// Root delta accumulated in skeleton space (not consumed).
    ///
    /// Only states with [`RootMotionMode::Extract`] contribute; a state change
    /// (transition or [`Self::force_state`]) re-anchors the tracker so the
    /// cross-state difference is never reported as a delta.
    #[must_use]
    pub const fn root_motion(&self) -> Motor {
        self.root.accumulated
    }

    /// Take the accumulated root delta (skeleton space) and reset it.
    pub fn consume_root_motion(&mut self) -> Motor {
        let delta = self.root.accumulated;
        self.root.accumulated = Motor::identity();
        delta
    }

    /// Take the accumulated root delta expressed in world space.
    ///
    /// Computes `model * delta * model^-1` for the model transform `model`
    /// (`docs/ANIMATION_RESEARCH.md` §4.6) and resets the accumulator.
    pub fn consume_root_motion_world(&mut self, model: &Motor) -> Result<Motor, ControllerError> {
        let delta = self.consume_root_motion();
        let inverse = model.inverse()?;
        let world = model.compose(&delta)?.compose(&inverse)?;
        Ok(world)
    }

    /// Apply accumulated root motion delta to a world model motor and reset accumulator.
    pub fn apply_root_motion(&mut self, model: &Motor) -> Result<Motor, ControllerError> {
        let world_delta = self.consume_root_motion_world(model)?;
        Ok(world_delta.compose(model)?)
    }

    /// World transform of one socket for the last sampled pose.
    ///
    /// Returns `world[joint] * local`, so the caller must have called
    /// [`Self::update`] (which evaluates forward kinematics) on the same pose.
    pub fn socket_world(&self, index: u16, pose: &Pose) -> Result<Motor, ControllerError> {
        let socket = self
            .sockets
            .get(usize::from(index))
            .ok_or(ControllerError::InvalidSocketIndex { index })?;
        let world = *pose.world_joint(usize::from(socket.joint)).ok_or(
            ControllerError::InvalidSocketJoint {
                socket: usize::from(index),
                joint: socket.joint,
            },
        )?;
        Ok(world.compose(&socket.local)?)
    }

    /// Write every socket world transform into `out` (`out.len()` sockets).
    ///
    /// Performs no allocation and leaves `out` untouched on error.
    pub fn socket_world_into(&self, pose: &Pose, out: &mut [Motor]) -> Result<(), ControllerError> {
        if out.len() != self.sockets.len() {
            return Err(ControllerError::LengthMismatch {
                expected: self.sockets.len(),
                actual: out.len(),
            });
        }
        for (index, socket) in self.sockets.iter().enumerate() {
            let world = *pose.world_joint(usize::from(socket.joint)).ok_or(
                ControllerError::InvalidSocketJoint {
                    socket: index,
                    joint: socket.joint,
                },
            )?;
            let value = world.compose(&socket.local)?;
            if let Some(slot) = out.get_mut(index) {
                *slot = value;
            }
        }
        Ok(())
    }

    /// Switch to `state` immediately, cancelling any crossfade.
    ///
    /// Used for spawning, respawning, and tests. The new state restarts at time
    /// `0` and the root motion tracker is re-anchored, so the next tick reports
    /// no delta.
    pub fn force_state(
        &mut self,
        state: u16,
        clips: &[&AnimationClip],
        skeleton: &SkeletonAsset,
    ) -> Result<(), ControllerError> {
        self.check_bindings(clips, skeleton)?;
        self.check_clip_bindings(clips)?;
        if usize::from(state) >= self.states.len() {
            return Err(ControllerError::InvalidStateIndex { state });
        }
        self.enter_state(state, clips, skeleton)?;
        self.fade = Fade::default();
        // The displayed pose still belongs to the previous state until the next
        // update, so the root tracker must re-anchor instead of reporting a
        // cross-state delta.
        self.root.has_last = false;
        Ok(())
    }

    /// Advance the controller by `dt` seconds and sample the result into `pose`.
    ///
    /// `dt` must be finite and is expected to be a fixed step
    /// (`docs/ANIMATION_RESEARCH.md` §4.9). The effective advance is
    /// `dt * speed`, or zero when paused. The call:
    ///
    /// 1. advances the active state players and pushes crossed event markers;
    /// 2. advances the layer players;
    /// 3. samples the base pose, blending a snapshot crossfade with
    ///    [`Motor::nlerp`];
    /// 4. evaluates transitions in declaration order and, when one fires,
    ///    snapshots the displayed pose and enters the target state;
    /// 5. applies the layers (masked override/additive);
    /// 6. writes `pose.local` and evaluates forward kinematics;
    /// 7. accumulates root motion and clears the triggers.
    ///
    /// Every joint of `pose.local` is written: joints not addressed by any
    /// active clip or layer receive the skeleton rest pose, so the controller
    /// always produces a complete pose. `pose.update_world` is evaluated here
    /// (the socket API reads `pose.world`). Validation errors leave the pose
    /// untouched; a forward-kinematics failure rolls the local buffer back.
    /// No heap allocation occurs.
    pub fn update(
        &mut self,
        dt: f64,
        clips: &[&AnimationClip],
        skeleton: &SkeletonAsset,
        pose: &mut Pose,
    ) -> Result<(), ControllerError> {
        self.check_bindings(clips, skeleton)?;
        self.check_clip_bindings(clips)?;
        Self::check_pose(pose, skeleton)?;
        if !dt.is_finite() {
            return Err(ControllerError::NonFiniteInput);
        }
        let effective = if self.playback.paused {
            0.0
        } else {
            dt * self.playback.speed
        };
        if !effective.is_finite() {
            return Err(ControllerError::NonFiniteInput);
        }
        let advanced = effective != 0.0;

        self.advance_machine(effective, clips)?;
        self.advance_layers(effective, clips)?;
        advance_fade(&mut self.fade, effective);

        let mut base = [Motor::identity(); MAX_JOINTS];
        self.sample_base(clips, skeleton, &mut base)?;

        if let Some((target, duration, interruptible)) = self.select_transition() {
            let from = self.current;
            let fade = Fade {
                active: duration > 0.0,
                interruptible,
                duration,
                elapsed: 0.0,
            };
            self.enter_state(target, clips, skeleton)?;
            self.fade_from = base;
            self.fade = fade;
            self.transition_events
                .push(ControllerTransitionEvent { from, to: target });
            // The displayed pose of this tick is the crossfade snapshot, not the
            // new state's pose: re-anchor so no cross-state delta is reported.
            self.root.has_last = false;
            if self.fade.active {
                base = self.fade_from;
            } else {
                self.sample_state(target, clips, skeleton, &mut base)?;
            }
        }

        self.apply_layers(clips, skeleton, &mut base)?;
        let mut backup = [Motor::identity(); MAX_JOINTS];
        let len = skeleton.len();
        {
            let current = pose.local();
            if current.len() != len {
                return Err(ControllerError::LengthMismatch {
                    expected: len,
                    actual: current.len(),
                });
            }
            buffer_slice_mut(&mut backup, len)?.copy_from_slice(current);
        }
        Self::write_pose(&base, pose);
        if let Err(error) = pose.update_world(skeleton) {
            // `update_world` stages its result and leaves `world` untouched on
            // failure, so restoring the local buffer restores the whole pose.
            if let Ok(restore) = buffer_slice(&backup, len) {
                if let Some(target) = pose.local_mut().get_mut(..len) {
                    target.copy_from_slice(restore);
                }
            }
            return Err(error.into());
        }
        self.track_root(advanced, pose)?;
        self.params.clear_triggers();
        Ok(())
    }

    /// Validate the runtime bindings against the controller.
    fn check_bindings(
        &self,
        clips: &[&AnimationClip],
        skeleton: &SkeletonAsset,
    ) -> Result<(), ControllerError> {
        if skeleton.len() > MAX_JOINTS {
            return Err(ControllerError::Skeleton(SkeletonError::TooManyJoints));
        }
        if skeleton.len() != self.joint_count {
            return Err(ControllerError::LengthMismatch {
                expected: self.joint_count,
                actual: skeleton.len(),
            });
        }
        if clips.len() != self.clip_count {
            return Err(ControllerError::LengthMismatch {
                expected: self.clip_count,
                actual: clips.len(),
            });
        }
        Ok(())
    }

    /// Verify that every runtime clip still matches its bound player.
    ///
    /// This pre-flight pass runs before any player is advanced, so a mismatch
    /// (a clip slice with different clip contents than at construction) fails
    /// without mutating the controller or the pose.
    fn check_clip_bindings(&self, clips: &[&AnimationClip]) -> Result<(), ControllerError> {
        for (state, runtime) in self.states.iter().zip(self.runtime.iter()) {
            match &state.source {
                StateSource::Clip { clip, .. } => {
                    if let Some(slot) = runtime.players.first() {
                        check_player_clip(clips, *clip, slot)?;
                    }
                }
                StateSource::Blend1D { entries, .. } => {
                    for (entry, slot) in entries.iter().zip(runtime.players.iter()) {
                        check_player_clip(clips, entry.clip, slot)?;
                    }
                }
            }
        }
        for (layer, slot) in self.layers.iter().zip(self.layer_players.iter()) {
            check_player_clip(clips, layer.clip, slot)?;
        }
        Ok(())
    }

    /// Validate the output pose lengths.
    fn check_pose(pose: &Pose, skeleton: &SkeletonAsset) -> Result<(), ControllerError> {
        if pose.local().len() != skeleton.len() || pose.world().len() != skeleton.len() {
            return Err(ControllerError::LengthMismatch {
                expected: skeleton.len(),
                actual: pose.local().len(),
            });
        }
        Ok(())
    }

    /// Reset the runtime of `state` and make it current.
    fn enter_state(
        &mut self,
        state: u16,
        clips: &[&AnimationClip],
        skeleton: &SkeletonAsset,
    ) -> Result<(), ControllerError> {
        let index = usize::from(state);
        let definition = self
            .states
            .get(index)
            .ok_or(ControllerError::InvalidStateIndex { state })?;
        let loop_mode = definition.loop_mode;
        let root_mode = definition.root_motion;
        let definition_source = &definition.source;
        let runtime = self
            .runtime
            .get_mut(index)
            .ok_or(ControllerError::InvalidStateIndex { state })?;
        match definition_source {
            StateSource::Clip { speed, .. } => {
                if let Some(slot) = runtime.players.first_mut() {
                    slot.restart(loop_mode, *speed)?;
                }
            }
            StateSource::Blend1D { entries, .. } => {
                for (slot, entry) in runtime.players.iter_mut().zip(entries.iter()) {
                    slot.restart(loop_mode, entry.speed)?;
                }
            }
        }
        let stride_clip = match definition_source {
            StateSource::Clip { clip, .. } => Some(*clip),
            StateSource::Blend1D { .. } => None,
        };
        self.current = state;
        self.root.wrapped = false;
        let mut stride = Motor::identity();
        let mut has_last = false;
        let mut last_world = self.root.last_world;
        if root_mode == RootMotionMode::Extract {
            if let Some(clip_index) = stride_clip {
                if self.root.unwrap_loop {
                    stride = self.compute_root_stride(clip_index, clips, skeleton)?;
                }
                last_world = self.sample_root_world(clip_at(clips, clip_index)?, 0.0, skeleton)?;
                has_last = true;
            }
        }
        self.root.stride = stride;
        self.root.last_world = last_world;
        self.root.has_last = has_last;
        Ok(())
    }

    /// Per-cycle root stride of a clip.
    fn compute_root_stride(
        &mut self,
        clip_index: u16,
        clips: &[&AnimationClip],
        skeleton: &SkeletonAsset,
    ) -> Result<Motor, ControllerError> {
        let clip = clip_at(clips, clip_index)?;
        let start = self.sample_root_world(clip, 0.0, skeleton)?;
        let end = self.sample_root_world(clip, clip.duration(), skeleton)?;
        Ok(start.inverse()?.compose(&end)?)
    }

    /// Sample the root world transform of `clip` at `time` (clamped).
    fn sample_root_world(
        &mut self,
        clip: &AnimationClip,
        time: f64,
        skeleton: &SkeletonAsset,
    ) -> Result<Motor, ControllerError> {
        let len = skeleton.len();
        fill_rest(pose_local_slice_mut(&mut self.scratch_b, len)?, skeleton);
        clip.sample_pose_stateless(time, LoopMode::Clamp, &mut self.scratch_b, skeleton)?;
        self.scratch_b.update_world(skeleton)?;
        self.scratch_b
            .world_joint(usize::from(self.root.joint))
            .copied()
            .ok_or(ControllerError::InvalidRootJoint {
                joint: self.root.joint,
            })
    }

    /// Advance the current state players by `dt` and dispatch crossed events.
    fn advance_machine(
        &mut self,
        dt: f64,
        clips: &[&AnimationClip],
    ) -> Result<(), ControllerError> {
        self.root.wrapped = false;
        let index = usize::from(self.current);
        let definition = self
            .states
            .get(index)
            .ok_or(ControllerError::InvalidStateIndex {
                state: self.current,
            })?;
        let loop_mode = definition.loop_mode;
        let mut sources = [0u16; MAX_BLEND_ENTRIES];
        let mut weights = [0.0f32; MAX_BLEND_ENTRIES];
        let count = match &definition.source {
            StateSource::Clip { clip, .. } => {
                sources[0] = *clip;
                weights[0] = 1.0;
                1
            }
            StateSource::Blend1D { param, entries } => {
                let param_value = self.params.float(*param).unwrap_or(0.0);
                let evaluated = blend_weights(entries, param_value);
                for (position, entry) in entries.iter().enumerate() {
                    if let Some(slot) = sources.get_mut(position) {
                        *slot = entry.clip;
                    }
                    if let Some(slot) = weights.get_mut(position) {
                        *slot = evaluated.weights.get(position).copied().unwrap_or(0.0);
                    }
                }
                entries.len()
            }
        };
        if count == 0 || dt == 0.0 {
            return Ok(());
        }
        let runtime = self
            .runtime
            .get_mut(index)
            .ok_or(ControllerError::InvalidStateIndex {
                state: self.current,
            })?;
        for position in 0..count {
            let clip_index = sources.get(position).copied().unwrap_or(0);
            let weight = weights.get(position).copied().unwrap_or(0.0);
            let slot = runtime
                .players
                .get_mut(position)
                .ok_or(ControllerError::MissingClip { clip: clip_index })?;
            let speed = slot.player.speed();
            let previous = slot.previous_time;
            let duration = slot.player.duration();
            slot.player.advance(dt)?;
            let next = slot.player.time();
            slot.previous_time = next;
            let delta = dt * speed;
            if delta > 0.0
                && loop_mode == LoopMode::Loop
                && duration.is_finite()
                && duration > 0.0
                && previous + delta >= duration
            {
                self.root.wrapped = true;
            }
            if weight > 0.0 {
                let clip = clip_at(clips, clip_index)?;
                let source = EventSource {
                    clip,
                    clip_index,
                    state: self.current,
                    loop_mode,
                    weight,
                };
                dispatch_events(&mut self.events, &source, previous, next, delta);
            }
        }
        Ok(())
    }

    /// Advance every layer player by `dt`, align sync groups, and emit layer markers.
    fn advance_layers(&mut self, dt: f64, clips: &[&AnimationClip]) -> Result<(), ControllerError> {
        if dt == 0.0 {
            return Ok(());
        }
        // advance sync group clocks
        for (g, group) in self.layer_sync_groups.iter().enumerate() {
            if !group.enabled {
                continue;
            }
            let phase = self.sync_group_phase.get(g).copied().unwrap_or(group.phase);
            let mut next = phase + (dt as f32) * (group.speed as f32);
            if next.is_finite() {
                next = next.rem_euclid(1.0);
            } else {
                next = 0.0;
            }
            if let Some(slot) = self.sync_group_phase.get_mut(g) {
                *slot = next.clamp(0.0, 1.0);
            }
        }

        for (index, layer) in self.layers.iter().enumerate() {
            let clip = clip_at(clips, layer.clip)?;
            let duration = clip.duration();
            let (prev, next_time, delta) = if let Some(sync) = layer.sync {
                let group_phase = self
                    .sync_group_phase
                    .get(usize::from(sync.group))
                    .copied()
                    .unwrap_or(0.0);
                let phase = (group_phase + sync.phase_offset).rem_euclid(1.0);
                let target = f64::from(duration as f32 * phase);
                let slot = self.layer_players.get_mut(index).ok_or(
                    ControllerError::InvalidLayerIndex {
                        index: index as u16,
                    },
                )?;
                let prev = slot.previous_time;
                slot.player.set_loop_mode(layer.loop_mode);
                slot.player.set_speed(layer.speed)?;
                slot.player.set_time(target)?;
                let next_time = slot.player.time();
                (prev, next_time, next_time - prev)
            } else {
                let slot = self.layer_players.get_mut(index).ok_or(
                    ControllerError::InvalidLayerIndex {
                        index: index as u16,
                    },
                )?;
                let prev = slot.previous_time;
                slot.player.set_speed(layer.speed)?;
                slot.player.set_loop_mode(layer.loop_mode);
                slot.player.advance(dt)?;
                let next_time = slot.player.time();
                (prev, next_time, dt * layer.speed)
            };
            dispatch_layer_events(
                &mut self.layer_events,
                &LayerEventRequest {
                    layer: index as u16,
                    clip_index: layer.clip,
                    weight: layer.weight,
                    loop_mode: layer.loop_mode,
                    clip,
                    previous: prev,
                    next: next_time,
                    delta,
                },
            );
            if let Some(slot) = self.layer_players.get_mut(index) {
                slot.previous_time = next_time;
            }
        }
        Ok(())
    }

    /// Sample the base layer including the active crossfade into `out`.
    fn sample_base(
        &mut self,
        clips: &[&AnimationClip],
        skeleton: &SkeletonAsset,
        out: &mut [Motor; MAX_JOINTS],
    ) -> Result<(), ControllerError> {
        self.sample_state(self.current, clips, skeleton, out)?;
        let weight = fade_weight(&self.fade);
        if weight >= 1.0 {
            return Ok(());
        }
        let len = skeleton.len();
        if weight <= 0.0 {
            let source = buffer_slice(&self.fade_from, len)?;
            buffer_slice_mut(out, len)?.copy_from_slice(source);
            return Ok(());
        }
        let frozen = self.fade_from;
        let target = buffer_slice_mut(out, len)?;
        for (joint, slot) in target.iter_mut().enumerate() {
            let from = frozen.get(joint).copied().unwrap_or(Motor::identity());
            let blended = from.nlerp(slot, weight)?;
            *slot = blended;
        }
        Ok(())
    }

    /// Sample one state into `out`, filling untracked joints with the rest pose.
    fn sample_state(
        &mut self,
        state: u16,
        clips: &[&AnimationClip],
        skeleton: &SkeletonAsset,
        out: &mut [Motor; MAX_JOINTS],
    ) -> Result<(), ControllerError> {
        let len = skeleton.len();
        let index = usize::from(state);
        let definition = self
            .states
            .get(index)
            .ok_or(ControllerError::InvalidStateIndex { state })?;
        fill_rest(buffer_slice_mut(out, len)?, skeleton);
        match &definition.source {
            StateSource::Clip { clip, .. } => {
                let clip_ref = clip_at(clips, *clip)?;
                let runtime = self
                    .runtime
                    .get_mut(index)
                    .ok_or(ControllerError::MissingClip { clip: *clip })?;
                let slot = runtime
                    .players
                    .first_mut()
                    .ok_or(ControllerError::MissingClip { clip: *clip })?;
                fill_rest(pose_local_slice_mut(&mut self.scratch_a, len)?, skeleton);
                slot.player
                    .sample_pose(clip_ref, &mut self.scratch_a, skeleton)?;
                buffer_slice_mut(out, len)?
                    .copy_from_slice(pose_local_slice_mut(&mut self.scratch_a, len)?);
            }
            StateSource::Blend1D { param, entries } => {
                let param_value = self.params.float(*param).unwrap_or(0.0);
                let evaluated = blend_weights(entries, param_value);
                let mut accumulated = 0.0f32;
                let mut first = true;
                for (position, entry) in entries.iter().enumerate() {
                    let weight = evaluated.weights.get(position).copied().unwrap_or(0.0);
                    if weight <= 0.0 {
                        continue;
                    }
                    let clip_ref = clip_at(clips, entry.clip)?;
                    let runtime = self
                        .runtime
                        .get_mut(index)
                        .ok_or(ControllerError::MissingClip { clip: entry.clip })?;
                    let slot = runtime
                        .players
                        .get_mut(position)
                        .ok_or(ControllerError::MissingClip { clip: entry.clip })?;
                    fill_rest(pose_local_slice_mut(&mut self.scratch_a, len)?, skeleton);
                    slot.player
                        .sample_pose(clip_ref, &mut self.scratch_a, skeleton)?;
                    if first {
                        buffer_slice_mut(out, len)?
                            .copy_from_slice(pose_local_slice_mut(&mut self.scratch_a, len)?);
                        accumulated = weight;
                        first = false;
                    } else {
                        let total = accumulated + weight;
                        if total <= 0.0 {
                            continue;
                        }
                        let base_weight = accumulated / total;
                        let incoming_weight = weight / total;
                        let source = pose_local_slice(&self.scratch_a, len)?;
                        for (joint, slot) in buffer_slice_mut(out, len)?.iter_mut().enumerate() {
                            let incoming = source.get(joint).copied().unwrap_or(Motor::identity());
                            let blended =
                                Motor::blend(&[(*slot, base_weight), (incoming, incoming_weight)])?;
                            *slot = blended;
                        }
                        accumulated = total;
                    }
                }
            }
        }
        Ok(())
    }

    /// Apply every layer on top of `base`.
    fn apply_layers(
        &mut self,
        clips: &[&AnimationClip],
        skeleton: &SkeletonAsset,
        base: &mut [Motor; MAX_JOINTS],
    ) -> Result<(), ControllerError> {
        let len = skeleton.len();
        for (index, layer) in self.layers.iter().enumerate() {
            if layer.weight <= 0.0 {
                continue;
            }
            let clip = clip_at(clips, layer.clip)?;
            match layer.blend {
                LayerBlend::Additive => {
                    fill_identity(pose_local_slice_mut(&mut self.scratch_b, len)?);
                }
                LayerBlend::Override => {
                    let source = buffer_slice(base, len)?;
                    pose_local_slice_mut(&mut self.scratch_b, len)?.copy_from_slice(source);
                }
            }
            let slot =
                self.layer_players
                    .get_mut(index)
                    .ok_or(ControllerError::InvalidLayerClip {
                        layer: index,
                        clip: layer.clip,
                    })?;
            slot.player
                .sample_pose(clip, &mut self.scratch_b, skeleton)?;
            let layer_pose = pose_local_slice(&self.scratch_b, len)?;
            for (joint, slot) in buffer_slice_mut(base, len)?.iter_mut().enumerate() {
                let mask = layer.mask.weight(joint as u16);
                let masked = (layer.weight * mask).clamp(0.0, 1.0);
                if masked <= 0.0 {
                    continue;
                }
                let incoming = layer_pose.get(joint).copied().unwrap_or(Motor::identity());
                let current = *slot;
                *slot = match layer.blend {
                    LayerBlend::Override => {
                        if masked >= 1.0 {
                            incoming
                        } else {
                            Motor::blend(&[(current, 1.0 - masked), (incoming, masked)])?
                        }
                    }
                    LayerBlend::Additive => {
                        let delta = if masked >= 1.0 {
                            incoming
                        } else {
                            Motor::identity().nlerp(&incoming, masked)?
                        };
                        current.compose(&delta)?
                    }
                };
            }
        }
        Ok(())
    }

    /// Pick the first matching transition for the current state.
    fn select_transition(&self) -> Option<(u16, f64, bool)> {
        if self.fade.active && !self.fade.interruptible {
            return None;
        }
        for transition in &self.transitions {
            if transition.from != self.current || transition.to == self.current {
                continue;
            }
            if transition.condition.evaluate(&self.params) {
                return Some((transition.to, transition.duration, transition.interruptible));
            }
        }
        None
    }

    /// Write the base pose into the output pose local buffer.
    fn write_pose(base: &[Motor; MAX_JOINTS], pose: &mut Pose) {
        let local = pose.local_mut();
        for (joint, value) in base.iter().enumerate() {
            if let Some(slot) = local.get_mut(joint) {
                *slot = *value;
            }
        }
    }

    /// Accumulate the root delta of this tick.
    fn track_root(&mut self, advanced: bool, pose: &Pose) -> Result<(), ControllerError> {
        let world = *pose.world_joint(usize::from(self.root.joint)).ok_or(
            ControllerError::InvalidRootJoint {
                joint: self.root.joint,
            },
        )?;
        if !self.root.has_last {
            self.root.last_world = world;
            self.root.has_last = true;
            self.root.wrapped = false;
            return Ok(());
        }
        let extract = self
            .states
            .get(usize::from(self.current))
            .is_some_and(|state| state.root_motion == RootMotionMode::Extract);
        if extract && advanced {
            let delta = self.root.last_world.inverse()?.compose(&world)?;
            let delta = if self.root.wrapped && self.root.unwrap_loop {
                delta.compose(&self.root.stride)?
            } else {
                delta
            };
            self.root.accumulated = self.root.accumulated.compose(&delta)?;
        }
        self.root.last_world = world;
        self.root.wrapped = false;
        Ok(())
    }
}

/// Crossfade weight in `0..=1`.
fn fade_weight(fade: &Fade) -> f32 {
    if !fade.active || fade.duration <= 0.0 {
        return 1.0;
    }
    let progress = (fade.elapsed / fade.duration).clamp(0.0, 1.0);
    progress as f32
}

/// Advance the fade timer with the magnitude of the effective delta.
fn advance_fade(fade: &mut Fade, dt: f64) {
    if !fade.active {
        return;
    }
    fade.elapsed += dt.abs();
    if fade.elapsed >= fade.duration {
        fade.elapsed = fade.duration;
        fade.active = false;
    }
}

/// Evaluate 1D blend weights for `param`.
fn blend_weights(entries: &[BlendEntry], param: f32) -> BlendWeights {
    let mut weights = [0.0f32; MAX_BLEND_ENTRIES];
    let count = entries.len();
    if count == 0 {
        return BlendWeights { weights };
    }
    let finite_param = if param.is_finite() { param } else { 0.0 };
    let last_index = count.saturating_sub(1);
    let first = entries.first().map_or(0.0, |entry| entry.threshold);
    let last = entries.last().map_or(first, |entry| entry.threshold);
    if finite_param <= first {
        if let Some(slot) = weights.first_mut() {
            *slot = 1.0;
        }
        return BlendWeights { weights };
    }
    if finite_param >= last {
        if let Some(slot) = weights.get_mut(last_index) {
            *slot = 1.0;
        }
        return BlendWeights { weights };
    }
    for position in 0..last_index {
        let low = entries.get(position).map(|entry| entry.threshold);
        let high = entries.get(position + 1).map(|entry| entry.threshold);
        if let (Some(low), Some(high)) = (low, high) {
            if finite_param >= low && finite_param <= high {
                let span = high - low;
                let unit = if span > 0.0 {
                    ((finite_param - low) / span).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                if let Some(slot) = weights.get_mut(position) {
                    *slot = 1.0 - unit;
                }
                if let Some(slot) = weights.get_mut(position + 1) {
                    *slot = unit;
                }
                return BlendWeights { weights };
            }
        }
    }
    BlendWeights { weights }
}

/// Push one event into the ring.
fn push_event(ring: &mut EventRing, source: &EventSource<'_>, marker: &EventMarker) {
    ring.push(ControllerEvent {
        state: source.state,
        clip: source.clip_index,
        id: marker.id,
        time: marker.time,
    });
}

/// Dispatch clip markers crossed by a forward playback interval.
///
/// The window is open on the left and closed on the right, so a marker fires
/// exactly once per crossing. Loop wraps add the `[0, next]` window; ping-pong
/// reflections only dispatch on the forward leg; reverse playback dispatches
/// nothing.
struct LayerEventRequest<'a> {
    layer: u16,
    clip_index: u16,
    weight: f32,
    loop_mode: LoopMode,
    clip: &'a AnimationClip,
    previous: f64,
    next: f64,
    delta: f64,
}

fn dispatch_layer_events(ring: &mut LayerEventRing, request: &LayerEventRequest<'_>) {
    let &LayerEventRequest {
        layer,
        clip_index,
        weight,
        loop_mode,
        clip,
        previous,
        next,
        delta,
    } = request;
    if weight <= 0.0 {
        return;
    }
    let duration = clip.duration();
    if !duration.is_finite() || duration <= 0.0 {
        return;
    }
    let markers = clip.events();
    if markers.is_empty() {
        return;
    }
    let push = |ring: &mut LayerEventRing, marker: &EventMarker| {
        ring.push(LayerEvent {
            layer,
            clip: clip_index,
            id: marker.id,
            time: marker.time,
        });
    };
    if delta < 0.0 {
        // synced phase wrap or backward jump: emit [prev,duration] then [0,next]
        for marker in markers {
            let t = marker.time;
            if t > previous && t <= duration {
                push(ring, marker);
            }
        }
        for marker in markers {
            let t = marker.time;
            if t >= 0.0 && t <= next {
                push(ring, marker);
            }
        }
        return;
    }
    if delta == 0.0 {
        return;
    }
    let raw = previous + delta;
    match loop_mode {
        LoopMode::Clamp | LoopMode::PingPong => {
            for marker in markers {
                let t = marker.time;
                if t > previous && t <= next {
                    push(ring, marker);
                }
            }
        }
        LoopMode::Loop => {
            if raw < duration {
                for marker in markers {
                    let t = marker.time;
                    if t > previous && t <= raw {
                        push(ring, marker);
                    }
                }
            } else {
                for marker in markers {
                    let t = marker.time;
                    if t > previous && t <= duration {
                        push(ring, marker);
                    }
                }
                for marker in markers {
                    let t = marker.time;
                    if t >= 0.0 && t <= next {
                        push(ring, marker);
                    }
                }
            }
        }
    }
}

fn dispatch_events(
    ring: &mut EventRing,
    source: &EventSource<'_>,
    previous: f64,
    next: f64,
    delta: f64,
) {
    if delta <= 0.0 || source.weight <= 0.0 {
        return;
    }
    let duration = source.clip.duration();
    if !duration.is_finite() || duration <= 0.0 {
        return;
    }
    let markers = source.clip.events();
    if markers.is_empty() {
        return;
    }
    let raw = previous + delta;
    match source.loop_mode {
        LoopMode::Clamp => {
            for marker in markers {
                if marker.time > previous && marker.time <= next {
                    push_event(ring, source, marker);
                }
            }
        }
        LoopMode::Loop => {
            if raw < duration {
                for marker in markers {
                    if marker.time > previous && marker.time <= next {
                        push_event(ring, source, marker);
                    }
                }
            } else {
                for marker in markers {
                    if marker.time > previous && marker.time <= duration {
                        push_event(ring, source, marker);
                    }
                }
                for marker in markers {
                    if marker.time <= next {
                        push_event(ring, source, marker);
                    }
                }
            }
        }
        LoopMode::PingPong => {
            let limit = if raw <= duration { next } else { duration };
            for marker in markers {
                if marker.time > previous && marker.time <= limit {
                    push_event(ring, source, marker);
                }
            }
        }
    }
}

/// Borrow the first `len` motors of a fixed buffer.
fn buffer_slice(buffer: &[Motor; MAX_JOINTS], len: usize) -> Result<&[Motor], ControllerError> {
    buffer.get(..len).ok_or(ControllerError::LengthMismatch {
        expected: len,
        actual: MAX_JOINTS,
    })
}

/// Mutably borrow the first `len` motors of a fixed buffer.
fn buffer_slice_mut(
    buffer: &mut [Motor; MAX_JOINTS],
    len: usize,
) -> Result<&mut [Motor], ControllerError> {
    buffer
        .get_mut(..len)
        .ok_or(ControllerError::LengthMismatch {
            expected: len,
            actual: MAX_JOINTS,
        })
}

/// Borrow the first `len` local transforms of a scratch pose.
fn pose_local_slice(pose: &Pose, len: usize) -> Result<&[Motor], ControllerError> {
    pose.local()
        .get(..len)
        .ok_or(ControllerError::LengthMismatch {
            expected: len,
            actual: pose.local().len(),
        })
}

/// Mutably borrow the first `len` local transforms of a scratch pose.
fn pose_local_slice_mut(pose: &mut Pose, len: usize) -> Result<&mut [Motor], ControllerError> {
    let actual = pose.local().len();
    pose.local_mut()
        .get_mut(..len)
        .ok_or(ControllerError::LengthMismatch {
            expected: len,
            actual,
        })
}

/// Fill `target` with the skeleton rest pose.
fn fill_rest(target: &mut [Motor], skeleton: &SkeletonAsset) {
    for (slot, joint) in target.iter_mut().zip(skeleton.joints().iter()) {
        *slot = joint.rest_local;
    }
}

/// Fill `target` with identity motors.
fn fill_identity(target: &mut [Motor]) {
    for slot in target.iter_mut() {
        *slot = Motor::identity();
    }
}

/// Check that `clip_index` still binds the player created from that clip.
fn check_player_clip(
    clips: &[&AnimationClip],
    clip_index: u16,
    slot: &PlayerSlot,
) -> Result<(), ControllerError> {
    let clip = clip_at(clips, clip_index)?;
    if clip.tracks().len() != slot.track_count || clip.duration() != slot.player.duration() {
        return Err(ControllerError::Animation(AnimationError::LengthMismatch {
            expected: slot.track_count,
            actual: clip.tracks().len(),
        }));
    }
    Ok(())
}

/// Bind one clip by index.
fn clip_at<'a>(
    clips: &[&'a AnimationClip],
    index: u16,
) -> Result<&'a AnimationClip, ControllerError> {
    clips
        .get(usize::from(index))
        .copied()
        .ok_or(ControllerError::MissingClip { clip: index })
}

/// Validate state names, sources, and clip/skeleton compatibility.
fn validate_states(
    states: &[State],
    clips: &[&AnimationClip],
    skeleton: &SkeletonAsset,
) -> Result<(), ControllerError> {
    if states.is_empty() {
        return Err(ControllerError::EmptyStates);
    }
    if states.len() > MAX_STATES {
        return Err(ControllerError::TooManyStates {
            count: states.len(),
        });
    }
    for (index, state) in states.iter().enumerate() {
        validate_name(&state.name, index)?;
        for (previous_index, previous) in states.iter().take(index).enumerate() {
            if previous.name == state.name {
                return Err(ControllerError::DuplicateStateName {
                    state: index,
                    original: previous_index,
                });
            }
        }
        match &state.source {
            StateSource::Clip { clip, speed } => {
                let clip_ref =
                    clip_at(clips, *clip).map_err(|_| ControllerError::InvalidStateClip {
                        state: index,
                        clip: *clip,
                    })?;
                if !speed.is_finite() {
                    return Err(ControllerError::InvalidStateSpeed { state: index });
                }
                clip_ref.validate_skeleton(skeleton)?;
            }
            StateSource::Blend1D { param, entries } => {
                if entries.is_empty() {
                    return Err(ControllerError::EmptyBlendEntries { state: index });
                }
                if entries.len() > MAX_BLEND_ENTRIES {
                    return Err(ControllerError::TooManyBlendEntries {
                        state: index,
                        count: entries.len(),
                    });
                }
                if usize::from(*param) >= MAX_FLOAT_PARAMS {
                    return Err(ControllerError::InvalidCondition { index });
                }
                let mut previous_threshold: Option<f32> = None;
                for (entry_index, entry) in entries.iter().enumerate() {
                    if !entry.threshold.is_finite() {
                        return Err(ControllerError::InvalidBlendThreshold {
                            state: index,
                            entry: entry_index,
                        });
                    }
                    if let Some(previous) = previous_threshold {
                        if entry.threshold <= previous {
                            return Err(ControllerError::InvalidBlendThreshold {
                                state: index,
                                entry: entry_index,
                            });
                        }
                    }
                    previous_threshold = Some(entry.threshold);
                    if !entry.speed.is_finite() {
                        return Err(ControllerError::InvalidStateSpeed { state: index });
                    }
                    let clip_ref = clip_at(clips, entry.clip).map_err(|_| {
                        ControllerError::InvalidStateClip {
                            state: index,
                            clip: entry.clip,
                        }
                    })?;
                    clip_ref.validate_skeleton(skeleton)?;
                }
            }
        }
    }
    Ok(())
}

/// Validate a state name.
fn validate_name(name: &str, state: usize) -> Result<(), ControllerError> {
    if name.trim().is_empty() {
        return Err(ControllerError::StateNameEmpty { state });
    }
    let len = name.chars().count();
    if len > MAX_STATE_NAME_LEN {
        return Err(ControllerError::StateNameTooLong { state, len });
    }
    if name.chars().any(char::is_control) {
        return Err(ControllerError::InvalidStateName { state });
    }
    Ok(())
}

/// Validate transition endpoints, durations, and conditions.
fn validate_transitions(
    transitions: &[Transition],
    state_count: usize,
) -> Result<(), ControllerError> {
    if transitions.len() > MAX_TRANSITIONS {
        return Err(ControllerError::TooManyTransitions {
            count: transitions.len(),
        });
    }
    for (index, transition) in transitions.iter().enumerate() {
        let from = usize::from(transition.from);
        let to = usize::from(transition.to);
        if from >= state_count || to >= state_count || from == to {
            return Err(ControllerError::InvalidTransitionState { index });
        }
        if !transition.duration.is_finite() || transition.duration < 0.0 {
            return Err(ControllerError::InvalidTransitionDuration { index });
        }
        if !condition_is_valid(&transition.condition) {
            return Err(ControllerError::InvalidCondition { index });
        }
    }
    Ok(())
}

/// Check that a condition references valid parameters and finite bounds.
fn condition_is_valid(condition: &Condition) -> bool {
    match condition {
        Condition::Always => true,
        Condition::Bool { param, .. } => usize::from(*param) < MAX_BOOL_PARAMS,
        Condition::FloatGreater { param, threshold }
        | Condition::FloatLess { param, threshold } => {
            usize::from(*param) < MAX_FLOAT_PARAMS && threshold.is_finite()
        }
        Condition::FloatRange { param, min, max } => {
            usize::from(*param) < MAX_FLOAT_PARAMS
                && min.is_finite()
                && max.is_finite()
                && min <= max
        }
        Condition::Trigger { param } => usize::from(*param) < MAX_TRIGGER_PARAMS,
    }
}

/// Validate layer clips, weights, speeds, and masks.
fn validate_layers(
    layers: &[Layer],
    clips: &[&AnimationClip],
    skeleton: &SkeletonAsset,
) -> Result<(), ControllerError> {
    if layers.len() > MAX_LAYERS {
        return Err(ControllerError::TooManyLayers {
            count: layers.len(),
        });
    }
    for (index, layer) in layers.iter().enumerate() {
        let clip_ref =
            clip_at(clips, layer.clip).map_err(|_| ControllerError::InvalidLayerClip {
                layer: index,
                clip: layer.clip,
            })?;
        clip_ref.validate_skeleton(skeleton)?;
        if !layer.weight.is_finite() || !(0.0..=1.0).contains(&layer.weight) {
            return Err(ControllerError::InvalidLayerWeight { layer: index });
        }
        if !layer.speed.is_finite() {
            return Err(ControllerError::InvalidLayerSpeed { layer: index });
        }
        for joint in 0..skeleton.len() {
            let joint_index = joint as u16;
            let weight = layer.mask.weight(joint_index);
            if !weight.is_finite() || !(0.0..=1.0).contains(&weight) {
                return Err(ControllerError::MaskWeight { joint: joint_index });
            }
        }
    }
    Ok(())
}

fn validate_layer_sync(layers: &[Layer], groups: &[LayerSyncGroup]) -> Result<(), ControllerError> {
    if groups.len() > MAX_LAYERS {
        return Err(ControllerError::InvalidSyncGroup {
            index: groups.len(),
            reason: "too many sync groups",
        });
    }
    for (index, group) in groups.iter().enumerate() {
        group.validate(index)?;
    }
    for (layer_index, layer) in layers.iter().enumerate() {
        if let Some(sync) = layer.sync {
            if usize::from(sync.group) >= groups.len() {
                return Err(ControllerError::InvalidLayerSync {
                    layer: layer_index,
                    group: sync.group,
                });
            }
            if !sync.phase_offset.is_finite() || !(0.0..=1.0).contains(&sync.phase_offset) {
                return Err(ControllerError::InvalidLayerPhaseOffset { layer: layer_index });
            }
        }
    }
    Ok(())
}

/// Validate socket names, joints, and local transforms.
fn validate_sockets(sockets: &[Socket], skeleton: &SkeletonAsset) -> Result<(), ControllerError> {
    if sockets.len() > MAX_SOCKETS {
        return Err(ControllerError::TooManySockets {
            count: sockets.len(),
        });
    }
    for (index, socket) in sockets.iter().enumerate() {
        if socket.name.trim().is_empty() {
            return Err(ControllerError::SocketNameEmpty { socket: index });
        }
        let len = socket.name.chars().count();
        if len > MAX_SOCKET_NAME_LEN {
            return Err(ControllerError::SocketNameTooLong { socket: index, len });
        }
        if socket.name.chars().any(char::is_control) {
            return Err(ControllerError::InvalidSocketName { socket: index });
        }
        for (previous_index, previous) in sockets.iter().take(index).enumerate() {
            if previous.name == socket.name {
                return Err(ControllerError::DuplicateSocketName {
                    socket: index,
                    original: previous_index,
                });
            }
        }
        if usize::from(socket.joint) >= skeleton.len() {
            return Err(ControllerError::InvalidSocketJoint {
                socket: index,
                joint: socket.joint,
            });
        }
        if !socket.local.multivector().is_finite() {
            return Err(ControllerError::InvalidSocketTransform { socket: index });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::animation::{AnimationClip, Interpolation, MotorKey, Track};
    use crate::skeleton::{JointLimits, RestJoint};
    use std::error::Error;
    use std::f32::consts::PI;

    const TOL: f32 = 1.0e-4;
    const TICK: f64 = 0.01;

    fn translation(x: f32, y: f32, z: f32) -> Motor {
        Motor::translation(x, y, z).unwrap()
    }

    fn spin(angle: f32) -> Motor {
        Motor::rotation([0.0, 1.0, 0.0], angle).unwrap()
    }

    fn tilt(angle: f32) -> Motor {
        Motor::rotation([0.0, 0.0, 1.0], angle).unwrap()
    }

    fn rest_joint(name: &str, parent: Option<u16>, rest_local: Motor, socket: bool) -> RestJoint {
        RestJoint {
            name: name.to_owned(),
            parent,
            rest_local,
            deform: true,
            socket,
            limits: JointLimits::default(),
        }
    }

    /// Four-joint chain: root, spine, hand (socket), head (socket).
    fn test_skeleton() -> SkeletonAsset {
        SkeletonAsset::from_rest_pose(vec![
            rest_joint("root", None, Motor::identity(), false),
            rest_joint("spine", Some(0), translation(0.0, 1.0, 0.0), false),
            rest_joint("hand_r", Some(1), translation(0.0, 0.5, 0.0), true),
            rest_joint("head", Some(1), translation(0.0, 0.5, 0.0), true),
        ])
        .unwrap()
    }

    fn motor_key(time: f64, value: Motor, interpolation: Interpolation) -> MotorKey {
        MotorKey {
            time,
            value,
            interpolation,
        }
    }

    fn spin_track(joint: u16, angle: f32, duration: f64) -> Track {
        Track::Motor {
            joint,
            keys: vec![
                motor_key(0.0, spin(angle), Interpolation::Nlerp),
                motor_key(duration, spin(angle), Interpolation::Nlerp),
            ],
        }
    }

    fn clip(
        name: &str,
        duration: f64,
        tracks: Vec<Track>,
        events: Vec<EventMarker>,
    ) -> AnimationClip {
        AnimationClip::new(name, duration, tracks, events).unwrap()
    }

    /// Clip holding a constant rotation of `joint` for `duration` seconds.
    fn spin_clip(name: &str, joint: u16, angle: f32, duration: f64) -> AnimationClip {
        clip(
            name,
            duration,
            vec![spin_track(joint, angle, duration)],
            Vec::new(),
        )
    }

    /// Clip with markers over a constant pose.
    fn event_clip(name: &str, duration: f64, events: Vec<EventMarker>) -> AnimationClip {
        let track = spin_track(1, 0.0, duration);
        clip(name, duration, vec![track], events)
    }

    /// Clip ramping the root joint along +Z by `distance` over one second.
    fn root_ramp_clip(name: &str, distance: f32) -> AnimationClip {
        clip(
            name,
            1.0,
            vec![Track::Motor {
                joint: 0,
                keys: vec![
                    motor_key(0.0, translation(0.0, 0.0, 0.0), Interpolation::Nlerp),
                    motor_key(1.0, translation(0.0, 0.0, distance), Interpolation::Nlerp),
                ],
            }],
            Vec::new(),
        )
    }

    fn marker(time: f64, id: u32) -> EventMarker {
        EventMarker { time, id }
    }

    fn controller_for(
        skeleton: &SkeletonAsset,
        clips: &[&AnimationClip],
        states: Vec<State>,
        transitions: Vec<Transition>,
    ) -> AnimationController {
        let mut config = ControllerConfig::new(0);
        config.states = states;
        config.transitions = transitions;
        AnimationController::new(skeleton, clips, config).unwrap()
    }

    fn rotated_point(motor: &Motor, point: [f32; 3]) -> [f32; 3] {
        motor.apply_point(point).unwrap()
    }

    fn assert_point_near(actual: [f32; 3], expected: [f32; 3], tolerance: f32, label: &str) {
        for axis in 0..3 {
            assert!(
                (actual[axis] - expected[axis]).abs() <= tolerance,
                "{label}: axis {axis} actual {} expected {}",
                actual[axis],
                expected[axis]
            );
        }
    }

    fn assert_motor_near(actual: &Motor, expected: &Motor, tolerance: f32, label: &str) {
        assert!(
            actual.approx_eq(expected, tolerance),
            "{label}: motor mismatch"
        );
    }

    /// Assert the joint rotation equals `angle` about +Y within `tolerance`.
    fn assert_joint_angle(pose: &Pose, joint: usize, angle: f32, tolerance: f32, label: &str) {
        let probe = [1.0, 0.0, 0.0];
        let actual = pose
            .local()
            .get(joint)
            .map_or(probe, |motor| rotated_point(motor, probe));
        let expected = rotated_point(&spin(angle), probe);
        assert_point_near(actual, expected, tolerance, label);
    }

    fn assert_pose_eq(left: &Pose, right: &Pose) {
        assert_eq!(left.local().len(), right.local().len());
        for (index, (a, b)) in left.local().iter().zip(right.local().iter()).enumerate() {
            assert_eq!(a, b, "joint {index} differs");
        }
    }

    fn drain_events(controller: &mut AnimationController) -> Vec<(u32, f64)> {
        let mut drained = Vec::new();
        while let Some(event) = controller.pop_event() {
            drained.push((event.id, event.time));
        }
        drained
    }

    #[test]
    fn rejects_invalid_state_configuration() {
        let idle = spin_clip("idle", 1, 0.0, 1.0);
        let clips: Vec<&AnimationClip> = vec![&idle];
        let skeleton = test_skeleton();

        let mut config = ControllerConfig::new(0);
        assert_eq!(
            AnimationController::new(&skeleton, &clips, config.clone()),
            Err(ControllerError::EmptyStates)
        );

        let many: Vec<State> = (0..=MAX_STATES)
            .map(|index| State::clip(format!("s{index}"), 0, LoopMode::Loop))
            .collect();
        config.states = many;
        assert_eq!(
            AnimationController::new(&skeleton, &clips, config.clone()),
            Err(ControllerError::TooManyStates {
                count: MAX_STATES + 1
            })
        );

        config.states = vec![State::clip("", 0, LoopMode::Loop)];
        assert_eq!(
            AnimationController::new(&skeleton, &clips, config.clone()),
            Err(ControllerError::StateNameEmpty { state: 0 })
        );

        let long_name = "a".repeat(MAX_STATE_NAME_LEN + 1);
        config.states = vec![State::clip(long_name, 0, LoopMode::Loop)];
        assert_eq!(
            AnimationController::new(&skeleton, &clips, config.clone()),
            Err(ControllerError::StateNameTooLong {
                state: 0,
                len: MAX_STATE_NAME_LEN + 1
            })
        );

        config.states = vec![State::clip("bad\nstate", 0, LoopMode::Loop)];
        assert_eq!(
            AnimationController::new(&skeleton, &clips, config.clone()),
            Err(ControllerError::InvalidStateName { state: 0 })
        );

        config.states = vec![
            State::clip("dup", 0, LoopMode::Loop),
            State::clip("dup", 0, LoopMode::Loop),
        ];
        assert_eq!(
            AnimationController::new(&skeleton, &clips, config.clone()),
            Err(ControllerError::DuplicateStateName {
                state: 1,
                original: 0
            })
        );

        config.states = vec![State::clip("idle", 3, LoopMode::Loop)];
        assert_eq!(
            AnimationController::new(&skeleton, &clips, config.clone()),
            Err(ControllerError::InvalidStateClip { state: 0, clip: 3 })
        );

        config.states = vec![State::clip("idle", 0, LoopMode::Loop).with_speed(f64::NAN)];
        assert_eq!(
            AnimationController::new(&skeleton, &clips, config.clone()),
            Err(ControllerError::InvalidStateSpeed { state: 0 })
        );

        config.states = vec![State::clip("idle", 0, LoopMode::Loop)];
        config.initial_state = 4;
        assert_eq!(
            AnimationController::new(&skeleton, &clips, config.clone()),
            Err(ControllerError::InvalidStateIndex { state: 4 })
        );

        config.initial_state = 0;
        config.root_joint = 9;
        assert_eq!(
            AnimationController::new(&skeleton, &clips, config.clone()),
            Err(ControllerError::InvalidRootJoint { joint: 9 })
        );

        config.root_joint = 0;
        config.event_capacity = 0;
        assert_eq!(
            AnimationController::new(&skeleton, &clips, config.clone()),
            Err(ControllerError::InvalidEventCapacity { capacity: 0 })
        );

        config.event_capacity = MAX_EVENT_BUFFER + 1;
        assert_eq!(
            AnimationController::new(&skeleton, &clips, config),
            Err(ControllerError::InvalidEventCapacity {
                capacity: MAX_EVENT_BUFFER + 1
            })
        );
    }

    #[test]
    fn rejects_invalid_transitions() {
        let idle = spin_clip("idle", 1, 0.0, 1.0);
        let walk = spin_clip("walk", 1, 0.5, 1.0);
        let clips: Vec<&AnimationClip> = vec![&idle, &walk];
        let skeleton = test_skeleton();
        let states = vec![
            State::clip("idle", 0, LoopMode::Loop),
            State::clip("walk", 1, LoopMode::Loop),
        ];

        let build = |transitions: Vec<Transition>| {
            let mut config = ControllerConfig::new(0);
            config.states = states.clone();
            config.transitions = transitions;
            AnimationController::new(&skeleton, &clips, config)
        };

        let always = Condition::Always;
        assert_eq!(
            build(vec![Transition::new(0, 0, always, 0.2)]).err(),
            Some(ControllerError::InvalidTransitionState { index: 0 })
        );
        assert_eq!(
            build(vec![Transition::new(0, 7, always, 0.2)]).err(),
            Some(ControllerError::InvalidTransitionState { index: 0 })
        );
        assert_eq!(
            build(vec![Transition::new(0, 1, always, -0.5)]).err(),
            Some(ControllerError::InvalidTransitionDuration { index: 0 })
        );
        assert_eq!(
            build(vec![Transition::new(0, 1, always, f64::NAN)]).err(),
            Some(ControllerError::InvalidTransitionDuration { index: 0 })
        );
        let bad_bool = Condition::Bool {
            param: MAX_BOOL_PARAMS as u16,
            value: true,
        };
        assert_eq!(
            build(vec![Transition::new(0, 1, bad_bool, 0.2)]).err(),
            Some(ControllerError::InvalidCondition { index: 0 })
        );
        let bad_float = Condition::FloatGreater {
            param: 0,
            threshold: f32::INFINITY,
        };
        assert_eq!(
            build(vec![Transition::new(0, 1, bad_float, 0.2)]).err(),
            Some(ControllerError::InvalidCondition { index: 0 })
        );
        let bad_range = Condition::FloatRange {
            param: 0,
            min: 1.0,
            max: 0.0,
        };
        assert_eq!(
            build(vec![Transition::new(0, 1, bad_range, 0.2)]).err(),
            Some(ControllerError::InvalidCondition { index: 0 })
        );
        let bad_trigger = Condition::Trigger {
            param: MAX_TRIGGER_PARAMS as u16,
        };
        assert_eq!(
            build(vec![Transition::new(0, 1, bad_trigger, 0.2)]).err(),
            Some(ControllerError::InvalidCondition { index: 0 })
        );

        let too_many: Vec<Transition> = (0..=MAX_TRANSITIONS)
            .map(|_| {
                Transition::new(
                    0,
                    1,
                    Condition::Bool {
                        param: 0,
                        value: true,
                    },
                    0.1,
                )
            })
            .collect();
        assert_eq!(
            build(too_many).err(),
            Some(ControllerError::TooManyTransitions {
                count: MAX_TRANSITIONS + 1
            })
        );

        let valid = build(vec![Transition::new(0, 1, always, 0.2)]).unwrap();
        assert_eq!(valid.transition_count(), 1);
    }

    #[test]
    fn rejects_invalid_layers_and_masks() {
        let idle = spin_clip("idle", 1, 0.0, 1.0);
        let extra = spin_clip("extra", 2, 0.5, 1.0);
        let clips: Vec<&AnimationClip> = vec![&idle, &extra];
        let skeleton = test_skeleton();
        let states = vec![State::clip("idle", 0, LoopMode::Loop)];

        let build = |layers: Vec<Layer>, sockets: Vec<Socket>| {
            let mut config = ControllerConfig::new(0);
            config.states = states.clone();
            config.layers = layers;
            config.sockets = sockets;
            AnimationController::new(&skeleton, &clips, config)
        };

        assert_eq!(
            build(vec![Layer::new(5, 1.0)], Vec::new()).err(),
            Some(ControllerError::InvalidLayerClip { layer: 0, clip: 5 })
        );
        assert_eq!(
            build(vec![Layer::new(1, 1.5)], Vec::new()).err(),
            Some(ControllerError::InvalidLayerWeight { layer: 0 })
        );
        assert_eq!(
            build(vec![Layer::new(1, f32::NAN)], Vec::new()).err(),
            Some(ControllerError::InvalidLayerWeight { layer: 0 })
        );
        assert_eq!(
            build(
                vec![Layer::new(1, 1.0).with_speed(f64::INFINITY)],
                Vec::new()
            )
            .err(),
            Some(ControllerError::InvalidLayerSpeed { layer: 0 })
        );
        let too_many: Vec<Layer> = (0..=MAX_LAYERS).map(|_| Layer::new(1, 1.0)).collect();
        assert_eq!(
            build(too_many, Vec::new()).err(),
            Some(ControllerError::TooManyLayers {
                count: MAX_LAYERS + 1
            })
        );

        let mut mask = LayerMask::none();
        assert!(mask.is_empty());
        mask.set(2, 0.5).unwrap();
        assert!((mask.weight(2) - 0.5).abs() < f32::EPSILON);
        assert_eq!(
            mask.set(2, 1.5),
            Err(ControllerError::MaskWeight { joint: 2 })
        );
        assert_eq!(
            mask.set(2, f32::NAN),
            Err(ControllerError::MaskWeight { joint: 2 })
        );
        assert_eq!(
            mask.set(MAX_JOINTS as u16, 1.0),
            Err(ControllerError::MaskJoint {
                joint: MAX_JOINTS as u16
            })
        );
        assert_eq!(
            LayerMask::from_slice(&[1.0; MAX_JOINTS + 1]).err(),
            Some(ControllerError::TooManyMaskJoints {
                count: MAX_JOINTS + 1
            })
        );
        let partial = LayerMask::from_slice(&[1.0, 0.0, 0.5]).unwrap();
        assert!((partial.weight(0) - 1.0).abs() < f32::EPSILON);
        assert!((partial.weight(1) - 0.0).abs() < f32::EPSILON);
        assert!((partial.weight(3) - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn rejects_invalid_sockets() {
        let idle = spin_clip("idle", 1, 0.0, 1.0);
        let clips: Vec<&AnimationClip> = vec![&idle];
        let skeleton = test_skeleton();
        let states = vec![State::clip("idle", 0, LoopMode::Loop)];
        let build = |sockets: Vec<Socket>| {
            let mut config = ControllerConfig::new(0);
            config.states = states.clone();
            config.sockets = sockets;
            AnimationController::new(&skeleton, &clips, config)
        };

        assert_eq!(
            build(vec![Socket::new("", 2, Motor::identity())]).err(),
            Some(ControllerError::SocketNameEmpty { socket: 0 })
        );
        let long_socket = "s".repeat(MAX_SOCKET_NAME_LEN + 1);
        assert_eq!(
            build(vec![Socket::new(long_socket, 2, Motor::identity())]).err(),
            Some(ControllerError::SocketNameTooLong {
                socket: 0,
                len: MAX_SOCKET_NAME_LEN + 1
            })
        );
        assert_eq!(
            build(vec![Socket::new("bad\tsocket", 2, Motor::identity())]).err(),
            Some(ControllerError::InvalidSocketName { socket: 0 })
        );
        assert_eq!(
            build(vec![
                Socket::new("hand_r", 2, Motor::identity()),
                Socket::new("hand_r", 3, Motor::identity()),
            ])
            .err(),
            Some(ControllerError::DuplicateSocketName {
                socket: 1,
                original: 0
            })
        );
        assert_eq!(
            build(vec![Socket::new("hand_r", 9, Motor::identity())]).err(),
            Some(ControllerError::InvalidSocketJoint {
                socket: 0,
                joint: 9
            })
        );
        let too_many_sockets: Vec<Socket> = (0..=MAX_SOCKETS)
            .map(|index| Socket::new(format!("s{index}"), 2, Motor::identity()))
            .collect();
        assert_eq!(
            build(too_many_sockets).err(),
            Some(ControllerError::TooManySockets {
                count: MAX_SOCKETS + 1
            })
        );
    }

    #[test]
    fn params_validate_ranges_and_triggers() {
        let mut params = Params::new();
        assert_eq!(
            params.set_bool(MAX_BOOL_PARAMS as u16, true),
            Err(ControllerError::BoolParamOutOfRange {
                param: MAX_BOOL_PARAMS as u16
            })
        );
        assert_eq!(
            params.set_float(MAX_FLOAT_PARAMS as u16, 1.0),
            Err(ControllerError::FloatParamOutOfRange {
                param: MAX_FLOAT_PARAMS as u16
            })
        );
        assert_eq!(
            params.set_trigger(MAX_TRIGGER_PARAMS as u16),
            Err(ControllerError::TriggerParamOutOfRange {
                param: MAX_TRIGGER_PARAMS as u16
            })
        );
        assert_eq!(
            params.set_float(0, f32::NAN),
            Err(ControllerError::NonFiniteInput)
        );
        assert_eq!(params.set_bool(0, true), Ok(()));
        assert!(params.bool(0).unwrap());
        assert_eq!(params.set_float(1, 2.5), Ok(()));
        assert!((params.float(1).unwrap() - 2.5).abs() < f32::EPSILON);
        assert!(!params.any_trigger());
        params.set_trigger(3).unwrap();
        assert!(params.any_trigger());
        assert!(params.trigger(3).unwrap());
        params.clear_triggers();
        assert!(!params.any_trigger());

        assert!(Condition::Always.evaluate(&params));
        assert!(!Condition::Bool {
            param: MAX_BOOL_PARAMS as u16,
            value: false
        }
        .evaluate(&params));
        let out_of_range = Params::new();
        assert!(!Condition::FloatLess {
            param: MAX_FLOAT_PARAMS as u16,
            threshold: 1.0
        }
        .evaluate(&out_of_range));
        assert!(!Condition::Trigger {
            param: MAX_TRIGGER_PARAMS as u16
        }
        .evaluate(&out_of_range));
    }

    #[test]
    fn accessors_and_name_lookup() {
        let idle = spin_clip("idle", 1, 0.0, 1.0);
        let walk = spin_clip("walk", 1, 0.5, 1.0);
        let clips: Vec<&AnimationClip> = vec![&idle, &walk];
        let skeleton = test_skeleton();
        let states = vec![
            State::clip("idle", 0, LoopMode::Loop),
            State::clip("walk", 1, LoopMode::Loop),
        ];
        let mut config = ControllerConfig::new(1);
        config.states = states;
        config.sockets = vec![Socket::new("hand_r", 2, translation(0.0, 0.0, 0.1))];
        let controller = AnimationController::new(&skeleton, &clips, config).unwrap();

        assert_eq!(controller.version(), CONTROLLER_VERSION);
        assert_eq!(controller.state_count(), 2);
        assert_eq!(controller.transition_count(), 0);
        assert_eq!(controller.layer_count(), 0);
        assert_eq!(controller.socket_count(), 1);
        assert_eq!(controller.clip_count(), 2);
        assert_eq!(controller.joint_count(), 4);
        assert_eq!(controller.current_state(), 1);
        assert_eq!(controller.state_name(0), Some("idle"));
        assert_eq!(controller.state_name(9), None);
        assert_eq!(controller.state_index("walk"), Some(1));
        assert_eq!(controller.state_index("missing"), None);
        assert_eq!(controller.socket_index("hand_r"), Some(0));
        assert_eq!(controller.socket_index("missing"), None);
        assert!(!controller.is_transitioning());
        assert!((controller.transition_weight() - 1.0).abs() < f32::EPSILON);
        assert!((controller.speed() - 1.0).abs() < f64::EPSILON);
        assert!(!controller.paused());
        assert_eq!(controller.event_count(), 0);
        assert_eq!(controller.dropped_events(), 0);
        assert!(controller.peek_event().is_none());
        assert_eq!(controller.root_motion(), Motor::identity());
    }

    #[test]
    fn crossfade_blends_between_states() {
        let idle = spin_clip("idle", 1, 0.0, 1.0);
        let walk = spin_clip("walk", 1, PI / 2.0, 1.0);
        let clips: Vec<&AnimationClip> = vec![&idle, &walk];
        let skeleton = test_skeleton();
        let states = vec![
            State::clip("idle", 0, LoopMode::Loop),
            State::clip("walk", 1, LoopMode::Loop),
        ];
        let transitions = vec![Transition::new(
            0,
            1,
            Condition::Bool {
                param: 0,
                value: true,
            },
            0.2,
        )];
        let mut controller = controller_for(&skeleton, &clips, states, transitions);
        let mut pose = Pose::new(&skeleton);

        controller
            .update(0.1, &clips, &skeleton, &mut pose)
            .unwrap();
        assert_eq!(controller.current_state(), 0);
        assert!(!controller.is_transitioning());
        assert_joint_angle(&pose, 1, 0.0, TOL, "idle");

        controller.set_bool(0, true).unwrap();
        controller
            .update(0.1, &clips, &skeleton, &mut pose)
            .unwrap();
        assert_eq!(controller.current_state(), 1);
        assert!(controller.is_transitioning());
        assert!((controller.transition_weight() - 0.0).abs() < f32::EPSILON);
        assert_joint_angle(&pose, 1, 0.0, TOL, "crossfade start");

        controller
            .update(0.1, &clips, &skeleton, &mut pose)
            .unwrap();
        assert!((controller.transition_weight() - 0.5).abs() < 1.0e-6);
        assert_joint_angle(&pose, 1, PI / 4.0, 1.0e-3, "crossfade middle");
        let expected = Motor::identity().nlerp(&spin(PI / 2.0), 0.5).unwrap();
        let actual = pose.local()[1];
        assert_motor_near(&actual, &expected, TOL, "crossfade middle motor");

        controller
            .update(0.1, &clips, &skeleton, &mut pose)
            .unwrap();
        assert!(!controller.is_transitioning());
        assert!((controller.transition_weight() - 1.0).abs() < f32::EPSILON);
        assert_joint_angle(&pose, 1, PI / 2.0, TOL, "crossfade end");

        // Re-running the same ticks on a fresh controller is bit-identical.
        let mut replay = controller_for(
            &skeleton,
            &clips,
            vec![
                State::clip("idle", 0, LoopMode::Loop),
                State::clip("walk", 1, LoopMode::Loop),
            ],
            vec![Transition::new(
                0,
                1,
                Condition::Bool {
                    param: 0,
                    value: true,
                },
                0.2,
            )],
        );
        let mut replay_pose = Pose::new(&skeleton);
        replay
            .update(0.1, &clips, &skeleton, &mut replay_pose)
            .unwrap();
        replay.set_bool(0, true).unwrap();
        for _ in 0..3 {
            replay
                .update(0.1, &clips, &skeleton, &mut replay_pose)
                .unwrap();
        }
        assert_pose_eq(&pose, &replay_pose);
    }

    #[test]
    fn crossfade_interruption_preserves_displayed_pose() {
        let a = spin_clip("a", 1, 0.0, 1.0);
        let b = spin_clip("b", 1, PI / 2.0, 1.0);
        let c = spin_clip("c", 1, 2.0 * PI / 3.0, 1.0);
        let clips: Vec<&AnimationClip> = vec![&a, &b, &c];
        let skeleton = test_skeleton();
        let states = vec![
            State::clip("a", 0, LoopMode::Loop),
            State::clip("b", 1, LoopMode::Loop),
            State::clip("c", 2, LoopMode::Loop),
        ];
        let transitions = vec![
            Transition::new(
                0,
                1,
                Condition::Bool {
                    param: 0,
                    value: true,
                },
                0.4,
            ),
            Transition::new(
                1,
                2,
                Condition::Bool {
                    param: 1,
                    value: true,
                },
                0.4,
            ),
        ];
        let mut interrupted =
            controller_for(&skeleton, &clips, states.clone(), transitions.clone());
        let mut reference = controller_for(
            &skeleton,
            &clips,
            states,
            vec![Transition::new(
                0,
                1,
                Condition::Bool {
                    param: 0,
                    value: true,
                },
                0.4,
            )],
        );
        let mut interrupted_pose = Pose::new(&skeleton);
        let mut reference_pose = Pose::new(&skeleton);

        interrupted.set_bool(0, true).unwrap();
        reference.set_bool(0, true).unwrap();
        for tick in 0..3 {
            interrupted
                .update(0.1, &clips, &skeleton, &mut interrupted_pose)
                .unwrap();
            reference
                .update(0.1, &clips, &skeleton, &mut reference_pose)
                .unwrap();
            assert_pose_eq(&interrupted_pose, &reference_pose);
            assert!(
                interrupted.is_transitioning(),
                "fade must still be active at tick {tick}"
            );
        }

        // Interrupting the fade displays the same pose as continuing it.
        interrupted.set_bool(1, true).unwrap();
        interrupted
            .update(0.1, &clips, &skeleton, &mut interrupted_pose)
            .unwrap();
        reference
            .update(0.1, &clips, &skeleton, &mut reference_pose)
            .unwrap();
        assert_eq!(interrupted.current_state(), 2);
        assert_pose_eq(&interrupted_pose, &reference_pose);
        assert!((interrupted.transition_weight() - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn non_interruptible_fade_blocks_transition() {
        let a = spin_clip("a", 1, 0.0, 1.0);
        let b = spin_clip("b", 1, PI / 2.0, 1.0);
        let c = spin_clip("c", 1, PI, 1.0);
        let clips: Vec<&AnimationClip> = vec![&a, &b, &c];
        let skeleton = test_skeleton();
        let states = vec![
            State::clip("a", 0, LoopMode::Loop),
            State::clip("b", 1, LoopMode::Loop),
            State::clip("c", 2, LoopMode::Loop),
        ];
        let transitions = vec![
            Transition::new(0, 1, Condition::Always, 0.2).with_interruptible(false),
            Transition::new(1, 2, Condition::Always, 0.0),
        ];
        let mut controller = controller_for(&skeleton, &clips, states, transitions);
        let mut pose = Pose::new(&skeleton);

        controller
            .update(0.1, &clips, &skeleton, &mut pose)
            .unwrap();
        assert_eq!(controller.current_state(), 1);
        assert!(controller.is_transitioning());
        // Half way through the non-interruptible fade the `Always` transition
        // must not fire.
        controller
            .update(0.1, &clips, &skeleton, &mut pose)
            .unwrap();
        assert_eq!(controller.current_state(), 1);
        assert!(controller.is_transitioning());
        // The fade completes on the third tick; only then does `Always` fire.
        controller
            .update(0.1, &clips, &skeleton, &mut pose)
            .unwrap();
        assert_eq!(controller.current_state(), 2);
        assert!(!controller.is_transitioning());
    }

    #[test]
    fn trigger_lives_one_tick() {
        let a = spin_clip("a", 1, 0.0, 1.0);
        let b = spin_clip("b", 1, PI / 2.0, 1.0);
        let clips: Vec<&AnimationClip> = vec![&a, &b];
        let skeleton = test_skeleton();
        let states = vec![
            State::clip("a", 0, LoopMode::Loop),
            State::clip("b", 1, LoopMode::Loop),
        ];
        let transitions = vec![Transition::new(0, 1, Condition::Trigger { param: 0 }, 0.0)];
        let mut controller = controller_for(&skeleton, &clips, states, transitions);
        let mut pose = Pose::new(&skeleton);

        controller
            .update(0.1, &clips, &skeleton, &mut pose)
            .unwrap();
        assert_eq!(controller.current_state(), 0);

        controller.set_trigger(0).unwrap();
        controller
            .update(0.1, &clips, &skeleton, &mut pose)
            .unwrap();
        assert_eq!(controller.current_state(), 1);
        assert!(!controller.params().trigger(0).unwrap());
        assert!(!controller.params().any_trigger());

        controller.force_state(0, &clips, &skeleton).unwrap();
        controller
            .update(0.1, &clips, &skeleton, &mut pose)
            .unwrap();
        assert_eq!(controller.current_state(), 0);
    }

    #[test]
    fn transition_priority_is_declaration_order() {
        let a = spin_clip("a", 1, 0.0, 1.0);
        let b = spin_clip("b", 1, 0.5, 1.0);
        let c = spin_clip("c", 1, 1.0, 1.0);
        let clips: Vec<&AnimationClip> = vec![&a, &b, &c];
        let skeleton = test_skeleton();
        let states = vec![
            State::clip("a", 0, LoopMode::Loop),
            State::clip("b", 1, LoopMode::Loop),
            State::clip("c", 2, LoopMode::Loop),
        ];
        let transitions = vec![
            Transition::new(
                0,
                1,
                Condition::Bool {
                    param: 0,
                    value: true,
                },
                0.0,
            ),
            Transition::new(0, 2, Condition::Always, 0.0),
        ];
        let mut controller = controller_for(&skeleton, &clips, states, transitions);
        let mut pose = Pose::new(&skeleton);

        controller.set_bool(0, true).unwrap();
        controller
            .update(0.1, &clips, &skeleton, &mut pose)
            .unwrap();
        assert_eq!(controller.current_state(), 1);
    }

    #[test]
    fn blend1d_samples_neighbour_weights() {
        let idle = spin_clip("idle", 1, 0.0, 1.0);
        let walk = spin_clip("walk", 1, PI / 2.0, 1.0);
        let clips: Vec<&AnimationClip> = vec![&idle, &walk];
        let skeleton = test_skeleton();
        let states = vec![State::blend1d(
            "locomotion",
            0,
            LoopMode::Loop,
            vec![BlendEntry::new(0.0, 0), BlendEntry::new(1.0, 1)],
        )];
        let mut controller = controller_for(&skeleton, &clips, states, Vec::new());
        let mut pose = Pose::new(&skeleton);

        controller.set_float(0, 0.0).unwrap();
        controller
            .update(TICK, &clips, &skeleton, &mut pose)
            .unwrap();
        assert_joint_angle(&pose, 1, 0.0, TOL, "speed 0");

        controller.set_float(0, 1.0).unwrap();
        controller
            .update(TICK, &clips, &skeleton, &mut pose)
            .unwrap();
        assert_joint_angle(&pose, 1, PI / 2.0, TOL, "speed 1");

        controller.set_float(0, 0.5).unwrap();
        controller
            .update(TICK, &clips, &skeleton, &mut pose)
            .unwrap();
        assert_joint_angle(&pose, 1, PI / 4.0, 1.0e-3, "speed 0.5");
        let expected = Motor::blend(&[(spin(0.0), 0.5), (spin(PI / 2.0), 0.5)]).unwrap();
        assert_motor_near(&pose.local()[1], &expected, TOL, "blend 1d midpoint");

        controller.set_float(0, -3.0).unwrap();
        controller
            .update(TICK, &clips, &skeleton, &mut pose)
            .unwrap();
        assert_joint_angle(&pose, 1, 0.0, TOL, "below first threshold");

        controller.set_float(0, 42.0).unwrap();
        controller
            .update(TICK, &clips, &skeleton, &mut pose)
            .unwrap();
        assert_joint_angle(&pose, 1, PI / 2.0, TOL, "above last threshold");
    }

    #[test]
    fn blend1d_rejects_invalid_entries() {
        let idle = spin_clip("idle", 1, 0.0, 1.0);
        let clips: Vec<&AnimationClip> = vec![&idle];
        let skeleton = test_skeleton();
        let build = |entries: Vec<BlendEntry>, param: u16| {
            let mut config = ControllerConfig::new(0);
            config.states = vec![State::blend1d("tree", param, LoopMode::Loop, entries)];
            AnimationController::new(&skeleton, &clips, config)
        };
        assert_eq!(
            build(Vec::new(), 0).err(),
            Some(ControllerError::EmptyBlendEntries { state: 0 })
        );
        assert_eq!(
            build(vec![BlendEntry::new(0.5, 0), BlendEntry::new(0.5, 0)], 0).err(),
            Some(ControllerError::InvalidBlendThreshold { state: 0, entry: 1 })
        );
        assert_eq!(
            build(vec![BlendEntry::new(1.0, 0), BlendEntry::new(0.5, 0)], 0).err(),
            Some(ControllerError::InvalidBlendThreshold { state: 0, entry: 1 })
        );
        assert_eq!(
            build(vec![BlendEntry::new(f32::NAN, 0)], 0).err(),
            Some(ControllerError::InvalidBlendThreshold { state: 0, entry: 0 })
        );
        assert_eq!(
            build(vec![BlendEntry::new(0.0, 0)], MAX_FLOAT_PARAMS as u16).err(),
            Some(ControllerError::InvalidCondition { index: 0 })
        );
        let too_many: Vec<BlendEntry> = (0..=MAX_BLEND_ENTRIES)
            .map(|index| BlendEntry::new(index as f32, 0))
            .collect();
        assert_eq!(
            build(too_many, 0).err(),
            Some(ControllerError::TooManyBlendEntries {
                state: 0,
                count: MAX_BLEND_ENTRIES + 1
            })
        );
    }

    #[test]
    fn layers_mask_override_and_additive() {
        let base = clip(
            "base",
            1.0,
            vec![spin_track(1, 0.0, 1.0), spin_track(2, 0.0, 1.0)],
            Vec::new(),
        );
        let additive = clip(
            "additive",
            1.0,
            vec![spin_track(1, PI / 6.0, 1.0), spin_track(2, PI / 2.0, 1.0)],
            Vec::new(),
        );
        let clips: Vec<&AnimationClip> = vec![&base, &additive];
        let skeleton = test_skeleton();
        let states = vec![State::clip("base", 0, LoopMode::Loop)];

        let mut additive_mask = LayerMask::none();
        additive_mask.set(2, 1.0).unwrap();
        let layer = Layer::new(1, 1.0)
            .with_blend(LayerBlend::Additive)
            .with_mask(additive_mask);
        let mut config = ControllerConfig::new(0);
        config.states = states.clone();
        config.layers = vec![layer];
        let mut controller = AnimationController::new(&skeleton, &clips, config).unwrap();
        let mut pose = Pose::new(&skeleton);

        controller
            .update(TICK, &clips, &skeleton, &mut pose)
            .unwrap();
        assert_joint_angle(&pose, 1, 0.0, TOL, "masked-out joint");
        assert_joint_angle(&pose, 2, PI / 2.0, TOL, "additive joint");

        let mut override_mask = LayerMask::none();
        override_mask.set(2, 0.5).unwrap();
        let layer = Layer::new(1, 1.0).with_mask(override_mask);
        let mut config = ControllerConfig::new(0);
        config.states = states;
        config.layers = vec![layer];
        let mut controller = AnimationController::new(&skeleton, &clips, config).unwrap();
        let mut pose = Pose::new(&skeleton);
        controller
            .update(TICK, &clips, &skeleton, &mut pose)
            .unwrap();
        assert_joint_angle(&pose, 1, 0.0, TOL, "override masked-out joint");
        assert_joint_angle(&pose, 2, PI / 4.0, 1.0e-3, "override half weight");
    }

    #[test]
    fn sockets_follow_world_transforms() {
        let idle = spin_clip("idle", 3, 0.0, 1.0);
        let clothes = clip(
            "clothes",
            1.0,
            vec![Track::Motor {
                joint: 1,
                keys: vec![
                    motor_key(0.0, tilt(PI / 2.0), Interpolation::Nlerp),
                    motor_key(1.0, tilt(PI / 2.0), Interpolation::Nlerp),
                ],
            }],
            Vec::new(),
        );
        let clips: Vec<&AnimationClip> = vec![&idle, &clothes];
        let skeleton = test_skeleton();
        let socket = Socket::new("hand_r", 2, translation(0.0, 0.0, 0.1));
        let mut config = ControllerConfig::new(0);
        config.states = vec![State::clip("idle", 0, LoopMode::Loop)];
        config.sockets = vec![socket.clone()];
        let mut controller = AnimationController::new(&skeleton, &clips, config).unwrap();
        let mut pose = Pose::new(&skeleton);

        controller
            .update(TICK, &clips, &skeleton, &mut pose)
            .unwrap();
        let world = controller.socket_world(0, &pose).unwrap();
        assert_point_near(
            rotated_point(&world, [0.0, 0.0, 0.0]),
            [0.0, 1.5, 0.1],
            1.0e-4,
            "rest socket",
        );

        // Rotating the spine moves the socket through the joint chain.
        let mut config = ControllerConfig::new(0);
        config.states = vec![State::clip("clothes", 1, LoopMode::Loop)];
        config.sockets = vec![socket.clone()];
        let mut rotated = AnimationController::new(&skeleton, &clips, config).unwrap();
        rotated.update(TICK, &clips, &skeleton, &mut pose).unwrap();
        let world = rotated.socket_world(0, &pose).unwrap();
        let expected = pose.world()[2].compose(&socket.local).unwrap();
        assert_motor_near(&world, &expected, TOL, "socket world");
        // A +90 degree Z rotation of the spine maps the hand offset (0, 0.5, 0)
        // to (-0.5, 0, 0) and the socket offset (0, 0, 0.1) stays on +Z.
        assert_point_near(
            rotated_point(&world, [0.0, 0.0, 0.0]),
            [-0.5, 0.0, 0.1],
            1.0e-3,
            "rotated socket",
        );

        let mut buffer = [Motor::identity(); 1];
        rotated.socket_world_into(&pose, &mut buffer).unwrap();
        assert_motor_near(&buffer[0], &world, TOL, "socket_world_into");
        assert_eq!(
            rotated.socket_world_into(&pose, &mut []),
            Err(ControllerError::LengthMismatch {
                expected: 1,
                actual: 0
            })
        );
        assert_eq!(
            rotated.socket_world(3, &pose),
            Err(ControllerError::InvalidSocketIndex { index: 3 })
        );
    }

    #[test]
    fn root_motion_extract_accumulates_cycle_distance() {
        let ramp = root_ramp_clip("ramp", 1.0);
        let clips: Vec<&AnimationClip> = vec![&ramp];
        let skeleton = test_skeleton();
        let states =
            vec![State::clip("ramp", 0, LoopMode::Clamp).with_root_motion(RootMotionMode::Extract)];
        let mut controller = controller_for(&skeleton, &clips, states, Vec::new());
        let mut pose = Pose::new(&skeleton);

        for _ in 0..100 {
            controller
                .update(TICK, &clips, &skeleton, &mut pose)
                .unwrap();
        }
        let delta = controller.consume_root_motion();
        assert_point_near(
            rotated_point(&delta, [0.0, 0.0, 0.0]),
            [0.0, 0.0, 1.0],
            1.0e-3,
            "root delta over one cycle",
        );
        assert_eq!(controller.root_motion(), Motor::identity());

        // In-place states never report a delta.
        let mut config = ControllerConfig::new(0);
        config.states = vec![State::clip("ramp", 0, LoopMode::Clamp)];
        let mut in_place = AnimationController::new(&skeleton, &clips, config).unwrap();
        for _ in 0..100 {
            in_place.update(TICK, &clips, &skeleton, &mut pose).unwrap();
        }
        assert_eq!(in_place.root_motion(), Motor::identity());
    }

    #[test]
    fn root_motion_converts_to_world_space() {
        let ramp = root_ramp_clip("ramp", 1.0);
        let clips: Vec<&AnimationClip> = vec![&ramp];
        let skeleton = test_skeleton();
        let states =
            vec![State::clip("ramp", 0, LoopMode::Clamp).with_root_motion(RootMotionMode::Extract)];
        let mut controller = controller_for(&skeleton, &clips, states, Vec::new());
        let mut pose = Pose::new(&skeleton);
        for _ in 0..50 {
            controller
                .update(TICK, &clips, &skeleton, &mut pose)
                .unwrap();
        }
        let model = translation(10.0, 0.0, 0.0);
        let world = controller.consume_root_motion_world(&model).unwrap();
        assert_point_near(
            rotated_point(&world, [0.0, 0.0, 0.0]),
            [0.0, 0.0, 0.5],
            1.0e-3,
            "world root delta",
        );
        assert_eq!(controller.root_motion(), Motor::identity());
    }

    #[test]
    fn root_motion_loop_stride_unwrap() {
        let ramp = root_ramp_clip("ramp", 1.0);
        let clips: Vec<&AnimationClip> = vec![&ramp];
        let skeleton = test_skeleton();
        let build = |unwrap: bool| {
            let mut config = ControllerConfig::new(0);
            config.states =
                vec![State::clip("ramp", 0, LoopMode::Loop)
                    .with_root_motion(RootMotionMode::Extract)];
            config.unwrap_loop_root_motion = unwrap;
            AnimationController::new(&skeleton, &clips, config).unwrap()
        };
        let mut pose = Pose::new(&skeleton);

        let mut unwrapped = build(true);
        for _ in 0..120 {
            unwrapped
                .update(TICK, &clips, &skeleton, &mut pose)
                .unwrap();
        }
        let delta = unwrapped.consume_root_motion();
        assert_point_near(
            rotated_point(&delta, [0.0, 0.0, 0.0]),
            [0.0, 0.0, 1.2],
            1.0e-3,
            "unwrapped root delta",
        );

        let mut wrapped = build(false);
        for _ in 0..120 {
            wrapped.update(TICK, &clips, &skeleton, &mut pose).unwrap();
        }
        let delta = wrapped.consume_root_motion();
        let z = rotated_point(&delta, [0.0, 0.0, 0.0])[2];
        assert!(
            z.abs() < 0.5,
            "wrap must cancel the ramp without unwrapping, got {z}"
        );
    }

    #[test]
    fn events_fire_once_per_loop() {
        let clip = event_clip(
            "walk",
            1.0,
            vec![
                marker(0.0, EVENT_ID_FOOTSTEP),
                marker(0.25, EVENT_ID_FOOTSTEP),
                marker(0.75, EVENT_ID_HIT),
            ],
        );
        let clips: Vec<&AnimationClip> = vec![&clip];
        let skeleton = test_skeleton();
        let states = vec![State::clip("walk", 0, LoopMode::Loop)];
        let mut controller = controller_for(&skeleton, &clips, states, Vec::new());
        let mut pose = Pose::new(&skeleton);

        for _ in 0..20 {
            controller
                .update(0.1, &clips, &skeleton, &mut pose)
                .unwrap();
        }
        let events = drain_events(&mut controller);
        assert_eq!(events.len(), 6, "two cycles must emit six markers");
        assert_eq!(
            events.iter().filter(|(id, _)| *id == EVENT_ID_HIT).count(),
            2
        );
        for (index, (id, time)) in events.iter().enumerate() {
            let expected_id = if index % 3 == 2 {
                EVENT_ID_HIT
            } else {
                EVENT_ID_FOOTSTEP
            };
            assert_eq!(*id, expected_id, "event {index} id");
            let expected_time = match index % 3 {
                0 => 0.0,
                1 => 0.25,
                _ => 0.75,
            };
            assert!(
                (time - expected_time).abs() <= 1.0e-9,
                "event {index} time {time} expected {expected_time}"
            );
        }

        controller.clear_events();
        assert_eq!(controller.event_count(), 0);
    }

    #[test]
    fn events_stop_at_clamp_and_in_reverse() {
        let clamp = event_clip("once", 1.0, vec![marker(0.5, EVENT_ID_HIT)]);
        let clips: Vec<&AnimationClip> = vec![&clamp];
        let skeleton = test_skeleton();
        let states = vec![State::clip("once", 0, LoopMode::Clamp)];
        let mut controller = controller_for(&skeleton, &clips, states, Vec::new());
        let mut pose = Pose::new(&skeleton);

        for _ in 0..20 {
            controller
                .update(0.1, &clips, &skeleton, &mut pose)
                .unwrap();
        }
        assert_eq!(drain_events(&mut controller), vec![(EVENT_ID_HIT, 0.5)]);

        let looping = event_clip("walk", 1.0, vec![marker(0.25, EVENT_ID_FOOTSTEP)]);
        let clips: Vec<&AnimationClip> = vec![&looping];
        let states = vec![State::clip("walk", 0, LoopMode::Loop).with_speed(-1.0)];
        let mut reverse = controller_for(&skeleton, &clips, states, Vec::new());
        for _ in 0..20 {
            reverse.update(0.1, &clips, &skeleton, &mut pose).unwrap();
        }
        assert!(drain_events(&mut reverse).is_empty());
    }

    #[test]
    fn events_ring_buffer_overflows_oldest_first() {
        let clip = event_clip(
            "burst",
            1.0,
            vec![
                marker(0.1, 10),
                marker(0.2, 20),
                marker(0.3, 30),
                marker(0.4, 40),
            ],
        );
        let clips: Vec<&AnimationClip> = vec![&clip];
        let skeleton = test_skeleton();
        let mut config = ControllerConfig::new(0);
        config.states = vec![State::clip("burst", 0, LoopMode::Loop)];
        config.event_capacity = 2;
        let mut controller = AnimationController::new(&skeleton, &clips, config).unwrap();
        let mut pose = Pose::new(&skeleton);

        controller
            .update(0.5, &clips, &skeleton, &mut pose)
            .unwrap();
        assert_eq!(controller.event_count(), 2);
        assert_eq!(controller.dropped_events(), 2);
        let events = drain_events(&mut controller);
        assert_eq!(events, vec![(30, 0.3), (40, 0.4)]);
    }

    #[test]
    fn pause_and_speed_scale_playback() {
        let clip = event_clip(
            "walk",
            1.0,
            vec![marker(0.0, EVENT_ID_FOOTSTEP), marker(0.25, EVENT_ID_HIT)],
        );
        let clips: Vec<&AnimationClip> = vec![&clip];
        let skeleton = test_skeleton();
        let states = vec![State::clip("walk", 0, LoopMode::Loop)];
        let mut controller = controller_for(&skeleton, &clips, states, Vec::new());
        let mut pose = Pose::new(&skeleton);

        controller.set_paused(true);
        for _ in 0..10 {
            controller
                .update(0.1, &clips, &skeleton, &mut pose)
                .unwrap();
        }
        assert!(drain_events(&mut controller).is_empty());
        controller.set_paused(false);
        controller.set_speed(2.0).unwrap();
        for _ in 0..5 {
            controller
                .update(0.1, &clips, &skeleton, &mut pose)
                .unwrap();
        }
        let events = drain_events(&mut controller);
        assert!(events.iter().any(|(id, _)| *id == EVENT_ID_HIT));
        assert!((controller.speed() - 2.0).abs() < f64::EPSILON);

        controller.set_speed(0.0).unwrap();
        let frozen = pose.clone();
        for _ in 0..5 {
            controller
                .update(0.1, &clips, &skeleton, &mut pose)
                .unwrap();
        }
        assert!(drain_events(&mut controller).is_empty());
        assert_pose_eq(&pose, &frozen);

        assert_eq!(
            controller.set_speed(f64::INFINITY),
            Err(ControllerError::NonFiniteInput)
        );
        let before = pose.clone();
        assert_eq!(
            controller.update(f64::NAN, &clips, &skeleton, &mut pose),
            Err(ControllerError::NonFiniteInput)
        );
        assert_pose_eq(&pose, &before);
    }

    #[test]
    fn zero_dt_resamples_without_advancing() {
        let a = spin_clip("a", 1, 0.0, 1.0);
        let b = spin_clip("b", 1, PI / 2.0, 1.0);
        let clips: Vec<&AnimationClip> = vec![&a, &b];
        let skeleton = test_skeleton();
        let states = vec![
            State::clip("a", 0, LoopMode::Loop),
            State::clip("b", 1, LoopMode::Loop),
        ];
        let transitions = vec![Transition::new(
            0,
            1,
            Condition::Bool {
                param: 0,
                value: true,
            },
            0.0,
        )];
        let mut controller = controller_for(&skeleton, &clips, states, transitions);
        let mut pose = Pose::new(&skeleton);

        controller
            .update(0.0, &clips, &skeleton, &mut pose)
            .unwrap();
        let held = pose.clone();
        controller
            .update(0.0, &clips, &skeleton, &mut pose)
            .unwrap();
        assert_pose_eq(&pose, &held);

        controller.set_bool(0, true).unwrap();
        controller
            .update(0.0, &clips, &skeleton, &mut pose)
            .unwrap();
        assert_eq!(controller.current_state(), 1);
        assert_joint_angle(&pose, 1, PI / 2.0, TOL, "instant switch");
    }

    #[test]
    fn binding_errors_leave_state_unchanged() {
        let a = spin_clip("a", 1, 0.0, 1.0);
        let b = spin_clip("b", 1, PI / 2.0, 1.0);
        let clips: Vec<&AnimationClip> = vec![&b];
        let skeleton = test_skeleton();
        let states = vec![State::clip("b", 0, LoopMode::Loop)];
        let mut controller = controller_for(&skeleton, &clips, states, Vec::new());
        let mut pose = Pose::new(&skeleton);
        controller
            .update(TICK, &clips, &skeleton, &mut pose)
            .unwrap();
        let before = pose.clone();

        assert_eq!(
            controller.update(TICK, &[], &skeleton, &mut pose),
            Err(ControllerError::LengthMismatch {
                expected: 1,
                actual: 0
            })
        );
        let wrong_skeleton =
            SkeletonAsset::from_rest_pose(vec![rest_joint("solo", None, Motor::identity(), false)])
                .unwrap();
        let mut wrong_pose = Pose::new(&wrong_skeleton);
        assert_eq!(
            controller.update(TICK, &clips, &wrong_skeleton, &mut wrong_pose),
            Err(ControllerError::LengthMismatch {
                expected: 4,
                actual: 1
            })
        );
        assert_eq!(
            controller.update(TICK, &[&a], &skeleton, &mut Pose::new(&wrong_skeleton)),
            Err(ControllerError::LengthMismatch {
                expected: 4,
                actual: 1
            })
        );
        // A clip with a different track count at the same index fails the
        // pre-flight binding check without touching the pose.
        let retargeted = clip(
            "retargeted",
            1.0,
            vec![spin_track(1, 0.0, 1.0), spin_track(2, 0.0, 1.0)],
            Vec::new(),
        );
        assert_eq!(
            controller.update(TICK, &[&retargeted], &skeleton, &mut pose),
            Err(ControllerError::Animation(AnimationError::LengthMismatch {
                expected: 1,
                actual: 2
            }))
        );
        assert_pose_eq(&pose, &before);
        assert_eq!(
            controller.force_state(5, &clips, &skeleton),
            Err(ControllerError::InvalidStateIndex { state: 5 })
        );

        let mut config = ControllerConfig::new(0);
        config.states = vec![State::clip("b", 0, LoopMode::Loop)];
        config.layers = vec![Layer::new(7, 1.0)];
        assert_eq!(
            AnimationController::new(&skeleton, &clips, config).err(),
            Some(ControllerError::InvalidLayerClip { layer: 0, clip: 7 })
        );
    }

    #[test]
    fn determinism_over_1000_ticks() {
        let idle = event_clip("idle", 1.0, vec![marker(0.1, EVENT_ID_FOOTSTEP)]);
        let walk = event_clip("walk", 1.0, vec![marker(0.5, EVENT_ID_FOOTSTEP)]);
        let attack = event_clip("attack", 0.6, vec![marker(0.3, EVENT_ID_HIT)]);
        let clips: Vec<&AnimationClip> = vec![&idle, &walk, &attack];
        let skeleton = test_skeleton();
        let states = vec![
            State::clip("idle", 0, LoopMode::Loop),
            State::clip("walk", 1, LoopMode::Loop),
            State::clip("attack", 2, LoopMode::Clamp),
        ];
        let transitions = vec![
            Transition::new(
                0,
                1,
                Condition::FloatGreater {
                    param: 0,
                    threshold: 0.5,
                },
                0.2,
            ),
            Transition::new(
                1,
                0,
                Condition::FloatLess {
                    param: 0,
                    threshold: 0.5,
                },
                0.2,
            ),
            Transition::new(0, 2, Condition::Trigger { param: 0 }, 0.1),
            Transition::new(2, 0, Condition::Always, 0.1),
        ];
        let build = || controller_for(&skeleton, &clips, states.clone(), transitions.clone());
        let run = |controller: &mut AnimationController, pose: &mut Pose| {
            let mut events: Vec<(u16, u16, u32, f64)> = Vec::new();
            for tick in 0..1000 {
                let speed = (tick % 100) as f32 * 0.02;
                controller.set_float(0, speed).unwrap();
                if tick % 37 == 0 {
                    controller.set_trigger(0).unwrap();
                }
                controller
                    .update(1.0 / 60.0, &clips, &skeleton, pose)
                    .unwrap();
                while let Some(event) = controller.pop_event() {
                    events.push((event.state, event.clip, event.id, event.time));
                }
            }
            events
        };

        let mut left = build();
        let mut right = build();
        let mut left_pose = Pose::new(&skeleton);
        let mut right_pose = Pose::new(&skeleton);
        let left_events = run(&mut left, &mut left_pose);
        let right_events = run(&mut right, &mut right_pose);

        assert_eq!(left_events, right_events);
        assert!(!left_events.is_empty());
        assert_pose_eq(&left_pose, &right_pose);
        assert_eq!(left.current_state(), right.current_state());
        assert_eq!(left.root_motion(), right.root_motion());
        assert_eq!(left.event_count(), right.event_count());
        assert_eq!(left.dropped_events(), right.dropped_events());
    }

    #[test]
    fn layer_mask_group_and_limits() {
        let mut mask = LayerMask::none();
        mask.set_group(&[0, 1], 0.5).unwrap();
        assert_eq!(mask.weight(0), 0.5);
        assert_eq!(mask.weight(1), 0.5);
        assert_eq!(mask.weight(2), 0.0);
        let err = mask.set_group(&[0], f32::NAN).unwrap_err();
        assert!(matches!(err, ControllerError::MaskWeight { .. }));
        let err = LayerMask::from_joints(&[MAX_JOINTS as u16], 1.0).unwrap_err();
        assert!(matches!(
            err,
            ControllerError::MaskJoint { joint } if joint == MAX_JOINTS as u16
        ));
        let err = LayerMask::from_slice(&[0.0; MAX_JOINTS + 1]).unwrap_err();
        assert!(matches!(err, ControllerError::TooManyMaskJoints { .. }));
    }

    #[test]
    fn sync_group_validation_and_json_roundtrip() {
        let g = LayerSyncGroup {
            phase: 0.25,
            speed: 1.5,
            enabled: true,
        };
        let json = g.to_json_value();
        let back = LayerSyncGroup::from_json_value(&json).unwrap();
        assert_eq!(g, back);

        let bad = LayerSyncGroup {
            phase: f32::NAN,
            speed: 1.0,
            enabled: true,
        };
        let err = bad.validate(0).unwrap_err();
        assert!(matches!(
            err,
            ControllerError::InvalidSyncGroup { index: 0, .. }
        ));
        let bad2 = LayerSyncGroup {
            phase: 0.0,
            speed: -1.0,
            enabled: true,
        };
        let err = bad2.validate(1).unwrap_err();
        assert!(matches!(
            err,
            ControllerError::InvalidSyncGroup { index: 1, .. }
        ));
    }

    #[test]
    fn layer_sync_aligns_phase_and_emits_layer_marker_events() {
        let base = spin_clip("base", 1, 0.0, 1.0);
        let mut layer_clip = spin_clip("layer", 1, 0.0, 1.0);
        layer_clip = AnimationClip::new(
            "layer",
            1.0,
            layer_clip.tracks().to_vec(),
            vec![crate::animation::EventMarker { time: 0.5, id: 7 }],
        )
        .unwrap();
        let clips: Vec<&AnimationClip> = vec![&base, &layer_clip];
        let skeleton = test_skeleton();
        let mut config = ControllerConfig::new(0);
        config.states = vec![State::clip("idle", 0, LoopMode::Loop)];
        config.layer_sync_groups = vec![LayerSyncGroup {
            phase: 0.0,
            speed: 1.0,
            enabled: true,
        }];
        config.layers = vec![Layer::new(1, 1.0).with_sync(0, 0.0)];
        let mut ctrl = AnimationController::new(&skeleton, &clips, config).unwrap();
        let mut pose = Pose::new(&skeleton);

        ctrl.update(0.25, &clips, &skeleton, &mut pose).unwrap();
        ctrl.update(0.25, &clips, &skeleton, &mut pose).unwrap(); // crosses 0.5
        let mut seen = Vec::new();
        while let Some(ev) = ctrl.pop_layer_event() {
            seen.push((ev.layer, ev.id, ev.time));
        }
        assert!(seen.contains(&(0, 7, 0.5)));
        assert_eq!(ctrl.dropped_layer_events(), 0);
    }

    #[test]
    fn layer_sync_rejects_invalid_refs_and_phase_offset() {
        let base = spin_clip("base", 1, 0.0, 1.0);
        let layer_clip = spin_clip("layer", 1, 0.0, 1.0);
        let clips: Vec<&AnimationClip> = vec![&base, &layer_clip];
        let skeleton = test_skeleton();
        let mut config = ControllerConfig::new(0);
        config.states = vec![State::clip("idle", 0, LoopMode::Loop)];
        config.layers = vec![Layer::new(1, 1.0).with_sync(1, 0.0)];
        let err = AnimationController::new(&skeleton, &clips, config).unwrap_err();
        assert!(matches!(
            err,
            ControllerError::InvalidLayerSync { layer: 0, group: 1 }
        ));

        let mut config = ControllerConfig::new(0);
        config.states = vec![State::clip("idle", 0, LoopMode::Loop)];
        config.layer_sync_groups = vec![LayerSyncGroup::new()];
        config.layers = vec![Layer::new(1, 1.0).with_sync(0, f32::NAN)];
        let err = AnimationController::new(&skeleton, &clips, config).unwrap_err();
        assert!(matches!(
            err,
            ControllerError::InvalidLayerPhaseOffset { layer: 0 }
        ));
    }

    #[test]
    #[ignore = "manual performance benchmark; run with --ignored --nocapture"]
    fn bench_layer_sync_smoke() {
        let base = spin_clip("base", 1, 0.0, 1.0);
        let layer_clip = spin_clip("layer", 1, 0.0, 1.0);
        let clips: Vec<&AnimationClip> = vec![&base, &layer_clip];
        let skeleton = test_skeleton();
        let mut config = ControllerConfig::new(0);
        config.states = vec![State::clip("idle", 0, LoopMode::Loop)];
        config.layer_sync_groups = vec![LayerSyncGroup {
            phase: 0.0,
            speed: 1.0,
            enabled: true,
        }];
        config.layers = vec![Layer::new(1, 1.0).with_sync(0, 0.25)];
        let mut ctrl = AnimationController::new(&skeleton, &clips, config).unwrap();
        let mut pose = Pose::new(&skeleton);
        for _ in 0..10_000 {
            ctrl.update(1.0 / 60.0, &clips, &skeleton, &mut pose)
                .unwrap();
        }
        eprintln!("bench_layer_sync_smoke ok");
    }
    #[test]
    fn events_not_emitted_on_reverse_and_cycles_wrap() {
        let idle = spin_clip("idle", 1, 0.0, 1.0);
        let clips: Vec<&AnimationClip> = vec![&idle];
        let skeleton = test_skeleton();
        let mut config = ControllerConfig::new(0);
        config.states = vec![State::clip("idle", 0, LoopMode::Loop)];
        let mut ctrl = AnimationController::new(&skeleton, &clips, config).unwrap();
        let mut pose = Pose::new(&skeleton);

        ctrl.set_speed(-1.0).unwrap();
        ctrl.update(TICK, &clips, &skeleton, &mut pose).unwrap();
        assert_eq!(ctrl.event_count(), 0);
        assert_eq!(ctrl.dropped_events(), 0);
    }
    #[test]
    fn error_display_and_source() {
        let library = ControllerError::Animation(AnimationError::EmptyName);
        assert!(library.to_string().contains("clip error"));
        assert!(library.source().is_some());
        let ga = ControllerError::Ga(GaError::NonFinite);
        assert!(ga.to_string().contains("geometric algebra"));
        assert!(ga.source().is_some());
        let skeleton = ControllerError::Skeleton(SkeletonError::EmptySkeleton);
        assert!(skeleton.to_string().contains("skeleton error"));
        assert!(skeleton.source().is_some());
        assert!(ControllerError::NonFiniteInput.source().is_none());
        let display = ControllerError::InvalidStateClip { state: 1, clip: 7 }.to_string();
        assert!(display.contains("state 1"));
        assert!(display.contains("clip 7"));
        assert!(ControllerError::TooManyStates { count: 99 }
            .to_string()
            .contains("99"));
    }

    #[test]
    fn layer_mask_set_group_rejects_invalid_joint_without_mutation() {
        let mut mask = LayerMask::none();
        mask.set(0, 0.5).unwrap();
        let before = mask.clone();
        assert_eq!(
            mask.set_group(&[0, MAX_JOINTS as u16], 1.0),
            Err(ControllerError::MaskJoint {
                joint: MAX_JOINTS as u16
            })
        );
        assert_eq!(mask, before);
    }

    #[test]
    fn nla_strip_with_overflowing_end_is_rejected() {
        let clip = spin_clip("clip", 1, 0.0, 1.0);
        let clips: Vec<&AnimationClip> = vec![&clip];
        let skeleton = test_skeleton();
        let strip = NlaStrip {
            clip: 0,
            source_in: 0.0,
            start: 1.0e308,
            duration: 1.0e308,
            speed: 1.0,
            weight: 1.0,
            blend_mode: NlaBlendMode::Replace,
            loop_mode: LoopMode::Clamp,
        };
        let track = NlaTrack::from_strips(vec![strip]).unwrap();
        let mut pose = Pose::new(&skeleton);
        assert!(track
            .sample_pose(0.0, &clips, &skeleton, &mut pose)
            .is_err());
    }

    #[test]
    fn nla_strip_sampling_with_overflowing_local_time_is_rejected() {
        let clip = spin_clip("clip", 1, 0.0, 1.0);
        let clips: Vec<&AnimationClip> = vec![&clip];
        let skeleton = test_skeleton();
        let strip = NlaStrip {
            clip: 0,
            source_in: 0.0,
            start: 0.0,
            duration: 1.0e300,
            speed: 1.0e308,
            weight: 1.0,
            blend_mode: NlaBlendMode::Replace,
            loop_mode: LoopMode::Clamp,
        };
        let track = NlaTrack::from_strips(vec![strip]).unwrap();
        let mut pose = Pose::new(&skeleton);
        assert!(matches!(
            track.sample_pose(1.0e10, &clips, &skeleton, &mut pose),
            Err(ControllerError::NonFiniteInput)
        ));
    }
}
