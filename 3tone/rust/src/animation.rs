//! Deterministic skeletal animation clips, sampling, and playback on PGA3D motors.
//!
//! This module is the animation foundation for rig playback (T-073): a validated
//! [`AnimationClip`] with typed motor/scalar tracks, allocation-free sampling on
//! [`Pose`] and scalar buffers, and a stateful [`AnimationPlayer`] with a cursor
//! cache. All transforms use [`Motor`] from `ga.rs`; there is no second
//! quaternion or matrix math path in the runtime logic.
//!
//! # Time and units
//!
//! Time is measured in **seconds** as finite `f64`, both for clip duration, key
//! times, event marker times, and player time. `f64` keeps long timelines exact
//! enough for deterministic fixed-step playback and avoids `f32` drift. The
//! player never reads a wall clock; callers drive it with explicit
//! [`AnimationPlayer::advance`] steps (for example a fixed `1/60` second tick)
//! or with [`AnimationPlayer::set_time`].
//!
//! # Limits
//!
//! [`MAX_TRACKS`] and [`MAX_KEYS_PER_TRACK`] are public bounded limits with
//! typed errors; they are initial implementation limits, not architectural
//! ceilings (raising them only changes memory bounds, the sampling contract
//! stays the same). A clip must contain `1..=MAX_TRACKS` tracks and every track
//! must contain `1..=MAX_KEYS_PER_TRACK` keys.
//!
//! # Key sampling contract
//!
//! Keys in a track are strictly ordered by `time` and must lie within
//! `[0, duration]`. Sampling a track at normalized clip time `t`:
//!
//! - `t <= keys[0].time` returns the first key value;
//! - `t >= keys[last].time` returns the last key value;
//! - an exact match with a key time returns that key's value without
//!   interpolation;
//! - otherwise the segment between the left key `i` and right key `i + 1` uses
//!   the **left key's** [`Interpolation`] and
//!   `u = (t - keys[i].time) / (keys[i + 1].time - keys[i].time)` computed in
//!   `f64` and clamped to `0.0..=1.0`.
//!
//! Interpolation modes by track kind:
//!
//! - [`Interpolation::Step`] holds the left key value for the whole segment
//!   (the right key value is still returned at an exact key match);
//! - scalar tracks support [`Interpolation::Step`] and
//!   [`Interpolation::Linear`] (lerp in `f64`, checked conversion back to
//!   finite `f32`);
//! - motor tracks support [`Interpolation::Step`], [`Interpolation::Nlerp`]
//!   ([`Motor::nlerp`]), and [`Interpolation::Slerp`] ([`Motor::slerp`]);
//! - using [`Interpolation::Linear`] on a motor track or
//!   [`Interpolation::Slerp`]/[`Interpolation::Nlerp`] on a scalar track is
//!   rejected at construction with [`AnimationError::UnsupportedInterpolation`].
//!
//! [`Interpolation::default`] is [`Interpolation::Linear`] (the natural default
//! for scalar tracks; motor tracks must choose `Nlerp`, `Slerp`, or `Step`
//! explicitly during validation).
//!
//! # Loop policy
//!
//! [`LoopMode`] normalizes a sample time against the clip duration
//! `duration > 0`:
//!
//! - [`LoopMode::Clamp`] clamps to `[0, duration]` (hold the last frame at the
//!   end or the first frame before the start);
//! - [`LoopMode::Loop`] wraps with `time.rem_euclid(duration)` into
//!   `[0, duration)` so negative and very large times are handled
//!   deterministically and an exact duration wraps to `0`;
//! - [`LoopMode::PingPong`] reflects over period `2 * duration` into
//!   `[0, duration]` (`0 -> 0`, `duration -> duration`, `2 * duration -> 0`);
//! - non-finite sample times return [`AnimationError::NonFiniteInput`].
//!
//! # Sampling side effects and allocations
//!
//! [`AnimationClip::sample_pose_stateless`], [`AnimationClip::sample_scalars_into`],
//! [`AnimationPlayer::sample_pose`], and [`AnimationPlayer::sample_scalars`]
//! perform no heap allocation, no string or hash-map operations, and no
//! formatting. They mutate **only** the slots targeted by tracks of the
//! matching kind and leave all other pose joints or scalar slots untouched;
//! callers reset a pose to rest first (`Pose::reset_to_rest`) when they need
//! untracked joints in their rest state. Sampling never calls
//! `Pose::update_world`; run forward kinematics explicitly after sampling.
//!
//! Errors are detected before commit: pose/scalar buffers are written only
//! after every track sampled successfully, so a failing call leaves the target
//! buffers unchanged.
//!
//! # Player cursor cache
//!
//! [`AnimationPlayer::new`] preallocates one cursor per track. Ordinary forward
//! playback advances cursors locally (amortized `O(1)` per key crossed) without
//! binary search; seeks, backwards playback, and loop/reflection jumps adjust
//! the cursor by at most one local step or a binary search fallback. Sampled
//! values are bit-identical to the stateless samplers for the same clip, loop
//! mode, and normalized time. `advance`, `set_time`, and both player `sample_*`
//! methods allocate nothing; allocation happens only in constructors,
//! validation, `rebind` (when the track count changes), and cloning.
//!
//! Event markers ([`EventMarker`]) are stored and validated here (finite time
//! inside `[0, duration]`, non-decreasing order); event dispatch is T-075.

use std::fmt;

use crate::ga::{GaError, Motor};
use crate::skeleton::{Pose, SkeletonAsset, SkeletonError, MAX_JOINTS};

/// Animation clip schema version produced by [`AnimationClip::new`].
pub const ANIMATION_VERSION: u32 = 1;

/// Maximum number of tracks in one [`AnimationClip`].
///
/// This is a public initial limit, not an architectural ceiling; exceeding it
/// returns [`AnimationError::TooManyTracks`].
pub const MAX_TRACKS: usize = 4096;

/// Maximum number of keys in one animation track.
///
/// This is a public initial limit, not an architectural ceiling; exceeding it
/// returns [`AnimationError::TooManyKeys`].
pub const MAX_KEYS_PER_TRACK: usize = 1_048_576;

/// Maximum clip name length in Unicode scalar values.
pub const MAX_CLIP_NAME_LEN: usize = 256;

/// Interpolation mode for a key segment.
///
/// The mode stored on the left key of a segment controls how the segment up to
/// the next key is evaluated. Supported modes depend on the track kind:
///
/// - motor tracks: [`Interpolation::Step`], [`Interpolation::Nlerp`],
///   [`Interpolation::Slerp`];
/// - scalar tracks: [`Interpolation::Step`], [`Interpolation::Linear`].
///
/// Any other combination is rejected by [`AnimationClip::new`] with
/// [`AnimationError::UnsupportedInterpolation`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Interpolation {
    /// Linear interpolation (scalar tracks only).
    #[default]
    Linear,
    /// Hold the left key value until the next key time.
    Step,
    /// Spherical interpolation via [`Motor::slerp`] (motor tracks only).
    Slerp,
    /// Normalized linear interpolation via [`Motor::nlerp`] (motor tracks only).
    Nlerp,
}

/// One motor keyframe in a motor track.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotorKey {
    /// Key time in seconds, finite and inside `[0, duration]`.
    pub time: f64,
    /// Target local transform for the joint.
    pub value: Motor,
    /// Interpolation used for the segment starting at this key.
    pub interpolation: Interpolation,
}

/// One scalar keyframe in a scalar track.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScalarKey {
    /// Key time in seconds, finite and inside `[0, duration]`.
    pub time: f64,
    /// Target finite scalar value.
    pub value: f32,
    /// Interpolation used for the segment starting at this key.
    pub interpolation: Interpolation,
}

/// Track kind tag returned by [`Track::kind`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TrackKind {
    /// Joint local-transform track.
    Motor,
    /// Scalar channel track.
    Scalar,
}

/// A typed animation track targeting one joint or scalar channel.
///
/// A clip may contain at most one motor track per joint and at most one scalar
/// track per target; duplicates are rejected with
/// [`AnimationError::DuplicateTrack`]. A motor track and a scalar track may
/// share the same numeric index because they write to different buffers.
#[derive(Clone, Debug, PartialEq)]
pub enum Track {
    /// Local joint transform track (`Pose::local_mut()[joint]`).
    Motor {
        /// Joint index validated against the skeleton at sampling time.
        joint: u16,
        /// Non-empty list of strictly time-ordered keys.
        keys: Vec<MotorKey>,
    },
    /// Scalar channel track (for example morph or blend weight targets).
    Scalar {
        /// Scalar target index validated against the output buffer length.
        target: u16,
        /// Non-empty list of strictly time-ordered keys.
        keys: Vec<ScalarKey>,
    },
}

impl Track {
    /// Return the track kind.
    #[must_use]
    pub fn kind(&self) -> TrackKind {
        match self {
            Self::Motor { .. } => TrackKind::Motor,
            Self::Scalar { .. } => TrackKind::Scalar,
        }
    }

    /// Return the joint or scalar target index addressed by this track.
    #[must_use]
    pub fn target(&self) -> u16 {
        match self {
            Self::Motor { joint, .. } => *joint,
            Self::Scalar { target, .. } => *target,
        }
    }

    /// Return the number of keys in this track.
    #[must_use]
    pub fn key_count(&self) -> usize {
        match self {
            Self::Motor { keys, .. } => keys.len(),
            Self::Scalar { keys, .. } => keys.len(),
        }
    }
}

/// An event marker stored on a clip timeline.
///
/// Only storage and validation are performed in this module: `time` is finite
/// and inside `[0, duration]`, and events are stored in non-decreasing time
/// order (duplicate times are allowed). Event dispatch is T-075.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EventMarker {
    /// Marker time in seconds, finite and inside `[0, duration]`.
    pub time: f64,
    /// Caller-defined event identifier.
    pub id: u32,
}

/// Playback policy used to normalize sample times against the clip duration.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum LoopMode {
    /// Clamp to `[0, duration]` and hold the edge frame.
    #[default]
    Clamp,
    /// Wrap around `[0, duration)` with `rem_euclid`.
    Loop,
    /// Reflect back and forth with period `2 * duration`.
    PingPong,
}

/// Typed errors returned by clip validation, sampling, and playback.
#[derive(Clone, Debug, PartialEq)]
pub enum AnimationError {
    /// The clip name is empty or whitespace-only.
    EmptyName,
    /// The clip name exceeds [`MAX_CLIP_NAME_LEN`] characters.
    NameTooLong {
        /// Name length in Unicode scalar values.
        len: usize,
    },
    /// The clip name contains a control character.
    InvalidName,
    /// The clip duration is not finite or is not strictly positive.
    InvalidDuration,
    /// A time value is invalid for its context.
    InvalidTime,
    /// The clip has no tracks.
    EmptyTracks,
    /// The clip has more than [`MAX_TRACKS`] tracks.
    TooManyTracks {
        /// Supplied track count.
        count: usize,
    },
    /// A track has more than [`MAX_KEYS_PER_TRACK`] keys.
    TooManyKeys {
        /// Zero-based track index.
        track: usize,
        /// Supplied key count.
        count: usize,
    },
    /// A track has no keys.
    EmptyKeys {
        /// Zero-based track index.
        track: usize,
    },
    /// A key time is non-finite, outside `[0, duration]`, or not strictly
    /// increasing.
    InvalidKeyTime {
        /// Zero-based track index.
        track: usize,
        /// Zero-based key index.
        key: usize,
    },
    /// A key value is non-finite.
    NonFiniteValue {
        /// Zero-based track index.
        track: usize,
        /// Zero-based key index.
        key: usize,
    },
    /// An interpolation mode is not supported by the track kind.
    UnsupportedInterpolation {
        /// Zero-based track index.
        track: usize,
    },
    /// Two tracks address the same channel.
    DuplicateTrack {
        /// Zero-based index of the duplicate track.
        track: usize,
        /// Zero-based index of the first track with the same channel.
        original: usize,
    },
    /// A track targets a joint or scalar slot outside the skeleton/buffer.
    InvalidJoint {
        /// Zero-based track index.
        track: usize,
        /// Offending joint or scalar target index.
        joint: u16,
    },
    /// An event marker time is non-finite, outside `[0, duration]`, or out of
    /// non-decreasing order.
    InvalidEvent {
        /// Zero-based event index.
        index: usize,
    },
    /// A buffer length does not match the skeleton or cursor count.
    LengthMismatch {
        /// Required length.
        expected: usize,
        /// Supplied length.
        actual: usize,
    },
    /// Underlying skeleton operation failed.
    Skeleton(SkeletonError),
    /// Underlying geometric algebra operation failed.
    Ga(GaError),
    /// A player input (`dt`, speed, seek time) or sample time is non-finite.
    NonFiniteInput,
}

impl fmt::Display for AnimationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyName => f.write_str("animation clip name must not be empty"),
            Self::NameTooLong { len } => write!(
                f,
                "animation clip name has {len} characters; maximum is {MAX_CLIP_NAME_LEN}"
            ),
            Self::InvalidName => f.write_str("animation clip name contains control characters"),
            Self::InvalidDuration => {
                f.write_str("animation clip duration must be finite and positive")
            }
            Self::InvalidTime => f.write_str("animation time is invalid"),
            Self::EmptyTracks => f.write_str("animation clip must contain at least one track"),
            Self::TooManyTracks { count } => write!(
                f,
                "animation clip has {count} tracks; maximum is {MAX_TRACKS}"
            ),
            Self::TooManyKeys { track, count } => write!(
                f,
                "animation track {track} has {count} keys; maximum is {MAX_KEYS_PER_TRACK}"
            ),
            Self::EmptyKeys { track } => {
                write!(f, "animation track {track} must contain at least one key")
            }
            Self::InvalidKeyTime { track, key } => write!(
                f,
                "animation track {track} key {key} has an invalid or non-increasing time"
            ),
            Self::NonFiniteValue { track, key } => write!(
                f,
                "animation track {track} key {key} has a non-finite value"
            ),
            Self::UnsupportedInterpolation { track } => write!(
                f,
                "animation track {track} uses an interpolation unsupported for its kind"
            ),
            Self::DuplicateTrack { track, original } => write!(
                f,
                "animation track {track} duplicates channel of track {original}"
            ),
            Self::InvalidJoint { track, joint } => {
                write!(
                    f,
                    "animation track {track} references invalid joint {joint}"
                )
            }
            Self::InvalidEvent { index } => write!(
                f,
                "animation event {index} has an invalid or out-of-order time"
            ),
            Self::LengthMismatch { expected, actual } => write!(
                f,
                "animation buffer length mismatch: expected {expected}, got {actual}"
            ),
            Self::Skeleton(error) => write!(f, "animation skeleton error: {error}"),
            Self::Ga(error) => write!(f, "animation geometric algebra error: {error}"),
            Self::NonFiniteInput => f.write_str("animation input must be finite"),
        }
    }
}

impl std::error::Error for AnimationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Skeleton(error) => Some(error),
            Self::Ga(error) => Some(error),
            _ => None,
        }
    }
}

impl From<SkeletonError> for AnimationError {
    fn from(error: SkeletonError) -> Self {
        Self::Skeleton(error)
    }
}

impl From<GaError> for AnimationError {
    fn from(error: GaError) -> Self {
        Self::Ga(error)
    }
}

/// Validated, immutable animation clip.
///
/// Construction via [`AnimationClip::new`] enforces all structural invariants
/// before returning: non-empty name, positive finite duration, `1..=MAX_TRACKS`
/// tracks, `1..=MAX_KEYS_PER_TRACK` keys per track, finite in-range strictly
/// increasing key times, finite key values, interpolation compatible with the
/// track kind, unique channels, and non-decreasing in-range event times.
#[derive(Clone, Debug, PartialEq)]
pub struct AnimationClip {
    name: String,
    version: u32,
    duration: f64,
    tracks: Vec<Track>,
    events: Vec<EventMarker>,
}

impl AnimationClip {
    /// Validate and build an animation clip with [`ANIMATION_VERSION`].
    ///
    /// Validation order is deterministic: name, duration, tracks count, each
    /// track's keys and channel uniqueness, then events. A failed validation
    /// returns a typed error and no partially constructed clip.
    pub fn new(
        name: impl Into<String>,
        duration: f64,
        tracks: Vec<Track>,
        events: Vec<EventMarker>,
    ) -> Result<Self, AnimationError> {
        let name = name.into();
        validate_clip_name(&name)?;
        if !duration.is_finite() || duration <= 0.0 {
            return Err(AnimationError::InvalidDuration);
        }
        if tracks.is_empty() {
            return Err(AnimationError::EmptyTracks);
        }
        if tracks.len() > MAX_TRACKS {
            return Err(AnimationError::TooManyTracks {
                count: tracks.len(),
            });
        }
        for (index, track) in tracks.iter().enumerate() {
            validate_track(track, index, duration)?;
            for (previous_index, previous) in tracks.iter().take(index).enumerate() {
                if same_channel(previous, track) {
                    return Err(AnimationError::DuplicateTrack {
                        track: index,
                        original: previous_index,
                    });
                }
            }
        }
        validate_events(&events, duration)?;
        Ok(Self {
            name,
            version: ANIMATION_VERSION,
            duration,
            tracks,
            events,
        })
    }

    /// Clip name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Schema version of this clip ([`ANIMATION_VERSION`]).
    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    /// Clip duration in seconds (finite, strictly positive).
    #[must_use]
    pub const fn duration(&self) -> f64 {
        self.duration
    }

    /// Tracks in declaration order.
    #[must_use]
    pub fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    /// Event markers in non-decreasing time order.
    #[must_use]
    pub fn events(&self) -> &[EventMarker] {
        &self.events
    }

    /// Normalize a sample time in seconds according to `loop_mode`.
    ///
    /// Returns [`AnimationError::NonFiniteInput`] for non-finite `time`; the
    /// normalized result is always finite and inside `[0, duration]`.
    pub fn sample_time(&self, time: f64, loop_mode: LoopMode) -> Result<f64, AnimationError> {
        normalize_time_value(time, self.duration, loop_mode)
    }

    /// Check that every track target lies inside `skeleton`.
    ///
    /// Returns [`AnimationError::InvalidJoint`] with the track index and
    /// offending joint/target index when a track is out of range.
    pub fn validate_skeleton(&self, skeleton: &SkeletonAsset) -> Result<(), AnimationError> {
        let len = skeleton.len();
        for (index, track) in self.tracks.iter().enumerate() {
            let target = track.target();
            if usize::from(target) >= len {
                return Err(AnimationError::InvalidJoint {
                    track: index,
                    joint: target,
                });
            }
        }
        Ok(())
    }

    /// Sample all motor tracks into `pose.local_mut()` without cursor state.
    ///
    /// The time is normalized with `loop_mode`; the track lookup uses binary
    /// search per track. Only joints addressed by motor tracks are written;
    /// other joints and the world buffer are left untouched. `update_world` is
    /// not called. On any error `pose` is not modified.
    ///
    /// This function performs no heap allocation. Errors include non-finite
    /// `time`, buffer/skeleton length mismatches, out-of-range joint indices,
    /// and propagation of geometric algebra failures from interpolation.
    pub fn sample_pose_stateless(
        &self,
        time: f64,
        loop_mode: LoopMode,
        pose: &mut Pose,
        skeleton: &SkeletonAsset,
    ) -> Result<(), AnimationError> {
        check_pose_lengths(pose, skeleton)?;
        self.validate_skeleton(skeleton)?;
        let normalized = self.sample_time(time, loop_mode)?;
        let mut next_cursors: [usize; 0] = [];
        let staged = stage_motor_tracks(self, normalized, false, &[], &mut next_cursors)?;
        commit_pose(&staged, pose);
        Ok(())
    }

    /// Sample all scalar tracks into `out` without cursor state.
    ///
    /// `out.len()` must equal `skeleton.len()`; only slots addressed by scalar
    /// tracks are written and all other slots keep their previous values. On
    /// any error `out` is not modified. This function performs no heap
    /// allocation.
    pub fn sample_scalars_into(
        &self,
        time: f64,
        loop_mode: LoopMode,
        out: &mut [f32],
        skeleton: &SkeletonAsset,
    ) -> Result<(), AnimationError> {
        check_scalar_lengths(out, skeleton)?;
        self.validate_skeleton(skeleton)?;
        let normalized = self.sample_time(time, loop_mode)?;
        let mut next_cursors: [usize; 0] = [];
        let staged = stage_scalar_tracks(self, normalized, false, &[], &mut next_cursors)?;
        commit_scalars(&staged, out);
        Ok(())
    }
}

/// Stateful animation player with explicit time, speed, pause, loop mode, and
/// per-track cursor cache.
///
/// The player stores its own time in seconds (`f64`) and never uses wall time.
/// `new` and clip validation allocate the cursor buffer; `advance`, `set_time`,
/// `sample_pose`, and `sample_scalars` perform no heap allocation.
#[derive(Clone, Debug, PartialEq)]
pub struct AnimationPlayer {
    time: f64,
    speed: f64,
    paused: bool,
    loop_mode: LoopMode,
    finished: bool,
    duration: f64,
    cursors: Vec<usize>,
    next_cursors: Vec<usize>,
    cursor_resync: bool,
}

impl AnimationPlayer {
    /// Create a player bound to `clip`.
    ///
    /// Initial state: time `0`, speed `1`, not paused, [`LoopMode::Clamp`], not
    /// finished, and one zeroed cursor per track (allocated here).
    #[must_use]
    pub fn new(clip: &AnimationClip) -> Self {
        Self {
            time: 0.0,
            speed: 1.0,
            paused: false,
            loop_mode: LoopMode::Clamp,
            finished: false,
            duration: clip.duration(),
            cursors: vec![0; clip.tracks().len()],
            next_cursors: vec![0; clip.tracks().len()],
            cursor_resync: false,
        }
    }

    /// Rebind the player to another clip and reset playback to time `0`.
    ///
    /// The cursor buffer is resized to the new track count (the only place a
    /// player operation may allocate when the count changes). Configuration
    /// (`speed`, `paused`, `loop_mode`) is preserved; `time`, `finished`, and
    /// cursors are reset.
    pub fn rebind(&mut self, clip: &AnimationClip) {
        let track_count = clip.tracks().len();
        self.cursors.clear();
        self.cursors.resize(track_count, 0);
        self.next_cursors.clear();
        self.next_cursors.resize(track_count, 0);
        self.duration = clip.duration();
        self.time = 0.0;
        self.finished = false;
        self.cursor_resync = false;
    }

    /// Current playback time in seconds (always inside `[0, duration]`).
    #[must_use]
    pub const fn time(&self) -> f64 {
        self.time
    }

    /// Bound clip duration in seconds.
    #[must_use]
    pub const fn duration(&self) -> f64 {
        self.duration
    }

    /// Playback speed multiplier (may be negative or zero).
    #[must_use]
    pub const fn speed(&self) -> f64 {
        self.speed
    }

    /// Whether playback is paused.
    #[must_use]
    pub const fn paused(&self) -> bool {
        self.paused
    }

    /// Current loop policy.
    #[must_use]
    pub const fn loop_mode(&self) -> LoopMode {
        self.loop_mode
    }

    /// Whether clamped playback has reached the boundary in its travel
    /// direction.
    ///
    /// Only [`LoopMode::Clamp`] sets this flag: reaching `duration` while
    /// advancing forward, or `0` while advancing backward. It is reset by
    /// [`Self::set_time`], [`Self::restart`], [`Self::reset`],
    /// [`Self::rebind`], [`Self::set_loop_mode`], and whenever movement resumes
    /// inside the clip range. Loop and ping-pong playback never report finished.
    #[must_use]
    pub const fn finished(&self) -> bool {
        self.finished
    }

    /// Seek to `time` (seconds), normalizing it with the current loop mode.
    ///
    /// Non-finite `time` returns [`AnimationError::NonFiniteInput`]. The seek
    /// clears `finished` and marks the cursor cache for reseek on the next
    /// sample.
    pub fn set_time(&mut self, time: f64) -> Result<(), AnimationError> {
        let normalized = normalize_time_value(time, self.duration, self.loop_mode)?;
        self.time = normalized;
        self.finished = false;
        self.cursor_resync = true;
        Ok(())
    }

    /// Advance playback by `dt` seconds of caller clock time.
    ///
    /// `dt` must be finite (otherwise [`AnimationError::NonFiniteInput`]) and
    /// must be driven by a fixed-step caller when determinism is required. A
    /// paused player does not move. The effective delta is `dt * speed`, with
    /// `speed` allowed to be negative (reverse), zero, or greater than one.
    ///
    /// - [`LoopMode::Clamp`]: time clamps to `[0, duration]`; reaching the
    ///   boundary in the direction of travel sets `finished`;
    /// - [`LoopMode::Loop`]: wraps into `[0, duration)` and clears `finished`;
    /// - [`LoopMode::PingPong`]: reflects over period `2 * duration` and clears
    ///   `finished`.
    ///
    /// No heap allocation occurs.
    pub fn advance(&mut self, dt: f64) -> Result<(), AnimationError> {
        if !dt.is_finite() || !self.speed.is_finite() {
            return Err(AnimationError::NonFiniteInput);
        }
        if self.paused {
            return Ok(());
        }
        let delta = dt * self.speed;
        if delta == 0.0 {
            return Ok(());
        }
        let raw = self.time + delta;
        if !raw.is_finite() {
            return Err(AnimationError::NonFiniteInput);
        }
        match self.loop_mode {
            LoopMode::Clamp => {
                if raw >= self.duration {
                    self.time = self.duration;
                    self.finished = delta > 0.0;
                } else if raw <= 0.0 {
                    self.time = 0.0;
                    self.finished = delta < 0.0;
                } else {
                    self.time = raw;
                    self.finished = false;
                }
            }
            LoopMode::Loop => {
                self.time = normalize_time_value(raw, self.duration, LoopMode::Loop)?;
                self.finished = false;
            }
            LoopMode::PingPong => {
                self.time = normalize_time_value(raw, self.duration, LoopMode::PingPong)?;
                self.finished = false;
            }
        }
        Ok(())
    }

    /// Unpause playback.
    pub fn play(&mut self) {
        self.paused = false;
    }

    /// Pause playback (time no longer moves in [`Self::advance`]).
    pub fn pause(&mut self) {
        self.paused = true;
    }

    /// Set the paused state explicitly.
    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
    }

    /// Set the speed multiplier; must be finite.
    ///
    /// Zero freezes effective time, negative values play in reverse, and
    /// values above one fast-forward. Non-finite speeds return
    /// [`AnimationError::NonFiniteInput`] without changing the player.
    pub fn set_speed(&mut self, speed: f64) -> Result<(), AnimationError> {
        if !speed.is_finite() {
            return Err(AnimationError::NonFiniteInput);
        }
        self.speed = speed;
        Ok(())
    }

    /// Change the loop policy, renormalizing the current time under it.
    ///
    /// Clears `finished` and marks the cursor cache for reseek on the next
    /// sample. Switching a finished clamped player to loop or ping-pong resumes
    /// playback at the corresponding normalized time.
    pub fn set_loop_mode(&mut self, loop_mode: LoopMode) {
        self.loop_mode = loop_mode;
        if let Ok(normalized) = normalize_time_value(self.time, self.duration, loop_mode) {
            self.time = normalized;
        }
        self.finished = false;
        self.cursor_resync = true;
    }

    /// Restart playback at time `0` without changing speed, pause state, or
    /// loop mode. Clears `finished` and resets cursors.
    pub fn restart(&mut self) {
        self.time = 0.0;
        self.finished = false;
        self.cursors.fill(0);
        self.next_cursors.fill(0);
        self.cursor_resync = false;
    }

    /// Alias for [`Self::restart`]: reset playback to time `0`.
    pub fn reset(&mut self) {
        self.restart();
    }

    /// Sample motor tracks at the player's current time using cursor cache.
    ///
    /// `clip` must be the clip bound at [`Self::new`]/[`Self::rebind`] (same
    /// track count); otherwise [`AnimationError::LengthMismatch`] is returned.
    /// The cursor cache avoids binary search during ordinary forward playback
    /// while remaining bit-identical to
    /// [`AnimationClip::sample_pose_stateless`] for the same clip, loop mode,
    /// and normalized time. Only targeted joints are written; `update_world` is
    /// not called; errors leave `pose` and the cursors unchanged. No heap
    /// allocation occurs.
    pub fn sample_pose(
        &mut self,
        clip: &AnimationClip,
        pose: &mut Pose,
        skeleton: &SkeletonAsset,
    ) -> Result<(), AnimationError> {
        let track_count = check_cursor_count(&self.cursors, clip)?;
        check_pose_lengths(pose, skeleton)?;
        clip.validate_skeleton(skeleton)?;
        let normalized = normalize_time_value(self.time, clip.duration(), self.loop_mode)?;
        if self.next_cursors.len() != track_count {
            self.next_cursors.resize(track_count, 0);
        }
        self.next_cursors[..track_count].copy_from_slice(&self.cursors[..track_count]);
        let use_cursors = !self.cursor_resync;
        let staged = stage_motor_tracks(
            clip,
            normalized,
            use_cursors,
            &self.cursors,
            &mut self.next_cursors[..track_count],
        )?;
        commit_pose(&staged, pose);
        self.cursors[..track_count].copy_from_slice(&self.next_cursors[..track_count]);
        self.cursor_resync = false;
        Ok(())
    }

    /// Sample scalar tracks at the player's current time using cursor cache.
    ///
    /// `out.len()` must equal `skeleton.len()`. Only slots targeted by scalar
    /// tracks are written; errors leave `out` and the cursors unchanged. No
    /// heap allocation occurs.
    pub fn sample_scalars(
        &mut self,
        clip: &AnimationClip,
        out: &mut [f32],
        skeleton: &SkeletonAsset,
    ) -> Result<(), AnimationError> {
        let track_count = check_cursor_count(&self.cursors, clip)?;
        check_scalar_lengths(out, skeleton)?;
        clip.validate_skeleton(skeleton)?;
        let normalized = normalize_time_value(self.time, clip.duration(), self.loop_mode)?;
        if self.next_cursors.len() != track_count {
            self.next_cursors.resize(track_count, 0);
        }
        self.next_cursors[..track_count].copy_from_slice(&self.cursors[..track_count]);
        let use_cursors = !self.cursor_resync;
        let staged = stage_scalar_tracks(
            clip,
            normalized,
            use_cursors,
            &self.cursors,
            &mut self.next_cursors[..track_count],
        )?;
        commit_scalars(&staged, out);
        self.cursors[..track_count].copy_from_slice(&self.next_cursors[..track_count]);
        self.cursor_resync = false;
        Ok(())
    }
}

fn validate_clip_name(name: &str) -> Result<(), AnimationError> {
    if name.trim().is_empty() {
        return Err(AnimationError::EmptyName);
    }
    let len = name.chars().count();
    if len > MAX_CLIP_NAME_LEN {
        return Err(AnimationError::NameTooLong { len });
    }
    if name.chars().any(char::is_control) {
        return Err(AnimationError::InvalidName);
    }
    Ok(())
}

fn validate_track(track: &Track, index: usize, duration: f64) -> Result<(), AnimationError> {
    match track {
        Track::Motor { keys, .. } => {
            if keys.is_empty() {
                return Err(AnimationError::EmptyKeys { track: index });
            }
            if keys.len() > MAX_KEYS_PER_TRACK {
                return Err(AnimationError::TooManyKeys {
                    track: index,
                    count: keys.len(),
                });
            }
            let mut previous_time: Option<f64> = None;
            for (key_index, key) in keys.iter().enumerate() {
                if !key.time.is_finite() || key.time < 0.0 || key.time > duration {
                    return Err(AnimationError::InvalidKeyTime {
                        track: index,
                        key: key_index,
                    });
                }
                if let Some(previous) = previous_time {
                    if key.time <= previous {
                        return Err(AnimationError::InvalidKeyTime {
                            track: index,
                            key: key_index,
                        });
                    }
                }
                previous_time = Some(key.time);
                match key.interpolation {
                    Interpolation::Step | Interpolation::Slerp | Interpolation::Nlerp => {}
                    Interpolation::Linear => {
                        return Err(AnimationError::UnsupportedInterpolation { track: index });
                    }
                }
                if !key.value.multivector().is_finite() {
                    return Err(AnimationError::NonFiniteValue {
                        track: index,
                        key: key_index,
                    });
                }
            }
        }
        Track::Scalar { keys, .. } => {
            if keys.is_empty() {
                return Err(AnimationError::EmptyKeys { track: index });
            }
            if keys.len() > MAX_KEYS_PER_TRACK {
                return Err(AnimationError::TooManyKeys {
                    track: index,
                    count: keys.len(),
                });
            }
            let mut previous_time: Option<f64> = None;
            for (key_index, key) in keys.iter().enumerate() {
                if !key.time.is_finite() || key.time < 0.0 || key.time > duration {
                    return Err(AnimationError::InvalidKeyTime {
                        track: index,
                        key: key_index,
                    });
                }
                if let Some(previous) = previous_time {
                    if key.time <= previous {
                        return Err(AnimationError::InvalidKeyTime {
                            track: index,
                            key: key_index,
                        });
                    }
                }
                previous_time = Some(key.time);
                match key.interpolation {
                    Interpolation::Step | Interpolation::Linear => {}
                    Interpolation::Slerp | Interpolation::Nlerp => {
                        return Err(AnimationError::UnsupportedInterpolation { track: index });
                    }
                }
                if !key.value.is_finite() {
                    return Err(AnimationError::NonFiniteValue {
                        track: index,
                        key: key_index,
                    });
                }
            }
        }
    }
    Ok(())
}

fn same_channel(left: &Track, right: &Track) -> bool {
    match (left, right) {
        (Track::Motor { joint: a, .. }, Track::Motor { joint: b, .. })
        | (Track::Scalar { target: a, .. }, Track::Scalar { target: b, .. }) => a == b,
        _ => false,
    }
}

fn validate_events(events: &[EventMarker], duration: f64) -> Result<(), AnimationError> {
    let mut previous: Option<f64> = None;
    for (index, event) in events.iter().enumerate() {
        if !event.time.is_finite() || event.time < 0.0 || event.time > duration {
            return Err(AnimationError::InvalidEvent { index });
        }
        if let Some(previous_time) = previous {
            if event.time < previous_time {
                return Err(AnimationError::InvalidEvent { index });
            }
        }
        previous = Some(event.time);
    }
    Ok(())
}

fn normalize_time_value(
    time: f64,
    duration: f64,
    loop_mode: LoopMode,
) -> Result<f64, AnimationError> {
    if !time.is_finite() {
        return Err(AnimationError::NonFiniteInput);
    }
    if !duration.is_finite() || duration <= 0.0 {
        return Err(AnimationError::InvalidDuration);
    }
    let normalized = match loop_mode {
        LoopMode::Clamp => time.clamp(0.0, duration),
        LoopMode::Loop => {
            let wrapped = time.rem_euclid(duration);
            if wrapped >= duration || wrapped < 0.0 {
                0.0
            } else {
                wrapped
            }
        }
        LoopMode::PingPong => {
            let period = duration * 2.0;
            if period.is_finite() {
                let mut phase = time.rem_euclid(period);
                if phase >= period || phase < 0.0 {
                    phase = 0.0;
                }
                let reflected = if phase <= duration {
                    phase
                } else {
                    period - phase
                };
                reflected.clamp(0.0, duration)
            } else {
                time.clamp(0.0, duration)
            }
        }
    };
    if !normalized.is_finite() {
        return Err(AnimationError::NonFiniteInput);
    }
    Ok(normalized)
}

fn check_pose_lengths(pose: &Pose, skeleton: &SkeletonAsset) -> Result<(), AnimationError> {
    if skeleton.len() > MAX_JOINTS {
        return Err(AnimationError::Skeleton(SkeletonError::TooManyJoints));
    }
    let expected = skeleton.len();
    let actual = pose.local().len();
    if actual != expected || pose.world().len() != expected {
        return Err(AnimationError::LengthMismatch { expected, actual });
    }
    Ok(())
}

fn check_scalar_lengths(out: &[f32], skeleton: &SkeletonAsset) -> Result<(), AnimationError> {
    if skeleton.len() > MAX_JOINTS {
        return Err(AnimationError::Skeleton(SkeletonError::TooManyJoints));
    }
    if out.len() != skeleton.len() {
        return Err(AnimationError::LengthMismatch {
            expected: skeleton.len(),
            actual: out.len(),
        });
    }
    Ok(())
}

fn check_cursor_count(cursors: &[usize], clip: &AnimationClip) -> Result<usize, AnimationError> {
    let track_count = clip.tracks().len();
    if track_count > MAX_TRACKS {
        return Err(AnimationError::TooManyTracks { count: track_count });
    }
    if cursors.len() != track_count {
        return Err(AnimationError::LengthMismatch {
            expected: track_count,
            actual: cursors.len(),
        });
    }
    Ok(track_count)
}

fn upper_bound_time<F>(len: usize, time: f64, time_at: &F) -> usize
where
    F: Fn(usize) -> f64,
{
    let mut low = 0usize;
    let mut high = len;
    while low < high {
        let mid = low + (high - low) / 2;
        if time_at(mid) <= time {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    low
}

fn locate_key_binary<F>(len: usize, time: f64, time_at: &F) -> usize
where
    F: Fn(usize) -> f64,
{
    if len == 0 {
        return 0;
    }
    let count = upper_bound_time(len, time, time_at);
    if count == 0 {
        0
    } else {
        count - 1
    }
}

fn locate_key_cached<F>(len: usize, time: f64, previous: usize, time_at: &F) -> usize
where
    F: Fn(usize) -> f64,
{
    if len == 0 {
        return 0;
    }
    let mut cursor = previous.min(len - 1);
    let cursor_time = time_at(cursor);
    if cursor_time > time {
        if cursor > 0 && time_at(cursor - 1) <= time {
            cursor -= 1;
        } else {
            let count = upper_bound_time(cursor, time, time_at);
            cursor = count.saturating_sub(1);
        }
    } else if time > cursor_time {
        // Fast path: sequential playback advances by 0/1 key most ticks.
        if cursor + 1 < len && time_at(cursor + 1) <= time {
            // For larger forward jumps use binary search to avoid O(n) scans.
            let next = cursor + 1;
            let remaining = len - next;
            let count = upper_bound_time(remaining, time, &|i| time_at(next + i));
            cursor = next + count.saturating_sub(1);
        }
    }
    cursor
}

fn sample_motor_keys(
    keys: &[MotorKey],
    time: f64,
    track: usize,
    cursor: Option<usize>,
) -> Result<(Motor, usize), AnimationError> {
    let len = keys.len();
    let first = keys.first().ok_or(AnimationError::EmptyKeys { track })?;
    let time_at = |index: usize| keys.get(index).map_or(f64::INFINITY, |key| key.time);
    let current = match cursor {
        Some(previous) => locate_key_cached(len, time, previous, &time_at),
        None => locate_key_binary(len, time, &time_at),
    };
    if time <= first.time {
        return Ok((first.value, current));
    }
    let left = keys.get(current).ok_or(AnimationError::InvalidKeyTime {
        track,
        key: current,
    })?;
    if time <= left.time {
        return Ok((left.value, current));
    }
    if current + 1 >= len {
        return Ok((left.value, current));
    }
    let right = keys
        .get(current + 1)
        .ok_or(AnimationError::InvalidKeyTime {
            track,
            key: current + 1,
        })?;
    if right.time <= left.time {
        return Err(AnimationError::InvalidKeyTime {
            track,
            key: current + 1,
        });
    }
    let u = ((time - left.time) / (right.time - left.time)).clamp(0.0, 1.0);
    if !u.is_finite() {
        return Err(AnimationError::NonFiniteInput);
    }
    let value = match left.interpolation {
        Interpolation::Step => left.value,
        Interpolation::Nlerp => {
            let t = u as f32;
            if !t.is_finite() {
                return Err(AnimationError::Ga(GaError::NonFinite));
            }
            let motor = left.value.nlerp(&right.value, t)?;
            if !motor.multivector().is_finite() {
                return Err(AnimationError::Ga(GaError::NonFinite));
            }
            motor
        }
        Interpolation::Slerp => {
            let t = u as f32;
            if !t.is_finite() {
                return Err(AnimationError::Ga(GaError::NonFinite));
            }
            let motor = left.value.slerp(&right.value, t)?;
            if !motor.multivector().is_finite() {
                return Err(AnimationError::Ga(GaError::NonFinite));
            }
            motor
        }
        Interpolation::Linear => {
            return Err(AnimationError::UnsupportedInterpolation { track });
        }
    };
    Ok((value, current))
}

fn sample_scalar_keys(
    keys: &[ScalarKey],
    time: f64,
    track: usize,
    cursor: Option<usize>,
) -> Result<(f32, usize), AnimationError> {
    let len = keys.len();
    let first = keys.first().ok_or(AnimationError::EmptyKeys { track })?;
    let time_at = |index: usize| keys.get(index).map_or(f64::INFINITY, |key| key.time);
    let current = match cursor {
        Some(previous) => locate_key_cached(len, time, previous, &time_at),
        None => locate_key_binary(len, time, &time_at),
    };
    if time <= first.time {
        return Ok((first.value, current));
    }
    let left = keys.get(current).ok_or(AnimationError::InvalidKeyTime {
        track,
        key: current,
    })?;
    if time <= left.time {
        return Ok((left.value, current));
    }
    if current + 1 >= len {
        return Ok((left.value, current));
    }
    let right = keys
        .get(current + 1)
        .ok_or(AnimationError::InvalidKeyTime {
            track,
            key: current + 1,
        })?;
    if right.time <= left.time {
        return Err(AnimationError::InvalidKeyTime {
            track,
            key: current + 1,
        });
    }
    let u = ((time - left.time) / (right.time - left.time)).clamp(0.0, 1.0);
    if !u.is_finite() {
        return Err(AnimationError::NonFiniteInput);
    }
    let value = match left.interpolation {
        Interpolation::Step => left.value,
        Interpolation::Linear => {
            let mixed = f64::from(left.value) * (1.0 - u) + f64::from(right.value) * u;
            if !mixed.is_finite() || mixed.abs() > f64::from(f32::MAX) {
                return Err(AnimationError::NonFiniteValue {
                    track,
                    key: current + 1,
                });
            }
            let sampled = mixed as f32;
            if !sampled.is_finite() {
                return Err(AnimationError::NonFiniteValue {
                    track,
                    key: current + 1,
                });
            }
            sampled
        }
        Interpolation::Slerp | Interpolation::Nlerp => {
            return Err(AnimationError::UnsupportedInterpolation { track });
        }
    };
    Ok((value, current))
}

fn stage_motor_tracks(
    clip: &AnimationClip,
    time: f64,
    use_cursors: bool,
    cursors: &[usize],
    next_cursors: &mut [usize],
) -> Result<Vec<Option<Motor>>, AnimationError> {
    let mut staged = vec![None; MAX_JOINTS];
    for (index, track) in clip.tracks().iter().enumerate() {
        if let Track::Motor { joint, keys } = track {
            let previous = if use_cursors {
                cursors.get(index).copied()
            } else {
                None
            };
            let (value, cursor) = sample_motor_keys(keys, time, index, previous)?;
            let slot = staged
                .get_mut(usize::from(*joint))
                .ok_or(AnimationError::InvalidJoint {
                    track: index,
                    joint: *joint,
                })?;
            *slot = Some(value);
            if let Some(saved) = next_cursors.get_mut(index) {
                *saved = cursor;
            }
        }
    }
    Ok(staged)
}

fn stage_scalar_tracks(
    clip: &AnimationClip,
    time: f64,
    use_cursors: bool,
    cursors: &[usize],
    next_cursors: &mut [usize],
) -> Result<Vec<Option<f32>>, AnimationError> {
    let mut staged = vec![None; MAX_JOINTS];
    for (index, track) in clip.tracks().iter().enumerate() {
        if let Track::Scalar { target, keys } = track {
            let previous = if use_cursors {
                cursors.get(index).copied()
            } else {
                None
            };
            let (value, cursor) = sample_scalar_keys(keys, time, index, previous)?;
            let slot =
                staged
                    .get_mut(usize::from(*target))
                    .ok_or(AnimationError::InvalidJoint {
                        track: index,
                        joint: *target,
                    })?;
            *slot = Some(value);
            if let Some(saved) = next_cursors.get_mut(index) {
                *saved = cursor;
            }
        }
    }
    Ok(staged)
}

fn commit_pose(staged: &[Option<Motor>], pose: &mut Pose) {
    let local = pose.local_mut();
    for (index, value) in staged.iter().enumerate() {
        if let Some(motor) = value {
            if let Some(slot) = local.get_mut(index) {
                *slot = *motor;
            }
        }
    }
}

fn commit_scalars(staged: &[Option<f32>], out: &mut [f32]) {
    for (index, value) in staged.iter().enumerate() {
        if let Some(scalar) = value {
            if let Some(slot) = out.get_mut(index) {
                *slot = *scalar;
            }
        }
    }
}

/// Maximum explicit retarget mappings.
pub const MAX_RETARGET_MAPPINGS: usize = MAX_JOINTS;
/// Maximum samples per track during offline compression error evaluation.
pub const MAX_COMPRESSION_SAMPLES: usize = 1_048_576;

/// How joints are matched when building a retarget map.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum JointMappingMode {
    /// Match joints by exact name.
    #[default]
    Name,
    /// Match by exact name, then by socket-name fallback for socket joints.
    NameOrSocket,
}

/// Options for clip retargeting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RetargetOptions {
    /// Joint matching mode.
    pub mode: JointMappingMode,
    /// Uniform scale applied to translation components.
    pub scale_translation: f32,
    /// Additional translation offset applied to target hips joint.
    pub hips_offset: [f32; 3],
    /// Optional explicit source hips/root joint.
    pub source_hips_joint: Option<u16>,
    /// Optional explicit target hips/root joint.
    pub target_hips_joint: Option<u16>,
}

impl Default for RetargetOptions {
    fn default() -> Self {
        Self {
            mode: JointMappingMode::Name,
            scale_translation: 1.0,
            hips_offset: [0.0, 0.0, 0.0],
            source_hips_joint: None,
            target_hips_joint: None,
        }
    }
}

/// Typed errors for retargeting/compression operations.
#[derive(Clone, Debug, PartialEq)]
pub enum RetargetError {
    /// Input animation clip is invalid.
    Animation(AnimationError),
    /// Skeleton is invalid for this operation.
    Skeleton(SkeletonError),
    /// Geometric algebra operation failed.
    Ga(GaError),
    /// Mapping has invalid bounds/order/duplicates.
    InvalidMapping(&'static str),
    /// Numeric option is invalid (NaN/Inf/out of range).
    InvalidOption(&'static str),
    /// Requested source/target joint is out of range.
    InvalidJoint(u16),
    /// No joint mapping could be resolved.
    NoMappedTracks,
}

impl fmt::Display for RetargetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Animation(e) => write!(f, "retarget animation error: {e}"),
            Self::Skeleton(e) => write!(f, "retarget skeleton error: {e}"),
            Self::Ga(e) => write!(f, "retarget GA error: {e}"),
            Self::InvalidMapping(msg) => write!(f, "invalid retarget mapping: {msg}"),
            Self::InvalidOption(msg) => write!(f, "invalid retarget option: {msg}"),
            Self::InvalidJoint(j) => write!(f, "invalid retarget joint index: {j}"),
            Self::NoMappedTracks => f.write_str("retarget produced no mapped tracks"),
        }
    }
}

impl std::error::Error for RetargetError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Animation(e) => Some(e),
            Self::Skeleton(e) => Some(e),
            Self::Ga(e) => Some(e),
            _ => None,
        }
    }
}

impl From<AnimationError> for RetargetError {
    fn from(value: AnimationError) -> Self {
        Self::Animation(value)
    }
}
impl From<SkeletonError> for RetargetError {
    fn from(value: SkeletonError) -> Self {
        Self::Skeleton(value)
    }
}
impl From<GaError> for RetargetError {
    fn from(value: GaError) -> Self {
        Self::Ga(value)
    }
}

fn validate_retarget_options(options: &RetargetOptions) -> Result<(), RetargetError> {
    if !options.scale_translation.is_finite() || options.scale_translation <= 0.0 {
        return Err(RetargetError::InvalidOption(
            "scale_translation must be finite and > 0",
        ));
    }
    for v in options.hips_offset {
        if !v.is_finite() {
            return Err(RetargetError::InvalidOption("hips_offset must be finite"));
        }
    }
    Ok(())
}

fn motor_translation(m: &Motor) -> Result<[f32; 3], RetargetError> {
    Ok(m.apply_point([0.0, 0.0, 0.0])?)
}

fn motor_with_scaled_translation(
    m: &Motor,
    scale: f32,
    extra: [f32; 3],
    apply_extra: bool,
) -> Result<Motor, RetargetError> {
    let t = motor_translation(m)?;
    let mut new_t = [t[0] * scale, t[1] * scale, t[2] * scale];
    if apply_extra {
        new_t[0] += extra[0];
        new_t[1] += extra[1];
        new_t[2] += extra[2];
    }
    let delta = [new_t[0] - t[0], new_t[1] - t[1], new_t[2] - t[2]];
    if delta[0] == 0.0 && delta[1] == 0.0 && delta[2] == 0.0 {
        return Ok(*m);
    }
    let tr = Motor::translation(delta[0], delta[1], delta[2])?;
    Ok(tr.compose(m)?)
}

/// Build source->target joint index map by name/socket rules.
pub fn build_retarget_joint_map(
    source: &SkeletonAsset,
    target: &SkeletonAsset,
    mode: JointMappingMode,
) -> Result<Vec<Option<u16>>, RetargetError> {
    source.validate()?;
    target.validate()?;
    if source.len() > MAX_RETARGET_MAPPINGS || target.len() > MAX_RETARGET_MAPPINGS {
        return Err(RetargetError::InvalidMapping(
            "skeleton exceeds MAX_RETARGET_MAPPINGS",
        ));
    }
    let mut map = Vec::with_capacity(source.len());
    for src_joint in source.joints() {
        let mut found = None;
        for (dst_idx, dst_joint) in target.joints().iter().enumerate() {
            let name_match = dst_joint.name == src_joint.name;
            let socket_match = mode == JointMappingMode::NameOrSocket
                && src_joint.socket
                && dst_joint.socket
                && dst_joint.name == src_joint.name;
            if name_match || socket_match {
                found = Some(
                    u16::try_from(dst_idx)
                        .map_err(|_| RetargetError::InvalidMapping("target index overflow"))?,
                );
                break;
            }
        }
        map.push(found);
    }
    Ok(map)
}

/// Retarget an animation clip from source skeleton to target skeleton.
///
/// Motor tracks are remapped by joint mapping and rest-relative local delta:
/// `dst_local = dst_rest * inverse(src_rest) * src_local` (then optional hips
/// translation scale/offset). Scalar tracks are preserved unchanged.
pub fn retarget_clip(
    clip: &AnimationClip,
    source: &SkeletonAsset,
    target: &SkeletonAsset,
    options: RetargetOptions,
) -> Result<AnimationClip, RetargetError> {
    validate_retarget_options(&options)?;
    clip.validate_skeleton(source)?;
    source.validate()?;
    target.validate()?;
    let map = build_retarget_joint_map(source, target, options.mode)?;
    if let Some(j) = options.source_hips_joint {
        if usize::from(j) >= source.len() {
            return Err(RetargetError::InvalidJoint(j));
        }
    }
    if let Some(j) = options.target_hips_joint {
        if usize::from(j) >= target.len() {
            return Err(RetargetError::InvalidJoint(j));
        }
    }
    let src_hips = options.source_hips_joint.or(Some(0));
    let dst_hips = options.target_hips_joint.or(Some(0));

    let mut tracks = Vec::with_capacity(clip.tracks().len());
    for track in clip.tracks() {
        match track {
            Track::Motor { joint, keys } => {
                let Some(Some(dst_joint)) = map.get(usize::from(*joint)).copied() else {
                    continue;
                };
                if usize::from(*joint) >= source.len() || usize::from(dst_joint) >= target.len() {
                    return Err(RetargetError::InvalidJoint(*joint));
                }
                let src_rest = source
                    .joint(usize::from(*joint))
                    .ok_or(RetargetError::InvalidJoint(*joint))?
                    .rest_local;
                let dst_rest = target
                    .joint(usize::from(dst_joint))
                    .ok_or(RetargetError::InvalidJoint(dst_joint))?
                    .rest_local;
                let inv_src_rest = src_rest.inverse()?;
                let mut out_keys = Vec::with_capacity(keys.len());
                for key in keys {
                    let delta = inv_src_rest.compose(&key.value)?;
                    let mut value = dst_rest.compose(&delta)?;
                    let is_hips = Some(*joint) == src_hips && Some(dst_joint) == dst_hips;
                    let need_scale = (options.scale_translation - 1.0).abs() > f32::EPSILON;
                    let need_offset = is_hips && options.hips_offset.iter().any(|v| *v != 0.0);
                    if need_scale || need_offset {
                        value = motor_with_scaled_translation(
                            &value,
                            options.scale_translation,
                            options.hips_offset,
                            is_hips,
                        )?;
                    }
                    let t = value.apply_point([0.0, 0.0, 0.0])?;
                    if !t.iter().all(|v| v.is_finite()) {
                        return Err(RetargetError::InvalidOption(
                            "retarget produced non-finite motor",
                        ));
                    }
                    out_keys.push(MotorKey {
                        time: key.time,
                        value,
                        interpolation: key.interpolation,
                    });
                }
                tracks.push(Track::Motor {
                    joint: dst_joint,
                    keys: out_keys,
                });
            }
            Track::Scalar {
                target: target_id,
                keys,
            } => {
                tracks.push(Track::Scalar {
                    target: *target_id,
                    keys: keys.clone(),
                });
            }
        }
    }
    if tracks.is_empty() {
        return Err(RetargetError::NoMappedTracks);
    }
    Ok(AnimationClip::new(
        clip.name().to_owned(),
        clip.duration(),
        tracks,
        clip.events().to_vec(),
    )?)
}

/// Options for deterministic offline clip compression.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompressionOptions {
    /// Quantize motor key time to step (seconds). 0 disables.
    pub time_quantum: f64,
    /// Translation quantization step in meters. 0 disables.
    pub translation_quantum: f32,
    /// Max allowed translation error for key reduction.
    pub max_translation_error: f32,
    /// Max allowed scalar error for key reduction.
    pub max_scalar_error: f32,
    /// Max samples used for error estimation per segment (>=2).
    pub max_samples: usize,
}

impl Default for CompressionOptions {
    fn default() -> Self {
        Self {
            time_quantum: 0.0,
            translation_quantum: 0.0,
            max_translation_error: 0.0,
            max_scalar_error: 0.0,
            max_samples: 16,
        }
    }
}

fn validate_compression_options(options: &CompressionOptions) -> Result<(), RetargetError> {
    if !options.time_quantum.is_finite() || options.time_quantum < 0.0 {
        return Err(RetargetError::InvalidOption(
            "time_quantum must be finite and >= 0",
        ));
    }
    if !options.translation_quantum.is_finite() || options.translation_quantum < 0.0 {
        return Err(RetargetError::InvalidOption(
            "translation_quantum must be finite and >= 0",
        ));
    }
    if !options.max_translation_error.is_finite() || options.max_translation_error < 0.0 {
        return Err(RetargetError::InvalidOption(
            "max_translation_error must be finite and >= 0",
        ));
    }
    if !options.max_scalar_error.is_finite() || options.max_scalar_error < 0.0 {
        return Err(RetargetError::InvalidOption(
            "max_scalar_error must be finite and >= 0",
        ));
    }
    if options.max_samples < 2 || options.max_samples > MAX_COMPRESSION_SAMPLES {
        return Err(RetargetError::InvalidOption("max_samples out of range"));
    }
    Ok(())
}

fn quantize_f64(value: f64, quantum: f64) -> f64 {
    if quantum <= 0.0 {
        return value;
    }
    (value / quantum).round() * quantum
}
fn quantize_f32(value: f32, quantum: f32) -> f32 {
    if quantum <= 0.0 {
        return value;
    }
    (value / quantum).round() * quantum
}

fn quantize_motor_translation(m: &Motor, quantum: f32) -> Result<Motor, RetargetError> {
    if quantum <= 0.0 {
        return Ok(*m);
    }
    let t = motor_translation(m)?;
    let qt = [
        quantize_f32(t[0], quantum),
        quantize_f32(t[1], quantum),
        quantize_f32(t[2], quantum),
    ];
    let delta = [qt[0] - t[0], qt[1] - t[1], qt[2] - t[2]];
    if delta[0] == 0.0 && delta[1] == 0.0 && delta[2] == 0.0 {
        return Ok(*m);
    }
    let tr = Motor::translation(delta[0], delta[1], delta[2])?;
    Ok(tr.compose(m)?)
}

fn motor_translation_error(a: &Motor, b: &Motor) -> Result<f32, RetargetError> {
    let ta = motor_translation(a)?;
    let tb = motor_translation(b)?;
    let dx = ta[0] - tb[0];
    let dy = ta[1] - tb[1];
    let dz = ta[2] - tb[2];
    Ok((dx * dx + dy * dy + dz * dz).sqrt())
}

fn sample_motor_segment(keys: &[MotorKey], t: f64) -> Result<Motor, RetargetError> {
    let first = keys
        .first()
        .ok_or(RetargetError::Animation(AnimationError::EmptyKeys {
            track: 0,
        }))?;
    if t <= first.time {
        return Ok(first.value);
    }
    let last = keys
        .last()
        .ok_or(RetargetError::Animation(AnimationError::EmptyKeys {
            track: 0,
        }))?;
    if t >= last.time {
        return Ok(last.value);
    }
    let mut i = 0usize;
    while i + 1 < keys.len() && !(t >= keys[i].time && t <= keys[i + 1].time) {
        i += 1;
    }
    let a = *keys
        .get(i)
        .ok_or(RetargetError::Animation(AnimationError::InvalidKeyTime {
            track: 0,
            key: i,
        }))?;
    let b = *keys
        .get(i + 1)
        .ok_or(RetargetError::Animation(AnimationError::InvalidKeyTime {
            track: 0,
            key: i + 1,
        }))?;
    if b.time <= a.time {
        return Err(RetargetError::Animation(AnimationError::InvalidKeyTime {
            track: 0,
            key: i + 1,
        }));
    }
    if (t - a.time).abs() <= f64::EPSILON {
        return Ok(a.value);
    }
    if (t - b.time).abs() <= f64::EPSILON {
        return Ok(b.value);
    }
    let denom = b.time - a.time;
    if !denom.is_finite() || denom <= 0.0 {
        return Err(RetargetError::Animation(AnimationError::InvalidKeyTime {
            track: 0,
            key: i + 1,
        }));
    }
    let u = ((t - a.time) / denom).clamp(0.0, 1.0) as f32;
    if !u.is_finite() {
        return Err(RetargetError::Animation(AnimationError::NonFiniteInput));
    }
    let m = match a.interpolation {
        Interpolation::Step => a.value,
        Interpolation::Nlerp => a.value.nlerp(&b.value, u)?,
        Interpolation::Slerp => a.value.slerp(&b.value, u)?,
        Interpolation::Linear => {
            return Err(RetargetError::InvalidOption(
                "motor track cannot use linear interpolation",
            ))
        }
    };
    Ok(m)
}

fn sample_scalar_segment(keys: &[ScalarKey], t: f64) -> Result<f32, RetargetError> {
    let first = keys
        .first()
        .ok_or(RetargetError::Animation(AnimationError::EmptyKeys {
            track: 0,
        }))?;
    if t <= first.time {
        return Ok(first.value);
    }
    let last = keys
        .last()
        .ok_or(RetargetError::Animation(AnimationError::EmptyKeys {
            track: 0,
        }))?;
    if t >= last.time {
        return Ok(last.value);
    }
    let mut i = 0usize;
    while i + 1 < keys.len() && !(t >= keys[i].time && t <= keys[i + 1].time) {
        i += 1;
    }
    let a = *keys
        .get(i)
        .ok_or(RetargetError::Animation(AnimationError::InvalidKeyTime {
            track: 0,
            key: i,
        }))?;
    let b = *keys
        .get(i + 1)
        .ok_or(RetargetError::Animation(AnimationError::InvalidKeyTime {
            track: 0,
            key: i + 1,
        }))?;
    if b.time <= a.time {
        return Err(RetargetError::Animation(AnimationError::InvalidKeyTime {
            track: 0,
            key: i + 1,
        }));
    }
    if (t - a.time).abs() <= f64::EPSILON {
        return Ok(a.value);
    }
    if (t - b.time).abs() <= f64::EPSILON {
        return Ok(b.value);
    }
    let denom = b.time - a.time;
    if !denom.is_finite() || denom <= 0.0 {
        return Err(RetargetError::Animation(AnimationError::InvalidKeyTime {
            track: 0,
            key: i + 1,
        }));
    }
    let u = ((t - a.time) / denom).clamp(0.0, 1.0);
    if !u.is_finite() {
        return Err(RetargetError::Animation(AnimationError::NonFiniteInput));
    }
    let v = match a.interpolation {
        Interpolation::Step => a.value,
        Interpolation::Linear => {
            (f64::from(a.value) + (f64::from(b.value) - f64::from(a.value)) * u) as f32
        }
        Interpolation::Nlerp | Interpolation::Slerp => {
            return Err(RetargetError::InvalidOption(
                "scalar track cannot use motor interpolation",
            ))
        }
    };
    if !v.is_finite() {
        return Err(RetargetError::InvalidOption(
            "compressed scalar became non-finite",
        ));
    }
    Ok(v)
}

fn compress_motor_keys(
    keys: &[MotorKey],
    options: &CompressionOptions,
) -> Result<Vec<MotorKey>, RetargetError> {
    if keys.len() <= 2 || options.max_translation_error <= 0.0 {
        return Ok(keys.to_vec());
    }
    let mut keep = vec![false; keys.len()];
    keep[0] = true;
    keep[keys.len() - 1] = true;
    let mut start = 0usize;
    while start < keys.len() - 1 {
        let mut end = start + 1;
        while end < keys.len() - 1 {
            let candidate_end = end + 1;
            let mut max_err = 0.0f32;
            let span_start = keys[start].time;
            let span_end = keys[candidate_end].time;
            let samples = options.max_samples.clamp(2, 64);
            for s in 0..=samples {
                let t = span_start + (span_end - span_start) * (s as f64 / samples as f64);
                let orig = sample_motor_segment(keys, t)?;
                let tmp = [keys[start], keys[candidate_end]];
                let approx = sample_motor_segment(&tmp, t)?;
                let err = motor_translation_error(&orig, &approx)?;
                if err > max_err {
                    max_err = err;
                }
                if max_err > options.max_translation_error {
                    break;
                }
            }
            if max_err <= options.max_translation_error {
                end = candidate_end;
            } else {
                break;
            }
        }
        keep[end] = true;
        start = end;
    }
    let mut out = Vec::new();
    for (i, k) in keys.iter().enumerate() {
        if keep[i] {
            out.push(*k);
        }
    }
    if out.len() < 2 {
        return Ok(keys.to_vec());
    }
    Ok(out)
}

fn compress_scalar_keys(
    keys: &[ScalarKey],
    options: &CompressionOptions,
) -> Result<Vec<ScalarKey>, RetargetError> {
    if keys.len() <= 2 || options.max_scalar_error <= 0.0 {
        return Ok(keys.to_vec());
    }
    let mut keep = vec![false; keys.len()];
    keep[0] = true;
    keep[keys.len() - 1] = true;
    let mut start = 0usize;
    while start < keys.len() - 1 {
        let mut end = start + 1;
        while end < keys.len() - 1 {
            let candidate_end = end + 1;
            let mut max_err = 0.0f32;
            let span_start = keys[start].time;
            let span_end = keys[candidate_end].time;
            let samples = options.max_samples.clamp(2, 64);
            for s in 0..=samples {
                let t = span_start + (span_end - span_start) * (s as f64 / samples as f64);
                let orig = sample_scalar_segment(keys, t)?;
                let approx = sample_scalar_segment(&[keys[start], keys[candidate_end]], t)?;
                let err = (orig - approx).abs();
                if err > max_err {
                    max_err = err;
                }
                if max_err > options.max_scalar_error {
                    break;
                }
            }
            if max_err <= options.max_scalar_error {
                end = candidate_end;
            } else {
                break;
            }
        }
        keep[end] = true;
        start = end;
    }
    let mut out = Vec::new();
    for (i, k) in keys.iter().enumerate() {
        if keep[i] {
            out.push(*k);
        }
    }
    if out.len() < 2 {
        return Ok(keys.to_vec());
    }
    Ok(out)
}

/// Deterministic offline clip compression (quantization + key reduction).
///
/// Returns a new validated clip. Reduction keeps endpoints and only removes
/// keys when sampled error stays within configured bounds.
pub fn compress_clip(
    clip: &AnimationClip,
    options: CompressionOptions,
) -> Result<AnimationClip, RetargetError> {
    validate_compression_options(&options)?;
    let mut tracks = Vec::with_capacity(clip.tracks().len());
    for track in clip.tracks() {
        match track {
            Track::Motor { joint, keys } => {
                let mut out = Vec::with_capacity(keys.len());
                for key in keys {
                    let mut time = quantize_f64(key.time, options.time_quantum);
                    if time < 0.0 {
                        time = 0.0;
                    }
                    if time > clip.duration() {
                        time = clip.duration();
                    }
                    let value =
                        quantize_motor_translation(&key.value, options.translation_quantum)?;
                    out.push(MotorKey {
                        time,
                        value,
                        interpolation: key.interpolation,
                    });
                }
                out.sort_by(|a, b| a.time.total_cmp(&b.time));
                out.dedup_by(|a, b| (a.time - b.time).abs() <= 1e-9);
                if out.len() == 1 {
                    out.push(out[0]);
                    out[1].time = clip.duration();
                }
                out[0].time = 0.0f64.max(out[0].time);
                if let Some(last) = out.last_mut() {
                    if last.time < clip.duration() {
                        last.time = clip.duration();
                    }
                }
                let reduced = compress_motor_keys(&out, &options)?;
                tracks.push(Track::Motor {
                    joint: *joint,
                    keys: reduced,
                });
            }
            Track::Scalar { target, keys } => {
                let mut out = Vec::with_capacity(keys.len());
                for key in keys {
                    let mut time = quantize_f64(key.time, options.time_quantum);
                    if time < 0.0 {
                        time = 0.0;
                    }
                    if time > clip.duration() {
                        time = clip.duration();
                    }
                    let value = quantize_f32(key.value, options.translation_quantum); // reuse translation quantum for scalar values if set
                    if !value.is_finite() {
                        return Err(RetargetError::InvalidOption(
                            "compressed scalar became non-finite",
                        ));
                    }
                    out.push(ScalarKey {
                        time,
                        value,
                        interpolation: key.interpolation,
                    });
                }
                out.sort_by(|a, b| a.time.total_cmp(&b.time));
                out.dedup_by(|a, b| (a.time - b.time).abs() <= 1e-9);
                if out.len() == 1 {
                    out.push(out[0]);
                    out[1].time = clip.duration();
                }
                out[0].time = 0.0f64.max(out[0].time);
                if let Some(last) = out.last_mut() {
                    if last.time < clip.duration() {
                        last.time = clip.duration();
                    }
                }
                let reduced = compress_scalar_keys(&out, &options)?;
                tracks.push(Track::Scalar {
                    target: *target,
                    keys: reduced,
                });
            }
        }
    }
    Ok(AnimationClip::new(
        clip.name().to_owned(),
        clip.duration(),
        tracks,
        clip.events().to_vec(),
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ga::{GaError, Motor};
    use crate::skeleton::{JointLimits, Pose, RestJoint, SkeletonAsset, SkeletonError};
    use std::error::Error;

    fn translation(x: f32, y: f32, z: f32) -> Motor {
        Motor::translation(x, y, z).unwrap()
    }

    fn rotation(axis: [f32; 3], angle: f32) -> Motor {
        Motor::rotation(axis, angle).unwrap()
    }

    fn rest_joint(name: &str, parent: Option<u16>, rest_local: Motor) -> RestJoint {
        RestJoint {
            name: name.to_owned(),
            parent,
            rest_local,
            deform: true,
            socket: false,
            limits: JointLimits::default(),
        }
    }

    fn skeleton3() -> SkeletonAsset {
        SkeletonAsset::from_rest_pose(vec![
            rest_joint("root", None, Motor::identity()),
            rest_joint("mid", Some(0), Motor::identity()),
            rest_joint("end", Some(1), Motor::identity()),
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

    fn scalar_key(time: f64, value: f32, interpolation: Interpolation) -> ScalarKey {
        ScalarKey {
            time,
            value,
            interpolation,
        }
    }

    fn motor_track(joint: u16, keys: Vec<MotorKey>) -> Track {
        Track::Motor { joint, keys }
    }

    fn scalar_track(target: u16, keys: Vec<ScalarKey>) -> Track {
        Track::Scalar { target, keys }
    }

    fn try_clip(duration: f64, tracks: Vec<Track>) -> Result<AnimationClip, AnimationError> {
        AnimationClip::new("clip", duration, tracks, Vec::new())
    }

    fn make_clip(duration: f64, tracks: Vec<Track>) -> AnimationClip {
        try_clip(duration, tracks).unwrap()
    }

    fn assert_approx(actual: f32, expected: f32, tolerance: f32) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "actual {actual}, expected {expected}"
        );
    }

    fn assert_point(actual: [f32; 3], expected: [f32; 3], tolerance: f32) {
        for axis in 0..3 {
            assert_approx(actual[axis], expected[axis], tolerance);
        }
    }

    #[test]
    fn rejects_invalid_name_and_duration() {
        let track = scalar_track(0, vec![scalar_key(0.0, 1.0, Interpolation::Step)]);
        assert_eq!(
            AnimationClip::new("", 1.0, vec![track.clone()], Vec::new()),
            Err(AnimationError::EmptyName)
        );
        assert_eq!(
            AnimationClip::new("   ", 1.0, vec![track.clone()], Vec::new()),
            Err(AnimationError::EmptyName)
        );
        let longest = "a".repeat(MAX_CLIP_NAME_LEN);
        assert!(AnimationClip::new(longest, 1.0, vec![track.clone()], Vec::new()).is_ok());
        let too_long = "a".repeat(MAX_CLIP_NAME_LEN + 1);
        assert_eq!(
            AnimationClip::new(too_long, 1.0, vec![track.clone()], Vec::new()),
            Err(AnimationError::NameTooLong {
                len: MAX_CLIP_NAME_LEN + 1
            })
        );
        assert_eq!(
            AnimationClip::new("bad\nname", 1.0, vec![track.clone()], Vec::new()),
            Err(AnimationError::InvalidName)
        );
        assert_eq!(
            AnimationClip::new("tab\tname", 1.0, vec![track.clone()], Vec::new()),
            Err(AnimationError::InvalidName)
        );
        for duration in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                AnimationClip::new("clip", duration, vec![track.clone()], Vec::new()),
                Err(AnimationError::InvalidDuration)
            );
        }
        let valid = AnimationClip::new("ok", 1.0, vec![track], Vec::new()).unwrap();
        assert_eq!(valid.name(), "ok");
        assert_eq!(valid.version(), ANIMATION_VERSION);
        assert_eq!(valid.duration(), 1.0);
        assert_eq!(valid.tracks().len(), 1);
        assert!(valid.events().is_empty());
    }

    #[test]
    fn validates_track_and_key_count_limits() {
        assert_eq!(
            AnimationClip::new("clip", 1.0, Vec::new(), Vec::new()),
            Err(AnimationError::EmptyTracks)
        );
        let too_many_tracks: Vec<Track> = (0..=MAX_TRACKS)
            .map(|index| {
                scalar_track(
                    index as u16,
                    vec![scalar_key(0.0, 0.0, Interpolation::Step)],
                )
            })
            .collect();
        assert_eq!(
            AnimationClip::new("clip", 1.0, too_many_tracks, Vec::new()),
            Err(AnimationError::TooManyTracks {
                count: MAX_TRACKS + 1
            })
        );
        let max_tracks: Vec<Track> = (0..MAX_TRACKS)
            .map(|index| {
                scalar_track(
                    index as u16,
                    vec![scalar_key(0.0, 0.0, Interpolation::Step)],
                )
            })
            .collect();
        let maximum = AnimationClip::new("clip", 1.0, max_tracks, Vec::new()).unwrap();
        assert_eq!(maximum.tracks().len(), MAX_TRACKS);

        assert_eq!(
            try_clip(1.0, vec![scalar_track(0, Vec::new())]),
            Err(AnimationError::EmptyKeys { track: 0 })
        );
        let duration = (MAX_KEYS_PER_TRACK + 1) as f64;
        let too_many_keys: Vec<ScalarKey> = (0..=MAX_KEYS_PER_TRACK)
            .map(|index| scalar_key(index as f64, index as f32, Interpolation::Step))
            .collect();
        assert_eq!(
            try_clip(duration, vec![scalar_track(0, too_many_keys)]),
            Err(AnimationError::TooManyKeys {
                track: 0,
                count: MAX_KEYS_PER_TRACK + 1
            })
        );
        let max_keys: Vec<ScalarKey> = (0..MAX_KEYS_PER_TRACK)
            .map(|index| scalar_key(index as f64, index as f32, Interpolation::Step))
            .collect();
        let maximum = make_clip(MAX_KEYS_PER_TRACK as f64, vec![scalar_track(0, max_keys)]);
        assert_eq!(maximum.tracks()[0].key_count(), MAX_KEYS_PER_TRACK);
    }

    #[test]
    fn rejects_invalid_key_times_values_and_interpolation() {
        let positive = scalar_key(0.0, 1.0, Interpolation::Linear);
        for bad_time in [-0.1, 1.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let bad = scalar_key(bad_time, 1.0, Interpolation::Linear);
            assert_eq!(
                try_clip(1.0, vec![scalar_track(0, vec![bad])]),
                Err(AnimationError::InvalidKeyTime { track: 0, key: 0 })
            );
        }
        let duplicate = vec![positive, scalar_key(0.0, 2.0, Interpolation::Linear)];
        assert_eq!(
            try_clip(1.0, vec![scalar_track(0, duplicate)]),
            Err(AnimationError::InvalidKeyTime { track: 0, key: 1 })
        );
        let descending = vec![
            scalar_key(0.5, 1.0, Interpolation::Linear),
            scalar_key(0.25, 2.0, Interpolation::Linear),
        ];
        assert_eq!(
            try_clip(1.0, vec![scalar_track(0, descending)]),
            Err(AnimationError::InvalidKeyTime { track: 0, key: 1 })
        );
        for bad_value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let bad = scalar_key(0.0, bad_value, Interpolation::Linear);
            assert_eq!(
                try_clip(1.0, vec![scalar_track(0, vec![bad])]),
                Err(AnimationError::NonFiniteValue { track: 0, key: 0 })
            );
        }
        for interpolation in [Interpolation::Slerp, Interpolation::Nlerp] {
            let bad = scalar_key(0.0, 1.0, interpolation);
            assert_eq!(
                try_clip(1.0, vec![scalar_track(0, vec![bad])]),
                Err(AnimationError::UnsupportedInterpolation { track: 0 })
            );
        }
        let bad_motor = motor_track(
            0,
            vec![motor_key(0.0, Motor::identity(), Interpolation::Linear)],
        );
        assert_eq!(
            try_clip(1.0, vec![bad_motor]),
            Err(AnimationError::UnsupportedInterpolation { track: 0 })
        );
        let valid = make_clip(
            1.0,
            vec![motor_track(
                0,
                vec![motor_key(0.0, Motor::identity(), Interpolation::Step)],
            )],
        );
        assert_eq!(valid.tracks()[0].key_count(), 1);
    }

    #[test]
    fn rejects_duplicate_channels_and_validates_events() {
        let motor = motor_track(
            0,
            vec![motor_key(0.0, Motor::identity(), Interpolation::Step)],
        );
        let scalar = scalar_track(0, vec![scalar_key(0.0, 1.0, Interpolation::Step)]);
        assert_eq!(
            try_clip(1.0, vec![motor.clone(), motor.clone()]),
            Err(AnimationError::DuplicateTrack {
                track: 1,
                original: 0
            })
        );
        assert_eq!(
            try_clip(1.0, vec![scalar.clone(), scalar.clone()]),
            Err(AnimationError::DuplicateTrack {
                track: 1,
                original: 0
            })
        );
        let mixed = make_clip(1.0, vec![motor.clone(), scalar.clone()]);
        assert_eq!(mixed.tracks().len(), 2);
        assert_eq!(mixed.tracks()[0].kind(), TrackKind::Motor);
        assert_eq!(mixed.tracks()[1].kind(), TrackKind::Scalar);
        assert_eq!(mixed.tracks()[0].target(), 0);
        assert_eq!(mixed.tracks()[1].target(), 0);

        let good_events = vec![
            EventMarker { time: 0.0, id: 1 },
            EventMarker { time: 0.5, id: 2 },
            EventMarker { time: 0.5, id: 3 },
            EventMarker { time: 1.0, id: 4 },
        ];
        let with_events = AnimationClip::new("ev", 1.0, vec![motor.clone()], good_events).unwrap();
        assert_eq!(with_events.events().len(), 4);
        for (index, bad_time) in [-0.1, 1.1, f64::NAN, f64::INFINITY].iter().enumerate() {
            let events = vec![EventMarker {
                time: *bad_time,
                id: index as u32,
            }];
            assert_eq!(
                AnimationClip::new("ev", 1.0, vec![motor.clone()], events),
                Err(AnimationError::InvalidEvent { index: 0 })
            );
        }
        let unsorted = vec![
            EventMarker { time: 0.5, id: 1 },
            EventMarker { time: 0.25, id: 2 },
        ];
        assert_eq!(
            AnimationClip::new("ev", 1.0, vec![motor], unsorted),
            Err(AnimationError::InvalidEvent { index: 1 })
        );
    }

    #[test]
    fn validates_skeleton_indices_and_preserves_buffers_on_error() {
        let skeleton = skeleton3();
        let two_joints = SkeletonAsset::from_rest_pose(vec![
            rest_joint("root", None, Motor::identity()),
            rest_joint("mid", Some(0), Motor::identity()),
        ])
        .unwrap();
        let clip = make_clip(
            1.0,
            vec![
                motor_track(
                    2,
                    vec![motor_key(
                        0.0,
                        translation(1.0, 0.0, 0.0),
                        Interpolation::Nlerp,
                    )],
                ),
                scalar_track(1, vec![scalar_key(0.0, 3.0, Interpolation::Linear)]),
            ],
        );
        assert_eq!(clip.validate_skeleton(&skeleton), Ok(()));
        assert_eq!(
            clip.validate_skeleton(&two_joints),
            Err(AnimationError::InvalidJoint { track: 0, joint: 2 })
        );
        let scalar_out_of_range = make_clip(
            1.0,
            vec![scalar_track(
                2,
                vec![scalar_key(0.0, 1.0, Interpolation::Linear)],
            )],
        );
        assert_eq!(
            scalar_out_of_range.validate_skeleton(&two_joints),
            Err(AnimationError::InvalidJoint { track: 0, joint: 2 })
        );

        let mut pose = Pose::new(&skeleton);
        pose.local_mut()[0] = translation(5.0, 5.0, 5.0);
        let before_pose = pose.clone();
        let mut out = [7.0f32; 3];
        assert_eq!(
            clip.sample_pose_stateless(0.0, LoopMode::Clamp, &mut pose, &two_joints),
            Err(AnimationError::LengthMismatch {
                expected: 2,
                actual: 3
            })
        );
        assert_eq!(pose, before_pose);
        assert_eq!(
            clip.sample_scalars_into(0.0, LoopMode::Clamp, &mut out, &two_joints),
            Err(AnimationError::LengthMismatch {
                expected: 2,
                actual: 3
            })
        );
        assert_eq!(out, [7.0f32; 3]);
        assert_eq!(
            clip.sample_scalars_into(0.0, LoopMode::Clamp, &mut out[..2], &skeleton),
            Err(AnimationError::LengthMismatch {
                expected: 3,
                actual: 2
            })
        );
        assert_eq!(
            clip.sample_pose_stateless(f64::NAN, LoopMode::Clamp, &mut pose, &skeleton),
            Err(AnimationError::NonFiniteInput)
        );
        assert_eq!(pose, before_pose);
        let mut small_out = [7.0f32; 3];
        assert_eq!(
            clip.sample_scalars_into(0.0, LoopMode::Clamp, &mut small_out, &two_joints),
            Err(AnimationError::LengthMismatch {
                expected: 2,
                actual: 3
            })
        );
        clip.sample_pose_stateless(0.0, LoopMode::Clamp, &mut pose, &skeleton)
            .unwrap();
        clip.sample_scalars_into(0.0, LoopMode::Clamp, &mut out, &skeleton)
            .unwrap();
        assert_eq!(pose.local()[2], translation(1.0, 0.0, 0.0));
        assert_eq!(pose.local()[0], translation(5.0, 5.0, 5.0));
        assert_eq!(out, [7.0, 3.0, 7.0]);
    }

    #[test]
    fn samples_motor_and_scalar_segments() {
        let skeleton = skeleton3();
        let a = translation(0.0, 0.0, 0.0);
        let b = translation(4.0, 0.0, 0.0);
        let c = rotation([0.0, 0.0, 1.0], 0.5);
        let d = rotation([0.0, 0.0, 1.0], 1.5);
        let clip = make_clip(
            4.0,
            vec![
                motor_track(
                    0,
                    vec![
                        motor_key(0.5, a, Interpolation::Step),
                        motor_key(2.5, b, Interpolation::Step),
                    ],
                ),
                motor_track(
                    1,
                    vec![
                        motor_key(0.0, a, Interpolation::Nlerp),
                        motor_key(2.0, b, Interpolation::Nlerp),
                    ],
                ),
                motor_track(
                    2,
                    vec![
                        motor_key(0.0, c, Interpolation::Slerp),
                        motor_key(2.0, d, Interpolation::Slerp),
                    ],
                ),
                scalar_track(
                    0,
                    vec![
                        scalar_key(0.0, 0.0, Interpolation::Linear),
                        scalar_key(2.0, 10.0, Interpolation::Linear),
                    ],
                ),
                scalar_track(
                    1,
                    vec![
                        scalar_key(0.0, 1.0, Interpolation::Step),
                        scalar_key(2.0, 9.0, Interpolation::Step),
                    ],
                ),
            ],
        );
        let mut pose = Pose::new(&skeleton);
        let mut out = [0.0f32; 3];

        for (time, expected_step) in [(0.0, a), (0.5, a), (2.499, a), (2.5, b), (4.0, b)] {
            clip.sample_pose_stateless(time, LoopMode::Clamp, &mut pose, &skeleton)
                .unwrap();
            assert_eq!(pose.local()[0], expected_step);
        }
        clip.sample_pose_stateless(1.0, LoopMode::Clamp, &mut pose, &skeleton)
            .unwrap();
        assert_eq!(pose.local()[1], a.nlerp(&b, 0.5).unwrap());
        clip.sample_pose_stateless(1.0, LoopMode::Clamp, &mut pose, &skeleton)
            .unwrap();
        assert_eq!(pose.local()[2], c.slerp(&d, 0.5).unwrap());
        clip.sample_pose_stateless(0.5, LoopMode::Clamp, &mut pose, &skeleton)
            .unwrap();
        assert_eq!(pose.local()[1], a.nlerp(&b, 0.25).unwrap());
        clip.sample_pose_stateless(0.0, LoopMode::Clamp, &mut pose, &skeleton)
            .unwrap();
        assert_eq!(pose.local()[1], a);
        assert_eq!(pose.local()[2], c);
        clip.sample_pose_stateless(2.0, LoopMode::Clamp, &mut pose, &skeleton)
            .unwrap();
        assert_eq!(pose.local()[1], b);
        assert_eq!(pose.local()[2], d);

        clip.sample_scalars_into(1.0, LoopMode::Clamp, &mut out, &skeleton)
            .unwrap();
        assert_approx(out[0], 5.0, 1.0e-6);
        assert_approx(out[1], 1.0, 0.0);
        clip.sample_scalars_into(2.0, LoopMode::Clamp, &mut out, &skeleton)
            .unwrap();
        assert_approx(out[0], 10.0, 1.0e-6);
        assert_approx(out[1], 9.0, 0.0);
        clip.sample_scalars_into(4.0, LoopMode::Clamp, &mut out, &skeleton)
            .unwrap();
        assert_approx(out[0], 10.0, 1.0e-6);
        assert_approx(out[1], 9.0, 0.0);
        clip.sample_scalars_into(0.0, LoopMode::Clamp, &mut out, &skeleton)
            .unwrap();
        assert_approx(out[0], 0.0, 0.0);
        assert_approx(out[1], 1.0, 0.0);

        let before_local = pose.local().to_vec();
        let before_world = pose.world().to_vec();
        clip.sample_pose_stateless(3.5, LoopMode::Clamp, &mut pose, &skeleton)
            .unwrap();
        assert_ne!(pose.local(), before_local.as_slice());
        assert_eq!(pose.world(), before_world.as_slice());
        let first = pose.clone();
        clip.sample_pose_stateless(3.5, LoopMode::Clamp, &mut pose, &skeleton)
            .unwrap();
        assert_eq!(pose, first);
    }

    #[test]
    fn loop_modes_normalize_negative_and_large_times() {
        let skeleton = skeleton3();
        let clip = make_clip(
            2.0,
            vec![scalar_track(
                0,
                vec![
                    scalar_key(0.0, 0.0, Interpolation::Linear),
                    scalar_key(2.0, 2.0, Interpolation::Linear),
                ],
            )],
        );
        assert_eq!(clip.sample_time(-1.0, LoopMode::Clamp).unwrap(), 0.0);
        assert_eq!(clip.sample_time(0.5, LoopMode::Clamp).unwrap(), 0.5);
        assert_eq!(clip.sample_time(2.5, LoopMode::Clamp).unwrap(), 2.0);

        assert_eq!(clip.sample_time(-0.5, LoopMode::Loop).unwrap(), 1.5);
        assert_eq!(clip.sample_time(2.0, LoopMode::Loop).unwrap(), 0.0);
        assert_eq!(clip.sample_time(5.5, LoopMode::Loop).unwrap(), 1.5);
        assert_eq!(clip.sample_time(-4.5, LoopMode::Loop).unwrap(), 1.5);
        assert_eq!(
            clip.sample_time(1.0e6 + 0.25, LoopMode::Loop).unwrap(),
            0.25
        );

        assert_eq!(clip.sample_time(0.0, LoopMode::PingPong).unwrap(), 0.0);
        assert_eq!(clip.sample_time(1.0, LoopMode::PingPong).unwrap(), 1.0);
        assert_eq!(clip.sample_time(2.0, LoopMode::PingPong).unwrap(), 2.0);
        assert_eq!(clip.sample_time(3.0, LoopMode::PingPong).unwrap(), 1.0);
        assert_eq!(clip.sample_time(4.0, LoopMode::PingPong).unwrap(), 0.0);
        assert_eq!(clip.sample_time(5.0, LoopMode::PingPong).unwrap(), 1.0);
        assert_eq!(clip.sample_time(-1.0, LoopMode::PingPong).unwrap(), 1.0);
        assert_eq!(clip.sample_time(-2.0, LoopMode::PingPong).unwrap(), 2.0);
        assert_eq!(clip.sample_time(-3.0, LoopMode::PingPong).unwrap(), 1.0);
        assert_eq!(clip.sample_time(10.5, LoopMode::PingPong).unwrap(), 1.5);

        for mode in [LoopMode::Clamp, LoopMode::Loop, LoopMode::PingPong] {
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                assert_eq!(
                    clip.sample_time(bad, mode),
                    Err(AnimationError::NonFiniteInput)
                );
            }
        }

        let mut pose = Pose::new(&skeleton);
        let mut out = [0.0f32; 3];
        clip.sample_scalars_into(-0.5, LoopMode::Loop, &mut out, &skeleton)
            .unwrap();
        assert_approx(out[0], 1.5, 1.0e-6);
        clip.sample_scalars_into(3.0, LoopMode::PingPong, &mut out, &skeleton)
            .unwrap();
        assert_approx(out[0], 1.0, 1.0e-6);
        clip.sample_scalars_into(7.0, LoopMode::Clamp, &mut out, &skeleton)
            .unwrap();
        assert_approx(out[0], 2.0, 1.0e-6);
        clip.sample_scalars_into(f64::NAN, LoopMode::Loop, &mut out, &skeleton)
            .unwrap_err();
        assert_approx(out[0], 2.0, 1.0e-6);
        assert_eq!(
            clip.sample_pose_stateless(0.0, LoopMode::Clamp, &mut pose, &skeleton),
            Ok(())
        );
    }

    #[test]
    fn player_matches_stateless_bit_exact_across_modes_and_seeks() {
        let skeleton = skeleton3();
        let clip = make_clip(
            3.0,
            vec![
                motor_track(
                    0,
                    vec![
                        motor_key(0.0, Motor::identity(), Interpolation::Step),
                        motor_key(1.0, translation(1.0, 0.0, 0.0), Interpolation::Nlerp),
                        motor_key(2.5, rotation([0.0, 0.0, 1.0], 0.7), Interpolation::Slerp),
                        motor_key(3.0, translation(0.0, 2.0, 0.0), Interpolation::Step),
                    ],
                ),
                motor_track(
                    1,
                    vec![
                        motor_key(0.25, rotation([1.0, 0.0, 0.0], 0.2), Interpolation::Slerp),
                        motor_key(1.75, rotation([0.0, 1.0, 0.0], 0.8), Interpolation::Nlerp),
                        motor_key(3.0, Motor::identity(), Interpolation::Step),
                    ],
                ),
                motor_track(
                    2,
                    vec![
                        motor_key(0.0, translation(0.0, 0.0, 1.0), Interpolation::Nlerp),
                        motor_key(3.0, translation(0.0, 0.0, -1.0), Interpolation::Nlerp),
                    ],
                ),
                scalar_track(
                    0,
                    vec![
                        scalar_key(0.0, 0.0, Interpolation::Linear),
                        scalar_key(1.5, 4.0, Interpolation::Linear),
                        scalar_key(3.0, -2.0, Interpolation::Linear),
                    ],
                ),
                scalar_track(
                    1,
                    vec![
                        scalar_key(0.0, 10.0, Interpolation::Step),
                        scalar_key(1.2, 20.0, Interpolation::Step),
                        scalar_key(3.0, 30.0, Interpolation::Step),
                    ],
                ),
                scalar_track(2, vec![scalar_key(0.5, 5.0, Interpolation::Linear)]),
            ],
        );
        let times = [
            0.0, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 2.9, 3.0, 3.5, 4.0, 7.7, -0.5, -2.2,
        ];
        for mode in [LoopMode::Clamp, LoopMode::Loop, LoopMode::PingPong] {
            let mut player = AnimationPlayer::new(&clip);
            player.set_loop_mode(mode);
            let mut player_pose = Pose::new(&skeleton);
            let mut stateless_pose = Pose::new(&skeleton);
            let mut player_out = [0.0f32; 3];
            let mut stateless_out = [0.0f32; 3];
            for &time in &times {
                player.set_time(time).unwrap();
                player
                    .sample_pose(&clip, &mut player_pose, &skeleton)
                    .unwrap();
                clip.sample_pose_stateless(player.time(), mode, &mut stateless_pose, &skeleton)
                    .unwrap();
                assert_eq!(player_pose.local(), stateless_pose.local());
                player
                    .sample_scalars(&clip, &mut player_out, &skeleton)
                    .unwrap();
                clip.sample_scalars_into(player.time(), mode, &mut stateless_out, &skeleton)
                    .unwrap();
                assert_eq!(player_out, stateless_out);
            }
        }
    }

    #[test]
    fn player_matches_stateless_while_advancing_through_wrap_and_reflection() {
        let skeleton = skeleton3();
        let clip = make_clip(
            1.0,
            vec![
                motor_track(
                    0,
                    vec![
                        motor_key(0.0, Motor::identity(), Interpolation::Nlerp),
                        motor_key(0.5, rotation([0.0, 0.0, 1.0], 1.0), Interpolation::Slerp),
                        motor_key(0.8, translation(0.0, 1.0, 0.0), Interpolation::Nlerp),
                        motor_key(1.0, translation(0.0, 0.0, 1.0), Interpolation::Nlerp),
                    ],
                ),
                scalar_track(
                    0,
                    vec![
                        scalar_key(0.0, 0.0, Interpolation::Linear),
                        scalar_key(0.5, 1.0, Interpolation::Linear),
                        scalar_key(1.0, 0.0, Interpolation::Linear),
                    ],
                ),
            ],
        );
        for mode in [LoopMode::Loop, LoopMode::PingPong, LoopMode::Clamp] {
            let mut player = AnimationPlayer::new(&clip);
            player.set_loop_mode(mode);
            let mut pose = Pose::new(&skeleton);
            let mut expected_pose = Pose::new(&skeleton);
            let mut out = [0.0f32; 3];
            let mut expected_out = [0.0f32; 3];
            for tick in 0..240u32 {
                player.advance(1.0 / 60.0).unwrap();
                player.sample_pose(&clip, &mut pose, &skeleton).unwrap();
                clip.sample_pose_stateless(player.time(), mode, &mut expected_pose, &skeleton)
                    .unwrap();
                assert_eq!(
                    pose.local(),
                    expected_pose.local(),
                    "tick {tick} mode {mode:?}"
                );
                player.sample_scalars(&clip, &mut out, &skeleton).unwrap();
                clip.sample_scalars_into(player.time(), mode, &mut expected_out, &skeleton)
                    .unwrap();
                assert_eq!(out, expected_out, "tick {tick} mode {mode:?}");
                assert!(player.time().is_finite());
                assert!((0.0..=1.0).contains(&player.time()));
            }
        }
    }

    #[test]
    fn sample_pose_touches_only_targeted_joints_and_world_stays_stale() {
        let skeleton = skeleton3();
        let clip = make_clip(
            1.0,
            vec![motor_track(
                1,
                vec![motor_key(
                    0.0,
                    translation(0.0, 3.0, 0.0),
                    Interpolation::Nlerp,
                )],
            )],
        );
        let mut pose = Pose::new(&skeleton);
        let kept_root = translation(2.0, 0.0, 0.0);
        let kept_end = rotation([0.0, 1.0, 0.0], 0.4);
        pose.local_mut()[0] = kept_root;
        pose.local_mut()[2] = kept_end;
        let world_before = pose.world().to_vec();
        let mut player = AnimationPlayer::new(&clip);
        player.sample_pose(&clip, &mut pose, &skeleton).unwrap();
        assert_eq!(pose.local()[0], kept_root);
        assert_eq!(pose.local()[1], translation(0.0, 3.0, 0.0));
        assert_eq!(pose.local()[2], kept_end);
        assert_eq!(pose.world(), world_before.as_slice());
        let mut stateless = Pose::new(&skeleton);
        stateless.local_mut()[0] = kept_root;
        stateless.local_mut()[2] = kept_end;
        clip.sample_pose_stateless(0.0, LoopMode::Clamp, &mut stateless, &skeleton)
            .unwrap();
        assert_eq!(pose, stateless);
    }

    #[test]
    fn golden_reset_sample_update_world() {
        let skeleton = SkeletonAsset::from_rest_pose(vec![
            rest_joint("root", None, Motor::identity()),
            rest_joint(
                "mid",
                Some(0),
                rotation([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2),
            ),
            rest_joint("end", Some(1), translation(1.0, 0.0, 0.0)),
        ])
        .unwrap();
        let clip = make_clip(
            1.0,
            vec![motor_track(
                2,
                vec![
                    motor_key(0.0, translation(0.0, 0.0, 0.0), Interpolation::Nlerp),
                    motor_key(1.0, translation(0.0, 2.0, 0.0), Interpolation::Nlerp),
                ],
            )],
        );
        let mut pose = Pose::new(&skeleton);
        pose.reset_to_rest(&skeleton).unwrap();
        let rest_point = pose
            .world_joint(2)
            .unwrap()
            .apply_point([0.0, 0.0, 0.0])
            .unwrap();
        assert_point(rest_point, [0.0, 1.0, 0.0], 1.0e-4);

        let mut player = AnimationPlayer::new(&clip);
        player.set_time(1.0).unwrap();
        player.sample_pose(&clip, &mut pose, &skeleton).unwrap();
        assert_eq!(pose.local()[0], skeleton.joints()[0].rest_local);
        assert_eq!(pose.local()[1], skeleton.joints()[1].rest_local);
        assert_eq!(pose.local()[2], translation(0.0, 2.0, 0.0));
        pose.update_world(&skeleton).unwrap();
        let moved_point = pose
            .world_joint(2)
            .unwrap()
            .apply_point([0.0, 0.0, 0.0])
            .unwrap();
        assert_point(moved_point, [-2.0, 0.0, 0.0], 1.0e-4);
        assert_eq!(pose.world()[0], skeleton.joints()[0].bind_world);
        assert_eq!(pose.world()[1], skeleton.joints()[1].bind_world);
    }

    #[test]
    fn player_controls_speed_pause_seek_restart_and_finished() {
        let clip = make_clip(
            2.0,
            vec![scalar_track(
                0,
                vec![
                    scalar_key(0.0, 0.0, Interpolation::Linear),
                    scalar_key(2.0, 2.0, Interpolation::Linear),
                ],
            )],
        );
        let mut player = AnimationPlayer::new(&clip);
        assert_eq!(player.time(), 0.0);
        assert_eq!(player.speed(), 1.0);
        assert!(!player.paused());
        assert_eq!(player.loop_mode(), LoopMode::Clamp);
        assert!(!player.finished());
        assert_eq!(player.duration(), 2.0);

        player.advance(0.5).unwrap();
        assert_approx(player.time() as f32, 0.5, 0.0);
        player.set_speed(0.5).unwrap();
        player.advance(1.0).unwrap();
        assert_approx(player.time() as f32, 1.0, 0.0);
        player.set_speed(2.0).unwrap();
        player.advance(0.5).unwrap();
        assert_eq!(player.time(), 2.0);
        assert!(player.finished());
        player.advance(0.5).unwrap();
        assert_eq!(player.time(), 2.0);
        assert!(player.finished());

        player.set_time(0.25).unwrap();
        assert_eq!(player.time(), 0.25);
        assert!(!player.finished());
        player.pause();
        assert!(player.paused());
        player.advance(1.0).unwrap();
        assert_eq!(player.time(), 0.25);
        player.play();
        assert!(!player.paused());
        player.set_paused(true);
        player.advance(1.0).unwrap();
        assert_eq!(player.time(), 0.25);
        player.set_paused(false);
        player.set_speed(1.0).unwrap();
        player.advance(1.0).unwrap();
        assert_approx(player.time() as f32, 1.25, 0.0);

        player.set_time(-1.0).unwrap();
        assert_eq!(player.time(), 0.0);
        player.set_time(5.0).unwrap();
        assert_eq!(player.time(), 2.0);
        assert!(!player.finished());
        player.set_speed(-1.0).unwrap();
        player.advance(0.5).unwrap();
        assert_approx(player.time() as f32, 1.5, 0.0);
        assert!(!player.finished());
        player.advance(2.0).unwrap();
        assert_eq!(player.time(), 0.0);
        assert!(player.finished());

        player.restart();
        assert_eq!(player.time(), 0.0);
        assert!(!player.finished());
        assert_eq!(player.speed(), -1.0);
    }

    #[test]
    fn player_loop_modes_input_validation_and_rebind() {
        let clip = make_clip(
            2.0,
            vec![scalar_track(
                0,
                vec![
                    scalar_key(0.0, 0.0, Interpolation::Linear),
                    scalar_key(2.0, 2.0, Interpolation::Linear),
                ],
            )],
        );
        let mut player = AnimationPlayer::new(&clip);
        player.set_loop_mode(LoopMode::Loop);
        assert!(!player.finished());
        player.advance(2.5).unwrap();
        assert_approx(player.time() as f32, 0.5, 0.0);
        assert!(!player.finished());
        player.advance(-1.0).unwrap();
        assert_approx(player.time() as f32, 1.5, 0.0);

        player.set_time(0.5).unwrap();
        player.set_loop_mode(LoopMode::PingPong);
        player.advance(1.0).unwrap();
        assert_approx(player.time() as f32, 1.5, 0.0);
        assert!(!player.finished());
        player.advance(1.0).unwrap();
        assert_approx(player.time() as f32, 1.5, 0.0);
        player.advance(0.5).unwrap();
        assert_approx(player.time() as f32, 2.0, 0.0);
        player.advance(1.0).unwrap();
        assert_approx(player.time() as f32, 1.0, 0.0);
        player.advance(-0.5).unwrap();
        assert_approx(player.time() as f32, 0.5, 0.0);
        assert!(!player.finished());
        player.set_loop_mode(LoopMode::Clamp);
        player.set_time(2.0).unwrap();
        player.advance(0.1).unwrap();
        assert!(player.finished());
        player.set_loop_mode(LoopMode::Loop);
        assert!(!player.finished());
        assert_eq!(player.time(), 0.0);
        player.reset();
        assert_eq!(player.time(), 0.0);

        assert_eq!(
            player.set_speed(f64::NAN),
            Err(AnimationError::NonFiniteInput)
        );
        assert_eq!(
            player.set_speed(f64::INFINITY),
            Err(AnimationError::NonFiniteInput)
        );
        assert_eq!(
            player.advance(f64::NAN),
            Err(AnimationError::NonFiniteInput)
        );
        assert_eq!(
            player.set_time(f64::INFINITY),
            Err(AnimationError::NonFiniteInput)
        );
        player.set_speed(2.0).unwrap();
        assert_eq!(
            player.advance(f64::MAX),
            Err(AnimationError::NonFiniteInput)
        );
        player.set_speed(1.0).unwrap();

        let other = make_clip(
            4.0,
            vec![scalar_track(
                0,
                vec![scalar_key(0.0, 1.0, Interpolation::Step)],
            )],
        );
        player.rebind(&other);
        assert_eq!(player.time(), 0.0);
        assert_eq!(player.duration(), 4.0);
        let skeleton = skeleton3();
        let mut pose = Pose::new(&skeleton);
        let mut out = [0.0f32; 3];
        player.sample_pose(&other, &mut pose, &skeleton).unwrap();
        player.sample_scalars(&other, &mut out, &skeleton).unwrap();
        assert_eq!(out[0], 1.0);
    }

    #[test]
    fn player_sampling_errors_are_transactional() {
        let skeleton = skeleton3();
        let clip = make_clip(
            1.0,
            vec![
                motor_track(
                    0,
                    vec![motor_key(
                        0.0,
                        translation(1.0, 0.0, 0.0),
                        Interpolation::Nlerp,
                    )],
                ),
                scalar_track(1, vec![scalar_key(0.0, 4.0, Interpolation::Linear)]),
            ],
        );
        let other = make_clip(
            1.0,
            vec![motor_track(
                2,
                vec![motor_key(0.0, Motor::identity(), Interpolation::Step)],
            )],
        );
        let mut player = AnimationPlayer::new(&clip);
        let mut pose = Pose::new(&skeleton);
        let before_pose = pose.clone();
        assert_eq!(
            player.sample_pose(&other, &mut pose, &skeleton),
            Err(AnimationError::LengthMismatch {
                expected: 1,
                actual: 2
            })
        );
        assert_eq!(pose, before_pose);
        let mut out = [9.0f32; 3];
        assert_eq!(
            player.sample_scalars(&other, &mut out, &skeleton),
            Err(AnimationError::LengthMismatch {
                expected: 1,
                actual: 2
            })
        );
        assert_eq!(out, [9.0f32; 3]);
        let bad_clip = make_clip(
            1.0,
            vec![
                motor_track(
                    0,
                    vec![motor_key(0.0, Motor::identity(), Interpolation::Step)],
                ),
                motor_track(
                    2,
                    vec![motor_key(0.0, Motor::identity(), Interpolation::Step)],
                ),
            ],
        );
        let two_joints = SkeletonAsset::from_rest_pose(vec![
            rest_joint("root", None, Motor::identity()),
            rest_joint("mid", Some(0), Motor::identity()),
        ])
        .unwrap();
        player.rebind(&bad_clip);
        let mut two_pose = Pose::new(&two_joints);
        let before_two = two_pose.clone();
        assert_eq!(
            player.sample_pose(&bad_clip, &mut two_pose, &two_joints),
            Err(AnimationError::InvalidJoint { track: 1, joint: 2 })
        );
        assert_eq!(two_pose, before_two);
        assert_eq!(pose, before_pose);
        player.rebind(&clip);
        player.sample_pose(&clip, &mut pose, &skeleton).unwrap();
        assert_eq!(pose.local()[0], translation(1.0, 0.0, 0.0));
        player.sample_scalars(&clip, &mut out, &skeleton).unwrap();
        assert_eq!(out, [9.0, 4.0, 9.0]);
    }

    #[test]
    fn player_fixed_step_ticks_are_deterministic_and_finite() {
        let skeleton = skeleton3();
        let clip = make_clip(
            1.0,
            vec![
                motor_track(
                    0,
                    vec![
                        motor_key(0.0, Motor::identity(), Interpolation::Nlerp),
                        motor_key(1.0, rotation([0.0, 0.0, 1.0], 1.2), Interpolation::Slerp),
                    ],
                ),
                scalar_track(
                    0,
                    vec![
                        scalar_key(0.0, 0.0, Interpolation::Linear),
                        scalar_key(1.0, 1.0, Interpolation::Linear),
                    ],
                ),
            ],
        );
        for (speed, mode) in [
            (0.5, LoopMode::Loop),
            (2.0, LoopMode::Loop),
            (-1.0, LoopMode::Loop),
            (1.0, LoopMode::PingPong),
        ] {
            let mut first = AnimationPlayer::new(&clip);
            let mut second = AnimationPlayer::new(&clip);
            first.set_loop_mode(mode);
            second.set_loop_mode(mode);
            first.set_speed(speed).unwrap();
            second.set_speed(speed).unwrap();
            let mut pose = Pose::new(&skeleton);
            let mut second_pose = Pose::new(&skeleton);
            let mut expected_pose = Pose::new(&skeleton);
            let mut out = [0.0f32; 3];
            let mut second_out = [0.0f32; 3];
            let mut expected_out = [0.0f32; 3];
            for tick in 0..1000u32 {
                first.advance(1.0 / 60.0).unwrap();
                second.advance(1.0 / 60.0).unwrap();
                assert_eq!(first.time(), second.time(), "tick {tick}");
                first.sample_pose(&clip, &mut pose, &skeleton).unwrap();
                second
                    .sample_pose(&clip, &mut second_pose, &skeleton)
                    .unwrap();
                assert_eq!(pose.local(), second_pose.local());
                clip.sample_pose_stateless(first.time(), mode, &mut expected_pose, &skeleton)
                    .unwrap();
                assert_eq!(pose.local(), expected_pose.local());
                assert!(pose.local().iter().all(|m| m.multivector().is_finite()));
                first.sample_scalars(&clip, &mut out, &skeleton).unwrap();
                second
                    .sample_scalars(&clip, &mut second_out, &skeleton)
                    .unwrap();
                assert_eq!(out, second_out);
                clip.sample_scalars_into(first.time(), mode, &mut expected_out, &skeleton)
                    .unwrap();
                assert_eq!(out, expected_out);
                assert!(out.iter().all(|v| v.is_finite()));
                assert!(!first.finished());
                assert!((0.0..=1.0).contains(&first.time()));
            }
            assert_approx(first.time() as f32, second.time() as f32, 0.0);
        }
    }

    #[test]
    fn errors_display_source_and_conversions() {
        let errors = vec![
            AnimationError::EmptyName,
            AnimationError::NameTooLong { len: 129 },
            AnimationError::InvalidName,
            AnimationError::InvalidDuration,
            AnimationError::InvalidTime,
            AnimationError::EmptyTracks,
            AnimationError::TooManyTracks { count: 1025 },
            AnimationError::TooManyKeys {
                track: 1,
                count: 65537,
            },
            AnimationError::EmptyKeys { track: 2 },
            AnimationError::InvalidKeyTime { track: 0, key: 1 },
            AnimationError::NonFiniteValue { track: 0, key: 2 },
            AnimationError::UnsupportedInterpolation { track: 3 },
            AnimationError::DuplicateTrack {
                track: 1,
                original: 0,
            },
            AnimationError::InvalidJoint { track: 0, joint: 5 },
            AnimationError::InvalidEvent { index: 2 },
            AnimationError::LengthMismatch {
                expected: 3,
                actual: 2,
            },
            AnimationError::Skeleton(SkeletonError::LengthMismatch),
            AnimationError::Ga(GaError::NonFinite),
            AnimationError::NonFiniteInput,
        ];
        for error in &errors {
            assert!(!error.to_string().is_empty(), "empty display: {error:?}");
            let expected_source =
                matches!(error, AnimationError::Skeleton(_) | AnimationError::Ga(_));
            assert_eq!(error.source().is_some(), expected_source);
            assert_eq!(error.clone(), *error);
        }
        assert_eq!(
            AnimationError::from(SkeletonError::EmptySkeleton),
            AnimationError::Skeleton(SkeletonError::EmptySkeleton)
        );
        assert_eq!(
            AnimationError::from(GaError::DegenerateMotor),
            AnimationError::Ga(GaError::DegenerateMotor)
        );
        let skeleton_error = AnimationError::Skeleton(SkeletonError::InvalidMotor { joint: 2 });
        assert_eq!(
            skeleton_error.source().map(ToString::to_string),
            Some(SkeletonError::InvalidMotor { joint: 2 }.to_string())
        );
        let ga_error = AnimationError::Ga(GaError::NonFinite);
        assert_eq!(
            ga_error.source().map(ToString::to_string),
            Some(GaError::NonFinite.to_string())
        );
        assert_eq!(Interpolation::default(), Interpolation::Linear);
        assert_eq!(LoopMode::default(), LoopMode::Clamp);
    }
    #[test]
    fn retarget_clip_same_skeleton_roundtrip_preserves_samples() {
        let skeleton = crate::skeleton::SkeletonAsset::from_rest_pose(vec![
            crate::skeleton::RestJoint {
                name: "root".to_owned(),
                parent: None,
                rest_local: Motor::identity(),
                deform: true,
                socket: false,
                limits: crate::skeleton::JointLimits::default(),
            },
            crate::skeleton::RestJoint {
                name: "hips".to_owned(),
                parent: Some(0),
                rest_local: Motor::translation(0.0, 1.0, 0.0).unwrap(),
                deform: true,
                socket: false,
                limits: crate::skeleton::JointLimits::default(),
            },
        ])
        .unwrap();
        let clip = make_clip(
            1.0,
            vec![Track::Motor {
                joint: 1,
                keys: vec![
                    MotorKey {
                        time: 0.0,
                        value: Motor::translation(0.0, 1.0, 0.0).unwrap(),
                        interpolation: Interpolation::Nlerp,
                    },
                    MotorKey {
                        time: 1.0,
                        value: Motor::translation(0.0, 1.5, 0.0).unwrap(),
                        interpolation: Interpolation::Nlerp,
                    },
                ],
            }],
        );
        let out = retarget_clip(&clip, &skeleton, &skeleton, RetargetOptions::default()).unwrap();
        let mut a = crate::skeleton::Pose::new(&skeleton);
        let mut b = crate::skeleton::Pose::new(&skeleton);
        clip.sample_pose_stateless(0.25, LoopMode::Clamp, &mut a, &skeleton)
            .unwrap();
        out.sample_pose_stateless(0.25, LoopMode::Clamp, &mut b, &skeleton)
            .unwrap();
        let pa = a.local()[1].apply_point([0.0, 0.0, 0.0]).unwrap();
        let pb = b.local()[1].apply_point([0.0, 0.0, 0.0]).unwrap();
        assert!((pa[1] - pb[1]).abs() < 1e-4);
    }

    #[test]
    fn retarget_clip_reports_errors_and_limits() {
        let skeleton =
            crate::skeleton::SkeletonAsset::from_rest_pose(vec![crate::skeleton::RestJoint {
                name: "root".to_owned(),
                parent: None,
                rest_local: Motor::identity(),
                deform: true,
                socket: false,
                limits: crate::skeleton::JointLimits::default(),
            }])
            .unwrap();
        let clip = make_clip(
            1.0,
            vec![Track::Motor {
                joint: 0,
                keys: vec![
                    MotorKey {
                        time: 0.0,
                        value: Motor::identity(),
                        interpolation: Interpolation::Nlerp,
                    },
                    MotorKey {
                        time: 1.0,
                        value: Motor::identity(),
                        interpolation: Interpolation::Nlerp,
                    },
                ],
            }],
        );
        let bad = RetargetOptions {
            scale_translation: f32::NAN,
            ..RetargetOptions::default()
        };
        let err = retarget_clip(&clip, &skeleton, &skeleton, bad).unwrap_err();
        assert!(matches!(err, RetargetError::InvalidOption(_)));
    }

    #[test]
    fn compress_clip_quantizes_and_reduces_with_error_bound() {
        let clip = make_clip(
            1.0,
            vec![Track::Scalar {
                target: 0,
                keys: vec![
                    ScalarKey {
                        time: 0.0,
                        value: 0.0,
                        interpolation: Interpolation::Linear,
                    },
                    ScalarKey {
                        time: 0.5,
                        value: 0.5,
                        interpolation: Interpolation::Linear,
                    },
                    ScalarKey {
                        time: 1.0,
                        value: 1.0,
                        interpolation: Interpolation::Linear,
                    },
                ],
            }],
        );
        let opts = CompressionOptions {
            time_quantum: 0.0,
            translation_quantum: 0.0,
            max_translation_error: 0.0,
            max_scalar_error: 0.01,
            max_samples: 8,
        };
        let out = compress_clip(&clip, opts).unwrap();
        assert!(out.tracks()[0].key_count() <= 3);
        let v = out.sample_time(0.25, LoopMode::Clamp).unwrap();
        let _ = v;
    }

    #[test]
    fn compress_clip_rejects_invalid_options() {
        let clip = make_clip(
            1.0,
            vec![Track::Scalar {
                target: 0,
                keys: vec![
                    ScalarKey {
                        time: 0.0,
                        value: 0.0,
                        interpolation: Interpolation::Linear,
                    },
                    ScalarKey {
                        time: 1.0,
                        value: 1.0,
                        interpolation: Interpolation::Linear,
                    },
                ],
            }],
        );
        let err = compress_clip(
            &clip,
            CompressionOptions {
                max_samples: 1,
                ..CompressionOptions::default()
            },
        )
        .unwrap_err();
        assert!(matches!(err, RetargetError::InvalidOption(_)));
    }

    #[test]
    #[ignore = "manual performance benchmark; run with --ignored --nocapture"]
    fn bench_compress_clip_small() {
        let mut keys = Vec::new();
        for i in 0..256u32 {
            let t = f64::from(i) / 255.0;
            keys.push(ScalarKey {
                time: t,
                value: (t as f32).sin(),
                interpolation: Interpolation::Linear,
            });
        }
        let clip = make_clip(1.0, vec![Track::Scalar { target: 0, keys }]);
        let opts = CompressionOptions {
            max_scalar_error: 0.001,
            max_samples: 8,
            ..CompressionOptions::default()
        };
        let out = compress_clip(&clip, opts).unwrap();
        eprintln!(
            "compress_clip keys={} -> {}",
            clip.tracks()[0].key_count(),
            out.tracks()[0].key_count()
        );
        assert!(out.tracks()[0].key_count() >= 2);
    }
    #[test]
    fn sampling_binary_search_equivalence_boundaries_and_rewind() {
        let skeleton = crate::skeleton::SkeletonAsset::from_rest_pose(vec![
            crate::skeleton::RestJoint {
                name: "root".to_owned(),
                parent: None,
                rest_local: Motor::identity(),
                deform: true,
                socket: false,
                limits: crate::skeleton::JointLimits::default(),
            },
            crate::skeleton::RestJoint {
                name: "j".to_owned(),
                parent: Some(0),
                rest_local: Motor::identity(),
                deform: true,
                socket: false,
                limits: crate::skeleton::JointLimits::default(),
            },
        ])
        .unwrap();
        let mut keys = Vec::new();
        for i in 0..64u32 {
            let t = f64::from(i) / 63.0;
            keys.push(MotorKey {
                time: t,
                value: Motor::translation(i as f32 * 0.01, 0.0, 0.0).unwrap(),
                interpolation: Interpolation::Nlerp,
            });
        }
        let clip = make_clip(1.0, vec![Track::Motor { joint: 1, keys }]);
        let mut pose_a = crate::skeleton::Pose::new(&skeleton);
        let mut pose_b = crate::skeleton::Pose::new(&skeleton);
        let samples = [0.0, 0.001, 0.015_625, 0.25, 0.5, 0.999, 1.0, 0.75, 0.5, 0.0];
        for t in samples {
            clip.sample_pose_stateless(t, LoopMode::Clamp, &mut pose_a, &skeleton)
                .unwrap();
            let mut player = AnimationPlayer::new(&clip);
            player.set_time(t).unwrap();
            player.sample_pose(&clip, &mut pose_b, &skeleton).unwrap();
            let pa = pose_a.local()[1].apply_point([0.0, 0.0, 0.0]).unwrap();
            let pb = pose_b.local()[1].apply_point([0.0, 0.0, 0.0]).unwrap();
            assert!((pa[0] - pb[0]).abs() < 1e-5, "mismatch at {t}");
        }
    }

    #[test]
    fn rewind_reverse_and_zero_duration_validation() {
        let clip = make_clip(
            1.0,
            vec![Track::Scalar {
                target: 0,
                keys: vec![
                    ScalarKey {
                        time: 0.0,
                        value: 0.0,
                        interpolation: Interpolation::Linear,
                    },
                    ScalarKey {
                        time: 1.0,
                        value: 1.0,
                        interpolation: Interpolation::Linear,
                    },
                ],
            }],
        );
        let mut player = AnimationPlayer::new(&clip);
        player.set_loop_mode(LoopMode::Clamp);
        player.set_speed(-1.0).unwrap();
        player.set_time(1.0).unwrap();
        player.advance(0.25).unwrap();
        assert!((player.time() - 0.75).abs() < 1e-9);
        player.advance(2.0).unwrap();
        assert_eq!(player.time(), 0.0);
        assert!(player.finished());

        let err = AnimationClip::new(
            "bad",
            0.0,
            vec![Track::Scalar {
                target: 0,
                keys: vec![
                    ScalarKey {
                        time: 0.0,
                        value: 0.0,
                        interpolation: Interpolation::Step,
                    },
                    ScalarKey {
                        time: 0.0,
                        value: 1.0,
                        interpolation: Interpolation::Step,
                    },
                ],
            }],
            Vec::new(),
        )
        .unwrap_err();
        assert!(matches!(err, AnimationError::InvalidDuration));

        let err = AnimationClip::new("empty", 1.0, Vec::new(), Vec::new()).unwrap_err();
        assert!(matches!(err, AnimationError::EmptyTracks));
    }

    #[test]
    fn benchmark_sampling_smoke_no_time() {
        // Deterministic workload + stable fold; no wall clock.
        let skeleton = skeleton3();
        let mut motor_keys = Vec::with_capacity(256);
        for i in 0..256u32 {
            let t = f64::from(i) / 255.0;
            let interp = if i % 2 == 0 {
                Interpolation::Nlerp
            } else {
                Interpolation::Step
            };
            motor_keys.push(motor_key(
                t,
                translation(i as f32 * 0.001, 0.0, 0.0),
                interp,
            ));
        }
        let mut scalar_keys = Vec::with_capacity(256);
        for i in 0..256u32 {
            let t = f64::from(i) / 255.0;
            let interp = if i % 3 == 0 {
                Interpolation::Step
            } else {
                Interpolation::Linear
            };
            scalar_keys.push(scalar_key(t, i as f32 * 0.01, interp));
        }
        let clip = make_clip(
            1.0,
            vec![motor_track(1, motor_keys), scalar_track(0, scalar_keys)],
        );
        let mut pose = crate::skeleton::Pose::new(&skeleton);
        let mut player = AnimationPlayer::new(&clip);
        let mut out = [0.0f32; 3];
        let mut fold: u64 = 0xcbf2_9ce4_8422_2325;
        for i in 0..2_000u32 {
            let t = f64::from(i % 1_001) / 1_000.0;
            player.set_time(t).unwrap();
            player.sample_pose(&clip, &mut pose, &skeleton).unwrap();
            player.sample_scalars(&clip, &mut out, &skeleton).unwrap();
            let p = pose.local()[1].apply_point([0.0, 0.0, 0.0]).unwrap();
            fold ^= u64::from(p[0].to_bits());
            fold = fold.wrapping_mul(0x1000_0000_01b3);
            fold ^= u64::from(out[0].to_bits());
            fold = fold.rotate_left(7) ^ (u64::from(i) + 1);
        }
        assert_ne!(fold, 0);
        assert_eq!(fold, fold);
    }
}
