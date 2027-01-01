//! Deterministic keyframe animation of Geometric Algebra motors.
//!
//! This module builds scene/camera/HUD pose animation on the `PGA3D` [`Motor`]
//! from [`crate::ga`] without any second quaternion/vector math path.
//!
//! # Time and units
//!
//! Key times and sample times are finite `f32` seconds in a caller-defined
//! timeline; the module never reads a clock and never uses wall time. A valid
//! [`MotorTrack`] is never empty, its key times are finite, non-negative, and
//! strictly increasing, and its length is at most [`MAX_KEYFRAMES`].
//!
//! Sampling uses a clamp policy outside the key range:
//!
//! - a non-finite sample time (`NaN`, `+Inf`, `-Inf`) returns
//!   [`AnimError::InvalidTime`];
//! - a finite time `<= keys[0].time`, including negative times, returns the
//!   first key pose;
//! - a finite time `>= keys[last].time` returns the last key pose.
//!
//! A sample time equal to a key time returns that key pose verbatim without
//! interpolation.
//!
//! # Interpolation
//!
//! Between adjacent keys `i` and `i + 1` the normalized position is computed in
//! `f64` as `u = (time - t_i) / (t_{i+1} - t_i)`, clamped to `0.0..=1.0` for
//! floating-point safety, and mapped through the track [`Easing`] to
//! `eased = easing.apply(u)`. The pose is then
//! `keys[i].pose.slerp(&keys[i + 1].pose, eased)` using the existing decoupled
//! [`Motor::slerp`]: shortest-arc rotor slerp for rotation plus linear
//! interpolation of the world-space translation, reconstructed as
//! `translation(t) * rotation(q)`. This is intentionally **not** an `SE(3)`
//! screw geodesic; GA-native alternatives are [`Motor::nlerp`] (DQS blend) and
//! [`Motor::sclerp`] (screw log/exp, constant speed) when a caller needs them.
//! The result is checked to be finite.
//!
//! [`Easing::Step`] evaluates to `0` for every `u < 1` and `1` at `u == 1`, so
//! a segment holds its start pose until the next key, which is returned
//! exactly. Easing input is strict: `t` must be finite and in `0.0..=1.0`;
//! anything else returns [`AnimError::InvalidEasing`].
//!
//! Sampling performs no heap allocation and never mutates the track. All
//! operations are deterministic: equal inputs produce bit-identical output.
//!
//! # Motor validation
//!
//! [`MotorKeyframe::new`] and [`MotorTrack::new`] renormalise every pose with
//! [`Motor::normalize`], rejecting degenerate, non-conformal, or non-finite
//! motors as [`AnimError::InvalidPose`] while preserving the underlying
//! [`GaError`] as the error source. `Motor` has no public invalid constructor,
//! but the track validates defensively so direct struct literals or future
//! motor producers cannot violate the unit-motor invariant.

use crate::ga::{GaError, Motor};
use std::fmt;

/// Maximum number of keyframes allowed in one [`MotorTrack`].
pub const MAX_KEYFRAMES: usize = 65_536;

/// Easing curve applied to the normalized segment parameter `u` in `0.0..=1.0`.
///
/// All curves map `0` to `0` and `1` to `1` and are monotonically
/// non-decreasing on the valid domain.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Easing {
    /// Identity curve `f(t) = t`.
    #[default]
    Linear,
    /// Step curve: `0` for `t < 1`, `1` at `t == 1`.
    Step,
    /// Quadratic ease-in `f(t) = t^2`.
    EaseInQuad,
    /// Quadratic ease-out `f(t) = 1 - (1 - t)^2`.
    EaseOutQuad,
    /// Quadratic ease-in-out: `2t^2` before `0.5`, `1 - 2(1 - t)^2` after.
    EaseInOutQuad,
    /// Smoothstep `f(t) = 3t^2 - 2t^3`.
    Smoothstep,
}

impl Easing {
    /// Evaluate the easing curve at normalized parameter `t`.
    ///
    /// `t` must be finite and within `0.0..=1.0`; values outside that domain
    /// (including `NaN` and infinities) return [`AnimError::InvalidEasing`].
    /// The result is finite and within `0.0..=1.0`.
    pub fn apply(&self, t: f32) -> Result<f32, AnimError> {
        if !t.is_finite() || !(0.0..=1.0).contains(&t) {
            return Err(AnimError::InvalidEasing);
        }
        let t64 = f64::from(t);
        let value = match self {
            Self::Linear => t64,
            Self::Step => {
                if t >= 1.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Self::EaseInQuad => t64 * t64,
            Self::EaseOutQuad => {
                let inverse = 1.0 - t64;
                1.0 - inverse * inverse
            }
            Self::EaseInOutQuad => {
                if t64 < 0.5 {
                    2.0 * t64 * t64
                } else {
                    let inverse = 1.0 - t64;
                    1.0 - 2.0 * inverse * inverse
                }
            }
            Self::Smoothstep => t64 * t64 * (3.0 - 2.0 * t64),
        };
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(AnimError::InvalidEasing);
        }
        let result = value as f32;
        if !result.is_finite() || !(0.0..=1.0).contains(&result) {
            return Err(AnimError::InvalidEasing);
        }
        Ok(result)
    }

    /// Stable lowercase name of the easing curve.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Step => "step",
            Self::EaseInQuad => "ease_in_quad",
            Self::EaseOutQuad => "ease_out_quad",
            Self::EaseInOutQuad => "ease_in_out_quad",
            Self::Smoothstep => "smoothstep",
        }
    }

    /// Parse an easing curve by its exact lowercase [`Self::as_str`] name.
    ///
    /// Unknown or differently cased names return [`AnimError::InvalidEasing`].
    pub fn parse(text: &str) -> Result<Self, AnimError> {
        match text {
            "linear" => Ok(Self::Linear),
            "step" => Ok(Self::Step),
            "ease_in_quad" => Ok(Self::EaseInQuad),
            "ease_out_quad" => Ok(Self::EaseOutQuad),
            "ease_in_out_quad" => Ok(Self::EaseInOutQuad),
            "smoothstep" => Ok(Self::Smoothstep),
            _ => Err(AnimError::InvalidEasing),
        }
    }
}

/// Interpolation mode for motor track sampling.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum MotorInterpolation {
    /// Spherical linear interpolation (default, shortest-arc).
    #[default]
    Slerp,
    /// Normalized linear interpolation (deterministic, cheaper).
    Nlerp,
}

impl MotorInterpolation {
    /// Stable lowercase name of the interpolation mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Slerp => "slerp",
            Self::Nlerp => "nlerp",
        }
    }

    /// Parse an interpolation mode by its exact lowercase [`Self::as_str`] name.
    pub fn parse(text: &str) -> Result<Self, AnimError> {
        match text {
            "slerp" => Ok(Self::Slerp),
            "nlerp" => Ok(Self::Nlerp),
            _ => Err(AnimError::InvalidInterpolation),
        }
    }
}

/// Loop/wrap mode for sampling outside the key time range.
///
/// `Clamp` preserves the existing default behavior: finite times before the
/// first key return the first pose and finite times after the last key return
/// the last pose.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum LoopMode {
    /// Clamp to the first/last key (default).
    #[default]
    Clamp,
    /// Repeat the track interval `[first, last]` by wrapping time.
    Repeat,
    /// Ping-pong the track interval forward and backward.
    PingPong,
}

impl LoopMode {
    /// Stable lowercase name of the loop mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Clamp => "clamp",
            Self::Repeat => "repeat",
            Self::PingPong => "ping_pong",
        }
    }

    /// Parse a loop mode by its exact lowercase [`Self::as_str`] name.
    pub fn parse(text: &str) -> Result<Self, AnimError> {
        match text {
            "clamp" => Ok(Self::Clamp),
            "repeat" => Ok(Self::Repeat),
            "ping_pong" => Ok(Self::PingPong),
            _ => Err(AnimError::InvalidLoopMode),
        }
    }
}

/// One keyframe of a [`MotorTrack`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotorKeyframe {
    /// Finite, non-negative key time in caller-defined seconds.
    pub time: f32,
    /// Pose at `time`; unit motor after validation by [`Self::new`] or a track
    /// constructor.
    pub pose: Motor,
}

impl MotorKeyframe {
    /// Create a validated keyframe, normalising the pose.
    ///
    /// Non-finite or negative `time` returns [`AnimError::InvalidKeyTime`]
    /// with index `0`; a degenerate or non-finite motor returns
    /// [`AnimError::InvalidPose`] with index `0` and the underlying [`GaError`]
    /// as source. Because a standalone keyframe has no list position, error
    /// indices from this constructor are always `0`; [`MotorTrack::new`]
    /// reports the actual element index.
    pub fn new(time: f32, pose: Motor) -> Result<Self, AnimError> {
        if !is_valid_key_time(time) {
            return Err(AnimError::InvalidKeyTime { index: 0 });
        }
        // Normalize -0.0 to +0.0 for deterministic storage/comparisons.
        let time = if time == 0.0 { 0.0 } else { time };
        let pose = pose
            .normalize()
            .map_err(|source| AnimError::InvalidPose { index: 0, source })?;
        Ok(Self { time, pose })
    }
}

fn is_valid_key_time(time: f32) -> bool {
    time.is_finite() && time >= 0.0
}

/// Deterministically sampled track of motor keyframes with one shared easing.
///
/// Constructed only through [`MotorTrack::new`], so the invariant "non-empty,
/// finite non-negative strictly increasing key times, at most
/// [`MAX_KEYFRAMES`] keys, unit finite motors" always holds.
#[derive(Clone, Debug, PartialEq)]
pub struct MotorTrack {
    keys: Vec<MotorKeyframe>,
    easing: Easing,
}

impl MotorTrack {
    /// Construct a validated track from keyframes and an easing curve.
    ///
    /// Validation is deterministic and ordered by key index:
    ///
    /// - an empty list returns [`AnimError::EmptyTrack`];
    /// - more than [`MAX_KEYFRAMES`] keys returns
    ///   [`AnimError::TooManyKeys`] without normalising any pose;
    /// - a `NaN`, infinite, or negative key time returns
    ///   [`AnimError::InvalidKeyTime`] with that key's index;
    /// - equal or decreasing adjacent key times return
    ///   [`AnimError::NonIncreasingKeyTime`] with the index of the offending
    ///   later key;
    /// - a pose failing [`Motor::normalize`] returns
    ///   [`AnimError::InvalidPose`] with that key's index and the underlying
    ///   [`GaError`] as source.
    ///
    /// Every accepted pose is stored in normalised form. On error no track is
    /// returned, so no partial state is observable.
    pub fn new(mut keys: Vec<MotorKeyframe>, easing: Easing) -> Result<Self, AnimError> {
        if keys.is_empty() {
            return Err(AnimError::EmptyTrack);
        }
        if keys.len() > MAX_KEYFRAMES {
            return Err(AnimError::TooManyKeys {
                count: keys.len(),
                max: MAX_KEYFRAMES,
            });
        }
        let mut previous_time: Option<f32> = None;
        for (index, key) in keys.iter_mut().enumerate() {
            if !is_valid_key_time(key.time) {
                return Err(AnimError::InvalidKeyTime { index });
            }
            // Normalize -0.0 to +0.0 for deterministic storage/comparisons.
            let time = if key.time == 0.0 { 0.0 } else { key.time };
            if let Some(previous) = previous_time {
                if time <= previous {
                    return Err(AnimError::NonIncreasingKeyTime { index });
                }
            }
            previous_time = Some(time);
            key.time = time;
            key.pose = key
                .pose
                .normalize()
                .map_err(|source| AnimError::InvalidPose { index, source })?;
        }
        Ok(Self { keys, easing })
    }

    /// Validated keyframes in strictly increasing time order.
    #[must_use]
    pub fn keys(&self) -> &[MotorKeyframe] {
        &self.keys
    }

    /// Easing curve applied to every segment.
    #[must_use]
    pub const fn easing(&self) -> Easing {
        self.easing
    }

    /// Track duration: the last key time, or `0.0` for a single-key track.
    ///
    /// A one-key track has zero duration even when its key time is non-zero;
    /// it still clamps every finite sample time to that single pose.
    #[must_use]
    pub fn duration(&self) -> f32 {
        if self.keys.len() <= 1 {
            return 0.0;
        }
        match self.keys.last() {
            Some(key) => key.time,
            None => 0.0,
        }
    }

    /// Sample the track at `time` using the track easing.
    ///
    /// Non-finite `time` returns [`AnimError::InvalidTime`]. Finite times
    /// before the first key (including negative values) clamp to the first
    /// pose; finite times after the last key clamp to the last pose; an exact
    /// key time returns that key pose verbatim. Interior segments use
    /// [`Motor::slerp`] at the eased normalized parameter. Errors from GA
    /// interpolation are mapped through `From<GaError>`: non-finite values
    /// become [`AnimError::NumericOverflow`], other GA errors become
    /// [`AnimError::InvalidPose`] with index `0`.
    ///
    /// Sampling does not allocate and does not mutate the track.
    pub fn sample(&self, time: f32) -> Result<Motor, AnimError> {
        self.sample_with(time, self.easing)
    }

    /// Sample the track at `time` with a caller-supplied easing override.
    ///
    /// Behaves exactly like [`Self::sample`] except the segment easing is
    /// `easing` instead of the track easing; the track is not mutated.
    pub fn sample_with(&self, time: f32, easing: Easing) -> Result<Motor, AnimError> {
        self.sample_with_interp(time, easing, MotorInterpolation::Slerp)
    }

    /// Sample the track at `time` with caller-supplied easing and interpolation mode.
    ///
    /// `MotorInterpolation::Slerp` preserves existing behavior; `Nlerp` uses
    /// deterministic normalized linear motor interpolation.
    pub fn sample_with_interp(
        &self,
        time: f32,
        easing: Easing,
        interp: MotorInterpolation,
    ) -> Result<Motor, AnimError> {
        self.sample_looped_with_interp(time, easing, LoopMode::Clamp, interp)
    }

    /// Sample the track at `time` using the track easing and a loop mode.
    pub fn sample_looped(&self, time: f32, mode: LoopMode) -> Result<Motor, AnimError> {
        self.sample_looped_with_interp(time, self.easing, mode, MotorInterpolation::Slerp)
    }

    /// Sample the track at `time` with caller-supplied easing and loop mode.
    pub fn sample_looped_with(
        &self,
        time: f32,
        easing: Easing,
        mode: LoopMode,
    ) -> Result<Motor, AnimError> {
        self.sample_looped_with_interp(time, easing, mode, MotorInterpolation::Slerp)
    }

    /// Sample the track at `time` with caller-supplied easing, loop mode and interpolation.
    ///
    /// `LoopMode::Clamp` preserves existing behavior. `Repeat` and `PingPong`
    /// wrap finite times into the track interval `[first_time, last_time]`.
    /// Tracks with zero duration (single key) always return the single pose for
    /// any finite sample time.
    pub fn sample_looped_with_interp(
        &self,
        time: f32,
        easing: Easing,
        mode: LoopMode,
        interp: MotorInterpolation,
    ) -> Result<Motor, AnimError> {
        if !time.is_finite() {
            return Err(AnimError::InvalidTime);
        }
        let mapped = self.map_time_for_mode(time, mode)?;
        self.sample_clamped(mapped, easing, interp)
    }

    /// Number of validated keyframes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    /// A track is never empty after successful construction.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    fn map_time_for_mode(&self, time: f32, mode: LoopMode) -> Result<f32, AnimError> {
        let first = self.keys.first().ok_or(AnimError::EmptyTrack)?;
        let last = self.keys.last().ok_or(AnimError::EmptyTrack)?;
        if matches!(mode, LoopMode::Clamp) {
            return Ok(time);
        }
        let start = f64::from(first.time);
        let end = f64::from(last.time);
        let duration = end - start;
        if !duration.is_finite() || duration < 0.0 {
            return Err(AnimError::NumericOverflow);
        }
        if duration == 0.0 {
            return Ok(first.time);
        }
        let t = f64::from(time);
        let mapped = match mode {
            LoopMode::Clamp => t,
            LoopMode::Repeat => {
                let offset = t - start;
                let wrapped = offset.rem_euclid(duration);
                start + wrapped
            }
            LoopMode::PingPong => {
                let period = duration * 2.0;
                if !period.is_finite() || period <= 0.0 {
                    return Err(AnimError::NumericOverflow);
                }
                let offset = t - start;
                let mut phase = offset.rem_euclid(period);
                if phase > duration {
                    phase = period - phase;
                }
                start + phase
            }
        };
        if !mapped.is_finite() {
            return Err(AnimError::NumericOverflow);
        }
        let clamped = mapped.clamp(start, end);
        let result = clamped as f32;
        if !result.is_finite() {
            return Err(AnimError::NumericOverflow);
        }
        // Keep result inside the valid key range after f32 rounding.
        if result < first.time {
            return Ok(first.time);
        }
        if result > last.time {
            return Ok(last.time);
        }
        Ok(result)
    }

    fn sample_clamped(
        &self,
        time: f32,
        easing: Easing,
        interp: MotorInterpolation,
    ) -> Result<Motor, AnimError> {
        if !time.is_finite() {
            return Err(AnimError::InvalidTime);
        }
        let first = self.keys.first().ok_or(AnimError::EmptyTrack)?;
        if time <= first.time {
            return Ok(first.pose);
        }
        let last = self.keys.last().ok_or(AnimError::EmptyTrack)?;
        if time >= last.time {
            return Ok(last.pose);
        }
        // `first.time < time < last.time` implies at least two keys.
        let mut low = 0usize;
        let mut high = self.keys.len().saturating_sub(1);
        while high - low > 1 {
            let middle = low + (high - low) / 2;
            let key = self.keys.get(middle).ok_or(AnimError::NumericOverflow)?;
            if key.time == time {
                return Ok(key.pose);
            }
            if key.time < time {
                low = middle;
            } else {
                high = middle;
            }
        }
        let start = self.keys.get(low).ok_or(AnimError::NumericOverflow)?;
        let end = self.keys.get(high).ok_or(AnimError::NumericOverflow)?;
        let span = f64::from(end.time) - f64::from(start.time);
        if !span.is_finite() || span <= 0.0 {
            return Err(AnimError::NonIncreasingKeyTime { index: high });
        }
        let normalized = (f64::from(time) - f64::from(start.time)) / span;
        if !normalized.is_finite() {
            return Err(AnimError::NumericOverflow);
        }
        let normalized = normalized.clamp(0.0, 1.0);
        let eased = easing.apply(normalized as f32)?;
        let pose = match interp {
            MotorInterpolation::Slerp => start.pose.slerp(&end.pose, eased),
            MotorInterpolation::Nlerp => start.pose.nlerp(&end.pose, eased),
        }
        .map_err(AnimError::from)?;
        pose.multivector()
            .validate()
            .map_err(|_| AnimError::NumericOverflow)?;
        Ok(pose)
    }
}
/// Typed errors returned by GA animation operations.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AnimError {
    /// A track was constructed with no keyframes.
    EmptyTrack,
    /// A track exceeded [`MAX_KEYFRAMES`].
    TooManyKeys {
        /// Supplied keyframe count.
        count: usize,
        /// Maximum permitted keyframe count.
        max: usize,
    },
    /// A key time is `NaN`, infinite, or negative; `index` is the key index.
    InvalidKeyTime {
        /// Zero-based index of the offending keyframe.
        index: usize,
    },
    /// A key time is not strictly greater than the previous key time.
    NonIncreasingKeyTime {
        /// Zero-based index of the offending later keyframe.
        index: usize,
    },
    /// A key pose failed motor normalisation; the inner error is available via
    /// [`std::error::Error::source`].
    InvalidPose {
        /// Zero-based index of the offending keyframe (`0` for standalone
        /// keyframes and sampling errors).
        index: usize,
        /// Underlying geometric algebra error.
        source: GaError,
    },
    /// A sample time is `NaN` or infinite.
    InvalidTime,
    /// An easing parameter is outside the valid `0.0..=1.0` domain or an
    /// easing name is unknown.
    InvalidEasing,
    /// An interpolation mode name is unknown.
    InvalidInterpolation,
    /// A loop mode name is unknown.
    InvalidLoopMode,
    /// An interpolation result overflowed `f32` or was non-finite.
    NumericOverflow,
    /// Reserve for a keyframe buffer allocation failure.
    AllocationFailed,
}

impl fmt::Display for AnimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyTrack => f.write_str("motor track has no keyframes"),
            Self::TooManyKeys { count, max } => {
                write!(f, "motor track has {count} keyframes; maximum is {max}")
            }
            Self::InvalidKeyTime { index } => {
                write!(f, "keyframe {index} time must be finite and non-negative")
            }
            Self::NonIncreasingKeyTime { index } => write!(
                f,
                "keyframe {index} time must be strictly greater than the previous key time"
            ),
            Self::InvalidPose { index, source } => {
                write!(f, "keyframe {index} pose is invalid: {source}")
            }
            Self::InvalidTime => f.write_str("sample time must be finite"),
            Self::InvalidEasing => f.write_str("easing parameter must be finite and within 0..=1"),
            Self::InvalidInterpolation => f.write_str("interpolation mode name is unknown"),
            Self::InvalidLoopMode => f.write_str("loop mode name is unknown"),
            Self::NumericOverflow => f.write_str("numeric overflow in motor animation"),
            Self::AllocationFailed => f.write_str("failed to allocate motor keyframes"),
        }
    }
}

impl std::error::Error for AnimError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidPose { source, .. } => Some(source),
            _ => None,
        }
    }
}

impl From<GaError> for AnimError {
    fn from(error: GaError) -> Self {
        match error {
            GaError::NonFinite => Self::NumericOverflow,
            other => Self::InvalidPose {
                index: 0,
                source: other,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;
    use std::f32::consts::FRAC_PI_2;

    const TOL: f32 = 1e-4;

    fn identity() -> Motor {
        Motor::identity()
    }

    fn translation(x: f32, y: f32, z: f32) -> Motor {
        Motor::translation(x, y, z).unwrap()
    }

    fn rotation_z(angle: f32) -> Motor {
        Motor::rotation([0.0, 0.0, 1.0], angle).unwrap()
    }

    fn key(time: f32, pose: Motor) -> MotorKeyframe {
        MotorKeyframe { time, pose }
    }

    fn assert_close(actual: f32, expected: f32, tolerance: f32) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected}, got {actual}, tolerance {tolerance}"
        );
    }

    fn assert_point_close(actual: [f32; 3], expected: [f32; 3], tolerance: f32) {
        for axis in 0..3 {
            assert_close(actual[axis], expected[axis], tolerance);
        }
    }

    #[test]
    fn easing_endpoints_and_midpoints_are_analytic() {
        let easings = [
            Easing::Linear,
            Easing::Step,
            Easing::EaseInQuad,
            Easing::EaseOutQuad,
            Easing::EaseInOutQuad,
            Easing::Smoothstep,
        ];
        for easing in easings {
            assert_eq!(easing.apply(0.0), Ok(0.0), "{easing:?} at 0");
            assert_eq!(easing.apply(1.0), Ok(1.0), "{easing:?} at 1");
        }
        let midpoints = [
            (Easing::Linear, 0.5),
            (Easing::Step, 0.0),
            (Easing::EaseInQuad, 0.25),
            (Easing::EaseOutQuad, 0.75),
            (Easing::EaseInOutQuad, 0.5),
            (Easing::Smoothstep, 0.5),
        ];
        for (easing, expected) in midpoints {
            let actual = easing.apply(0.5).unwrap();
            assert_close(actual, expected, 1e-6);
        }
        assert_close(Easing::EaseInQuad.apply(0.25).unwrap(), 0.0625, 1e-6);
        assert_close(Easing::EaseOutQuad.apply(0.25).unwrap(), 0.4375, 1e-6);
        assert_close(Easing::EaseInOutQuad.apply(0.25).unwrap(), 0.125, 1e-6);
        assert_close(Easing::EaseInOutQuad.apply(0.75).unwrap(), 0.875, 1e-6);
        assert_close(Easing::Smoothstep.apply(0.25).unwrap(), 0.15625, 1e-6);
        assert_close(Easing::Smoothstep.apply(0.75).unwrap(), 0.84375, 1e-6);
        assert_close(Easing::Step.apply(0.999_999).unwrap(), 0.0, 0.0);
    }

    #[test]
    fn easing_is_monotonic_on_grid() {
        let easings = [
            Easing::Linear,
            Easing::Step,
            Easing::EaseInQuad,
            Easing::EaseOutQuad,
            Easing::EaseInOutQuad,
            Easing::Smoothstep,
        ];
        for easing in easings {
            let mut previous = -1.0f32;
            for step in 0..=100 {
                let t = step as f32 / 100.0;
                let value = easing.apply(t).unwrap();
                assert!(value.is_finite() && (0.0..=1.0).contains(&value));
                assert!(
                    value >= previous,
                    "{easing:?} decreased at {t}: {previous} -> {value}"
                );
                previous = value;
            }
        }
    }

    #[test]
    fn easing_rejects_invalid_parameters_and_names() {
        for invalid in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.001,
            1.001,
            -1.0,
            2.0,
        ] {
            for easing in [
                Easing::Linear,
                Easing::Step,
                Easing::EaseInQuad,
                Easing::EaseOutQuad,
                Easing::EaseInOutQuad,
                Easing::Smoothstep,
            ] {
                assert_eq!(
                    easing.apply(invalid),
                    Err(AnimError::InvalidEasing),
                    "{easing:?} at {invalid}"
                );
            }
        }
        let names = [
            (Easing::Linear, "linear"),
            (Easing::Step, "step"),
            (Easing::EaseInQuad, "ease_in_quad"),
            (Easing::EaseOutQuad, "ease_out_quad"),
            (Easing::EaseInOutQuad, "ease_in_out_quad"),
            (Easing::Smoothstep, "smoothstep"),
        ];
        for (easing, name) in names {
            assert_eq!(easing.as_str(), name);
            assert_eq!(Easing::parse(name), Ok(easing));
        }
        for bad in ["", "Linear", "ease-in-quad", "smoothstep "] {
            assert_eq!(Easing::parse(bad), Err(AnimError::InvalidEasing));
        }
        assert_eq!(Easing::default(), Easing::Linear);
    }

    #[test]
    fn keyframe_new_validates_time_and_normalises_pose() {
        let pose = translation(1.0, 2.0, 3.0);
        let frame = MotorKeyframe::new(1.5, pose).unwrap();
        assert_eq!(frame.time, 1.5);
        assert!(frame.pose.approx_eq(&pose, 1e-6));
        assert_eq!(frame.pose.apply_point([0.0; 3]).unwrap(), [1.0, 2.0, 3.0]);

        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.5] {
            assert_eq!(
                MotorKeyframe::new(invalid, pose),
                Err(AnimError::InvalidKeyTime { index: 0 })
            );
        }
        assert!(MotorKeyframe::new(0.0, pose).is_ok());
    }

    #[test]
    fn track_new_rejects_empty_and_too_many_keys() {
        assert_eq!(
            MotorTrack::new(Vec::new(), Easing::Linear),
            Err(AnimError::EmptyTrack)
        );
        let mut keys = Vec::new();
        for index in 0..=MAX_KEYFRAMES {
            keys.push(key(index as f32, identity()));
        }
        assert_eq!(
            MotorTrack::new(keys, Easing::Linear),
            Err(AnimError::TooManyKeys {
                count: MAX_KEYFRAMES + 1,
                max: MAX_KEYFRAMES,
            })
        );
    }

    #[test]
    fn track_allows_exactly_max_keyframes() {
        let mut keys = Vec::new();
        for index in 0..MAX_KEYFRAMES {
            keys.push(key(index as f32, identity()));
        }
        let track = MotorTrack::new(keys, Easing::Linear).unwrap();
        assert_eq!(track.keys().len(), MAX_KEYFRAMES);
        assert_eq!(track.duration(), (MAX_KEYFRAMES - 1) as f32);
        assert_eq!(track.sample(1.5).unwrap(), identity());
        assert_eq!(track.sample(track.duration()).unwrap(), identity());
    }

    #[test]
    fn track_new_rejects_bad_key_times_with_index() {
        let cases = [
            (f32::NAN, 0usize),
            (f32::INFINITY, 0),
            (f32::NEG_INFINITY, 0),
            (-0.001, 0),
            (-1.0, 0),
        ];
        for (bad_time, index) in cases {
            let keys = vec![key(bad_time, identity())];
            assert_eq!(
                MotorTrack::new(keys, Easing::Linear),
                Err(AnimError::InvalidKeyTime { index })
            );
        }
        for bad_time in [f32::NAN, f32::INFINITY, -1.0] {
            let keys = vec![key(0.0, identity()), key(bad_time, identity())];
            assert_eq!(
                MotorTrack::new(keys, Easing::Linear),
                Err(AnimError::InvalidKeyTime { index: 1 })
            );
        }
    }

    #[test]
    fn track_new_rejects_non_increasing_key_times() {
        let duplicate = vec![
            key(0.0, identity()),
            key(1.0, identity()),
            key(1.0, identity()),
        ];
        assert_eq!(
            MotorTrack::new(duplicate, Easing::Linear),
            Err(AnimError::NonIncreasingKeyTime { index: 2 })
        );
        let descending = vec![
            key(0.0, identity()),
            key(2.0, identity()),
            key(1.0, identity()),
        ];
        assert_eq!(
            MotorTrack::new(descending, Easing::Linear),
            Err(AnimError::NonIncreasingKeyTime { index: 2 })
        );
        let zero_pair = vec![key(0.0, identity()), key(0.0, identity())];
        assert_eq!(
            MotorTrack::new(zero_pair, Easing::Linear),
            Err(AnimError::NonIncreasingKeyTime { index: 1 })
        );
        let negative_zero_pair = vec![key(0.0, identity()), key(-0.0, identity())];
        assert_eq!(
            MotorTrack::new(negative_zero_pair, Easing::Linear),
            Err(AnimError::NonIncreasingKeyTime { index: 1 })
        );
    }

    #[test]
    fn track_new_exposes_keys_easing_and_duration() {
        let first = translation(10.0, 0.0, 0.0);
        let second = rotation_z(FRAC_PI_2);
        let keys = vec![key(0.5, first), key(2.0, second)];
        let track = MotorTrack::new(keys.clone(), Easing::Smoothstep).unwrap();
        assert_eq!(track.easing(), Easing::Smoothstep);
        assert_eq!(track.duration(), 2.0);
        assert_eq!(track.keys().len(), 2);
        assert_eq!(track.keys()[0].time, 0.5);
        assert_eq!(track.keys()[1].time, 2.0);
        assert!(track.keys()[0].pose.approx_eq(&first, 1e-6));
        assert!(track.keys()[1].pose.approx_eq(&second, 1e-6));
        assert!(track.keys()[0].pose.approx_eq(&keys[0].pose, 1e-6));

        let single = MotorTrack::new(vec![key(3.0, identity())], Easing::Step).unwrap();
        assert_eq!(single.duration(), 0.0);
        assert_eq!(single.keys().len(), 1);
        assert_eq!(single.easing(), Easing::Step);
    }

    #[test]
    fn ga_errors_map_to_animation_errors() {
        assert_eq!(
            AnimError::from(GaError::NonFinite),
            AnimError::NumericOverflow
        );
        for error in [
            GaError::DegenerateMotor,
            GaError::InvalidMotor,
            GaError::DegenerateNorm,
            GaError::DegenerateAxis,
        ] {
            let mapped = AnimError::from(error);
            assert_eq!(
                mapped,
                AnimError::InvalidPose {
                    index: 0,
                    source: error,
                }
            );
            assert_eq!(
                mapped.source().map(ToString::to_string),
                Some(error.to_string())
            );
        }
        assert!(AnimError::NumericOverflow.source().is_none());
    }

    #[test]
    fn sample_clamps_before_and_after_range() {
        let first = translation(1.0, 2.0, 3.0);
        let last = translation(4.0, 5.0, 6.0);
        let track = MotorTrack::new(vec![key(1.0, first), key(2.0, last)], Easing::Linear).unwrap();
        assert_eq!(track.sample(-100.0).unwrap(), track.keys()[0].pose);
        assert_eq!(track.sample(-0.0).unwrap(), track.keys()[0].pose);
        assert_eq!(track.sample(0.0).unwrap(), track.keys()[0].pose);
        assert_eq!(track.sample(0.999).unwrap(), track.keys()[0].pose);
        assert_eq!(track.sample(1.0).unwrap(), track.keys()[0].pose);
        assert_eq!(track.sample(2.0).unwrap(), track.keys()[1].pose);
        assert_eq!(track.sample(2.001).unwrap(), track.keys()[1].pose);
        assert_eq!(track.sample(f32::MAX).unwrap(), track.keys()[1].pose);
        assert_eq!(
            track.sample(f32::MIN_POSITIVE).unwrap(),
            track.keys()[0].pose
        );
    }

    #[test]
    fn sample_returns_exact_key_poses() {
        let poses = [
            translation(1.0, 0.0, 0.0),
            rotation_z(FRAC_PI_2),
            Motor::from_axis_angle([1.0, 2.0, 3.0], 0.75, [3.0, -2.0, 5.0]).unwrap(),
            translation(-4.0, 2.0, 0.5),
        ];
        let keys: Vec<MotorKeyframe> = poses
            .iter()
            .enumerate()
            .map(|(index, pose)| key(index as f32 * 0.75, *pose))
            .collect();
        let track = MotorTrack::new(keys, Easing::Linear).unwrap();
        for (index, frame) in track.keys().iter().enumerate() {
            assert_eq!(track.sample(frame.time).unwrap(), frame.pose, "key {index}");
        }
        for frame in track.keys() {
            assert_eq!(track.sample(frame.time).unwrap(), frame.pose);
        }
    }

    #[test]
    fn sample_midpoint_linearly_interpolates_translation() {
        let start = identity();
        let end = translation(10.0, 0.0, 0.0);
        let track = MotorTrack::new(vec![key(0.0, start), key(1.0, end)], Easing::Linear).unwrap();
        let middle = track.sample(0.5).unwrap();
        assert_point_close(middle.apply_point([0.0; 3]).unwrap(), [5.0, 0.0, 0.0], TOL);
        let expected = start.slerp(&end, 0.5).unwrap();
        assert!(middle.approx_eq(&expected, 0.0));
        let quarter = track.sample(0.25).unwrap();
        assert_point_close(quarter.apply_point([0.0; 3]).unwrap(), [2.5, 0.0, 0.0], TOL);
    }

    #[test]
    fn sample_midpoint_interpolates_quarter_turn_and_rotation_plus_translation() {
        let start = identity();
        let turn = rotation_z(FRAC_PI_2);
        let track = MotorTrack::new(vec![key(0.0, start), key(2.0, turn)], Easing::Linear).unwrap();
        let middle = track.sample(1.0).unwrap();
        let rotated = middle.apply_point([1.0, 0.0, 0.0]).unwrap();
        let half_sqrt = 0.5f32.sqrt();
        assert_point_close(rotated, [half_sqrt, half_sqrt, 0.0], TOL);

        let complex = Motor::from_axis_angle([0.0, 0.0, 1.0], FRAC_PI_2, [10.0, 0.0, 0.0]).unwrap();
        let track =
            MotorTrack::new(vec![key(0.0, start), key(4.0, complex)], Easing::Linear).unwrap();
        let middle = track.sample(2.0).unwrap();
        let expected = start.slerp(&complex, 0.5).unwrap();
        assert!(middle.approx_eq(&expected, 0.0));
        assert_point_close(
            middle.apply_point([1.0, 0.0, 0.0]).unwrap(),
            expected.apply_point([1.0, 0.0, 0.0]).unwrap(),
            TOL,
        );
        assert_point_close(middle.apply_point([0.0; 3]).unwrap(), [5.0, 0.0, 0.0], TOL);
    }

    #[test]
    fn sample_selects_the_correct_segment_across_multiple_keys() {
        let a = translation(0.0, 0.0, 0.0);
        let b = translation(10.0, 0.0, 0.0);
        let c = translation(10.0, 20.0, 0.0);
        let d = translation(-10.0, 0.0, 0.0);
        let track = MotorTrack::new(
            vec![key(0.0, a), key(1.0, b), key(3.0, c), key(4.0, d)],
            Easing::Linear,
        )
        .unwrap();
        assert_eq!(track.duration(), 4.0);
        assert_point_close(
            track.sample(0.5).unwrap().apply_point([0.0; 3]).unwrap(),
            [5.0, 0.0, 0.0],
            TOL,
        );
        assert_eq!(track.sample(1.0).unwrap(), track.keys()[1].pose);
        assert_point_close(
            track.sample(2.0).unwrap().apply_point([0.0; 3]).unwrap(),
            [10.0, 10.0, 0.0],
            TOL,
        );
        assert_eq!(track.sample(3.0).unwrap(), track.keys()[2].pose);
        assert_point_close(
            track.sample(3.5).unwrap().apply_point([0.0; 3]).unwrap(),
            [0.0, 10.0, 0.0],
            TOL,
        );
        assert_eq!(track.sample(4.0).unwrap(), track.keys()[3].pose);
        assert_eq!(track.sample(100.0).unwrap(), track.keys()[3].pose);
    }

    #[test]
    fn step_easing_holds_previous_pose_until_next_key() {
        let start = translation(1.0, 0.0, 0.0);
        let end = translation(9.0, 0.0, 0.0);
        let track = MotorTrack::new(vec![key(0.0, start), key(2.0, end)], Easing::Step).unwrap();
        for time in [0.0, 0.25, 1.0, 1.5, 1.999] {
            let pose = track.sample(time).unwrap();
            assert_point_close(pose.apply_point([0.0; 3]).unwrap(), [1.0, 0.0, 0.0], TOL);
        }
        assert_eq!(track.sample(2.0).unwrap(), track.keys()[1].pose);
        assert_eq!(track.sample(2.5).unwrap(), track.keys()[1].pose);
    }

    #[test]
    fn sample_with_overrides_easing_without_mutating_track() {
        let start = identity();
        let end = translation(10.0, 0.0, 0.0);
        let track = MotorTrack::new(vec![key(0.0, start), key(1.0, end)], Easing::Linear).unwrap();
        let before = track.clone();
        let linear = track.sample(0.5).unwrap();
        assert!(linear.approx_eq(&track.sample_with(0.5, Easing::Linear).unwrap(), 0.0));
        let step = track.sample_with(0.5, Easing::Step).unwrap();
        assert_point_close(step.apply_point([0.0; 3]).unwrap(), [0.0, 0.0, 0.0], TOL);
        let in_quad = track.sample_with(0.5, Easing::EaseInQuad).unwrap();
        let expected = start.slerp(&end, 0.25).unwrap();
        assert!(in_quad.approx_eq(&expected, 0.0));
        assert_eq!(track, before);
        assert_eq!(track.easing(), Easing::Linear);
    }

    #[test]
    fn sample_uses_easing_curve_for_segment_parameter() {
        let start = identity();
        let end = translation(10.0, 0.0, 0.0);
        let track =
            MotorTrack::new(vec![key(0.0, start), key(1.0, end)], Easing::EaseInQuad).unwrap();
        let sampled = track.sample(0.5).unwrap();
        let expected = start.slerp(&end, 0.25).unwrap();
        assert!(sampled.approx_eq(&expected, 0.0));
        assert_point_close(sampled.apply_point([0.0; 3]).unwrap(), [2.5, 0.0, 0.0], TOL);
    }

    #[test]
    fn sample_single_key_track_returns_pose_for_finite_times() {
        let pose = translation(3.0, -1.0, 2.0);
        let track = MotorTrack::new(vec![key(5.0, pose)], Easing::Linear).unwrap();
        assert_eq!(track.sample(-1.0).unwrap(), track.keys()[0].pose);
        assert_eq!(track.sample(0.0).unwrap(), track.keys()[0].pose);
        assert_eq!(track.sample(5.0).unwrap(), track.keys()[0].pose);
        assert_eq!(track.sample(f32::MAX).unwrap(), track.keys()[0].pose);
        assert_eq!(track.sample(f32::NAN), Err(AnimError::InvalidTime));
        assert_eq!(track.sample(f32::INFINITY), Err(AnimError::InvalidTime));
    }

    #[test]
    fn sample_rejects_non_finite_times() {
        let track = MotorTrack::new(
            vec![key(0.0, identity()), key(1.0, translation(1.0, 0.0, 0.0))],
            Easing::Linear,
        )
        .unwrap();
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(track.sample(invalid), Err(AnimError::InvalidTime));
            assert_eq!(
                track.sample_with(invalid, Easing::Smoothstep),
                Err(AnimError::InvalidTime)
            );
        }
    }

    #[test]
    fn sample_extreme_times_clamp_or_report_overflow() {
        let track = MotorTrack::new(
            vec![
                key(0.0, identity()),
                key(f32::MAX, translation(10.0, 0.0, 0.0)),
            ],
            Easing::Linear,
        )
        .unwrap();
        assert_eq!(track.sample(0.0).unwrap(), track.keys()[0].pose);
        assert_eq!(track.sample(f32::MAX).unwrap(), track.keys()[1].pose);
        let result = track.sample(f32::MAX / 2.0);
        assert!(result.is_ok() || matches!(result, Err(AnimError::NumericOverflow)));

        let huge = Motor::translation(1.0e38, 0.0, 0.0).unwrap();
        let overflow =
            MotorTrack::new(vec![key(0.0, identity()), key(1.0, huge)], Easing::Linear).unwrap();
        let sampled = overflow.sample(0.5);
        match sampled {
            Ok(pose) => {
                assert!(pose.multivector().is_finite());
            }
            Err(error) => {
                assert_eq!(error, AnimError::NumericOverflow);
            }
        }
    }

    #[test]
    fn sample_is_deterministic_and_does_not_mutate_track() {
        let track = MotorTrack::new(
            vec![
                key(0.0, identity()),
                key(1.5, rotation_z(FRAC_PI_2)),
                key(
                    3.0,
                    Motor::from_axis_angle([1.0, 0.0, 0.0], 1.25, [2.0, 3.0, 4.0]).unwrap(),
                ),
            ],
            Easing::Smoothstep,
        )
        .unwrap();
        let snapshot = track.clone();
        for time in [-2.0, 0.0, 0.3, 1.5, 2.2, 3.0, 9.0] {
            let first = track.sample(time).unwrap();
            let second = track.sample(time).unwrap();
            assert_eq!(first, second, "time {time}");
        }
        assert_eq!(track, snapshot);
        assert_eq!(track.keys(), snapshot.keys());
        assert_eq!(track.easing(), snapshot.easing());
    }

    #[test]
    fn error_display_and_source_contracts() {
        let cases = [
            (AnimError::EmptyTrack, "motor track has no keyframes", false),
            (
                AnimError::TooManyKeys {
                    count: 5000,
                    max: MAX_KEYFRAMES,
                },
                "motor track has 5000 keyframes; maximum is 65536",
                false,
            ),
            (
                AnimError::InvalidKeyTime { index: 3 },
                "keyframe 3 time must be finite and non-negative",
                false,
            ),
            (
                AnimError::NonIncreasingKeyTime { index: 2 },
                "keyframe 2 time must be strictly greater than the previous key time",
                false,
            ),
            (AnimError::InvalidTime, "sample time must be finite", false),
            (
                AnimError::InvalidEasing,
                "easing parameter must be finite and within 0..=1",
                false,
            ),
            (
                AnimError::NumericOverflow,
                "numeric overflow in motor animation",
                false,
            ),
            (
                AnimError::AllocationFailed,
                "failed to allocate motor keyframes",
                false,
            ),
        ];
        for (error, expected, has_source) in cases {
            assert_eq!(error.to_string(), expected);
            assert_eq!(error.source().is_some(), has_source);
            let dynamic: &dyn std::error::Error = &error;
            assert_eq!(dynamic.to_string(), expected);
        }
        let pose_error = AnimError::InvalidPose {
            index: 2,
            source: GaError::DegenerateMotor,
        };
        assert_eq!(
            pose_error.to_string(),
            "keyframe 2 pose is invalid: motor is degenerate"
        );
        assert_eq!(
            pose_error.source().map(ToString::to_string),
            Some("motor is degenerate".to_owned())
        );
    }

    #[test]
    fn sample_with_interp_nlerp_is_deterministic_and_valid() {
        let track = MotorTrack::new(
            vec![
                key(0.0, translation(0.0, 0.0, 0.0)),
                key(1.0, translation(2.0, 0.0, 0.0)),
            ],
            Easing::Linear,
        )
        .expect("track");
        let a = track
            .sample_with_interp(0.25, Easing::Linear, MotorInterpolation::Nlerp)
            .expect("nlerp a");
        let b = track
            .sample_with_interp(0.25, Easing::Linear, MotorInterpolation::Nlerp)
            .expect("nlerp b");
        let pa = a.apply_point([0.0, 0.0, 0.0]).expect("point a");
        let pb = b.apply_point([0.0, 0.0, 0.0]).expect("point b");
        assert_point_close(pa, [0.5, 0.0, 0.0], 1e-4);
        assert_point_close(pb, [0.5, 0.0, 0.0], 1e-4);
        assert_point_close(pa, pb, 0.0);
    }

    #[test]
    fn sample_rejects_nan_inf_time_and_invalid_interp_inputs() {
        let track = MotorTrack::new(vec![key(0.0, identity())], Easing::Linear).expect("track");
        assert_eq!(track.sample(f32::NAN), Err(AnimError::InvalidTime));
        assert_eq!(track.sample(f32::INFINITY), Err(AnimError::InvalidTime));
        assert_eq!(
            track.sample_with_interp(f32::NEG_INFINITY, Easing::Linear, MotorInterpolation::Slerp),
            Err(AnimError::InvalidTime)
        );
    }

    #[test]
    fn ga_animation_bench_smoke_deterministic() {
        let mut keys = Vec::new();
        for i in 0..64u32 {
            let t = i as f32 * 0.1;
            keys.push(key(t, translation(t, 0.0, 0.0)));
        }
        let track = MotorTrack::new(keys, Easing::EaseInOutQuad).expect("track");
        let mut acc = 0.0f32;
        for i in 0..256u32 {
            let t = i as f32 * 0.025;
            let p = track.sample(t).expect("sample");
            let pt = p.apply_point([0.0, 0.0, 0.0]).expect("point");
            acc += pt[0];
        }
        assert!(acc.is_finite());
        assert!(acc > 0.0);
    }

    #[test]
    fn interpolation_mode_name_roundtrip_and_invalid() {
        let cases = [
            (MotorInterpolation::Slerp, "slerp"),
            (MotorInterpolation::Nlerp, "nlerp"),
        ];
        for (mode, name) in cases {
            assert_eq!(mode.as_str(), name);
            assert_eq!(MotorInterpolation::parse(name), Ok(mode));
        }
        assert_eq!(MotorInterpolation::default(), MotorInterpolation::Slerp);
        for bad in ["", "Slerp", "linear", "nlerp "] {
            assert_eq!(
                MotorInterpolation::parse(bad),
                Err(AnimError::InvalidInterpolation)
            );
        }
    }

    #[test]
    fn loop_mode_name_roundtrip_and_invalid() {
        let cases = [
            (LoopMode::Clamp, "clamp"),
            (LoopMode::Repeat, "repeat"),
            (LoopMode::PingPong, "ping_pong"),
        ];
        for (mode, name) in cases {
            assert_eq!(mode.as_str(), name);
            assert_eq!(LoopMode::parse(name), Ok(mode));
        }
        assert_eq!(LoopMode::default(), LoopMode::Clamp);
        for bad in ["", "Clamp", "loop", "ping-pong"] {
            assert_eq!(LoopMode::parse(bad), Err(AnimError::InvalidLoopMode));
        }
    }

    #[test]
    fn sample_looped_repeat_wraps_time_deterministically() {
        let track = MotorTrack::new(
            vec![key(0.0, identity()), key(1.0, translation(10.0, 0.0, 0.0))],
            Easing::Linear,
        )
        .expect("track");
        let p = track
            .sample_looped(1.25, LoopMode::Repeat)
            .expect("repeat sample");
        assert_point_close(
            p.apply_point([0.0; 3]).expect("point"),
            [2.5, 0.0, 0.0],
            TOL,
        );
        let p_neg = track
            .sample_looped(-0.25, LoopMode::Repeat)
            .expect("repeat negative");
        assert_point_close(
            p_neg.apply_point([0.0; 3]).expect("point"),
            [7.5, 0.0, 0.0],
            TOL,
        );
        let at_start = track
            .sample_looped(2.0, LoopMode::Repeat)
            .expect("repeat boundary");
        assert_point_close(
            at_start.apply_point([0.0; 3]).expect("point"),
            [0.0, 0.0, 0.0],
            TOL,
        );
    }

    #[test]
    fn sample_looped_ping_pong_wraps_forward_and_backward() {
        let track = MotorTrack::new(
            vec![key(0.0, identity()), key(1.0, translation(10.0, 0.0, 0.0))],
            Easing::Linear,
        )
        .expect("track");
        let forward = track
            .sample_looped(0.25, LoopMode::PingPong)
            .expect("forward");
        assert_point_close(
            forward.apply_point([0.0; 3]).expect("point"),
            [2.5, 0.0, 0.0],
            TOL,
        );
        let backward = track
            .sample_looped(1.25, LoopMode::PingPong)
            .expect("backward");
        assert_point_close(
            backward.apply_point([0.0; 3]).expect("point"),
            [7.5, 0.0, 0.0],
            TOL,
        );
        let end = track.sample_looped(1.0, LoopMode::PingPong).expect("end");
        assert_point_close(
            end.apply_point([0.0; 3]).expect("point"),
            [10.0, 0.0, 0.0],
            TOL,
        );
        let wrapped_start = track
            .sample_looped(2.0, LoopMode::PingPong)
            .expect("wrapped start");
        assert_point_close(
            wrapped_start.apply_point([0.0; 3]).expect("point"),
            [0.0, 0.0, 0.0],
            TOL,
        );
    }

    #[test]
    fn sample_looped_single_key_and_invalid_time() {
        let pose = translation(1.0, 2.0, 3.0);
        let track = MotorTrack::new(vec![key(5.0, pose)], Easing::Linear).expect("track");
        for mode in [LoopMode::Clamp, LoopMode::Repeat, LoopMode::PingPong] {
            let sampled = track.sample_looped(999.0, mode).expect("finite sample");
            assert_eq!(sampled, track.keys()[0].pose);
            let sampled_neg = track.sample_looped(-999.0, mode).expect("negative sample");
            assert_eq!(sampled_neg, track.keys()[0].pose);
        }
        assert_eq!(
            track.sample_looped(f32::NAN, LoopMode::Repeat),
            Err(AnimError::InvalidTime)
        );
        assert_eq!(
            track.sample_looped(f32::INFINITY, LoopMode::PingPong),
            Err(AnimError::InvalidTime)
        );
    }

    #[test]
    fn keyframe_negative_zero_is_normalized() {
        let frame = MotorKeyframe::new(-0.0, identity()).expect("keyframe");
        assert_eq!(frame.time, 0.0);
        assert!(frame.time.is_sign_positive());
        let track = MotorTrack::new(
            vec![key(-0.0, identity()), key(1.0, identity())],
            Easing::Linear,
        )
        .expect("track");
        assert_eq!(track.keys()[0].time, 0.0);
        assert!(track.keys()[0].time.is_sign_positive());
    }

    #[test]
    fn track_len_and_error_variants_display() {
        let track = MotorTrack::new(
            vec![key(0.0, identity()), key(1.0, identity())],
            Easing::Linear,
        )
        .expect("track");
        assert_eq!(track.len(), 2);
        assert!(!track.is_empty());
        assert_eq!(
            AnimError::InvalidInterpolation.to_string(),
            "interpolation mode name is unknown"
        );
        assert_eq!(
            AnimError::InvalidLoopMode.to_string(),
            "loop mode name is unknown"
        );
        assert!(AnimError::InvalidInterpolation.source().is_none());
        assert!(AnimError::InvalidLoopMode.source().is_none());
    }
}
