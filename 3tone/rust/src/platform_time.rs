//! Platform-independent monotonic clock, frame timing, and high-resolution sleep.
//!
//! The safe engine core uses [`MonotonicClock`] and [`FixedStepAccumulator`] for all
//! timing decisions. Tests and deterministic simulations inject [`FakeClock`]; the
//! real [`PlatformClock`] wraps [`std::time::Instant`] so wall-clock jumps cannot
//! distort frame timing.
//!
//! [`sleep_precise`] and [`wait_until`] validate their inputs and delegate to the
//! platform adapter: on Windows `platform_win32` uses a high-resolution waitable
//! timer (`CreateWaitableTimerExW` with `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION`,
//! sub-millisecond to ~1 ms resolution when supported, standard ~15.6 ms timer
//! otherwise); on Linux `platform_x11` uses `std::thread::sleep` (typically tens of
//! microseconds of scheduling latency); other targets also use `std::thread::sleep`.
//! Sleeps never busy-wait and wake-up may be later than requested due to OS
//! scheduling.

use std::cell::Cell;
use std::fmt;
use std::time::{Duration, Instant};

/// Maximum duration accepted by [`sleep_precise`], [`sleep_precise_seconds`] and
/// [`wait_until`] (24 hours).
///
/// Larger values are rejected with [`PlatformTimeError::DurationTooLarge`] instead of
/// silently overflowing platform timer ranges.
pub const MAX_SLEEP_DURATION: Duration = Duration::from_secs(24 * 60 * 60);

/// Largest accepted frame delta or fixed step in seconds.
pub const MAX_FRAME_DELTA_SECONDS: f64 = 10.0;

/// Largest accepted `max_steps_per_frame` value.
pub const MAX_STEPS_PER_FRAME_LIMIT: u32 = 1_024;

/// Default fixed simulation step (60 Hz).
pub const DEFAULT_FIXED_STEP_SECONDS: f64 = 1.0 / 60.0;

/// Default clamp applied to a single frame delta (250 ms).
pub const DEFAULT_MAX_FRAME_DELTA_SECONDS: f64 = 0.25;

/// Default maximum fixed steps executed per frame.
pub const DEFAULT_MAX_STEPS_PER_FRAME: u32 = 8;

/// Default maximum unconsumed accumulator backlog in seconds.
pub const DEFAULT_MAX_ACCUMULATOR_SECONDS: f64 = 0.25;

/// Typed errors returned by platform timing, frame accumulator, and sleep APIs.
#[derive(Clone, Debug, PartialEq)]
pub enum PlatformTimeError {
    /// A floating-point duration or delta was NaN or infinite.
    NonFiniteDuration(f64),
    /// A floating-point duration or delta was negative.
    NegativeDuration(f64),
    /// A sleep duration exceeds [`MAX_SLEEP_DURATION`].
    DurationTooLarge {
        /// Duration requested by the caller.
        requested: Duration,
        /// Largest accepted duration ([`MAX_SLEEP_DURATION`]).
        maximum: Duration,
    },
    /// A frame delta was NaN, infinite, or negative.
    InvalidDelta(f64),
    /// A [`FrameTimingConfig`] field violated its documented range.
    InvalidTimingConfig(&'static str),
    /// A monotonic clock sample moved backwards.
    NonMonotonicClock,
    /// Monotonic time arithmetic overflowed.
    ClockOverflow,
    /// The platform sleep/timer backend failed.
    Backend(String),
}

impl fmt::Display for PlatformTimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteDuration(value) => write!(f, "duration is not finite: {value}"),
            Self::NegativeDuration(value) => write!(f, "duration is negative: {value}"),
            Self::DurationTooLarge { requested, maximum } => write!(
                f,
                "sleep duration {requested:?} exceeds maximum {maximum:?}"
            ),
            Self::InvalidDelta(value) => {
                write!(f, "frame delta must be finite and non-negative: {value}")
            }
            Self::InvalidTimingConfig(field) => {
                write!(f, "invalid frame timing config: {field}")
            }
            Self::NonMonotonicClock => f.write_str("monotonic clock moved backwards"),
            Self::ClockOverflow => f.write_str("monotonic clock arithmetic overflow"),
            Self::Backend(message) => write!(f, "platform timer backend error: {message}"),
        }
    }
}

impl std::error::Error for PlatformTimeError {}

/// Validates a [`Duration`] for [`sleep_precise`].
///
/// Zero is accepted (immediate no-op) as is any duration up to and including
/// [`MAX_SLEEP_DURATION`]; larger values return [`PlatformTimeError::DurationTooLarge`].
pub fn validate_sleep_duration(duration: Duration) -> Result<(), PlatformTimeError> {
    if duration > MAX_SLEEP_DURATION {
        Err(PlatformTimeError::DurationTooLarge {
            requested: duration,
            maximum: MAX_SLEEP_DURATION,
        })
    } else {
        Ok(())
    }
}

/// Validates a floating-point sleep duration in seconds and converts it to a
/// [`Duration`].
///
/// NaN and infinities return [`PlatformTimeError::NonFiniteDuration`]; negative values
/// (including negative infinity) return [`PlatformTimeError::NegativeDuration`];
/// values above [`MAX_SLEEP_DURATION`] return [`PlatformTimeError::DurationTooLarge`].
/// `-0.0` and `0.0` are accepted as zero (immediate no-op).
pub fn validate_sleep_seconds(seconds: f64) -> Result<Duration, PlatformTimeError> {
    if !seconds.is_finite() {
        return Err(PlatformTimeError::NonFiniteDuration(seconds));
    }
    if seconds < 0.0 {
        return Err(PlatformTimeError::NegativeDuration(seconds));
    }
    if seconds == 0.0 {
        return Ok(Duration::ZERO);
    }
    if seconds > MAX_SLEEP_DURATION.as_secs_f64() {
        let requested = Duration::try_from_secs_f64(seconds).unwrap_or(Duration::MAX);
        return Err(PlatformTimeError::DurationTooLarge {
            requested,
            maximum: MAX_SLEEP_DURATION,
        });
    }
    Ok(Duration::from_secs_f64(seconds))
}

/// Injectable monotonic time source used by the engine core.
///
/// Implementations return time elapsed since an arbitrary fixed epoch. The value must
/// never decrease between calls on the same instance; [`DeltaClock`] reports
/// [`PlatformTimeError::NonMonotonicClock`] otherwise. The trait is object-safe.
pub trait MonotonicClock {
    /// Time elapsed since this clock's fixed epoch.
    fn elapsed(&self) -> Duration;

    /// Time elapsed since this clock's fixed epoch, in seconds.
    fn elapsed_seconds(&self) -> f64 {
        self.elapsed().as_secs_f64()
    }
}

/// Real-time monotonic clock backed by [`std::time::Instant`].
///
/// `Instant` is monotonic (unaffected by wall-clock adjustments) but its epoch is
/// unspecified; only elapsed durations are meaningful. All methods are safe and
/// allocation-free after construction.
#[derive(Clone, Debug)]
pub struct PlatformClock {
    origin: Instant,
    last_sample: Option<Instant>,
}

impl PlatformClock {
    /// Creates a clock whose epoch is the current instant.
    #[must_use]
    pub fn new() -> Self {
        Self {
            origin: Instant::now(),
            last_sample: None,
        }
    }

    /// Returns the raw monotonic [`Instant`] for callers needing full precision.
    #[must_use]
    pub fn now(&self) -> Instant {
        Instant::now()
    }

    /// Time elapsed since this clock was created.
    #[must_use]
    pub fn elapsed(&self) -> Duration {
        self.origin.elapsed()
    }

    /// Duration since the previous `delta` call.
    ///
    /// The first call establishes the baseline and returns [`Duration::ZERO`]. If the
    /// sampled instant is older than the previous sample the call returns
    /// [`PlatformTimeError::NonMonotonicClock`] and leaves the baseline unchanged.
    pub fn delta(&mut self) -> Result<Duration, PlatformTimeError> {
        let current = Instant::now();
        let delta = match self.last_sample {
            None => Duration::ZERO,
            Some(previous) => current
                .checked_duration_since(previous)
                .ok_or(PlatformTimeError::NonMonotonicClock)?,
        };
        self.last_sample = Some(current);
        Ok(delta)
    }
}

impl Default for PlatformClock {
    fn default() -> Self {
        Self::new()
    }
}

impl MonotonicClock for PlatformClock {
    fn elapsed(&self) -> Duration {
        Self::elapsed(self)
    }
}

/// Deterministic controllable clock for tests and simulations.
///
/// The clock stores elapsed time in a [`Cell`] so it can be shared by reference;
/// advancing it never reads real time or spawns threads. All arithmetic is checked.
#[derive(Clone, Debug)]
pub struct FakeClock {
    elapsed: Cell<Duration>,
}

impl FakeClock {
    /// Creates a fake clock at zero elapsed time.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            elapsed: Cell::new(Duration::ZERO),
        }
    }

    /// Creates a fake clock at the given elapsed time.
    #[must_use]
    pub const fn with_elapsed(elapsed: Duration) -> Self {
        Self {
            elapsed: Cell::new(elapsed),
        }
    }

    /// Advances elapsed time by `delta`, returning the new elapsed value.
    ///
    /// Returns [`PlatformTimeError::ClockOverflow`] without mutation when the sum
    /// overflows `Duration`.
    pub fn advance(&self, delta: Duration) -> Result<Duration, PlatformTimeError> {
        let next = self
            .elapsed
            .get()
            .checked_add(delta)
            .ok_or(PlatformTimeError::ClockOverflow)?;
        self.elapsed.set(next);
        Ok(next)
    }

    /// Sets elapsed time to an absolute value.
    ///
    /// Primarily useful in tests to simulate a non-monotonic source; production callers
    /// should prefer [`FakeClock::advance`].
    pub fn set_elapsed(&self, elapsed: Duration) {
        self.elapsed.set(elapsed);
    }
}

impl Default for FakeClock {
    fn default() -> Self {
        Self::new()
    }
}

impl MonotonicClock for FakeClock {
    fn elapsed(&self) -> Duration {
        self.elapsed.get()
    }
}

/// Stateful delta tracker wrapping any [`MonotonicClock`].
///
/// The first [`DeltaClock::delta`] call establishes the baseline and returns zero.
/// Non-monotonic samples return [`PlatformTimeError::NonMonotonicClock`] without
/// advancing the baseline, so a later valid sample is measured from the last valid one.
#[derive(Clone, Debug)]
pub struct DeltaClock<C: MonotonicClock> {
    clock: C,
    last: Option<Duration>,
}

impl<C: MonotonicClock> DeltaClock<C> {
    /// Wraps `clock` with a fresh (empty) delta baseline.
    #[must_use]
    pub fn new(clock: C) -> Self {
        Self { clock, last: None }
    }

    /// Borrows the wrapped clock.
    #[must_use]
    pub fn clock(&self) -> &C {
        &self.clock
    }

    /// Mutably borrows the wrapped clock.
    pub fn clock_mut(&mut self) -> &mut C {
        &mut self.clock
    }

    /// Samples the clock and returns the delta since the previous valid sample.
    pub fn delta(&mut self) -> Result<Duration, PlatformTimeError> {
        let current = self.clock.elapsed();
        let delta = match self.last {
            None => Duration::ZERO,
            Some(previous) => current
                .checked_sub(previous)
                .ok_or(PlatformTimeError::NonMonotonicClock)?,
        };
        self.last = Some(current);
        Ok(delta)
    }

    /// Clears the baseline so the next [`DeltaClock::delta`] call returns zero.
    pub fn reset(&mut self) {
        self.last = None;
    }
}

/// Fixed-step frame pacing configuration.
///
/// Validity rules (enforced by [`validate_frame_timing_config`] and
/// [`FixedStepAccumulator::new`]):
/// - `fixed_step_seconds` is finite, `> 0` and `<= MAX_FRAME_DELTA_SECONDS`;
/// - `max_frame_delta_seconds` is finite, `> 0` and `<= MAX_FRAME_DELTA_SECONDS`;
/// - `fixed_step_seconds <= max_frame_delta_seconds`;
/// - `max_steps_per_frame` is in `1..=MAX_STEPS_PER_FRAME_LIMIT`;
/// - `max_accumulator_seconds` is finite and in `[fixed_step_seconds, max_frame_delta_seconds]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameTimingConfig {
    /// Fixed simulation step in seconds.
    pub fixed_step_seconds: f64,
    /// Upper clamp for a single raw frame delta in seconds.
    pub max_frame_delta_seconds: f64,
    /// Maximum fixed steps executed in one frame (spiral-of-death guard).
    pub max_steps_per_frame: u32,
    /// Upper clamp for the unconsumed accumulator backlog in seconds.
    pub max_accumulator_seconds: f64,
}

impl Default for FrameTimingConfig {
    fn default() -> Self {
        Self {
            fixed_step_seconds: DEFAULT_FIXED_STEP_SECONDS,
            max_frame_delta_seconds: DEFAULT_MAX_FRAME_DELTA_SECONDS,
            max_steps_per_frame: DEFAULT_MAX_STEPS_PER_FRAME,
            max_accumulator_seconds: DEFAULT_MAX_ACCUMULATOR_SECONDS,
        }
    }
}

/// Validates a [`FrameTimingConfig`] according to its documented ranges.
pub fn validate_frame_timing_config(config: &FrameTimingConfig) -> Result<(), PlatformTimeError> {
    let step = config.fixed_step_seconds;
    if !step.is_finite() || step <= 0.0 || step > MAX_FRAME_DELTA_SECONDS {
        return Err(PlatformTimeError::InvalidTimingConfig(
            "fixed_step_seconds must be finite, > 0 and <= 10.0",
        ));
    }
    let max_delta = config.max_frame_delta_seconds;
    if !max_delta.is_finite() || max_delta <= 0.0 || max_delta > MAX_FRAME_DELTA_SECONDS {
        return Err(PlatformTimeError::InvalidTimingConfig(
            "max_frame_delta_seconds must be finite, > 0 and <= 10.0",
        ));
    }
    if step > max_delta {
        return Err(PlatformTimeError::InvalidTimingConfig(
            "fixed_step_seconds must not exceed max_frame_delta_seconds",
        ));
    }
    if config.max_steps_per_frame == 0 || config.max_steps_per_frame > MAX_STEPS_PER_FRAME_LIMIT {
        return Err(PlatformTimeError::InvalidTimingConfig(
            "max_steps_per_frame must be in 1..=1024",
        ));
    }
    let max_accumulator = config.max_accumulator_seconds;
    if !max_accumulator.is_finite() || max_accumulator < step || max_accumulator > max_delta {
        return Err(PlatformTimeError::InvalidTimingConfig(
            "max_accumulator_seconds must be finite and in [fixed_step_seconds, max_frame_delta_seconds]",
        ));
    }
    Ok(())
}

/// Result of advancing a [`FixedStepAccumulator`] by one frame delta.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameTiming {
    /// Raw delta supplied by the caller (negative/NaN/Inf are rejected earlier).
    pub raw_delta_seconds: f64,
    /// Raw delta clamped to `[0, max_frame_delta_seconds]`.
    pub clamped_delta_seconds: f64,
    /// Fixed step size in seconds.
    pub fixed_step_seconds: f64,
    /// Number of fixed steps to execute for this frame.
    pub steps: u32,
    /// Unconsumed time remaining in the accumulator (seconds), never above
    /// `max_accumulator_seconds`.
    pub leftover_seconds: f64,
}

impl FrameTiming {
    /// Render interpolation fraction in `[0, 1]` (`leftover / fixed_step`, clamped).
    #[must_use]
    pub fn interpolation_alpha(&self) -> f64 {
        if self.fixed_step_seconds <= 0.0 {
            return 0.0;
        }
        (self.leftover_seconds / self.fixed_step_seconds).clamp(0.0, 1.0)
    }
}

/// Deterministic fixed-step accumulator with spiral-of-death protection.
///
/// Each call to [`FixedStepAccumulator::push_delta`] validates the raw delta
/// (finite and non-negative; rejected deltas leave state unchanged), clamps it to
/// `max_frame_delta_seconds`, adds it to the backlog (capped at
/// `max_accumulator_seconds`), emits at most `max_steps_per_frame` fixed steps and
/// retains the remainder for catch-up on later frames. State grows only up to
/// `max_accumulator_seconds`, so a stalled or very slow frame cannot cause an
/// unbounded update loop.
#[derive(Clone, Debug)]
pub struct FixedStepAccumulator {
    config: FrameTimingConfig,
    accumulator_seconds: f64,
}

impl FixedStepAccumulator {
    /// Creates an accumulator with a validated configuration and empty backlog.
    pub fn new(config: FrameTimingConfig) -> Result<Self, PlatformTimeError> {
        validate_frame_timing_config(&config)?;
        Ok(Self {
            config,
            accumulator_seconds: 0.0,
        })
    }

    /// Returns the active configuration.
    #[must_use]
    pub const fn config(&self) -> FrameTimingConfig {
        self.config
    }

    /// Returns the current unconsumed backlog in seconds.
    #[must_use]
    pub const fn accumulator_seconds(&self) -> f64 {
        self.accumulator_seconds
    }

    /// Discards any unconsumed backlog.
    pub fn reset(&mut self) {
        self.accumulator_seconds = 0.0;
    }

    /// Advances the accumulator by `raw_delta_seconds` and plans fixed steps.
    ///
    /// Returns [`PlatformTimeError::InvalidDelta`] for NaN, infinity, or negative
    /// deltas without mutating the accumulator. Large finite deltas are clamped to
    /// `max_frame_delta_seconds`, and step emission is bounded by
    /// `max_steps_per_frame` and `max_accumulator_seconds`.
    pub fn push_delta(&mut self, raw_delta_seconds: f64) -> Result<FrameTiming, PlatformTimeError> {
        if !raw_delta_seconds.is_finite() || raw_delta_seconds < 0.0 {
            return Err(PlatformTimeError::InvalidDelta(raw_delta_seconds));
        }
        let clamped = raw_delta_seconds.min(self.config.max_frame_delta_seconds);
        let mut accumulator =
            (self.accumulator_seconds + clamped).min(self.config.max_accumulator_seconds);
        let step = self.config.fixed_step_seconds;
        let mut steps = 0_u32;
        while steps < self.config.max_steps_per_frame && accumulator >= step {
            accumulator -= step;
            steps += 1;
        }
        // Backlog is already capped above and subtraction only decreases it, but clamp
        // again so floating-point drift can never exceed the configured limit.
        let leftover_seconds = accumulator.min(self.config.max_accumulator_seconds);
        self.accumulator_seconds = leftover_seconds;
        Ok(FrameTiming {
            raw_delta_seconds,
            clamped_delta_seconds: clamped,
            fixed_step_seconds: step,
            steps,
            leftover_seconds,
        })
    }
}

impl Default for FixedStepAccumulator {
    fn default() -> Self {
        Self {
            config: FrameTimingConfig::default(),
            accumulator_seconds: 0.0,
        }
    }
}

/// Sleeps for `duration` using the platform precise-sleep backend.
///
/// Zero is an immediate `Ok(())` no-op. Durations above [`MAX_SLEEP_DURATION`] return
/// [`PlatformTimeError::DurationTooLarge`]. The call blocks in the OS scheduler (no
/// busy-wait) and cannot hang forever: the Windows backend additionally bounds its
/// kernel wait with a finite timeout. Wake-up may be later than requested due to OS
/// scheduling and, on Windows versions without high-resolution waitable timers, a
/// coarse (~15.6 ms) scheduler tick.
pub fn sleep_precise(duration: Duration) -> Result<(), PlatformTimeError> {
    validate_sleep_duration(duration)?;
    if duration.is_zero() {
        return Ok(());
    }
    sleep_precise_backend(duration)
}

/// Validates a floating-point duration in seconds and sleeps for it.
///
/// See [`validate_sleep_seconds`] for validation and [`sleep_precise`] for backend
/// behaviour.
pub fn sleep_precise_seconds(seconds: f64) -> Result<(), PlatformTimeError> {
    let duration = validate_sleep_seconds(seconds)?;
    sleep_precise(duration)
}

/// Sleeps until `deadline` (a monotonic [`Instant`]) is reached.
///
/// A deadline at or before the current instant is an immediate `Ok(())` no-op.
/// Remaining time above [`MAX_SLEEP_DURATION`] returns
/// [`PlatformTimeError::DurationTooLarge`].
pub fn wait_until(deadline: Instant) -> Result<(), PlatformTimeError> {
    let now = Instant::now();
    if deadline <= now {
        return Ok(());
    }
    let remaining = deadline.saturating_duration_since(now);
    sleep_precise(remaining)
}

#[cfg(target_os = "windows")]
fn sleep_precise_backend(duration: Duration) -> Result<(), PlatformTimeError> {
    crate::platform_win32::sleep_precise(duration)
}

#[cfg(target_os = "linux")]
fn sleep_precise_backend(duration: Duration) -> Result<(), PlatformTimeError> {
    crate::platform_x11::sleep_precise(duration)
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
fn sleep_precise_backend(duration: Duration) -> Result<(), PlatformTimeError> {
    std::thread::sleep(duration);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(left: f64, right: f64) {
        assert!((left - right).abs() <= 1e-9, "expected {right}, got {left}");
    }

    #[test]
    fn platform_time_errors_display_and_implement_error() {
        let errors = [
            PlatformTimeError::NonFiniteDuration(f64::NAN),
            PlatformTimeError::NegativeDuration(-1.0),
            PlatformTimeError::DurationTooLarge {
                requested: MAX_SLEEP_DURATION + Duration::from_secs(1),
                maximum: MAX_SLEEP_DURATION,
            },
            PlatformTimeError::InvalidDelta(f64::INFINITY),
            PlatformTimeError::InvalidTimingConfig("step"),
            PlatformTimeError::NonMonotonicClock,
            PlatformTimeError::ClockOverflow,
            PlatformTimeError::Backend("oops".into()),
        ];
        let texts: Vec<String> = errors.iter().map(ToString::to_string).collect();
        assert!(texts[0].contains("not finite"));
        assert!(texts[1].contains("negative"));
        assert!(texts[2].contains("exceeds maximum"));
        assert!(texts[3].contains("frame delta"));
        assert!(texts[4].contains("invalid frame timing config"));
        assert!(texts[5].contains("backwards"));
        assert!(texts[6].contains("overflow"));
        assert!(texts[7].contains("oops"));
        for error in &errors {
            let _: &dyn std::error::Error = error;
            assert!(!error.to_string().is_empty());
        }
    }

    #[test]
    fn platform_clock_is_monotonic_and_tracks_delta() {
        let mut clock = PlatformClock::new();
        let before = clock.elapsed();
        let instant = clock.now();
        let after = clock.elapsed();
        assert!(after >= before);
        assert!(clock.now() >= instant);
        assert_eq!(clock.delta(), Ok(Duration::ZERO));
        let second = clock.delta().expect("monotonic instant delta");
        assert!(second < Duration::from_secs(60));
        assert_eq!(PlatformClock::default().delta(), Ok(Duration::ZERO));
        assert!(PlatformClock::default().elapsed_seconds() >= 0.0);
    }

    #[test]
    fn fake_clock_and_delta_clock_are_exact_and_reject_backwards() {
        let mut delta = DeltaClock::new(FakeClock::new());
        assert_eq!(delta.delta(), Ok(Duration::ZERO));
        assert_eq!(delta.clock().elapsed(), Duration::ZERO);

        assert_eq!(
            delta.clock_mut().advance(Duration::from_millis(100)),
            Ok(Duration::from_millis(100))
        );
        assert_eq!(delta.delta(), Ok(Duration::from_millis(100)));
        assert_eq!(delta.clock().elapsed_seconds(), 0.1);

        delta
            .clock_mut()
            .advance(Duration::from_millis(16))
            .expect("advance");
        assert_eq!(delta.delta(), Ok(Duration::from_millis(16)));

        // Moving backwards is rejected and does not advance the baseline.
        delta.clock().set_elapsed(Duration::from_millis(50));
        assert_eq!(delta.delta(), Err(PlatformTimeError::NonMonotonicClock));
        delta
            .clock_mut()
            .advance(Duration::from_millis(150))
            .expect("advance");
        // Last valid sample was 116 ms; current is 200 ms.
        assert_eq!(delta.delta(), Ok(Duration::from_millis(84)));

        delta.reset();
        assert_eq!(delta.delta(), Ok(Duration::ZERO));
    }

    #[test]
    fn fake_clock_advance_reports_overflow_without_mutation() {
        let almost_max = Duration::MAX
            .checked_sub(Duration::from_nanos(1))
            .expect("one nanosecond below Duration::MAX");
        let clock = FakeClock::with_elapsed(almost_max);
        assert_eq!(
            clock.advance(Duration::from_nanos(2)),
            Err(PlatformTimeError::ClockOverflow)
        );
        assert_eq!(clock.elapsed(), almost_max);
        assert_eq!(clock.advance(Duration::from_nanos(1)), Ok(Duration::MAX));
        assert_eq!(FakeClock::default().elapsed(), Duration::ZERO);
    }

    #[test]
    fn monotonic_clock_trait_is_object_safe() {
        let fake = FakeClock::with_elapsed(Duration::from_millis(250));
        let clock: &dyn MonotonicClock = &fake;
        assert_eq!(clock.elapsed(), Duration::from_millis(250));
        assert_eq!(clock.elapsed_seconds(), 0.25);
    }

    fn binary_config() -> FrameTimingConfig {
        FrameTimingConfig {
            fixed_step_seconds: 0.125,
            max_frame_delta_seconds: 1.0,
            max_steps_per_frame: 4,
            max_accumulator_seconds: 1.0,
        }
    }

    #[test]
    fn fixed_step_accumulator_emits_exact_steps() {
        let mut accumulator = FixedStepAccumulator::new(binary_config()).expect("valid config");
        let frame = accumulator.push_delta(0.375).expect("valid delta");
        assert_eq!(frame.steps, 3);
        assert_eq!(frame.raw_delta_seconds, 0.375);
        assert_eq!(frame.clamped_delta_seconds, 0.375);
        assert_eq!(frame.fixed_step_seconds, 0.125);
        assert_eq!(frame.leftover_seconds, 0.0);
        assert_eq!(frame.interpolation_alpha(), 0.0);
        assert_eq!(accumulator.accumulator_seconds(), 0.0);

        // Half a step produces no update but is retained for interpolation.
        let frame = accumulator.push_delta(0.0625).expect("valid delta");
        assert_eq!(frame.steps, 0);
        assert_eq!(frame.leftover_seconds, 0.0625);
        assert_eq!(frame.interpolation_alpha(), 0.5);

        // Next half step completes one step exactly.
        let frame = accumulator.push_delta(0.0625).expect("valid delta");
        assert_eq!(frame.steps, 1);
        assert_eq!(frame.leftover_seconds, 0.0);

        // Zero delta never steps.
        let frame = accumulator.push_delta(0.0).expect("valid delta");
        assert_eq!(frame.steps, 0);
        assert_eq!(frame.leftover_seconds, 0.0);
    }

    #[test]
    fn fixed_step_accumulator_default_config_runs_sixty_steps_per_second() {
        let mut accumulator = FixedStepAccumulator::default();
        let step = accumulator.config().fixed_step_seconds;
        let mut steps = 0_u32;
        for _ in 0..60 {
            let frame = accumulator.push_delta(step).expect("valid delta");
            assert!(frame.steps <= 1);
            steps += frame.steps;
        }
        assert_eq!(steps, 60);
        assert!(accumulator.accumulator_seconds() < step);
    }

    #[test]
    fn fixed_step_accumulator_rejects_invalid_deltas_without_mutation() {
        let mut accumulator = FixedStepAccumulator::new(binary_config()).expect("valid config");
        accumulator.push_delta(0.0625).expect("valid delta");
        let before = accumulator.accumulator_seconds();

        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.001] {
            let result = accumulator.push_delta(invalid);
            assert!(
                matches!(result, Err(PlatformTimeError::InvalidDelta(value)) if value.to_bits() == invalid.to_bits()),
                "invalid delta {invalid} must be rejected"
            );
            assert_eq!(accumulator.accumulator_seconds(), before);
        }

        // State is intact: one more half-step completes the pending step.
        let frame = accumulator.push_delta(0.0625).expect("valid delta");
        assert_eq!(frame.steps, 1);
        assert_eq!(frame.leftover_seconds, 0.0);
    }

    #[test]
    fn fixed_step_accumulator_clamps_huge_deltas_and_bounds_work() {
        let config = binary_config();
        let mut accumulator = FixedStepAccumulator::new(config).expect("valid config");
        let frame = accumulator.push_delta(1.0e9).expect("finite huge delta");
        assert_eq!(frame.clamped_delta_seconds, config.max_frame_delta_seconds);
        assert_eq!(frame.steps, config.max_steps_per_frame);
        assert!(frame.leftover_seconds <= config.max_accumulator_seconds);
        assert!(frame.leftover_seconds >= 0.0);
        assert!(frame.interpolation_alpha() <= 1.0);
    }

    #[test]
    fn fixed_step_accumulator_prevents_spiral_of_death() {
        let config = FrameTimingConfig {
            fixed_step_seconds: 0.125,
            max_frame_delta_seconds: 1.0,
            max_steps_per_frame: 3,
            max_accumulator_seconds: 1.0,
        };
        let mut accumulator = FixedStepAccumulator::new(config).expect("valid config");
        for _ in 0..1_000 {
            let frame = accumulator.push_delta(1.0);
            let frame = frame.expect("valid delta");
            assert_eq!(frame.steps, 3);
            assert!(frame.leftover_seconds <= config.max_accumulator_seconds);
            assert!(accumulator.accumulator_seconds() <= config.max_accumulator_seconds);
            assert!((0.0..=1.0).contains(&frame.interpolation_alpha()));
        }
        // 1.0 - 3 * 0.125 = 0.625 is the steady-state backlog.
        approx(accumulator.accumulator_seconds(), 0.625);
    }

    #[test]
    fn fixed_step_accumulator_drains_catch_up_backlog_deterministically() {
        let config = FrameTimingConfig {
            fixed_step_seconds: 0.125,
            max_frame_delta_seconds: 1.0,
            max_steps_per_frame: 4,
            max_accumulator_seconds: 1.0,
        };
        let mut accumulator = FixedStepAccumulator::new(config).expect("valid config");
        let first = accumulator.push_delta(1.0).expect("valid delta");
        assert_eq!(first.steps, 4);
        approx(first.leftover_seconds, 0.5);
        let second = accumulator.push_delta(0.0).expect("valid delta");
        assert_eq!(second.steps, 4);
        approx(second.leftover_seconds, 0.0);
        let third = accumulator.push_delta(0.0).expect("valid delta");
        assert_eq!(third.steps, 0);
        assert_eq!(third.leftover_seconds, 0.0);
        accumulator.reset();
        assert_eq!(accumulator.accumulator_seconds(), 0.0);
    }

    #[test]
    fn frame_timing_config_validation_rejects_invalid_values() {
        let _ = FixedStepAccumulator::new(FrameTimingConfig::default()).expect("default valid");
        let valid = binary_config();
        assert_eq!(validate_frame_timing_config(&valid), Ok(()));

        let invalid_steps = [
            FrameTimingConfig {
                fixed_step_seconds: 0.0,
                ..valid
            },
            FrameTimingConfig {
                fixed_step_seconds: -0.1,
                ..valid
            },
            FrameTimingConfig {
                fixed_step_seconds: f64::NAN,
                ..valid
            },
            FrameTimingConfig {
                fixed_step_seconds: f64::INFINITY,
                ..valid
            },
            FrameTimingConfig {
                fixed_step_seconds: MAX_FRAME_DELTA_SECONDS + 0.1,
                ..valid
            },
            FrameTimingConfig {
                fixed_step_seconds: 1.5,
                max_accumulator_seconds: 2.0,
                ..valid
            },
        ];
        for config in invalid_steps {
            assert!(matches!(
                FixedStepAccumulator::new(config),
                Err(PlatformTimeError::InvalidTimingConfig(_))
            ));
        }

        let invalid_max_delta = [
            FrameTimingConfig {
                max_frame_delta_seconds: 0.0,
                ..valid
            },
            FrameTimingConfig {
                max_frame_delta_seconds: -1.0,
                ..valid
            },
            FrameTimingConfig {
                max_frame_delta_seconds: f64::NAN,
                ..valid
            },
            FrameTimingConfig {
                max_frame_delta_seconds: f64::INFINITY,
                ..valid
            },
            FrameTimingConfig {
                max_frame_delta_seconds: MAX_FRAME_DELTA_SECONDS + 0.5,
                ..valid
            },
        ];
        for config in invalid_max_delta {
            assert!(matches!(
                FixedStepAccumulator::new(config),
                Err(PlatformTimeError::InvalidTimingConfig(_))
            ));
        }
    }

    #[test]
    fn frame_timing_config_validation_rejects_invalid_steps_and_accumulator() {
        let valid = binary_config();
        let invalid_configs = [
            FrameTimingConfig {
                max_steps_per_frame: 0,
                ..valid
            },
            FrameTimingConfig {
                max_steps_per_frame: MAX_STEPS_PER_FRAME_LIMIT + 1,
                ..valid
            },
            FrameTimingConfig {
                max_accumulator_seconds: 0.0625,
                ..valid
            },
            FrameTimingConfig {
                max_accumulator_seconds: f64::NAN,
                ..valid
            },
            FrameTimingConfig {
                max_accumulator_seconds: 2.0,
                ..valid
            },
        ];
        for config in invalid_configs {
            assert!(matches!(
                FixedStepAccumulator::new(config),
                Err(PlatformTimeError::InvalidTimingConfig(_))
            ));
        }

        // Boundary values are accepted.
        let boundary = FrameTimingConfig {
            fixed_step_seconds: MAX_FRAME_DELTA_SECONDS,
            max_frame_delta_seconds: MAX_FRAME_DELTA_SECONDS,
            max_steps_per_frame: MAX_STEPS_PER_FRAME_LIMIT,
            max_accumulator_seconds: MAX_FRAME_DELTA_SECONDS,
        };
        assert_eq!(validate_frame_timing_config(&boundary), Ok(()));
    }

    #[test]
    fn sleep_validation_handles_zero_valid_and_invalid_durations() {
        assert_eq!(validate_sleep_duration(Duration::ZERO), Ok(()));
        assert_eq!(validate_sleep_duration(Duration::from_millis(1)), Ok(()));
        assert_eq!(validate_sleep_duration(MAX_SLEEP_DURATION), Ok(()));
        assert!(matches!(
            validate_sleep_duration(MAX_SLEEP_DURATION + Duration::from_nanos(1)),
            Err(PlatformTimeError::DurationTooLarge { .. })
        ));
        assert!(matches!(
            validate_sleep_duration(Duration::MAX),
            Err(PlatformTimeError::DurationTooLarge { .. })
        ));

        assert_eq!(validate_sleep_seconds(0.0), Ok(Duration::ZERO));
        assert_eq!(validate_sleep_seconds(-0.0), Ok(Duration::ZERO));
        assert_eq!(
            validate_sleep_seconds(1.5),
            Ok(Duration::from_millis(1_500))
        );
        assert_eq!(
            validate_sleep_seconds(MAX_SLEEP_DURATION.as_secs_f64()),
            Ok(MAX_SLEEP_DURATION)
        );
        for non_finite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                validate_sleep_seconds(non_finite),
                Err(PlatformTimeError::NonFiniteDuration(_))
            ));
        }
        assert!(matches!(
            validate_sleep_seconds(-0.1),
            Err(PlatformTimeError::NegativeDuration(_))
        ));
        assert!(matches!(
            validate_sleep_seconds(86_400.5),
            Err(PlatformTimeError::DurationTooLarge { .. })
        ));
        assert!(matches!(
            validate_sleep_seconds(1.0e300),
            Err(PlatformTimeError::DurationTooLarge { requested, .. }) if requested == Duration::MAX
        ));
        assert!(matches!(
            validate_sleep_seconds(f64::MAX),
            Err(PlatformTimeError::DurationTooLarge { .. })
        ));
    }

    #[test]
    fn zero_sleep_and_past_deadline_are_immediate_noops() {
        assert_eq!(sleep_precise(Duration::ZERO), Ok(()));
        assert_eq!(sleep_precise_seconds(0.0), Ok(()));
        let now = Instant::now();
        let past = now.checked_sub(Duration::from_secs(1)).unwrap_or(now);
        assert_eq!(wait_until(past), Ok(()));
        assert_eq!(wait_until(Instant::now()), Ok(()));
    }

    #[test]
    fn sleep_rejects_oversized_and_invalid_inputs_without_waiting() {
        assert!(matches!(
            sleep_precise(MAX_SLEEP_DURATION + Duration::from_nanos(1)),
            Err(PlatformTimeError::DurationTooLarge { .. })
        ));
        assert!(matches!(
            sleep_precise_seconds(f64::NAN),
            Err(PlatformTimeError::NonFiniteDuration(_))
        ));
        assert!(matches!(
            sleep_precise_seconds(f64::INFINITY),
            Err(PlatformTimeError::NonFiniteDuration(_))
        ));
        assert!(matches!(
            sleep_precise_seconds(-5.0),
            Err(PlatformTimeError::NegativeDuration(_))
        ));
        assert!(matches!(
            sleep_precise_seconds(100_000.0),
            Err(PlatformTimeError::DurationTooLarge { .. })
        ));
        let now = Instant::now();
        if let Some(far) = now.checked_add(MAX_SLEEP_DURATION + Duration::from_secs(3600)) {
            assert!(matches!(
                wait_until(far),
                Err(PlatformTimeError::DurationTooLarge { .. })
            ));
        }
    }

    #[test]
    fn sleep_precise_smoke_waits_for_short_interval() {
        let start = Instant::now();
        assert_eq!(sleep_precise(Duration::from_millis(2)), Ok(()));
        let elapsed = start.elapsed();
        // Generous bounds: never early by more than 1 ms and never pathologically long.
        assert!(elapsed >= Duration::from_millis(1));
        assert!(elapsed < Duration::from_secs(5));
    }

    #[test]
    fn wait_until_future_deadline_returns_after_sleeping() {
        let start = Instant::now();
        let deadline = start + Duration::from_millis(2);
        assert_eq!(wait_until(deadline), Ok(()));
        let elapsed = start.elapsed();
        assert!(elapsed >= Duration::from_millis(1));
        assert!(elapsed < Duration::from_secs(5));
    }

    #[test]
    fn sleep_precise_seconds_sleeps_for_short_fractional_interval() {
        let start = Instant::now();
        assert_eq!(sleep_precise_seconds(0.002), Ok(()));
        let elapsed = start.elapsed();
        assert!(elapsed >= Duration::from_millis(1));
        assert!(elapsed < Duration::from_secs(5));
    }
}
