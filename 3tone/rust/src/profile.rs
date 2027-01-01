//! Allocation-free frame and audio-callback profiling for the portable engine.
//!
//! Frame samples live in a fixed ring buffer owned by the caller. Recording a frame
//! performs no heap allocation, so the profiler can stay enabled for bounded diagnostics
//! without perturbing the loop's memory behaviour. Audio workers publish lock-free
//! atomic counters through [`AudioStatsCell`].

use std::error::Error;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

/// Number of recent frames retained by [`FrameProfiler`].
pub const FRAME_HISTORY_CAPACITY: usize = 240;

/// Maximum accepted frame/phase duration in seconds for sanitization and validation.
///
/// Values above this limit are clamped by [`FrameProfiler::record`] and rejected by
/// [`FrameProfiler::try_record`]. The limit is generous enough for pathological pauses
/// while preventing overflow-prone accumulation.
pub const MAX_FRAME_SECONDS: f32 = 60.0;

/// Errors returned by strict profiler validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProfileError {
    /// A duration value was not finite (`NaN` or infinity).
    NonFinite { field: &'static str },
    /// A duration value was negative.
    Negative { field: &'static str },
    /// A duration value exceeded [`MAX_FRAME_SECONDS`].
    TooLarge {
        field: &'static str,
        max_seconds: u16,
    },
    /// A counter increment would overflow the supported `u64` range.
    CounterOverflow { field: &'static str },
}

impl fmt::Display for ProfileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite { field } => {
                write!(f, "profile field `{field}` must be finite")
            }
            Self::Negative { field } => {
                write!(f, "profile field `{field}` must not be negative")
            }
            Self::TooLarge { field, max_seconds } => {
                write!(
                    f,
                    "profile field `{field}` exceeds maximum of {max_seconds} seconds"
                )
            }
            Self::CounterOverflow { field } => {
                write!(f, "profile counter `{field}` overflowed")
            }
        }
    }
}

impl Error for ProfileError {}

fn sanitize_seconds(value: f32) -> f32 {
    if !value.is_finite() || value < 0.0 {
        0.0
    } else if value > MAX_FRAME_SECONDS {
        MAX_FRAME_SECONDS
    } else {
        value
    }
}

fn validate_seconds(value: f32, field: &'static str) -> Result<(), ProfileError> {
    if !value.is_finite() {
        return Err(ProfileError::NonFinite { field });
    }
    if value < 0.0 {
        return Err(ProfileError::Negative { field });
    }
    if value > MAX_FRAME_SECONDS {
        return Err(ProfileError::TooLarge {
            field,
            max_seconds: MAX_FRAME_SECONDS as u16,
        });
    }
    Ok(())
}

/// Timing for one completed game-loop iteration, in seconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameSample {
    /// Monotonic frame sequence number.
    pub frame: u64,
    /// Frame delta time in seconds.
    pub delta_seconds: f32,
    /// Time spent polling input in seconds.
    pub input_seconds: f32,
    /// Time spent updating the application in seconds.
    pub update_seconds: f32,
    /// Time spent recording render commands in seconds.
    pub render_seconds: f32,
    /// Time spent presenting the frame in seconds.
    pub present_seconds: f32,
    /// Total frame time in seconds.
    pub total_seconds: f32,
}

impl FrameSample {
    #[must_use]
    /// Return total frame time in milliseconds.
    pub fn total_milliseconds(&self) -> f32 {
        sanitize_seconds(self.total_seconds) * 1_000.0
    }

    #[must_use]
    /// Return a copy with all duration fields sanitized to finite non-negative values.
    pub fn sanitized(self) -> Self {
        Self {
            frame: self.frame,
            delta_seconds: sanitize_seconds(self.delta_seconds),
            input_seconds: sanitize_seconds(self.input_seconds),
            update_seconds: sanitize_seconds(self.update_seconds),
            render_seconds: sanitize_seconds(self.render_seconds),
            present_seconds: sanitize_seconds(self.present_seconds),
            total_seconds: sanitize_seconds(self.total_seconds),
        }
    }

    /// Validate that all duration fields are finite, non-negative, and within limits.
    pub fn validate(&self) -> Result<(), ProfileError> {
        validate_seconds(self.delta_seconds, "delta_seconds")?;
        validate_seconds(self.input_seconds, "input_seconds")?;
        validate_seconds(self.update_seconds, "update_seconds")?;
        validate_seconds(self.render_seconds, "render_seconds")?;
        validate_seconds(self.present_seconds, "present_seconds")?;
        validate_seconds(self.total_seconds, "total_seconds")?;
        Ok(())
    }
}

/// Aggregate timing for one phase over the retained history.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PhaseStats {
    /// Average phase time in seconds.
    pub average_seconds: f32,
    /// Maximum phase time in seconds.
    pub max_seconds: f32,
    /// Minimum phase time in seconds.
    pub min_seconds: f32,
}

impl PhaseStats {
    #[must_use]
    /// Return average phase time in milliseconds.
    pub fn average_milliseconds(&self) -> f32 {
        sanitize_seconds(self.average_seconds) * 1_000.0
    }

    #[must_use]
    /// Return maximum phase time in milliseconds.
    pub fn max_milliseconds(&self) -> f32 {
        sanitize_seconds(self.max_seconds) * 1_000.0
    }

    #[must_use]
    /// Return minimum phase time in milliseconds.
    pub fn min_milliseconds(&self) -> f32 {
        sanitize_seconds(self.min_seconds) * 1_000.0
    }
}

/// Summary over every sample currently retained by the profiler.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ProfileSummary {
    /// Number of retained frame samples.
    pub samples: usize,
    /// Aggregate total-frame timing.
    pub total: PhaseStats,
    /// Aggregate input-phase timing.
    pub input: PhaseStats,
    /// Aggregate update-phase timing.
    pub update: PhaseStats,
    /// Aggregate render-phase timing.
    pub render: PhaseStats,
    /// Aggregate present-phase timing.
    pub present: PhaseStats,
}

impl ProfileSummary {
    #[must_use]
    /// Whether the summary contains no samples.
    pub fn is_empty(&self) -> bool {
        self.samples == 0
    }
}

#[derive(Default)]
struct PhaseAccumulator {
    count: u32,
    sum_seconds: f32,
    max_seconds: f32,
    min_seconds: f32,
}

impl PhaseAccumulator {
    fn push(&mut self, seconds: f32) {
        let seconds = sanitize_seconds(seconds);
        if self.count == 0 || seconds > self.max_seconds {
            self.max_seconds = seconds;
        }
        if self.count == 0 || seconds < self.min_seconds {
            self.min_seconds = seconds;
        }
        // Keep accumulation finite even if an unexpected value slips through.
        self.sum_seconds = (self.sum_seconds + seconds).min(f32::MAX);
        if !self.sum_seconds.is_finite() {
            self.sum_seconds = f32::MAX;
        }
        self.count = self.count.saturating_add(1);
    }

    fn finish(&self) -> PhaseStats {
        if self.count == 0 {
            return PhaseStats::default();
        }
        let average_seconds = self.sum_seconds / self.count as f32;
        PhaseStats {
            average_seconds: sanitize_seconds(average_seconds),
            max_seconds: sanitize_seconds(self.max_seconds),
            min_seconds: sanitize_seconds(self.min_seconds),
        }
    }
}

/// Fixed-capacity ring of recent loop timings.
pub struct FrameProfiler {
    samples: [FrameSample; FRAME_HISTORY_CAPACITY],
    next: usize,
    len: usize,
    next_frame: u64,
}

impl Default for FrameProfiler {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameProfiler {
    #[must_use]
    /// Create an empty profiler with frame numbering starting at one.
    pub fn new() -> Self {
        Self {
            samples: [FrameSample::default(); FRAME_HISTORY_CAPACITY],
            next: 0,
            len: 0,
            next_frame: 1,
        }
    }

    #[must_use]
    /// Return the fixed sample capacity.
    pub const fn capacity(&self) -> usize {
        FRAME_HISTORY_CAPACITY
    }

    /// Discard retained history and restart frame numbering at one.
    pub fn clear(&mut self) {
        self.next = 0;
        self.len = 0;
        self.next_frame = 1;
    }

    /// Record one completed frame. Phases may be zero when timing is not requested.
    ///
    /// Invalid values (`NaN`, infinity, negative, or above [`MAX_FRAME_SECONDS`]) are
    /// sanitized to safe finite values so the profiler never stores unusable samples.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        delta_seconds: f32,
        input_seconds: f32,
        update_seconds: f32,
        render_seconds: f32,
        present_seconds: f32,
        total_seconds: f32,
    ) {
        let sample = FrameSample {
            frame: self.next_frame,
            delta_seconds: sanitize_seconds(delta_seconds),
            input_seconds: sanitize_seconds(input_seconds),
            update_seconds: sanitize_seconds(update_seconds),
            render_seconds: sanitize_seconds(render_seconds),
            present_seconds: sanitize_seconds(present_seconds),
            total_seconds: sanitize_seconds(total_seconds),
        };
        self.push_sample(sample);
    }

    /// Strictly validate and record one completed frame.
    ///
    /// Unlike [`Self::record`], this returns a typed error and leaves profiler state
    /// unchanged when any duration is invalid.
    #[allow(clippy::too_many_arguments)]
    pub fn try_record(
        &mut self,
        delta_seconds: f32,
        input_seconds: f32,
        update_seconds: f32,
        render_seconds: f32,
        present_seconds: f32,
        total_seconds: f32,
    ) -> Result<(), ProfileError> {
        validate_seconds(delta_seconds, "delta_seconds")?;
        validate_seconds(input_seconds, "input_seconds")?;
        validate_seconds(update_seconds, "update_seconds")?;
        validate_seconds(render_seconds, "render_seconds")?;
        validate_seconds(present_seconds, "present_seconds")?;
        validate_seconds(total_seconds, "total_seconds")?;
        let sample = FrameSample {
            frame: self.next_frame,
            delta_seconds,
            input_seconds,
            update_seconds,
            render_seconds,
            present_seconds,
            total_seconds,
        };
        self.push_sample(sample);
        Ok(())
    }

    fn push_sample(&mut self, sample: FrameSample) {
        debug_assert!(self.next < FRAME_HISTORY_CAPACITY);
        self.next_frame = self.next_frame.wrapping_add(1);
        self.samples[self.next] = sample;
        self.next = (self.next + 1) % FRAME_HISTORY_CAPACITY;
        if self.len < FRAME_HISTORY_CAPACITY {
            self.len += 1;
        }
    }

    #[must_use]
    /// Number of retained frame samples.
    pub fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    /// Whether no frame samples are retained.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[must_use]
    /// Return the most recently recorded frame sample, if any.
    pub fn latest(&self) -> Option<FrameSample> {
        if self.len == 0 {
            None
        } else {
            let index = if self.next == 0 {
                FRAME_HISTORY_CAPACITY - 1
            } else {
                self.next - 1
            };
            Some(self.samples[index])
        }
    }

    /// Iterate retained samples from oldest to newest.
    pub fn iter(&self) -> impl Iterator<Item = &FrameSample> {
        let (first, second): (&[FrameSample], &[FrameSample]) = if self.len < FRAME_HISTORY_CAPACITY
        {
            (&self.samples[..self.len], &[])
        } else {
            (&self.samples[self.next..], &self.samples[..self.next])
        };
        first.iter().chain(second.iter())
    }

    #[must_use]
    /// Compute aggregate statistics over retained samples.
    pub fn summary(&self) -> ProfileSummary {
        let mut total = PhaseAccumulator::default();
        let mut input = PhaseAccumulator::default();
        let mut update = PhaseAccumulator::default();
        let mut render = PhaseAccumulator::default();
        let mut present = PhaseAccumulator::default();
        for sample in self.iter() {
            total.push(sample.total_seconds);
            input.push(sample.input_seconds);
            update.push(sample.update_seconds);
            render.push(sample.render_seconds);
            present.push(sample.present_seconds);
        }
        ProfileSummary {
            samples: self.len,
            total: total.finish(),
            input: input.finish(),
            update: update.finish(),
            render: render.finish(),
            present: present.finish(),
        }
    }
}

/// Snapshot of the audio worker's callback counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AudioStats {
    /// Total audio callbacks recorded.
    pub callbacks: u64,
    /// Total rendered audio frames.
    pub rendered_frames: u64,
    /// Total nanoseconds spent inside callbacks.
    pub total_callback_nanos: u64,
    /// Maximum nanoseconds spent in one callback.
    pub max_callback_nanos: u64,
}

impl AudioStats {
    #[must_use]
    /// Return maximum callback time in milliseconds.
    pub fn max_callback_milliseconds(&self) -> f64 {
        self.max_callback_nanos as f64 / 1_000_000.0
    }

    /// Average time spent per callback in microseconds, or zero before any callback.
    #[must_use]
    pub fn average_callback_microseconds(&self) -> f64 {
        if self.callbacks == 0 {
            0.0
        } else {
            (self.total_callback_nanos as f64 / self.callbacks as f64) / 1_000.0
        }
    }
}

#[derive(Default)]
struct SharedAudioStats {
    callbacks: AtomicU64,
    rendered_frames: AtomicU64,
    total_callback_nanos: AtomicU64,
    max_callback_nanos: AtomicU64,
}

/// Lock-free counters updated from a real-time audio worker thread.
#[derive(Default)]
pub struct AudioStatsCell {
    shared: SharedAudioStats,
}

impl AudioStatsCell {
    #[must_use]
    /// Create a zeroed stats cell.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one completed processor invocation. Performs no allocation or locking.
    ///
    /// Counters saturate at `u64::MAX` to avoid wrap-around in long-running sessions.
    pub fn record_callback(&self, frames: u64, nanos: u64) {
        saturating_fetch_add(&self.shared.callbacks, 1);
        saturating_fetch_add(&self.shared.rendered_frames, frames);
        saturating_fetch_add(&self.shared.total_callback_nanos, nanos);
        fetch_max_u64(&self.shared.max_callback_nanos, nanos);
    }

    #[must_use]
    /// Take a consistent-enough lock-free snapshot of callback counters.
    pub fn snapshot(&self) -> AudioStats {
        AudioStats {
            callbacks: self.shared.callbacks.load(Ordering::Relaxed),
            rendered_frames: self.shared.rendered_frames.load(Ordering::Relaxed),
            total_callback_nanos: self.shared.total_callback_nanos.load(Ordering::Relaxed),
            max_callback_nanos: self.shared.max_callback_nanos.load(Ordering::Relaxed),
        }
    }
}

fn saturating_fetch_add(cell: &AtomicU64, value: u64) {
    let mut current = cell.load(Ordering::Relaxed);
    loop {
        let next = current.saturating_add(value);
        match cell.compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return,
            Err(observed) => current = observed,
        }
    }
}

fn fetch_max_u64(cell: &AtomicU64, value: u64) {
    let mut current = cell.load(Ordering::Relaxed);
    while value > current {
        match cell.compare_exchange_weak(current, value, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return,
            Err(observed) => current = observed,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn ring_buffer_keeps_newest_samples_in_order() {
        let mut profiler = FrameProfiler::new();
        assert!(profiler.is_empty());
        assert_eq!(profiler.latest(), None);
        assert_eq!(profiler.summary(), ProfileSummary::default());
        for frame in 1..=(FRAME_HISTORY_CAPACITY as u64 + 5) {
            profiler.record(0.016, 0.001, 0.002, 0.003, 0.004, 0.010);
            assert_eq!(
                profiler.len(),
                frame.min(FRAME_HISTORY_CAPACITY as u64) as usize
            );
            assert_eq!(profiler.latest().map(|sample| sample.frame), Some(frame));
        }
        let frames: Vec<u64> = profiler.iter().map(|sample| sample.frame).collect();
        assert_eq!(frames.len(), FRAME_HISTORY_CAPACITY);
        assert_eq!(frames[0], 6);
        assert_eq!(
            frames[FRAME_HISTORY_CAPACITY - 1],
            FRAME_HISTORY_CAPACITY as u64 + 5
        );
    }

    #[test]
    fn summary_reports_phase_averages_and_extremes() {
        let mut profiler = FrameProfiler::new();
        profiler.record(0.016, 0.001, 0.002, 0.004, 0.001, 0.008);
        profiler.record(0.032, 0.003, 0.006, 0.012, 0.003, 0.024);
        let summary = profiler.summary();
        assert_eq!(summary.samples, 2);
        assert!((summary.total.average_seconds - 0.016).abs() < 1e-7);
        assert!((summary.total.max_seconds - 0.024).abs() < 1e-7);
        assert!((summary.total.min_seconds - 0.008).abs() < 1e-7);
        assert!((summary.render.average_seconds - 0.008).abs() < 1e-7);
        assert!((summary.update.max_milliseconds() - 6.0).abs() < 1e-4);
        profiler.clear();
        assert!(profiler.is_empty());
        assert_eq!(profiler.summary().samples, 0);
    }

    #[test]
    fn audio_stats_cell_aggregates_lock_free_counters() {
        let cell = AudioStatsCell::new();
        assert_eq!(cell.snapshot(), AudioStats::default());
        cell.record_callback(256, 1_000);
        cell.record_callback(256, 3_000);
        cell.record_callback(128, 2_000);
        let stats = cell.snapshot();
        assert_eq!(stats.callbacks, 3);
        assert_eq!(stats.rendered_frames, 640);
        assert_eq!(stats.max_callback_nanos, 3_000);
        assert!((stats.max_callback_milliseconds() - 0.003).abs() < 1e-9);
    }

    #[test]
    fn record_sanitizes_non_finite_negative_and_oversized_values() {
        let mut profiler = FrameProfiler::new();
        profiler.record(f32::NAN, f32::INFINITY, -1.0, f32::NEG_INFINITY, 61.0, 0.5);
        let sample = profiler.latest().expect("sample must exist");
        assert_eq!(sample.frame, 1);
        assert_eq!(sample.delta_seconds, 0.0);
        assert_eq!(sample.input_seconds, 0.0);
        assert_eq!(sample.update_seconds, 0.0);
        assert_eq!(sample.render_seconds, 0.0);
        assert_eq!(sample.present_seconds, MAX_FRAME_SECONDS);
        assert_eq!(sample.total_seconds, 0.5);
        let summary = profiler.summary();
        assert_eq!(summary.samples, 1);
        assert_eq!(summary.present.max_seconds, MAX_FRAME_SECONDS);
        assert_eq!(summary.input.min_seconds, 0.0);
    }

    #[test]
    fn try_record_rejects_invalid_values_without_mutating_state() {
        let mut profiler = FrameProfiler::new();
        profiler.record(0.016, 0.0, 0.0, 0.0, 0.0, 0.016);

        let err = profiler
            .try_record(f32::NAN, 0.0, 0.0, 0.0, 0.0, 0.016)
            .expect_err("NaN must be rejected");
        assert_eq!(
            err,
            ProfileError::NonFinite {
                field: "delta_seconds"
            }
        );
        assert_eq!(profiler.len(), 1);
        assert_eq!(profiler.latest().map(|s| s.frame), Some(1));

        let err = profiler
            .try_record(0.0, -0.001, 0.0, 0.0, 0.0, 0.0)
            .expect_err("negative must be rejected");
        assert_eq!(
            err,
            ProfileError::Negative {
                field: "input_seconds"
            }
        );

        let err = profiler
            .try_record(0.0, 0.0, 0.0, 0.0, 0.0, MAX_FRAME_SECONDS + 0.001)
            .expect_err("oversized must be rejected");
        assert_eq!(
            err,
            ProfileError::TooLarge {
                field: "total_seconds",
                max_seconds: MAX_FRAME_SECONDS as u16,
            }
        );
        assert_eq!(profiler.len(), 1);
        assert_eq!(profiler.latest().map(|s| s.frame), Some(1));
    }

    #[test]
    fn try_record_accepts_boundary_values() {
        let mut profiler = FrameProfiler::new();
        profiler
            .try_record(0.0, 0.0, MAX_FRAME_SECONDS, 0.0, 0.0, MAX_FRAME_SECONDS)
            .expect("boundary values must be accepted");
        let sample = profiler.latest().expect("sample must exist");
        assert_eq!(sample.update_seconds, MAX_FRAME_SECONDS);
        assert_eq!(sample.total_seconds, MAX_FRAME_SECONDS);
        assert_eq!(sample.frame, 1);
    }

    #[test]
    fn frame_sample_validate_and_sanitized_work() {
        let bad = FrameSample {
            frame: 7,
            delta_seconds: f32::NAN,
            input_seconds: -1.0,
            update_seconds: f32::INFINITY,
            render_seconds: 1.0,
            present_seconds: 100.0,
            total_seconds: 2.0,
        };
        assert_eq!(
            bad.validate(),
            Err(ProfileError::NonFinite {
                field: "delta_seconds"
            })
        );
        let sanitized = bad.sanitized();
        assert_eq!(sanitized.frame, 7);
        assert_eq!(sanitized.delta_seconds, 0.0);
        assert_eq!(sanitized.input_seconds, 0.0);
        assert_eq!(sanitized.update_seconds, 0.0);
        assert_eq!(sanitized.render_seconds, 1.0);
        assert_eq!(sanitized.present_seconds, MAX_FRAME_SECONDS);
        assert_eq!(sanitized.total_seconds, 2.0);
        assert_eq!(sanitized.validate(), Ok(()));
    }

    #[test]
    fn summary_is_deterministic_and_empty_safe() {
        let profiler = FrameProfiler::new();
        let a = profiler.summary();
        let b = profiler.summary();
        assert_eq!(a, b);
        assert!(a.is_empty());
        assert_eq!(a.total, PhaseStats::default());
        assert_eq!(a.present.average_milliseconds(), 0.0);
    }

    #[test]
    fn clear_resets_frame_numbering_and_capacity_is_stable() {
        let mut profiler = FrameProfiler::new();
        assert_eq!(profiler.capacity(), FRAME_HISTORY_CAPACITY);
        profiler.record(0.1, 0.0, 0.0, 0.0, 0.0, 0.1);
        profiler.record(0.1, 0.0, 0.0, 0.0, 0.0, 0.1);
        assert_eq!(profiler.latest().map(|s| s.frame), Some(2));
        profiler.clear();
        assert!(profiler.is_empty());
        assert_eq!(profiler.latest(), None);
        profiler.record(0.1, 0.0, 0.0, 0.0, 0.0, 0.1);
        assert_eq!(profiler.latest().map(|s| s.frame), Some(1));
    }

    #[test]
    fn audio_stats_saturate_and_report_averages() {
        let cell = AudioStatsCell::new();
        cell.record_callback(10, 0);
        let stats = cell.snapshot();
        assert_eq!(stats.callbacks, 1);
        assert_eq!(stats.average_callback_microseconds(), 0.0);
        assert_eq!(stats.max_callback_milliseconds(), 0.0);

        let shared = SharedAudioStats {
            callbacks: AtomicU64::new(u64::MAX - 1),
            rendered_frames: AtomicU64::new(u64::MAX - 2),
            total_callback_nanos: AtomicU64::new(u64::MAX - 5),
            max_callback_nanos: AtomicU64::new(5),
        };
        let cell = AudioStatsCell { shared };
        cell.record_callback(10, 7);
        let stats = cell.snapshot();
        assert_eq!(stats.callbacks, u64::MAX);
        assert_eq!(stats.rendered_frames, u64::MAX);
        assert_eq!(stats.total_callback_nanos, u64::MAX);
        assert_eq!(stats.max_callback_nanos, 7);
    }

    #[test]
    fn profile_error_display_is_informative() {
        assert_eq!(
            ProfileError::NonFinite {
                field: "delta_seconds"
            }
            .to_string(),
            "profile field `delta_seconds` must be finite"
        );
        assert_eq!(
            ProfileError::Negative {
                field: "input_seconds"
            }
            .to_string(),
            "profile field `input_seconds` must not be negative"
        );
        assert_eq!(
            ProfileError::TooLarge {
                field: "total_seconds",
                max_seconds: 60
            }
            .to_string(),
            "profile field `total_seconds` exceeds maximum of 60 seconds"
        );
        assert_eq!(
            ProfileError::CounterOverflow { field: "callbacks" }.to_string(),
            "profile counter `callbacks` overflowed"
        );
    }

    #[test]
    fn phase_stats_millisecond_helpers_sanitize_values() {
        let stats = PhaseStats {
            average_seconds: f32::NAN,
            max_seconds: f32::INFINITY,
            min_seconds: -1.0,
        };
        assert_eq!(stats.average_milliseconds(), 0.0);
        assert_eq!(stats.max_milliseconds(), 0.0);
        assert_eq!(stats.min_milliseconds(), 0.0);
    }
}
