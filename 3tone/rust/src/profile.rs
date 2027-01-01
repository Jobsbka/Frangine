//! Allocation-free frame and audio-callback profiling for the portable engine.
//!
//! Frame samples live in a fixed ring buffer owned by the caller. Recording a frame
//! performs no heap allocation, so the profiler can stay enabled for bounded diagnostics
//! without perturbing the loop's memory behaviour. Audio workers publish lock-free
//! atomic counters through [`AudioStatsCell`].

use std::sync::atomic::{AtomicU64, Ordering};

/// Number of recent frames retained by [`FrameProfiler`].
pub const FRAME_HISTORY_CAPACITY: usize = 240;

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
        self.total_seconds * 1_000.0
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
        self.average_seconds * 1_000.0
    }

    #[must_use]
    /// Return maximum phase time in milliseconds.
    pub fn max_milliseconds(&self) -> f32 {
        self.max_seconds * 1_000.0
    }

    #[must_use]
    /// Return minimum phase time in milliseconds.
    pub fn min_milliseconds(&self) -> f32 {
        self.min_seconds * 1_000.0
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

#[derive(Default)]
struct PhaseAccumulator {
    count: u32,
    sum_seconds: f32,
    max_seconds: f32,
    min_seconds: f32,
}

impl PhaseAccumulator {
    fn push(&mut self, seconds: f32) {
        if self.count == 0 || seconds > self.max_seconds {
            self.max_seconds = seconds;
        }
        if self.count == 0 || seconds < self.min_seconds {
            self.min_seconds = seconds;
        }
        self.sum_seconds += seconds;
        self.count += 1;
    }

    fn finish(&self) -> PhaseStats {
        if self.count == 0 {
            return PhaseStats::default();
        }
        PhaseStats {
            average_seconds: self.sum_seconds / self.count as f32,
            max_seconds: self.max_seconds,
            min_seconds: self.min_seconds,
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

    /// Discard retained history and restart frame numbering at one.
    pub fn clear(&mut self) {
        self.next = 0;
        self.len = 0;
        self.next_frame = 1;
    }

    /// Record one completed frame. Phases may be zero when timing is not requested.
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
            delta_seconds,
            input_seconds,
            update_seconds,
            render_seconds,
            present_seconds,
            total_seconds,
        };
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
    pub fn record_callback(&self, frames: u64, nanos: u64) {
        self.shared.callbacks.fetch_add(1, Ordering::Relaxed);
        self.shared
            .rendered_frames
            .fetch_add(frames, Ordering::Relaxed);
        self.shared
            .total_callback_nanos
            .fetch_add(nanos, Ordering::Relaxed);
        self.shared
            .max_callback_nanos
            .fetch_max(nanos, Ordering::Relaxed);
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
