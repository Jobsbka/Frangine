//! Real-time-oriented audio data types, independent from any device backend.

use std::fmt;

/// Maximum supported sample rate in hertz.
pub const MAX_SAMPLE_RATE: u32 = 384_000;
/// Maximum supported channel count.
pub const MAX_CHANNELS: u16 = 64;
/// Maximum supported block size in frames.
pub const MAX_BLOCK_SIZE: u16 = 16_384;
/// Maximum number of frames allowed in one [`AudioBuffer`].
pub const MAX_BUFFER_FRAMES: usize = 48_000_000;
/// Maximum number of interleaved samples allowed in one [`AudioBuffer`].
pub const MAX_BUFFER_SAMPLES: usize = 96_000_000;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
/// Audio stream format description.
pub struct AudioSpec {
    /// Sample rate in hertz (nonzero).
    pub sample_rate: u32,
    /// Interleaved channel count (nonzero).
    pub channels: u16,
    /// Maximum frames per processing block (nonzero).
    pub block_size: u16,
}

impl Default for AudioSpec {
    fn default() -> Self {
        Self {
            sample_rate: 44_100,
            channels: 2,
            block_size: 512,
        }
    }
}

impl AudioSpec {
    /// Validate that sample rate, channel count, and block size are within supported limits.
    pub fn validate(self) -> Result<Self, AudioError> {
        if self.sample_rate == 0 {
            return Err(AudioError::InvalidSampleRate);
        }
        if self.sample_rate > MAX_SAMPLE_RATE {
            return Err(AudioError::LimitExceeded);
        }
        if self.channels == 0 {
            return Err(AudioError::InvalidChannelCount);
        }
        if self.channels > MAX_CHANNELS {
            return Err(AudioError::LimitExceeded);
        }
        if self.block_size == 0 {
            return Err(AudioError::InvalidBlockSize);
        }
        if self.block_size > MAX_BLOCK_SIZE {
            return Err(AudioError::LimitExceeded);
        }
        Ok(self)
    }

    #[must_use]
    /// Return the number of interleaved samples for `frames`, or `None` on overflow.
    pub const fn checked_frame_samples(self, frames: usize) -> Option<usize> {
        match frames.checked_mul(self.channels as usize) {
            Some(samples) => Some(samples),
            None => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
/// Errors produced by audio buffer operations.
pub enum AudioError {
    /// Sample rate is zero.
    InvalidSampleRate,
    /// Channel count is zero.
    InvalidChannelCount,
    /// Block size is zero.
    InvalidBlockSize,
    /// Channel index is out of range.
    InvalidChannel,
    /// Frame index is out of range.
    InvalidFrame,
    /// Buffer size calculation overflowed.
    SizeOverflow,
    /// A sample value is not finite (NaN or infinity).
    NonFiniteSample,
    /// A value exceeds a supported limit.
    LimitExceeded,
    /// Buffer formats do not match.
    FormatMismatch,
    /// Required metadata is missing or invalid.
    InvalidMetadata,
}
impl fmt::Display for AudioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSampleRate => {
                f.write_str("ошибка аудио: некорректная частота дискретизации")
            }
            Self::InvalidChannelCount => f.write_str("ошибка аудио: некорректное число каналов"),
            Self::InvalidBlockSize => f.write_str("ошибка аудио: некорректный размер блока"),
            Self::InvalidChannel => f.write_str("ошибка аудио: некорректный индекс канала"),
            Self::InvalidFrame => f.write_str("ошибка аудио: некорректный индекс кадра"),
            Self::SizeOverflow => f.write_str("ошибка аудио: переполнение размера буфера"),
            Self::NonFiniteSample => {
                f.write_str("ошибка аудио: значение сэмпла не является конечным числом")
            }
            Self::LimitExceeded => f.write_str("ошибка аудио: превышен допустимый лимит"),
            Self::FormatMismatch => f.write_str("ошибка аудио: форматы буферов не совпадают"),
            Self::InvalidMetadata => {
                f.write_str("ошибка аудио: некорректные метаданные устройства")
            }
        }
    }
}
impl std::error::Error for AudioError {}

/// Interleaved floating-point PCM buffer. Use `channel_sample` for safe strided access.
#[derive(Clone, Debug)]
pub struct AudioBuffer {
    spec: AudioSpec,
    frames: usize,
    samples: Vec<f32>,
}

impl AudioBuffer {
    /// Allocate a zeroed interleaved buffer for the given spec and frame count.
    pub fn new(spec: AudioSpec, frames: usize) -> Result<Self, AudioError> {
        let spec = spec.validate()?;
        Self::validate_frame_count(frames)?;
        let count = spec
            .checked_frame_samples(frames)
            .ok_or(AudioError::SizeOverflow)?;
        if count > MAX_BUFFER_SAMPLES {
            return Err(AudioError::LimitExceeded);
        }
        Ok(Self {
            spec,
            frames,
            samples: vec![0.0; count],
        })
    }

    #[must_use]
    /// Return the buffer audio format.
    pub const fn spec(&self) -> AudioSpec {
        self.spec
    }
    #[must_use]
    /// Return the number of frames.
    pub const fn frames(&self) -> usize {
        self.frames
    }
    #[must_use]
    /// Return the number of interleaved channels.
    pub const fn channels(&self) -> u16 {
        self.spec.channels
    }
    #[must_use]
    /// Return the sample rate in hertz.
    pub const fn sample_rate(&self) -> u32 {
        self.spec.sample_rate
    }
    #[must_use]
    /// Return the total number of interleaved samples.
    pub fn total_samples(&self) -> usize {
        self.samples.len()
    }
    #[must_use]
    /// Return `true` when the buffer contains no frames.
    pub const fn is_empty(&self) -> bool {
        self.frames == 0
    }
    #[must_use]
    /// Return interleaved samples shared as `frames * channels`.
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }
    /// Return interleaved samples mutably.
    ///
    /// Callers must keep values finite for downstream audio processing; use
    /// [`AudioBuffer::validate_finite`] when accepting external data.
    pub fn samples_mut(&mut self) -> &mut [f32] {
        &mut self.samples
    }
    /// Zero all samples while keeping the frame count.
    pub fn clear(&mut self) {
        self.samples.fill(0.0);
    }

    /// Read one channel sample by channel and frame index.
    pub fn channel_sample(&self, channel: u16, frame: usize) -> Result<f32, AudioError> {
        let index = self.index(channel, frame)?;
        Ok(self.samples[index])
    }

    /// Write one channel sample by channel and frame index.
    pub fn set_channel_sample(
        &mut self,
        channel: u16,
        frame: usize,
        value: f32,
    ) -> Result<(), AudioError> {
        if !value.is_finite() {
            return Err(AudioError::NonFiniteSample);
        }
        let index = self.index(channel, frame)?;
        self.samples[index] = value;
        Ok(())
    }

    /// Resize the buffer to a new frame count, optionally preserving samples.
    pub fn resize(&mut self, frames: usize, preserve: bool) -> Result<(), AudioError> {
        Self::validate_frame_count(frames)?;
        let len = self
            .spec
            .checked_frame_samples(frames)
            .ok_or(AudioError::SizeOverflow)?;
        if len > MAX_BUFFER_SAMPLES {
            return Err(AudioError::LimitExceeded);
        }
        if preserve {
            self.samples.resize(len, 0.0);
        } else {
            self.samples.clear();
            self.samples.resize(len, 0.0);
        }
        self.frames = frames;
        Ok(())
    }

    /// Adjust the logical frame count for real-time tail blocks without allocating.
    ///
    /// The buffer must already own backing storage for `frames` samples (i.e. `frames` must not
    /// exceed the capacity established at construction / previous growth within capacity). This
    /// keeps the `samples().len() == frames * channels` invariant.
    pub fn set_frames_realtime(&mut self, frames: usize) -> Result<(), AudioError> {
        Self::validate_frame_count(frames)?;
        let len = self
            .spec
            .checked_frame_samples(frames)
            .ok_or(AudioError::SizeOverflow)?;
        if len > MAX_BUFFER_SAMPLES {
            return Err(AudioError::LimitExceeded);
        }
        if len > self.samples.capacity() {
            return Err(AudioError::SizeOverflow);
        }
        if len <= self.samples.len() {
            self.samples.truncate(len);
        } else {
            // Growth within existing capacity: Vec::resize does not allocate when len <= capacity.
            self.samples.resize(len, 0.0);
        }
        self.frames = frames;
        Ok(())
    }

    /// Replace the format, clearing samples when the format changes.
    pub fn set_spec(&mut self, spec: AudioSpec) -> Result<(), AudioError> {
        let spec = spec.validate()?;
        if spec != self.spec {
            self.spec = spec;
            self.frames = 0;
            self.samples.clear();
        }
        Ok(())
    }

    /// Fill the whole buffer with a finite value.
    pub fn fill_finite(&mut self, value: f32) -> Result<(), AudioError> {
        if !value.is_finite() {
            return Err(AudioError::NonFiniteSample);
        }
        self.samples.fill(value);
        Ok(())
    }

    /// Multiply every sample by a finite gain.
    ///
    /// This method is transactional: if any result would be non-finite, the buffer is left unchanged.
    pub fn scale(&mut self, gain: f32) -> Result<(), AudioError> {
        if !gain.is_finite() {
            return Err(AudioError::NonFiniteSample);
        }
        for sample in &self.samples {
            let next = *sample * gain;
            if !next.is_finite() {
                return Err(AudioError::NonFiniteSample);
            }
        }
        for sample in &mut self.samples {
            *sample *= gain;
        }
        Ok(())
    }

    /// Add `source * gain` into this buffer (real-time safe, no allocation).
    ///
    /// Both buffers must have identical spec and frame count.
    /// This method is transactional: if any result would be non-finite, the buffer is left unchanged.
    pub fn mix_add_scaled(&mut self, source: &Self, gain: f32) -> Result<(), AudioError> {
        if !gain.is_finite() {
            return Err(AudioError::NonFiniteSample);
        }
        if self.spec != source.spec || self.frames != source.frames {
            return Err(AudioError::FormatMismatch);
        }
        for (dst, src) in self.samples.iter().zip(source.samples.iter()) {
            let next = *dst + (*src * gain);
            if !next.is_finite() {
                return Err(AudioError::NonFiniteSample);
            }
        }
        for (dst, src) in self.samples.iter_mut().zip(source.samples.iter()) {
            *dst += *src * gain;
        }
        Ok(())
    }

    /// Check that all stored samples are finite.
    pub fn validate_finite(&self) -> Result<(), AudioError> {
        if self.samples.iter().all(|sample| sample.is_finite()) {
            Ok(())
        } else {
            Err(AudioError::NonFiniteSample)
        }
    }

    fn validate_frame_count(frames: usize) -> Result<(), AudioError> {
        if frames > MAX_BUFFER_FRAMES {
            return Err(AudioError::LimitExceeded);
        }
        Ok(())
    }

    fn index(&self, channel: u16, frame: usize) -> Result<usize, AudioError> {
        if channel >= self.spec.channels {
            return Err(AudioError::InvalidChannel);
        }
        if frame >= self.frames {
            return Err(AudioError::InvalidFrame);
        }
        frame
            .checked_mul(usize::from(self.spec.channels))
            .and_then(|base| base.checked_add(usize::from(channel)))
            .ok_or(AudioError::SizeOverflow)
    }
}

/// Backend contract: implementations may wrap `miniaudio`, `CoreAudio`, `WASAPI`, or another API.
/// The [`AudioCallback::render`] method must not allocate, block on locks, or panic on the audio callback thread.
pub trait AudioCallback: Send + 'static {
    /// Render one block of audio into the output buffer.
    fn render(&mut self, output: &mut AudioBuffer);
}

/// Audio output device contract.
pub trait AudioDevice: Send {
    /// Return the device audio format.
    fn spec(&self) -> AudioSpec;
    /// Start the device playback stream.
    fn start(&mut self) -> Result<(), String>;
    /// Stop the device playback stream.
    fn stop(&mut self) -> Result<(), String>;
}

#[derive(Clone, Debug, Eq, PartialEq)]
/// Description of an enumerated audio output device.
pub struct AudioDeviceInfo {
    /// Stable device identifier.
    pub id: String,
    /// Human-readable device name.
    pub name: String,
    /// Whether this is the default output device.
    pub is_default: bool,
}

impl AudioDeviceInfo {
    /// Validate that device metadata is not empty.
    pub fn validate(&self) -> Result<(), AudioError> {
        if self.id.trim().is_empty() || self.name.trim().is_empty() {
            return Err(AudioError::InvalidMetadata);
        }
        Ok(())
    }
}

/// Host integration point for device APIs. Device enumeration is kept off the callback
/// path; platform implementations own native handles and translate native errors.
pub trait AudioBackend: Send + Sync {
    /// Enumerate available audio output devices.
    fn enumerate_output_devices(&self) -> Result<Vec<AudioDeviceInfo>, String>;
    /// Open an output device matching the preferred id or default and requested format.
    fn open_output(
        &self,
        preferred: Option<&str>,
        requested: AudioSpec,
    ) -> Result<Box<dyn AudioDevice>, String>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffer_is_interleaved_and_preserves_frames_on_resize() {
        let mut buffer = AudioBuffer::new(AudioSpec::default(), 2).unwrap();
        buffer.set_channel_sample(1, 0, 0.75).unwrap();
        buffer.resize(3, true).unwrap();
        assert_eq!(buffer.samples(), &[0.0, 0.75, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(buffer.channel_sample(1, 0).unwrap(), 0.75);
    }

    #[test]
    fn audio_error_display_is_russian() {
        let text = AudioError::InvalidSampleRate.to_string();
        assert!(text.contains("ошибка аудио"));
        assert!(text
            .chars()
            .any(|ch| ('\u{0400}'..='\u{04FF}').contains(&ch)));
    }

    #[test]
    fn rejects_invalid_audio_specs() {
        assert_eq!(
            AudioSpec {
                sample_rate: 0,
                channels: 2,
                block_size: 512
            }
            .validate(),
            Err(AudioError::InvalidSampleRate)
        );
        assert!(AudioBuffer::new(AudioSpec::default(), usize::MAX).is_err());
    }

    #[test]
    fn rejects_non_finite_samples_and_limits() {
        let mut buffer = AudioBuffer::new(AudioSpec::default(), 2).unwrap();
        assert_eq!(
            buffer.set_channel_sample(0, 0, f32::NAN),
            Err(AudioError::NonFiniteSample)
        );
        assert_eq!(
            buffer.set_channel_sample(0, 0, f32::INFINITY),
            Err(AudioError::NonFiniteSample)
        );
        assert_eq!(
            buffer.fill_finite(f32::NEG_INFINITY),
            Err(AudioError::NonFiniteSample)
        );

        let bad = AudioSpec {
            sample_rate: MAX_SAMPLE_RATE + 1,
            channels: 2,
            block_size: 512,
        };
        assert_eq!(bad.validate(), Err(AudioError::LimitExceeded));
    }

    #[test]
    fn mix_add_scaled_is_deterministic_and_validates_inputs() {
        let spec = AudioSpec {
            sample_rate: 48_000,
            channels: 2,
            block_size: 128,
        };
        let mut dst = AudioBuffer::new(spec, 2).unwrap();
        let mut src = AudioBuffer::new(spec, 2).unwrap();
        dst.samples_mut().copy_from_slice(&[0.1, -0.1, 0.2, -0.2]);
        src.samples_mut().copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);

        dst.mix_add_scaled(&src, 0.5).unwrap();
        assert_eq!(dst.samples(), &[0.6, 0.9, 1.7, 1.8]);

        let mut other = AudioBuffer::new(
            AudioSpec {
                channels: 1,
                ..spec
            },
            2,
        )
        .unwrap();
        other.samples_mut().copy_from_slice(&[1.0, 2.0]);
        assert_eq!(
            dst.mix_add_scaled(&other, 1.0),
            Err(AudioError::FormatMismatch)
        );
        assert_eq!(
            dst.mix_add_scaled(&src, f32::NAN),
            Err(AudioError::NonFiniteSample)
        );
    }

    #[test]
    fn set_frames_realtime_respects_capacity_and_limits() {
        let mut buffer = AudioBuffer::new(AudioSpec::default(), 4).unwrap();
        buffer
            .samples_mut()
            .copy_from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        buffer.set_frames_realtime(2).unwrap();
        assert_eq!(buffer.frames(), 2);
        assert_eq!(buffer.samples(), &[1.0, 2.0, 3.0, 4.0]);

        // Growing beyond owned capacity must fail (no RT allocation).
        assert_eq!(buffer.set_frames_realtime(5), Err(AudioError::SizeOverflow));
        assert_eq!(buffer.frames(), 2);
        assert_eq!(buffer.samples(), &[1.0, 2.0, 3.0, 4.0]);

        assert_eq!(
            buffer.set_frames_realtime(MAX_BUFFER_FRAMES + 1),
            Err(AudioError::LimitExceeded)
        );
    }

    #[test]
    fn resize_and_spec_keep_invariants() {
        let mut buffer = AudioBuffer::new(AudioSpec::default(), 2).unwrap();
        buffer.samples_mut().copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
        buffer.resize(3, false).unwrap();
        assert_eq!(buffer.frames(), 3);
        assert_eq!(buffer.samples(), &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);

        buffer.resize(1, true).unwrap();
        assert_eq!(buffer.samples(), &[0.0, 0.0]);

        buffer
            .set_spec(AudioSpec {
                sample_rate: 48_000,
                channels: 1,
                block_size: 256,
            })
            .unwrap();
        assert_eq!(buffer.frames(), 0);
        assert!(buffer.samples().is_empty());
        assert_eq!(buffer.channels(), 1);
        assert_eq!(buffer.sample_rate(), 48_000);
    }

    #[test]
    fn validate_finite_detects_corrupted_external_data() {
        let mut buffer = AudioBuffer::new(AudioSpec::default(), 1).unwrap();
        buffer.samples_mut()[0] = f32::NAN;
        assert_eq!(buffer.validate_finite(), Err(AudioError::NonFiniteSample));
        buffer.samples_mut()[0] = 0.0;
        buffer.samples_mut()[1] = f32::INFINITY;
        assert_eq!(buffer.validate_finite(), Err(AudioError::NonFiniteSample));
    }

    #[test]
    fn device_info_validation_rejects_empty_metadata() {
        let ok = AudioDeviceInfo {
            id: "dev1".to_owned(),
            name: "Device 1".to_owned(),
            is_default: true,
        };
        assert!(ok.validate().is_ok());

        let bad = AudioDeviceInfo {
            id: " ".to_owned(),
            name: "Device".to_owned(),
            is_default: false,
        };
        assert!(bad.validate().is_err());
    }

    #[test]
    fn scale_and_mix_are_transactional_on_non_finite_results() {
        let spec = AudioSpec {
            sample_rate: 48_000,
            channels: 1,
            block_size: 64,
        };
        let mut buf = AudioBuffer::new(spec, 2).unwrap();
        buf.samples_mut().copy_from_slice(&[1.0, f32::MAX]);

        // Scaling by a huge finite gain would overflow to Inf; buffer must remain unchanged.
        let before = buf.samples().to_vec();
        assert_eq!(buf.scale(f32::MAX), Err(AudioError::NonFiniteSample));
        assert_eq!(buf.samples(), before.as_slice());

        let mut dst = AudioBuffer::new(spec, 2).unwrap();
        let mut src = AudioBuffer::new(spec, 2).unwrap();
        dst.samples_mut().copy_from_slice(&[1.0, 2.0]);
        src.samples_mut().copy_from_slice(&[1.0, f32::MAX]);
        let dst_before = dst.samples().to_vec();
        assert_eq!(
            dst.mix_add_scaled(&src, f32::MAX),
            Err(AudioError::NonFiniteSample)
        );
        assert_eq!(dst.samples(), dst_before.as_slice());
    }

    #[test]
    fn benchmark_smoke_mix_fold_is_stable() {
        let spec = AudioSpec {
            sample_rate: 48_000,
            channels: 2,
            block_size: 256,
        };
        let mut dst = AudioBuffer::new(spec, 256).unwrap();
        let mut src = AudioBuffer::new(spec, 256).unwrap();
        for (index, sample) in src.samples_mut().iter_mut().enumerate() {
            // Deterministic signal in [-1, 1], no time dependency.
            let v = ((index % 32) as f32 / 31.0) * 2.0 - 1.0;
            *sample = v;
        }

        for _ in 0..64 {
            dst.mix_add_scaled(&src, 0.125).unwrap();
            dst.scale(0.999).unwrap();
        }

        // FNV-1a-like fold over raw sample bits for deterministic smoke check.
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for sample in dst.samples() {
            let bits = u64::from(sample.to_bits());
            hash ^= bits;
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        assert_ne!(hash, 0);
        assert!(dst.validate_finite().is_ok());
        // Stable expected hash for this deterministic sequence.
        assert_eq!(hash, 17_156_436_852_308_040_293_u64);
    }
}
