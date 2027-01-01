//! Real-time-oriented audio data types, independent from any device backend.

use std::fmt;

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
    /// Validate that sample rate, channel count, and block size are nonzero.
    pub fn validate(self) -> Result<Self, AudioError> {
        if self.sample_rate == 0 {
            return Err(AudioError::InvalidSampleRate);
        }
        if self.channels == 0 {
            return Err(AudioError::InvalidChannelCount);
        }
        if self.block_size == 0 {
            return Err(AudioError::InvalidBlockSize);
        }
        Ok(self)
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
        let count = frames
            .checked_mul(usize::from(spec.channels))
            .ok_or(AudioError::SizeOverflow)?;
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
    /// Return interleaved samples shared as `frames * channels`.
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }
    /// Return interleaved samples mutably.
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
        let index = self.index(channel, frame)?;
        self.samples[index] = value;
        Ok(())
    }

    /// Resize the buffer to a new frame count, optionally preserving samples.
    pub fn resize(&mut self, frames: usize, preserve: bool) -> Result<(), AudioError> {
        let len = frames
            .checked_mul(usize::from(self.spec.channels))
            .ok_or(AudioError::SizeOverflow)?;
        if preserve {
            self.samples.resize(len, 0.0);
        } else {
            self.samples = vec![0.0; len];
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
        let len = frames
            .checked_mul(usize::from(self.spec.channels))
            .ok_or(AudioError::SizeOverflow)?;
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
}
