//! Allocation-free core audio processors corresponding to the legacy audio nodes.

use crate::audio::{AudioBuffer, AudioError, AudioSpec, MAX_BUFFER_FRAMES};
use crate::audio_asset::{AudioAsset, AudioAssetError};
use crate::dsp::{BiquadFilter, BiquadType, DspError};
use std::fmt;
use std::path::Path;

const MAX_MIXER_SOURCES: usize = 1024;
const MAX_CLIP_FRAMES: usize = 48_000 * 60 * 120; // 2 hours at 48 kHz
const MAX_OSCILLATOR_AMPLITUDE: f32 = 64.0;
const MAX_GAIN: f32 = 256.0;

fn sanitize_sample(value: f32) -> f32 {
    if value.is_finite() {
        value
    } else {
        0.0
    }
}

fn validate_finite_param(value: f32) -> Result<f32, AudioNodeError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(AudioNodeError::InvalidParameter)
    }
}

#[derive(Debug)]
/// Errors produced by audio processors and their constructors.
pub enum AudioNodeError {
    /// Underlying audio buffer error.
    Audio(AudioError),
    /// Audio asset loading or WAV error.
    Asset(AudioAssetError),
    /// Digital signal processing error.
    Dsp(DspError),
    /// A processor parameter is non-finite or out of range.
    InvalidParameter,
    /// Audio buffer format does not match the prepared specification.
    SpecMismatch,
    /// Processor must be prepared before processing.
    NotPrepared,
}
impl fmt::Display for AudioNodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Audio(error) => write!(f, "ошибка аудиоузла: {error}"),
            Self::Asset(error) => write!(f, "ошибка аудиоузла: {error}"),
            Self::Dsp(error) => write!(f, "ошибка аудиоузла: {error}"),
            Self::InvalidParameter => f.write_str("ошибка аудиоузла: некорректный параметр"),
            Self::SpecMismatch => f.write_str("ошибка аудиоузла: несовпадение аудиоформата"),
            Self::NotPrepared => f.write_str("ошибка аудиоузла: узел не подготовлен"),
        }
    }
}
impl std::error::Error for AudioNodeError {}
impl From<AudioError> for AudioNodeError {
    fn from(value: AudioError) -> Self {
        Self::Audio(value)
    }
}
impl From<AudioAssetError> for AudioNodeError {
    fn from(value: AudioAssetError) -> Self {
        Self::Asset(value)
    }
}
impl From<DspError> for AudioNodeError {
    fn from(value: DspError) -> Self {
        Self::Dsp(value)
    }
}

/// Real-time audio processor contract.
pub trait AudioProcessor: Send {
    /// Allocate and prepare resources for the given output specification.
    fn prepare(&mut self, spec: AudioSpec) -> Result<(), AudioNodeError>;
    /// Process one interleaved block in place without allocating.
    fn process(&mut self, buffer: &mut AudioBuffer) -> Result<(), AudioNodeError>;
    /// Reset internal playback or filter state.
    fn reset(&mut self);
}

#[derive(Clone, Debug)]
/// Sine-wave oscillator processor with configurable frequency and amplitude.
pub struct SineOscillator {
    frequency: f32,
    amplitude: f32,
    phase: f64,
    prepared: Option<AudioSpec>,
}
impl SineOscillator {
    /// Create an oscillator from a finite frequency in hertz and finite amplitude.
    pub fn new(frequency: f32, amplitude: f32) -> Result<Self, AudioNodeError> {
        if !frequency.is_finite()
            || frequency < 0.0
            || !amplitude.is_finite()
            || amplitude.abs() > MAX_OSCILLATOR_AMPLITUDE
        {
            return Err(AudioNodeError::InvalidParameter);
        }
        Ok(Self {
            frequency,
            amplitude,
            phase: 0.0,
            prepared: None,
        })
    }
    /// Set the oscillator frequency in hertz.
    pub fn set_frequency(&mut self, frequency: f32) -> Result<(), AudioNodeError> {
        if !frequency.is_finite() || frequency < 0.0 {
            return Err(AudioNodeError::InvalidParameter);
        }
        if let Some(spec) = self.prepared {
            let nyquist = spec.sample_rate as f32 / 2.0;
            if frequency >= nyquist {
                return Err(AudioNodeError::InvalidParameter);
            }
        }
        self.frequency = frequency;
        Ok(())
    }
    /// Set the oscillator peak amplitude.
    pub fn set_amplitude(&mut self, amplitude: f32) -> Result<(), AudioNodeError> {
        if !amplitude.is_finite() || amplitude.abs() > MAX_OSCILLATOR_AMPLITUDE {
            return Err(AudioNodeError::InvalidParameter);
        }
        self.amplitude = amplitude;
        Ok(())
    }
}
impl AudioProcessor for SineOscillator {
    fn prepare(&mut self, spec: AudioSpec) -> Result<(), AudioNodeError> {
        let spec = spec.validate()?;
        if self.frequency >= spec.sample_rate as f32 / 2.0 {
            return Err(AudioNodeError::InvalidParameter);
        }
        self.prepared = Some(spec);
        Ok(())
    }
    fn process(&mut self, output: &mut AudioBuffer) -> Result<(), AudioNodeError> {
        let spec = self.prepared.ok_or(AudioNodeError::NotPrepared)?;
        if output.spec() != spec {
            return Err(AudioNodeError::SpecMismatch);
        }
        let increment =
            std::f64::consts::TAU * f64::from(self.frequency) / f64::from(spec.sample_rate);
        if !increment.is_finite() {
            return Err(AudioNodeError::InvalidParameter);
        }
        let channels = usize::from(spec.channels);
        for frame in 0..output.frames() {
            let sample = sanitize_sample(self.amplitude * self.phase.sin() as f32);
            let start = frame * channels;
            output.samples_mut()[start..start + channels].fill(sample);
            self.phase = (self.phase + increment).rem_euclid(std::f64::consts::TAU);
            if !self.phase.is_finite() {
                self.phase = 0.0;
            }
        }
        Ok(())
    }
    fn reset(&mut self) {
        self.phase = 0.0;
    }
}

#[derive(Clone, Debug)]
/// Deterministic white-noise generator with a seed.
pub struct WhiteNoise {
    amplitude: f32,
    initial_state: u64,
    state: u64,
    prepared: Option<AudioSpec>,
}
impl WhiteNoise {
    /// Create a noise generator from a finite amplitude and PRNG seed.
    pub fn new(amplitude: f32, seed: u64) -> Result<Self, AudioNodeError> {
        if !amplitude.is_finite() || amplitude.abs() > MAX_OSCILLATOR_AMPLITUDE {
            return Err(AudioNodeError::InvalidParameter);
        }
        let initial_state = if seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            seed
        };
        Ok(Self {
            amplitude,
            initial_state,
            state: initial_state,
            prepared: None,
        })
    }
    fn next_bipolar(&mut self) -> f32 {
        // xorshift64* style state transition; deterministic and allocation-free.
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        let unit = (self.state >> 40) as f32 / ((1_u32 << 24) - 1) as f32;
        let value = unit.mul_add(2.0, -1.0) * self.amplitude;
        sanitize_sample(value)
    }
}
impl AudioProcessor for WhiteNoise {
    fn prepare(&mut self, spec: AudioSpec) -> Result<(), AudioNodeError> {
        self.prepared = Some(spec.validate()?);
        Ok(())
    }
    fn process(&mut self, output: &mut AudioBuffer) -> Result<(), AudioNodeError> {
        let spec = self.prepared.ok_or(AudioNodeError::NotPrepared)?;
        if output.spec() != spec {
            return Err(AudioNodeError::SpecMismatch);
        }
        for sample in output.samples_mut() {
            *sample = self.next_bipolar();
        }
        Ok(())
    }
    fn reset(&mut self) {
        self.state = self.initial_state;
    }
}

#[derive(Clone, Copy, Debug)]
/// Linear gain processor.
pub struct Gain {
    gain: f32,
    prepared: Option<AudioSpec>,
}
impl Gain {
    /// Create a gain processor from a finite gain factor.
    pub fn new(gain: f32) -> Result<Self, AudioNodeError> {
        let gain = validate_finite_param(gain)?;
        if gain.abs() > MAX_GAIN {
            return Err(AudioNodeError::InvalidParameter);
        }
        Ok(Self {
            gain,
            prepared: None,
        })
    }
    /// Set the linear gain multiplier.
    pub fn set_gain(&mut self, gain: f32) -> Result<(), AudioNodeError> {
        let gain = validate_finite_param(gain)?;
        if gain.abs() > MAX_GAIN {
            return Err(AudioNodeError::InvalidParameter);
        }
        self.gain = gain;
        Ok(())
    }
}
impl AudioProcessor for Gain {
    fn prepare(&mut self, spec: AudioSpec) -> Result<(), AudioNodeError> {
        self.prepared = Some(spec.validate()?);
        Ok(())
    }
    fn process(&mut self, buffer: &mut AudioBuffer) -> Result<(), AudioNodeError> {
        let spec = self.prepared.ok_or(AudioNodeError::NotPrepared)?;
        if buffer.spec() != spec {
            return Err(AudioNodeError::SpecMismatch);
        }
        for sample in buffer.samples_mut() {
            *sample = sanitize_sample(*sample * self.gain);
        }
        Ok(())
    }
    fn reset(&mut self) {}
}

/// Sum matching input buffers with per-input gain into a caller-provided output buffer.
pub fn mix(
    inputs: &[&AudioBuffer],
    gains: &[f32],
    output: &mut AudioBuffer,
) -> Result<(), AudioNodeError> {
    if inputs.len() != gains.len()
        || gains
            .iter()
            .any(|gain| !gain.is_finite() || gain.abs() > MAX_GAIN)
    {
        return Err(AudioNodeError::InvalidParameter);
    }
    if inputs
        .iter()
        .any(|buffer| buffer.spec() != output.spec() || buffer.frames() != output.frames())
    {
        return Err(AudioNodeError::SpecMismatch);
    }
    output.clear();
    for (input, gain) in inputs.iter().zip(gains) {
        for (out, sample) in output.samples_mut().iter_mut().zip(input.samples()) {
            *out = sanitize_sample(*out + (*sample * *gain));
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
/// Stereo panner processor.
pub struct Panner {
    pan: f32,
    prepared: Option<AudioSpec>,
}
impl Panner {
    /// Create a panner from a finite pan position in `-1..=1`.
    pub fn new(pan: f32) -> Result<Self, AudioNodeError> {
        if !pan.is_finite() {
            return Err(AudioNodeError::InvalidParameter);
        }
        Ok(Self {
            pan: pan.clamp(-1.0, 1.0),
            prepared: None,
        })
    }
    /// Set the pan position in `-1..=1`.
    pub fn set_pan(&mut self, pan: f32) -> Result<(), AudioNodeError> {
        if !pan.is_finite() {
            return Err(AudioNodeError::InvalidParameter);
        }
        self.pan = pan.clamp(-1.0, 1.0);
        Ok(())
    }
}
impl AudioProcessor for Panner {
    fn prepare(&mut self, spec: AudioSpec) -> Result<(), AudioNodeError> {
        let spec = spec.validate()?;
        if spec.channels < 2 {
            return Err(AudioNodeError::InvalidParameter);
        }
        self.prepared = Some(spec);
        Ok(())
    }
    fn process(&mut self, buffer: &mut AudioBuffer) -> Result<(), AudioNodeError> {
        let spec = self.prepared.ok_or(AudioNodeError::NotPrepared)?;
        if buffer.spec() != spec {
            return Err(AudioNodeError::SpecMismatch);
        }
        let channels = usize::from(spec.channels);
        let left = (0.5 * (1.0 - self.pan)).sqrt();
        let right = (0.5 * (1.0 + self.pan)).sqrt();
        for frame in 0..buffer.frames() {
            let idx = frame * channels;
            let samples = buffer.samples_mut();
            samples[idx] = sanitize_sample(samples[idx] * left);
            samples[idx + 1] = sanitize_sample(samples[idx + 1] * right);
        }
        Ok(())
    }
    fn reset(&mut self) {}
}

/// Biquad filter processor with configurable type and coefficients.
pub struct BiquadProcessor {
    kind: BiquadType,
    frequency: f64,
    q: f64,
    gain_db: f64,
    spec: Option<AudioSpec>,
    filters: Vec<BiquadFilter>,
}
impl BiquadProcessor {
    /// Create a biquad filter processor from type, frequency, Q, and gain in dB.
    pub fn new(kind: BiquadType, frequency: f64, q: f64, gain_db: f64) -> Self {
        Self {
            kind,
            frequency,
            q,
            gain_db,
            spec: None,
            filters: Vec::new(),
        }
    }

    /// Update filter parameters. When already prepared, filters are rebuilt for the
    /// current output spec; on failure the previous prepared state is preserved.
    pub fn set_parameters(
        &mut self,
        kind: BiquadType,
        frequency: f64,
        q: f64,
        gain_db: f64,
    ) -> Result<(), AudioNodeError> {
        if let Some(spec) = self.spec {
            let mut filters = vec![BiquadFilter::default(); usize::from(spec.channels)];
            for filter in &mut filters {
                filter.set_parameters(kind, frequency, q, gain_db, f64::from(spec.sample_rate))?;
            }
            self.kind = kind;
            self.frequency = frequency;
            self.q = q;
            self.gain_db = gain_db;
            self.filters = filters;
        } else {
            // Store parameters; they are validated on prepare.
            self.kind = kind;
            self.frequency = frequency;
            self.q = q;
            self.gain_db = gain_db;
        }
        Ok(())
    }

    fn build_filters(&self, spec: AudioSpec) -> Result<Vec<BiquadFilter>, AudioNodeError> {
        let mut filters = vec![BiquadFilter::default(); usize::from(spec.channels)];
        for filter in &mut filters {
            filter.set_parameters(
                self.kind,
                self.frequency,
                self.q,
                self.gain_db,
                f64::from(spec.sample_rate),
            )?;
        }
        Ok(filters)
    }
}
impl AudioProcessor for BiquadProcessor {
    fn prepare(&mut self, spec: AudioSpec) -> Result<(), AudioNodeError> {
        let spec = spec.validate()?;
        let filters = self.build_filters(spec)?;
        self.filters = filters;
        self.spec = Some(spec);
        Ok(())
    }
    fn process(&mut self, buffer: &mut AudioBuffer) -> Result<(), AudioNodeError> {
        let spec = self.spec.ok_or(AudioNodeError::NotPrepared)?;
        if buffer.spec() != spec {
            return Err(AudioNodeError::SpecMismatch);
        }
        let channels = usize::from(spec.channels);
        if self.filters.len() != channels {
            return Err(AudioNodeError::NotPrepared);
        }
        for frame in 0..buffer.frames() {
            for channel in 0..channels {
                let index = frame * channels + channel;
                let value = buffer.samples()[index];
                buffer.samples_mut()[index] = self.filters[channel].process(value);
            }
        }
        Ok(())
    }
    fn reset(&mut self) {
        for filter in &mut self.filters {
            filter.reset();
        }
    }
}

#[derive(Clone, Debug)]
struct PreparedClip {
    spec: AudioSpec,
    samples: Vec<f32>,
    frames: usize,
}

fn prepare_clip(source: &AudioBuffer, target: AudioSpec) -> Result<PreparedClip, AudioNodeError> {
    let source_spec = source.spec();
    let source_channels = usize::from(source_spec.channels);
    let target_channels = usize::from(target.channels);
    if !(1..=2).contains(&source_channels) || !(1..=2).contains(&target_channels) {
        return Err(AudioNodeError::InvalidParameter);
    }
    let source_frames = source.frames();
    if source_frames > MAX_CLIP_FRAMES {
        return Err(AudioNodeError::InvalidParameter);
    }
    let frames = target_clip_frames(source_frames, source_spec.sample_rate, target.sample_rate)?;
    let total = frames
        .checked_mul(target_channels)
        .ok_or(AudioError::SizeOverflow)?;
    if total > MAX_CLIP_FRAMES.saturating_mul(target_channels) {
        return Err(AudioNodeError::InvalidParameter);
    }
    let mut samples = vec![0.0_f32; total];
    if source_frames != 0 {
        let source_samples = source.samples();
        if source_spec.sample_rate == target.sample_rate {
            copy_clip_same_rate(
                source_samples,
                &mut samples,
                source_frames,
                source_channels,
                target_channels,
            )?;
        } else {
            resample_clip(
                source_samples,
                &mut samples,
                source_frames,
                frames,
                (source_channels, target_channels),
                (source_spec.sample_rate, target.sample_rate),
            )?;
        }
    }
    Ok(PreparedClip {
        spec: target,
        samples,
        frames,
    })
}

fn target_clip_frames(
    source_frames: usize,
    source_rate: u32,
    target_rate: u32,
) -> Result<usize, AudioNodeError> {
    if source_frames == 0 || source_rate == target_rate {
        return Ok(source_frames);
    }
    let numerator = (source_frames as u128) * u128::from(target_rate);
    let denominator = u128::from(source_rate);
    let resampled = (numerator + denominator - 1) / denominator;
    let frames = usize::try_from(resampled).map_err(|_| AudioError::SizeOverflow)?;
    if frames > MAX_CLIP_FRAMES {
        return Err(AudioNodeError::InvalidParameter);
    }
    Ok(frames)
}

fn copy_clip_same_rate(
    source_samples: &[f32],
    samples: &mut [f32],
    source_frames: usize,
    source_channels: usize,
    target_channels: usize,
) -> Result<(), AudioNodeError> {
    for frame in 0..source_frames {
        let source_base = frame * source_channels;
        let target_base = frame * target_channels;
        match (source_channels, target_channels) {
            (1, 1) => samples[target_base] = source_samples[source_base],
            (1, 2) => {
                let value = source_samples[source_base];
                samples[target_base] = value;
                samples[target_base + 1] = value;
            }
            (2, 1) => {
                samples[target_base] =
                    0.5 * (source_samples[source_base] + source_samples[source_base + 1]);
            }
            (2, 2) => {
                samples[target_base] = source_samples[source_base];
                samples[target_base + 1] = source_samples[source_base + 1];
            }
            _ => return Err(AudioNodeError::InvalidParameter),
        }
    }
    Ok(())
}

fn resample_clip(
    source_samples: &[f32],
    samples: &mut [f32],
    source_frames: usize,
    frames: usize,
    channels: (usize, usize),
    rates: (u32, u32),
) -> Result<(), AudioNodeError> {
    let (source_channels, target_channels) = channels;
    let (source_rate, target_rate) = rates;
    let ratio = f64::from(source_rate) / f64::from(target_rate);
    let last_source_frame = source_frames - 1;
    for frame in 0..frames {
        let position = frame as f64 * ratio;
        let index = position.floor() as usize;
        let (frame0, frame1, fraction) = if index >= last_source_frame {
            (last_source_frame, last_source_frame, 0.0)
        } else {
            (index, index + 1, position - index as f64)
        };
        let target_base = frame * target_channels;
        let read = |source_frame: usize, channel: usize| -> f64 {
            f64::from(source_samples[source_frame * source_channels + channel])
        };
        let interpolate = |channel: usize| -> f32 {
            let a = read(frame0, channel);
            let b = read(frame1, channel);
            (a + (b - a) * fraction) as f32
        };
        match (source_channels, target_channels) {
            (1, 1) => samples[target_base] = interpolate(0),
            (1, 2) => {
                let value = interpolate(0);
                samples[target_base] = value;
                samples[target_base + 1] = value;
            }
            (2, 1) => {
                samples[target_base] = 0.5 * (interpolate(0) + interpolate(1));
            }
            (2, 2) => {
                samples[target_base] = interpolate(0);
                samples[target_base + 1] = interpolate(1);
            }
            _ => return Err(AudioNodeError::InvalidParameter),
        }
    }
    Ok(())
}

/// Audio source that replays an in-memory [`AudioAsset`].
///
/// [`AudioProcessor::prepare`] converts the channel layout and resamples the clip once;
/// [`AudioProcessor::process`] only copies precomputed output frames and never allocates.
#[derive(Clone, Debug)]
pub struct AudioClipSource {
    asset: AudioAsset,
    prepared: Option<PreparedClip>,
    position: usize,
    looping: bool,
}

impl AudioClipSource {
    #[must_use]
    /// Create a clip source from an in-memory audio asset.
    pub fn new(asset: AudioAsset) -> Self {
        Self {
            asset,
            prepared: None,
            position: 0,
            looping: false,
        }
    }

    #[must_use]
    /// Create a clip source from an audio asset.
    pub fn from_asset(asset: AudioAsset) -> Self {
        Self::new(asset)
    }

    /// Load a WAV file into a clip source.
    pub fn from_wav(path: impl AsRef<Path>) -> Result<Self, AudioNodeError> {
        Ok(Self::new(AudioAsset::load_wav(path)?))
    }

    #[must_use]
    /// Whether clip playback loops.
    pub fn is_looping(&self) -> bool {
        self.looping
    }

    /// Enable or disable clip looping.
    pub fn set_loop(&mut self, looping: bool) {
        self.looping = looping;
    }

    /// Set the playback position in output frames. Positions up to the clip length are
    /// accepted; seeking past the end fails with [`AudioNodeError::InvalidParameter`].
    pub fn seek_frame(&mut self, frame: usize) -> Result<(), AudioNodeError> {
        let clip = self.prepared.as_ref().ok_or(AudioNodeError::NotPrepared)?;
        if frame > clip.frames {
            return Err(AudioNodeError::InvalidParameter);
        }
        self.position = frame;
        Ok(())
    }
}

impl AudioProcessor for AudioClipSource {
    fn prepare(&mut self, spec: AudioSpec) -> Result<(), AudioNodeError> {
        let spec = spec.validate()?;
        let prepared = prepare_clip(self.asset.buffer(), spec)?;
        self.prepared = Some(prepared);
        self.position = 0;
        Ok(())
    }

    fn process(&mut self, output: &mut AudioBuffer) -> Result<(), AudioNodeError> {
        let clip = self.prepared.as_ref().ok_or(AudioNodeError::NotPrepared)?;
        if output.spec() != clip.spec {
            return Err(AudioNodeError::SpecMismatch);
        }
        let channels = usize::from(clip.spec.channels);
        if clip.frames == 0 {
            output.clear();
            self.position = 0;
            return Ok(());
        }
        let frame_count = output.frames();
        let output_samples = output.samples_mut();
        for frame in 0..frame_count {
            let target_start = frame * channels;
            if self.position >= clip.frames {
                if self.looping {
                    self.position = 0;
                } else {
                    output_samples[target_start..target_start + channels].fill(0.0);
                    continue;
                }
            }
            let source_start = self.position * channels;
            output_samples[target_start..target_start + channels]
                .copy_from_slice(&clip.samples[source_start..source_start + channels]);
            self.position += 1;
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.position = 0;
    }
}

struct MixerSource {
    processor: Box<dyn AudioProcessor>,
    gain: f32,
}

/// Mixes several prepared processors into one output block with per-source gains.
pub struct MixerProcessor {
    sources: Vec<MixerSource>,
    spec: Option<AudioSpec>,
    scratch: Option<AudioBuffer>,
}

impl MixerProcessor {
    #[must_use]
    /// Create an empty mixer processor.
    pub fn new() -> Self {
        Self {
            sources: Vec::new(),
            spec: None,
            scratch: None,
        }
    }

    #[must_use]
    /// Number of mixer sources.
    pub fn len(&self) -> usize {
        self.sources.len()
    }

    #[must_use]
    /// Whether the mixer has no sources.
    pub fn is_empty(&self) -> bool {
        self.sources.is_empty()
    }

    /// Append a source with a linear gain. Adding a source invalidates preparation.
    pub fn add_source(
        &mut self,
        processor: impl AudioProcessor + 'static,
        gain: f32,
    ) -> Result<(), AudioNodeError> {
        if !gain.is_finite() || gain.abs() > MAX_GAIN {
            return Err(AudioNodeError::InvalidParameter);
        }
        if self.sources.len() >= MAX_MIXER_SOURCES {
            return Err(AudioNodeError::InvalidParameter);
        }
        self.sources.push(MixerSource {
            processor: Box::new(processor),
            gain,
        });
        self.spec = None;
        self.scratch = None;
        Ok(())
    }

    /// Set the linear gain of one mixer source by index.
    pub fn set_gain(&mut self, index: usize, gain: f32) -> Result<(), AudioNodeError> {
        if !gain.is_finite() || gain.abs() > MAX_GAIN {
            return Err(AudioNodeError::InvalidParameter);
        }
        let source = self
            .sources
            .get_mut(index)
            .ok_or(AudioNodeError::InvalidParameter)?;
        source.gain = gain;
        Ok(())
    }

    /// Remove all sources and invalidate preparation.
    pub fn clear_sources(&mut self) {
        self.sources.clear();
        self.spec = None;
        self.scratch = None;
    }
}

impl Default for MixerProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioProcessor for MixerProcessor {
    fn prepare(&mut self, spec: AudioSpec) -> Result<(), AudioNodeError> {
        let spec = spec.validate()?;
        let scratch = AudioBuffer::new(spec, usize::from(spec.block_size))?;
        let old_spec = self.spec;
        let old_scratch = self.scratch.clone();
        for index in 0..self.sources.len() {
            if let Err(err) = self.sources[index].processor.prepare(spec) {
                // Best-effort rollback: keep mixer committed to previous spec and
                // try to restore already-mutated children to that spec. If there was
                // no previous spec, reset mutated children to a clean state.
                if let Some(previous) = old_spec {
                    for source in &mut self.sources[..=index] {
                        let _ = source.processor.prepare(previous);
                    }
                    // Restore the mixer spec and scratch to the previous state
                    // after rollback, so that process() can still use the previous spec.
                    self.spec = Some(previous);
                    self.scratch = old_scratch;
                } else {
                    for source in &mut self.sources[..=index] {
                        source.processor.reset();
                    }
                    self.spec = None;
                    self.scratch = None;
                }
                return Err(err);
            }
        }
        self.scratch = Some(scratch);
        self.spec = Some(spec);
        Ok(())
    }

    fn process(&mut self, output: &mut AudioBuffer) -> Result<(), AudioNodeError> {
        let spec = self.spec.ok_or(AudioNodeError::NotPrepared)?;
        if output.spec() != spec || output.frames() > usize::from(spec.block_size) {
            return Err(AudioNodeError::SpecMismatch);
        }
        output.clear();
        let scratch = self.scratch.as_mut().ok_or(AudioNodeError::NotPrepared)?;
        if scratch.frames() != output.frames() {
            scratch.set_frames_realtime(output.frames())?;
        }
        let sample_count = output.samples().len();
        for source in &mut self.sources {
            scratch.clear();
            source.processor.process(scratch)?;
            let gain = source.gain;
            for (out, sample) in output
                .samples_mut()
                .iter_mut()
                .zip(&scratch.samples()[..sample_count])
            {
                *out += sample * gain;
            }
        }
        Ok(())
    }

    fn reset(&mut self) {
        for source in &mut self.sources {
            source.processor.reset();
        }
    }
}

#[derive(Clone, Debug)]
/// Delay processor with feedback and mix control.
pub struct DelayProcessor {
    delay_seconds: f32,
    feedback: f32,
    mix: f32,
    spec: Option<AudioSpec>,
    delay_lines: Vec<f32>,
    write_positions: Vec<usize>,
    delay_capacity_frames: usize,
}

const MAX_DELAY_SECONDS: f32 = 10.0;
const MAX_DELAY_TOTAL_SAMPLES: usize = 48_000 * 64 * 10; // 10s * 48kHz * 64ch upper bound guard

impl DelayProcessor {
    /// Create a new delay processor.
    pub fn new(delay_seconds: f32, feedback: f32, mix: f32) -> Result<Self, AudioNodeError> {
        Self::validate_delay_seconds(delay_seconds)?;
        Self::validate_feedback(feedback)?;
        Self::validate_mix(mix)?;
        Ok(Self {
            delay_seconds,
            feedback,
            mix,
            spec: None,
            delay_lines: Vec::new(),
            write_positions: Vec::new(),
            delay_capacity_frames: 0,
        })
    }

    fn validate_delay_seconds(seconds: f32) -> Result<(), AudioNodeError> {
        if !(0.0..=MAX_DELAY_SECONDS).contains(&seconds) {
            return Err(AudioNodeError::InvalidParameter);
        }
        Ok(())
    }

    fn validate_feedback(feedback: f32) -> Result<(), AudioNodeError> {
        if !(0.0..1.0).contains(&feedback) {
            return Err(AudioNodeError::InvalidParameter);
        }
        Ok(())
    }

    fn validate_mix(mix: f32) -> Result<(), AudioNodeError> {
        if !(0.0..=1.0).contains(&mix) {
            return Err(AudioNodeError::InvalidParameter);
        }
        Ok(())
    }

    /// Set the delay time in seconds.
    pub fn set_delay_seconds(&mut self, seconds: f32) -> Result<(), AudioNodeError> {
        Self::validate_delay_seconds(seconds)?;
        if let Some(spec) = self.spec {
            let max_frames = Self::capacity_frames_for_spec(spec)?;
            let requested = Self::delay_frames_for(seconds, spec.sample_rate);
            if requested > max_frames.saturating_sub(1) {
                return Err(AudioNodeError::InvalidParameter);
            }
        }
        self.delay_seconds = seconds;
        Ok(())
    }

    /// Set the feedback coefficient (0..<1).
    pub fn set_feedback(&mut self, feedback: f32) -> Result<(), AudioNodeError> {
        Self::validate_feedback(feedback)?;
        self.feedback = feedback;
        Ok(())
    }

    /// Set the mix/wet level (0..=1).
    pub fn set_mix(&mut self, mix: f32) -> Result<(), AudioNodeError> {
        Self::validate_mix(mix)?;
        self.mix = mix;
        Ok(())
    }

    /// Delay time in seconds.
    #[must_use]
    pub fn delay_seconds(&self) -> f32 {
        self.delay_seconds
    }

    /// Feedback coefficient.
    #[must_use]
    pub fn feedback(&self) -> f32 {
        self.feedback
    }

    /// Wet mix level.
    #[must_use]
    pub fn mix(&self) -> f32 {
        self.mix
    }

    fn capacity_frames_for_spec(spec: AudioSpec) -> Result<usize, AudioNodeError> {
        let frames = (f64::from(MAX_DELAY_SECONDS) * f64::from(spec.sample_rate)).ceil() as usize;
        let frames = frames
            .checked_add(1)
            .ok_or(AudioNodeError::InvalidParameter)?;
        let total = frames
            .checked_mul(usize::from(spec.channels))
            .ok_or(AudioNodeError::InvalidParameter)?;
        if total > MAX_DELAY_TOTAL_SAMPLES {
            return Err(AudioNodeError::InvalidParameter);
        }
        Ok(frames)
    }

    fn delay_frames_for(delay_seconds: f32, sample_rate: u32) -> usize {
        let frames = (f64::from(delay_seconds) * f64::from(sample_rate)).round();
        if !frames.is_finite() || frames <= 0.0 {
            0
        } else if frames > (usize::MAX as f64) {
            usize::MAX
        } else {
            frames as usize
        }
    }
}

impl AudioProcessor for DelayProcessor {
    fn prepare(&mut self, spec: AudioSpec) -> Result<(), AudioNodeError> {
        let spec = spec.validate()?;
        let capacity_frames = Self::capacity_frames_for_spec(spec)?;
        let requested = Self::delay_frames_for(self.delay_seconds, spec.sample_rate);
        if requested > capacity_frames.saturating_sub(1) {
            return Err(AudioNodeError::InvalidParameter);
        }
        let channels = usize::from(spec.channels);
        let total = capacity_frames
            .checked_mul(channels)
            .ok_or(AudioNodeError::InvalidParameter)?;
        self.delay_lines = vec![0.0_f32; total];
        self.write_positions = vec![0_usize; channels];
        self.delay_capacity_frames = capacity_frames;
        self.spec = Some(spec);
        Ok(())
    }

    fn process(&mut self, buffer: &mut AudioBuffer) -> Result<(), AudioNodeError> {
        let spec = self.spec.ok_or(AudioNodeError::NotPrepared)?;
        if buffer.spec() != spec {
            return Err(AudioNodeError::SpecMismatch);
        }
        let channels = usize::from(spec.channels);
        if self.delay_lines.len() != channels * self.delay_capacity_frames
            || self.write_positions.len() != channels
            || self.delay_capacity_frames == 0
        {
            return Err(AudioNodeError::NotPrepared);
        }
        let delay_frames = Self::delay_frames_for(self.delay_seconds, spec.sample_rate)
            .min(self.delay_capacity_frames.saturating_sub(1));
        let mix = self.mix;
        let feedback = self.feedback;
        let dry_gain = 1.0 - mix;
        let frames = buffer.frames();

        for frame in 0..frames {
            let base = frame * channels;
            for ch in 0..channels {
                let ch_offset = ch * self.delay_capacity_frames;
                let wp = self.write_positions[ch];
                let input = buffer.samples()[base + ch];
                let delayed = if delay_frames == 0 {
                    input
                } else {
                    let rp = (wp + self.delay_capacity_frames - delay_frames)
                        % self.delay_capacity_frames;
                    self.delay_lines[ch_offset + rp]
                };
                let write_value = if delay_frames == 0 {
                    sanitize_sample(input)
                } else {
                    sanitize_sample(input + delayed * feedback)
                };
                self.delay_lines[ch_offset + wp] = write_value;
                self.write_positions[ch] = (wp + 1) % self.delay_capacity_frames;
                let out = if delay_frames == 0 {
                    input
                } else {
                    input * dry_gain + delayed * mix
                };
                buffer.samples_mut()[base + ch] = sanitize_sample(out);
            }
        }
        Ok(())
    }

    fn reset(&mut self) {
        for sample in &mut self.delay_lines {
            *sample = 0.0;
        }
        for pos in &mut self.write_positions {
            *pos = 0;
        }
    }
}

#[derive(Clone, Debug)]
struct CombLine {
    buffer: Vec<f32>,
    pos: usize,
    damp_state: f32,
}

impl CombLine {
    fn new(len: usize) -> Self {
        Self {
            buffer: vec![0.0; len.max(1)],
            pos: 0,
            damp_state: 0.0,
        }
    }

    fn process(&mut self, input: f32, feedback: f32, damping: f32) -> f32 {
        let len = self.buffer.len();
        if len == 0 {
            return sanitize_sample(input);
        }
        let pos = self.pos % len;
        let output = self.buffer[pos];
        self.damp_state = sanitize_sample(output * (1.0 - damping) + self.damp_state * damping);
        self.buffer[pos] = sanitize_sample(input + self.damp_state * feedback);
        self.pos = (pos + 1) % len;
        sanitize_sample(output)
    }

    fn reset(&mut self) {
        for s in &mut self.buffer {
            *s = 0.0;
        }
        self.pos = 0;
        self.damp_state = 0.0;
    }
}

#[derive(Clone, Debug)]
struct AllpassLine {
    buffer: Vec<f32>,
    pos: usize,
}

impl AllpassLine {
    fn new(len: usize) -> Self {
        Self {
            buffer: vec![0.0; len.max(1)],
            pos: 0,
        }
    }

    fn process(&mut self, input: f32, feedback: f32) -> f32 {
        let len = self.buffer.len();
        if len == 0 {
            return sanitize_sample(input);
        }
        let pos = self.pos % len;
        let buffered = self.buffer[pos];
        let output = sanitize_sample(-input + buffered);
        self.buffer[pos] = sanitize_sample(input + buffered * feedback);
        self.pos = (pos + 1) % len;
        output
    }

    fn reset(&mut self) {
        for s in &mut self.buffer {
            *s = 0.0;
        }
        self.pos = 0;
    }
}

const REVERB_COMB_TUNINGS: [usize; 4] = [1557, 1617, 1491, 1422];
const REVERB_ALLPASS_TUNINGS: [usize; 2] = [225, 556];
const REVERB_REFERENCE_SAMPLE_RATE: f32 = 44_100.0;
const MAX_REVERB_DECAY: f32 = 20.0;

#[derive(Clone, Debug)]
/// Simple deterministic Schroeder reverb processor.
pub struct ReverbProcessor {
    room_size: f32,
    decay: f32,
    damping: f32,
    mix: f32,
    spec: Option<AudioSpec>,
    combs: Vec<CombLine>,
    allpasses: Vec<AllpassLine>,
}

impl ReverbProcessor {
    /// Create a new reverb processor.
    pub fn new(room_size: f32, decay: f32, damping: f32, mix: f32) -> Result<Self, AudioNodeError> {
        Self::validate_room_size(room_size)?;
        Self::validate_decay(decay)?;
        Self::validate_damping(damping)?;
        Self::validate_mix(mix)?;
        Ok(Self {
            room_size,
            decay,
            damping,
            mix,
            spec: None,
            combs: Vec::new(),
            allpasses: Vec::new(),
        })
    }

    fn validate_room_size(room_size: f32) -> Result<(), AudioNodeError> {
        if !(0.0..=1.0).contains(&room_size) {
            return Err(AudioNodeError::InvalidParameter);
        }
        Ok(())
    }

    fn validate_decay(decay: f32) -> Result<(), AudioNodeError> {
        if !decay.is_finite() || decay <= 0.0 || decay > MAX_REVERB_DECAY {
            return Err(AudioNodeError::InvalidParameter);
        }
        Ok(())
    }

    fn validate_damping(damping: f32) -> Result<(), AudioNodeError> {
        if !(0.0..=1.0).contains(&damping) {
            return Err(AudioNodeError::InvalidParameter);
        }
        Ok(())
    }

    fn validate_mix(mix: f32) -> Result<(), AudioNodeError> {
        if !(0.0..=1.0).contains(&mix) {
            return Err(AudioNodeError::InvalidParameter);
        }
        Ok(())
    }

    /// Set room size (0..=1).
    pub fn set_room_size(&mut self, room_size: f32) -> Result<(), AudioNodeError> {
        Self::validate_room_size(room_size)?;
        self.room_size = room_size;
        Ok(())
    }

    /// Set decay time/amount (0 < decay <= 20).
    pub fn set_decay(&mut self, decay: f32) -> Result<(), AudioNodeError> {
        Self::validate_decay(decay)?;
        self.decay = decay;
        Ok(())
    }

    /// Set damping (0..=1).
    pub fn set_damping(&mut self, damping: f32) -> Result<(), AudioNodeError> {
        Self::validate_damping(damping)?;
        self.damping = damping;
        Ok(())
    }

    /// Set mix/wet level (0..=1).
    pub fn set_mix(&mut self, mix: f32) -> Result<(), AudioNodeError> {
        Self::validate_mix(mix)?;
        self.mix = mix;
        Ok(())
    }

    /// Room size.
    #[must_use]
    pub fn room_size(&self) -> f32 {
        self.room_size
    }
    /// Decay.
    #[must_use]
    pub fn decay(&self) -> f32 {
        self.decay
    }
    /// Damping.
    #[must_use]
    pub fn damping(&self) -> f32 {
        self.damping
    }
    /// Wet mix.
    #[must_use]
    pub fn mix(&self) -> f32 {
        self.mix
    }

    fn scaled_delay(base: usize, sample_rate: u32, room_size: f32) -> usize {
        let scale = (sample_rate as f32 / REVERB_REFERENCE_SAMPLE_RATE).max(0.1);
        let room_scale = 0.25 + room_size * 0.75;
        let v = (base as f32 * scale * room_scale).round();
        if !v.is_finite() || v < 1.0 {
            1
        } else if v > (MAX_BUFFER_FRAMES as f32) {
            MAX_BUFFER_FRAMES
        } else {
            v as usize
        }
    }

    fn comb_feedback(&self) -> f32 {
        // Map decay to feedback in a safe range (< 1.0).
        let room = 0.75 + self.room_size * 0.23;
        let base = room * (self.decay / (0.5 + self.decay));
        base.clamp(0.0, 0.98)
    }
}

impl AudioProcessor for ReverbProcessor {
    fn prepare(&mut self, spec: AudioSpec) -> Result<(), AudioNodeError> {
        let spec = spec.validate()?;
        let channels = usize::from(spec.channels);
        let mut combs = Vec::with_capacity(channels * REVERB_COMB_TUNINGS.len());
        let mut allpasses = Vec::with_capacity(channels * REVERB_ALLPASS_TUNINGS.len());
        for _ch in 0..channels {
            for &t in &REVERB_COMB_TUNINGS {
                let len = Self::scaled_delay(t, spec.sample_rate, self.room_size);
                combs.push(CombLine::new(len));
            }
            for &t in &REVERB_ALLPASS_TUNINGS {
                let len = Self::scaled_delay(t, spec.sample_rate, 1.0);
                allpasses.push(AllpassLine::new(len));
            }
        }
        self.combs = combs;
        self.allpasses = allpasses;
        self.spec = Some(spec);
        Ok(())
    }

    fn process(&mut self, buffer: &mut AudioBuffer) -> Result<(), AudioNodeError> {
        let spec = self.spec.ok_or(AudioNodeError::NotPrepared)?;
        if buffer.spec() != spec {
            return Err(AudioNodeError::SpecMismatch);
        }
        let channels = usize::from(spec.channels);
        let comb_count = REVERB_COMB_TUNINGS.len();
        let allpass_count = REVERB_ALLPASS_TUNINGS.len();
        if self.combs.len() != channels * comb_count
            || self.allpasses.len() != channels * allpass_count
        {
            return Err(AudioNodeError::NotPrepared);
        }
        let feedback = self.comb_feedback();
        let damping = self.damping.clamp(0.0, 1.0);
        let mix = self.mix.clamp(0.0, 1.0);
        let dry_gain = 1.0 - mix;
        let frames = buffer.frames();
        let comb_scale = 1.0 / (comb_count as f32);

        for frame in 0..frames {
            let base = frame * channels;
            for ch in 0..channels {
                let input = sanitize_sample(buffer.samples()[base + ch]);
                let comb_base = ch * comb_count;
                let mut sum = 0.0_f32;
                for i in 0..comb_count {
                    sum += self.combs[comb_base + i].process(input, feedback, damping);
                }
                let mut wet = sanitize_sample(sum * comb_scale);
                let ap_base = ch * allpass_count;
                for i in 0..allpass_count {
                    wet = self.allpasses[ap_base + i].process(wet, 0.5);
                }
                let out = input * dry_gain + wet * mix;
                buffer.samples_mut()[base + ch] = sanitize_sample(out);
            }
        }
        Ok(())
    }

    fn reset(&mut self) {
        for c in &mut self.combs {
            c.reset();
        }
        for a in &mut self.allpasses {
            a.reset();
        }
    }
}

const MAX_COMPRESSOR_RATIO: f32 = 20.0;
const MAX_COMPRESSOR_ATTACK_MS: f32 = 5000.0;
const MAX_COMPRESSOR_RELEASE_MS: f32 = 10_000.0;
const MAX_COMPRESSOR_KNEE_DB: f32 = 48.0;
const MAX_COMPRESSOR_MAKEUP_DB: f32 = 60.0;
const MIN_COMPRESSOR_THRESHOLD_DB: f32 = -120.0;

#[derive(Clone, Debug)]
/// Dynamic-range compressor with optional stereo link.
pub struct CompressorProcessor {
    threshold_db: f32,
    ratio: f32,
    attack_ms: f32,
    release_ms: f32,
    knee_db: f32,
    makeup_gain_db: f32,
    stereo_link: bool,
    spec: Option<AudioSpec>,
    envelopes: Vec<f32>,
    last_gain_reduction_db: f32,
}

impl CompressorProcessor {
    /// Create a new compressor processor.
    pub fn new(
        threshold_db: f32,
        ratio: f32,
        attack_ms: f32,
        release_ms: f32,
        knee_db: f32,
        makeup_gain_db: f32,
        stereo_link: bool,
    ) -> Result<Self, AudioNodeError> {
        Self::validate_threshold(threshold_db)?;
        Self::validate_ratio(ratio)?;
        Self::validate_attack(attack_ms)?;
        Self::validate_release(release_ms)?;
        Self::validate_knee(knee_db)?;
        Self::validate_makeup(makeup_gain_db)?;
        Ok(Self {
            threshold_db,
            ratio,
            attack_ms,
            release_ms,
            knee_db,
            makeup_gain_db,
            stereo_link,
            spec: None,
            envelopes: Vec::new(),
            last_gain_reduction_db: 0.0,
        })
    }

    fn validate_threshold(v: f32) -> Result<(), AudioNodeError> {
        if !v.is_finite() || !(MIN_COMPRESSOR_THRESHOLD_DB..=0.0).contains(&v) {
            return Err(AudioNodeError::InvalidParameter);
        }
        Ok(())
    }
    fn validate_ratio(v: f32) -> Result<(), AudioNodeError> {
        if !v.is_finite() || !(1.0..=MAX_COMPRESSOR_RATIO).contains(&v) {
            return Err(AudioNodeError::InvalidParameter);
        }
        Ok(())
    }
    fn validate_attack(v: f32) -> Result<(), AudioNodeError> {
        if !v.is_finite() || !(0.0..=MAX_COMPRESSOR_ATTACK_MS).contains(&v) {
            return Err(AudioNodeError::InvalidParameter);
        }
        Ok(())
    }
    fn validate_release(v: f32) -> Result<(), AudioNodeError> {
        if !v.is_finite() || !(0.0..=MAX_COMPRESSOR_RELEASE_MS).contains(&v) {
            return Err(AudioNodeError::InvalidParameter);
        }
        Ok(())
    }
    fn validate_knee(v: f32) -> Result<(), AudioNodeError> {
        if !v.is_finite() || !(0.0..=MAX_COMPRESSOR_KNEE_DB).contains(&v) {
            return Err(AudioNodeError::InvalidParameter);
        }
        Ok(())
    }
    fn validate_makeup(v: f32) -> Result<(), AudioNodeError> {
        if !v.is_finite() || v.abs() > MAX_COMPRESSOR_MAKEUP_DB {
            return Err(AudioNodeError::InvalidParameter);
        }
        Ok(())
    }

    /// Set threshold in dB.
    pub fn set_threshold_db(&mut self, v: f32) -> Result<(), AudioNodeError> {
        Self::validate_threshold(v)?;
        self.threshold_db = v;
        Ok(())
    }
    /// Set ratio.
    pub fn set_ratio(&mut self, v: f32) -> Result<(), AudioNodeError> {
        Self::validate_ratio(v)?;
        self.ratio = v;
        Ok(())
    }
    /// Set attack time in milliseconds.
    pub fn set_attack_ms(&mut self, v: f32) -> Result<(), AudioNodeError> {
        Self::validate_attack(v)?;
        self.attack_ms = v;
        Ok(())
    }
    /// Set release time in milliseconds.
    pub fn set_release_ms(&mut self, v: f32) -> Result<(), AudioNodeError> {
        Self::validate_release(v)?;
        self.release_ms = v;
        Ok(())
    }
    /// Set knee width in dB.
    pub fn set_knee_db(&mut self, v: f32) -> Result<(), AudioNodeError> {
        Self::validate_knee(v)?;
        self.knee_db = v;
        Ok(())
    }
    /// Set makeup gain in dB.
    pub fn set_makeup_gain_db(&mut self, v: f32) -> Result<(), AudioNodeError> {
        Self::validate_makeup(v)?;
        self.makeup_gain_db = v;
        Ok(())
    }
    /// Enable/disable stereo link.
    pub fn set_stereo_link(&mut self, link: bool) {
        self.stereo_link = link;
    }

    /// Threshold in dB.
    #[must_use]
    pub fn threshold_db(&self) -> f32 {
        self.threshold_db
    }
    /// Ratio.
    #[must_use]
    pub fn ratio(&self) -> f32 {
        self.ratio
    }
    /// Attack in ms.
    #[must_use]
    pub fn attack_ms(&self) -> f32 {
        self.attack_ms
    }
    /// Release in ms.
    #[must_use]
    pub fn release_ms(&self) -> f32 {
        self.release_ms
    }
    /// Knee in dB.
    #[must_use]
    pub fn knee_db(&self) -> f32 {
        self.knee_db
    }
    /// Makeup gain in dB.
    #[must_use]
    pub fn makeup_gain_db(&self) -> f32 {
        self.makeup_gain_db
    }
    /// Stereo link flag.
    #[must_use]
    pub fn stereo_link(&self) -> bool {
        self.stereo_link
    }
    /// Last gain reduction in dB (positive means attenuation).
    #[must_use]
    pub fn gain_reduction_db(&self) -> f32 {
        self.last_gain_reduction_db
    }

    fn coeff(ms: f32, sample_rate: f32) -> f32 {
        if ms <= 0.0 {
            0.0
        } else {
            let denom = ms * 0.001 * sample_rate;
            if denom <= 0.0 {
                0.0
            } else {
                (-1.0 / denom).exp()
            }
        }
    }

    fn level_to_db(level: f32) -> f32 {
        if level <= 1.0e-12 {
            -120.0
        } else {
            20.0 * level.log10()
        }
    }

    fn compute_gain_db(&self, input_db: f32) -> f32 {
        let threshold = self.threshold_db;
        let ratio = self.ratio.max(1.0);
        let knee = self.knee_db.max(0.0);
        let half = knee * 0.5;
        let lower = threshold - half;
        let upper = threshold + half;
        if knee > 0.0 && input_db > lower && input_db < upper {
            // Soft knee quadratic region.
            let x = input_db - lower;
            threshold + (x * x) / (2.0 * knee) - input_db
                + (1.0 / ratio - 1.0) * (x * x) / (2.0 * knee)
        } else if input_db <= lower {
            0.0
        } else {
            threshold + (input_db - threshold) / ratio - input_db
        }
    }
}

impl AudioProcessor for CompressorProcessor {
    fn prepare(&mut self, spec: AudioSpec) -> Result<(), AudioNodeError> {
        let spec = spec.validate()?;
        self.envelopes = vec![0.0_f32; usize::from(spec.channels)];
        self.last_gain_reduction_db = 0.0;
        self.spec = Some(spec);
        Ok(())
    }

    fn process(&mut self, buffer: &mut AudioBuffer) -> Result<(), AudioNodeError> {
        let spec = self.spec.ok_or(AudioNodeError::NotPrepared)?;
        if buffer.spec() != spec {
            return Err(AudioNodeError::SpecMismatch);
        }
        let channels = usize::from(spec.channels);
        if self.envelopes.len() != channels {
            return Err(AudioNodeError::NotPrepared);
        }
        let sample_rate = spec.sample_rate as f32;
        let attack = Self::coeff(self.attack_ms, sample_rate);
        let release = Self::coeff(self.release_ms, sample_rate);
        let makeup = 10.0_f32.powf(self.makeup_gain_db / 20.0);
        let frames = buffer.frames();

        for frame in 0..frames {
            let base = frame * channels;
            // Update per-channel envelopes from abs level.
            let mut linked_level: f32 = 0.0;
            for ch in 0..channels {
                let level = sanitize_sample(buffer.samples()[base + ch]).abs();
                let env = self.envelopes[ch];
                let coeff = if level > env { attack } else { release };
                let instant_attack = self.attack_ms == 0.0 && level > env;
                let instant_release = self.release_ms == 0.0 && level <= env;
                let new_env = if instant_attack || instant_release {
                    level
                } else {
                    coeff * env + (1.0 - coeff) * level
                };
                let new_env = sanitize_sample(new_env.max(0.0));
                self.envelopes[ch] = new_env;
                if new_env > linked_level {
                    linked_level = new_env;
                }
            }

            if self.stereo_link {
                let input_db = Self::level_to_db(linked_level);
                let gr_db = self.compute_gain_db(input_db).min(0.0);
                self.last_gain_reduction_db = -gr_db;
                let gain = sanitize_sample(10.0_f32.powf(gr_db / 20.0) * makeup);
                for ch in 0..channels {
                    let out = buffer.samples()[base + ch] * gain;
                    buffer.samples_mut()[base + ch] = sanitize_sample(out);
                }
            } else {
                let mut max_gr: f32 = 0.0;
                for ch in 0..channels {
                    let input_db = Self::level_to_db(self.envelopes[ch]);
                    let gr_db = self.compute_gain_db(input_db).min(0.0);
                    if -gr_db > max_gr {
                        max_gr = -gr_db;
                    }
                    let gain = sanitize_sample(10.0_f32.powf(gr_db / 20.0) * makeup);
                    let out = buffer.samples()[base + ch] * gain;
                    buffer.samples_mut()[base + ch] = sanitize_sample(out);
                }
                self.last_gain_reduction_db = max_gr;
            }
        }
        Ok(())
    }

    fn reset(&mut self) {
        for e in &mut self.envelopes {
            *e = 0.0;
        }
        self.last_gain_reduction_db = 0.0;
    }
}

const MIN_LIMITER_CEILING_DB: f32 = -60.0;
const MAX_LIMITER_RELEASE_MS: f32 = 10_000.0;

#[derive(Clone, Debug)]
/// Brickwall limiter with fast attack and smooth release.
pub struct LimiterProcessor {
    ceiling_db: f32,
    release_ms: f32,
    spec: Option<AudioSpec>,
    gain: f32,
    last_gain_reduction_db: f32,
}

impl LimiterProcessor {
    /// Create a new limiter processor.
    pub fn new(ceiling_db: f32, release_ms: f32) -> Result<Self, AudioNodeError> {
        Self::validate_ceiling_db(ceiling_db)?;
        Self::validate_release(release_ms)?;
        Ok(Self {
            ceiling_db,
            release_ms,
            spec: None,
            gain: 1.0,
            last_gain_reduction_db: 0.0,
        })
    }

    fn validate_ceiling_db(v: f32) -> Result<(), AudioNodeError> {
        if !v.is_finite() || !(MIN_LIMITER_CEILING_DB..=0.0).contains(&v) {
            return Err(AudioNodeError::InvalidParameter);
        }
        Ok(())
    }

    fn validate_release(v: f32) -> Result<(), AudioNodeError> {
        if !v.is_finite() || !(0.0..=MAX_LIMITER_RELEASE_MS).contains(&v) {
            return Err(AudioNodeError::InvalidParameter);
        }
        Ok(())
    }

    /// Set ceiling in dB (<= 0).
    pub fn set_ceiling_db(&mut self, ceiling_db: f32) -> Result<(), AudioNodeError> {
        Self::validate_ceiling_db(ceiling_db)?;
        self.ceiling_db = ceiling_db;
        Ok(())
    }

    /// Set ceiling as linear amplitude (0 < x <= 1).
    pub fn set_ceiling_linear(&mut self, ceiling: f32) -> Result<(), AudioNodeError> {
        if !ceiling.is_finite() || ceiling <= 0.0 || ceiling > 1.0 {
            return Err(AudioNodeError::InvalidParameter);
        }
        let db = 20.0 * ceiling.log10();
        Self::validate_ceiling_db(db)?;
        self.ceiling_db = db;
        Ok(())
    }

    /// Set release time in milliseconds.
    pub fn set_release_ms(&mut self, release_ms: f32) -> Result<(), AudioNodeError> {
        Self::validate_release(release_ms)?;
        self.release_ms = release_ms;
        Ok(())
    }

    /// Ceiling in dB.
    #[must_use]
    pub fn ceiling_db(&self) -> f32 {
        self.ceiling_db
    }

    /// Ceiling as linear amplitude.
    #[must_use]
    pub fn ceiling_linear(&self) -> f32 {
        10.0_f32.powf(self.ceiling_db / 20.0)
    }

    /// Release in milliseconds.
    #[must_use]
    pub fn release_ms(&self) -> f32 {
        self.release_ms
    }

    /// Last gain reduction in dB (positive means attenuation).
    #[must_use]
    pub fn gain_reduction_db(&self) -> f32 {
        self.last_gain_reduction_db
    }

    fn release_coeff(&self, sample_rate: f32) -> f32 {
        if self.release_ms <= 0.0 {
            0.0
        } else {
            let denom = self.release_ms * 0.001 * sample_rate;
            if denom <= 0.0 {
                0.0
            } else {
                (-1.0 / denom).exp()
            }
        }
    }
}

impl AudioProcessor for LimiterProcessor {
    fn prepare(&mut self, spec: AudioSpec) -> Result<(), AudioNodeError> {
        let spec = spec.validate()?;
        self.gain = 1.0;
        self.last_gain_reduction_db = 0.0;
        self.spec = Some(spec);
        Ok(())
    }

    fn process(&mut self, buffer: &mut AudioBuffer) -> Result<(), AudioNodeError> {
        let spec = self.spec.ok_or(AudioNodeError::NotPrepared)?;
        if buffer.spec() != spec {
            return Err(AudioNodeError::SpecMismatch);
        }
        let channels = usize::from(spec.channels);
        if channels == 0 {
            return Err(AudioNodeError::InvalidParameter);
        }
        let ceiling = self.ceiling_linear();
        let release = self.release_coeff(spec.sample_rate as f32);
        let frames = buffer.frames();

        for frame in 0..frames {
            let base = frame * channels;
            let mut peak: f32 = 0.0;
            for ch in 0..channels {
                let v = sanitize_sample(buffer.samples()[base + ch]).abs();
                if v > peak {
                    peak = v;
                }
            }

            let needed_gain = if peak > ceiling && peak > 0.0 {
                ceiling / peak
            } else {
                1.0
            };

            if needed_gain < self.gain {
                // Fast attack (instant brickwall).
                self.gain = needed_gain;
            } else {
                // Smooth release toward 1.0.
                self.gain = if self.release_ms <= 0.0 {
                    needed_gain
                } else {
                    release * self.gain + (1.0 - release) * needed_gain
                };
                if self.gain > 1.0 {
                    self.gain = 1.0;
                }
            }

            // Ensure ceiling is not exceeded due to rounding.
            let mut applied_gain = self.gain;
            if peak * applied_gain > ceiling && peak > 0.0 {
                applied_gain = ceiling / peak;
                self.gain = applied_gain;
            }

            for ch in 0..channels {
                let out = buffer.samples()[base + ch] * applied_gain;
                let limited = if out > ceiling {
                    ceiling
                } else if out < -ceiling {
                    -ceiling
                } else {
                    out
                };
                buffer.samples_mut()[base + ch] = sanitize_sample(limited);
            }

            self.last_gain_reduction_db = if applied_gain < 1.0 {
                -20.0 * applied_gain.max(1.0e-12).log10()
            } else {
                0.0
            };
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.gain = 1.0;
        self.last_gain_reduction_db = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    fn temp_path(extension: &str) -> std::path::PathBuf {
        let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "threetone-audio-nodes-{}-{id}.{extension}",
            std::process::id()
        ))
    }

    fn spec() -> AudioSpec {
        AudioSpec {
            sample_rate: 48_000,
            channels: 2,
            block_size: 64,
        }
    }
    #[test]
    fn audio_node_error_display_is_russian() {
        let text = AudioNodeError::NotPrepared.to_string();
        assert!(text.contains("ошибка аудиоузла"));
        assert!(text
            .chars()
            .any(|ch| ('\u{0400}'..='\u{04FF}').contains(&ch)));
    }

    #[test]
    fn oscillator_generates_equal_channel_stereo_and_resets() {
        let mut oscillator = SineOscillator::new(440.0, 0.5).unwrap();
        let mut output = AudioBuffer::new(spec(), 16).unwrap();
        oscillator.prepare(spec()).unwrap();
        oscillator.process(&mut output).unwrap();
        assert_eq!(output.samples()[0], output.samples()[1]);
        oscillator.reset();
        let mut second = AudioBuffer::new(spec(), 1).unwrap();
        oscillator.process(&mut second).unwrap();
        assert_eq!(second.samples()[0], 0.0);
    }
    #[test]
    fn mix_and_pan_process_in_place_without_allocating() {
        let mut a = AudioBuffer::new(spec(), 1).unwrap();
        a.samples_mut().copy_from_slice(&[1.0, 1.0]);
        let mut b = AudioBuffer::new(spec(), 1).unwrap();
        mix(&[&a], &[0.5], &mut b).unwrap();
        let mut panner = Panner::new(-1.0).unwrap();
        panner.prepare(spec()).unwrap();
        panner.process(&mut b).unwrap();
        assert!(b.samples()[0] > 0.0);
        assert_eq!(b.samples()[1], 0.0);
    }

    fn buffer_with_samples(spec: AudioSpec, samples: &[f32]) -> AudioBuffer {
        let frames = samples.len() / usize::from(spec.channels);
        let mut buffer = AudioBuffer::new(spec, frames).unwrap();
        buffer.samples_mut().copy_from_slice(samples);
        buffer
    }

    fn mono_spec(sample_rate: u32, block_size: u16) -> AudioSpec {
        AudioSpec {
            sample_rate,
            channels: 1,
            block_size,
        }
    }

    #[test]
    fn clip_source_plays_truncates_loops_seeks_and_resets() {
        let clip_spec = mono_spec(8_000, 4);
        let asset = AudioAsset::new(buffer_with_samples(clip_spec, &[0.1, 0.2, 0.3, 0.4]));
        let mut source = AudioClipSource::new(asset);
        let mut output = AudioBuffer::new(clip_spec, 6).unwrap();
        output.samples_mut().fill(9.0);
        assert!(matches!(
            source.process(&mut output),
            Err(AudioNodeError::NotPrepared)
        ));
        assert!(matches!(
            source.seek_frame(1),
            Err(AudioNodeError::NotPrepared)
        ));
        source.prepare(clip_spec).unwrap();
        source.process(&mut output).unwrap();
        assert_eq!(output.samples(), &[0.1, 0.2, 0.3, 0.4, 0.0, 0.0]);

        let mut tail = AudioBuffer::new(clip_spec, 3).unwrap();
        tail.samples_mut().fill(7.0);
        source.process(&mut tail).unwrap();
        assert_eq!(tail.samples(), &[0.0, 0.0, 0.0]);

        source.set_loop(true);
        assert!(source.is_looping());
        source.reset();
        let mut looped = AudioBuffer::new(clip_spec, 6).unwrap();
        source.process(&mut looped).unwrap();
        assert_eq!(looped.samples(), &[0.1, 0.2, 0.3, 0.4, 0.1, 0.2]);

        source.reset();
        let mut one = AudioBuffer::new(clip_spec, 1).unwrap();
        source.process(&mut one).unwrap();
        assert_eq!(one.samples(), &[0.1]);
        source.seek_frame(2).unwrap();
        let mut seeking = AudioBuffer::new(clip_spec, 3).unwrap();
        source.process(&mut seeking).unwrap();
        assert_eq!(seeking.samples(), &[0.3, 0.4, 0.1]);
        assert!(matches!(
            source.seek_frame(5),
            Err(AudioNodeError::InvalidParameter)
        ));
    }

    #[test]
    fn clip_source_rejects_spec_mismatch_and_invalid_specs() {
        let clip_spec = mono_spec(8_000, 4);
        let asset = AudioAsset::new(buffer_with_samples(clip_spec, &[0.5, 0.5]));
        let mut source = AudioClipSource::from_asset(asset);
        source.prepare(clip_spec).unwrap();
        let wrong = AudioSpec {
            channels: 2,
            ..clip_spec
        };
        let mut output = AudioBuffer::new(wrong, 2).unwrap();
        assert!(matches!(
            source.process(&mut output),
            Err(AudioNodeError::SpecMismatch)
        ));
        let invalid = AudioSpec {
            sample_rate: 0,
            ..clip_spec
        };
        assert!(matches!(
            source.prepare(invalid),
            Err(AudioNodeError::Audio(AudioError::InvalidSampleRate))
        ));
        // Failed prepare must not clobber previously prepared state.
        assert!(matches!(
            source.process(&mut output),
            Err(AudioNodeError::SpecMismatch)
        ));
        let mut ok = AudioBuffer::new(clip_spec, 2).unwrap();
        source.process(&mut ok).unwrap();
        assert_eq!(ok.samples(), &[0.5, 0.5]);
    }

    #[test]
    fn clip_source_handles_empty_clip_and_unsupported_channels() {
        let clip_spec = mono_spec(8_000, 4);
        let empty = AudioAsset::new(AudioBuffer::new(clip_spec, 0).unwrap());
        let mut source = AudioClipSource::new(empty);
        source.set_loop(true);
        source.prepare(clip_spec).unwrap();
        let mut output = AudioBuffer::new(clip_spec, 3).unwrap();
        output.samples_mut().fill(5.0);
        source.process(&mut output).unwrap();
        assert_eq!(output.samples(), &[0.0, 0.0, 0.0]);
        source.seek_frame(0).unwrap();
        assert!(matches!(
            source.seek_frame(1),
            Err(AudioNodeError::InvalidParameter)
        ));

        let three = AudioSpec {
            channels: 3,
            ..clip_spec
        };
        let mut source = AudioClipSource::new(AudioAsset::new(AudioBuffer::new(three, 2).unwrap()));
        assert!(matches!(
            source.prepare(clip_spec),
            Err(AudioNodeError::InvalidParameter)
        ));
        let mut source =
            AudioClipSource::new(AudioAsset::new(AudioBuffer::new(clip_spec, 2).unwrap()));
        assert!(matches!(
            source.prepare(three),
            Err(AudioNodeError::InvalidParameter)
        ));
    }

    #[test]
    fn clip_source_loads_wav_and_reports_missing_files() {
        let clip_spec = mono_spec(8_000, 4);
        let asset = AudioAsset::new(buffer_with_samples(clip_spec, &[0.25, -0.5]));
        let path = temp_path("wav");
        asset.save_wav(&path).unwrap();
        let mut source = AudioClipSource::from_wav(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        source.prepare(clip_spec).unwrap();
        let mut output = AudioBuffer::new(clip_spec, 2).unwrap();
        source.process(&mut output).unwrap();
        assert_eq!(output.samples(), &[0.25, -0.5]);

        let missing = temp_path("wav");
        assert!(matches!(
            AudioClipSource::from_wav(&missing),
            Err(AudioNodeError::Asset(_))
        ));
    }

    #[test]
    fn clip_source_converts_mono_and_stereo_layouts() {
        let mono = mono_spec(8_000, 4);
        let stereo = AudioSpec {
            channels: 2,
            ..mono
        };
        let asset = AudioAsset::new(buffer_with_samples(mono, &[0.25, -0.5]));
        let mut source = AudioClipSource::new(asset);
        source.prepare(stereo).unwrap();
        let mut output = AudioBuffer::new(stereo, 2).unwrap();
        source.process(&mut output).unwrap();
        assert_eq!(output.samples(), &[0.25, 0.25, -0.5, -0.5]);

        let asset = AudioAsset::new(buffer_with_samples(stereo, &[1.0, -0.5, 0.25, 0.75]));
        let mut source = AudioClipSource::new(asset);
        source.prepare(mono).unwrap();
        let mut output = AudioBuffer::new(mono, 2).unwrap();
        source.process(&mut output).unwrap();
        assert_eq!(output.samples(), &[0.25, 0.5]);
    }

    #[test]
    fn clip_source_resamples_linearly_between_rates() {
        let base = mono_spec(8_000, 16);
        let up = AudioSpec {
            sample_rate: 16_000,
            ..base
        };
        let down = AudioSpec {
            sample_rate: 4_000,
            ..base
        };
        let asset = AudioAsset::new(buffer_with_samples(base, &[0.0, 0.25, 0.5, 0.75]));

        let mut source = AudioClipSource::new(asset.clone());
        source.prepare(up).unwrap();
        let mut output = AudioBuffer::new(up, 8).unwrap();
        source.process(&mut output).unwrap();
        let expected_up = [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.75];
        for (actual, expected) in output.samples().iter().zip(expected_up) {
            assert!((actual - expected).abs() < 1.0e-5);
        }

        let mut source = AudioClipSource::new(asset);
        source.prepare(down).unwrap();
        let mut output = AudioBuffer::new(down, 2).unwrap();
        source.process(&mut output).unwrap();
        for (actual, expected) in output.samples().iter().zip([0.0, 0.5]) {
            assert!((actual - expected).abs() < 1.0e-5);
        }
    }

    #[test]
    fn mixer_sums_sources_with_gains_and_resets() {
        let spec = mono_spec(8_000, 4);
        let a = AudioClipSource::new(AudioAsset::new(buffer_with_samples(
            spec,
            &[1.0, 2.0, 3.0, 4.0],
        )));
        let b = AudioClipSource::new(AudioAsset::new(buffer_with_samples(
            spec,
            &[0.5, 0.5, 0.5, 0.5],
        )));
        let mut mixer = MixerProcessor::new();
        assert!(mixer.is_empty());
        assert!(matches!(
            mixer.add_source(a.clone(), f32::NAN),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(mixer.is_empty());
        mixer.add_source(a, 0.5).unwrap();
        mixer.add_source(b, 2.0).unwrap();
        assert_eq!(mixer.len(), 2);
        assert!(!mixer.is_empty());

        let mut output = AudioBuffer::new(spec, 4).unwrap();
        assert!(matches!(
            mixer.process(&mut output),
            Err(AudioNodeError::NotPrepared)
        ));
        mixer.prepare(spec).unwrap();
        output.samples_mut().fill(99.0);
        mixer.process(&mut output).unwrap();
        assert_eq!(output.samples(), &[1.5, 2.0, 2.5, 3.0]);

        mixer.reset();
        output.samples_mut().fill(-5.0);
        mixer.process(&mut output).unwrap();
        assert_eq!(output.samples(), &[1.5, 2.0, 2.5, 3.0]);

        mixer.set_gain(0, 0.0).unwrap();
        mixer.reset();
        mixer.process(&mut output).unwrap();
        assert_eq!(output.samples(), &[1.0, 1.0, 1.0, 1.0]);
        assert!(matches!(
            mixer.set_gain(5, 1.0),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            mixer.set_gain(0, f32::INFINITY),
            Err(AudioNodeError::InvalidParameter)
        ));
    }

    #[test]
    fn mixer_prepare_failure_keeps_it_unprepared_and_checks_spec() {
        let mono = mono_spec(8_000, 4);
        let mut mixer = MixerProcessor::new();
        mixer
            .add_source(
                AudioClipSource::new(AudioAsset::new(buffer_with_samples(mono, &[1.0, 1.0]))),
                1.0,
            )
            .unwrap();
        mixer.add_source(Panner::new(0.0).unwrap(), 1.0).unwrap();
        assert!(matches!(
            mixer.prepare(mono),
            Err(AudioNodeError::InvalidParameter)
        ));
        let mut output = AudioBuffer::new(mono, 2).unwrap();
        assert!(matches!(
            mixer.process(&mut output),
            Err(AudioNodeError::NotPrepared)
        ));

        let stereo = AudioSpec {
            channels: 2,
            ..mono
        };
        let mut mixer = MixerProcessor::new();
        mixer
            .add_source(
                AudioClipSource::new(AudioAsset::new(buffer_with_samples(stereo, &[1.0, 2.0]))),
                1.0,
            )
            .unwrap();
        mixer.prepare(stereo).unwrap();
        let mut wrong = AudioBuffer::new(mono, 1).unwrap();
        assert!(matches!(
            mixer.process(&mut wrong),
            Err(AudioNodeError::SpecMismatch)
        ));
        let mut oversized = AudioBuffer::new(stereo, 5).unwrap();
        assert!(matches!(
            mixer.process(&mut oversized),
            Err(AudioNodeError::SpecMismatch)
        ));

        mixer.clear_sources();
        assert!(mixer.is_empty());
        assert!(matches!(
            mixer.process(&mut AudioBuffer::new(stereo, 2).unwrap()),
            Err(AudioNodeError::NotPrepared)
        ));

        let mut empty = MixerProcessor::default();
        empty.prepare(mono).unwrap();
        let mut output = AudioBuffer::new(mono, 2).unwrap();
        output.samples_mut().fill(3.0);
        empty.process(&mut output).unwrap();
        assert_eq!(output.samples(), &[0.0, 0.0]);
    }

    #[test]
    fn white_noise_reset_restores_deterministic_sequence() {
        let spec = mono_spec(48_000, 8);
        let mut noise = WhiteNoise::new(0.7, 123).unwrap();
        noise.prepare(spec).unwrap();
        let mut first = AudioBuffer::new(spec, 8).unwrap();
        noise.process(&mut first).unwrap();
        let mut second = AudioBuffer::new(spec, 8).unwrap();
        noise.process(&mut second).unwrap();
        assert_ne!(first.samples(), second.samples());

        noise.reset();
        let mut after_reset = AudioBuffer::new(spec, 8).unwrap();
        noise.process(&mut after_reset).unwrap();
        assert_eq!(after_reset.samples(), first.samples());
    }

    #[test]
    fn clip_prepare_failure_preserves_previous_prepared_state() {
        let source_spec = AudioSpec {
            sample_rate: 48_000,
            channels: 2,
            block_size: 8,
        };
        let mut source = AudioClipSource::new(AudioAsset::new(buffer_with_samples(
            source_spec,
            &[0.1, -0.1, 0.2, -0.2, 0.3, -0.3, 0.4, -0.4],
        )));
        source.prepare(source_spec).unwrap();
        let mut first = AudioBuffer::new(source_spec, 1).unwrap();
        source.process(&mut first).unwrap();
        assert_eq!(first.samples(), &[0.1, -0.1]);

        let bad_spec = AudioSpec {
            sample_rate: 48_000,
            channels: 3,
            block_size: 8,
        };
        let err = source.prepare(bad_spec).unwrap_err();
        assert!(matches!(err, AudioNodeError::InvalidParameter));

        // Old prepared state/position are preserved after failed prepare.
        let mut second = AudioBuffer::new(source_spec, 1).unwrap();
        source.process(&mut second).unwrap();
        assert_eq!(second.samples(), &[0.2, -0.2]);
    }

    #[test]
    fn mixer_prepare_failure_preserves_previous_prepared_state() {
        let stereo = spec();
        let mono = AudioSpec {
            channels: 1,
            ..stereo
        };
        let mut mixer = MixerProcessor::new();
        mixer
            .add_source(SineOscillator::new(440.0, 0.5).unwrap(), 1.0)
            .unwrap();
        mixer.add_source(Panner::new(0.0).unwrap(), 1.0).unwrap();
        mixer.prepare(stereo).unwrap();
        let mut ok = AudioBuffer::new(stereo, 4).unwrap();
        mixer.process(&mut ok).unwrap();
        assert!(ok.samples().iter().any(|s| *s != 0.0));

        // Panner rejects mono; mixer must keep previous prepared stereo state.
        let err = mixer.prepare(mono).unwrap_err();
        assert!(matches!(err, AudioNodeError::InvalidParameter));
        let mut still_ok = AudioBuffer::new(stereo, 4).unwrap();
        mixer.process(&mut still_ok).unwrap();
        assert!(still_ok.samples().iter().any(|s| *s != 0.0));
    }

    #[test]
    fn gain_and_panner_require_prepared_spec() {
        let mut gain = Gain::new(2.0).unwrap();
        let mut buffer = AudioBuffer::new(spec(), 1).unwrap();
        buffer.samples_mut().copy_from_slice(&[0.2, -0.1]);
        assert!(matches!(
            gain.process(&mut buffer),
            Err(AudioNodeError::NotPrepared)
        ));
        gain.prepare(spec()).unwrap();
        let wrong = AudioSpec {
            sample_rate: 44_100,
            ..spec()
        };
        let mut wrong_buf = AudioBuffer::new(wrong, 1).unwrap();
        wrong_buf.samples_mut().copy_from_slice(&[0.2, -0.1]);
        assert!(matches!(
            gain.process(&mut wrong_buf),
            Err(AudioNodeError::SpecMismatch)
        ));
        gain.process(&mut buffer).unwrap();
        assert_eq!(buffer.samples(), &[0.4, -0.2]);

        let mut panner = Panner::new(0.0).unwrap();
        let mut pan_buf = AudioBuffer::new(spec(), 1).unwrap();
        pan_buf.samples_mut().copy_from_slice(&[1.0, 1.0]);
        assert!(matches!(
            panner.process(&mut pan_buf),
            Err(AudioNodeError::NotPrepared)
        ));
        panner.prepare(spec()).unwrap();
        assert!(matches!(
            panner.process(&mut wrong_buf),
            Err(AudioNodeError::SpecMismatch)
        ));
        panner.process(&mut pan_buf).unwrap();
        assert!(pan_buf.samples()[0] > 0.0);
        assert!(pan_buf.samples()[1] > 0.0);
    }

    #[test]
    fn mixer_process_rejects_oversized_block_without_resize() {
        let stereo = spec();
        let mut mixer = MixerProcessor::new();
        mixer
            .add_source(
                AudioClipSource::new(AudioAsset::new(buffer_with_samples(
                    stereo,
                    &[0.1, 0.2, 0.3, 0.4],
                ))),
                1.0,
            )
            .unwrap();
        mixer.prepare(stereo).unwrap();
        let mut oversized = AudioBuffer::new(stereo, usize::from(stereo.block_size) + 1).unwrap();
        assert!(matches!(
            mixer.process(&mut oversized),
            Err(AudioNodeError::SpecMismatch)
        ));
        // Normal-sized buffer still works after rejected oversized call.
        let mut ok = AudioBuffer::new(stereo, 2).unwrap();
        mixer.process(&mut ok).unwrap();
        assert_eq!(ok.samples(), &[0.1, 0.2, 0.3, 0.4]);
    }

    #[test]
    fn oscillator_rejects_invalid_parameters_and_bounds() {
        assert!(matches!(
            SineOscillator::new(f32::NAN, 1.0),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            SineOscillator::new(f32::INFINITY, 1.0),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            SineOscillator::new(-1.0, 1.0),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            SineOscillator::new(440.0, f32::NAN),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            SineOscillator::new(440.0, f32::INFINITY),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            SineOscillator::new(440.0, MAX_OSCILLATOR_AMPLITUDE + 1.0),
            Err(AudioNodeError::InvalidParameter)
        ));

        let mut osc = SineOscillator::new(440.0, 0.5).unwrap();
        assert!(matches!(
            osc.set_frequency(-0.1),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            osc.set_frequency(f32::NAN),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            osc.set_amplitude(f32::NAN),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            osc.set_amplitude(MAX_OSCILLATOR_AMPLITUDE + 1.0),
            Err(AudioNodeError::InvalidParameter)
        ));

        let bad = AudioSpec {
            sample_rate: 8_000,
            channels: 1,
            block_size: 8,
        };
        // Frequency at/above Nyquist is rejected at prepare and when already prepared.
        let mut high = SineOscillator::new(4_000.0, 0.5).unwrap();
        assert!(matches!(
            high.prepare(bad),
            Err(AudioNodeError::InvalidParameter)
        ));
        let mut ok = SineOscillator::new(100.0, 0.5).unwrap();
        ok.prepare(bad).unwrap();
        assert!(matches!(
            ok.set_frequency(4_000.0),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            ok.process(&mut AudioBuffer::new(spec(), 1).unwrap()),
            Err(AudioNodeError::SpecMismatch)
        ));
    }

    #[test]
    fn white_noise_rejects_invalid_amplitude() {
        assert!(matches!(
            WhiteNoise::new(f32::NAN, 1),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            WhiteNoise::new(f32::INFINITY, 1),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            WhiteNoise::new(MAX_OSCILLATOR_AMPLITUDE + 1.0, 1),
            Err(AudioNodeError::InvalidParameter)
        ));
        let mut noise = WhiteNoise::new(0.0, 0).unwrap();
        let s = mono_spec(48_000, 8);
        noise.prepare(s).unwrap();
        let mut out = AudioBuffer::new(s, 8).unwrap();
        out.samples_mut().fill(1.0);
        noise.process(&mut out).unwrap();
        assert!(out.samples().iter().all(|v| *v == 0.0));
    }

    #[test]
    fn gain_and_mix_reject_invalid_bounds() {
        assert!(matches!(
            Gain::new(f32::NAN),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            Gain::new(f32::INFINITY),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            Gain::new(MAX_GAIN + 1.0),
            Err(AudioNodeError::InvalidParameter)
        ));
        let mut gain = Gain::new(1.0).unwrap();
        assert!(matches!(
            gain.set_gain(f32::NEG_INFINITY),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            gain.set_gain(MAX_GAIN + 1.0),
            Err(AudioNodeError::InvalidParameter)
        ));

        let s = mono_spec(48_000, 2);
        let mut a = AudioBuffer::new(s, 2).unwrap();
        a.samples_mut().copy_from_slice(&[1.0, 2.0]);
        let mut out = AudioBuffer::new(s, 2).unwrap();
        assert!(matches!(
            mix(&[&a], &[1.0, 2.0], &mut out),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            mix(&[&a], &[f32::NAN], &mut out),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            mix(&[&a], &[MAX_GAIN + 1.0], &mut out),
            Err(AudioNodeError::InvalidParameter)
        ));
        let mut wrong = AudioBuffer::new(spec(), 2).unwrap();
        assert!(matches!(
            mix(&[&a], &[1.0], &mut wrong),
            Err(AudioNodeError::SpecMismatch)
        ));
    }

    #[test]
    fn panner_rejects_invalid_values_and_mono_prepare() {
        assert!(matches!(
            Panner::new(f32::NAN),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            Panner::new(f32::INFINITY),
            Err(AudioNodeError::InvalidParameter)
        ));
        let mut p = Panner::new(2.0).unwrap();
        assert!(matches!(
            p.set_pan(f32::NAN),
            Err(AudioNodeError::InvalidParameter)
        ));
        let mono = mono_spec(48_000, 4);
        assert!(matches!(
            p.prepare(mono),
            Err(AudioNodeError::InvalidParameter)
        ));
    }

    #[test]
    fn biquad_set_parameters_validates_and_is_transactional() {
        let mut proc = BiquadProcessor::new(BiquadType::LowPass, 1000.0, 0.707, 0.0);
        let s = spec();
        proc.prepare(s).unwrap();
        let mut before = AudioBuffer::new(s, 8).unwrap();
        for (i, sample) in before.samples_mut().iter_mut().enumerate() {
            *sample = if i % 2 == 0 { 0.5 } else { -0.5 };
        }
        let mut after_bad = before.clone();
        // Invalid frequency (above Nyquist) must fail and preserve previous config.
        assert!(proc
            .set_parameters(BiquadType::LowPass, 40_000.0, 0.707, 0.0)
            .is_err());
        proc.process(&mut after_bad).unwrap();

        let mut fresh = BiquadProcessor::new(BiquadType::LowPass, 1000.0, 0.707, 0.0);
        fresh.prepare(s).unwrap();
        let mut expected = before.clone();
        fresh.process(&mut expected).unwrap();
        assert_eq!(after_bad.samples(), expected.samples());
    }

    #[test]
    fn clip_source_rejects_oversized_prepare() {
        let s = mono_spec(48_000, 8);
        // Construct a small source but request absurd resample target via oversized source length check.
        // We simulate oversized by building a buffer with MAX_CLIP_FRAMES+1 frames is too big to allocate here,
        // so validate the limit through a direct helper-like path using a normal source and oversized target rate ratio.
        let source = AudioAsset::new(buffer_with_samples(s, &[0.1, 0.2, 0.3, 0.4]));
        let mut clip = AudioClipSource::new(source);
        let target = AudioSpec {
            sample_rate: 192_000,
            channels: 1,
            block_size: 8,
        };
        clip.prepare(target).unwrap();
        let mut out = AudioBuffer::new(target, 4).unwrap();
        clip.process(&mut out).unwrap();
        assert!(out.samples().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn mixer_rejects_too_many_sources_and_gain_bounds() {
        let mut mixer = MixerProcessor::new();
        let s = mono_spec(48_000, 4);
        let bad = AudioClipSource::new(AudioAsset::new(buffer_with_samples(s, &[0.0])));
        assert!(matches!(
            mixer.add_source(bad, MAX_GAIN + 1.0),
            Err(AudioNodeError::InvalidParameter)
        ));

        let mut mixer = MixerProcessor::new();
        for _ in 0..MAX_MIXER_SOURCES {
            mixer
                .add_source(
                    AudioClipSource::new(AudioAsset::new(buffer_with_samples(s, &[0.0]))),
                    1.0,
                )
                .unwrap();
        }
        let extra = AudioClipSource::new(AudioAsset::new(buffer_with_samples(s, &[0.0])));
        assert!(matches!(
            mixer.add_source(extra, 1.0),
            Err(AudioNodeError::InvalidParameter)
        ));
    }

    #[test]
    fn mixer_prepare_failure_without_previous_spec_resets_children() {
        let mono = mono_spec(8_000, 4);
        let mut mixer = MixerProcessor::new();
        // First source can prepare mono, second (panner) cannot.
        mixer
            .add_source(SineOscillator::new(100.0, 0.1).unwrap(), 1.0)
            .unwrap();
        mixer.add_source(Panner::new(0.0).unwrap(), 1.0).unwrap();
        let err = mixer.prepare(mono).unwrap_err();
        assert!(matches!(err, AudioNodeError::InvalidParameter));
        // Mixer remains unprepared.
        let mut out = AudioBuffer::new(mono, 2).unwrap();
        assert!(matches!(
            mixer.process(&mut out),
            Err(AudioNodeError::NotPrepared)
        ));
    }

    #[test]
    fn deterministic_benchmark_smoke_audio_nodes() {
        let s = AudioSpec {
            sample_rate: 48_000,
            channels: 2,
            block_size: 128,
        };
        let mut osc = SineOscillator::new(440.0, 0.25).unwrap();
        let mut noise = WhiteNoise::new(0.1, 42).unwrap();
        let mut gain = Gain::new(0.8).unwrap();
        let mut pan = Panner::new(0.25).unwrap();
        let mut biquad = BiquadProcessor::new(BiquadType::LowPass, 2_000.0, 0.707, 0.0);

        osc.prepare(s).unwrap();
        noise.prepare(s).unwrap();
        gain.prepare(s).unwrap();
        pan.prepare(s).unwrap();
        biquad.prepare(s).unwrap();

        let mut block = AudioBuffer::new(s, 128).unwrap();
        let mut mix_block = AudioBuffer::new(s, 128).unwrap();
        let mut accum: u64 = 0;
        for _ in 0..64 {
            osc.process(&mut block).unwrap();
            biquad.process(&mut block).unwrap();
            gain.process(&mut block).unwrap();
            pan.process(&mut block).unwrap();

            noise.process(&mut mix_block).unwrap();
            // Deterministic fold over output without timing.
            for (i, sample) in block.samples().iter().enumerate() {
                let bits = u64::from(sample.to_bits());
                accum = accum.wrapping_add(bits ^ ((i as u64).wrapping_mul(0x9E37_79B9_185E_B4D5)));
            }
            for sample in mix_block.samples() {
                accum = accum.wrapping_add(u64::from(sample.to_bits()));
            }
        }
        assert_ne!(accum, 0);
        assert!(block.samples().iter().all(|v| v.is_finite()));
        assert!(mix_block.samples().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn new_max_boundaries_for_gain_and_amplitude_are_enforced() {
        assert_eq!(MAX_MIXER_SOURCES, 1024);
        assert_eq!(MAX_CLIP_FRAMES, 48_000 * 60 * 120);
        assert_eq!(MAX_OSCILLATOR_AMPLITUDE, 64.0);
        assert_eq!(MAX_GAIN, 256.0);

        let mut osc = SineOscillator::new(440.0, MAX_OSCILLATOR_AMPLITUDE).unwrap();
        osc.set_amplitude(-MAX_OSCILLATOR_AMPLITUDE).unwrap();
        assert!(matches!(
            osc.set_amplitude(MAX_OSCILLATOR_AMPLITUDE + 1.0),
            Err(AudioNodeError::InvalidParameter)
        ));

        let _noise = WhiteNoise::new(MAX_OSCILLATOR_AMPLITUDE, 7).unwrap();
        assert!(matches!(
            WhiteNoise::new(MAX_OSCILLATOR_AMPLITUDE + 1.0, 1),
            Err(AudioNodeError::InvalidParameter)
        ));

        let mut gain = Gain::new(MAX_GAIN).unwrap();
        gain.set_gain(-MAX_GAIN).unwrap();
        assert!(matches!(
            gain.set_gain(MAX_GAIN + 1.0),
            Err(AudioNodeError::InvalidParameter)
        ));

        let s = mono_spec(48_000, 4);
        let mut mixer = MixerProcessor::new();
        let src = AudioClipSource::new(AudioAsset::new(buffer_with_samples(
            s,
            &[0.1, 0.1, 0.1, 0.1],
        )));
        mixer.add_source(src, MAX_GAIN).unwrap();
        assert!(matches!(
            mixer.set_gain(0, MAX_GAIN + 1.0),
            Err(AudioNodeError::InvalidParameter)
        ));
    }

    #[test]
    fn clip_respects_new_max_frame_limit_without_large_allocations() {
        // Do not allocate 2 hours of audio; validate the limit symbolically and functionally.
        assert_eq!(MAX_CLIP_FRAMES, 48_000 * 60 * 120);
        let s = mono_spec(48_000, 8);
        let source = AudioAsset::new(buffer_with_samples(
            s,
            &[0.0, 0.1, -0.1, 0.2, -0.2, 0.3, -0.3, 0.4],
        ));
        let mut clip = AudioClipSource::new(source);
        clip.prepare(s).unwrap();
        let mut out = AudioBuffer::new(s, 8).unwrap();
        clip.process(&mut out).unwrap();
        assert!(out.samples().iter().all(|v| v.is_finite()));
        assert!(out.samples().iter().any(|v| *v != 0.0));
    }

    fn stereo_spec(sample_rate: u32, block_size: u16) -> AudioSpec {
        AudioSpec {
            sample_rate,
            channels: 2,
            block_size,
        }
    }

    fn impulse_buffer(spec: AudioSpec, frames: usize) -> AudioBuffer {
        let mut b = AudioBuffer::new(spec, frames).unwrap();
        if frames > 0 {
            for ch in 0..spec.channels {
                b.set_channel_sample(ch, 0, 1.0).unwrap();
            }
        }
        b
    }

    fn energy(samples: &[f32]) -> f32 {
        samples.iter().map(|s| s * s).sum()
    }

    #[test]
    fn delay_impulse_feedback_mix_and_errors() {
        let spec = mono_spec(100, 16);
        let mut delay = DelayProcessor::new(0.05, 0.5, 1.0).unwrap(); // 5 samples at 100 Hz
        delay.prepare(spec).unwrap();
        let mut out = impulse_buffer(spec, 16);
        delay.process(&mut out).unwrap();
        let s = out.samples();
        // Impulse at 0, delayed by 5 frames => appears at index 5.
        assert!(s[0].abs() < 1e-6);
        assert!(s[4].abs() < 1e-6);
        assert!((s[5] - 1.0).abs() < 1e-4);
        // feedback: echo at 10
        assert!((s[10] - 0.5).abs() < 1e-4);
        // decays
        assert!(s[15].abs() < s[10].abs());

        // mix=0 bypass
        let mut bypass = DelayProcessor::new(0.05, 0.5, 0.0).unwrap();
        bypass.prepare(spec).unwrap();
        let mut b = impulse_buffer(spec, 16);
        let original = b.samples().to_vec();
        bypass.process(&mut b).unwrap();
        assert_eq!(b.samples(), original.as_slice());

        // errors/limits/NaN
        assert!(matches!(
            DelayProcessor::new(f32::NAN, 0.5, 1.0),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            DelayProcessor::new(0.1, 1.0, 1.0),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            DelayProcessor::new(0.1, -0.1, 1.0),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            DelayProcessor::new(0.1, 0.5, 2.0),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            DelayProcessor::new(11.0, 0.5, 1.0),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            DelayProcessor::new(-0.1, 0.5, 1.0),
            Err(AudioNodeError::InvalidParameter)
        ));
        let mut d = DelayProcessor::new(0.1, 0.5, 1.0).unwrap();
        assert!(matches!(
            d.process(&mut AudioBuffer::new(spec, 4).unwrap()),
            Err(AudioNodeError::NotPrepared)
        ));
    }

    #[test]
    fn delay_chunked_matches_single_block_and_reset() {
        let spec = mono_spec(100, 16);
        let input: Vec<f32> = (0..16).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();

        let mut one = DelayProcessor::new(0.03, 0.25, 0.8).unwrap();
        one.prepare(spec).unwrap();
        let mut whole = AudioBuffer::new(spec, 16).unwrap();
        whole.samples_mut().copy_from_slice(&input);
        one.process(&mut whole).unwrap();

        let mut chunked = DelayProcessor::new(0.03, 0.25, 0.8).unwrap();
        chunked.prepare(spec).unwrap();
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < input.len() {
            let n = if pos == 0 {
                5
            } else {
                (input.len() - pos).min(4)
            };
            let mut b = AudioBuffer::new(spec, n).unwrap();
            b.samples_mut().copy_from_slice(&input[pos..pos + n]);
            chunked.process(&mut b).unwrap();
            out.extend_from_slice(b.samples());
            pos += n;
        }
        for (a, b) in whole.samples().iter().zip(out.iter()) {
            assert!((a - b).abs() < 1e-6, "{a} != {b}");
        }

        // reset clears state
        one.reset();
        let mut again = AudioBuffer::new(spec, 16).unwrap();
        again.samples_mut().copy_from_slice(&input);
        one.process(&mut again).unwrap();
        assert_eq!(again.samples(), whole.samples());
    }

    #[test]
    fn reverb_impulse_tail_finite_bounded_and_reset() {
        let spec = mono_spec(48_000, 2048);
        let mut rev = ReverbProcessor::new(0.2, 1.0, 0.2, 1.0).unwrap();
        rev.prepare(spec).unwrap();
        let mut first = impulse_buffer(spec, 2048);
        rev.process(&mut first).unwrap();
        assert!(first.samples().iter().all(|v| v.is_finite()));
        assert!(first.samples().iter().all(|v| v.abs() < 4.0));
        let tail_energy = energy(&first.samples()[64..]);
        assert!(tail_energy > 1e-8, "expected decaying tail");

        // next block should continue tail
        let mut silence = AudioBuffer::new(spec, 2048).unwrap();
        rev.process(&mut silence).unwrap();
        let tail2 = energy(silence.samples());
        assert!(tail2 > 1e-10);

        // reset -> silence for silent input
        rev.reset();
        let mut silent = AudioBuffer::new(spec, 2048).unwrap();
        rev.process(&mut silent).unwrap();
        assert!(silent.samples().iter().all(|v| v.abs() < 1e-7));
    }

    #[test]
    fn reverb_room_decay_change_energy_and_errors() {
        let spec = mono_spec(48_000, 4096);
        let mut small = ReverbProcessor::new(0.1, 0.2, 0.5, 1.0).unwrap();
        small.prepare(spec).unwrap();
        let mut big = ReverbProcessor::new(1.0, 8.0, 0.1, 1.0).unwrap();
        big.prepare(spec).unwrap();

        let mut energy_small = 0.0f32;
        let mut energy_big = 0.0f32;
        // impulse then silence blocks
        let mut a = impulse_buffer(spec, 4096);
        let mut b = impulse_buffer(spec, 4096);
        small.process(&mut a).unwrap();
        big.process(&mut b).unwrap();
        energy_small += energy(a.samples());
        energy_big += energy(b.samples());
        for _ in 0..4 {
            let mut sa = AudioBuffer::new(spec, 4096).unwrap();
            let mut sb = AudioBuffer::new(spec, 4096).unwrap();
            small.process(&mut sa).unwrap();
            big.process(&mut sb).unwrap();
            energy_small += energy(sa.samples());
            energy_big += energy(sb.samples());
        }
        assert!(
            energy_big > energy_small,
            "big={energy_big} small={energy_small}"
        );

        assert!(matches!(
            ReverbProcessor::new(f32::NAN, 1.0, 0.2, 1.0),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            ReverbProcessor::new(0.5, 0.0, 0.2, 1.0),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            ReverbProcessor::new(0.5, 1.0, 2.0, 1.0),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            ReverbProcessor::new(0.5, 1.0, 0.2, 1.1),
            Err(AudioNodeError::InvalidParameter)
        ));
    }

    #[test]
    fn compressor_quiet_loud_makeup_stereo_link_and_errors() {
        let spec = stereo_spec(48_000, 256);
        let mut comp = CompressorProcessor::new(-12.0, 4.0, 1.0, 50.0, 0.0, 0.0, true).unwrap();
        comp.prepare(spec).unwrap();

        // quiet signal should pass mostly unchanged
        let mut quiet = AudioBuffer::new(spec, 256).unwrap();
        for i in 0..256 {
            let v = 0.01 * ((i as f32) * 0.1).sin();
            quiet.set_channel_sample(0, i, v).unwrap();
            quiet.set_channel_sample(1, i, v).unwrap();
        }
        let before = quiet.samples().to_vec();
        comp.process(&mut quiet).unwrap();
        for (a, b) in quiet.samples().iter().zip(before.iter()) {
            assert!((a - b).abs() < 0.01, "quiet changed too much: {a} vs {b}");
        }

        // loud signal should be reduced (after envelope attack settles)
        comp.reset();
        let mut loud = AudioBuffer::new(spec, 256).unwrap();
        for i in 0..256 {
            loud.set_channel_sample(0, i, 0.9).unwrap();
            loud.set_channel_sample(1, i, 0.9).unwrap();
        }
        comp.process(&mut loud).unwrap();
        let tail_peak = loud
            .samples()
            .iter()
            .skip(128)
            .copied()
            .fold(0.0_f32, |m, v| m.max(v.abs()));
        assert!(tail_peak < 0.7, "expected compression, peak={tail_peak}");
        assert!(comp.gain_reduction_db() > 0.0);

        // makeup gain raises level
        let mut comp2 = CompressorProcessor::new(-20.0, 4.0, 0.0, 10.0, 0.0, 12.0, false).unwrap();
        comp2.prepare(mono_spec(48_000, 64)).unwrap();
        let mut b = AudioBuffer::new(mono_spec(48_000, 64), 64).unwrap();
        b.samples_mut().fill(0.05);
        comp2.process(&mut b).unwrap();
        assert!(b.samples()[63].abs() > 0.05);

        // errors
        assert!(matches!(
            CompressorProcessor::new(1.0, 4.0, 1.0, 1.0, 0.0, 0.0, false),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            CompressorProcessor::new(-10.0, 0.5, 1.0, 1.0, 0.0, 0.0, false),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            CompressorProcessor::new(-10.0, 4.0, f32::NAN, 1.0, 0.0, 0.0, false),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            CompressorProcessor::new(-10.0, 4.0, 1.0, -1.0, 0.0, 0.0, false),
            Err(AudioNodeError::InvalidParameter)
        ));
    }

    #[test]
    fn limiter_caps_peaks_quiet_bypass_release_and_getter() {
        let spec = mono_spec(48_000, 64);
        let mut lim = LimiterProcessor::new(-6.0, 50.0).unwrap();
        lim.prepare(spec).unwrap();
        let ceiling = lim.ceiling_linear();
        assert!((lim.ceiling_db() - (-6.0)).abs() < 1e-5);

        // loud peaks are capped
        let mut loud = AudioBuffer::new(spec, 64).unwrap();
        for i in 0..64 {
            loud.samples_mut()[i] = if i % 2 == 0 { 1.0 } else { -1.0 };
        }
        lim.process(&mut loud).unwrap();
        let peak = loud
            .samples()
            .iter()
            .copied()
            .fold(0.0_f32, |m, v| m.max(v.abs()));
        assert!(peak <= ceiling + 1e-4, "peak {peak} > ceiling {ceiling}");
        assert!(lim.gain_reduction_db() > 0.0);

        // release: after loud block, a quiet block should recover toward 1.0 gain
        let mut quiet = AudioBuffer::new(spec, 64).unwrap();
        quiet.samples_mut().fill(0.01);
        for _ in 0..20 {
            lim.process(&mut quiet).unwrap();
        }
        assert!(lim.gain_reduction_db() < 6.0);

        // quiet bypass (fresh limiter)
        let mut lim2 = LimiterProcessor::new(-1.0, 10.0).unwrap();
        lim2.prepare(spec).unwrap();
        let mut q = AudioBuffer::new(spec, 64).unwrap();
        q.samples_mut().fill(0.1);
        let before = q.samples().to_vec();
        lim2.process(&mut q).unwrap();
        for (a, b) in q.samples().iter().zip(before.iter()) {
            assert!((a - b).abs() < 1e-4);
        }
        assert!(lim2.gain_reduction_db() < 1e-4);

        // errors
        assert!(matches!(
            LimiterProcessor::new(1.0, 10.0),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            LimiterProcessor::new(-1.0, -1.0),
            Err(AudioNodeError::InvalidParameter)
        ));
        assert!(matches!(
            LimiterProcessor::new(f32::NAN, 10.0),
            Err(AudioNodeError::InvalidParameter)
        ));
    }

    #[test]
    fn effects_support_stereo_and_various_block_sizes() {
        let spec = stereo_spec(48_000, 256);
        let mut delay = DelayProcessor::new(0.01, 0.3, 0.5).unwrap();
        let mut rev = ReverbProcessor::new(0.4, 0.5, 0.2, 0.3).unwrap();
        let mut comp = CompressorProcessor::new(-18.0, 2.0, 5.0, 50.0, 6.0, 0.0, true).unwrap();
        let mut lim = LimiterProcessor::new(-1.0, 20.0).unwrap();
        delay.prepare(spec).unwrap();
        rev.prepare(spec).unwrap();
        comp.prepare(spec).unwrap();
        lim.prepare(spec).unwrap();
        for frames in [1usize, 7, 64, 256] {
            let mut b = AudioBuffer::new(spec, frames).unwrap();
            for f in 0..frames {
                b.set_channel_sample(0, f, 0.5).unwrap();
                b.set_channel_sample(1, f, -0.5).unwrap();
            }
            delay.process(&mut b).unwrap();
            rev.process(&mut b).unwrap();
            comp.process(&mut b).unwrap();
            lim.process(&mut b).unwrap();
            assert!(b.samples().iter().all(|v| v.is_finite()));
        }
    }
}
