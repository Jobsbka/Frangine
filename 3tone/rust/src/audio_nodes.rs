//! Allocation-free core audio processors corresponding to the legacy audio nodes.

use crate::audio::{AudioBuffer, AudioError, AudioSpec};
use crate::dsp::{BiquadFilter, BiquadType, DspError};
use std::fmt;

#[derive(Debug)]
pub enum AudioNodeError {
    Audio(AudioError),
    Dsp(DspError),
    InvalidParameter,
    SpecMismatch,
    NotPrepared,
}
impl fmt::Display for AudioNodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "audio node error: {self:?}")
    }
}
impl std::error::Error for AudioNodeError {}
impl From<AudioError> for AudioNodeError {
    fn from(value: AudioError) -> Self {
        Self::Audio(value)
    }
}
impl From<DspError> for AudioNodeError {
    fn from(value: DspError) -> Self {
        Self::Dsp(value)
    }
}

pub trait AudioProcessor: Send {
    fn prepare(&mut self, spec: AudioSpec) -> Result<(), AudioNodeError>;
    fn process(&mut self, buffer: &mut AudioBuffer) -> Result<(), AudioNodeError>;
    fn reset(&mut self);
}

#[derive(Clone, Debug)]
pub struct SineOscillator {
    frequency: f32,
    amplitude: f32,
    phase: f64,
    prepared: Option<AudioSpec>,
}
impl SineOscillator {
    pub fn new(frequency: f32, amplitude: f32) -> Result<Self, AudioNodeError> {
        if !frequency.is_finite() || frequency < 0.0 || !amplitude.is_finite() {
            return Err(AudioNodeError::InvalidParameter);
        }
        Ok(Self {
            frequency,
            amplitude,
            phase: 0.0,
            prepared: None,
        })
    }
    pub fn set_frequency(&mut self, frequency: f32) -> Result<(), AudioNodeError> {
        if !frequency.is_finite()
            || frequency < 0.0
            || self
                .prepared
                .is_some_and(|spec| frequency >= spec.sample_rate as f32 / 2.0)
        {
            return Err(AudioNodeError::InvalidParameter);
        }
        self.frequency = frequency;
        Ok(())
    }
    pub fn set_amplitude(&mut self, amplitude: f32) -> Result<(), AudioNodeError> {
        if !amplitude.is_finite() {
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
        let channels = usize::from(spec.channels);
        for frame in 0..output.frames() {
            let sample = self.amplitude * self.phase.sin() as f32;
            let start = frame * channels;
            output.samples_mut()[start..start + channels].fill(sample);
            self.phase = (self.phase + increment).rem_euclid(std::f64::consts::TAU);
        }
        Ok(())
    }
    fn reset(&mut self) {
        self.phase = 0.0;
    }
}

#[derive(Clone, Debug)]
pub struct WhiteNoise {
    amplitude: f32,
    state: u64,
    prepared: Option<AudioSpec>,
}
impl WhiteNoise {
    pub fn new(amplitude: f32, seed: u64) -> Result<Self, AudioNodeError> {
        if !amplitude.is_finite() {
            return Err(AudioNodeError::InvalidParameter);
        }
        Ok(Self {
            amplitude,
            state: if seed == 0 {
                0x9e37_79b9_7f4a_7c15
            } else {
                seed
            },
            prepared: None,
        })
    }
    fn next_bipolar(&mut self) -> f32 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        let unit = (self.state >> 40) as f32 / ((1_u32 << 24) - 1) as f32;
        unit.mul_add(2.0, -1.0) * self.amplitude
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
    fn reset(&mut self) {}
}

#[derive(Clone, Copy, Debug)]
pub struct Gain {
    gain: f32,
}
impl Gain {
    pub fn new(gain: f32) -> Result<Self, AudioNodeError> {
        if !gain.is_finite() {
            return Err(AudioNodeError::InvalidParameter);
        }
        Ok(Self { gain })
    }
    pub fn set_gain(&mut self, gain: f32) -> Result<(), AudioNodeError> {
        if !gain.is_finite() {
            return Err(AudioNodeError::InvalidParameter);
        }
        self.gain = gain;
        Ok(())
    }
}
impl AudioProcessor for Gain {
    fn prepare(&mut self, spec: AudioSpec) -> Result<(), AudioNodeError> {
        spec.validate()?;
        Ok(())
    }
    fn process(&mut self, buffer: &mut AudioBuffer) -> Result<(), AudioNodeError> {
        for sample in buffer.samples_mut() {
            *sample *= self.gain;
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
    if inputs.len() != gains.len() || gains.iter().any(|gain| !gain.is_finite()) {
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
            *out += sample * gain;
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub struct Panner {
    pan: f32,
}
impl Panner {
    pub fn new(pan: f32) -> Result<Self, AudioNodeError> {
        if !pan.is_finite() {
            return Err(AudioNodeError::InvalidParameter);
        }
        Ok(Self {
            pan: pan.clamp(-1.0, 1.0),
        })
    }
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
        if spec.validate()?.channels < 2 {
            return Err(AudioNodeError::InvalidParameter);
        }
        Ok(())
    }
    fn process(&mut self, buffer: &mut AudioBuffer) -> Result<(), AudioNodeError> {
        let channels = usize::from(buffer.spec().channels);
        if channels < 2 {
            return Err(AudioNodeError::InvalidParameter);
        }
        let left = (0.5 * (1.0 - self.pan)).sqrt();
        let right = (0.5 * (1.0 + self.pan)).sqrt();
        for frame in 0..buffer.frames() {
            let idx = frame * channels;
            let samples = buffer.samples_mut();
            samples[idx] *= left;
            samples[idx + 1] *= right;
        }
        Ok(())
    }
    fn reset(&mut self) {}
}

pub struct BiquadProcessor {
    kind: BiquadType,
    frequency: f64,
    q: f64,
    gain_db: f64,
    spec: Option<AudioSpec>,
    filters: Vec<BiquadFilter>,
}
impl BiquadProcessor {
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
}
impl AudioProcessor for BiquadProcessor {
    fn prepare(&mut self, spec: AudioSpec) -> Result<(), AudioNodeError> {
        let spec = spec.validate()?;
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

#[cfg(test)]
mod tests {
    use super::*;
    fn spec() -> AudioSpec {
        AudioSpec {
            sample_rate: 48_000,
            channels: 2,
            block_size: 64,
        }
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
        Panner::new(-1.0).unwrap().process(&mut b).unwrap();
        assert!(b.samples()[0] > 0.0);
        assert_eq!(b.samples()[1], 0.0);
    }
}
