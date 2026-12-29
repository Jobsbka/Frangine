//! Mono-to-stereo 3D spatialization with listener/source positions.
//!
//! Processing uses caller-owned [`AudioBuffer`]s and performs no allocation. Distance
//! attenuation follows an inverse model with a minimum distance clamp; stereo panning is
//! constant-power based on the source direction projected onto the listener's right
//! axis, and sources behind the listener are attenuated.

use std::fmt;

use crate::audio::{AudioBuffer, AudioError, AudioSpec};
use crate::audio_nodes::{AudioNodeError, AudioProcessor};

pub type Point3 = [f32; 3];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpatialError {
    InvalidPosition,
    InvalidOrientation,
    SpecMismatch,
}
impl fmt::Display for SpatialError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "spatial audio error: {self:?}")
    }
}
impl std::error::Error for SpatialError {}
impl From<AudioError> for SpatialError {
    fn from(_: AudioError) -> Self {
        Self::SpecMismatch
    }
}

fn is_finite_point(point: Point3) -> bool {
    point.iter().all(|value| value.is_finite())
}

fn dot(a: Point3, b: Point3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Point3, b: Point3) -> Point3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize(vector: Point3) -> Option<Point3> {
    let length = dot(vector, vector).sqrt();
    if !length.is_finite() || length <= 1.0e-6 {
        None
    } else {
        Some([vector[0] / length, vector[1] / length, vector[2] / length])
    }
}

/// Listener pose. Defaults to the origin facing `-Z` with `+Y` up and `+X` right.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpatialListener {
    position: Point3,
    forward: Point3,
    up: Point3,
    right: Point3,
}

impl Default for SpatialListener {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            forward: [0.0, 0.0, -1.0],
            up: [0.0, 1.0, 0.0],
            right: [1.0, 0.0, 0.0],
        }
    }
}

impl SpatialListener {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub const fn position(&self) -> Point3 {
        self.position
    }

    #[must_use]
    pub const fn forward(&self) -> Point3 {
        self.forward
    }

    #[must_use]
    pub const fn up(&self) -> Point3 {
        self.up
    }

    #[must_use]
    pub const fn right(&self) -> Point3 {
        self.right
    }

    pub fn set_position(&mut self, position: Point3) -> Result<(), SpatialError> {
        if !is_finite_point(position) {
            return Err(SpatialError::InvalidPosition);
        }
        self.position = position;
        Ok(())
    }

    /// Set the view orientation from forward/up vectors. Both are normalized and `up` is
    /// re-orthogonalized against forward. Fails without mutating on zero or parallel axes.
    pub fn set_orientation(&mut self, forward: Point3, up: Point3) -> Result<(), SpatialError> {
        if !is_finite_point(forward) || !is_finite_point(up) {
            return Err(SpatialError::InvalidOrientation);
        }
        let forward = normalize(forward).ok_or(SpatialError::InvalidOrientation)?;
        let up = normalize(up).ok_or(SpatialError::InvalidOrientation)?;
        let right = normalize(cross(forward, up)).ok_or(SpatialError::InvalidOrientation)?;
        let orthogonal_up =
            normalize(cross(right, forward)).ok_or(SpatialError::InvalidOrientation)?;
        self.forward = forward;
        self.up = orthogonal_up;
        self.right = right;
        Ok(())
    }
}

/// Final linear gains for one source/listener configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpatialGains {
    /// Gain applied to the left channel (includes pan, rear and distance attenuation).
    pub left: f32,
    /// Gain applied to the right channel (includes pan, rear and distance attenuation).
    pub right: f32,
    /// Distance attenuation only.
    pub distance_attenuation: f32,
    /// Right-projection pan in `-1..=1` before rear/distance attenuation.
    pub pan: f32,
}

/// Listener and source positions used to spatialize mono input into stereo output.
#[derive(Clone, Debug, PartialEq)]
pub struct Spatializer {
    listener: SpatialListener,
    source_position: Point3,
}

impl Default for Spatializer {
    fn default() -> Self {
        Self {
            listener: SpatialListener::default(),
            source_position: [0.0, 0.0, 0.0],
        }
    }
}

impl Spatializer {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub const fn listener(&self) -> &SpatialListener {
        &self.listener
    }

    #[must_use]
    pub const fn source_position(&self) -> Point3 {
        self.source_position
    }

    pub fn set_listener_position(&mut self, position: Point3) -> Result<(), SpatialError> {
        self.listener.set_position(position)
    }

    pub fn set_listener_orientation(
        &mut self,
        forward: Point3,
        up: Point3,
    ) -> Result<(), SpatialError> {
        self.listener.set_orientation(forward, up)
    }

    pub fn set_source_position(&mut self, position: Point3) -> Result<(), SpatialError> {
        if !is_finite_point(position) {
            return Err(SpatialError::InvalidPosition);
        }
        self.source_position = position;
        Ok(())
    }

    /// Compute current stereo and distance gains for the configured pose.
    #[must_use]
    pub fn gains(&self) -> SpatialGains {
        let relative = [
            self.source_position[0] - self.listener.position[0],
            self.source_position[1] - self.listener.position[1],
            self.source_position[2] - self.listener.position[2],
        ];
        let distance = dot(relative, relative).sqrt();
        let clamped_distance = distance.max(0.1);
        let distance_attenuation = 1.0 / (1.0 + clamped_distance * 0.5);
        let direction = if distance > 1.0e-6 {
            [
                relative[0] / distance,
                relative[1] / distance,
                relative[2] / distance,
            ]
        } else {
            [0.0, 0.0, 0.0]
        };
        let pan = dot(direction, self.listener.right).clamp(-1.0, 1.0);
        let behind = if dot(direction, self.listener.forward) < 0.0 {
            0.7
        } else {
            1.0
        };
        let angle = (pan + 1.0) * std::f32::consts::FRAC_PI_4;
        let scale = behind * distance_attenuation;
        SpatialGains {
            left: angle.cos() * scale,
            right: angle.sin() * scale,
            distance_attenuation,
            pan,
        }
    }

    /// Spatialize the first channel of `input` into a stereo `output` buffer. Both buffers
    /// must have the same frame count and sample rate; `output` must have two channels.
    /// No heap allocation occurs on this path.
    pub fn process_mono_to_stereo(
        &self,
        input: &AudioBuffer,
        output: &mut AudioBuffer,
    ) -> Result<(), SpatialError> {
        let input_spec = input.spec();
        let output_spec = output.spec();
        if output_spec.channels != 2
            || input.spec().channels == 0
            || input.frames() != output.frames()
            || input_spec.sample_rate != output_spec.sample_rate
        {
            return Err(SpatialError::SpecMismatch);
        }
        let gains = self.gains();
        let input_channels = usize::from(input_spec.channels);
        let input_samples = input.samples();
        let output_samples = output.samples_mut();
        for frame in 0..input.frames() {
            let sample = input_samples[frame * input_channels];
            output_samples[frame * 2] = sample * gains.left;
            output_samples[frame * 2 + 1] = sample * gains.right;
        }
        Ok(())
    }
}

/// In-place [`AudioProcessor`] wrapper: downmixes any interleaved input layout to mono,
/// spatializes it with the configured listener/source pose, and writes stereo (or averaged
/// mono when the output spec has one channel) without allocating during `process`.
pub struct SpatialProcessor {
    spatializer: Spatializer,
    spec: Option<AudioSpec>,
}

impl SpatialProcessor {
    #[must_use]
    pub fn new(spatializer: Spatializer) -> Self {
        Self {
            spatializer,
            spec: None,
        }
    }

    #[must_use]
    pub const fn spatializer(&self) -> &Spatializer {
        &self.spatializer
    }

    pub fn set_listener_position(&mut self, position: Point3) -> Result<(), SpatialError> {
        self.spatializer.set_listener_position(position)
    }

    pub fn set_listener_orientation(
        &mut self,
        forward: Point3,
        up: Point3,
    ) -> Result<(), SpatialError> {
        self.spatializer.set_listener_orientation(forward, up)
    }

    pub fn set_source_position(&mut self, position: Point3) -> Result<(), SpatialError> {
        self.spatializer.set_source_position(position)
    }
}

impl AudioProcessor for SpatialProcessor {
    fn prepare(&mut self, spec: AudioSpec) -> Result<(), AudioNodeError> {
        let spec = spec.validate()?;
        self.spec = Some(spec);
        Ok(())
    }

    fn process(&mut self, buffer: &mut AudioBuffer) -> Result<(), AudioNodeError> {
        let spec = self.spec.ok_or(AudioNodeError::NotPrepared)?;
        if buffer.spec() != spec {
            return Err(AudioNodeError::SpecMismatch);
        }
        let channels = usize::from(spec.channels);
        let gains = self.spatializer.gains();
        for row in buffer.samples_mut().chunks_exact_mut(channels) {
            let mono = row.iter().sum::<f32>() / channels as f32;
            if channels >= 2 {
                row[0] = mono * gains.left;
                row[1] = mono * gains.right;
                row[2..].fill(0.0);
            } else {
                row[0] = (mono * gains.left + mono * gains.right) * 0.5;
            }
        }
        Ok(())
    }

    fn reset(&mut self) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::AudioSpec;

    fn buffer(spec: AudioSpec, frames: usize) -> AudioBuffer {
        AudioBuffer::new(spec, frames).unwrap()
    }

    fn mono_spec() -> AudioSpec {
        AudioSpec {
            sample_rate: 48_000,
            channels: 1,
            block_size: 64,
        }
    }

    fn stereo_spec() -> AudioSpec {
        AudioSpec {
            sample_rate: 48_000,
            channels: 2,
            block_size: 64,
        }
    }

    fn close(left: f32, right: f32) -> bool {
        (left - right).abs() < 1.0e-5
    }

    #[test]
    fn centered_source_uses_constant_power_gains() {
        let spatializer = Spatializer::new();
        let gains = spatializer.gains();
        let attenuation = 1.0 / 1.05;
        assert!(close(gains.distance_attenuation, attenuation));
        assert!(close(gains.pan, 0.0));
        assert!(close(
            gains.left,
            std::f32::consts::FRAC_1_SQRT_2 * attenuation
        ));
        assert!(close(
            gains.right,
            std::f32::consts::FRAC_1_SQRT_2 * attenuation
        ));
    }

    #[test]
    fn source_on_right_pans_right_and_attenuates_with_distance() {
        let mut spatializer = Spatializer::new();
        spatializer.set_source_position([3.0, 0.0, 0.0]).unwrap();
        let gains = spatializer.gains();
        assert!(close(gains.distance_attenuation, 0.4));
        assert!(close(gains.pan, 1.0));
        assert!(close(gains.left, 0.0));
        assert!(close(gains.right, 0.4));
    }

    #[test]
    fn source_behind_listener_is_attenuated() {
        let mut spatializer = Spatializer::new();
        spatializer.set_source_position([0.0, 0.0, 1.0]).unwrap();
        let gains = spatializer.gains();
        let expected = std::f32::consts::FRAC_1_SQRT_2 * 0.7 / 1.5;
        assert!(close(gains.left, expected));
        assert!(close(gains.right, expected));
        assert!(close(gains.pan, 0.0));
    }

    #[test]
    fn listener_orientation_rotates_pan_axis() {
        let mut spatializer = Spatializer::new();
        spatializer.set_source_position([1.0, 0.0, 0.0]).unwrap();
        // Turn the listener to face +X with +Y up: right becomes +Z.
        spatializer
            .set_listener_orientation([1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
            .unwrap();
        let gains = spatializer.gains();
        assert!(close(gains.pan, 0.0));
        assert!(close(gains.left, gains.right));
        // A source at +Z is now on the listener's right.
        spatializer.set_source_position([0.0, 0.0, 2.0]).unwrap();
        let gains = spatializer.gains();
        assert!(close(gains.pan, 1.0));
        assert!(close(gains.left, 0.0));
    }

    #[test]
    fn invalid_pose_is_rejected_without_mutation() {
        let mut listener = SpatialListener::new();
        let original = listener;
        assert_eq!(
            listener.set_position([f32::NAN, 0.0, 0.0]),
            Err(SpatialError::InvalidPosition)
        );
        assert_eq!(
            listener.set_orientation([0.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            Err(SpatialError::InvalidOrientation)
        );
        assert_eq!(
            listener.set_orientation([0.0, 1.0, 0.0], [0.0, 2.0, 0.0]),
            Err(SpatialError::InvalidOrientation)
        );
        assert_eq!(listener, original);
        let mut spatializer = Spatializer::new();
        assert_eq!(
            spatializer.set_source_position([0.0, f32::INFINITY, 0.0]),
            Err(SpatialError::InvalidPosition)
        );
        assert_eq!(spatializer.source_position(), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn process_spatializes_samples_without_changing_other_channels() {
        let mut spatializer = Spatializer::new();
        spatializer.set_source_position([2.0, 0.0, 0.0]).unwrap();
        let mut input = buffer(mono_spec(), 3);
        for (index, sample) in input.samples_mut().iter_mut().enumerate() {
            *sample = [0.5, -0.25, 1.0][index];
        }
        let mut output = buffer(stereo_spec(), 3);
        spatializer
            .process_mono_to_stereo(&input, &mut output)
            .unwrap();
        let gains = spatializer.gains();
        for frame in 0..3 {
            let expected = input.channel_sample(0, frame).unwrap();
            assert!(close(
                output.channel_sample(0, frame).unwrap(),
                expected * gains.left
            ));
            assert!(close(
                output.channel_sample(1, frame).unwrap(),
                expected * gains.right
            ));
        }
    }

    #[test]
    fn process_rejects_mismatched_buffers() {
        let spatializer = Spatializer::new();
        let input = buffer(mono_spec(), 4);
        let mut short_output = buffer(stereo_spec(), 3);
        assert_eq!(
            spatializer.process_mono_to_stereo(&input, &mut short_output),
            Err(SpatialError::SpecMismatch)
        );
        let mut mono_output = buffer(mono_spec(), 4);
        assert_eq!(
            spatializer.process_mono_to_stereo(&input, &mut mono_output),
            Err(SpatialError::SpecMismatch)
        );
        let other_rate = AudioSpec {
            sample_rate: 44_100,
            ..stereo_spec()
        };
        let mut wrong_rate = buffer(other_rate, 4);
        assert_eq!(
            spatializer.process_mono_to_stereo(&input, &mut wrong_rate),
            Err(SpatialError::SpecMismatch)
        );
    }
}
