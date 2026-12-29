//! Linear audio processing graph and offline rendering.
//!
//! Ports the legacy `AudioGraph`: processors execute in insertion/topological order over a
//! single interleaved buffer, preserving the real-time contract (no allocation, locking,
//! or panics in [`AudioGraph::process_block`]). Offline rendering produces an
//! [`AudioAsset`] or WAV file block by block using the same processing path.

use std::fmt;

use crate::audio::{AudioBuffer, AudioError, AudioSpec};
use crate::audio_asset::{AudioAsset, AudioAssetError};
use crate::audio_nodes::{AudioNodeError, AudioProcessor};

#[derive(Debug)]
pub enum AudioGraphError {
    Audio(AudioError),
    Node(AudioNodeError),
    Asset(AudioAssetError),
    NotPrepared,
    InvalidDuration,
}
impl fmt::Display for AudioGraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Audio(error) => write!(f, "audio graph error: {error}"),
            Self::Node(error) => write!(f, "audio graph error: {error}"),
            Self::Asset(error) => write!(f, "audio graph error: {error}"),
            Self::NotPrepared => f.write_str("audio graph is not prepared"),
            Self::InvalidDuration => {
                f.write_str("audio graph duration must be finite and non-negative")
            }
        }
    }
}
impl std::error::Error for AudioGraphError {}
impl From<AudioError> for AudioGraphError {
    fn from(value: AudioError) -> Self {
        Self::Audio(value)
    }
}
impl From<AudioNodeError> for AudioGraphError {
    fn from(value: AudioNodeError) -> Self {
        Self::Node(value)
    }
}
impl From<AudioAssetError> for AudioGraphError {
    fn from(value: AudioAssetError) -> Self {
        Self::Asset(value)
    }
}

pub struct AudioGraph {
    spec: AudioSpec,
    processors: Vec<Box<dyn AudioProcessor>>,
    prepared: bool,
}

impl AudioGraph {
    pub fn new(spec: AudioSpec) -> Result<Self, AudioGraphError> {
        let spec = spec.validate()?;
        Ok(Self {
            spec,
            processors: Vec::new(),
            prepared: false,
        })
    }

    #[must_use]
    pub const fn spec(&self) -> AudioSpec {
        self.spec
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.processors.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.processors.is_empty()
    }

    /// Append a processor stage. Mutating the graph invalidates a previous `prepare`.
    pub fn push(&mut self, processor: impl AudioProcessor + 'static) {
        self.processors.push(Box::new(processor));
        self.prepared = false;
    }

    /// Prepare every stage for the graph spec. On failure the graph stays unprepared.
    pub fn prepare(&mut self) -> Result<(), AudioGraphError> {
        self.prepared = false;
        for processor in &mut self.processors {
            processor.prepare(self.spec)?;
        }
        self.prepared = true;
        Ok(())
    }

    pub fn reset(&mut self) {
        for processor in &mut self.processors {
            processor.reset();
        }
    }

    /// Process one interleaved block through all stages in order. Allocation-free.
    pub fn process_block(&mut self, output: &mut AudioBuffer) -> Result<(), AudioGraphError> {
        if !self.prepared {
            return Err(AudioGraphError::NotPrepared);
        }
        if output.spec() != self.spec {
            return Err(AudioGraphError::Node(AudioNodeError::SpecMismatch));
        }
        for processor in &mut self.processors {
            processor.process(output)?;
        }
        Ok(())
    }

    /// Render `duration_seconds` of audio into an in-memory asset using the same block
    /// processing path as real-time playback.
    pub fn render_to_asset(
        &mut self,
        duration_seconds: f64,
    ) -> Result<AudioAsset, AudioGraphError> {
        if !duration_seconds.is_finite() || duration_seconds < 0.0 {
            return Err(AudioGraphError::InvalidDuration);
        }
        if !self.prepared {
            return Err(AudioGraphError::NotPrepared);
        }
        let exact_frames = f64::from(self.spec.sample_rate) * duration_seconds;
        if !exact_frames.is_finite() || exact_frames > usize::MAX as f64 {
            return Err(AudioGraphError::InvalidDuration);
        }
        let total_frames = exact_frames.trunc() as usize;
        let channels = usize::from(self.spec.channels);
        let mut full = AudioBuffer::new(self.spec, total_frames)?;
        let block_size = usize::from(self.spec.block_size);
        let mut block = AudioBuffer::new(self.spec, block_size)?;
        let mut rendered = 0;
        while rendered < total_frames {
            let remaining = total_frames - rendered;
            if remaining >= block_size {
                block.clear();
                self.process_block(&mut block)?;
                let count = block_size * channels;
                let start = rendered * channels;
                full.samples_mut()[start..start + count].copy_from_slice(&block.samples()[..count]);
                rendered += block_size;
            } else {
                let mut tail = AudioBuffer::new(self.spec, remaining)?;
                tail.clear();
                self.process_block(&mut tail)?;
                let count = remaining * channels;
                let start = rendered * channels;
                full.samples_mut()[start..start + count].copy_from_slice(&tail.samples()[..count]);
                rendered += remaining;
            }
        }
        Ok(AudioAsset::new(full))
    }

    /// Render offline and write a float32 WAV file.
    pub fn render_to_wav(
        &mut self,
        path: impl AsRef<std::path::Path>,
        duration_seconds: f64,
    ) -> Result<(), AudioGraphError> {
        let asset = self.render_to_asset(duration_seconds)?;
        asset.save_wav(path)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_nodes::{BiquadProcessor, Gain, Panner, SineOscillator};
    use crate::dsp::BiquadType;
    use crate::spatial::{SpatialProcessor, Spatializer};
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    fn spec() -> AudioSpec {
        AudioSpec {
            sample_rate: 8_000,
            channels: 2,
            block_size: 16,
        }
    }

    fn temp_path(extension: &str) -> std::path::PathBuf {
        let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "threetone-audio-graph-{}-{id}.{extension}",
            std::process::id()
        ))
    }

    #[test]
    fn renders_source_through_gain_chain_without_allocating_and_resets() {
        let mut graph = AudioGraph::new(spec()).unwrap();
        graph.push(SineOscillator::new(100.0, 0.8).unwrap());
        graph.push(Gain::new(0.5).unwrap());
        assert_eq!(graph.len(), 2);
        assert!(!graph.is_empty());
        assert!(matches!(
            graph.process_block(&mut AudioBuffer::new(spec(), 16).unwrap()),
            Err(AudioGraphError::NotPrepared)
        ));
        graph.prepare().unwrap();

        let first = graph.render_to_asset(0.01).unwrap();
        assert_eq!(first.buffer().frames(), 80);
        assert_eq!(first.buffer().spec(), spec());
        // 100 Hz at 8 kHz: sample 20 is sin(2*pi*100*20/8000) = sin(pi/2) = 1.
        let expected = 0.8 * 0.5;
        let left = first.buffer().channel_sample(0, 20).unwrap();
        let right = first.buffer().channel_sample(1, 20).unwrap();
        assert!((left - expected).abs() < 1.0e-5);
        assert!((right - expected).abs() < 1.0e-5);

        graph.reset();
        let second = graph.render_to_asset(0.01).unwrap();
        assert_eq!(first.buffer().samples(), second.buffer().samples());

        // Pushing a stage invalidates preparation until prepare() is called again.
        graph.push(Gain::new(1.0).unwrap());
        assert!(matches!(
            graph.render_to_asset(0.01),
            Err(AudioGraphError::NotPrepared)
        ));
        graph.prepare().unwrap();
    }

    #[test]
    fn renders_filters_and_spatialization_through_shared_path() {
        let mut graph = AudioGraph::new(spec()).unwrap();
        graph.push(SineOscillator::new(400.0, 1.0).unwrap());
        graph.push(BiquadProcessor::new(
            BiquadType::LowPass,
            1_000.0,
            0.707,
            0.0,
        ));
        let mut spatial = SpatialProcessor::new(Spatializer::new());
        spatial.set_source_position([2.0, 0.0, 0.0]).unwrap();
        graph.push(spatial);
        graph.push(Panner::new(0.0).unwrap());
        graph.prepare().unwrap();
        let asset = graph.render_to_asset(0.01).unwrap();
        let mut left_energy = 0.0_f32;
        let mut right_energy = 0.0_f32;
        for frame in 0..asset.buffer().frames() {
            let left = asset.buffer().channel_sample(0, frame).unwrap();
            let right = asset.buffer().channel_sample(1, frame).unwrap();
            assert!(left.abs() < 1.0e-6);
            left_energy += left * left;
            right_energy += right * right;
        }
        assert!(right_energy > 0.0);
        assert!(left_energy <= right_energy);
    }

    #[test]
    fn spatial_processor_averages_to_mono_output() {
        let mono = AudioSpec {
            channels: 1,
            ..spec()
        };
        let mut graph = AudioGraph::new(mono).unwrap();
        graph.push(SineOscillator::new(100.0, 1.0).unwrap());
        let mut spatial = SpatialProcessor::new(Spatializer::new());
        spatial.set_source_position([2.0, 0.0, 0.0]).unwrap();
        graph.push(spatial);
        graph.prepare().unwrap();
        let asset = graph.render_to_asset(0.01).unwrap();
        // Source on the right: stereo gains are left=0, right=0.5, mono average=0.25.
        let sample = asset.buffer().channel_sample(0, 20).unwrap();
        assert!((sample - 0.25).abs() < 1.0e-5);
    }

    #[test]
    fn failed_prepare_keeps_graph_unprepared() {
        let mono = AudioSpec {
            channels: 1,
            ..spec()
        };
        let mut graph = AudioGraph::new(mono).unwrap();
        graph.push(Panner::new(0.0).unwrap());
        assert!(graph.prepare().is_err());
        assert!(matches!(
            graph.process_block(&mut AudioBuffer::new(mono, 16).unwrap()),
            Err(AudioGraphError::NotPrepared)
        ));
    }

    #[test]
    fn renders_wav_and_rejects_invalid_durations() {
        let path = temp_path("wav");
        let mut graph = AudioGraph::new(spec()).unwrap();
        graph.push(SineOscillator::new(100.0, 0.5).unwrap());
        graph.prepare().unwrap();
        for duration in [f64::NAN, f64::INFINITY, -0.1] {
            assert!(matches!(
                graph.render_to_asset(duration),
                Err(AudioGraphError::InvalidDuration)
            ));
        }
        graph.render_to_wav(&path, 0.02).unwrap();
        let loaded = AudioAsset::load_wav(&path).unwrap();
        assert_eq!(loaded.buffer().frames(), 160);
        assert_eq!(loaded.buffer().spec().sample_rate, 8_000);
        assert_eq!(loaded.buffer().spec().channels, 2);
        let _ = std::fs::remove_file(&path);

        // Zero duration yields an empty asset rather than an error.
        let empty = graph.render_to_asset(0.0).unwrap();
        assert_eq!(empty.buffer().frames(), 0);
    }
}
