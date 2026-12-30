//! Linear audio processing graph and offline rendering.
//!
//! Ports the legacy `AudioGraph`: processors execute in insertion/topological order over a
//! single interleaved buffer, preserving the real-time contract (no allocation, locking,
//! or panics in [`AudioGraph::process_block`]). Offline rendering produces an
//! [`AudioAsset`] or WAV file block by block using the same processing path.

use std::fmt;
use std::path::Path;

use crate::audio::{AudioBuffer, AudioError, AudioSpec};
use crate::audio_asset::{AudioAsset, AudioAssetError};
use crate::audio_nodes::{
    AudioClipSource, AudioNodeError, AudioProcessor, BiquadProcessor, Gain, MixerProcessor, Panner,
    SineOscillator, WhiteNoise,
};
use crate::dsp::BiquadType;
use crate::json;
use crate::spatial::{SpatialError, SpatialProcessor, Spatializer};

#[derive(Debug)]
pub enum AudioGraphError {
    Audio(AudioError),
    Node(AudioNodeError),
    Asset(AudioAssetError),
    Spatial(SpatialError),
    Io(std::io::Error),
    UnsupportedSchema(u32),
    Serialization(String),
    Preset(String),
    NotPrepared,
    InvalidDuration,
}
impl fmt::Display for AudioGraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Audio(error) => write!(f, "ошибка аудиографа: {error}"),
            Self::Node(error) => write!(f, "ошибка аудиографа: {error}"),
            Self::Asset(error) => write!(f, "ошибка аудиографа: {error}"),
            Self::Spatial(error) => write!(f, "ошибка пространственного аудио в графе: {error}"),
            Self::Io(error) => write!(f, "ошибка ввода-вывода аудиографа: {error}"),
            Self::UnsupportedSchema(version) => {
                write!(f, "неподдерживаемая версия схемы аудиопресета: {version}")
            }
            Self::Serialization(message) => {
                write!(f, "ошибка сериализации аудиопресета: {message}")
            }
            Self::Preset(message) => write!(f, "некорректный аудиопресет: {message}"),
            Self::NotPrepared => f.write_str("аудиограф не подготовлен"),
            Self::InvalidDuration => {
                f.write_str("длительность аудиографа должна быть конечной и неотрицательной")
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
impl From<SpatialError> for AudioGraphError {
    fn from(value: SpatialError) -> Self {
        Self::Spatial(value)
    }
}
impl From<std::io::Error> for AudioGraphError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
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

/// Serialized description of one audio processing stage.
///
/// The mixer is deliberately one level deep: its sources are restricted to generator
/// stages ([`AudioSourceStage`]), so presets cannot nest mixers without bound.
#[derive(Clone, Debug, PartialEq)]
pub enum AudioStage {
    Sine {
        frequency: f32,
        amplitude: f32,
    },
    WhiteNoise {
        amplitude: f32,
        seed: u64,
    },
    Gain {
        gain: f32,
    },
    Panner {
        pan: f32,
    },
    Biquad {
        filter: BiquadType,
        frequency: f32,
        q: f32,
        gain_db: f32,
    },
    Spatial {
        listener_position: [f32; 3],
        listener_forward: [f32; 3],
        listener_up: [f32; 3],
        source_position: [f32; 3],
    },
    Clip {
        path: String,
        looping: bool,
    },
    Mixer {
        sources: Vec<AudioMixerSource>,
    },
}

/// Source stage accepted inside an [`AudioStage::Mixer`].
#[derive(Clone, Debug, PartialEq)]
pub enum AudioSourceStage {
    Sine { frequency: f32, amplitude: f32 },
    WhiteNoise { amplitude: f32, seed: u64 },
    Clip { path: String, looping: bool },
}

/// One mixer input with its own linear gain.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioMixerSource {
    pub stage: AudioSourceStage,
    pub gain: f32,
}

/// Versioned, serializable audio graph preset.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioPreset {
    pub spec: AudioSpec,
    pub stages: Vec<AudioStage>,
}

const PRESET_SCHEMA_VERSION: u64 = 1;
pub const MAX_AUDIO_PRESET_STAGES: usize = 256;
pub const MAX_AUDIO_MIXER_SOURCES: usize = 64;
pub const MAX_AUDIO_PRESET_PATH_LEN: usize = 1024;

impl AudioPreset {
    /// Serialize the preset as pretty-printed JSON with `schema_version: 1`.
    pub fn to_json(&self) -> Result<String, AudioGraphError> {
        let mut document = json::Value::object();
        insert_json(
            &mut document,
            "schema_version",
            number_json(PRESET_SCHEMA_VERSION as f64)?,
        )?;
        insert_json(&mut document, "spec", spec_to_json(self.spec)?)?;
        let stages = self
            .stages
            .iter()
            .map(stage_to_json)
            .collect::<Result<Vec<_>, _>>()?;
        insert_json(&mut document, "stages", json::Value::Array(stages))?;
        json::to_string_pretty(&document).map_err(json_error)
    }

    /// Parse and validate a preset from JSON. Unknown fields, missing fields, wrong types,
    /// non-finite numbers, and unsupported schema versions are rejected.
    pub fn from_json(text: &str) -> Result<Self, AudioGraphError> {
        let document = json::parse(text).map_err(json_error)?;
        expect_fields(&document, &["schema_version", "spec", "stages"], "preset")?;
        let version = u64_field(&document, "schema_version", "preset")?;
        if version != PRESET_SCHEMA_VERSION {
            return Err(AudioGraphError::UnsupportedSchema(
                u32::try_from(version).unwrap_or(u32::MAX),
            ));
        }
        let spec = spec_from_json(field(&document, "spec", "preset")?)?;
        let stage_values = field(&document, "stages", "preset")?
            .as_array()
            .ok_or_else(|| serialization_error("preset.stages: expected array"))?;
        if stage_values.len() > MAX_AUDIO_PRESET_STAGES {
            return Err(preset_error(format!(
                "preset.stages: too many stages ({} > {MAX_AUDIO_PRESET_STAGES})",
                stage_values.len()
            )));
        }
        let mut stages = Vec::with_capacity(stage_values.len());
        for (index, stage_value) in stage_values.iter().enumerate() {
            let context = format!("stages[{index}]");
            let stage = stage_from_json(stage_value, &context)?;
            validate_stage_values(&stage, &context)?;
            stages.push(stage);
        }
        Ok(Self { spec, stages })
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, AudioGraphError> {
        let text = std::fs::read_to_string(path)?;
        Self::from_json(&text)
    }

    pub fn to_file(&self, path: impl AsRef<Path>) -> Result<(), AudioGraphError> {
        let text = self.to_json()?;
        std::fs::write(path, text)?;
        Ok(())
    }

    /// Build and prepare an [`AudioGraph`] from the preset.
    ///
    /// Clip files are loaded here, not during serialization. Processor constructors,
    /// WAV loading, spatial pose validation, and `prepare` errors are returned without
    /// leaving a partially prepared graph.
    pub fn build(&self) -> Result<AudioGraph, AudioGraphError> {
        if self.stages.len() > MAX_AUDIO_PRESET_STAGES {
            return Err(preset_error(format!(
                "preset.stages: too many stages ({} > {MAX_AUDIO_PRESET_STAGES})",
                self.stages.len()
            )));
        }
        let mut graph = AudioGraph::new(self.spec)?;
        for (index, stage) in self.stages.iter().enumerate() {
            let context = format!("stages[{index}]");
            validate_stage_values(stage, &context)?;
            match stage {
                AudioStage::Sine {
                    frequency,
                    amplitude,
                } => {
                    graph.push(SineOscillator::new(*frequency, *amplitude)?);
                }
                AudioStage::WhiteNoise { amplitude, seed } => {
                    graph.push(WhiteNoise::new(*amplitude, *seed)?);
                }
                AudioStage::Gain { gain } => {
                    graph.push(Gain::new(*gain)?);
                }
                AudioStage::Panner { pan } => {
                    graph.push(Panner::new(*pan)?);
                }
                AudioStage::Biquad {
                    filter,
                    frequency,
                    q,
                    gain_db,
                } => {
                    graph.push(BiquadProcessor::new(
                        *filter,
                        f64::from(*frequency),
                        f64::from(*q),
                        f64::from(*gain_db),
                    ));
                }
                AudioStage::Spatial {
                    listener_position,
                    listener_forward,
                    listener_up,
                    source_position,
                } => {
                    let mut spatializer = Spatializer::new();
                    spatializer.set_listener_position(*listener_position)?;
                    spatializer.set_listener_orientation(*listener_forward, *listener_up)?;
                    spatializer.set_source_position(*source_position)?;
                    graph.push(SpatialProcessor::new(spatializer));
                }
                AudioStage::Clip { path, looping } => {
                    let mut clip = AudioClipSource::from_wav(path)?;
                    clip.set_loop(*looping);
                    graph.push(clip);
                }
                AudioStage::Mixer { sources } => {
                    let mut mixer = MixerProcessor::new();
                    for source in sources {
                        match &source.stage {
                            AudioSourceStage::Sine {
                                frequency,
                                amplitude,
                            } => {
                                mixer.add_source(
                                    SineOscillator::new(*frequency, *amplitude)?,
                                    source.gain,
                                )?;
                            }
                            AudioSourceStage::WhiteNoise { amplitude, seed } => {
                                mixer
                                    .add_source(WhiteNoise::new(*amplitude, *seed)?, source.gain)?;
                            }
                            AudioSourceStage::Clip { path, looping } => {
                                let mut clip = AudioClipSource::from_wav(path)?;
                                clip.set_loop(*looping);
                                mixer.add_source(clip, source.gain)?;
                            }
                        }
                    }
                    graph.push(mixer);
                }
            }
        }
        graph.prepare()?;
        Ok(graph)
    }
}

fn json_error(error: json::JsonError) -> AudioGraphError {
    AudioGraphError::Serialization(error.to_string())
}

fn serialization_error(message: impl Into<String>) -> AudioGraphError {
    AudioGraphError::Serialization(message.into())
}

fn preset_error(message: impl Into<String>) -> AudioGraphError {
    AudioGraphError::Preset(message.into())
}

fn insert_json(
    object: &mut json::Value,
    key: &str,
    value: json::Value,
) -> Result<(), AudioGraphError> {
    object.insert(key, value).map_err(json_error)
}

fn number_json(value: f64) -> Result<json::Value, AudioGraphError> {
    json::Value::number(value).map_err(json_error)
}

fn f32_json(value: f32) -> Result<json::Value, AudioGraphError> {
    number_json(f64::from(value))
}

fn point_json(point: [f32; 3]) -> Result<json::Value, AudioGraphError> {
    let values = point
        .iter()
        .map(|value| f32_json(*value))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(json::Value::Array(values))
}

fn biquad_type_name(filter: BiquadType) -> &'static str {
    match filter {
        BiquadType::LowPass => "low_pass",
        BiquadType::HighPass => "high_pass",
        BiquadType::BandPass => "band_pass",
        BiquadType::Notch => "notch",
        BiquadType::Peak => "peak",
        BiquadType::LowShelf => "low_shelf",
        BiquadType::HighShelf => "high_shelf",
    }
}

fn biquad_type_from_name(name: &str) -> Option<BiquadType> {
    match name {
        "low_pass" => Some(BiquadType::LowPass),
        "high_pass" => Some(BiquadType::HighPass),
        "band_pass" => Some(BiquadType::BandPass),
        "notch" => Some(BiquadType::Notch),
        "peak" => Some(BiquadType::Peak),
        "low_shelf" => Some(BiquadType::LowShelf),
        "high_shelf" => Some(BiquadType::HighShelf),
        _ => None,
    }
}

fn spec_to_json(spec: AudioSpec) -> Result<json::Value, AudioGraphError> {
    let mut object = json::Value::object();
    insert_json(
        &mut object,
        "sample_rate",
        number_json(f64::from(spec.sample_rate))?,
    )?;
    insert_json(
        &mut object,
        "channels",
        number_json(f64::from(spec.channels))?,
    )?;
    insert_json(
        &mut object,
        "block_size",
        number_json(f64::from(spec.block_size))?,
    )?;
    Ok(object)
}

fn spec_from_json(value: &json::Value) -> Result<AudioSpec, AudioGraphError> {
    expect_fields(value, &["sample_rate", "channels", "block_size"], "spec")?;
    let sample_rate = u32::try_from(u64_field(value, "sample_rate", "spec")?)
        .map_err(|_| serialization_error("spec.sample_rate out of range"))?;
    let channels = u16::try_from(u64_field(value, "channels", "spec")?)
        .map_err(|_| serialization_error("spec.channels out of range"))?;
    let block_size = u16::try_from(u64_field(value, "block_size", "spec")?)
        .map_err(|_| serialization_error("spec.block_size out of range"))?;
    let spec = AudioSpec {
        sample_rate,
        channels,
        block_size,
    };
    Ok(spec.validate()?)
}

fn write_sine_fields(
    object: &mut json::Value,
    frequency: f32,
    amplitude: f32,
) -> Result<(), AudioGraphError> {
    insert_json(object, "type", json::Value::string("sine"))?;
    insert_json(object, "frequency", f32_json(frequency)?)?;
    insert_json(object, "amplitude", f32_json(amplitude)?)
}

fn write_white_noise_fields(
    object: &mut json::Value,
    amplitude: f32,
    seed: u64,
) -> Result<(), AudioGraphError> {
    insert_json(object, "type", json::Value::string("white_noise"))?;
    insert_json(object, "amplitude", f32_json(amplitude)?)?;
    insert_json(object, "seed", number_json(seed as f64)?)
}

fn write_clip_fields(
    object: &mut json::Value,
    path: &str,
    looping: bool,
) -> Result<(), AudioGraphError> {
    insert_json(object, "type", json::Value::string("clip"))?;
    insert_json(object, "path", json::Value::string(path))?;
    insert_json(object, "looping", json::Value::Bool(looping))
}

fn source_stage_to_json(stage: &AudioSourceStage) -> Result<json::Value, AudioGraphError> {
    let mut object = json::Value::object();
    match stage {
        AudioSourceStage::Sine {
            frequency,
            amplitude,
        } => write_sine_fields(&mut object, *frequency, *amplitude)?,
        AudioSourceStage::WhiteNoise { amplitude, seed } => {
            write_white_noise_fields(&mut object, *amplitude, *seed)?;
        }
        AudioSourceStage::Clip { path, looping } => {
            write_clip_fields(&mut object, path, *looping)?;
        }
    }
    Ok(object)
}

fn mixer_source_to_json(source: &AudioMixerSource) -> Result<json::Value, AudioGraphError> {
    let mut object = source_stage_to_json(&source.stage)?;
    insert_json(&mut object, "gain", f32_json(source.gain)?)?;
    Ok(object)
}

fn stage_to_json(stage: &AudioStage) -> Result<json::Value, AudioGraphError> {
    let mut object = json::Value::object();
    match stage {
        AudioStage::Sine {
            frequency,
            amplitude,
        } => write_sine_fields(&mut object, *frequency, *amplitude)?,
        AudioStage::WhiteNoise { amplitude, seed } => {
            write_white_noise_fields(&mut object, *amplitude, *seed)?;
        }
        AudioStage::Gain { gain } => {
            insert_json(&mut object, "type", json::Value::string("gain"))?;
            insert_json(&mut object, "gain", f32_json(*gain)?)?;
        }
        AudioStage::Panner { pan } => {
            insert_json(&mut object, "type", json::Value::string("panner"))?;
            insert_json(&mut object, "pan", f32_json(*pan)?)?;
        }
        AudioStage::Biquad {
            filter,
            frequency,
            q,
            gain_db,
        } => {
            insert_json(&mut object, "type", json::Value::string("biquad"))?;
            insert_json(
                &mut object,
                "filter",
                json::Value::string(biquad_type_name(*filter)),
            )?;
            insert_json(&mut object, "frequency", f32_json(*frequency)?)?;
            insert_json(&mut object, "q", f32_json(*q)?)?;
            insert_json(&mut object, "gain_db", f32_json(*gain_db)?)?;
        }
        AudioStage::Spatial {
            listener_position,
            listener_forward,
            listener_up,
            source_position,
        } => {
            insert_json(&mut object, "type", json::Value::string("spatial"))?;
            insert_json(
                &mut object,
                "listener_position",
                point_json(*listener_position)?,
            )?;
            insert_json(
                &mut object,
                "listener_forward",
                point_json(*listener_forward)?,
            )?;
            insert_json(&mut object, "listener_up", point_json(*listener_up)?)?;
            insert_json(
                &mut object,
                "source_position",
                point_json(*source_position)?,
            )?;
        }
        AudioStage::Clip { path, looping } => {
            write_clip_fields(&mut object, path, *looping)?;
        }
        AudioStage::Mixer { sources } => {
            insert_json(&mut object, "type", json::Value::string("mixer"))?;
            let sources = sources
                .iter()
                .map(mixer_source_to_json)
                .collect::<Result<Vec<_>, _>>()?;
            insert_json(&mut object, "sources", json::Value::Array(sources))?;
        }
    }
    Ok(object)
}

fn expect_fields(
    value: &json::Value,
    fields: &[&str],
    context: &str,
) -> Result<(), AudioGraphError> {
    let entries = value
        .as_object()
        .ok_or_else(|| serialization_error(format!("{context}: expected object")))?;
    for (key, _) in entries {
        if !fields.contains(&key.as_str()) {
            return Err(serialization_error(format!(
                "{context}: unknown field {key}"
            )));
        }
    }
    for name in fields {
        if value.get(name).is_none() {
            return Err(serialization_error(format!(
                "{context}: missing field {name}"
            )));
        }
    }
    Ok(())
}

fn field<'a>(
    value: &'a json::Value,
    key: &str,
    context: &str,
) -> Result<&'a json::Value, AudioGraphError> {
    value
        .get(key)
        .ok_or_else(|| serialization_error(format!("{context}: missing field {key}")))
}

fn string_field<'a>(
    value: &'a json::Value,
    key: &str,
    context: &str,
) -> Result<&'a str, AudioGraphError> {
    field(value, key, context)?
        .as_str()
        .ok_or_else(|| serialization_error(format!("{context}.{key}: expected string")))
}

fn bool_field(value: &json::Value, key: &str, context: &str) -> Result<bool, AudioGraphError> {
    match field(value, key, context)? {
        json::Value::Bool(flag) => Ok(*flag),
        _ => Err(serialization_error(format!(
            "{context}.{key}: expected boolean"
        ))),
    }
}

fn u64_field(value: &json::Value, key: &str, context: &str) -> Result<u64, AudioGraphError> {
    field(value, key, context)?
        .as_u64()
        .ok_or_else(|| serialization_error(format!("{context}.{key}: expected integer")))
}

fn f32_from_json(value: &json::Value, context: &str) -> Result<f32, AudioGraphError> {
    let number = match value {
        json::Value::Number(number) => *number,
        _ => return Err(serialization_error(format!("{context}: expected number"))),
    };
    if !number.is_finite() {
        return Err(serialization_error(format!("{context}: non-finite number")));
    }
    let converted = number as f32;
    if !converted.is_finite() {
        return Err(serialization_error(format!(
            "{context}: number out of range"
        )));
    }
    Ok(converted)
}

fn f32_field(value: &json::Value, key: &str, context: &str) -> Result<f32, AudioGraphError> {
    let field_value = field(value, key, context)?;
    f32_from_json(field_value, &format!("{context}.{key}"))
}

fn point_field(value: &json::Value, key: &str, context: &str) -> Result<[f32; 3], AudioGraphError> {
    let point_context = format!("{context}.{key}");
    let array = field(value, key, context)?
        .as_array()
        .ok_or_else(|| serialization_error(format!("{point_context}: expected array")))?;
    if array.len() != 3 {
        return Err(serialization_error(format!(
            "{point_context}: expected array of 3 numbers"
        )));
    }
    Ok([
        f32_from_json(&array[0], &point_context)?,
        f32_from_json(&array[1], &point_context)?,
        f32_from_json(&array[2], &point_context)?,
    ])
}

fn mixer_source_from_json(
    value: &json::Value,
    context: &str,
) -> Result<AudioMixerSource, AudioGraphError> {
    if value.as_object().is_none() {
        return Err(serialization_error(format!("{context}: expected object")));
    }
    let kind = string_field(value, "type", context)?;
    match kind {
        "sine" => {
            expect_fields(value, &["type", "frequency", "amplitude", "gain"], context)?;
            Ok(AudioMixerSource {
                stage: AudioSourceStage::Sine {
                    frequency: f32_field(value, "frequency", context)?,
                    amplitude: f32_field(value, "amplitude", context)?,
                },
                gain: f32_field(value, "gain", context)?,
            })
        }
        "white_noise" => {
            expect_fields(value, &["type", "amplitude", "seed", "gain"], context)?;
            Ok(AudioMixerSource {
                stage: AudioSourceStage::WhiteNoise {
                    amplitude: f32_field(value, "amplitude", context)?,
                    seed: u64_field(value, "seed", context)?,
                },
                gain: f32_field(value, "gain", context)?,
            })
        }
        "clip" => {
            expect_fields(value, &["type", "path", "looping", "gain"], context)?;
            Ok(AudioMixerSource {
                stage: AudioSourceStage::Clip {
                    path: string_field(value, "path", context)?.to_owned(),
                    looping: bool_field(value, "looping", context)?,
                },
                gain: f32_field(value, "gain", context)?,
            })
        }
        "mixer" => Err(preset_error(format!(
            "{context}: nested mixers are not supported"
        ))),
        _ => Err(serialization_error(format!(
            "{context}: unknown mixer source type {kind}"
        ))),
    }
}

fn stage_from_json(value: &json::Value, context: &str) -> Result<AudioStage, AudioGraphError> {
    if value.as_object().is_none() {
        return Err(serialization_error(format!("{context}: expected object")));
    }
    let kind = string_field(value, "type", context)?;
    match kind {
        "sine" => {
            expect_fields(value, &["type", "frequency", "amplitude"], context)?;
            Ok(AudioStage::Sine {
                frequency: f32_field(value, "frequency", context)?,
                amplitude: f32_field(value, "amplitude", context)?,
            })
        }
        "white_noise" => {
            expect_fields(value, &["type", "amplitude", "seed"], context)?;
            Ok(AudioStage::WhiteNoise {
                amplitude: f32_field(value, "amplitude", context)?,
                seed: u64_field(value, "seed", context)?,
            })
        }
        "gain" => {
            expect_fields(value, &["type", "gain"], context)?;
            Ok(AudioStage::Gain {
                gain: f32_field(value, "gain", context)?,
            })
        }
        "panner" => {
            expect_fields(value, &["type", "pan"], context)?;
            Ok(AudioStage::Panner {
                pan: f32_field(value, "pan", context)?,
            })
        }
        "biquad" => {
            expect_fields(
                value,
                &["type", "filter", "frequency", "q", "gain_db"],
                context,
            )?;
            let filter_name = string_field(value, "filter", context)?;
            let filter = biquad_type_from_name(filter_name).ok_or_else(|| {
                serialization_error(format!("{context}: unknown filter type {filter_name}"))
            })?;
            Ok(AudioStage::Biquad {
                filter,
                frequency: f32_field(value, "frequency", context)?,
                q: f32_field(value, "q", context)?,
                gain_db: f32_field(value, "gain_db", context)?,
            })
        }
        "spatial" => {
            expect_fields(
                value,
                &[
                    "type",
                    "listener_position",
                    "listener_forward",
                    "listener_up",
                    "source_position",
                ],
                context,
            )?;
            Ok(AudioStage::Spatial {
                listener_position: point_field(value, "listener_position", context)?,
                listener_forward: point_field(value, "listener_forward", context)?,
                listener_up: point_field(value, "listener_up", context)?,
                source_position: point_field(value, "source_position", context)?,
            })
        }
        "clip" => {
            expect_fields(value, &["type", "path", "looping"], context)?;
            Ok(AudioStage::Clip {
                path: string_field(value, "path", context)?.to_owned(),
                looping: bool_field(value, "looping", context)?,
            })
        }
        "mixer" => {
            expect_fields(value, &["type", "sources"], context)?;
            let source_values = field(value, "sources", context)?
                .as_array()
                .ok_or_else(|| serialization_error(format!("{context}.sources: expected array")))?;
            let mut sources = Vec::with_capacity(source_values.len());
            for (index, source_value) in source_values.iter().enumerate() {
                sources.push(mixer_source_from_json(
                    source_value,
                    &format!("{context}.sources[{index}]"),
                )?);
            }
            Ok(AudioStage::Mixer { sources })
        }
        _ => Err(serialization_error(format!(
            "{context}: unknown stage type {kind}"
        ))),
    }
}

fn validate_source_stage_values(
    stage: &AudioSourceStage,
    context: &str,
) -> Result<(), AudioGraphError> {
    match stage {
        AudioSourceStage::Sine {
            frequency,
            amplitude,
        } => {
            if !frequency.is_finite() || *frequency < 0.0 || !amplitude.is_finite() {
                return Err(preset_error(format!("{context}: invalid sine parameters")));
            }
            Ok(())
        }
        AudioSourceStage::WhiteNoise { amplitude, .. } => {
            if !amplitude.is_finite() {
                return Err(preset_error(format!(
                    "{context}: invalid white noise amplitude"
                )));
            }
            Ok(())
        }
        AudioSourceStage::Clip { path, .. } => {
            if path.is_empty() {
                return Err(preset_error(format!(
                    "{context}: clip path must not be empty"
                )));
            }
            if path.len() > MAX_AUDIO_PRESET_PATH_LEN {
                return Err(preset_error(format!(
                    "{context}: clip path too long ({} > {MAX_AUDIO_PRESET_PATH_LEN})",
                    path.len()
                )));
            }
            Ok(())
        }
    }
}

fn validate_stage_values(stage: &AudioStage, context: &str) -> Result<(), AudioGraphError> {
    match stage {
        AudioStage::Sine {
            frequency,
            amplitude,
        } => validate_source_stage_values(
            &AudioSourceStage::Sine {
                frequency: *frequency,
                amplitude: *amplitude,
            },
            context,
        ),
        AudioStage::WhiteNoise { amplitude, seed } => validate_source_stage_values(
            &AudioSourceStage::WhiteNoise {
                amplitude: *amplitude,
                seed: *seed,
            },
            context,
        ),
        AudioStage::Clip { path, .. } => {
            if path.is_empty() {
                return Err(preset_error(format!(
                    "{context}: clip path must not be empty"
                )));
            }
            if path.len() > MAX_AUDIO_PRESET_PATH_LEN {
                return Err(preset_error(format!(
                    "{context}: clip path too long ({} > {MAX_AUDIO_PRESET_PATH_LEN})",
                    path.len()
                )));
            }
            Ok(())
        }
        AudioStage::Gain { gain } => {
            if !gain.is_finite() {
                return Err(preset_error(format!("{context}: invalid gain")));
            }
            Ok(())
        }
        AudioStage::Panner { pan } => {
            if !pan.is_finite() {
                return Err(preset_error(format!("{context}: invalid pan")));
            }
            Ok(())
        }
        AudioStage::Biquad {
            frequency,
            q,
            gain_db,
            ..
        } => {
            if !frequency.is_finite() || !q.is_finite() || !gain_db.is_finite() {
                return Err(preset_error(format!(
                    "{context}: invalid biquad parameters"
                )));
            }
            Ok(())
        }
        AudioStage::Spatial {
            listener_position,
            listener_forward,
            listener_up,
            source_position,
        } => {
            let mut spatializer = Spatializer::new();
            spatializer.set_listener_position(*listener_position)?;
            spatializer.set_listener_orientation(*listener_forward, *listener_up)?;
            spatializer.set_source_position(*source_position)?;
            Ok(())
        }
        AudioStage::Mixer { sources } => {
            if sources.len() > MAX_AUDIO_MIXER_SOURCES {
                return Err(preset_error(format!(
                    "{context}: too many mixer sources ({} > {MAX_AUDIO_MIXER_SOURCES})",
                    sources.len()
                )));
            }
            for (index, source) in sources.iter().enumerate() {
                let source_context = format!("{context}.sources[{index}]");
                if !source.gain.is_finite() {
                    return Err(preset_error(format!("{source_context}: invalid gain")));
                }
                validate_source_stage_values(&source.stage, &source_context)?;
            }
            Ok(())
        }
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
    fn audio_graph_error_display_is_russian() {
        let text = AudioGraphError::NotPrepared.to_string();
        assert!(text.contains("аудиограф"));
        assert!(text
            .chars()
            .any(|ch| ('\u{0400}'..='\u{04FF}').contains(&ch)));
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

    fn sample_preset() -> AudioPreset {
        AudioPreset {
            spec: spec(),
            stages: vec![
                AudioStage::Sine {
                    frequency: 440.0,
                    amplitude: 0.5,
                },
                AudioStage::WhiteNoise {
                    amplitude: 0.25,
                    seed: 42,
                },
                AudioStage::Gain { gain: 0.75 },
                AudioStage::Panner { pan: -0.25 },
                AudioStage::Biquad {
                    filter: BiquadType::LowShelf,
                    frequency: 1_000.0,
                    q: 0.707,
                    gain_db: 3.5,
                },
                AudioStage::Spatial {
                    listener_position: [1.0, 2.0, 3.0],
                    listener_forward: [0.0, 0.0, -1.0],
                    listener_up: [0.0, 1.0, 0.0],
                    source_position: [2.0, 0.0, 0.0],
                },
                AudioStage::Clip {
                    path: "clips/test.wav".into(),
                    looping: true,
                },
                AudioStage::Mixer {
                    sources: vec![
                        AudioMixerSource {
                            stage: AudioSourceStage::Sine {
                                frequency: 220.0,
                                amplitude: 0.3,
                            },
                            gain: 0.5,
                        },
                        AudioMixerSource {
                            stage: AudioSourceStage::WhiteNoise {
                                amplitude: 0.1,
                                seed: 7,
                            },
                            gain: 0.25,
                        },
                        AudioMixerSource {
                            stage: AudioSourceStage::Clip {
                                path: "clips/loop.wav".into(),
                                looping: true,
                            },
                            gain: 1.0,
                        },
                    ],
                },
            ],
        }
    }

    #[test]
    fn preset_json_round_trips_all_stages_and_files() {
        let preset = sample_preset();
        let json_text = preset.to_json().unwrap();
        let restored = AudioPreset::from_json(&json_text).unwrap();
        assert_eq!(restored, preset);
        assert_eq!(restored.to_json().unwrap(), json_text);

        let path = temp_path("json");
        preset.to_file(&path).unwrap();
        assert_eq!(AudioPreset::from_file(&path).unwrap(), preset);
        let _ = std::fs::remove_file(&path);

        let missing = temp_path("json");
        assert!(matches!(
            AudioPreset::from_file(&missing),
            Err(AudioGraphError::Io(_))
        ));
    }

    #[test]
    fn preset_json_round_trips_every_biquad_filter() {
        let filters = [
            BiquadType::LowPass,
            BiquadType::HighPass,
            BiquadType::BandPass,
            BiquadType::Notch,
            BiquadType::Peak,
            BiquadType::LowShelf,
            BiquadType::HighShelf,
        ];
        for filter in filters {
            let preset = AudioPreset {
                spec: spec(),
                stages: vec![AudioStage::Biquad {
                    filter,
                    frequency: 1_000.0,
                    q: 0.707,
                    gain_db: 1.5,
                }],
            };
            let json_text = preset.to_json().unwrap();
            let restored = AudioPreset::from_json(&json_text).unwrap();
            assert_eq!(restored, preset);
            assert_eq!(restored.to_json().unwrap(), json_text);
        }
    }

    fn invalid_preset_documents() -> &'static [(&'static str, &'static str)] {
        &[
            ("invalid syntax", "{"),
            (
                "trailing data",
                r#"{"schema_version":1,"spec":{"sample_rate":8000,"channels":2,"block_size":16},"stages":[]} extra"#,
            ),
            (
                "unsupported schema version",
                r#"{"schema_version":2,"spec":{"sample_rate":8000,"channels":2,"block_size":16},"stages":[]}"#,
            ),
            (
                "wrong schema version type",
                r#"{"schema_version":"1","spec":{"sample_rate":8000,"channels":2,"block_size":16},"stages":[]}"#,
            ),
            (
                "missing schema version",
                r#"{"spec":{"sample_rate":8000,"channels":2,"block_size":16},"stages":[]}"#,
            ),
            (
                "unknown top-level field",
                r#"{"schema_version":1,"spec":{"sample_rate":8000,"channels":2,"block_size":16},"stages":[],"extra":1}"#,
            ),
            (
                "missing stages",
                r#"{"schema_version":1,"spec":{"sample_rate":8000,"channels":2,"block_size":16}}"#,
            ),
            ("non-object document", r#"[{"schema_version":1}]"#),
            (
                "invalid spec channels",
                r#"{"schema_version":1,"spec":{"sample_rate":8000,"channels":0,"block_size":16},"stages":[]}"#,
            ),
            (
                "invalid spec block size",
                r#"{"schema_version":1,"spec":{"sample_rate":8000,"channels":2,"block_size":0},"stages":[]}"#,
            ),
            (
                "spec wrong field type",
                r#"{"schema_version":1,"spec":{"sample_rate":"8000","channels":2,"block_size":16},"stages":[]}"#,
            ),
            (
                "spec non-integer field",
                r#"{"schema_version":1,"spec":{"sample_rate":8000.5,"channels":2,"block_size":16},"stages":[]}"#,
            ),
            (
                "spec extra field",
                r#"{"schema_version":1,"spec":{"sample_rate":8000,"channels":2,"block_size":16,"x":1},"stages":[]}"#,
            ),
            (
                "stages wrong type",
                r#"{"schema_version":1,"spec":{"sample_rate":8000,"channels":2,"block_size":16},"stages":{}}"#,
            ),
            (
                "stage not object",
                r#"{"schema_version":1,"spec":{"sample_rate":8000,"channels":2,"block_size":16},"stages":[1]}"#,
            ),
            (
                "unknown stage type",
                r#"{"schema_version":1,"spec":{"sample_rate":8000,"channels":2,"block_size":16},"stages":[{"type":"reverb"}]}"#,
            ),
            (
                "missing stage field",
                r#"{"schema_version":1,"spec":{"sample_rate":8000,"channels":2,"block_size":16},"stages":[{"type":"sine","frequency":440.0}]}"#,
            ),
            (
                "wrong stage field type",
                r#"{"schema_version":1,"spec":{"sample_rate":8000,"channels":2,"block_size":16},"stages":[{"type":"sine","frequency":"440","amplitude":0.5}]}"#,
            ),
            (
                "non-finite stage number",
                r#"{"schema_version":1,"spec":{"sample_rate":8000,"channels":2,"block_size":16},"stages":[{"type":"sine","frequency":1e999,"amplitude":0.5}]}"#,
            ),
            (
                "negative sine frequency",
                r#"{"schema_version":1,"spec":{"sample_rate":8000,"channels":2,"block_size":16},"stages":[{"type":"sine","frequency":-1.0,"amplitude":0.5}]}"#,
            ),
            (
                "extra stage field",
                r#"{"schema_version":1,"spec":{"sample_rate":8000,"channels":2,"block_size":16},"stages":[{"type":"gain","gain":1.0,"extra":2}]}"#,
            ),
            (
                "wrong bool type",
                r#"{"schema_version":1,"spec":{"sample_rate":8000,"channels":2,"block_size":16},"stages":[{"type":"clip","path":"a.wav","looping":1}]}"#,
            ),
            (
                "empty clip path",
                r#"{"schema_version":1,"spec":{"sample_rate":8000,"channels":2,"block_size":16},"stages":[{"type":"clip","path":"","looping":false}]}"#,
            ),
            (
                "unknown filter",
                r#"{"schema_version":1,"spec":{"sample_rate":8000,"channels":2,"block_size":16},"stages":[{"type":"biquad","filter":"all_pass","frequency":1000,"q":0.7,"gain_db":0}]}"#,
            ),
        ]
    }

    fn invalid_stage_preset_documents() -> &'static [(&'static str, &'static str)] {
        &[
            (
                "spatial point wrong length",
                r#"{"schema_version":1,"spec":{"sample_rate":8000,"channels":2,"block_size":16},"stages":[{"type":"spatial","listener_position":[0,0],"listener_forward":[0,0,-1],"listener_up":[0,1,0],"source_position":[0,0,0]}]}"#,
            ),
            (
                "spatial point wrong element type",
                r#"{"schema_version":1,"spec":{"sample_rate":8000,"channels":2,"block_size":16},"stages":[{"type":"spatial","listener_position":[0,0,"0"],"listener_forward":[0,0,-1],"listener_up":[0,1,0],"source_position":[0,0,0]}]}"#,
            ),
            (
                "spatial parallel orientation",
                r#"{"schema_version":1,"spec":{"sample_rate":8000,"channels":2,"block_size":16},"stages":[{"type":"spatial","listener_position":[0,0,0],"listener_forward":[0,1,0],"listener_up":[0,2,0],"source_position":[0,0,0]}]}"#,
            ),
            (
                "nested mixer",
                r#"{"schema_version":1,"spec":{"sample_rate":8000,"channels":2,"block_size":16},"stages":[{"type":"mixer","sources":[{"type":"mixer","sources":[],"gain":1.0}]}]}"#,
            ),
            (
                "mixer source missing gain",
                r#"{"schema_version":1,"spec":{"sample_rate":8000,"channels":2,"block_size":16},"stages":[{"type":"mixer","sources":[{"type":"sine","frequency":440,"amplitude":0.5}]}]}"#,
            ),
            (
                "mixer source rejects effect stage",
                r#"{"schema_version":1,"spec":{"sample_rate":8000,"channels":2,"block_size":16},"stages":[{"type":"mixer","sources":[{"type":"gain","gain":1.0}]}]}"#,
            ),
            (
                "mixer sources wrong type",
                r#"{"schema_version":1,"spec":{"sample_rate":8000,"channels":2,"block_size":16},"stages":[{"type":"mixer","sources":{}}]}"#,
            ),
        ]
    }

    #[test]
    fn preset_from_json_rejects_malformed_and_invalid_documents() {
        let valid = r#"{"schema_version":1,"spec":{"sample_rate":8000,"channels":2,"block_size":16},"stages":[]}"#;
        assert!(AudioPreset::from_json(valid).is_ok());

        for (name, text) in invalid_preset_documents()
            .iter()
            .copied()
            .chain(invalid_stage_preset_documents().iter().copied())
        {
            assert!(
                AudioPreset::from_json(text).is_err(),
                "preset parser accepted: {name}"
            );
        }

        let non_finite = AudioPreset {
            spec: spec(),
            stages: vec![AudioStage::Gain { gain: f32::NAN }],
        };
        assert!(matches!(
            non_finite.to_json(),
            Err(AudioGraphError::Serialization(_))
        ));
    }

    #[test]
    fn preset_build_renders_sine_gain_biquad_chain() {
        let preset = AudioPreset {
            spec: spec(),
            stages: vec![
                AudioStage::Sine {
                    frequency: 100.0,
                    amplitude: 0.8,
                },
                AudioStage::Gain { gain: 0.5 },
                AudioStage::Biquad {
                    filter: BiquadType::LowPass,
                    frequency: 1_000.0,
                    q: 0.707,
                    gain_db: 0.0,
                },
            ],
        };
        let mut graph = preset.build().unwrap();
        let rendered = graph.render_to_asset(0.01).unwrap();
        assert_eq!(rendered.buffer().frames(), 80);
        assert_eq!(rendered.buffer().spec(), spec());
        assert!(rendered
            .buffer()
            .samples()
            .iter()
            .any(|sample| *sample != 0.0));

        let mut manual = AudioGraph::new(spec()).unwrap();
        manual.push(SineOscillator::new(100.0, 0.8).unwrap());
        manual.push(Gain::new(0.5).unwrap());
        manual.push(BiquadProcessor::new(
            BiquadType::LowPass,
            1_000.0,
            f64::from(0.707_f32),
            0.0,
        ));
        manual.prepare().unwrap();
        let expected = manual.render_to_asset(0.01).unwrap();
        assert_eq!(rendered.buffer().samples(), expected.buffer().samples());
    }

    #[test]
    fn preset_build_renders_clip_from_wav_with_looping_and_missing_file_error() {
        let clip_spec = AudioSpec {
            sample_rate: 8_000,
            channels: 1,
            block_size: 4,
        };
        let mut buffer = AudioBuffer::new(clip_spec, 4).unwrap();
        buffer
            .samples_mut()
            .copy_from_slice(&[0.25, -0.5, 0.75, -1.0]);
        let path = temp_path("wav");
        AudioAsset::new(buffer).save_wav(&path).unwrap();
        let path_text = path.to_string_lossy().into_owned();

        let clip_preset = AudioPreset {
            spec: spec(),
            stages: vec![AudioStage::Clip {
                path: path_text.clone(),
                looping: false,
            }],
        };
        let mut graph = clip_preset.build().unwrap();
        let played = graph.render_to_asset(0.01).unwrap();
        assert_eq!(played.buffer().frames(), 80);
        assert_eq!(played.buffer().channel_sample(0, 0).unwrap(), 0.25);
        assert_eq!(played.buffer().channel_sample(0, 1).unwrap(), -0.5);
        assert_eq!(played.buffer().channel_sample(1, 2).unwrap(), 0.75);
        assert_eq!(played.buffer().channel_sample(0, 3).unwrap(), -1.0);
        assert_eq!(played.buffer().channel_sample(0, 4).unwrap(), 0.0);

        let looping_preset = AudioPreset {
            spec: spec(),
            stages: vec![AudioStage::Clip {
                path: path_text,
                looping: true,
            }],
        };
        let mut loop_graph = looping_preset.build().unwrap();
        let looped = loop_graph.render_to_asset(0.01).unwrap();
        assert_eq!(looped.buffer().frames(), 80);
        assert_eq!(looped.buffer().channel_sample(0, 0).unwrap(), 0.25);
        assert_eq!(
            looped.buffer().channel_sample(0, 4).unwrap(),
            looped.buffer().channel_sample(0, 0).unwrap()
        );
        assert_eq!(looped.buffer().channel_sample(0, 5).unwrap(), -0.5);
        let _ = std::fs::remove_file(&path);

        let missing = AudioPreset {
            spec: spec(),
            stages: vec![AudioStage::Clip {
                path: temp_path("wav").to_string_lossy().into_owned(),
                looping: false,
            }],
        };
        assert!(matches!(
            missing.build(),
            Err(AudioGraphError::Node(AudioNodeError::Asset(_)))
        ));
    }

    #[test]
    fn preset_build_mixer_sums_sources_with_gains() {
        let mono = AudioSpec {
            sample_rate: 8_000,
            channels: 1,
            block_size: 16,
        };
        let preset = AudioPreset {
            spec: mono,
            stages: vec![AudioStage::Mixer {
                sources: vec![
                    AudioMixerSource {
                        stage: AudioSourceStage::Sine {
                            frequency: 100.0,
                            amplitude: 1.0,
                        },
                        gain: 0.5,
                    },
                    AudioMixerSource {
                        stage: AudioSourceStage::Sine {
                            frequency: 100.0,
                            amplitude: 1.0,
                        },
                        gain: 0.25,
                    },
                ],
            }],
        };
        let mut graph = preset.build().unwrap();
        let asset = graph.render_to_asset(0.01).unwrap();
        assert_eq!(asset.buffer().frames(), 80);
        // 100 Hz at 8 kHz: sample 20 is 1.0 before gains; gains sum to 0.75.
        let sample = asset.buffer().channel_sample(0, 20).unwrap();
        assert!((sample - 0.75).abs() < 1.0e-5);
    }

    #[test]
    fn preset_build_propagates_validation_errors() {
        let mono = AudioSpec {
            channels: 1,
            ..spec()
        };
        let panner_on_mono = AudioPreset {
            spec: mono,
            stages: vec![AudioStage::Panner { pan: 0.0 }],
        };
        assert!(matches!(
            panner_on_mono.build(),
            Err(AudioGraphError::Node(AudioNodeError::InvalidParameter))
        ));

        let invalid_spec = AudioPreset {
            spec: AudioSpec {
                channels: 0,
                ..spec()
            },
            stages: Vec::new(),
        };
        assert!(matches!(
            invalid_spec.build(),
            Err(AudioGraphError::Audio(_))
        ));

        let above_nyquist = AudioPreset {
            spec: spec(),
            stages: vec![AudioStage::Biquad {
                filter: BiquadType::LowPass,
                frequency: 4_000.0,
                q: 0.707,
                gain_db: 0.0,
            }],
        };
        assert!(matches!(
            above_nyquist.build(),
            Err(AudioGraphError::Node(AudioNodeError::Dsp(_)))
        ));

        let invalid_pose = AudioPreset {
            spec: spec(),
            stages: vec![AudioStage::Spatial {
                listener_position: [0.0, 0.0, 0.0],
                listener_forward: [0.0, 1.0, 0.0],
                listener_up: [0.0, 2.0, 0.0],
                source_position: [0.0, 0.0, 0.0],
            }],
        };
        assert!(matches!(
            invalid_pose.build(),
            Err(AudioGraphError::Spatial(_))
        ));
    }

    #[test]
    fn preset_rejects_stage_and_mixer_source_limits() {
        let too_many_stages = AudioPreset {
            spec: spec(),
            stages: vec![AudioStage::Gain { gain: 1.0 }; MAX_AUDIO_PRESET_STAGES + 1],
        };
        let err = match too_many_stages.build() {
            Ok(_) => panic!("expected stage limit error"),
            Err(err) => err,
        };
        assert!(matches!(err, AudioGraphError::Preset(_)));
        let json = too_many_stages.to_json().unwrap();
        let err = AudioPreset::from_json(&json).unwrap_err();
        assert!(matches!(err, AudioGraphError::Preset(_)));

        let too_many_sources = AudioPreset {
            spec: spec(),
            stages: vec![AudioStage::Mixer {
                sources: vec![
                    AudioMixerSource {
                        gain: 1.0,
                        stage: AudioSourceStage::Sine {
                            frequency: 440.0,
                            amplitude: 0.1,
                        },
                    };
                    MAX_AUDIO_MIXER_SOURCES + 1
                ],
            }],
        };
        let err = match too_many_sources.build() {
            Ok(_) => panic!("expected mixer source limit error"),
            Err(err) => err,
        };
        assert!(matches!(err, AudioGraphError::Preset(_)));

        let long_path = "a".repeat(MAX_AUDIO_PRESET_PATH_LEN + 1);
        let bad_path = AudioPreset {
            spec: spec(),
            stages: vec![AudioStage::Clip {
                path: long_path,
                looping: false,
            }],
        };
        let err = match bad_path.build() {
            Ok(_) => panic!("expected clip path length error"),
            Err(err) => err,
        };
        assert!(matches!(err, AudioGraphError::Preset(_)));
    }
}
