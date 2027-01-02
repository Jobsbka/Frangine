//! Linear audio processing graph, named submix buses, and offline rendering.
//!
//! Ports the legacy `AudioGraph`: master chain processors execute in insertion/topological
//! order over a single interleaved buffer, preserving the real-time contract (no allocation,
//! locking, or panics in [`AudioGraph::process_block`]). Named buses form a deterministic
//! bounded forest routed to a parent bus or to master; their outputs are summed linearly
//! (without clipping/limiting — callers budget gains to keep headroom, clipping belongs to
//! the device/output stage). Offline rendering produces an [`AudioAsset`] or WAV file block
//! by block using the same processing path.
//!
//! A bus executes its own routed stage chain over its scratch buffer after all child bus
//! sends have been summed into that buffer; a generator stage routed to a bus therefore
//! replaces earlier sends on that bus, matching sequential chain semantics. All bus scratch
//! buffers, processing order, mute/solo gates, and gains are prepared up front in
//! [`AudioGraph::prepare`]; [`AudioGraph::process_block`] performs only slice arithmetic
//! and processor calls.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;

use crate::audio::{AudioBuffer, AudioError, AudioSpec};
use crate::audio_asset::{AudioAsset, AudioAssetError};
use crate::audio_nodes::{
    AudioClipSource, AudioNodeError, AudioProcessor, BiquadProcessor, CompressorProcessor,
    DelayProcessor, Gain, LimiterProcessor, MixerProcessor, Panner, ReverbProcessor,
    SineOscillator, WhiteNoise,
};
use crate::dsp::BiquadType;
use crate::json;
use crate::ogon::{OgonDocument, OgonError, OgonMetadata, OgonNode, OgonValue};
use crate::platform::PlatformError;
#[cfg(target_os = "windows")]
use crate::profile::AudioStats;
use crate::spatial::{SpatialError, SpatialProcessor, Spatializer};

#[derive(Debug)]
/// Typed errors produced by audio graph construction, bus routing, preset serialization, and processing.
pub enum AudioGraphError {
    /// Underlying audio buffer error.
    Audio(AudioError),
    /// Underlying audio node error.
    Node(AudioNodeError),
    /// Audio asset loading or WAV error.
    Asset(AudioAssetError),
    /// Spatial audio error.
    Spatial(SpatialError),
    /// Filesystem I/O error.
    Io(std::io::Error),
    /// Preset or graph schema version is not supported.
    UnsupportedSchema(u32),
    /// Preset JSON serialization or parsing failed.
    Serialization(String),
    /// Preset validation failed.
    Preset(String),
    /// OGON parsing or serialization failed.
    Ogon(OgonError),
    /// JSON input was passed to an OGON-only preset entry point.
    JsonNotAllowed,
    /// Serialized OGON preset exceeds the configured byte limit.
    OgonTooLarge {
        /// Actual UTF-8 byte length.
        size: usize,
        /// Maximum allowed byte length.
        limit: usize,
    },
    /// Graph must be prepared before processing.
    NotPrepared,
    /// Rendered duration is not finite or is negative.
    InvalidDuration,
    /// Bus name is empty, too long, or contains control characters.
    InvalidBusName(String),
    /// Graph exceeds the maximum number of buses.
    TooManyBuses {
        /// Configured maximum bus count.
        limit: usize,
        /// Actual number of buses.
        found: usize,
    },
    /// Bus chain nesting exceeds the maximum depth.
    BusDepthLimit {
        /// Configured maximum nesting depth.
        limit: usize,
        /// Actual bus chain depth.
        depth: usize,
    },
    /// Bus with the same name already exists.
    DuplicateBus(String),
    /// Referenced bus name does not exist.
    UnknownBus(String),
    /// Bus parent chain contains a cycle.
    BusCycle(String),
    /// Bus gain is negative, non-finite, or above the limit.
    InvalidBusGain(f32),
    /// Bus routing reference is invalid.
    InvalidBusRoute(String),
    /// Prepared bus plan is missing or inconsistent.
    InvalidPlan(&'static str),
    /// Processing block exceeds the configured block size.
    BlockTooLarge {
        /// Number of frames in the block.
        frames: usize,
        /// Maximum configured frames per block.
        max: usize,
    },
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
            Self::Ogon(error) => write!(f, "ошибка OGON пресета аудио: {error}"),
            Self::JsonNotAllowed => {
                f.write_str("JSON не принимается для AudioPreset: используйте OGON")
            }
            Self::OgonTooLarge { size, limit } => write!(
                f,
                "OGON пресет аудио слишком большой: {size} байт (лимит {limit})"
            ),
            Self::NotPrepared => f.write_str("аудиограф не подготовлен"),
            Self::InvalidDuration => {
                f.write_str("длительность аудиографа должна быть конечной и неотрицательной")
            }
            Self::InvalidBusName(name) => {
                write!(f, "некорректное имя шины аудиографа: {name:?}")
            }
            Self::TooManyBuses { limit, found } => write!(
                f,
                "слишком много шин аудиографа: {found} при лимите {limit}"
            ),
            Self::BusDepthLimit { limit, depth } => write!(
                f,
                "слишком глубокая вложенность шин аудиографа: {depth} при лимите {limit}"
            ),
            Self::DuplicateBus(name) => {
                write!(f, "шина аудиографа уже существует: {name:?}")
            }
            Self::UnknownBus(name) => {
                write!(f, "неизвестная шина аудиографа: {name:?}")
            }
            Self::BusCycle(path) => {
                write!(f, "циклическая маршрутизация шин аудиографа: {path}")
            }
            Self::InvalidBusGain(gain) => write!(
                f,
                "некорректный уровень шины аудиографа: {gain} (нужно 0..={MAX_AUDIO_BUS_GAIN})"
            ),
            Self::InvalidBusRoute(message) => {
                write!(f, "некорректная маршрутизация шины аудиографа: {message}")
            }
            Self::InvalidPlan(message) => {
                write!(f, "некорректный план шин аудиографа: {message}")
            }
            Self::BlockTooLarge { frames, max } => write!(
                f,
                "блок аудиографа слишком велик: {frames} кадров при лимите {max}"
            ),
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
impl From<OgonError> for AudioGraphError {
    fn from(value: OgonError) -> Self {
        Self::Ogon(value)
    }
}

/// Immutable description of a named submix bus.
///
/// A bus receives signals routed to it via [`AudioGraph::push_to_bus`] or
/// [`AudioStage::BusSend`], sums child bus sends, and adds its own output scaled by `gain`
/// to `parent` (or directly to master when `parent` is `None`). `muted` always silences a
/// bus; when at least one bus is soloed, only soloed buses and their descendants are
/// audible. Gains are linear and bounded by [`MAX_AUDIO_BUS_GAIN`].
#[derive(Clone, Debug, PartialEq)]
pub struct AudioBus {
    /// Unique bus name.
    pub name: String,
    /// Optional parent bus name; `None` routes to master.
    pub parent: Option<String>,
    /// Linear output gain in `0..=64`.
    pub gain: f32,
    /// Whether the bus output is muted.
    pub muted: bool,
    /// Whether the bus is soloed.
    pub solo: bool,
}

struct AudioBusRuntime {
    bus: AudioBus,
    processors: Vec<Box<dyn AudioProcessor>>,
    scratch: Option<AudioBuffer>,
}

struct BusPlanEntry {
    bus: usize,
    parent: Option<usize>,
    gain: f32,
}

/// Prepared audio processing graph with optional named submix buses.
pub struct AudioGraph {
    spec: AudioSpec,
    processors: Vec<Box<dyn AudioProcessor>>,
    buses: Vec<AudioBusRuntime>,
    bus_plan: Option<Vec<BusPlanEntry>>,
    prepared: bool,
}

impl AudioGraph {
    /// Create an empty unprepared graph from a validated audio specification.
    pub fn new(spec: AudioSpec) -> Result<Self, AudioGraphError> {
        let spec = spec.validate()?;
        Ok(Self {
            spec,
            processors: Vec::new(),
            buses: Vec::new(),
            bus_plan: None,
            prepared: false,
        })
    }

    #[must_use]
    /// Return the validated audio specification.
    pub const fn spec(&self) -> AudioSpec {
        self.spec
    }

    #[must_use]
    /// Number of processors in the master chain.
    pub fn len(&self) -> usize {
        self.processors.len()
    }

    #[must_use]
    /// Whether the master chain has no processors.
    pub fn is_empty(&self) -> bool {
        self.processors.is_empty()
    }

    /// Number of declared named buses.
    #[must_use]
    pub fn bus_count(&self) -> usize {
        self.buses.len()
    }

    /// Look up a bus description by name.
    #[must_use]
    pub fn bus(&self, name: &str) -> Option<&AudioBus> {
        self.buses
            .iter()
            .find(|runtime| runtime.bus.name == name)
            .map(|runtime| &runtime.bus)
    }

    /// Append a processor stage to the master chain. Mutating the graph invalidates a
    /// previous `prepare`.
    pub fn push(&mut self, processor: impl AudioProcessor + 'static) {
        self.processors.push(Box::new(processor));
        self.invalidate();
    }

    /// Declare a named bus. Validation is transactional: duplicates, unknown parent buses,
    /// self/cyclic routes, invalid gains, and count/depth limit violations leave the graph
    /// unchanged.
    pub fn add_bus(&mut self, bus: AudioBus) -> Result<(), AudioGraphError> {
        if self.buses.len() >= MAX_AUDIO_BUSES {
            return Err(AudioGraphError::TooManyBuses {
                limit: MAX_AUDIO_BUSES,
                found: self.buses.len() + 1,
            });
        }
        let mut descriptors: Vec<&AudioBus> =
            self.buses.iter().map(|runtime| &runtime.bus).collect();
        descriptors.push(&bus);
        validate_bus_graph(&descriptors)?;
        self.buses.push(AudioBusRuntime {
            bus,
            processors: Vec::new(),
            scratch: None,
        });
        self.invalidate();
        Ok(())
    }

    /// Append a processor stage to a named bus chain. Fails with
    /// [`AudioGraphError::UnknownBus`] without mutation when the bus does not exist.
    pub fn push_to_bus(
        &mut self,
        bus: &str,
        processor: impl AudioProcessor + 'static,
    ) -> Result<(), AudioGraphError> {
        let index = self
            .find_bus_index(bus)
            .ok_or_else(|| AudioGraphError::UnknownBus(bus.to_owned()))?;
        if let Some(runtime) = self.buses.get_mut(index) {
            runtime.processors.push(Box::new(processor));
            self.invalidate();
            Ok(())
        } else {
            Err(AudioGraphError::UnknownBus(bus.to_owned()))
        }
    }

    /// Update a bus send gain. Invalid gains or unknown buses leave state unchanged and
    /// invalidate a previous `prepare`.
    pub fn set_bus_gain(&mut self, name: &str, gain: f32) -> Result<(), AudioGraphError> {
        let index = self
            .find_bus_index(name)
            .ok_or_else(|| AudioGraphError::UnknownBus(name.to_owned()))?;
        validate_bus_gain(gain)?;
        if let Some(runtime) = self.buses.get_mut(index) {
            runtime.bus.gain = gain;
            self.invalidate();
            Ok(())
        } else {
            Err(AudioGraphError::UnknownBus(name.to_owned()))
        }
    }

    /// Set a bus mute flag. Unknown buses leave state unchanged.
    pub fn set_bus_muted(&mut self, name: &str, muted: bool) -> Result<(), AudioGraphError> {
        let index = self
            .find_bus_index(name)
            .ok_or_else(|| AudioGraphError::UnknownBus(name.to_owned()))?;
        if let Some(runtime) = self.buses.get_mut(index) {
            runtime.bus.muted = muted;
            self.invalidate();
            Ok(())
        } else {
            Err(AudioGraphError::UnknownBus(name.to_owned()))
        }
    }

    /// Set a bus solo flag. Unknown buses leave state unchanged.
    pub fn set_bus_solo(&mut self, name: &str, solo: bool) -> Result<(), AudioGraphError> {
        let index = self
            .find_bus_index(name)
            .ok_or_else(|| AudioGraphError::UnknownBus(name.to_owned()))?;
        if let Some(runtime) = self.buses.get_mut(index) {
            runtime.bus.solo = solo;
            self.invalidate();
            Ok(())
        } else {
            Err(AudioGraphError::UnknownBus(name.to_owned()))
        }
    }

    fn find_bus_index(&self, name: &str) -> Option<usize> {
        self.buses
            .iter()
            .position(|runtime| runtime.bus.name == name)
    }

    fn invalidate(&mut self) {
        self.prepared = false;
        self.bus_plan = None;
    }

    /// Prepare every master and bus stage for the graph spec and preallocate bus scratch
    /// buffers/routing plans. On failure the graph stays unprepared.
    pub fn prepare(&mut self) -> Result<(), AudioGraphError> {
        self.prepared = false;
        self.bus_plan = None;
        let plan = self.compile_bus_plan()?;
        let mut scratches = Vec::with_capacity(self.buses.len());
        for _ in &self.buses {
            scratches.push(AudioBuffer::new(
                self.spec,
                usize::from(self.spec.block_size),
            )?);
        }
        for processor in &mut self.processors {
            processor.prepare(self.spec)?;
        }
        for bus in &mut self.buses {
            for processor in &mut bus.processors {
                processor.prepare(self.spec)?;
            }
        }
        for (runtime, scratch) in self.buses.iter_mut().zip(scratches) {
            runtime.scratch = Some(scratch);
        }
        if !self.buses.is_empty() {
            self.bus_plan = Some(plan);
        }
        self.prepared = true;
        Ok(())
    }

    fn compile_bus_plan(&self) -> Result<Vec<BusPlanEntry>, AudioGraphError> {
        let descriptors: Vec<&AudioBus> = self.buses.iter().map(|runtime| &runtime.bus).collect();
        let info = validate_bus_graph(&descriptors)?;
        let any_solo = descriptors.iter().any(|bus| bus.solo);
        let mut entries = Vec::with_capacity(self.buses.len());
        for &index in &info.processing_order {
            let bus = descriptors[index];
            let under_solo = {
                let mut current = Some(index);
                let mut active = false;
                while let Some(cursor) = current {
                    if descriptors[cursor].solo {
                        active = true;
                        break;
                    }
                    current = info.parent[cursor];
                }
                active
            };
            let audible = !bus.muted && (!any_solo || under_solo);
            entries.push(BusPlanEntry {
                bus: index,
                parent: info.parent[index],
                gain: if audible { bus.gain } else { 0.0 },
            });
        }
        Ok(entries)
    }

    /// Reset all master and bus processors to their initial state.
    pub fn reset(&mut self) {
        for processor in &mut self.processors {
            processor.reset();
        }
        for bus in &mut self.buses {
            for processor in &mut bus.processors {
                processor.reset();
            }
        }
    }

    /// Process one interleaved block through all stages. Allocation-free.
    ///
    /// Graphs without buses keep legacy linear behavior (the master chain transforms the
    /// caller buffer directly). Graphs with buses clear `output`, sum routed buses into it
    /// in deterministic post-order (deepest buses first, ties by name), then run the master
    /// chain over the summed signal. Blocks must not exceed `spec.block_size` frames;
    /// larger blocks return [`AudioGraphError::BlockTooLarge`]. A missing or inconsistent
    /// prepared plan returns [`AudioGraphError::InvalidPlan`] instead of panicking.
    pub fn process_block(&mut self, output: &mut AudioBuffer) -> Result<(), AudioGraphError> {
        if !self.prepared {
            return Err(AudioGraphError::NotPrepared);
        }
        if output.spec() != self.spec {
            return Err(AudioGraphError::Node(AudioNodeError::SpecMismatch));
        }
        let max_frames = usize::from(self.spec.block_size);
        if output.frames() > max_frames {
            return Err(AudioGraphError::BlockTooLarge {
                frames: output.frames(),
                max: max_frames,
            });
        }
        if self.buses.is_empty() {
            for processor in &mut self.processors {
                processor.process(output)?;
            }
            return Ok(());
        }
        let frames = output.frames();
        let plan = self
            .bus_plan
            .as_ref()
            .ok_or(AudioGraphError::InvalidPlan("план шин не подготовлен"))?;
        if plan.len() != self.buses.len() {
            return Err(AudioGraphError::InvalidPlan(
                "число записей плана не совпадает с числом шин",
            ));
        }
        for bus in &mut self.buses {
            let scratch = bus
                .scratch
                .as_mut()
                .ok_or(AudioGraphError::InvalidPlan("буфер шины не выделен"))?;
            if scratch.spec() != self.spec {
                return Err(AudioGraphError::InvalidPlan(
                    "формат буфера шины не совпадает с аудиографом",
                ));
            }
            scratch.set_frames_realtime(frames)?;
            scratch.clear();
        }
        output.clear();
        for entry in plan {
            if entry.bus >= self.buses.len() {
                return Err(AudioGraphError::InvalidPlan(
                    "индекс шины вне диапазона плана",
                ));
            }
            if let Some(parent) = entry.parent {
                if parent >= self.buses.len() || parent == entry.bus {
                    return Err(AudioGraphError::InvalidPlan(
                        "некорректная родительская шина в плане",
                    ));
                }
            }
            if !entry.gain.is_finite() {
                return Err(AudioGraphError::InvalidPlan(
                    "неконечный уровень шины в плане",
                ));
            }
            let gain = entry.gain;
            let bus = self
                .buses
                .get_mut(entry.bus)
                .ok_or(AudioGraphError::InvalidPlan("шина плана не найдена"))?;
            let scratch = bus
                .scratch
                .as_mut()
                .ok_or(AudioGraphError::InvalidPlan("буфер шины не выделен"))?;
            for processor in &mut bus.processors {
                processor.process(scratch)?;
            }
            if let Some(parent) = entry.parent {
                mix_bus_into_parent(&mut self.buses, entry.bus, parent, gain)?;
            } else {
                let bus = self
                    .buses
                    .get(entry.bus)
                    .ok_or(AudioGraphError::InvalidPlan("шина плана не найдена"))?;
                let scratch = bus
                    .scratch
                    .as_ref()
                    .ok_or(AudioGraphError::InvalidPlan("буфер шины не выделен"))?;
                mix_into_output(output, scratch, gain)?;
            }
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
        let total_samples = total_frames
            .checked_mul(channels)
            .ok_or(AudioGraphError::InvalidDuration)?;
        let mut full = AudioBuffer::new(self.spec, total_frames)?;
        let block_size = usize::from(self.spec.block_size);
        let block_samples = block_size
            .checked_mul(channels)
            .ok_or(AudioGraphError::InvalidDuration)?;
        let mut block = AudioBuffer::new(self.spec, block_size)?;
        let mut rendered = 0usize;
        while rendered < total_frames {
            let remaining = total_frames - rendered;
            if remaining >= block_size {
                block.clear();
                self.process_block(&mut block)?;
                let start_frame = rendered;
                let start = start_frame
                    .checked_mul(channels)
                    .ok_or(AudioGraphError::InvalidDuration)?;
                let end = start
                    .checked_add(block_samples)
                    .ok_or(AudioGraphError::InvalidDuration)?;
                if end > total_samples || block.samples().len() < block_samples {
                    return Err(AudioGraphError::InvalidDuration);
                }
                full.samples_mut()[start..end].copy_from_slice(&block.samples()[..block_samples]);
                rendered += block_size;
            } else {
                let mut tail = AudioBuffer::new(self.spec, remaining)?;
                tail.clear();
                self.process_block(&mut tail)?;
                let count = remaining
                    .checked_mul(channels)
                    .ok_or(AudioGraphError::InvalidDuration)?;
                let start = rendered
                    .checked_mul(channels)
                    .ok_or(AudioGraphError::InvalidDuration)?;
                let end = start
                    .checked_add(count)
                    .ok_or(AudioGraphError::InvalidDuration)?;
                if end > total_samples || tail.samples().len() < count {
                    return Err(AudioGraphError::InvalidDuration);
                }
                full.samples_mut()[start..end].copy_from_slice(&tail.samples()[..count]);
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

/// Maximum logical transport position/loop boundary in frames (2^40 frames covers
/// several years at 192 kHz and prevents unchecked `u64` arithmetic).
pub const MAX_TRANSPORT_FRAMES: u64 = 1_u64 << 40;

const TRANSPORT_STOPPED: u8 = 0;
const TRANSPORT_PLAYING: u8 = 1;
const TRANSPORT_PAUSED: u8 = 2;
const SEEK_NONE: u64 = u64::MAX;

/// Transport state of a [`RealtimeTransport`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TransportState {
    /// Playback is stopped; `process` emits silence, resets position to zero and resets the
    /// underlying audio graph when the transition is observed.
    Stopped,
    /// Playback is active; `process` renders the graph and advances the playhead.
    Playing,
    /// Playback is paused; `process` emits silence without advancing the playhead.
    Paused,
}

impl TransportState {
    fn from_byte(value: u8) -> Self {
        match value {
            TRANSPORT_PLAYING => Self::Playing,
            TRANSPORT_PAUSED => Self::Paused,
            _ => Self::Stopped,
        }
    }
}

/// Typed errors returned by real-time transport control operations.
#[derive(Debug)]
pub enum TransportError {
    /// Underlying audio graph preparation error.
    Graph(AudioGraphError),
    /// Loop range is invalid (`end <= start` or above [`MAX_TRANSPORT_FRAMES`]).
    InvalidLoopRange {
        /// Requested start frame.
        start: u64,
        /// Requested end frame (exclusive).
        end: u64,
    },
    /// Loop bounds in seconds are non-finite, negative, or overflow the frame limit.
    InvalidLoopSeconds(&'static str),
    /// Seek target exceeds [`MAX_TRANSPORT_FRAMES`].
    SeekOutOfRange {
        /// Requested target frame.
        target: u64,
        /// Maximum accepted frame.
        max: u64,
    },
}

impl fmt::Display for TransportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Graph(error) => write!(f, "ошибка графа транспорта: {error}"),
            Self::InvalidLoopRange { start, end } => write!(
                f,
                "некорректный диапазон петли транспорта: start={start}, end={end} (нужно start < end <= {MAX_TRANSPORT_FRAMES})"
            ),
            Self::InvalidLoopSeconds(reason) => {
                write!(f, "некорректный диапазон петли транспорта в секундах: {reason}")
            }
            Self::SeekOutOfRange { target, max } => write!(
                f,
                "позиция перемотки транспорта {target} вне диапазона 0..={max}"
            ),
        }
    }
}

impl std::error::Error for TransportError {}

impl From<AudioGraphError> for TransportError {
    fn from(value: AudioGraphError) -> Self {
        Self::Graph(value)
    }
}

/// Snapshot of lock-free transport counters (safe to read from any thread).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransportStats {
    /// Current transport state.
    pub state: TransportState,
    /// Logical playhead position in frames.
    pub position_frames: u64,
    /// Logical playhead position in seconds.
    pub position_seconds: f64,
    /// Total frames successfully rendered while playing.
    pub processed_frames: u64,
    /// Process invocations that emitted silence because of a graph/configuration error or
    /// because the caller provided an invalid/oversized buffer.
    pub underruns: u64,
    /// Number of loop wrap events (blocks that crossed the loop end boundary).
    pub overruns: u64,
}

struct TransportShared {
    spec: AudioSpec,
    state: AtomicU8,
    position: AtomicU64,
    processed_frames: AtomicU64,
    underruns: AtomicU64,
    overruns: AtomicU64,
    loop_enabled: AtomicBool,
    loop_start: AtomicU64,
    loop_end: AtomicU64,
    pending_seek: AtomicU64,
    reset_request: AtomicBool,
}

/// Thread-safe, lock-free control handle for a [`RealtimeTransport`].
///
/// All mutating operations are atomic stores/loads with no allocation or blocking, so the
/// handle may be called from UI/control threads while the audio thread executes
/// [`AudioProcessor::process`].
#[derive(Clone)]
pub struct TransportHandle {
    shared: Arc<TransportShared>,
}

impl TransportHandle {
    fn new(spec: AudioSpec) -> Self {
        Self {
            shared: Arc::new(TransportShared {
                spec,
                state: AtomicU8::new(TRANSPORT_STOPPED),
                position: AtomicU64::new(0),
                processed_frames: AtomicU64::new(0),
                underruns: AtomicU64::new(0),
                overruns: AtomicU64::new(0),
                loop_enabled: AtomicBool::new(false),
                loop_start: AtomicU64::new(0),
                loop_end: AtomicU64::new(0),
                pending_seek: AtomicU64::new(SEEK_NONE),
                reset_request: AtomicBool::new(false),
            }),
        }
    }

    /// Return the audio specification driven by this transport.
    pub fn spec(&self) -> AudioSpec {
        self.shared.spec
    }

    /// Start/resume playback. Playback begins from the current position and graph state.
    pub fn play(&self) {
        self.shared
            .state
            .store(TRANSPORT_PLAYING, Ordering::Release);
    }

    /// Pause playback. The playhead does not advance and `process` emits silence.
    pub fn pause(&self) {
        self.shared.state.store(TRANSPORT_PAUSED, Ordering::Release);
    }

    /// Stop playback: the playhead returns to zero and the graph resets when the audio
    /// thread next observes the stop transition.
    pub fn stop(&self) {
        self.shared.position.store(0, Ordering::Release);
        self.shared.reset_request.store(true, Ordering::Release);
        self.shared
            .state
            .store(TRANSPORT_STOPPED, Ordering::Release);
    }

    /// Current transport state.
    pub fn state(&self) -> TransportState {
        TransportState::from_byte(self.shared.state.load(Ordering::Acquire))
    }

    /// Whether playback is currently playing.
    pub fn is_playing(&self) -> bool {
        self.state() == TransportState::Playing
    }

    /// Current playhead position in frames.
    pub fn position_frames(&self) -> u64 {
        self.shared.position.load(Ordering::Acquire)
    }

    /// Current playhead position in seconds.
    pub fn position_seconds(&self) -> f64 {
        self.position_frames() as f64 / f64::from(self.shared.spec.sample_rate)
    }

    /// Total frames rendered while playing.
    pub fn processed_frames(&self) -> u64 {
        self.shared.processed_frames.load(Ordering::Relaxed)
    }

    /// Number of underrun/silence events recorded by the audio thread.
    pub fn underruns(&self) -> u64 {
        self.shared.underruns.load(Ordering::Relaxed)
    }

    /// Number of loop wrap events recorded by the audio thread.
    pub fn overruns(&self) -> u64 {
        self.shared.overruns.load(Ordering::Relaxed)
    }

    /// Take a consistent-enough lock-free snapshot of transport counters.
    pub fn stats(&self) -> TransportStats {
        let position_frames = self.position_frames();
        TransportStats {
            state: self.state(),
            position_frames,
            position_seconds: position_frames as f64 / f64::from(self.shared.spec.sample_rate),
            processed_frames: self.processed_frames(),
            underruns: self.underruns(),
            overruns: self.overruns(),
        }
    }

    /// Request a seek to `target` frames. The audio thread resets the graph so playback
    /// restarts deterministically from the processors' initial state at the new playhead.
    pub fn seek(&self, target: u64) -> Result<(), TransportError> {
        if target > MAX_TRANSPORT_FRAMES {
            return Err(TransportError::SeekOutOfRange {
                target,
                max: MAX_TRANSPORT_FRAMES,
            });
        }
        self.shared.pending_seek.store(target, Ordering::Release);
        self.shared.position.store(target, Ordering::Release);
        Ok(())
    }

    /// Request a seek to a non-finite or out-of-range position in seconds.
    pub fn seek_seconds(&self, seconds: f64) -> Result<(), TransportError> {
        if !seconds.is_finite() || seconds < 0.0 {
            return Err(TransportError::InvalidLoopSeconds(
                "позиция должна быть конечной и неотрицательной",
            ));
        }
        let frames = seconds * f64::from(self.shared.spec.sample_rate);
        if !frames.is_finite() || frames > MAX_TRANSPORT_FRAMES as f64 {
            return Err(TransportError::SeekOutOfRange {
                target: MAX_TRANSPORT_FRAMES.saturating_add(1),
                max: MAX_TRANSPORT_FRAMES,
            });
        }
        self.seek(frames.round() as u64)
    }

    /// Set an active loop range `[start, end)` in frames (`start < end`).
    pub fn set_loop(&self, start: u64, end: u64) -> Result<(), TransportError> {
        if start >= end || end > MAX_TRANSPORT_FRAMES {
            return Err(TransportError::InvalidLoopRange { start, end });
        }
        self.shared.loop_start.store(start, Ordering::Relaxed);
        self.shared.loop_end.store(end, Ordering::Relaxed);
        self.shared.loop_enabled.store(true, Ordering::Release);
        Ok(())
    }

    /// Set an active loop range in seconds. Both values must be finite, non-negative, and
    /// produce a non-empty frame range within [`MAX_TRANSPORT_FRAMES`].
    pub fn set_loop_seconds(&self, start: f64, end: f64) -> Result<(), TransportError> {
        if !start.is_finite() || !end.is_finite() || start < 0.0 || end < 0.0 {
            return Err(TransportError::InvalidLoopSeconds(
                "границы должны быть конечными и неотрицательными",
            ));
        }
        let rate = f64::from(self.shared.spec.sample_rate);
        let start_frames = start * rate;
        let end_frames = end * rate;
        if !start_frames.is_finite()
            || !end_frames.is_finite()
            || start_frames > MAX_TRANSPORT_FRAMES as f64
            || end_frames > MAX_TRANSPORT_FRAMES as f64
        {
            return Err(TransportError::InvalidLoopSeconds(
                "границы превышают предел позиции транспорта",
            ));
        }
        self.set_loop(start_frames.round() as u64, end_frames.round() as u64)
    }

    /// Disable the loop range. The playhead stays at its current position.
    pub fn clear_loop(&self) {
        self.shared.loop_enabled.store(false, Ordering::Release);
    }

    /// Active loop range in frames, if loop playback is enabled.
    pub fn loop_range(&self) -> Option<(u64, u64)> {
        if self.shared.loop_enabled.load(Ordering::Acquire) {
            Some((
                self.shared.loop_start.load(Ordering::Relaxed),
                self.shared.loop_end.load(Ordering::Relaxed),
            ))
        } else {
            None
        }
    }
}

fn saturating_add_atomic(cell: &AtomicU64, value: u64) {
    let _ = cell.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
        Some(current.saturating_add(value))
    });
}

/// Real-time [`AudioProcessor`] transport wrapping a prepared [`AudioGraph`].
///
/// # Contract
/// * `prepare` validates the spec, prepares the graph, and preallocates a scratch buffer.
/// * `process` performs no allocation, locking, logging, or panicking. It reads control
///   state from atomics only.
/// * Default state is [`TransportState::Stopped`] (silence). `Paused` emits silence without
///   advancing the playhead. `Stopped` resets the graph and playhead to zero on transition.
/// * While `Playing`, the graph renders continuously and the playhead advances by the
///   number of frames written.
/// * `seek` and loop wraps reset the graph so the restart is deterministic; the graph has
///   no random-access sample offset, so audio restarts from the processors' initial state
///   and the logical playhead is positioned at the requested/loop-start frame.
/// * With an active loop `[start, end)`, blocks are rendered frame-accurately in chunks:
///   when the playhead reaches `end` it wraps to `start`, the graph resets, `overruns`
///   increments, and rendering continues with the remaining frames of the block.
/// * Configuration errors (not prepared, spec mismatch, oversized block) silence the
///   buffer, increment `underruns`, and return an error. Processor/graph errors during
///   playback silence the buffer, increment `underruns`, and return `Ok(())` so the audio
///   stream can continue.
pub struct RealtimeTransport {
    graph: AudioGraph,
    spec: AudioSpec,
    shared: Arc<TransportShared>,
    scratch: Option<AudioBuffer>,
    prepared: bool,
    last_state: u8,
}

impl RealtimeTransport {
    /// Wrap a graph in a stopped transport. Call `prepare` (via the processor contract) or
    /// start it through [`start_wasapi`] before processing.
    pub fn new(graph: AudioGraph) -> Result<Self, TransportError> {
        let spec = graph.spec();
        let handle = TransportHandle::new(spec);
        Ok(Self {
            graph,
            spec,
            shared: Arc::clone(&handle.shared),
            scratch: None,
            prepared: false,
            last_state: TRANSPORT_STOPPED,
        })
    }

    /// Create a shareable lock-free control handle for this transport.
    pub fn handle(&self) -> TransportHandle {
        TransportHandle {
            shared: Arc::clone(&self.shared),
        }
    }

    /// Return the wrapped graph specification.
    pub fn spec(&self) -> AudioSpec {
        self.spec
    }

    fn apply_pending_control(&mut self) {
        let pending = self.shared.pending_seek.swap(SEEK_NONE, Ordering::AcqRel);
        if pending != SEEK_NONE {
            self.graph.reset();
            self.shared.position.store(pending, Ordering::Release);
        }
        if self.shared.reset_request.swap(false, Ordering::AcqRel) {
            self.graph.reset();
        }
    }

    fn render_loop_chunks(&mut self, buffer: &mut AudioBuffer) -> Result<(), AudioNodeError> {
        let channels = usize::from(self.spec.channels);
        let total_frames = buffer.frames();
        let mut written = 0_usize;
        while written < total_frames {
            let loop_enabled = self.shared.loop_enabled.load(Ordering::Acquire);
            let mut position = self.shared.position.load(Ordering::Relaxed);
            let chunk_frames;
            if loop_enabled {
                let start = self.shared.loop_start.load(Ordering::Relaxed);
                let end = self.shared.loop_end.load(Ordering::Relaxed);
                if end <= start || end > MAX_TRANSPORT_FRAMES {
                    // Defensive: invalid atomic snapshot (only possible on torn write).
                    buffer.clear();
                    saturating_add_atomic(&self.shared.underruns, 1);
                    return Ok(());
                }
                let length = end - start;
                if position >= end {
                    let wrapped = start + (position - start) % length;
                    position = wrapped;
                    self.shared.position.store(position, Ordering::Release);
                    saturating_add_atomic(&self.shared.overruns, 1);
                    self.graph.reset();
                }
                let to_end = end - position;
                let remaining = total_frames - written;
                chunk_frames =
                    usize::try_from(to_end).map_or(remaining, |frames| frames.min(remaining));
            } else {
                chunk_frames = total_frames - written;
            }
            if chunk_frames == 0 {
                continue;
            }
            let Some(scratch) = self.scratch.as_mut() else {
                buffer.clear();
                saturating_add_atomic(&self.shared.underruns, 1);
                return Err(AudioNodeError::NotPrepared);
            };
            scratch.set_frames_realtime(chunk_frames)?;
            scratch.clear();
            if self.graph.process_block(scratch).is_err() {
                buffer.clear();
                saturating_add_atomic(&self.shared.underruns, 1);
                return Ok(());
            }
            let sample_start = written * channels;
            let sample_count = chunk_frames * channels;
            let sample_end = sample_start + sample_count;
            if sample_end > buffer.samples().len() || sample_count > scratch.samples().len() {
                buffer.clear();
                saturating_add_atomic(&self.shared.underruns, 1);
                return Err(AudioNodeError::SpecMismatch);
            }
            buffer.samples_mut()[sample_start..sample_end]
                .copy_from_slice(&scratch.samples()[..sample_count]);
            written += chunk_frames;
            saturating_add_atomic(&self.shared.processed_frames, chunk_frames as u64);
            let mut next_position = position.saturating_add(chunk_frames as u64);
            let loop_still_enabled = self.shared.loop_enabled.load(Ordering::Acquire);
            let start = self.shared.loop_start.load(Ordering::Relaxed);
            let end = self.shared.loop_end.load(Ordering::Relaxed);
            if loop_still_enabled && end > start && next_position >= end {
                let length = end - start;
                next_position = start + (next_position - start) % length;
                saturating_add_atomic(&self.shared.overruns, 1);
                self.graph.reset();
            }
            self.shared.position.store(next_position, Ordering::Release);
        }
        Ok(())
    }
}

impl AudioProcessor for RealtimeTransport {
    fn prepare(&mut self, spec: AudioSpec) -> Result<(), AudioNodeError> {
        if spec != self.spec {
            return Err(AudioNodeError::SpecMismatch);
        }
        match self.graph.prepare() {
            Ok(()) => {}
            Err(AudioGraphError::Node(error)) => return Err(error),
            Err(AudioGraphError::Audio(error)) => return Err(AudioNodeError::Audio(error)),
            Err(_) => return Err(AudioNodeError::NotPrepared),
        }
        self.scratch = Some(
            AudioBuffer::new(spec, usize::from(spec.block_size)).map_err(AudioNodeError::Audio)?,
        );
        self.prepared = true;
        Ok(())
    }

    fn process(&mut self, buffer: &mut AudioBuffer) -> Result<(), AudioNodeError> {
        if !self.prepared {
            buffer.clear();
            saturating_add_atomic(&self.shared.underruns, 1);
            return Err(AudioNodeError::NotPrepared);
        }
        if buffer.spec() != self.spec {
            buffer.clear();
            saturating_add_atomic(&self.shared.underruns, 1);
            return Err(AudioNodeError::SpecMismatch);
        }
        if buffer.frames() > usize::from(self.spec.block_size) {
            buffer.clear();
            saturating_add_atomic(&self.shared.underruns, 1);
            return Err(AudioNodeError::SpecMismatch);
        }

        self.apply_pending_control();

        let state = self.shared.state.load(Ordering::Acquire);
        if state != TRANSPORT_PLAYING {
            if state != self.last_state {
                if state == TRANSPORT_STOPPED {
                    self.graph.reset();
                    self.shared.position.store(0, Ordering::Release);
                }
                self.last_state = state;
            }
            buffer.clear();
            return Ok(());
        }
        self.last_state = state;

        if buffer.frames() == 0 {
            return Ok(());
        }

        let loop_enabled = self.shared.loop_enabled.load(Ordering::Acquire);
        if loop_enabled {
            self.render_loop_chunks(buffer)?;
            return Ok(());
        }

        let frames = buffer.frames();
        if self.graph.process_block(buffer).is_err() {
            buffer.clear();
            saturating_add_atomic(&self.shared.underruns, 1);
            return Ok(());
        }
        saturating_add_atomic(&self.shared.processed_frames, frames as u64);
        let position = self.shared.position.load(Ordering::Relaxed);
        let next = position.saturating_add(frames as u64);
        self.shared.position.store(next, Ordering::Release);
        Ok(())
    }

    fn reset(&mut self) {
        self.graph.reset();
        self.shared.processed_frames.store(0, Ordering::Relaxed);
    }
}

/// Started WASAPI real-time output bound to a [`RealtimeTransport`] on Windows.
#[cfg(target_os = "windows")]
pub struct WasapiTransport {
    output: crate::platform_wasapi::WasapiOutput,
    handle: TransportHandle,
}

#[cfg(target_os = "windows")]
impl WasapiTransport {
    /// Lock-free control handle for play/pause/stop/seek/loop/position/stats.
    pub fn handle(&self) -> &TransportHandle {
        &self.handle
    }

    /// Prepare and start the WASAPI render worker. The transport starts in `Stopped`
    /// state; call `handle().play()` before or after starting to produce sound.
    pub fn start(&mut self) -> Result<(), PlatformError> {
        use crate::platform::AudioOutput;
        self.output.start()
    }

    /// Stop the WASAPI render worker and return the processor to the device object.
    pub fn stop(&mut self) -> Result<(), PlatformError> {
        use crate::platform::AudioOutput;
        self.output.stop()
    }

    /// Backend callback statistics (`callbacks`, `rendered_frames`, timings).
    pub fn stats(&self) -> Option<AudioStats> {
        use crate::platform::AudioOutput;
        self.output.stats()
    }

    /// Last error reported by the render thread, if any.
    pub fn last_error(&self) -> Option<String> {
        self.output.last_error()
    }

    /// Number of empty-buffer polling observations after playback began (device underrun
    /// estimate reported by the WASAPI pump).
    pub fn device_underruns(&self) -> u64 {
        self.output.underruns()
    }

    /// Snapshot of transport counters (state/position/processed/underruns/overruns).
    pub fn transport_stats(&self) -> TransportStats {
        self.handle.stats()
    }
}

/// Create a real-time WASAPI output wrapping `graph` with a [`RealtimeTransport`].
///
/// Returns a started-ready handle pair; call [`WasapiTransport::start`] to open the default
/// render endpoint. On non-Windows targets returns [`PlatformError::Unsupported`].
#[cfg(target_os = "windows")]
pub fn start_wasapi(graph: AudioGraph, spec: AudioSpec) -> Result<WasapiTransport, PlatformError> {
    if spec != graph.spec() {
        return Err(PlatformError::InvalidConfig);
    }
    let spec = spec
        .validate()
        .map_err(|error| PlatformError::Backend(error.to_string()))?;
    let transport =
        RealtimeTransport::new(graph).map_err(|error| PlatformError::Backend(error.to_string()))?;
    let handle = transport.handle();
    let output = crate::platform_wasapi::WasapiOutput::new(spec, Box::new(transport))?;
    Ok(WasapiTransport { output, handle })
}

/// Non-Windows fallback: WASAPI is unavailable.
#[cfg(not(target_os = "windows"))]
pub fn start_wasapi(_graph: AudioGraph, _spec: AudioSpec) -> Result<(), PlatformError> {
    Err(PlatformError::Unsupported("Windows WASAPI"))
}

fn mix_into_output(
    output: &mut AudioBuffer,
    source: &AudioBuffer,
    gain: f32,
) -> Result<(), AudioGraphError> {
    if output.spec() != source.spec() || output.frames() != source.frames() {
        return Err(AudioGraphError::InvalidPlan(
            "формат выхода не совпадает с буфером шины",
        ));
    }
    for (target, sample) in output.samples_mut().iter_mut().zip(source.samples().iter()) {
        *target += *sample * gain;
    }
    Ok(())
}

fn mix_bus_into_parent(
    buses: &mut [AudioBusRuntime],
    source: usize,
    destination: usize,
    gain: f32,
) -> Result<(), AudioGraphError> {
    if source == destination {
        return Err(AudioGraphError::InvalidPlan(
            "шина не может отправлять сигнал сама в себя",
        ));
    }
    let (source_bus, destination_bus) = if source < destination {
        let (left, right) = buses.split_at_mut(destination);
        let source_bus = left
            .get(source)
            .ok_or(AudioGraphError::InvalidPlan("источник шины не найден"))?;
        let destination_bus = right
            .first_mut()
            .ok_or(AudioGraphError::InvalidPlan("приёмник шины не найден"))?;
        (source_bus, destination_bus)
    } else {
        let (left, right) = buses.split_at_mut(source);
        let destination_bus = left
            .get_mut(destination)
            .ok_or(AudioGraphError::InvalidPlan("приёмник шины не найден"))?;
        let source_bus = right
            .first()
            .ok_or(AudioGraphError::InvalidPlan("источник шины не найден"))?;
        (source_bus, destination_bus)
    };
    let source_scratch = source_bus
        .scratch
        .as_ref()
        .ok_or(AudioGraphError::InvalidPlan(
            "буфер шины-источника не выделен",
        ))?;
    let destination_scratch =
        destination_bus
            .scratch
            .as_mut()
            .ok_or(AudioGraphError::InvalidPlan(
                "буфер шины-приёмника не выделен",
            ))?;
    if source_scratch.spec() != destination_scratch.spec()
        || source_scratch.frames() != destination_scratch.frames()
    {
        return Err(AudioGraphError::InvalidPlan(
            "форматы буферов шин не совпадают",
        ));
    }
    for (target, sample) in destination_scratch
        .samples_mut()
        .iter_mut()
        .zip(source_scratch.samples().iter())
    {
        *target += *sample * gain;
    }
    Ok(())
}

/// Serialized description of one audio processing stage.
///
/// The mixer is deliberately one level deep: its sources are restricted to generator
/// stages ([`AudioSourceStage`]), so presets cannot nest mixers without bound.
#[derive(Clone, Debug, PartialEq)]
pub enum AudioStage {
    /// Sine oscillator generator.
    Sine {
        /// Oscillator frequency in hertz.
        frequency: f32,
        /// Peak amplitude.
        amplitude: f32,
    },
    /// Deterministic white-noise generator.
    WhiteNoise {
        /// Peak amplitude.
        amplitude: f32,
        /// PRNG seed.
        seed: u64,
    },
    /// Linear gain stage.
    Gain {
        /// Linear gain multiplier.
        gain: f32,
    },
    /// Stereo panner stage.
    Panner {
        /// Pan position in `-1..=1`.
        pan: f32,
    },
    /// Biquad filter stage.
    Biquad {
        /// Filter response type.
        filter: BiquadType,
        /// Cutoff or center frequency in hertz.
        frequency: f32,
        /// Quality factor.
        q: f32,
        /// Gain in decibels for shelf and peak filters.
        gain_db: f32,
    },
    /// Spatializer stage.
    Spatial {
        /// Listener position in metres.
        listener_position: [f32; 3],
        /// Listener forward unit direction.
        listener_forward: [f32; 3],
        /// Listener up unit direction.
        listener_up: [f32; 3],
        /// Source position in metres.
        source_position: [f32; 3],
    },
    /// Audio clip source.
    Clip {
        /// Path to the WAV file.
        path: String,
        /// Whether playback loops.
        looping: bool,
    },
    /// Mixer of generator sources.
    Mixer {
        /// Bounded generator sources with per-source gain.
        sources: Vec<AudioMixerSource>,
    },
    /// Declares a named submix bus routed to `parent` (or master when `parent` is `None`).
    Bus {
        /// Bus name.
        name: String,
        /// Optional parent bus name; `None` routes to master.
        parent: Option<String>,
        /// Linear bus gain.
        gain: f32,
        /// Whether the bus is muted.
        muted: bool,
        /// Whether the bus is soloed.
        solo: bool,
    },
    /// Routes one non-bus stage to the named bus instead of the master chain.
    BusSend {
        /// Target bus name.
        bus: String,
        /// Stage routed to the bus.
        stage: Box<AudioStage>,
    },
    /// Delay/echo stage with feedback and wet mix.
    Delay {
        /// Delay time in seconds (`0..=10`).
        delay_seconds: f32,
        /// Feedback coefficient (`0..<1`).
        feedback: f32,
        /// Wet mix level (`0..=1`).
        mix: f32,
    },
    /// Simple deterministic Schroeder reverb stage.
    Reverb {
        /// Room size (`0..=1`).
        room_size: f32,
        /// Decay time in seconds (`>0`, `<=20`).
        decay: f32,
        /// Damping (`0..=1`).
        damping: f32,
        /// Wet mix level (`0..=1`).
        mix: f32,
    },
    /// Dynamic-range compressor stage.
    Compressor {
        /// Threshold in dB (`-120..=0`).
        threshold_db: f32,
        /// Compression ratio (`>=1`, `<=20`).
        ratio: f32,
        /// Attack time in milliseconds (`0..=5000`).
        attack_ms: f32,
        /// Release time in milliseconds (`0..=10000`).
        release_ms: f32,
        /// Soft-knee width in dB (`0..=48`).
        knee_db: f32,
        /// Makeup gain in dB (`0..=60`).
        makeup_gain_db: f32,
        /// Whether stereo channels share one detector envelope.
        stereo_link: bool,
    },
    /// Brickwall limiter stage.
    Limiter {
        /// Output ceiling in dB (`-60..=0`).
        ceiling_db: f32,
        /// Release time in milliseconds (`0..=10000`).
        release_ms: f32,
    },
}

/// Source stage accepted inside an [`AudioStage::Mixer`].
#[derive(Clone, Debug, PartialEq)]
pub enum AudioSourceStage {
    /// Sine oscillator generator.
    Sine {
        /// Oscillator frequency in hertz.
        frequency: f32,
        /// Peak amplitude.
        amplitude: f32,
    },
    /// Deterministic white-noise generator.
    WhiteNoise {
        /// Peak amplitude.
        amplitude: f32,
        /// PRNG seed.
        seed: u64,
    },
    /// Audio clip source.
    Clip {
        /// Path to the WAV file.
        path: String,
        /// Whether playback loops.
        looping: bool,
    },
}

/// One mixer input with its own linear gain.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioMixerSource {
    /// Generator stage of the mixer source.
    pub stage: AudioSourceStage,
    /// Linear gain applied to the source.
    pub gain: f32,
}

/// Versioned, serializable audio graph preset.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioPreset {
    /// Audio output specification.
    pub spec: AudioSpec,
    /// Ordered list of processing stages.
    pub stages: Vec<AudioStage>,
}

const PRESET_SCHEMA_VERSION: u64 = 1;
/// OGON format identifier for [`AudioPreset`].
pub const AUDIO_PRESET_OGON_FORMAT: &str = "3tone.audio.preset";
/// OGON schema version for [`AudioPreset`].
pub const AUDIO_PRESET_OGON_SCHEMA: &str = "1";
/// Maximum UTF-8 byte length of an OGON audio preset source or serialized output.
pub const MAX_AUDIO_PRESET_OGON_BYTES: usize = 1024 * 1024;
/// Maximum number of stages in one audio preset.
pub const MAX_AUDIO_PRESET_STAGES: usize = 1024;
/// Maximum number of generator sources in one mixer stage.
pub const MAX_AUDIO_MIXER_SOURCES: usize = 256;
/// Maximum byte length of a clip path in a preset.
pub const MAX_AUDIO_PRESET_PATH_LEN: usize = 4096;
/// Maximum number of named buses in one audio graph/preset.
pub const MAX_AUDIO_BUSES: usize = 128;
/// Maximum nesting depth of bus-to-parent chains (top-level bus has depth 1).
pub const MAX_AUDIO_BUS_DEPTH: usize = 16;
/// Maximum byte length of a bus name (UTF-8).
pub const MAX_AUDIO_BUS_NAME_LEN: usize = 128;
/// Maximum linear bus send/gain level (0 dB is 1.0; values are non-negative).
pub const MAX_AUDIO_BUS_GAIN: f32 = 256.0;

struct BusGraphInfo {
    parent: Vec<Option<usize>>,
    /// Deepest-first deterministic processing order (depth descending, name ascending).
    processing_order: Vec<usize>,
    /// Parent-first deterministic declaration order (depth ascending, name ascending).
    insertion_order: Vec<usize>,
}

fn validate_bus_name(name: &str) -> Result<(), AudioGraphError> {
    if name.is_empty() || name.len() > MAX_AUDIO_BUS_NAME_LEN || name.chars().any(char::is_control)
    {
        return Err(AudioGraphError::InvalidBusName(name.to_owned()));
    }
    Ok(())
}

fn validate_bus_gain(gain: f32) -> Result<(), AudioGraphError> {
    if !gain.is_finite() || !(0.0..=MAX_AUDIO_BUS_GAIN).contains(&gain) {
        return Err(AudioGraphError::InvalidBusGain(gain));
    }
    Ok(())
}

/// Validate a complete bus forest and compute deterministic traversal orders.
///
/// Errors are transactional: callers only mutate state after this succeeds.
fn validate_bus_graph(buses: &[&AudioBus]) -> Result<BusGraphInfo, AudioGraphError> {
    if buses.len() > MAX_AUDIO_BUSES {
        return Err(AudioGraphError::TooManyBuses {
            limit: MAX_AUDIO_BUSES,
            found: buses.len(),
        });
    }
    let mut names = std::collections::BTreeMap::new();
    for (index, bus) in buses.iter().enumerate() {
        validate_bus_name(&bus.name)?;
        validate_bus_gain(bus.gain)?;
        if names.insert(bus.name.as_str(), index).is_some() {
            return Err(AudioGraphError::DuplicateBus(bus.name.clone()));
        }
    }
    let mut parent = vec![None; buses.len()];
    for (index, bus) in buses.iter().enumerate() {
        if let Some(parent_name) = bus.parent.as_deref() {
            let parent_index = names
                .get(parent_name)
                .copied()
                .ok_or_else(|| AudioGraphError::UnknownBus(parent_name.to_owned()))?;
            if parent_index == index {
                return Err(AudioGraphError::BusCycle(format!(
                    "{} -> {}",
                    bus.name, bus.name
                )));
            }
            parent[index] = Some(parent_index);
        }
    }
    let mut depth = vec![0_usize; buses.len()];
    for start in 0..buses.len() {
        if depth[start] != 0 {
            continue;
        }
        let mut path: Vec<usize> = Vec::new();
        let mut current = Some(start);
        while let Some(index) = current {
            if depth[index] != 0 {
                break;
            }
            if let Some(position) = path.iter().position(|&existing| existing == index) {
                let mut cycle: Vec<&str> = path[position..]
                    .iter()
                    .map(|&item| buses[item].name.as_str())
                    .collect();
                if let Some(first) = cycle.first().copied() {
                    cycle.push(first);
                }
                return Err(AudioGraphError::BusCycle(cycle.join(" -> ")));
            }
            path.push(index);
            current = parent[index];
        }
        let base_depth = current
            .and_then(|index| depth.get(index).copied())
            .unwrap_or(0);
        for (offset, &index) in path.iter().rev().enumerate() {
            let value = base_depth + offset + 1;
            if value > MAX_AUDIO_BUS_DEPTH {
                return Err(AudioGraphError::BusDepthLimit {
                    limit: MAX_AUDIO_BUS_DEPTH,
                    depth: value,
                });
            }
            depth[index] = value;
        }
    }
    let mut processing_order: Vec<usize> = (0..buses.len()).collect();
    processing_order.sort_by(|&left, &right| {
        depth[right]
            .cmp(&depth[left])
            .then_with(|| buses[left].name.cmp(&buses[right].name))
    });
    let mut insertion_order: Vec<usize> = (0..buses.len()).collect();
    insertion_order.sort_by(|&left, &right| {
        depth[left]
            .cmp(&depth[right])
            .then_with(|| buses[left].name.cmp(&buses[right].name))
    });
    Ok(BusGraphInfo {
        parent,
        processing_order,
        insertion_order,
    })
}

fn collect_bus_declarations(stages: &[AudioStage]) -> Result<Vec<AudioBus>, AudioGraphError> {
    let mut buses = Vec::new();
    for stage in stages {
        if let AudioStage::Bus {
            name,
            parent,
            gain,
            muted,
            solo,
        } = stage
        {
            buses.push(AudioBus {
                name: name.clone(),
                parent: parent.clone(),
                gain: *gain,
                muted: *muted,
                solo: *solo,
            });
        }
    }
    if buses.len() > MAX_AUDIO_BUSES {
        return Err(AudioGraphError::TooManyBuses {
            limit: MAX_AUDIO_BUSES,
            found: buses.len(),
        });
    }
    Ok(buses)
}

fn validate_stage_bus_routes(
    stages: &[AudioStage],
    buses: &[AudioBus],
) -> Result<(), AudioGraphError> {
    for stage in stages {
        if let AudioStage::BusSend { bus, stage } = stage {
            match stage.as_ref() {
                AudioStage::Bus { .. } | AudioStage::BusSend { .. } => {
                    return Err(AudioGraphError::InvalidBusRoute(
                        "вложенные шины внутри bus_send запрещены".into(),
                    ));
                }
                _ => {}
            }
            if !buses.iter().any(|declared| declared.name == *bus) {
                return Err(AudioGraphError::UnknownBus(bus.clone()));
            }
        }
    }
    Ok(())
}

fn validate_preset_buses(stages: &[AudioStage]) -> Result<Vec<AudioBus>, AudioGraphError> {
    let buses = collect_bus_declarations(stages)?;
    let descriptors: Vec<&AudioBus> = buses.iter().collect();
    validate_bus_graph(&descriptors)?;
    validate_stage_bus_routes(stages, &buses)?;
    Ok(buses)
}

fn push_processor(
    graph: &mut AudioGraph,
    bus: Option<&str>,
    processor: impl AudioProcessor + 'static,
) -> Result<(), AudioGraphError> {
    if let Some(name) = bus {
        graph.push_to_bus(name, processor)
    } else {
        graph.push(processor);
        Ok(())
    }
}

#[allow(clippy::too_many_lines)] // Exhaustive AudioStage dispatch keeps processor construction in one place.
fn build_stage_into(
    graph: &mut AudioGraph,
    stage: &AudioStage,
    bus: Option<&str>,
) -> Result<(), AudioGraphError> {
    match stage {
        AudioStage::Bus { .. } => Ok(()),
        AudioStage::BusSend { bus: target, stage } => match stage.as_ref() {
            AudioStage::Bus { .. } | AudioStage::BusSend { .. } => Err(
                AudioGraphError::InvalidBusRoute("вложенные шины внутри bus_send запрещены".into()),
            ),
            inner => build_stage_into(graph, inner, Some(target)),
        },
        AudioStage::Sine {
            frequency,
            amplitude,
        } => push_processor(graph, bus, SineOscillator::new(*frequency, *amplitude)?),
        AudioStage::WhiteNoise { amplitude, seed } => {
            push_processor(graph, bus, WhiteNoise::new(*amplitude, *seed)?)
        }
        AudioStage::Gain { gain } => push_processor(graph, bus, Gain::new(*gain)?),
        AudioStage::Panner { pan } => push_processor(graph, bus, Panner::new(*pan)?),
        AudioStage::Biquad {
            filter,
            frequency,
            q,
            gain_db,
        } => push_processor(
            graph,
            bus,
            BiquadProcessor::new(
                *filter,
                f64::from(*frequency),
                f64::from(*q),
                f64::from(*gain_db),
            ),
        ),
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
            push_processor(graph, bus, SpatialProcessor::new(spatializer))
        }
        AudioStage::Clip { path, looping } => {
            let mut clip = AudioClipSource::from_wav(path)?;
            clip.set_loop(*looping);
            push_processor(graph, bus, clip)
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
                        mixer.add_source(WhiteNoise::new(*amplitude, *seed)?, source.gain)?;
                    }
                    AudioSourceStage::Clip { path, looping } => {
                        let mut clip = AudioClipSource::from_wav(path)?;
                        clip.set_loop(*looping);
                        mixer.add_source(clip, source.gain)?;
                    }
                }
            }
            push_processor(graph, bus, mixer)
        }
        AudioStage::Delay {
            delay_seconds,
            feedback,
            mix,
        } => push_processor(
            graph,
            bus,
            DelayProcessor::new(*delay_seconds, *feedback, *mix)?,
        ),
        AudioStage::Reverb {
            room_size,
            decay,
            damping,
            mix,
        } => push_processor(
            graph,
            bus,
            ReverbProcessor::new(*room_size, *decay, *damping, *mix)?,
        ),
        AudioStage::Compressor {
            threshold_db,
            ratio,
            attack_ms,
            release_ms,
            knee_db,
            makeup_gain_db,
            stereo_link,
        } => push_processor(
            graph,
            bus,
            CompressorProcessor::new(
                *threshold_db,
                *ratio,
                *attack_ms,
                *release_ms,
                *knee_db,
                *makeup_gain_db,
                *stereo_link,
            )?,
        ),
        AudioStage::Limiter {
            ceiling_db,
            release_ms,
        } => push_processor(graph, bus, LimiterProcessor::new(*ceiling_db, *release_ms)?),
    }
}

impl AudioPreset {
    fn validate_for_serialization(&self) -> Result<(), AudioGraphError> {
        self.spec.validate()?;
        if self.stages.len() > MAX_AUDIO_PRESET_STAGES {
            return Err(preset_error(format!(
                "preset.stages: too many stages ({} > {MAX_AUDIO_PRESET_STAGES})",
                self.stages.len()
            )));
        }
        for (index, stage) in self.stages.iter().enumerate() {
            let context = format!("stages[{index}]");
            validate_stage_values(stage, &context)?;
        }
        validate_preset_buses(&self.stages)?;
        Ok(())
    }

    /// Serialize the preset to a canonical deterministic schema-1 OGON [`OgonDocument`].
    ///
    /// The document has `#!ogon version 1.0`, `#!format "3tone.audio.preset"`,
    /// `#!schema "1"`, and exactly one `@AudioPreset preset` node with `spec`
    /// and `stages` attributes. Invalid in-memory state is rejected before any
    /// document is produced.
    pub fn to_ogon_document(&self) -> Result<OgonDocument, AudioGraphError> {
        self.validate_for_serialization()?;
        let mut custom = BTreeMap::new();
        custom.insert("format".to_owned(), AUDIO_PRESET_OGON_FORMAT.to_owned());
        custom.insert("schema".to_owned(), AUDIO_PRESET_OGON_SCHEMA.to_owned());
        let metadata = OgonMetadata {
            version: Some("1.0".to_owned()),
            author: None,
            description: None,
            custom,
        };

        let mut node = OgonNode::new("AudioPreset", "preset");
        node.attributes
            .insert("spec".to_owned(), spec_to_ogon(self.spec)?);
        let stages = self
            .stages
            .iter()
            .map(stage_to_ogon)
            .collect::<Result<Vec<_>, _>>()?;
        node.attributes
            .insert("stages".to_owned(), OgonValue::Array(stages));

        let mut document = OgonDocument::new();
        document.metadata = metadata;
        document
            .graph
            .add_node(node)
            .map_err(AudioGraphError::Ogon)?;
        Ok(document)
    }

    /// Parse a strict schema-1 OGON [`OgonDocument`] into a new audio preset.
    ///
    /// Metadata, node shape, attribute keys, stage entries, and all nested values
    /// are validated; unknown or missing fields, extra graph content, invalid
    /// numeric values, and exceeded limits are rejected without returning a
    /// partial preset.
    pub fn from_ogon_document(document: &OgonDocument) -> Result<Self, AudioGraphError> {
        validate_audio_preset_ogon_metadata(&document.metadata)?;
        if !document.schemas.is_empty() {
            return Err(serialization_error(
                "audio preset OGON document must not contain schemas",
            ));
        }
        if !document.graph.edges.is_empty() {
            return Err(serialization_error(
                "audio preset OGON document must not contain edges",
            ));
        }
        if !document.graph.data_blocks.is_empty()
            || !document.graph.tables.is_empty()
            || !document.graph.templates.is_empty()
        {
            return Err(serialization_error(
                "audio preset OGON document must not contain data/table/template blocks",
            ));
        }
        if document.graph.nodes.len() != 1 {
            return Err(serialization_error(
                "audio preset OGON document must contain exactly one node",
            ));
        }
        let node = document
            .graph
            .node_by_id("preset")
            .ok_or_else(|| serialization_error("audio preset OGON node 'preset' is missing"))?;
        if node.type_name != "AudioPreset" {
            return Err(serialization_error(format!(
                "audio preset OGON node type must be 'AudioPreset', got {:?}",
                node.type_name
            )));
        }
        if node.id != "preset" {
            return Err(serialization_error(format!(
                "audio preset OGON node id must be 'preset', got {:?}",
                node.id
            )));
        }
        expect_ogon_fields(&node.attributes, &["spec", "stages"], "preset")?;

        let spec = spec_from_ogon(
            node.attributes
                .get("spec")
                .ok_or_else(|| serialization_error("preset.spec: missing field"))?,
        )?;
        let stages_value = node
            .attributes
            .get("stages")
            .ok_or_else(|| serialization_error("preset.stages: missing field"))?;
        let OgonValue::Array(stage_values) = stages_value else {
            return Err(serialization_error("preset.stages: expected array"));
        };
        if stage_values.len() > MAX_AUDIO_PRESET_STAGES {
            return Err(preset_error(format!(
                "preset.stages: too many stages ({} > {MAX_AUDIO_PRESET_STAGES})",
                stage_values.len()
            )));
        }
        let mut stages = Vec::with_capacity(stage_values.len());
        for (index, stage_value) in stage_values.iter().enumerate() {
            let context = format!("stages[{index}]");
            let stage = stage_from_ogon(stage_value, &context)?;
            validate_stage_values(&stage, &context)?;
            stages.push(stage);
        }
        validate_preset_buses(&stages)?;
        Ok(Self { spec, stages })
    }

    /// Serialize the preset to a canonical deterministic schema-1 OGON string.
    ///
    /// The serialized text size is checked against [`MAX_AUDIO_PRESET_OGON_BYTES`].
    pub fn to_ogon_string(&self) -> Result<String, AudioGraphError> {
        let document = self.to_ogon_document()?;
        let text = document.to_ogon().map_err(AudioGraphError::Ogon)?;
        if text.len() > MAX_AUDIO_PRESET_OGON_BYTES {
            return Err(AudioGraphError::OgonTooLarge {
                size: text.len(),
                limit: MAX_AUDIO_PRESET_OGON_BYTES,
            });
        }
        Ok(text)
    }

    /// Parse a strict schema-1 OGON string into a new audio preset.
    ///
    /// JSON input, empty input, oversized input, malformed OGON, unknown/extra
    /// fields, invalid values, and exceeded limits are rejected with typed errors.
    pub fn from_ogon_string(text: &str) -> Result<Self, AudioGraphError> {
        if text.len() > MAX_AUDIO_PRESET_OGON_BYTES {
            return Err(AudioGraphError::OgonTooLarge {
                size: text.len(),
                limit: MAX_AUDIO_PRESET_OGON_BYTES,
            });
        }
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(serialization_error("audio preset OGON is empty"));
        }
        if trimmed.starts_with('{') || trimmed.starts_with('[') {
            return Err(AudioGraphError::JsonNotAllowed);
        }
        let document = OgonDocument::parse(text).map_err(AudioGraphError::Ogon)?;
        Self::from_ogon_document(&document)
    }

    /// Serialize the preset as pretty-printed JSON with `schema_version: 1`.
    ///
    /// Bus declarations/sends are additive stage kinds (`bus` and `bus_send`) in the same
    /// schema version, so presets without buses keep their exact historical format.
    pub fn to_json(&self) -> Result<String, AudioGraphError> {
        if self.stages.len() > MAX_AUDIO_PRESET_STAGES {
            return Err(preset_error(format!(
                "preset.stages: too many stages ({} > {MAX_AUDIO_PRESET_STAGES})",
                self.stages.len()
            )));
        }
        for (index, stage) in self.stages.iter().enumerate() {
            if let AudioStage::Mixer { sources } = stage {
                if sources.len() > MAX_AUDIO_MIXER_SOURCES {
                    return Err(preset_error(format!(
                        "stages[{index}]: too many mixer sources ({} > {MAX_AUDIO_MIXER_SOURCES})",
                        sources.len()
                    )));
                }
            }
        }
        validate_preset_buses(&self.stages)?;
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
        validate_preset_buses(&stages)?;
        Ok(Self { spec, stages })
    }

    /// Load and validate a preset from a JSON file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, AudioGraphError> {
        let text = std::fs::read_to_string(path)?;
        Self::from_json(&text)
    }

    /// Serialize the preset to a JSON file.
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
        for (index, stage) in self.stages.iter().enumerate() {
            let context = format!("stages[{index}]");
            validate_stage_values(stage, &context)?;
        }
        let buses = validate_preset_buses(&self.stages)?;
        let descriptors: Vec<&AudioBus> = buses.iter().collect();
        let info = validate_bus_graph(&descriptors)?;
        let mut graph = AudioGraph::new(self.spec)?;
        for index in info.insertion_order {
            graph.add_bus(buses[index].clone())?;
        }
        for stage in &self.stages {
            build_stage_into(&mut graph, stage, None)?;
        }
        graph.prepare()?;
        Ok(graph)
    }
}

fn source_stage_to_ogon(
    stage: &AudioSourceStage,
) -> Result<BTreeMap<String, OgonValue>, AudioGraphError> {
    let mut object = BTreeMap::new();
    match stage {
        AudioSourceStage::Sine {
            frequency,
            amplitude,
        } => {
            object.insert("type".to_owned(), OgonValue::String("sine".to_owned()));
            object.insert("frequency".to_owned(), ogon_f32_value(*frequency)?);
            object.insert("amplitude".to_owned(), ogon_f32_value(*amplitude)?);
        }
        AudioSourceStage::WhiteNoise { amplitude, seed } => {
            object.insert(
                "type".to_owned(),
                OgonValue::String("white_noise".to_owned()),
            );
            object.insert("amplitude".to_owned(), ogon_f32_value(*amplitude)?);
            object.insert(
                "seed".to_owned(),
                OgonValue::Int(
                    i64::try_from(*seed).map_err(|_| {
                        serialization_error("white noise seed out of OGON int range")
                    })?,
                ),
            );
        }
        AudioSourceStage::Clip { path, looping } => {
            object.insert("type".to_owned(), OgonValue::String("clip".to_owned()));
            object.insert("path".to_owned(), OgonValue::String(path.clone()));
            object.insert("looping".to_owned(), OgonValue::Bool(*looping));
        }
    }
    Ok(object)
}

fn mixer_source_to_ogon(source: &AudioMixerSource) -> Result<OgonValue, AudioGraphError> {
    let mut object = source_stage_to_ogon(&source.stage)?;
    object.insert("gain".to_owned(), ogon_f32_value(source.gain)?);
    Ok(OgonValue::Object(object))
}

#[allow(clippy::too_many_lines)] // Exhaustive AudioStage match keeps the OGON schema field mapping co-located.
fn stage_to_ogon(stage: &AudioStage) -> Result<OgonValue, AudioGraphError> {
    let mut object = BTreeMap::new();
    match stage {
        AudioStage::Sine {
            frequency,
            amplitude,
        } => {
            object.insert("type".to_owned(), OgonValue::String("sine".to_owned()));
            object.insert("frequency".to_owned(), ogon_f32_value(*frequency)?);
            object.insert("amplitude".to_owned(), ogon_f32_value(*amplitude)?);
        }
        AudioStage::WhiteNoise { amplitude, seed } => {
            object.insert(
                "type".to_owned(),
                OgonValue::String("white_noise".to_owned()),
            );
            object.insert("amplitude".to_owned(), ogon_f32_value(*amplitude)?);
            object.insert(
                "seed".to_owned(),
                OgonValue::Int(
                    i64::try_from(*seed).map_err(|_| {
                        serialization_error("white noise seed out of OGON int range")
                    })?,
                ),
            );
        }
        AudioStage::Gain { gain } => {
            object.insert("type".to_owned(), OgonValue::String("gain".to_owned()));
            object.insert("gain".to_owned(), ogon_f32_value(*gain)?);
        }
        AudioStage::Panner { pan } => {
            object.insert("type".to_owned(), OgonValue::String("panner".to_owned()));
            object.insert("pan".to_owned(), ogon_f32_value(*pan)?);
        }
        AudioStage::Biquad {
            filter,
            frequency,
            q,
            gain_db,
        } => {
            object.insert("type".to_owned(), OgonValue::String("biquad".to_owned()));
            object.insert(
                "filter".to_owned(),
                OgonValue::String(biquad_type_name(*filter).to_owned()),
            );
            object.insert("frequency".to_owned(), ogon_f32_value(*frequency)?);
            object.insert("q".to_owned(), ogon_f32_value(*q)?);
            object.insert("gain_db".to_owned(), ogon_f32_value(*gain_db)?);
        }
        AudioStage::Spatial {
            listener_position,
            listener_forward,
            listener_up,
            source_position,
        } => {
            object.insert("type".to_owned(), OgonValue::String("spatial".to_owned()));
            object.insert(
                "listener_position".to_owned(),
                point_to_ogon(*listener_position)?,
            );
            object.insert(
                "listener_forward".to_owned(),
                point_to_ogon(*listener_forward)?,
            );
            object.insert("listener_up".to_owned(), point_to_ogon(*listener_up)?);
            object.insert(
                "source_position".to_owned(),
                point_to_ogon(*source_position)?,
            );
        }
        AudioStage::Clip { path, looping } => {
            object.insert("type".to_owned(), OgonValue::String("clip".to_owned()));
            object.insert("path".to_owned(), OgonValue::String(path.clone()));
            object.insert("looping".to_owned(), OgonValue::Bool(*looping));
        }
        AudioStage::Mixer { sources } => {
            object.insert("type".to_owned(), OgonValue::String("mixer".to_owned()));
            let sources = sources
                .iter()
                .map(mixer_source_to_ogon)
                .collect::<Result<Vec<_>, _>>()?;
            object.insert("sources".to_owned(), OgonValue::Array(sources));
        }
        AudioStage::Delay {
            delay_seconds,
            feedback,
            mix,
        } => {
            object.insert("type".to_owned(), OgonValue::String("delay".to_owned()));
            object.insert("delay_seconds".to_owned(), ogon_f32_value(*delay_seconds)?);
            object.insert("feedback".to_owned(), ogon_f32_value(*feedback)?);
            object.insert("mix".to_owned(), ogon_f32_value(*mix)?);
        }
        AudioStage::Reverb {
            room_size,
            decay,
            damping,
            mix,
        } => {
            object.insert("type".to_owned(), OgonValue::String("reverb".to_owned()));
            object.insert("room_size".to_owned(), ogon_f32_value(*room_size)?);
            object.insert("decay".to_owned(), ogon_f32_value(*decay)?);
            object.insert("damping".to_owned(), ogon_f32_value(*damping)?);
            object.insert("mix".to_owned(), ogon_f32_value(*mix)?);
        }
        AudioStage::Compressor {
            threshold_db,
            ratio,
            attack_ms,
            release_ms,
            knee_db,
            makeup_gain_db,
            stereo_link,
        } => {
            object.insert(
                "type".to_owned(),
                OgonValue::String("compressor".to_owned()),
            );
            object.insert("threshold_db".to_owned(), ogon_f32_value(*threshold_db)?);
            object.insert("ratio".to_owned(), ogon_f32_value(*ratio)?);
            object.insert("attack_ms".to_owned(), ogon_f32_value(*attack_ms)?);
            object.insert("release_ms".to_owned(), ogon_f32_value(*release_ms)?);
            object.insert("knee_db".to_owned(), ogon_f32_value(*knee_db)?);
            object.insert(
                "makeup_gain_db".to_owned(),
                ogon_f32_value(*makeup_gain_db)?,
            );
            object.insert("stereo_link".to_owned(), OgonValue::Bool(*stereo_link));
        }
        AudioStage::Limiter {
            ceiling_db,
            release_ms,
        } => {
            object.insert("type".to_owned(), OgonValue::String("limiter".to_owned()));
            object.insert("ceiling_db".to_owned(), ogon_f32_value(*ceiling_db)?);
            object.insert("release_ms".to_owned(), ogon_f32_value(*release_ms)?);
        }
        AudioStage::Bus {
            name,
            parent,
            gain,
            muted,
            solo,
        } => {
            object.insert("type".to_owned(), OgonValue::String("bus".to_owned()));
            object.insert("name".to_owned(), OgonValue::String(name.clone()));
            let parent_value = match parent {
                Some(parent) => OgonValue::String(parent.clone()),
                None => OgonValue::Null,
            };
            object.insert("parent".to_owned(), parent_value);
            object.insert("gain".to_owned(), ogon_f32_value(*gain)?);
            object.insert("muted".to_owned(), OgonValue::Bool(*muted));
            object.insert("solo".to_owned(), OgonValue::Bool(*solo));
        }
        AudioStage::BusSend { bus, stage } => {
            object.insert("type".to_owned(), OgonValue::String("bus_send".to_owned()));
            object.insert("bus".to_owned(), OgonValue::String(bus.clone()));
            object.insert("stage".to_owned(), stage_to_ogon(stage)?);
        }
    }
    Ok(OgonValue::Object(object))
}

fn mixer_source_from_ogon(
    value: &OgonValue,
    context: &str,
) -> Result<AudioMixerSource, AudioGraphError> {
    let object = ogon_object(value, context)?;
    let kind = ogon_string_attr(object, "type", context)?;
    match kind.as_str() {
        "sine" => {
            expect_ogon_fields(object, &["type", "frequency", "amplitude", "gain"], context)?;
            Ok(AudioMixerSource {
                stage: AudioSourceStage::Sine {
                    frequency: ogon_f32_attr(object, "frequency", context)?,
                    amplitude: ogon_f32_attr(object, "amplitude", context)?,
                },
                gain: ogon_f32_attr(object, "gain", context)?,
            })
        }
        "white_noise" => {
            expect_ogon_fields(object, &["type", "amplitude", "seed", "gain"], context)?;
            Ok(AudioMixerSource {
                stage: AudioSourceStage::WhiteNoise {
                    amplitude: ogon_f32_attr(object, "amplitude", context)?,
                    seed: ogon_u64_attr(object, "seed", context)?,
                },
                gain: ogon_f32_attr(object, "gain", context)?,
            })
        }
        "clip" => {
            expect_ogon_fields(object, &["type", "path", "looping", "gain"], context)?;
            Ok(AudioMixerSource {
                stage: AudioSourceStage::Clip {
                    path: ogon_string_attr(object, "path", context)?,
                    looping: ogon_bool_attr(object, "looping", context)?,
                },
                gain: ogon_f32_attr(object, "gain", context)?,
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

#[allow(clippy::too_many_lines)] // Exhaustive AudioStage match keeps strict OGON validation local to each variant.
fn stage_from_ogon(value: &OgonValue, context: &str) -> Result<AudioStage, AudioGraphError> {
    let object = ogon_object(value, context)?;
    let kind = ogon_string_attr(object, "type", context)?;
    match kind.as_str() {
        "sine" => {
            expect_ogon_fields(object, &["type", "frequency", "amplitude"], context)?;
            Ok(AudioStage::Sine {
                frequency: ogon_f32_attr(object, "frequency", context)?,
                amplitude: ogon_f32_attr(object, "amplitude", context)?,
            })
        }
        "white_noise" => {
            expect_ogon_fields(object, &["type", "amplitude", "seed"], context)?;
            Ok(AudioStage::WhiteNoise {
                amplitude: ogon_f32_attr(object, "amplitude", context)?,
                seed: ogon_u64_attr(object, "seed", context)?,
            })
        }
        "gain" => {
            expect_ogon_fields(object, &["type", "gain"], context)?;
            Ok(AudioStage::Gain {
                gain: ogon_f32_attr(object, "gain", context)?,
            })
        }
        "panner" => {
            expect_ogon_fields(object, &["type", "pan"], context)?;
            Ok(AudioStage::Panner {
                pan: ogon_f32_attr(object, "pan", context)?,
            })
        }
        "biquad" => {
            expect_ogon_fields(
                object,
                &["type", "filter", "frequency", "q", "gain_db"],
                context,
            )?;
            let filter_name = ogon_string_attr(object, "filter", context)?;
            let filter = biquad_type_from_name(&filter_name).ok_or_else(|| {
                serialization_error(format!("{context}: unknown filter type {filter_name}"))
            })?;
            Ok(AudioStage::Biquad {
                filter,
                frequency: ogon_f32_attr(object, "frequency", context)?,
                q: ogon_f32_attr(object, "q", context)?,
                gain_db: ogon_f32_attr(object, "gain_db", context)?,
            })
        }
        "spatial" => {
            expect_ogon_fields(
                object,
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
                listener_position: point_from_ogon(
                    object.get("listener_position").ok_or_else(|| {
                        serialization_error(format!("{context}: missing field listener_position"))
                    })?,
                    &format!("{context}.listener_position"),
                )?,
                listener_forward: point_from_ogon(
                    object.get("listener_forward").ok_or_else(|| {
                        serialization_error(format!("{context}: missing field listener_forward"))
                    })?,
                    &format!("{context}.listener_forward"),
                )?,
                listener_up: point_from_ogon(
                    object.get("listener_up").ok_or_else(|| {
                        serialization_error(format!("{context}: missing field listener_up"))
                    })?,
                    &format!("{context}.listener_up"),
                )?,
                source_position: point_from_ogon(
                    object.get("source_position").ok_or_else(|| {
                        serialization_error(format!("{context}: missing field source_position"))
                    })?,
                    &format!("{context}.source_position"),
                )?,
            })
        }
        "clip" => {
            expect_ogon_fields(object, &["type", "path", "looping"], context)?;
            Ok(AudioStage::Clip {
                path: ogon_string_attr(object, "path", context)?,
                looping: ogon_bool_attr(object, "looping", context)?,
            })
        }
        "mixer" => {
            expect_ogon_fields(object, &["type", "sources"], context)?;
            let source_values = ogon_array(
                object.get("sources").ok_or_else(|| {
                    serialization_error(format!("{context}: missing field sources"))
                })?,
                &format!("{context}.sources"),
            )?;
            let mut sources = Vec::with_capacity(source_values.len());
            for (index, source_value) in source_values.iter().enumerate() {
                sources.push(mixer_source_from_ogon(
                    source_value,
                    &format!("{context}.sources[{index}]"),
                )?);
            }
            Ok(AudioStage::Mixer { sources })
        }
        "delay" => {
            expect_ogon_fields(
                object,
                &["type", "delay_seconds", "feedback", "mix"],
                context,
            )?;
            Ok(AudioStage::Delay {
                delay_seconds: ogon_f32_attr(object, "delay_seconds", context)?,
                feedback: ogon_f32_attr(object, "feedback", context)?,
                mix: ogon_f32_attr(object, "mix", context)?,
            })
        }
        "reverb" => {
            expect_ogon_fields(
                object,
                &["type", "room_size", "decay", "damping", "mix"],
                context,
            )?;
            Ok(AudioStage::Reverb {
                room_size: ogon_f32_attr(object, "room_size", context)?,
                decay: ogon_f32_attr(object, "decay", context)?,
                damping: ogon_f32_attr(object, "damping", context)?,
                mix: ogon_f32_attr(object, "mix", context)?,
            })
        }
        "compressor" => {
            expect_ogon_fields(
                object,
                &[
                    "type",
                    "threshold_db",
                    "ratio",
                    "attack_ms",
                    "release_ms",
                    "knee_db",
                    "makeup_gain_db",
                    "stereo_link",
                ],
                context,
            )?;
            Ok(AudioStage::Compressor {
                threshold_db: ogon_f32_attr(object, "threshold_db", context)?,
                ratio: ogon_f32_attr(object, "ratio", context)?,
                attack_ms: ogon_f32_attr(object, "attack_ms", context)?,
                release_ms: ogon_f32_attr(object, "release_ms", context)?,
                knee_db: ogon_f32_attr(object, "knee_db", context)?,
                makeup_gain_db: ogon_f32_attr(object, "makeup_gain_db", context)?,
                stereo_link: ogon_bool_attr(object, "stereo_link", context)?,
            })
        }
        "limiter" => {
            expect_ogon_fields(object, &["type", "ceiling_db", "release_ms"], context)?;
            Ok(AudioStage::Limiter {
                ceiling_db: ogon_f32_attr(object, "ceiling_db", context)?,
                release_ms: ogon_f32_attr(object, "release_ms", context)?,
            })
        }
        "bus" => {
            expect_ogon_fields(
                object,
                &["type", "name", "parent", "gain", "muted", "solo"],
                context,
            )?;
            Ok(AudioStage::Bus {
                name: ogon_string_attr(object, "name", context)?,
                parent: ogon_optional_string_attr(object, "parent", context)?,
                gain: ogon_f32_attr(object, "gain", context)?,
                muted: ogon_bool_attr(object, "muted", context)?,
                solo: ogon_bool_attr(object, "solo", context)?,
            })
        }
        "bus_send" => {
            expect_ogon_fields(object, &["type", "bus", "stage"], context)?;
            let bus = ogon_string_attr(object, "bus", context)?;
            let nested_value = object
                .get("stage")
                .ok_or_else(|| serialization_error(format!("{context}: missing field stage")))?;
            let nested = stage_from_ogon(nested_value, &format!("{context}.stage"))?;
            match nested {
                AudioStage::Bus { .. } | AudioStage::BusSend { .. } => {
                    Err(AudioGraphError::InvalidBusRoute(format!(
                        "{context}: nested bus stages are not allowed in bus_send"
                    )))
                }
                stage => Ok(AudioStage::BusSend {
                    bus,
                    stage: Box::new(stage),
                }),
            }
        }
        _ => Err(serialization_error(format!(
            "{context}: unknown stage type {kind}"
        ))),
    }
}

fn validate_audio_preset_ogon_metadata(metadata: &OgonMetadata) -> Result<(), AudioGraphError> {
    match metadata.version.as_deref() {
        Some("1.0") => {}
        Some(other) => {
            return Err(serialization_error(format!(
                "audio preset OGON version must be \"1.0\", got {other:?}"
            )))
        }
        None => {
            return Err(serialization_error(
                "audio preset OGON metadata is missing #!ogon version 1.0",
            ))
        }
    }
    let format = metadata
        .custom
        .get("format")
        .ok_or_else(|| serialization_error("audio preset OGON metadata is missing #!format"))?;
    if format != AUDIO_PRESET_OGON_FORMAT {
        return Err(serialization_error(format!(
            "audio preset OGON format must be {AUDIO_PRESET_OGON_FORMAT:?}, got {format:?}"
        )));
    }
    let schema = metadata
        .custom
        .get("schema")
        .ok_or_else(|| serialization_error("audio preset OGON metadata is missing #!schema"))?;
    if schema != AUDIO_PRESET_OGON_SCHEMA {
        return Err(serialization_error(format!(
            "audio preset OGON schema must be {AUDIO_PRESET_OGON_SCHEMA:?}, got {schema:?}"
        )));
    }
    let allowed_custom = ["format", "schema"];
    for key in metadata.custom.keys() {
        if !allowed_custom.iter().any(|name| name == &key.as_str()) {
            return Err(serialization_error(format!(
                "audio preset OGON metadata has unsupported field #!{key}"
            )));
        }
    }
    if metadata.author.is_some() {
        return Err(serialization_error(
            "audio preset OGON metadata must not contain #!author",
        ));
    }
    if metadata.description.is_some() {
        return Err(serialization_error(
            "audio preset OGON metadata must not contain #!description",
        ));
    }
    Ok(())
}

fn expect_ogon_fields(
    attributes: &BTreeMap<String, OgonValue>,
    fields: &[&str],
    context: &str,
) -> Result<(), AudioGraphError> {
    for key in attributes.keys() {
        if !fields.contains(&key.as_str()) {
            return Err(serialization_error(format!(
                "{context}: unknown field {key}"
            )));
        }
    }
    for name in fields {
        if !attributes.contains_key(*name) {
            return Err(serialization_error(format!(
                "{context}: missing field {name}"
            )));
        }
    }
    Ok(())
}

fn ogon_f32(value: &OgonValue, context: &str) -> Result<f32, AudioGraphError> {
    let number = match value {
        OgonValue::Float(number) => *number,
        OgonValue::Int(number) => *number as f64,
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

fn ogon_u64(value: &OgonValue, context: &str) -> Result<u64, AudioGraphError> {
    match value {
        OgonValue::Int(number) if *number >= 0 => Ok(*number as u64),
        _ => Err(serialization_error(format!(
            "{context}: expected non-negative integer"
        ))),
    }
}

fn ogon_bool(value: &OgonValue, context: &str) -> Result<bool, AudioGraphError> {
    match value {
        OgonValue::Bool(flag) => Ok(*flag),
        _ => Err(serialization_error(format!("{context}: expected boolean"))),
    }
}

fn ogon_string<'a>(value: &'a OgonValue, context: &str) -> Result<&'a str, AudioGraphError> {
    match value {
        OgonValue::String(text) => Ok(text),
        _ => Err(serialization_error(format!("{context}: expected string"))),
    }
}

fn ogon_object<'a>(
    value: &'a OgonValue,
    context: &str,
) -> Result<&'a BTreeMap<String, OgonValue>, AudioGraphError> {
    match value {
        OgonValue::Object(entries) => Ok(entries),
        _ => Err(serialization_error(format!("{context}: expected object"))),
    }
}

fn ogon_array<'a>(value: &'a OgonValue, context: &str) -> Result<&'a [OgonValue], AudioGraphError> {
    match value {
        OgonValue::Array(values) => Ok(values.as_slice()),
        _ => Err(serialization_error(format!("{context}: expected array"))),
    }
}

fn ogon_f32_attr(
    attributes: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<f32, AudioGraphError> {
    let value = attributes
        .get(key)
        .ok_or_else(|| serialization_error(format!("{context}: missing field {key}")))?;
    ogon_f32(value, &format!("{context}.{key}"))
}

fn ogon_u64_attr(
    attributes: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<u64, AudioGraphError> {
    let value = attributes
        .get(key)
        .ok_or_else(|| serialization_error(format!("{context}: missing field {key}")))?;
    ogon_u64(value, &format!("{context}.{key}"))
}

fn ogon_bool_attr(
    attributes: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<bool, AudioGraphError> {
    let value = attributes
        .get(key)
        .ok_or_else(|| serialization_error(format!("{context}: missing field {key}")))?;
    ogon_bool(value, &format!("{context}.{key}"))
}

fn ogon_string_attr(
    attributes: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<String, AudioGraphError> {
    let value = attributes
        .get(key)
        .ok_or_else(|| serialization_error(format!("{context}: missing field {key}")))?;
    Ok(ogon_string(value, &format!("{context}.{key}"))?.to_owned())
}

fn ogon_optional_string_attr(
    attributes: &BTreeMap<String, OgonValue>,
    key: &str,
    context: &str,
) -> Result<Option<String>, AudioGraphError> {
    let value = attributes
        .get(key)
        .ok_or_else(|| serialization_error(format!("{context}: missing field {key}")))?;
    match value {
        OgonValue::Null => Ok(None),
        OgonValue::String(text) => Ok(Some(text.clone())),
        _ => Err(serialization_error(format!(
            "{context}.{key}: expected string or null"
        ))),
    }
}

fn ogon_f32_value(value: f32) -> Result<OgonValue, AudioGraphError> {
    if !value.is_finite() {
        return Err(serialization_error("non-finite f32 value"));
    }
    Ok(OgonValue::Float(f64::from(value)))
}

fn spec_to_ogon(spec: AudioSpec) -> Result<OgonValue, AudioGraphError> {
    let mut object = BTreeMap::new();
    object.insert(
        "sample_rate".to_owned(),
        OgonValue::Int(i64::from(spec.sample_rate)),
    );
    object.insert(
        "channels".to_owned(),
        OgonValue::Int(i64::from(spec.channels)),
    );
    object.insert(
        "block_size".to_owned(),
        OgonValue::Int(i64::from(spec.block_size)),
    );
    Ok(OgonValue::Object(object))
}

fn spec_from_ogon(value: &OgonValue) -> Result<AudioSpec, AudioGraphError> {
    let object = ogon_object(value, "spec")?;
    expect_ogon_fields(object, &["sample_rate", "channels", "block_size"], "spec")?;
    let sample_rate = u32::try_from(ogon_u64_attr(object, "sample_rate", "spec")?)
        .map_err(|_| serialization_error("spec.sample_rate out of range"))?;
    let channels = u16::try_from(ogon_u64_attr(object, "channels", "spec")?)
        .map_err(|_| serialization_error("spec.channels out of range"))?;
    let block_size = u16::try_from(ogon_u64_attr(object, "block_size", "spec")?)
        .map_err(|_| serialization_error("spec.block_size out of range"))?;
    let spec = AudioSpec {
        sample_rate,
        channels,
        block_size,
    };
    Ok(spec.validate()?)
}

fn point_to_ogon(point: [f32; 3]) -> Result<OgonValue, AudioGraphError> {
    Ok(OgonValue::Array(vec![
        ogon_f32_value(point[0])?,
        ogon_f32_value(point[1])?,
        ogon_f32_value(point[2])?,
    ]))
}

fn point_from_ogon(value: &OgonValue, context: &str) -> Result<[f32; 3], AudioGraphError> {
    let values = ogon_array(value, context)?;
    if values.len() != 3 {
        return Err(serialization_error(format!(
            "{context}: expected array of 3 numbers"
        )));
    }
    Ok([
        ogon_f32(&values[0], context)?,
        ogon_f32(&values[1], context)?,
        ogon_f32(&values[2], context)?,
    ])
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

#[allow(clippy::too_many_lines)] // Exhaustive AudioStage match keeps the JSON schema field mapping co-located.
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
        AudioStage::Delay {
            delay_seconds,
            feedback,
            mix,
        } => {
            insert_json(&mut object, "type", json::Value::string("delay"))?;
            insert_json(&mut object, "delay_seconds", f32_json(*delay_seconds)?)?;
            insert_json(&mut object, "feedback", f32_json(*feedback)?)?;
            insert_json(&mut object, "mix", f32_json(*mix)?)?;
        }
        AudioStage::Reverb {
            room_size,
            decay,
            damping,
            mix,
        } => {
            insert_json(&mut object, "type", json::Value::string("reverb"))?;
            insert_json(&mut object, "room_size", f32_json(*room_size)?)?;
            insert_json(&mut object, "decay", f32_json(*decay)?)?;
            insert_json(&mut object, "damping", f32_json(*damping)?)?;
            insert_json(&mut object, "mix", f32_json(*mix)?)?;
        }
        AudioStage::Compressor {
            threshold_db,
            ratio,
            attack_ms,
            release_ms,
            knee_db,
            makeup_gain_db,
            stereo_link,
        } => {
            insert_json(&mut object, "type", json::Value::string("compressor"))?;
            insert_json(&mut object, "threshold_db", f32_json(*threshold_db)?)?;
            insert_json(&mut object, "ratio", f32_json(*ratio)?)?;
            insert_json(&mut object, "attack_ms", f32_json(*attack_ms)?)?;
            insert_json(&mut object, "release_ms", f32_json(*release_ms)?)?;
            insert_json(&mut object, "knee_db", f32_json(*knee_db)?)?;
            insert_json(&mut object, "makeup_gain_db", f32_json(*makeup_gain_db)?)?;
            insert_json(&mut object, "stereo_link", json::Value::Bool(*stereo_link))?;
        }
        AudioStage::Limiter {
            ceiling_db,
            release_ms,
        } => {
            insert_json(&mut object, "type", json::Value::string("limiter"))?;
            insert_json(&mut object, "ceiling_db", f32_json(*ceiling_db)?)?;
            insert_json(&mut object, "release_ms", f32_json(*release_ms)?)?;
        }
        AudioStage::Bus {
            name,
            parent,
            gain,
            muted,
            solo,
        } => {
            insert_json(&mut object, "type", json::Value::string("bus"))?;
            insert_json(&mut object, "name", json::Value::string(name))?;
            let parent_value = match parent {
                Some(parent) => json::Value::string(parent),
                None => json::Value::Null,
            };
            insert_json(&mut object, "parent", parent_value)?;
            insert_json(&mut object, "gain", f32_json(*gain)?)?;
            insert_json(&mut object, "muted", json::Value::Bool(*muted))?;
            insert_json(&mut object, "solo", json::Value::Bool(*solo))?;
        }
        AudioStage::BusSend { bus, stage } => {
            insert_json(&mut object, "type", json::Value::string("bus_send"))?;
            insert_json(&mut object, "bus", json::Value::string(bus))?;
            insert_json(&mut object, "stage", stage_to_json(stage)?)?;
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

fn optional_string_field(
    value: &json::Value,
    key: &str,
    context: &str,
) -> Result<Option<String>, AudioGraphError> {
    match field(value, key, context)? {
        json::Value::Null => Ok(None),
        json::Value::String(text) => Ok(Some(text.clone())),
        _ => Err(serialization_error(format!(
            "{context}.{key}: expected string or null"
        ))),
    }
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

#[allow(clippy::too_many_lines)] // Exhaustive AudioStage match keeps strict JSON validation local to each variant.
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
        "delay" => {
            expect_fields(
                value,
                &["type", "delay_seconds", "feedback", "mix"],
                context,
            )?;
            Ok(AudioStage::Delay {
                delay_seconds: f32_field(value, "delay_seconds", context)?,
                feedback: f32_field(value, "feedback", context)?,
                mix: f32_field(value, "mix", context)?,
            })
        }
        "reverb" => {
            expect_fields(
                value,
                &["type", "room_size", "decay", "damping", "mix"],
                context,
            )?;
            Ok(AudioStage::Reverb {
                room_size: f32_field(value, "room_size", context)?,
                decay: f32_field(value, "decay", context)?,
                damping: f32_field(value, "damping", context)?,
                mix: f32_field(value, "mix", context)?,
            })
        }
        "compressor" => {
            expect_fields(
                value,
                &[
                    "type",
                    "threshold_db",
                    "ratio",
                    "attack_ms",
                    "release_ms",
                    "knee_db",
                    "makeup_gain_db",
                    "stereo_link",
                ],
                context,
            )?;
            Ok(AudioStage::Compressor {
                threshold_db: f32_field(value, "threshold_db", context)?,
                ratio: f32_field(value, "ratio", context)?,
                attack_ms: f32_field(value, "attack_ms", context)?,
                release_ms: f32_field(value, "release_ms", context)?,
                knee_db: f32_field(value, "knee_db", context)?,
                makeup_gain_db: f32_field(value, "makeup_gain_db", context)?,
                stereo_link: bool_field(value, "stereo_link", context)?,
            })
        }
        "limiter" => {
            expect_fields(value, &["type", "ceiling_db", "release_ms"], context)?;
            Ok(AudioStage::Limiter {
                ceiling_db: f32_field(value, "ceiling_db", context)?,
                release_ms: f32_field(value, "release_ms", context)?,
            })
        }
        "bus" => bus_declaration_from_json(value, context),
        "bus_send" => bus_send_from_json(value, context),
        _ => Err(serialization_error(format!(
            "{context}: unknown stage type {kind}"
        ))),
    }
}

fn bus_declaration_from_json(
    value: &json::Value,
    context: &str,
) -> Result<AudioStage, AudioGraphError> {
    expect_fields(
        value,
        &["type", "name", "parent", "gain", "muted", "solo"],
        context,
    )?;
    Ok(AudioStage::Bus {
        name: string_field(value, "name", context)?.to_owned(),
        parent: optional_string_field(value, "parent", context)?,
        gain: f32_field(value, "gain", context)?,
        muted: bool_field(value, "muted", context)?,
        solo: bool_field(value, "solo", context)?,
    })
}

fn bus_send_from_json(value: &json::Value, context: &str) -> Result<AudioStage, AudioGraphError> {
    expect_fields(value, &["type", "bus", "stage"], context)?;
    let bus = string_field(value, "bus", context)?.to_owned();
    let nested = stage_from_json(field(value, "stage", context)?, &format!("{context}.stage"))?;
    match nested {
        AudioStage::Bus { .. } | AudioStage::BusSend { .. } => {
            Err(AudioGraphError::InvalidBusRoute(format!(
                "{context}: nested bus stages are not allowed in bus_send"
            )))
        }
        stage => Ok(AudioStage::BusSend {
            bus,
            stage: Box::new(stage),
        }),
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

#[allow(clippy::too_many_lines)] // Exhaustive AudioStage match keeps per-variant numeric bounds and errors together.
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
        AudioStage::Delay {
            delay_seconds,
            feedback,
            mix,
        } => {
            if !delay_seconds.is_finite() || !(0.0..=10.0).contains(delay_seconds) {
                return Err(preset_error(format!(
                    "{context}: invalid delay_seconds (expected finite 0..=10)"
                )));
            }
            if !feedback.is_finite() || !(0.0..1.0).contains(feedback) {
                return Err(preset_error(format!(
                    "{context}: invalid feedback (expected finite 0..<1)"
                )));
            }
            if !mix.is_finite() || !(0.0..=1.0).contains(mix) {
                return Err(preset_error(format!(
                    "{context}: invalid mix (expected finite 0..=1)"
                )));
            }
            Ok(())
        }
        AudioStage::Reverb {
            room_size,
            decay,
            damping,
            mix,
        } => {
            if !room_size.is_finite() || !(0.0..=1.0).contains(room_size) {
                return Err(preset_error(format!(
                    "{context}: invalid room_size (expected finite 0..=1)"
                )));
            }
            if !decay.is_finite() || *decay <= 0.0 || *decay > 20.0 {
                return Err(preset_error(format!(
                    "{context}: invalid decay (expected finite >0 and <=20)"
                )));
            }
            if !damping.is_finite() || !(0.0..=1.0).contains(damping) {
                return Err(preset_error(format!(
                    "{context}: invalid damping (expected finite 0..=1)"
                )));
            }
            if !mix.is_finite() || !(0.0..=1.0).contains(mix) {
                return Err(preset_error(format!(
                    "{context}: invalid mix (expected finite 0..=1)"
                )));
            }
            Ok(())
        }
        AudioStage::Compressor {
            threshold_db,
            ratio,
            attack_ms,
            release_ms,
            knee_db,
            makeup_gain_db,
            stereo_link: _,
        } => {
            if !threshold_db.is_finite() || !(-120.0..=0.0).contains(threshold_db) {
                return Err(preset_error(format!(
                    "{context}: invalid threshold_db (expected finite -120..=0)"
                )));
            }
            if !ratio.is_finite() || !(1.0..=20.0).contains(ratio) {
                return Err(preset_error(format!(
                    "{context}: invalid ratio (expected finite 1..=20)"
                )));
            }
            if !attack_ms.is_finite() || !(0.0..=5000.0).contains(attack_ms) {
                return Err(preset_error(format!(
                    "{context}: invalid attack_ms (expected finite 0..=5000)"
                )));
            }
            if !release_ms.is_finite() || !(0.0..=10_000.0).contains(release_ms) {
                return Err(preset_error(format!(
                    "{context}: invalid release_ms (expected finite 0..=10000)"
                )));
            }
            if !knee_db.is_finite() || !(0.0..=48.0).contains(knee_db) {
                return Err(preset_error(format!(
                    "{context}: invalid knee_db (expected finite 0..=48)"
                )));
            }
            if !makeup_gain_db.is_finite() || !(0.0..=60.0).contains(makeup_gain_db) {
                return Err(preset_error(format!(
                    "{context}: invalid makeup_gain_db (expected finite 0..=60)"
                )));
            }
            Ok(())
        }
        AudioStage::Limiter {
            ceiling_db,
            release_ms,
        } => {
            if !ceiling_db.is_finite() || !(-60.0..=0.0).contains(ceiling_db) {
                return Err(preset_error(format!(
                    "{context}: invalid ceiling_db (expected finite -60..=0)"
                )));
            }
            if !release_ms.is_finite() || !(0.0..=10_000.0).contains(release_ms) {
                return Err(preset_error(format!(
                    "{context}: invalid release_ms (expected finite 0..=10000)"
                )));
            }
            Ok(())
        }
        AudioStage::Bus { .. } | AudioStage::BusSend { .. } => {
            validate_bus_stage_values(stage, context)
        }
    }
}

fn validate_bus_stage_values(stage: &AudioStage, context: &str) -> Result<(), AudioGraphError> {
    match stage {
        AudioStage::Bus {
            name, parent, gain, ..
        } => {
            validate_bus_name(name)?;
            validate_bus_gain(*gain)?;
            if let Some(parent) = parent {
                validate_bus_name(parent)?;
            }
            Ok(())
        }
        AudioStage::BusSend { bus, stage } => {
            validate_bus_name(bus)?;
            match stage.as_ref() {
                AudioStage::Bus { .. } | AudioStage::BusSend { .. } => {
                    Err(AudioGraphError::InvalidBusRoute(format!(
                        "{context}: nested bus stages are not allowed in bus_send"
                    )))
                }
                inner => validate_stage_values(inner, context),
            }
        }
        _ => Ok(()),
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
        let Err(err) = too_many_stages.build() else {
            panic!("expected stage limit error")
        };
        assert!(matches!(err, AudioGraphError::Preset(_)));
        // to_json()() also validates preset limits, so it should also reject too many stages
        assert!(too_many_stages.to_json().is_err());
        // from_json should also reject invalid presets, but we can't get valid JSON from to_json
        // for an invalid preset. The build() check above already verifies the limit is enforced.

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
        let Err(err) = too_many_sources.build() else {
            panic!("expected mixer source limit error")
        };
        assert!(matches!(err, AudioGraphError::Preset(_)));
        // to_json()() also validates preset limits, so it should also reject too many sources
        assert!(too_many_sources.to_json().is_err());

        let long_path = "a".repeat(MAX_AUDIO_PRESET_PATH_LEN + 1);
        let bad_path = AudioPreset {
            spec: spec(),
            stages: vec![AudioStage::Clip {
                path: long_path,
                looping: false,
            }],
        };
        let Err(err) = bad_path.build() else {
            panic!("expected clip path length error")
        };
        assert!(matches!(err, AudioGraphError::Preset(_)));
    }

    #[test]
    fn preset_accepts_new_max_boundaries_symbolically() {
        let max_stages = AudioPreset {
            spec: spec(),
            stages: vec![AudioStage::Gain { gain: 1.0 }; MAX_AUDIO_PRESET_STAGES],
        };
        assert!(max_stages.to_json().is_ok());

        let max_sources = AudioPreset {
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
                    MAX_AUDIO_MIXER_SOURCES
                ],
            }],
        };
        assert!(max_sources.to_json().is_ok());

        let max_path = "p".repeat(MAX_AUDIO_PRESET_PATH_LEN);
        let path_preset = AudioPreset {
            spec: spec(),
            stages: vec![AudioStage::Clip {
                path: max_path,
                looping: false,
            }],
        };
        // Path length is valid at preset validation level; build may fail later because
        // the file does not exist, but must not fail with a path-length preset error.
        assert!(path_preset.to_json().is_ok());
        let Err(build_err) = path_preset.build() else {
            panic!("expected missing-file error for max-length clip path");
        };
        assert!(!matches!(build_err, AudioGraphError::Preset(_)));
    }

    fn mono_spec() -> AudioSpec {
        AudioSpec {
            sample_rate: 8_000,
            channels: 1,
            block_size: 16,
        }
    }

    fn bus(name: &str, parent: Option<&str>, gain: f32) -> AudioBus {
        AudioBus {
            name: name.to_owned(),
            parent: parent.map(str::to_owned),
            gain,
            muted: false,
            solo: false,
        }
    }

    fn preset_json_with_stages(stages: &str) -> String {
        format!(
            r#"{{"schema_version":1,"spec":{{"sample_rate":8000,"channels":1,"block_size":16}},"stages":[{stages}]}}"#
        )
    }

    #[test]
    fn named_buses_route_nested_submixes_deterministically_with_master_chain() {
        let mono = mono_spec();
        let build_graph = |order: &[AudioBus]| -> AudioGraph {
            let mut graph = AudioGraph::new(mono).unwrap();
            for item in order {
                graph.add_bus(item.clone()).unwrap();
            }
            graph
                .push_to_bus("lead", SineOscillator::new(100.0, 1.0).unwrap())
                .unwrap();
            graph
                .push_to_bus("sfx", SineOscillator::new(300.0, 1.0).unwrap())
                .unwrap();
            graph.push(Gain::new(0.5).unwrap());
            graph.prepare().unwrap();
            graph
        };
        let lead = bus("lead", Some("music"), 0.5);
        let music = bus("music", None, 0.5);
        let sfx = bus("sfx", None, 0.75);
        let mut graph_a = build_graph(&[music.clone(), lead.clone(), sfx.clone()]);
        let mut graph_b = build_graph(&[music, sfx, lead]);

        assert_eq!(graph_a.bus_count(), 3);
        assert_eq!(
            graph_a.bus("lead").and_then(|item| item.parent.as_deref()),
            Some("music")
        );
        assert!(graph_a.bus("missing").is_none());

        // Frame 20: 100 Hz sine is +1 (lead: 1 * 0.5 * 0.5 = 0.25), 300 Hz sine is -1
        // (sfx: -1 * 1 * 0.75 = -0.75), master gain 0.5 -> -0.25.
        let asset_a = graph_a.render_to_asset(0.01).unwrap();
        let asset_b = graph_b.render_to_asset(0.01).unwrap();
        assert_eq!(asset_a.buffer().frames(), 80);
        assert_eq!(asset_a.buffer().samples(), asset_b.buffer().samples());
        let sample = asset_a.buffer().channel_sample(0, 20).unwrap();
        assert!((sample + 0.25).abs() < 1.0e-4, "sample was {sample}");

        graph_a.reset();
        let second = graph_a.render_to_asset(0.01).unwrap();
        assert_eq!(asset_a.buffer().samples(), second.buffer().samples());
    }

    #[test]
    fn bus_mute_solo_and_routed_effect_chain_are_deterministic() {
        let mono = mono_spec();
        let mut graph = AudioGraph::new(mono).unwrap();
        graph.add_bus(bus("a", None, 0.5)).unwrap();
        graph.add_bus(bus("b", None, 0.25)).unwrap();
        graph
            .push_to_bus("a", SineOscillator::new(100.0, 1.0).unwrap())
            .unwrap();
        graph.push_to_bus("a", Gain::new(0.5).unwrap()).unwrap();
        graph
            .push_to_bus("b", SineOscillator::new(100.0, 1.0).unwrap())
            .unwrap();
        graph.prepare().unwrap();

        let mut first = graph.render_to_asset(0.01).unwrap();
        // a: 1 * 0.5 * 0.5 = 0.25, b: 1 * 0.25 = 0.25.
        assert!((first.buffer().channel_sample(0, 20).unwrap() - 0.5).abs() < 1.0e-4);

        graph.set_bus_muted("a", true).unwrap();
        assert!(matches!(
            graph.process_block(&mut AudioBuffer::new(mono, 16).unwrap()),
            Err(AudioGraphError::NotPrepared)
        ));
        graph.prepare().unwrap();
        graph.reset();
        first = graph.render_to_asset(0.01).unwrap();
        assert!((first.buffer().channel_sample(0, 20).unwrap() - 0.25).abs() < 1.0e-4);

        // Solo a while it is muted: solo isolates a (muted wins) and silences b.
        graph.set_bus_solo("a", true).unwrap();
        graph.prepare().unwrap();
        graph.reset();
        first = graph.render_to_asset(0.01).unwrap();
        assert!(first.buffer().channel_sample(0, 20).unwrap().abs() < 1.0e-6);

        graph.set_bus_muted("a", false).unwrap();
        graph.prepare().unwrap();
        graph.reset();
        first = graph.render_to_asset(0.01).unwrap();
        assert!((first.buffer().channel_sample(0, 20).unwrap() - 0.25).abs() < 1.0e-4);

        graph.set_bus_solo("b", true).unwrap();
        graph.prepare().unwrap();
        graph.reset();
        first = graph.render_to_asset(0.01).unwrap();
        assert!((first.buffer().channel_sample(0, 20).unwrap() - 0.5).abs() < 1.0e-4);
    }

    #[test]
    fn bus_solo_parent_includes_child_and_muted_ancestor_silences_child() {
        let mono = mono_spec();
        let mut graph = AudioGraph::new(mono).unwrap();
        graph.add_bus(bus("group", None, 1.0)).unwrap();
        graph.add_bus(bus("child", Some("group"), 0.5)).unwrap();
        graph.add_bus(bus("other", None, 1.0)).unwrap();
        graph
            .push_to_bus("child", SineOscillator::new(100.0, 1.0).unwrap())
            .unwrap();
        graph
            .push_to_bus("other", SineOscillator::new(100.0, 1.0).unwrap())
            .unwrap();
        graph.prepare().unwrap();

        let mut asset = graph.render_to_asset(0.01).unwrap();
        assert!((asset.buffer().channel_sample(0, 20).unwrap() - 1.5).abs() < 1.0e-4);

        graph.set_bus_solo("group", true).unwrap();
        graph.prepare().unwrap();
        graph.reset();
        asset = graph.render_to_asset(0.01).unwrap();
        assert!((asset.buffer().channel_sample(0, 20).unwrap() - 0.5).abs() < 1.0e-4);

        graph.set_bus_solo("group", false).unwrap();
        graph.set_bus_muted("group", true).unwrap();
        graph.prepare().unwrap();
        graph.reset();
        asset = graph.render_to_asset(0.01).unwrap();
        assert!((asset.buffer().channel_sample(0, 20).unwrap() - 1.0).abs() < 1.0e-4);
    }

    #[test]
    fn bus_declarations_reject_invalid_names_gains_and_collisions() {
        let mut graph = AudioGraph::new(mono_spec()).unwrap();
        assert!(matches!(
            graph.add_bus(bus("", None, 1.0)),
            Err(AudioGraphError::InvalidBusName(_))
        ));
        let long_name = "b".repeat(MAX_AUDIO_BUS_NAME_LEN + 1);
        assert!(matches!(
            graph.add_bus(bus(&long_name, None, 1.0)),
            Err(AudioGraphError::InvalidBusName(_))
        ));
        assert!(matches!(
            graph.add_bus(bus("bad\nname", None, 1.0)),
            Err(AudioGraphError::InvalidBusName(_))
        ));
        for invalid_gain in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.1,
            MAX_AUDIO_BUS_GAIN + 1.0,
        ] {
            assert!(matches!(
                graph.add_bus(bus("a", None, invalid_gain)),
                Err(AudioGraphError::InvalidBusGain(_))
            ));
        }
        assert_eq!(graph.bus_count(), 0);

        graph.add_bus(bus("a", None, 1.0)).unwrap();
        assert!(matches!(
            graph.add_bus(bus("a", None, 0.5)),
            Err(AudioGraphError::DuplicateBus(name)) if name == "a"
        ));
        assert!(matches!(
            graph.add_bus(bus("child", Some("missing"), 1.0)),
            Err(AudioGraphError::UnknownBus(name)) if name == "missing"
        ));
        assert!(matches!(
            graph.add_bus(bus("self", Some("self"), 1.0)),
            Err(AudioGraphError::BusCycle(_))
        ));
        assert_eq!(graph.bus_count(), 1);

        assert!(matches!(
            graph.push_to_bus("missing", Gain::new(1.0).unwrap()),
            Err(AudioGraphError::UnknownBus(name)) if name == "missing"
        ));
        assert!(matches!(
            graph.set_bus_gain("a", -1.0),
            Err(AudioGraphError::InvalidBusGain(_))
        ));
        assert_eq!(graph.bus("a").map_or(0.0, |item| item.gain), 1.0);
        assert!(matches!(
            graph.set_bus_gain("missing", 1.0),
            Err(AudioGraphError::UnknownBus(_))
        ));
        assert!(matches!(
            graph.set_bus_muted("missing", true),
            Err(AudioGraphError::UnknownBus(_))
        ));
        assert!(matches!(
            graph.set_bus_solo("missing", true),
            Err(AudioGraphError::UnknownBus(_))
        ));

        // A failed push_to_bus leaves an already prepared graph prepared.
        graph.prepare().unwrap();
        assert!(matches!(
            graph.push_to_bus("missing", Gain::new(1.0).unwrap()),
            Err(AudioGraphError::UnknownBus(_))
        ));
        let mut block = AudioBuffer::new(mono_spec(), 4).unwrap();
        graph.process_block(&mut block).unwrap();
    }

    #[test]
    fn bus_limits_reject_depth_and_count_overflow_transactionally() {
        let mut chain = AudioGraph::new(mono_spec()).unwrap();
        for index in 0..MAX_AUDIO_BUS_DEPTH {
            let name = format!("b{index}");
            let parent = if index == 0 {
                None
            } else {
                Some(format!("b{}", index - 1))
            };
            chain
                .add_bus(AudioBus {
                    name,
                    parent,
                    gain: 1.0,
                    muted: false,
                    solo: false,
                })
                .unwrap();
        }
        let too_deep = AudioBus {
            name: "too_deep".to_owned(),
            parent: Some(format!("b{}", MAX_AUDIO_BUS_DEPTH - 1)),
            gain: 1.0,
            muted: false,
            solo: false,
        };
        let err = chain.add_bus(too_deep).unwrap_err();
        assert!(matches!(
            err,
            AudioGraphError::BusDepthLimit { limit, depth }
                if limit == MAX_AUDIO_BUS_DEPTH && depth == MAX_AUDIO_BUS_DEPTH + 1
        ));
        assert_eq!(chain.bus_count(), MAX_AUDIO_BUS_DEPTH);
        assert!(err
            .to_string()
            .chars()
            .any(|ch| ('\u{0400}'..='\u{04FF}').contains(&ch)));

        let mut many = AudioGraph::new(mono_spec()).unwrap();
        for index in 0..MAX_AUDIO_BUSES {
            many.add_bus(bus(&format!("m{index}"), None, 1.0)).unwrap();
        }
        let err = many.add_bus(bus("overflow", None, 1.0)).unwrap_err();
        assert!(matches!(
            err,
            AudioGraphError::TooManyBuses { limit, found }
                if limit == MAX_AUDIO_BUSES && found == MAX_AUDIO_BUSES + 1
        ));
        assert_eq!(many.bus_count(), MAX_AUDIO_BUSES);
    }

    #[test]
    fn bus_name_and_gain_accept_new_max_boundaries() {
        let mut graph = AudioGraph::new(mono_spec()).unwrap();
        let max_name = "n".repeat(MAX_AUDIO_BUS_NAME_LEN);
        graph
            .add_bus(bus(&max_name, None, MAX_AUDIO_BUS_GAIN))
            .unwrap();
        assert_eq!(graph.bus_count(), 1);
        assert_eq!(
            graph.bus(&max_name).map_or(-1.0, |item| item.gain),
            MAX_AUDIO_BUS_GAIN
        );

        let too_long = "n".repeat(MAX_AUDIO_BUS_NAME_LEN + 1);
        assert!(matches!(
            graph.add_bus(bus(&too_long, None, 1.0)),
            Err(AudioGraphError::InvalidBusName(_))
        ));
        assert!(matches!(
            graph.add_bus(bus("gain_over", None, MAX_AUDIO_BUS_GAIN + 0.001)),
            Err(AudioGraphError::InvalidBusGain(_))
        ));
        assert_eq!(graph.bus_count(), 1);
    }

    #[test]
    fn preset_json_round_trips_buses_and_bus_sends() {
        let preset = AudioPreset {
            spec: mono_spec(),
            stages: vec![
                AudioStage::Bus {
                    name: "music".into(),
                    parent: None,
                    gain: 0.8,
                    muted: false,
                    solo: false,
                },
                AudioStage::Bus {
                    name: "lead".into(),
                    parent: Some("music".into()),
                    gain: 0.5,
                    muted: true,
                    solo: true,
                },
                AudioStage::BusSend {
                    bus: "lead".into(),
                    stage: Box::new(AudioStage::Sine {
                        frequency: 440.0,
                        amplitude: 0.4,
                    }),
                },
                AudioStage::BusSend {
                    bus: "music".into(),
                    stage: Box::new(AudioStage::Mixer {
                        sources: vec![AudioMixerSource {
                            stage: AudioSourceStage::WhiteNoise {
                                amplitude: 0.1,
                                seed: 7,
                            },
                            gain: 0.5,
                        }],
                    }),
                },
            ],
        };
        let text = preset.to_json().unwrap();
        assert!(text.contains("\"type\": \"bus\""));
        assert!(text.contains("\"type\": \"bus_send\""));
        let restored = AudioPreset::from_json(&text).unwrap();
        assert_eq!(restored, preset);
        assert_eq!(restored.to_json().unwrap(), text);
    }

    fn malformed_bus_json_cases() -> &'static [(&'static str, &'static str)] {
        &[
            (
                "duplicate buses",
                r#"{"type":"bus","name":"a","parent":null,"gain":1.0,"muted":false,"solo":false},{"type":"bus","name":"a","parent":null,"gain":1.0,"muted":false,"solo":false}"#,
            ),
            (
                "unknown parent",
                r#"{"type":"bus","name":"a","parent":"missing","gain":1.0,"muted":false,"solo":false}"#,
            ),
            (
                "self parent",
                r#"{"type":"bus","name":"a","parent":"a","gain":1.0,"muted":false,"solo":false}"#,
            ),
            (
                "two-bus cycle",
                r#"{"type":"bus","name":"a","parent":"b","gain":1.0,"muted":false,"solo":false},{"type":"bus","name":"b","parent":"a","gain":1.0,"muted":false,"solo":false}"#,
            ),
            (
                "unknown send bus",
                r#"{"type":"bus_send","bus":"missing","stage":{"type":"sine","frequency":440,"amplitude":0.5}}"#,
            ),
            (
                "nested bus_send",
                r#"{"type":"bus","name":"a","parent":null,"gain":1.0,"muted":false,"solo":false},{"type":"bus_send","bus":"a","stage":{"type":"bus_send","bus":"a","stage":{"type":"sine","frequency":440,"amplitude":0.5}}}"#,
            ),
            (
                "bus_send wraps bus declaration",
                r#"{"type":"bus_send","bus":"a","stage":{"type":"bus","name":"a","parent":null,"gain":1.0,"muted":false,"solo":false}}"#,
            ),
            (
                "negative bus gain",
                r#"{"type":"bus","name":"a","parent":null,"gain":-1.0,"muted":false,"solo":false}"#,
            ),
            (
                "huge bus gain",
                r#"{"type":"bus","name":"a","parent":null,"gain":1000.0,"muted":false,"solo":false}"#,
            ),
            (
                "non-finite bus gain",
                r#"{"type":"bus","name":"a","parent":null,"gain":1e999,"muted":false,"solo":false}"#,
            ),
            (
                "parent wrong type",
                r#"{"type":"bus","name":"a","parent":1,"gain":1.0,"muted":false,"solo":false}"#,
            ),
            (
                "missing solo field",
                r#"{"type":"bus","name":"a","parent":null,"gain":1.0,"muted":false}"#,
            ),
            (
                "extra bus field",
                r#"{"type":"bus","name":"a","parent":null,"gain":1.0,"muted":false,"solo":false,"extra":1}"#,
            ),
            (
                "wrong muted type",
                r#"{"type":"bus","name":"a","parent":null,"gain":1.0,"muted":1,"solo":false}"#,
            ),
            (
                "bus_send missing stage",
                r#"{"type":"bus","name":"a","parent":null,"gain":1.0,"muted":false,"solo":false},{"type":"bus_send","bus":"a"}"#,
            ),
            (
                "bus_send invalid inner stage",
                r#"{"type":"bus","name":"a","parent":null,"gain":1.0,"muted":false,"solo":false},{"type":"bus_send","bus":"a","stage":{"type":"sine","frequency":-1.0,"amplitude":0.5}}"#,
            ),
        ]
    }

    #[test]
    fn preset_json_rejects_malformed_limited_and_cyclic_buses() {
        for (name, stages) in malformed_bus_json_cases() {
            let text = preset_json_with_stages(stages);
            assert!(
                AudioPreset::from_json(&text).is_err(),
                "preset parser accepted: {name}"
            );
        }
        assert!(matches!(
            AudioPreset::from_json(&preset_json_with_stages(
                r#"{"type":"bus","name":"a","parent":"b","gain":1.0,"muted":false,"solo":false},{"type":"bus","name":"b","parent":"a","gain":1.0,"muted":false,"solo":false}"#
            )),
            Err(AudioGraphError::BusCycle(_))
        ));
        assert!(matches!(
            AudioPreset::from_json(&preset_json_with_stages(
                r#"{"type":"bus_send","bus":"missing","stage":{"type":"sine","frequency":440,"amplitude":0.5}}"#
            )),
            Err(AudioGraphError::UnknownBus(_))
        ));

        let mut declarations = Vec::new();
        for index in 0..=MAX_AUDIO_BUSES {
            declarations.push(format!(
                r#"{{"type":"bus","name":"b{index}","parent":null,"gain":1.0,"muted":false,"solo":false}}"#
            ));
        }
        let too_many = declarations.join(",");
        assert!(matches!(
            AudioPreset::from_json(&preset_json_with_stages(&too_many)),
            Err(AudioGraphError::TooManyBuses { .. })
        ));
    }

    #[test]
    fn preset_programmatic_buses_reject_cycles_unknown_and_nested_sends() {
        let cyclic = AudioPreset {
            spec: mono_spec(),
            stages: vec![
                AudioStage::Bus {
                    name: "a".into(),
                    parent: Some("b".into()),
                    gain: 1.0,
                    muted: false,
                    solo: false,
                },
                AudioStage::Bus {
                    name: "b".into(),
                    parent: Some("a".into()),
                    gain: 1.0,
                    muted: false,
                    solo: false,
                },
            ],
        };
        assert!(matches!(cyclic.build(), Err(AudioGraphError::BusCycle(_))));
        assert!(matches!(
            cyclic.to_json(),
            Err(AudioGraphError::BusCycle(_))
        ));

        let unknown_send = AudioPreset {
            spec: mono_spec(),
            stages: vec![AudioStage::BusSend {
                bus: "missing".into(),
                stage: Box::new(AudioStage::Gain { gain: 1.0 }),
            }],
        };
        assert!(matches!(
            unknown_send.build(),
            Err(AudioGraphError::UnknownBus(_))
        ));
        assert!(matches!(
            unknown_send.to_json(),
            Err(AudioGraphError::UnknownBus(_))
        ));

        let nested = AudioPreset {
            spec: mono_spec(),
            stages: vec![AudioStage::BusSend {
                bus: "a".into(),
                stage: Box::new(AudioStage::Bus {
                    name: "b".into(),
                    parent: None,
                    gain: 1.0,
                    muted: false,
                    solo: false,
                }),
            }],
        };
        assert!(matches!(
            nested.build(),
            Err(AudioGraphError::InvalidBusRoute(_))
        ));
        assert!(matches!(
            nested.to_json(),
            Err(AudioGraphError::InvalidBusRoute(_))
        ));
    }

    #[test]
    fn preset_build_renders_buses_and_writes_wav() {
        let mono = mono_spec();
        let preset = AudioPreset {
            spec: mono,
            stages: vec![
                AudioStage::Bus {
                    name: "music".into(),
                    parent: None,
                    gain: 0.5,
                    muted: false,
                    solo: false,
                },
                AudioStage::Bus {
                    name: "lead".into(),
                    parent: Some("music".into()),
                    gain: 0.5,
                    muted: false,
                    solo: false,
                },
                AudioStage::Bus {
                    name: "sfx".into(),
                    parent: None,
                    gain: 0.75,
                    muted: false,
                    solo: false,
                },
                AudioStage::BusSend {
                    bus: "lead".into(),
                    stage: Box::new(AudioStage::Sine {
                        frequency: 100.0,
                        amplitude: 1.0,
                    }),
                },
                AudioStage::BusSend {
                    bus: "sfx".into(),
                    stage: Box::new(AudioStage::Sine {
                        frequency: 300.0,
                        amplitude: 1.0,
                    }),
                },
            ],
        };
        let mut graph = preset.build().unwrap();
        assert_eq!(graph.bus_count(), 3);
        assert_eq!(
            graph.bus("lead").and_then(|item| item.parent.as_deref()),
            Some("music")
        );
        let asset = graph.render_to_asset(0.01).unwrap();
        assert_eq!(asset.buffer().frames(), 80);
        // lead: +1 * 0.5 * 0.5 = 0.25; sfx: -1 * 0.75 = -0.75; sum = -0.5.
        assert!((asset.buffer().channel_sample(0, 20).unwrap() + 0.5).abs() < 1.0e-4);

        let mut second_graph = preset.build().unwrap();
        let second = second_graph.render_to_asset(0.01).unwrap();
        assert_eq!(asset.buffer().samples(), second.buffer().samples());

        let path = temp_path("wav");
        let mut wav_graph = preset.build().unwrap();
        wav_graph.render_to_wav(&path, 0.01).unwrap();
        let loaded = AudioAsset::load_wav(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded.buffer().frames(), 80);
        assert_eq!(loaded.buffer().spec().sample_rate, mono.sample_rate);
        assert_eq!(loaded.buffer().spec().channels, mono.channels);
        for (actual, expected) in loaded
            .buffer()
            .samples()
            .iter()
            .zip(asset.buffer().samples())
        {
            assert!((actual - expected).abs() < 1.0e-5);
        }

        let empty = graph.render_to_asset(0.0).unwrap();
        assert_eq!(empty.buffer().frames(), 0);
    }

    #[test]
    fn bus_process_block_reports_invalid_blocks_and_plans_without_panicking() {
        let mono = mono_spec();
        let mut graph = AudioGraph::new(mono).unwrap();
        graph.add_bus(bus("a", None, 1.0)).unwrap();
        graph
            .push_to_bus("a", SineOscillator::new(100.0, 1.0).unwrap())
            .unwrap();
        let mut ok = AudioBuffer::new(mono, 8).unwrap();
        assert!(matches!(
            graph.process_block(&mut ok),
            Err(AudioGraphError::NotPrepared)
        ));
        graph.prepare().unwrap();

        let mut oversized = AudioBuffer::new(mono, usize::from(mono.block_size) + 1).unwrap();
        assert!(matches!(
            graph.process_block(&mut oversized),
            Err(AudioGraphError::BlockTooLarge { frames, max })
                if frames == usize::from(mono.block_size) + 1
                    && max == usize::from(mono.block_size)
        ));
        let mut wrong_spec = AudioBuffer::new(
            AudioSpec {
                channels: 2,
                ..mono
            },
            4,
        )
        .unwrap();
        assert!(matches!(
            graph.process_block(&mut wrong_spec),
            Err(AudioGraphError::Node(AudioNodeError::SpecMismatch))
        ));
        graph.process_block(&mut ok).unwrap();
        assert!(ok.samples().iter().any(|sample| *sample != 0.0));

        let saved_plan = graph.bus_plan.take();
        assert!(matches!(
            graph.process_block(&mut ok),
            Err(AudioGraphError::InvalidPlan(_))
        ));
        graph.bus_plan = saved_plan;
        let saved_scratch = graph.buses[0].scratch.take();
        assert!(matches!(
            graph.process_block(&mut ok),
            Err(AudioGraphError::InvalidPlan(_))
        ));
        graph.buses[0].scratch = saved_scratch;
        let mut bad_plan = graph.bus_plan.take().unwrap();
        bad_plan[0].bus = 99;
        bad_plan[0].parent = Some(0);
        graph.bus_plan = Some(bad_plan);
        assert!(matches!(
            graph.process_block(&mut ok),
            Err(AudioGraphError::InvalidPlan(_))
        ));
    }

    #[test]
    fn bus_process_block_keeps_prepared_buffers_and_plan_stable() {
        let mono = mono_spec();
        let mut graph = AudioGraph::new(mono).unwrap();
        graph.add_bus(bus("group", None, 0.5)).unwrap();
        graph.add_bus(bus("voice", Some("group"), 0.5)).unwrap();
        graph
            .push_to_bus("voice", SineOscillator::new(100.0, 1.0).unwrap())
            .unwrap();
        graph.push_to_bus("group", Gain::new(0.5).unwrap()).unwrap();
        graph.push(Gain::new(1.0).unwrap());
        graph.prepare().unwrap();

        let scratch_pointers = |graph: &AudioGraph| -> Vec<usize> {
            graph
                .buses
                .iter()
                .map(|runtime| runtime.scratch.as_ref().unwrap().samples().as_ptr() as usize)
                .collect()
        };
        let pointers = scratch_pointers(&graph);
        let plan_len = graph.bus_plan.as_ref().unwrap().len();
        let processor_capacities: Vec<usize> = graph
            .buses
            .iter()
            .map(|runtime| runtime.processors.capacity())
            .collect();

        let mut full = AudioBuffer::new(mono, 16).unwrap();
        let mut tail = AudioBuffer::new(mono, 5).unwrap();
        for _ in 0..8 {
            full.clear();
            graph.process_block(&mut full).unwrap();
            assert_eq!(scratch_pointers(&graph), pointers);
            assert_eq!(graph.bus_plan.as_ref().unwrap().len(), plan_len);
            for runtime in &graph.buses {
                let scratch = runtime.scratch.as_ref().unwrap();
                assert_eq!(scratch.frames(), 16);
                assert_eq!(scratch.samples().len(), 16);
            }
            tail.clear();
            graph.process_block(&mut tail).unwrap();
            assert_eq!(scratch_pointers(&graph), pointers);
            assert_eq!(graph.bus_plan.as_ref().unwrap().len(), plan_len);
            for runtime in &graph.buses {
                let scratch = runtime.scratch.as_ref().unwrap();
                assert_eq!(scratch.frames(), 5);
                assert_eq!(scratch.samples().len(), 5);
            }
            for (runtime, capacity) in graph.buses.iter().zip(&processor_capacities) {
                assert_eq!(runtime.processors.capacity(), *capacity);
            }
        }

        graph.reset();
        full.clear();
        graph.process_block(&mut full).unwrap();
        let first = full.samples().to_vec();
        graph.reset();
        full.clear();
        graph.process_block(&mut full).unwrap();
        assert_eq!(full.samples(), first.as_slice());
        assert!(first.iter().any(|sample| *sample != 0.0));
    }

    #[test]
    fn max_depth_bus_chain_mixes_and_smoke_processes_many_blocks() {
        let mono = mono_spec();
        let mut graph = AudioGraph::new(mono).unwrap();
        for index in 0..MAX_AUDIO_BUS_DEPTH {
            let parent = if index == 0 {
                None
            } else {
                Some(format!("b{}", index - 1))
            };
            graph
                .add_bus(AudioBus {
                    name: format!("b{index}"),
                    parent,
                    gain: 0.5,
                    muted: false,
                    solo: false,
                })
                .unwrap();
        }
        let deepest = format!("b{}", MAX_AUDIO_BUS_DEPTH - 1);
        graph
            .push_to_bus(&deepest, SineOscillator::new(100.0, 1.0).unwrap())
            .unwrap();
        graph.prepare().unwrap();
        assert_eq!(graph.bus_count(), MAX_AUDIO_BUS_DEPTH);

        let mut expected = 1.0_f32;
        for _ in 0..MAX_AUDIO_BUS_DEPTH {
            expected *= 0.5;
        }
        let asset = graph.render_to_asset(0.01).unwrap();
        let sample = asset.buffer().channel_sample(0, 20).unwrap();
        assert!((sample - expected).abs() < 1.0e-5, "sample was {sample}");

        graph.reset();
        let mut block = AudioBuffer::new(mono, 16).unwrap();
        for _ in 0..256 {
            block.clear();
            graph.process_block(&mut block).unwrap();
            assert!(block.samples().iter().all(|sample| sample.is_finite()));
        }
    }

    #[test]
    fn process_block_rejects_oversized_block_for_plain_graph() {
        let mut graph = AudioGraph::new(spec()).unwrap();
        graph.push(SineOscillator::new(220.0, 0.1).unwrap());
        graph.prepare().unwrap();
        let mut oversized = AudioBuffer::new(spec(), usize::from(spec().block_size) + 1).unwrap();
        let error = graph.process_block(&mut oversized);
        assert!(matches!(
            error,
            Err(AudioGraphError::BlockTooLarge { frames, max })
                if frames == usize::from(spec().block_size) + 1 && max == usize::from(spec().block_size)
        ));
    }

    #[test]
    fn bus_gain_validation_rejects_invalid_values_without_mutation() {
        let mut graph = AudioGraph::new(mono_spec()).unwrap();
        graph.add_bus(bus("a", None, 1.0)).unwrap();
        graph.prepare().unwrap();
        let before = graph.bus("a").cloned().unwrap();

        for bad in [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.1,
            MAX_AUDIO_BUS_GAIN + 0.1,
        ] {
            let result = graph.set_bus_gain("a", bad);
            assert!(matches!(result, Err(AudioGraphError::InvalidBusGain(_))));
            assert_eq!(graph.bus("a"), Some(&before));
        }

        let mut bad_bus = bus("bad", None, 1.0);
        bad_bus.gain = f32::NAN;
        assert!(matches!(
            graph.add_bus(bad_bus),
            Err(AudioGraphError::InvalidBusGain(_))
        ));
        assert_eq!(graph.bus_count(), 1);

        let duplicate = graph.add_bus(bus("a", None, 1.0));
        assert!(matches!(duplicate, Err(AudioGraphError::DuplicateBus(name)) if name == "a"));
        assert_eq!(graph.bus_count(), 1);
    }

    #[test]
    fn to_json_rejects_too_many_stages() {
        let preset = AudioPreset {
            spec: mono_spec(),
            stages: vec![AudioStage::Gain { gain: 1.0 }; MAX_AUDIO_PRESET_STAGES + 1],
        };
        let result = preset.to_json();
        assert!(
            matches!(result, Err(AudioGraphError::Preset(message)) if message.contains("too many stages"))
        );
    }

    #[test]
    fn benchmark_smoke_audio_graph_process_block_is_deterministic() {
        fn run_once() -> (u64, usize) {
            let mono = mono_spec();
            let mut graph = AudioGraph::new(mono).unwrap();
            graph.add_bus(bus("music", None, 0.8)).unwrap();
            graph.add_bus(bus("sfx", Some("music"), 0.5)).unwrap();
            graph
                .push_to_bus("music", SineOscillator::new(220.0, 0.2).unwrap())
                .unwrap();
            graph
                .push_to_bus("sfx", WhiteNoise::new(0.05, 42).unwrap())
                .unwrap();
            graph.push(Gain::new(0.9).unwrap());
            graph.prepare().unwrap();

            let mut block = AudioBuffer::new(mono, usize::from(mono.block_size)).unwrap();
            let mut checksum: u64 = 0xcbf2_9ce4_8422_2325;
            let mut non_zero = 0usize;
            for step in 0..256u64 {
                block.clear();
                graph.process_block(&mut block).unwrap();
                for (index, sample) in block.samples().iter().enumerate() {
                    assert!(sample.is_finite());
                    if *sample != 0.0 {
                        non_zero += 1;
                    }
                    let bits = u64::from(sample.to_bits());
                    checksum ^= bits ^ (step.wrapping_mul(131) + index as u64);
                    checksum = checksum.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
            (checksum, non_zero)
        }

        let first = run_once();
        let second = run_once();
        assert!(first.1 > 0);
        assert_eq!(first, second);
    }

    #[test]
    fn preset_ogon_round_trips_all_stages_without_buses() {
        let preset = sample_preset();
        let first = preset.to_ogon_string().unwrap();
        let second = preset.to_ogon_string().unwrap();
        assert_eq!(first, second);
        assert!(
            first.starts_with("#!ogon"),
            "unexpected prefix: {}",
            &first[..first.len().min(32)]
        );
        assert!(first.contains("format"));
        let restored = AudioPreset::from_ogon_string(&first).unwrap();
        assert_eq!(restored, preset);
        assert_eq!(restored.to_ogon_string().unwrap(), first);
    }

    #[test]
    fn preset_ogon_round_trips_buses_and_bus_sends() {
        let preset = AudioPreset {
            spec: spec(),
            stages: vec![
                AudioStage::Bus {
                    name: "music".into(),
                    parent: Some("master".into()),
                    gain: 0.75,
                    muted: false,
                    solo: true,
                },
                AudioStage::Bus {
                    name: "master".into(),
                    parent: None,
                    gain: 1.0,
                    muted: true,
                    solo: false,
                },
                AudioStage::BusSend {
                    bus: "music".into(),
                    stage: Box::new(AudioStage::Sine {
                        frequency: 220.0,
                        amplitude: 0.4,
                    }),
                },
                AudioStage::Gain { gain: 0.5 },
            ],
        };
        let text = preset.to_ogon_string().unwrap();
        assert_eq!(AudioPreset::from_ogon_string(&text).unwrap(), preset);
    }

    #[test]
    fn preset_ogon_rejects_json_malformed_and_oversized_documents() {
        let valid = AudioPreset {
            spec: spec(),
            stages: vec![AudioStage::Gain { gain: 0.5 }],
        }
        .to_ogon_string()
        .unwrap();
        assert!(AudioPreset::from_ogon_string(&valid).is_ok());
        assert!(matches!(
            AudioPreset::from_ogon_string(r#"{"schema_version":1}"#),
            Err(AudioGraphError::JsonNotAllowed)
        ));
        assert!(AudioPreset::from_ogon_string("").is_err());
        assert!(AudioPreset::from_ogon_string("   ").is_err());
        assert!(AudioPreset::from_ogon_string("@AudioPreset preset (schema_version=1)").is_err());
        assert!(
            AudioPreset::from_ogon_string(&valid.replace("3tone.audio.preset", "bad")).is_err()
        );
        assert!(
            AudioPreset::from_ogon_string(&valid.replace("#!schema \"1\"", "#!schema \"2\""))
                .is_err()
        );
        assert!(AudioPreset::from_ogon_string(
            &valid.replace("@AudioPreset preset", "@AudioPreset other")
        )
        .is_err());
        let oversized = format!("{valid}{}", " ".repeat(MAX_AUDIO_PRESET_OGON_BYTES));
        assert!(matches!(
            AudioPreset::from_ogon_string(&oversized),
            Err(AudioGraphError::OgonTooLarge { .. })
        ));
    }

    fn transport_fixture() -> (RealtimeTransport, TransportHandle) {
        let mut graph = AudioGraph::new(spec()).unwrap();
        graph.push(SineOscillator::new(100.0, 0.8).unwrap());
        graph.push(Gain::new(0.5).unwrap());
        let transport = RealtimeTransport::new(graph).unwrap();
        let handle = transport.handle();
        (transport, handle)
    }

    fn block(frames: usize) -> AudioBuffer {
        AudioBuffer::new(spec(), frames).unwrap()
    }

    #[test]
    fn transport_state_machine_silences_and_deterministic_restart() {
        let (mut transport, handle) = transport_fixture();
        let mut buffer = block(16);
        assert!(matches!(
            transport.process(&mut buffer),
            Err(AudioNodeError::NotPrepared)
        ));
        assert!(buffer.samples().iter().all(|s| *s == 0.0));
        assert_eq!(handle.underruns(), 1);
        transport.prepare(spec()).unwrap();
        assert!(transport.prepare(spec()).is_ok());
        assert_eq!(handle.state(), TransportState::Stopped);
        assert_eq!(handle.position_frames(), 0);

        // Stopped default emits silence.
        buffer.fill_finite(0.25).unwrap();
        transport.process(&mut buffer).unwrap();
        assert!(buffer.samples().iter().all(|s| *s == 0.0));

        handle.play();
        assert!(handle.is_playing());
        transport.process(&mut buffer).unwrap();
        let first = buffer.samples().to_vec();
        assert!(first.iter().any(|s| *s != 0.0));
        assert_eq!(handle.position_frames(), 16);
        assert_eq!(handle.processed_frames(), 16);
        assert!(handle.position_seconds() > 0.0);

        handle.pause();
        buffer.fill_finite(0.5).unwrap();
        transport.process(&mut buffer).unwrap();
        assert!(buffer.samples().iter().all(|s| *s == 0.0));
        assert_eq!(handle.position_frames(), 16);
        assert_eq!(handle.processed_frames(), 16);

        handle.play();
        transport.process(&mut buffer).unwrap();
        assert!(buffer.samples().iter().any(|s| *s != 0.0));
        assert_eq!(handle.position_frames(), 32);
        assert_eq!(handle.processed_frames(), 32);

        handle.stop();
        buffer.fill_finite(0.75).unwrap();
        transport.process(&mut buffer).unwrap();
        assert!(buffer.samples().iter().all(|s| *s == 0.0));
        assert_eq!(handle.state(), TransportState::Stopped);
        assert_eq!(handle.position_frames(), 0);

        // Restart from stopped resets the graph, so the first block repeats bit-exact.
        handle.play();
        transport.process(&mut buffer).unwrap();
        assert_eq!(buffer.samples(), first.as_slice());
    }

    #[test]
    fn transport_seek_loop_validation_and_wrap_semantics() {
        let (mut transport, handle) = transport_fixture();
        transport.prepare(spec()).unwrap();
        assert!(matches!(
            handle.seek(MAX_TRANSPORT_FRAMES + 1),
            Err(TransportError::SeekOutOfRange { .. })
        ));
        assert!(matches!(
            handle.set_loop(10, 10),
            Err(TransportError::InvalidLoopRange { .. })
        ));
        assert!(matches!(
            handle.set_loop(20, 10),
            Err(TransportError::InvalidLoopRange { .. })
        ));
        assert!(matches!(
            handle.set_loop(0, MAX_TRANSPORT_FRAMES + 1),
            Err(TransportError::InvalidLoopRange { .. })
        ));
        assert!(matches!(
            handle.set_loop_seconds(f64::NAN, 1.0),
            Err(TransportError::InvalidLoopSeconds(_))
        ));
        assert!(matches!(
            handle.set_loop_seconds(0.0, f64::INFINITY),
            Err(TransportError::InvalidLoopSeconds(_))
        ));
        assert!(matches!(
            handle.set_loop_seconds(-1.0, 1.0),
            Err(TransportError::InvalidLoopSeconds(_))
        ));
        assert!(matches!(
            handle.seek_seconds(f64::NAN),
            Err(TransportError::InvalidLoopSeconds(_))
        ));
        assert_eq!(handle.loop_range(), None);

        handle
            .set_loop_seconds(16.0 / 8000.0, 32.0 / 8000.0)
            .unwrap();
        assert_eq!(handle.loop_range(), Some((16, 32)));
        handle.play();
        let mut buffer = block(16);
        transport.process(&mut buffer).unwrap();
        assert_eq!(handle.position_frames(), 16);
        assert_eq!(handle.overruns(), 0);
        transport.process(&mut buffer).unwrap();
        assert_eq!(handle.position_frames(), 16);
        assert_eq!(handle.overruns(), 1);
        transport.process(&mut buffer).unwrap();
        assert_eq!(handle.position_frames(), 16);
        assert_eq!(handle.overruns(), 2);
        assert_eq!(handle.processed_frames(), 48);

        // Frame-accurate split: loop length 8 inside a 16-frame block resets mid-block.
        handle.clear_loop();
        assert_eq!(handle.loop_range(), None);
        handle.stop();
        transport.process(&mut buffer).unwrap();
        handle.set_loop(0, 8).unwrap();
        handle.play();
        transport.process(&mut buffer).unwrap();
        let channels = usize::from(spec().channels);
        let first_half = buffer.samples()[..8 * channels].to_vec();
        let second_half = buffer.samples()[8 * channels..16 * channels].to_vec();
        assert_eq!(first_half, second_half);
        assert_eq!(handle.position_frames(), 0);
        assert_eq!(handle.overruns(), 4);

        // Seek resets the graph and playhead deterministically.
        handle.seek(0).unwrap();
        assert_eq!(handle.position_frames(), 0);
        buffer.clear();
        transport.process(&mut buffer).unwrap();
        let after_seek = buffer.samples().to_vec();
        handle.seek(0).unwrap();
        buffer.clear();
        transport.process(&mut buffer).unwrap();
        assert_eq!(buffer.samples(), after_seek.as_slice());
    }

    #[test]
    fn transport_rejects_wrong_and_oversized_blocks() {
        let (mut transport, handle) = transport_fixture();
        transport.prepare(spec()).unwrap();
        handle.play();
        let mono = AudioSpec {
            channels: 1,
            ..spec()
        };
        let mut wrong = AudioBuffer::new(mono, 16).unwrap();
        assert!(matches!(
            transport.process(&mut wrong),
            Err(AudioNodeError::SpecMismatch)
        ));
        assert!(wrong.samples().iter().all(|s| *s == 0.0));
        let mut oversized = block(17);
        assert!(matches!(
            transport.process(&mut oversized),
            Err(AudioNodeError::SpecMismatch)
        ));
        assert!(oversized.samples().iter().all(|s| *s == 0.0));
        assert_eq!(handle.underruns(), 2);
        assert!(transport.prepare(mono).is_err());
    }

    struct FailingProcessor;
    impl AudioProcessor for FailingProcessor {
        fn prepare(&mut self, _spec: AudioSpec) -> Result<(), AudioNodeError> {
            Ok(())
        }
        fn process(&mut self, _buffer: &mut AudioBuffer) -> Result<(), AudioNodeError> {
            Err(AudioNodeError::InvalidParameter)
        }
        fn reset(&mut self) {}
    }

    #[test]
    fn transport_counts_processor_errors_as_underruns_without_aborting() {
        let mut graph = AudioGraph::new(spec()).unwrap();
        graph.push(FailingProcessor);
        let mut transport = RealtimeTransport::new(graph).unwrap();
        let handle = transport.handle();
        transport.prepare(spec()).unwrap();
        handle.play();
        let mut buffer = block(16);
        buffer.fill_finite(0.1).unwrap();
        assert!(transport.process(&mut buffer).is_ok());
        assert!(buffer.samples().iter().all(|s| *s == 0.0));
        assert_eq!(handle.underruns(), 1);
        assert_eq!(handle.processed_frames(), 0);
        assert_eq!(handle.position_frames(), 0);
    }

    #[test]
    fn transport_reamains_deterministic_across_two_runs_and_buffer_reuse() {
        fn run_once(loop_enabled: bool) -> Vec<f32> {
            let (mut transport, handle) = transport_fixture();
            transport.prepare(spec()).unwrap();
            if loop_enabled {
                handle.set_loop(8, 24).unwrap();
            }
            handle.play();
            let mut buffer = block(16);
            let mut samples = Vec::new();
            for _ in 0..8 {
                buffer.clear();
                transport.process(&mut buffer).unwrap();
                samples.extend_from_slice(buffer.samples());
            }
            assert_eq!(buffer.samples().len(), 16 * usize::from(spec().channels));
            samples
        }
        let plain_a = run_once(false);
        let plain_b = run_once(false);
        assert_eq!(plain_a, plain_b);
        assert!(plain_a.iter().any(|s| *s != 0.0));
        let loop_a = run_once(true);
        let loop_b = run_once(true);
        assert_eq!(loop_a, loop_b);
        assert!(loop_a.iter().any(|s| *s != 0.0));
    }

    fn effect_preset() -> AudioPreset {
        AudioPreset {
            spec: AudioSpec {
                sample_rate: 48_000,
                channels: 2,
                block_size: 256,
            },
            stages: vec![
                AudioStage::Bus {
                    name: "music".to_owned(),
                    parent: None,
                    gain: 1.0,
                    muted: false,
                    solo: false,
                },
                AudioStage::BusSend {
                    bus: "music".to_owned(),
                    stage: Box::new(AudioStage::Sine {
                        frequency: 440.0,
                        amplitude: 0.4,
                    }),
                },
                AudioStage::BusSend {
                    bus: "music".to_owned(),
                    stage: Box::new(AudioStage::Delay {
                        delay_seconds: 0.1,
                        feedback: 0.25,
                        mix: 0.3,
                    }),
                },
                AudioStage::BusSend {
                    bus: "music".to_owned(),
                    stage: Box::new(AudioStage::Reverb {
                        room_size: 0.6,
                        decay: 1.2,
                        damping: 0.3,
                        mix: 0.2,
                    }),
                },
                AudioStage::BusSend {
                    bus: "music".to_owned(),
                    stage: Box::new(AudioStage::Compressor {
                        threshold_db: -18.0,
                        ratio: 3.0,
                        attack_ms: 5.0,
                        release_ms: 80.0,
                        knee_db: 6.0,
                        makeup_gain_db: 2.0,
                        stereo_link: true,
                    }),
                },
                AudioStage::BusSend {
                    bus: "music".to_owned(),
                    stage: Box::new(AudioStage::Limiter {
                        ceiling_db: -1.0,
                        release_ms: 50.0,
                    }),
                },
            ],
        }
    }

    #[test]
    fn audio_preset_ogon_round_trip_with_effects() {
        let preset = effect_preset();
        let text = preset.to_ogon_string().unwrap();
        assert!(text.contains("#!format \"3tone.audio.preset\""));
        assert!(text.contains("#!schema \"1\""));
        let decoded = AudioPreset::from_ogon_string(&text).unwrap();
        assert_eq!(decoded, preset);

        let document = preset.to_ogon_document().unwrap();
        let decoded_doc = AudioPreset::from_ogon_document(&document).unwrap();
        assert_eq!(decoded_doc, preset);
    }

    #[test]
    fn audio_preset_ogon_round_trip_each_effect_stage() {
        let spec = AudioSpec {
            sample_rate: 48_000,
            channels: 2,
            block_size: 128,
        };
        let cases = vec![
            AudioStage::Delay {
                delay_seconds: 0.02,
                feedback: 0.4,
                mix: 0.5,
            },
            AudioStage::Reverb {
                room_size: 0.3,
                decay: 0.8,
                damping: 0.4,
                mix: 0.25,
            },
            AudioStage::Compressor {
                threshold_db: -12.0,
                ratio: 4.0,
                attack_ms: 1.0,
                release_ms: 100.0,
                knee_db: 3.0,
                makeup_gain_db: 0.0,
                stereo_link: false,
            },
            AudioStage::Limiter {
                ceiling_db: -3.0,
                release_ms: 20.0,
            },
        ];
        for stage in cases {
            let preset = AudioPreset {
                spec,
                stages: vec![stage.clone()],
            };
            let text = preset.to_ogon_string().unwrap();
            let decoded = AudioPreset::from_ogon_string(&text).unwrap();
            assert_eq!(decoded, preset);
            let json = preset.to_json().unwrap();
            let decoded_json = AudioPreset::from_json(&json).unwrap();
            assert_eq!(decoded_json, preset);
        }
    }

    #[test]
    fn audio_preset_ogon_is_canonical_and_deterministic() {
        let preset = effect_preset();
        let a = preset.to_ogon_string().unwrap();
        let b = preset.to_ogon_string().unwrap();
        assert_eq!(a, b);
        let reparsed = AudioPreset::from_ogon_string(&a).unwrap();
        let c = reparsed.to_ogon_string().unwrap();
        assert_eq!(a, c);
    }

    #[test]
    fn audio_preset_ogon_rejects_invalid_input() {
        let valid = effect_preset().to_ogon_string().unwrap();

        let json = effect_preset().to_json().unwrap();
        assert!(matches!(
            AudioPreset::from_ogon_string(&json),
            Err(AudioGraphError::JsonNotAllowed)
        ));

        let broken = valid.replace("@AudioPreset preset", "@Broken nope");
        assert!(AudioPreset::from_ogon_string(&broken).is_err());

        let unknown = valid.replace("stages=", "oops=1, stages=");
        assert!(AudioPreset::from_ogon_string(&unknown).is_err());

        let missing = valid.replace("mix=0.3", "oops=0.3");
        assert!(AudioPreset::from_ogon_string(&missing).is_err());

        let nan = valid.replace("mix=0.3", "mix=NaN");
        assert!(AudioPreset::from_ogon_string(&nan).is_err());

        let inf = valid.replace("mix=0.3", "mix=Infinity");
        assert!(AudioPreset::from_ogon_string(&inf).is_err());

        let bad_limit = valid.replace("delay_seconds=0.1", "delay_seconds=999");
        assert!(AudioPreset::from_ogon_string(&bad_limit).is_err());

        let oversized = "x".repeat(MAX_AUDIO_PRESET_OGON_BYTES + 1);
        assert!(matches!(
            AudioPreset::from_ogon_string(&oversized),
            Err(AudioGraphError::OgonTooLarge { .. })
        ));

        let wrong_schema = valid.replace("#!schema \"1\"", "#!schema \"2\"");
        assert!(AudioPreset::from_ogon_string(&wrong_schema).is_err());
    }

    #[test]
    fn audio_preset_effects_build_and_render_delay_changes_signal() {
        let preset = AudioPreset {
            spec: AudioSpec {
                sample_rate: 8_000,
                channels: 1,
                block_size: 64,
            },
            stages: vec![
                AudioStage::Sine {
                    frequency: 100.0,
                    amplitude: 0.5,
                },
                AudioStage::Delay {
                    delay_seconds: 0.01, // 80 samples at 8 kHz
                    feedback: 0.0,
                    mix: 1.0,
                },
            ],
        };
        let mut graph = preset.build().unwrap();
        let wet = graph.render_to_asset(0.05).unwrap();
        let mut graph_dry = AudioPreset {
            spec: preset.spec,
            stages: vec![AudioStage::Sine {
                frequency: 100.0,
                amplitude: 0.5,
            }],
        }
        .build()
        .unwrap();
        let dry = graph_dry.render_to_asset(0.05).unwrap();
        assert!(wet.buffer().samples().iter().all(|s| s.is_finite()));
        assert!(wet.buffer().samples().iter().any(|s| s.abs() > 1.0e-4));
        // Wet-only delay shifts the signal: first frame differs from dry.
        let dry0 = dry.buffer().channel_sample(0, 0).unwrap();
        let wet0 = wet.buffer().channel_sample(0, 0).unwrap();
        assert!((dry0 - 0.0).abs() < 1.0e-6);
        assert!(wet0.abs() < 1.0e-4);
        // Later samples should carry delayed energy.
        let wet_late = wet.buffer().channel_sample(0, 90).unwrap();
        assert!(wet_late.abs() > 1.0e-3);
    }

    #[test]
    fn audio_preset_effects_limiter_limits_peak_and_compressor_reduces_loud() {
        let spec = AudioSpec {
            sample_rate: 8_000,
            channels: 1,
            block_size: 64,
        };
        let mut limited = AudioPreset {
            spec,
            stages: vec![
                AudioStage::Sine {
                    frequency: 100.0,
                    amplitude: 1.0,
                },
                AudioStage::Limiter {
                    ceiling_db: -6.0,
                    release_ms: 50.0,
                },
            ],
        }
        .build()
        .unwrap();
        let limited_asset = limited.render_to_asset(0.2).unwrap();
        let ceiling = 10.0_f32.powf(-6.0 / 20.0);
        let peak = limited_asset
            .buffer()
            .samples()
            .iter()
            .fold(0.0_f32, |acc, s| acc.max(s.abs()));
        assert!(peak <= ceiling + 0.02);

        let mut dry = AudioPreset {
            spec,
            stages: vec![AudioStage::Sine {
                frequency: 100.0,
                amplitude: 0.9,
            }],
        }
        .build()
        .unwrap();
        let dry_asset = dry.render_to_asset(0.2).unwrap();
        let mut compressed = AudioPreset {
            spec,
            stages: vec![
                AudioStage::Sine {
                    frequency: 100.0,
                    amplitude: 0.9,
                },
                AudioStage::Compressor {
                    threshold_db: -24.0,
                    ratio: 8.0,
                    attack_ms: 1.0,
                    release_ms: 80.0,
                    knee_db: 0.0,
                    makeup_gain_db: 0.0,
                    stereo_link: false,
                },
            ],
        }
        .build()
        .unwrap();
        let compressed_asset = compressed.render_to_asset(0.2).unwrap();
        let dry_rms = (dry_asset
            .buffer()
            .samples()
            .iter()
            .map(|s| s * s)
            .sum::<f32>()
            / dry_asset.buffer().samples().len() as f32)
            .sqrt();
        let comp_rms = (compressed_asset
            .buffer()
            .samples()
            .iter()
            .map(|s| s * s)
            .sum::<f32>()
            / compressed_asset.buffer().samples().len() as f32)
            .sqrt();
        assert!(comp_rms < dry_rms * 0.8);
    }

    #[test]
    fn audio_preset_reverb_produces_tail_and_render_to_wav() {
        let spec = AudioSpec {
            sample_rate: 8_000,
            channels: 1,
            block_size: 64,
        };
        let preset = AudioPreset {
            spec,
            stages: vec![
                AudioStage::Sine {
                    frequency: 200.0,
                    amplitude: 0.6,
                },
                AudioStage::Gain { gain: 1.0 },
                AudioStage::Reverb {
                    room_size: 0.8,
                    decay: 1.5,
                    damping: 0.2,
                    mix: 0.5,
                },
            ],
        };
        let mut graph = preset.build().unwrap();
        let asset = graph.render_to_asset(1.0).unwrap();
        assert!(asset.buffer().samples().iter().all(|s| s.is_finite()));
        let energy: f32 = asset.buffer().samples().iter().map(|s| s * s).sum();
        assert!(energy > 0.01);

        let mut graph2 = preset.build().unwrap();
        let path = temp_path("wav");
        graph2.render_to_wav(&path, 0.25).unwrap();
        let meta = std::fs::metadata(&path).unwrap();
        assert!(meta.len() > 44);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn audio_preset_effects_reject_invalid_build_params() {
        let spec = AudioSpec {
            sample_rate: 8_000,
            channels: 1,
            block_size: 64,
        };
        let bad_delay = AudioPreset {
            spec,
            stages: vec![AudioStage::Delay {
                delay_seconds: 20.0,
                feedback: 0.2,
                mix: 0.5,
            }],
        };
        assert!(bad_delay.build().is_err());

        let bad_comp = AudioPreset {
            spec,
            stages: vec![AudioStage::Compressor {
                threshold_db: 1.0,
                ratio: 2.0,
                attack_ms: 1.0,
                release_ms: 1.0,
                knee_db: 0.0,
                makeup_gain_db: 0.0,
                stereo_link: false,
            }],
        };
        assert!(bad_comp.build().is_err());
    }
}
