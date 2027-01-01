//! Bridge from the deterministic core [`Graph`] to a real-time [`AudioGraph`].
//!
//! Core graph nodes named `AudioSine`, `AudioWhiteNoise`, `AudioGain`,
//! `AudioPanner`, `AudioBiquad`, `AudioSpatial`, `AudioClip`, and `AudioMixer` use
//! the `"audio"` port type. A linear chain (one source or one mixer followed by
//! effects, ending at the selected root) is translated into prepared
//! [`AudioProcessor`] stages without allocating
//! during audio callbacks. Mixer inputs must be generator sources
//! (`AudioSine`, `AudioWhiteNoise`, or `AudioClip`) ordered by destination port,
//! with optional per-input `gain0`, `gain1`, ... parameters.

use std::fmt;

use crate::audio::AudioSpec;
use crate::audio_graph::{AudioGraph, AudioGraphError};
use crate::audio_nodes::{
    AudioClipSource, AudioNodeError, AudioProcessor, BiquadProcessor, Gain, MixerProcessor, Panner,
    SineOscillator, WhiteNoise,
};
use crate::dsp::BiquadType;
use crate::spatial::{SpatialError, SpatialProcessor, Spatializer};
use crate::{Graph, GraphError, Node, NodeId, Value};

const AUDIO_PORT: &str = "audio";
const MAX_BRIDGE_CHAIN_STAGES: usize = 1024;
const MAX_BRIDGE_MIXER_INPUTS: usize = 256;
const MAX_BRIDGE_CLIP_PATH_BYTES: usize = 4096;

#[derive(Debug)]
/// Errors produced while translating a core graph into an audio graph.
pub enum AudioBridgeError {
    /// Core graph structure error.
    Graph(GraphError),
    /// Audio graph construction error.
    Audio(AudioGraphError),
    /// Node kind is not supported by the audio bridge.
    UnsupportedNode(String),
    /// Audio node has invalid port declarations.
    InvalidPorts(NodeId),
    /// Audio node is not part of a linear chain.
    NonLinearGraph(NodeId),
    /// A node parameter is missing or invalid.
    InvalidParameter {
        /// Node whose parameter is invalid.
        node: NodeId,
        /// Description of the invalid parameter.
        message: String,
    },
}
impl fmt::Display for AudioBridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Graph(error) => write!(f, "ошибка графа в аудиомосте: {error}"),
            Self::Audio(error) => write!(f, "ошибка сборки аудиомоста: {error}"),
            Self::UnsupportedNode(name) => {
                write!(f, "аудиомост не поддерживает узел {name}")
            }
            Self::InvalidPorts(node) => {
                write!(
                    f,
                    "у аудиоузла {} некорректное объявление портов",
                    node.get()
                )
            }
            Self::NonLinearGraph(node) => {
                write!(f, "аудиоузел {} не входит в линейную цепочку", node.get())
            }
            Self::InvalidParameter { node, message } => {
                write!(f, "ошибка параметра аудиоузла {}: {message}", node.get())
            }
        }
    }
}
impl std::error::Error for AudioBridgeError {}
impl From<GraphError> for AudioBridgeError {
    fn from(value: GraphError) -> Self {
        Self::Graph(value)
    }
}
impl From<AudioGraphError> for AudioBridgeError {
    fn from(value: AudioGraphError) -> Self {
        Self::Audio(value)
    }
}
impl From<AudioNodeError> for AudioBridgeError {
    fn from(value: AudioNodeError) -> Self {
        Self::Audio(AudioGraphError::from(value))
    }
}
impl From<SpatialError> for AudioBridgeError {
    fn from(value: SpatialError) -> Self {
        Self::Audio(AudioGraphError::from(value))
    }
}

fn node_kind(node: &Node, id: NodeId) -> Result<Kind, AudioBridgeError> {
    let kind = match node.name() {
        "AudioSine" | "AudioWhiteNoise" | "AudioClip" => Kind::Source,
        "AudioGain" | "AudioPanner" | "AudioBiquad" | "AudioSpatial" => Kind::Effect,
        "AudioMixer" => Kind::Mixer,
        other => {
            return Err(AudioBridgeError::UnsupportedNode(other.to_owned()));
        }
    };
    let inputs = node.input_types();
    let outputs = node.output_types();
    let valid = match kind {
        Kind::Source => inputs.is_empty() && outputs.len() == 1 && outputs[0] == AUDIO_PORT,
        Kind::Effect => {
            inputs.len() == 1
                && inputs[0] == AUDIO_PORT
                && outputs.len() == 1
                && outputs[0] == AUDIO_PORT
        }
        Kind::Mixer => {
            !inputs.is_empty()
                && inputs.iter().all(|port| port == AUDIO_PORT)
                && outputs.len() == 1
                && outputs[0] == AUDIO_PORT
        }
    };
    if !valid {
        return Err(AudioBridgeError::InvalidPorts(id));
    }
    Ok(kind)
}

enum Kind {
    Source,
    Effect,
    Mixer,
}

/// Translate a linear audio node chain ending at `root` into a prepared [`AudioGraph`].
pub fn build_audio_graph(
    graph: &Graph,
    root: NodeId,
    spec: AudioSpec,
) -> Result<AudioGraph, AudioBridgeError> {
    let chain = collect_chain(graph, root)?;
    let mut output = AudioGraph::new(spec)?;
    for id in chain {
        let node = graph.node(id).ok_or(GraphError::UnknownNode(id))?;
        push_stage(&mut output, graph, id, node)?;
    }
    output.prepare()?;
    Ok(output)
}

fn collect_chain(graph: &Graph, root: NodeId) -> Result<Vec<NodeId>, AudioBridgeError> {
    let mut chain = Vec::new();
    let mut current = root;
    let mut visited = std::collections::BTreeSet::new();
    loop {
        if !visited.insert(current) {
            return Err(AudioBridgeError::NonLinearGraph(current));
        }
        if chain.len() >= MAX_BRIDGE_CHAIN_STAGES {
            return Err(AudioBridgeError::InvalidParameter {
                node: current,
                message: format!(
                    "слишком длинная аудиоцепочка: максимум {MAX_BRIDGE_CHAIN_STAGES} стадий"
                ),
            });
        }
        let node = graph
            .node(current)
            .ok_or(GraphError::UnknownNode(current))?;
        match node_kind(node, current)? {
            Kind::Source => {
                chain.push(current);
                break;
            }
            Kind::Mixer => {
                // A mixer terminates the upward traversal: its wired inputs must all be
                // generator sources ordered by destination port.
                mixer_inputs(graph, current)?;
                chain.push(current);
                break;
            }
            Kind::Effect => {
                chain.push(current);
                let incoming = graph.dependencies(current)?;
                let [source] = incoming.as_slice() else {
                    return Err(AudioBridgeError::NonLinearGraph(current));
                };
                current = *source;
            }
        }
    }
    chain.reverse();
    Ok(chain)
}

/// Return the source node for every wired mixer input ordered by destination port.
///
/// Every declared input port must be wired contiguously from port 0 and every upstream
/// node must be a generator source; effects and nested mixers are rejected as
/// non-linear.
fn mixer_inputs(graph: &Graph, id: NodeId) -> Result<Vec<NodeId>, AudioBridgeError> {
    let node = graph.node(id).ok_or(GraphError::UnknownNode(id))?;
    let declared_inputs = node.input_types().len();
    if declared_inputs > MAX_BRIDGE_MIXER_INPUTS {
        return Err(AudioBridgeError::InvalidParameter {
            node: id,
            message: format!(
                "слишком много входов микшера: {declared_inputs} при лимите {MAX_BRIDGE_MIXER_INPUTS}"
            ),
        });
    }
    let mut incoming = Vec::new();
    for connection in graph.connections() {
        if connection.destination == id {
            incoming.push((connection.destination_port, connection.source));
        }
    }
    incoming.sort_by_key(|(port, _)| *port);
    if incoming.is_empty() || incoming.len() != declared_inputs {
        return Err(AudioBridgeError::InvalidPorts(id));
    }
    if incoming.len() > MAX_BRIDGE_MIXER_INPUTS {
        return Err(AudioBridgeError::InvalidParameter {
            node: id,
            message: format!(
                "слишком много входов микшера: {} при лимите {MAX_BRIDGE_MIXER_INPUTS}",
                incoming.len()
            ),
        });
    }
    let mut sources = Vec::with_capacity(incoming.len());
    for (index, (port, source)) in incoming.iter().enumerate() {
        if usize::try_from(*port).ok() != Some(index) {
            return Err(AudioBridgeError::InvalidPorts(id));
        }
        let source_node = graph
            .node(*source)
            .ok_or(GraphError::UnknownNode(*source))?;
        if !matches!(node_kind(source_node, *source)?, Kind::Source) {
            return Err(AudioBridgeError::NonLinearGraph(*source));
        }
        sources.push(*source);
    }
    Ok(sources)
}

enum SourceProcessor {
    Sine(SineOscillator),
    WhiteNoise(WhiteNoise),
    Clip(AudioClipSource),
}

impl AudioProcessor for SourceProcessor {
    fn prepare(&mut self, spec: AudioSpec) -> Result<(), AudioNodeError> {
        match self {
            Self::Sine(processor) => processor.prepare(spec),
            Self::WhiteNoise(processor) => processor.prepare(spec),
            Self::Clip(processor) => processor.prepare(spec),
        }
    }

    fn process(&mut self, buffer: &mut crate::audio::AudioBuffer) -> Result<(), AudioNodeError> {
        match self {
            Self::Sine(processor) => processor.process(buffer),
            Self::WhiteNoise(processor) => processor.process(buffer),
            Self::Clip(processor) => processor.process(buffer),
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Sine(processor) => processor.reset(),
            Self::WhiteNoise(processor) => processor.reset(),
            Self::Clip(processor) => processor.reset(),
        }
    }
}

fn build_source(id: NodeId, node: &Node) -> Result<SourceProcessor, AudioBridgeError> {
    match node.name() {
        "AudioSine" => {
            let frequency = number(node, id, "frequency", 440.0)?;
            let amplitude = number(node, id, "amplitude", 0.5)?;
            Ok(SourceProcessor::Sine(SineOscillator::new(
                frequency, amplitude,
            )?))
        }
        "AudioWhiteNoise" => {
            let amplitude = number(node, id, "amplitude", 0.5)?;
            let seed = integer(node, id, "seed", 1)?;
            let seed = u64::try_from(seed).map_err(|_| invalid(id, "seed must be non-negative"))?;
            Ok(SourceProcessor::WhiteNoise(WhiteNoise::new(
                amplitude, seed,
            )?))
        }
        "AudioClip" => {
            let path = text(node, id, "path")?;
            if path.is_empty() {
                return Err(invalid(id, "path must not be empty"));
            }
            if path.len() > MAX_BRIDGE_CLIP_PATH_BYTES {
                return Err(invalid(
                    id,
                    &format!(
                        "path is too long ({} > {MAX_BRIDGE_CLIP_PATH_BYTES} bytes)",
                        path.len()
                    ),
                ));
            }
            let mut clip = AudioClipSource::from_wav(path)?;
            clip.set_loop(boolean(node, id, "looping", false)?);
            Ok(SourceProcessor::Clip(clip))
        }
        other => Err(AudioBridgeError::UnsupportedNode(other.to_owned())),
    }
}

fn push_stage(
    graph: &mut AudioGraph,
    core: &Graph,
    id: NodeId,
    node: &Node,
) -> Result<(), AudioBridgeError> {
    match node.name() {
        "AudioSine" | "AudioWhiteNoise" | "AudioClip" => {
            graph.push(build_source(id, node)?);
        }
        "AudioMixer" => {
            let inputs = mixer_inputs(core, id)?;
            let mut mixer = MixerProcessor::new();
            for (index, source_id) in inputs.iter().enumerate() {
                let gain = number(node, id, &format!("gain{index}"), 1.0)?;
                let source_node = core
                    .node(*source_id)
                    .ok_or(GraphError::UnknownNode(*source_id))?;
                mixer.add_source(build_source(*source_id, source_node)?, gain)?;
            }
            graph.push(mixer);
        }
        "AudioGain" => {
            graph.push(Gain::new(number(node, id, "gain", 1.0)?)?);
        }
        "AudioPanner" => {
            graph.push(Panner::new(number(node, id, "pan", 0.0)?)?);
        }
        "AudioBiquad" => {
            let filter = match text(node, id, "filter")?.as_str() {
                "low_pass" => BiquadType::LowPass,
                "high_pass" => BiquadType::HighPass,
                "band_pass" => BiquadType::BandPass,
                "notch" => BiquadType::Notch,
                "peak" => BiquadType::Peak,
                "low_shelf" => BiquadType::LowShelf,
                "high_shelf" => BiquadType::HighShelf,
                other => {
                    return Err(invalid(id, &format!("unknown biquad filter {other}")));
                }
            };
            graph.push(BiquadProcessor::new(
                filter,
                number_f64(node, id, "frequency", 1000.0)?,
                number_f64(node, id, "q", 0.707)?,
                number_f64(node, id, "gainDb", 0.0)?,
            ));
        }
        "AudioSpatial" => {
            let mut spatializer = Spatializer::new();
            if let Some(position) = vector3(node, id, "listenerPosition")? {
                spatializer.set_listener_position(position)?;
            }
            if let Some((forward, up)) = listener_orientation(node, id)? {
                spatializer.set_listener_orientation(forward, up)?;
            }
            if let Some(position) = vector3(node, id, "sourcePosition")? {
                spatializer.set_source_position(position)?;
            }
            graph.push(SpatialProcessor::new(spatializer));
        }
        other => return Err(AudioBridgeError::UnsupportedNode(other.to_owned())),
    }
    Ok(())
}

fn invalid(node: NodeId, message: &str) -> AudioBridgeError {
    AudioBridgeError::InvalidParameter {
        node,
        message: message.to_owned(),
    }
}

fn number(node: &Node, id: NodeId, name: &str, default: f32) -> Result<f32, AudioBridgeError> {
    let value = match node.parameter(name) {
        Some(Value::Number(value)) => *value as f32,
        Some(Value::Integer(value)) => *value as f32,
        Some(other) => {
            return Err(invalid(
                id,
                &format!("{name} must be numeric, got {}", other.type_name()),
            ));
        }
        None => default,
    };
    if !value.is_finite() {
        return Err(invalid(id, &format!("{name} must be finite")));
    }
    Ok(value)
}

fn number_f64(node: &Node, id: NodeId, name: &str, default: f64) -> Result<f64, AudioBridgeError> {
    let value = match node.parameter(name) {
        Some(Value::Number(value)) => *value,
        Some(Value::Integer(value)) => *value as f64,
        Some(other) => {
            return Err(invalid(
                id,
                &format!("{name} must be numeric, got {}", other.type_name()),
            ));
        }
        None => default,
    };
    if !value.is_finite() {
        return Err(invalid(id, &format!("{name} must be finite")));
    }
    // Clamp Q to valid range (0.001 ..= 1000) to prevent filter instability
    if name == "q" && !(0.001..=1000.0).contains(&value) {
        return Err(invalid(
            id,
            &format!("{name} must be in [0.001, 1000], got {value}"),
        ));
    }
    // Clamp gainDb to reasonable audio range
    if name == "gainDb" && !(-96.0..=48.0).contains(&value) {
        return Err(invalid(
            id,
            &format!("{name} must be in [-96, 48], got {value}"),
        ));
    }
    Ok(value)
}

fn integer(node: &Node, id: NodeId, name: &str, default: i64) -> Result<i64, AudioBridgeError> {
    match node.parameter(name) {
        Some(Value::Integer(value)) => Ok(*value),
        Some(Value::Number(value))
            if value.is_finite()
                && value.fract() == 0.0
                && *value >= i64::MIN as f64
                && *value <= i64::MAX as f64 =>
        {
            Ok(*value as i64)
        }
        Some(other) => Err(invalid(
            id,
            &format!("{name} must be an integer, got {}", other.type_name()),
        )),
        None => Ok(default),
    }
}

fn boolean(node: &Node, id: NodeId, name: &str, default: bool) -> Result<bool, AudioBridgeError> {
    match node.parameter(name) {
        Some(Value::Bool(value)) => Ok(*value),
        Some(other) => Err(invalid(
            id,
            &format!("{name} must be a bool, got {}", other.type_name()),
        )),
        None => Ok(default),
    }
}

fn text(node: &Node, id: NodeId, name: &str) -> Result<String, AudioBridgeError> {
    match node.parameter(name) {
        Some(Value::Text(value)) => Ok(value.clone()),
        Some(other) => Err(invalid(
            id,
            &format!("{name} must be text, got {}", other.type_name()),
        )),
        None => Err(invalid(id, &format!("{name} is required"))),
    }
}

fn vector3(node: &Node, id: NodeId, name: &str) -> Result<Option<[f32; 3]>, AudioBridgeError> {
    match node.parameter(name) {
        Some(Value::Vector3(value)) if value.iter().all(|component| component.is_finite()) => {
            Ok(Some(*value))
        }
        Some(Value::Vector3(_)) => Err(invalid(id, &format!("{name} must be finite"))),
        Some(other) => Err(invalid(
            id,
            &format!("{name} must be a vec3, got {}", other.type_name()),
        )),
        None => Ok(None),
    }
}

type ListenerOrientation = ([f32; 3], [f32; 3]);

fn listener_orientation(
    node: &Node,
    id: NodeId,
) -> Result<Option<ListenerOrientation>, AudioBridgeError> {
    let forward = vector3(node, id, "listenerForward")?;
    let up = vector3(node, id, "listenerUp")?;
    match (forward, up) {
        (Some(forward), Some(up)) => Ok(Some((forward, up))),
        (None, None) => Ok(None),
        _ => Err(invalid(
            id,
            "listenerForward and listenerUp must be provided together",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::AudioBuffer;
    use crate::audio_asset::AudioAsset;
    use crate::Connection;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    fn spec() -> AudioSpec {
        AudioSpec {
            sample_rate: 8_000,
            channels: 2,
            block_size: 16,
        }
    }

    fn add_node(graph: &mut Graph, name: &str, source: bool) -> NodeId {
        let node = if source {
            Node::new(name, vec![], vec![AUDIO_PORT.into()])
        } else {
            Node::new(name, vec![AUDIO_PORT.into()], vec![AUDIO_PORT.into()])
        };
        graph.add_node(node).unwrap()
    }

    fn connect(graph: &mut Graph, source: NodeId, destination: NodeId) {
        connect_port(graph, source, destination, 0);
    }

    fn connect_port(graph: &mut Graph, source: NodeId, destination: NodeId, port: u32) {
        graph
            .connect(Connection {
                source,
                source_port: 0,
                destination,
                destination_port: port,
            })
            .unwrap();
    }

    fn add_mixer(graph: &mut Graph, inputs: usize) -> NodeId {
        graph
            .add_node(Node::new(
                "AudioMixer",
                vec![AUDIO_PORT.into(); inputs],
                vec![AUDIO_PORT.into()],
            ))
            .unwrap()
    }

    fn temp_path(extension: &str) -> PathBuf {
        let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "threetone-audio-bridge-{}-{id}.{extension}",
            std::process::id()
        ))
    }

    #[test]
    fn audio_bridge_error_display_is_russian() {
        let text = AudioBridgeError::UnsupportedNode("Test".to_owned()).to_string();
        assert!(text.contains("аудиомост"));
        assert!(text
            .chars()
            .any(|ch| ('\u{0400}'..='\u{04FF}').contains(&ch)));
    }

    #[test]
    fn builds_linear_chain_matching_manual_audio_graph() {
        let mut graph = Graph::new();
        let sine = add_node(&mut graph, "AudioSine", true);
        let gain = add_node(&mut graph, "AudioGain", false);
        let biquad = add_node(&mut graph, "AudioBiquad", false);
        graph
            .node_mut(sine)
            .unwrap()
            .set_parameter("frequency", Value::Number(100.0));
        graph
            .node_mut(sine)
            .unwrap()
            .set_parameter("amplitude", Value::Number(0.8));
        graph
            .node_mut(gain)
            .unwrap()
            .set_parameter("gain", Value::Number(0.5));
        {
            let node = graph.node_mut(biquad).unwrap();
            node.set_parameter("filter", Value::Text("low_pass".into()));
            node.set_parameter("frequency", Value::Number(3000.0));
            node.set_parameter("q", Value::Number(0.707));
        }
        connect(&mut graph, sine, gain);
        connect(&mut graph, gain, biquad);
        let mut bridged = build_audio_graph(&graph, biquad, spec()).unwrap();

        let mut manual = AudioGraph::new(spec()).unwrap();
        manual.push(SineOscillator::new(100.0, 0.8).unwrap());
        manual.push(Gain::new(0.5).unwrap());
        manual.push(BiquadProcessor::new(
            BiquadType::LowPass,
            3000.0,
            0.707,
            0.0,
        ));
        manual.prepare().unwrap();

        let mut bridged_buffer = AudioBuffer::new(spec(), 16).unwrap();
        let mut manual_buffer = AudioBuffer::new(spec(), 16).unwrap();
        bridged.process_block(&mut bridged_buffer).unwrap();
        manual.process_block(&mut manual_buffer).unwrap();
        assert_eq!(bridged_buffer.samples(), manual_buffer.samples());

        let asset = bridged.render_to_asset(0.01).unwrap();
        assert_eq!(asset.buffer().frames(), 80);
    }

    #[test]
    fn builds_clip_and_spatial_chain_and_loops() {
        let clip_spec = AudioSpec {
            sample_rate: 8_000,
            channels: 1,
            block_size: 4,
        };
        let mut buffer = AudioBuffer::new(clip_spec, 4).unwrap();
        buffer.samples_mut().copy_from_slice(&[0.1, 0.2, 0.3, 0.4]);
        let path = temp_path("wav");
        AudioAsset::new(buffer).save_wav(&path).unwrap();

        let mut graph = Graph::new();
        let clip = add_node(&mut graph, "AudioClip", true);
        let gain = add_node(&mut graph, "AudioGain", false);
        {
            let node = graph.node_mut(clip).unwrap();
            node.set_parameter("path", Value::Text(path.to_string_lossy().into_owned()));
            node.set_parameter("looping", Value::Bool(true));
        }
        graph
            .node_mut(gain)
            .unwrap()
            .set_parameter("gain", Value::Number(0.5));
        connect(&mut graph, clip, gain);
        let mut bridged = build_audio_graph(&graph, gain, spec()).unwrap();
        let asset = bridged.render_to_asset(0.01).unwrap();
        assert_eq!(asset.buffer().frames(), 80);
        assert!((asset.buffer().channel_sample(0, 0).unwrap() - 0.05).abs() < 1.0e-6);
        assert!((asset.buffer().channel_sample(1, 0).unwrap() - 0.05).abs() < 1.0e-6);
        assert!((asset.buffer().channel_sample(0, 4).unwrap() - 0.05).abs() < 1.0e-6);
        let _ = std::fs::remove_file(&path);

        let mut spatial_graph = Graph::new();
        let sine = add_node(&mut spatial_graph, "AudioSine", true);
        let spatial = add_node(&mut spatial_graph, "AudioSpatial", false);
        spatial_graph
            .node_mut(spatial)
            .unwrap()
            .set_parameter("sourcePosition", Value::Vector3([2.0, 0.0, 0.0]));
        connect(&mut spatial_graph, sine, spatial);
        let mut bridged = build_audio_graph(&spatial_graph, spatial, spec()).unwrap();
        let asset = bridged.render_to_asset(0.01).unwrap();
        let left_energy: f32 = (0..asset.buffer().frames())
            .map(|frame| {
                let sample = asset.buffer().channel_sample(0, frame).unwrap();
                sample * sample
            })
            .sum();
        let right_energy: f32 = (0..asset.buffer().frames())
            .map(|frame| {
                let sample = asset.buffer().channel_sample(1, frame).unwrap();
                sample * sample
            })
            .sum();
        assert!(right_energy > left_energy);
    }

    #[test]
    fn builds_source_only_and_white_noise_chains() {
        let mut graph = Graph::new();
        let noise = add_node(&mut graph, "AudioWhiteNoise", true);
        let panner = add_node(&mut graph, "AudioPanner", false);
        {
            let node = graph.node_mut(noise).unwrap();
            node.set_parameter("amplitude", Value::Number(0.25));
            node.set_parameter("seed", Value::Integer(7));
        }
        graph
            .node_mut(panner)
            .unwrap()
            .set_parameter("pan", Value::Number(-1.0));
        connect(&mut graph, noise, panner);
        let mut bridged = build_audio_graph(&graph, panner, spec()).unwrap();
        let first = bridged.render_to_asset(0.005).unwrap();
        assert!(first.buffer().samples().iter().any(|sample| *sample != 0.0));
        assert_eq!(first.buffer().spec().channels, 2);

        let mut source_graph = Graph::new();
        let sine = add_node(&mut source_graph, "AudioSine", true);
        let bridged = build_audio_graph(&source_graph, sine, spec()).unwrap();
        assert_eq!(bridged.len(), 1);
    }

    fn two_input_mixer_graph() -> (Graph, NodeId) {
        let mut graph = Graph::new();
        let left = add_node(&mut graph, "AudioSine", true);
        let right = add_node(&mut graph, "AudioSine", true);
        let mixer = graph
            .add_node(Node::new(
                "AudioGain",
                vec![AUDIO_PORT.into(), AUDIO_PORT.into()],
                vec![AUDIO_PORT.into()],
            ))
            .unwrap();
        graph
            .connect(Connection {
                source: left,
                source_port: 0,
                destination: mixer,
                destination_port: 0,
            })
            .unwrap();
        graph
            .connect(Connection {
                source: right,
                source_port: 0,
                destination: mixer,
                destination_port: 1,
            })
            .unwrap();
        (graph, mixer)
    }

    #[test]
    fn rejects_unsupported_invalid_and_nonlinear_graphs() {
        let mut graph = Graph::new();
        let core_gain = graph
            .add_node(Node::new(
                "Gain",
                vec!["number".into()],
                vec!["number".into()],
            ))
            .unwrap();
        assert!(matches!(
            build_audio_graph(&graph, core_gain, spec()),
            Err(AudioBridgeError::UnsupportedNode(_) | AudioBridgeError::InvalidPorts(_))
        ));

        let mut graph = Graph::new();
        let bad_ports = graph
            .add_node(Node::new("AudioGain", vec![], vec![AUDIO_PORT.into()]))
            .unwrap();
        assert!(matches!(
            build_audio_graph(&graph, bad_ports, spec()),
            Err(AudioBridgeError::InvalidPorts(_))
        ));

        let (graph, mixer) = two_input_mixer_graph();
        assert!(matches!(
            build_audio_graph(&graph, mixer, spec()),
            Err(AudioBridgeError::InvalidPorts(_) | AudioBridgeError::NonLinearGraph(_))
        ));

        let mut graph = Graph::new();
        let clip = add_node(&mut graph, "AudioClip", true);
        assert!(matches!(
            build_audio_graph(&graph, clip, spec()),
            Err(AudioBridgeError::InvalidParameter { .. })
        ));

        let mut graph = Graph::new();
        let sine = add_node(&mut graph, "AudioSine", true);
        let gain = add_node(&mut graph, "AudioGain", false);
        graph
            .node_mut(gain)
            .unwrap()
            .set_parameter("gain", Value::Text("loud".into()));
        connect(&mut graph, sine, gain);
        assert!(matches!(
            build_audio_graph(&graph, gain, spec()),
            Err(AudioBridgeError::InvalidParameter { .. })
        ));

        let mut graph = Graph::new();
        let sine = add_node(&mut graph, "AudioSine", true);
        let panner = add_node(&mut graph, "AudioPanner", false);
        graph
            .node_mut(panner)
            .unwrap()
            .set_parameter("pan", Value::Number(0.5));
        connect(&mut graph, sine, panner);
        let mono = AudioSpec {
            channels: 1,
            ..spec()
        };
        assert!(matches!(
            build_audio_graph(&graph, panner, mono),
            Err(AudioBridgeError::Audio(_))
        ));

        let mut graph = Graph::new();
        let sine = add_node(&mut graph, "AudioSine", true);
        let spatial = add_node(&mut graph, "AudioSpatial", false);
        graph
            .node_mut(spatial)
            .unwrap()
            .set_parameter("listenerForward", Value::Vector3([0.0, 0.0, -1.0]));
        connect(&mut graph, sine, spatial);
        assert!(matches!(
            build_audio_graph(&graph, spatial, spec()),
            Err(AudioBridgeError::InvalidParameter { .. })
        ));

        let mut graph = Graph::new();
        let node = add_node(&mut graph, "AudioSine", true);
        graph.remove_node(node).unwrap();
        assert!(matches!(
            build_audio_graph(&graph, node, spec()),
            Err(AudioBridgeError::Graph(GraphError::UnknownNode(_)))
        ));
    }

    #[test]
    fn mixer_orders_inputs_by_destination_port_and_matches_manual() {
        let mut graph = Graph::new();
        let sine_a = add_node(&mut graph, "AudioSine", true);
        let sine_b = add_node(&mut graph, "AudioSine", true);
        {
            let node = graph.node_mut(sine_a).unwrap();
            node.set_parameter("frequency", Value::Number(100.0));
            node.set_parameter("amplitude", Value::Number(0.8));
        }
        {
            let node = graph.node_mut(sine_b).unwrap();
            node.set_parameter("frequency", Value::Number(300.0));
            node.set_parameter("amplitude", Value::Number(0.4));
        }
        let mixer = add_mixer(&mut graph, 2);
        {
            let node = graph.node_mut(mixer).unwrap();
            node.set_parameter("gain0", Value::Number(0.25));
            node.set_parameter("gain1", Value::Number(0.5));
        }
        // Connect in reverse order: port 0 receives sine_b, port 1 receives sine_a.
        connect_port(&mut graph, sine_a, mixer, 1);
        connect_port(&mut graph, sine_b, mixer, 0);

        let mut bridged = build_audio_graph(&graph, mixer, spec()).unwrap();
        let mut manual = AudioGraph::new(spec()).unwrap();
        let mut manual_mixer = MixerProcessor::new();
        manual_mixer
            .add_source(SineOscillator::new(300.0, 0.4).unwrap(), 0.25)
            .unwrap();
        manual_mixer
            .add_source(SineOscillator::new(100.0, 0.8).unwrap(), 0.5)
            .unwrap();
        manual.push(manual_mixer);
        manual.prepare().unwrap();

        let bridged_asset = bridged.render_to_asset(0.005).unwrap();
        let manual_asset = manual.render_to_asset(0.005).unwrap();
        assert_eq!(
            bridged_asset.buffer().samples(),
            manual_asset.buffer().samples()
        );
        assert_eq!(bridged_asset.buffer().frames(), 40);
        // Frame 20: 100 Hz sine is +1, 300 Hz sine is -1; 0.5*0.8 - 0.25*0.4 = 0.3.
        let sample = bridged_asset.buffer().channel_sample(0, 20).unwrap();
        assert!((sample - 0.3).abs() < 1.0e-4);
        let right = bridged_asset.buffer().channel_sample(1, 20).unwrap();
        assert!((right - 0.3).abs() < 1.0e-4);
    }

    #[test]
    fn mixer_with_clip_and_gain_after_mixer_renders_looped_audio() {
        let clip_spec = AudioSpec {
            sample_rate: 8_000,
            channels: 1,
            block_size: 4,
        };
        let mut buffer = AudioBuffer::new(clip_spec, 4).unwrap();
        buffer.samples_mut().copy_from_slice(&[0.1, 0.2, 0.3, 0.4]);
        let path = temp_path("wav");
        AudioAsset::new(buffer).save_wav(&path).unwrap();

        let mut graph = Graph::new();
        let clip = add_node(&mut graph, "AudioClip", true);
        {
            let node = graph.node_mut(clip).unwrap();
            node.set_parameter("path", Value::Text(path.to_string_lossy().into_owned()));
            node.set_parameter("looping", Value::Bool(true));
        }
        let mixer = add_mixer(&mut graph, 1);
        graph
            .node_mut(mixer)
            .unwrap()
            .set_parameter("gain0", Value::Number(0.5));
        let gain = add_node(&mut graph, "AudioGain", false);
        graph
            .node_mut(gain)
            .unwrap()
            .set_parameter("gain", Value::Number(0.5));
        connect(&mut graph, clip, mixer);
        connect(&mut graph, mixer, gain);

        let mut bridged = build_audio_graph(&graph, gain, spec()).unwrap();
        let asset = bridged.render_to_asset(0.01).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(asset.buffer().frames(), 80);
        assert!(asset.buffer().samples().iter().any(|sample| *sample != 0.0));
        // Clip sample 0.1 * mixer gain 0.5 * post-mixer gain 0.5 = 0.025.
        for frame in [0, 4] {
            let left = asset.buffer().channel_sample(0, frame).unwrap();
            let right = asset.buffer().channel_sample(1, frame).unwrap();
            assert!((left - 0.025).abs() < 1.0e-6);
            assert!((right - 0.025).abs() < 1.0e-6);
        }
    }

    #[test]
    fn mixer_can_be_root_stage_without_following_effects() {
        let mut graph = Graph::new();
        let sine_a = add_node(&mut graph, "AudioSine", true);
        let sine_b = add_node(&mut graph, "AudioSine", true);
        graph
            .node_mut(sine_a)
            .unwrap()
            .set_parameter("frequency", Value::Number(100.0));
        graph
            .node_mut(sine_b)
            .unwrap()
            .set_parameter("frequency", Value::Number(200.0));
        let mixer = add_mixer(&mut graph, 2);
        connect_port(&mut graph, sine_a, mixer, 0);
        connect_port(&mut graph, sine_b, mixer, 1);

        let mut bridged = build_audio_graph(&graph, mixer, spec()).unwrap();
        assert_eq!(bridged.len(), 1);
        let asset = bridged.render_to_asset(0.005).unwrap();
        assert_eq!(asset.buffer().frames(), 40);
        assert!(asset.buffer().samples().iter().any(|sample| *sample != 0.0));
    }

    #[test]
    fn rejects_invalid_mixer_graphs_and_parameters() {
        let mut graph = Graph::new();
        let mixer = graph
            .add_node(Node::new("AudioMixer", vec![], vec![AUDIO_PORT.into()]))
            .unwrap();
        assert!(matches!(
            build_audio_graph(&graph, mixer, spec()),
            Err(AudioBridgeError::InvalidPorts(id)) if id == mixer
        ));

        let mut graph = Graph::new();
        let mixer = graph
            .add_node(Node::new(
                "AudioMixer",
                vec!["number".into()],
                vec![AUDIO_PORT.into()],
            ))
            .unwrap();
        assert!(matches!(
            build_audio_graph(&graph, mixer, spec()),
            Err(AudioBridgeError::InvalidPorts(id)) if id == mixer
        ));

        let mut graph = Graph::new();
        let mixer = add_mixer(&mut graph, 2);
        assert!(matches!(
            build_audio_graph(&graph, mixer, spec()),
            Err(AudioBridgeError::InvalidPorts(id)) if id == mixer
        ));

        // Declared two input ports but only port 0 is wired.
        let mut graph = Graph::new();
        let sine = add_node(&mut graph, "AudioSine", true);
        let mixer = add_mixer(&mut graph, 2);
        connect_port(&mut graph, sine, mixer, 0);
        assert!(matches!(
            build_audio_graph(&graph, mixer, spec()),
            Err(AudioBridgeError::InvalidPorts(id)) if id == mixer
        ));

        let mut graph = Graph::new();
        let sine = add_node(&mut graph, "AudioSine", true);
        let gain = add_node(&mut graph, "AudioGain", false);
        let mixer = add_mixer(&mut graph, 1);
        connect(&mut graph, sine, gain);
        connect(&mut graph, gain, mixer);
        assert!(matches!(
            build_audio_graph(&graph, mixer, spec()),
            Err(AudioBridgeError::NonLinearGraph(id)) if id == gain
        ));

        let mut graph = Graph::new();
        let sine = add_node(&mut graph, "AudioSine", true);
        let inner = add_mixer(&mut graph, 1);
        let outer = add_mixer(&mut graph, 1);
        connect(&mut graph, sine, inner);
        connect(&mut graph, inner, outer);
        assert!(matches!(
            build_audio_graph(&graph, outer, spec()),
            Err(AudioBridgeError::NonLinearGraph(id)) if id == inner
        ));

        for value in [
            Value::Text("loud".into()),
            Value::Number(f64::NAN),
            Value::Number(f64::INFINITY),
        ] {
            let mut graph = Graph::new();
            let sine = add_node(&mut graph, "AudioSine", true);
            let mixer = add_mixer(&mut graph, 1);
            graph.node_mut(mixer).unwrap().set_parameter("gain0", value);
            connect(&mut graph, sine, mixer);
            assert!(matches!(
                build_audio_graph(&graph, mixer, spec()),
                Err(AudioBridgeError::InvalidParameter { node, .. }) if node == mixer
            ));
        }

        let mut graph = Graph::new();
        let clip = add_node(&mut graph, "AudioClip", true);
        let missing = temp_path("wav");
        graph
            .node_mut(clip)
            .unwrap()
            .set_parameter("path", Value::Text(missing.to_string_lossy().into_owned()));
        let mixer = add_mixer(&mut graph, 1);
        connect(&mut graph, clip, mixer);
        assert!(matches!(
            build_audio_graph(&graph, mixer, spec()),
            Err(AudioBridgeError::Audio(_))
        ));
    }

    #[test]
    fn rejects_too_long_audio_chain() {
        let mut graph = Graph::new();
        let source = add_node(&mut graph, "AudioSine", true);
        let mut previous = source;
        // Build a chain with MAX_BRIDGE_CHAIN_STAGES effect nodes after the source:
        // total stages become MAX_BRIDGE_CHAIN_STAGES + 1 and must be rejected.
        for _ in 0..MAX_BRIDGE_CHAIN_STAGES {
            let gain = add_node(&mut graph, "AudioGain", false);
            connect(&mut graph, previous, gain);
            previous = gain;
        }
        let Err(err) = build_audio_graph(&graph, previous, spec()) else {
            panic!("expected error")
        };
        match err {
            AudioBridgeError::InvalidParameter { message, .. } => {
                assert!(message.contains("слишком длинная аудиоцепочка"));
            }
            other => panic!("expected InvalidParameter, got {other:?}"),
        }

        // Boundary: exactly MAX_BRIDGE_CHAIN_STAGES total stages (1 source + 255 gains) is allowed.
        let mut graph = Graph::new();
        let source = add_node(&mut graph, "AudioSine", true);
        let mut previous = source;
        for _ in 0..(MAX_BRIDGE_CHAIN_STAGES - 1) {
            let gain = add_node(&mut graph, "AudioGain", false);
            connect(&mut graph, previous, gain);
            previous = gain;
        }
        let bridged = build_audio_graph(&graph, previous, spec()).unwrap();
        assert_eq!(bridged.len(), MAX_BRIDGE_CHAIN_STAGES);
    }

    #[test]
    fn rejects_mixer_with_too_many_inputs() {
        // The core graph currently caps node port count at 256 as well, so MAX+1 is
        // rejected at graph construction. This still enforces the limit boundary and
        // keeps the test allocation-free and deterministic.
        let mut graph = Graph::new();
        let inputs = MAX_BRIDGE_MIXER_INPUTS + 1;
        let node = Node::new(
            "AudioMixer",
            vec![AUDIO_PORT.into(); inputs],
            vec![AUDIO_PORT.into()],
        );
        let err = graph.add_node(node).unwrap_err();
        assert!(matches!(err, GraphError::LimitExceeded(_)));
    }

    #[test]
    fn rejects_clip_path_too_long() {
        let mut graph = Graph::new();
        let clip = add_node(&mut graph, "AudioClip", true);
        let long_path = "a".repeat(MAX_BRIDGE_CLIP_PATH_BYTES + 1);
        graph
            .node_mut(clip)
            .unwrap()
            .set_parameter("path", Value::Text(long_path));
        let Err(err) = build_audio_graph(&graph, clip, spec()) else {
            panic!("expected error")
        };
        match err {
            AudioBridgeError::InvalidParameter { node, message } => {
                assert_eq!(node, clip);
                assert!(message.contains("path is too long"));
            }
            other => panic!("expected InvalidParameter, got {other:?}"),
        }
    }

    #[test]
    fn accepts_new_max_bridge_boundaries_symbolically() {
        // Clip path at exact max length must pass the length guard (it will fail later
        // when loading the nonexistent file, but not as a path-length error).
        let mut graph = Graph::new();
        let clip = add_node(&mut graph, "AudioClip", true);
        let max_path = "p".repeat(MAX_BRIDGE_CLIP_PATH_BYTES);
        graph
            .node_mut(clip)
            .unwrap()
            .set_parameter("path", Value::Text(max_path));
        let Err(err) = build_audio_graph(&graph, clip, spec()) else {
            panic!("expected error for nonexistent max-length clip path");
        };
        match err {
            AudioBridgeError::InvalidParameter { message, .. } => {
                assert!(!message.contains("path is too long"));
            }
            AudioBridgeError::Audio(_) | AudioBridgeError::Graph(_) => {}
            other => panic!("unexpected error variant: {other:?}"),
        }

        // Mixer input count exactly at max is accepted by bridge validation.
        let mut graph = Graph::new();
        let inputs = MAX_BRIDGE_MIXER_INPUTS;
        let mixer = add_mixer(&mut graph, inputs);
        for port in 0..inputs {
            let source = add_node(&mut graph, "AudioSine", true);
            connect_port(&mut graph, source, mixer, port as u32);
        }
        let bridged = build_audio_graph(&graph, mixer, spec()).unwrap();
        assert_eq!(bridged.len(), 1);
    }

    #[test]
    fn rejects_invalid_numeric_and_orientation_parameters() {
        let mut graph = Graph::new();
        let sine = add_node(&mut graph, "AudioSine", true);
        graph
            .node_mut(sine)
            .unwrap()
            .set_parameter("frequency", Value::Number(f64::NAN));
        assert!(matches!(
            build_audio_graph(&graph, sine, spec()),
            Err(AudioBridgeError::InvalidParameter { .. })
        ));

        let mut graph = Graph::new();
        let noise = add_node(&mut graph, "AudioWhiteNoise", true);
        graph
            .node_mut(noise)
            .unwrap()
            .set_parameter("seed", Value::Integer(-1));
        assert!(matches!(
            build_audio_graph(&graph, noise, spec()),
            Err(AudioBridgeError::InvalidParameter { .. })
        ));

        let mut graph = Graph::new();
        let sine = add_node(&mut graph, "AudioSine", true);
        let biquad = add_node(&mut graph, "AudioBiquad", false);
        {
            let node = graph.node_mut(biquad).unwrap();
            node.set_parameter("filter", Value::Text("low_pass".into()));
            node.set_parameter("q", Value::Number(0.0));
        }
        connect(&mut graph, sine, biquad);
        assert!(matches!(
            build_audio_graph(&graph, biquad, spec()),
            Err(AudioBridgeError::InvalidParameter { .. })
        ));

        let mut graph = Graph::new();
        let sine = add_node(&mut graph, "AudioSine", true);
        let spatial = add_node(&mut graph, "AudioSpatial", false);
        graph
            .node_mut(spatial)
            .unwrap()
            .set_parameter("sourcePosition", Value::Vector3([f32::NAN, 0.0, 0.0]));
        connect(&mut graph, sine, spatial);
        assert!(matches!(
            build_audio_graph(&graph, spatial, spec()),
            Err(AudioBridgeError::InvalidParameter { .. })
        ));
    }

    #[test]
    fn benchmark_smoke_audio_bridge_build_and_render_is_deterministic() {
        fn run_once() -> (u64, usize) {
            let mut graph = Graph::new();
            let sine = add_node(&mut graph, "AudioSine", true);
            let gain = add_node(&mut graph, "AudioGain", false);
            let panner = add_node(&mut graph, "AudioPanner", false);
            {
                let node = graph.node_mut(sine).unwrap();
                node.set_parameter("frequency", Value::Number(220.0));
                node.set_parameter("amplitude", Value::Number(0.25));
            }
            graph
                .node_mut(gain)
                .unwrap()
                .set_parameter("gain", Value::Number(0.5));
            graph
                .node_mut(panner)
                .unwrap()
                .set_parameter("pan", Value::Number(0.25));
            connect(&mut graph, sine, gain);
            connect(&mut graph, gain, panner);

            let mut bridged = build_audio_graph(&graph, panner, spec()).unwrap();
            let asset = bridged.render_to_asset(0.01).unwrap();
            let mut checksum: u64 = 0xcbf2_9ce4_8422_2325;
            let mut non_zero = 0usize;
            for (index, sample) in asset.buffer().samples().iter().enumerate() {
                assert!(sample.is_finite());
                if *sample != 0.0 {
                    non_zero += 1;
                }
                let bits = u64::from(sample.to_bits());
                checksum ^= bits ^ (index as u64).wrapping_mul(131);
                checksum = checksum.wrapping_mul(0x0000_0100_0000_01b3);
            }
            (checksum, non_zero)
        }

        let first = run_once();
        let second = run_once();
        assert!(first.1 > 0);
        assert_eq!(first, second);
    }
}
