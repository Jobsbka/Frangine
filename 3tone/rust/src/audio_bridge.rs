//! Bridge from the deterministic core [`Graph`] to a real-time [`AudioGraph`].
//!
//! Core graph nodes named `AudioSine`, `AudioWhiteNoise`, `AudioGain`,
//! `AudioPanner`, `AudioBiquad`, `AudioSpatial`, and `AudioClip` use the `"audio"`
//! port type. A linear chain (one source followed by effects, ending at the selected
//! root) is translated into prepared [`AudioProcessor`](crate::audio_nodes::AudioProcessor)
//! stages without allocating during audio callbacks.

use std::fmt;

use crate::audio::AudioSpec;
use crate::audio_graph::{AudioGraph, AudioGraphError};
use crate::audio_nodes::{
    AudioClipSource, AudioNodeError, BiquadProcessor, Gain, Panner, SineOscillator, WhiteNoise,
};
use crate::dsp::BiquadType;
use crate::spatial::{SpatialError, SpatialProcessor, Spatializer};
use crate::{Graph, GraphError, Node, NodeId, Value};

const AUDIO_PORT: &str = "audio";

#[derive(Debug)]
pub enum AudioBridgeError {
    Graph(GraphError),
    Audio(AudioGraphError),
    UnsupportedNode(String),
    InvalidPorts(NodeId),
    NonLinearGraph(NodeId),
    InvalidParameter { node: NodeId, message: String },
}
impl fmt::Display for AudioBridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Graph(error) => write!(f, "audio bridge graph error: {error}"),
            Self::Audio(error) => write!(f, "audio bridge build error: {error}"),
            Self::UnsupportedNode(name) => write!(f, "audio bridge does not support node {name}"),
            Self::InvalidPorts(node) => {
                write!(f, "audio node {} has invalid port declaration", node.get())
            }
            Self::NonLinearGraph(node) => {
                write!(f, "audio node {} is not part of a linear chain", node.get())
            }
            Self::InvalidParameter { node, message } => {
                write!(f, "audio node {} parameter error: {message}", node.get())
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
    let source = match node.name() {
        "AudioSine" | "AudioWhiteNoise" | "AudioClip" => true,
        "AudioGain" | "AudioPanner" | "AudioBiquad" | "AudioSpatial" => false,
        other => {
            return Err(AudioBridgeError::UnsupportedNode(other.to_owned()));
        }
    };
    let inputs = node.input_types();
    let outputs = node.output_types();
    let valid = if source {
        inputs.is_empty() && outputs.len() == 1 && outputs[0] == AUDIO_PORT
    } else {
        inputs.len() == 1
            && inputs[0] == AUDIO_PORT
            && outputs.len() == 1
            && outputs[0] == AUDIO_PORT
    };
    if !valid {
        return Err(AudioBridgeError::InvalidPorts(id));
    }
    Ok(if source { Kind::Source } else { Kind::Effect })
}

enum Kind {
    Source,
    Effect,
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
        push_stage(&mut output, id, node)?;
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
        let node = graph
            .node(current)
            .ok_or(GraphError::UnknownNode(current))?;
        match node_kind(node, current)? {
            Kind::Source => {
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

fn push_stage(graph: &mut AudioGraph, id: NodeId, node: &Node) -> Result<(), AudioBridgeError> {
    match node.name() {
        "AudioSine" => {
            let frequency = number(node, id, "frequency", 440.0)?;
            let amplitude = number(node, id, "amplitude", 0.5)?;
            graph.push(SineOscillator::new(frequency, amplitude)?);
        }
        "AudioWhiteNoise" => {
            let amplitude = number(node, id, "amplitude", 0.5)?;
            let seed = integer(node, id, "seed", 1)?;
            graph.push(WhiteNoise::new(
                amplitude,
                u64::try_from(seed).map_err(|_| invalid(id, "seed must be non-negative"))?,
            )?);
        }
        "AudioClip" => {
            let path = text(node, id, "path")?;
            if path.is_empty() {
                return Err(invalid(id, "path must not be empty"));
            }
            let mut clip = AudioClipSource::from_wav(path)?;
            clip.set_loop(boolean(node, id, "looping", false)?);
            graph.push(clip);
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

fn listener_orientation(
    node: &Node,
    id: NodeId,
) -> Result<Option<([f32; 3], [f32; 3])>, AudioBridgeError> {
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
        graph
            .connect(Connection {
                source,
                source_port: 0,
                destination,
                destination_port: 0,
            })
            .unwrap();
    }

    fn temp_path(extension: &str) -> PathBuf {
        let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "threetone-audio-bridge-{}-{id}.{extension}",
            std::process::id()
        ))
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
            Err(AudioBridgeError::UnsupportedNode(_)) | Err(AudioBridgeError::InvalidPorts(_))
        ));

        let mut graph = Graph::new();
        let bad_ports = graph
            .add_node(Node::new("AudioGain", vec![], vec![AUDIO_PORT.into()]))
            .unwrap();
        assert!(matches!(
            build_audio_graph(&graph, bad_ports, spec()),
            Err(AudioBridgeError::InvalidPorts(_))
        ));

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
        assert!(matches!(
            build_audio_graph(&graph, mixer, spec()),
            Err(AudioBridgeError::InvalidPorts(_)) | Err(AudioBridgeError::NonLinearGraph(_))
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
}
