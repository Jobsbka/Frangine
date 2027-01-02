//! Safe foundations for the 3tone engine's Rust migration.
//!
//! The graph is deliberately independent of rendering and audio backends so it can
//! be tested without a window, device, or platform-specific dependencies.
#![warn(clippy::all, clippy::pedantic)]
#![warn(unsafe_code)]
#![allow(
    clippy::missing_errors_doc,
    clippy::must_use_candidate,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::module_name_repetitions,
    clippy::unnecessary_wraps,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::needless_pass_by_value
)]

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;

pub mod ai;
pub mod animation;
pub mod animation_controller;
pub mod arena_demo;
pub mod asset_lint;
pub mod asset_pipeline;
pub mod assets;
pub mod audio;
pub mod audio_asset;
pub mod audio_bridge;
pub mod audio_graph;
pub mod audio_nodes;
pub mod baking;
pub mod cga;
/// Deterministic CGA bubble/beer simulation and analytic CUDA beer renderer.
pub mod cga_beer;
pub mod cga_deform;
/// GPU-accelerated CGA sphere/plane rendering on NVIDIA CUDA (PTX kernel, CGA coefficient buffers).
pub mod cga_gpu;
/// Конформная CGA-витрина: генерация упаковки сфер инверсиями + CUDA-рендер и метрики.
pub mod cga_showcase;
/// Deterministic CPU CGA soft-body/tissue R&D prototype (PBD constraints, local/global CGA deformers).
pub mod cga_tissue;
/// Character movement, grounding, and camera-relative controller state for action games.
pub mod character_controller;
/// Transport-agnostic host-authoritative collaboration session engine.
pub mod collab;
/// Deterministic 3D collision primitives, shape queries, and swept TOI tests.
pub mod collision3d;
pub mod compress;
/// CUDA/PTX color grading and tone-mapping kernels with CPU parity reference.
pub mod cuda_grade;
/// CUDA/PTX particle integration compute kernels with CPU parity reference.
pub mod cuda_particles;
pub mod dcc_bake;
/// GA-DCC sculpt brushes (draw/inflate/grab/smooth/flatten/pinch).
pub mod dcc_sculpt;
pub mod dialogue;
pub mod dsl;
pub mod dsp;
pub mod environment_kit;
pub mod examples;
pub mod execution;
pub mod factory;
pub mod fbx;
pub mod fbx_rig;
pub mod font;
pub mod ga;
pub mod ga_acoustics;
pub mod ga_animation;
pub mod ga_backend;
pub mod ga_backend_aliases;
pub mod ga_clifford;
pub mod ga_dcc;
pub mod ga_field;
pub mod ga_ik;
pub mod ga_lighting;
pub mod ga_operators;
pub mod ga_precomputed;
pub mod ga_scene;
pub mod game;
pub mod gltf;
pub mod headless;
pub mod ik_chain;
pub mod image;
pub mod input;
pub mod iso_world;
pub mod json;
pub mod locale;
/// Deterministic typed location operations, validation, and collaboration document bridge.
pub mod location_ops;
pub mod lod;
pub mod material;
/// Procedural material graph evaluation, preview baking, and OGON persistence.
pub mod material_graph;
pub mod math;
/// Editable mesh topology and attribute operations with typed validation errors.
pub mod mesh_edit;
pub mod mesh_import;
/// Zero-dependency Standard MIDI File parser, tempo map, timeline, and sequencer core.
pub mod midi;
/// Morph target (blend shape) storage, validation, and deterministic vertex blending.
pub mod morph;
pub mod native;
pub mod native_asset;
pub mod native_scene;
pub mod navgrid;
pub mod net;
/// Deterministic network simulation helpers (interpolation, prediction, rollback data).
pub mod net_sim;
pub mod nodes;
pub mod ogon;
/// Graph/Value bridge to canonical OGON v1 documents and CLI inspection helpers.
pub mod ogon_graph;
pub mod pack;
pub mod particles;
pub mod physics;
pub mod platform;
#[cfg(target_os = "linux")]
pub mod platform_alsa;
/// Safe CUDA Driver API wrapper for dynamic `nvcuda.dll` loading and PTX module execution.
pub mod platform_cuda;
#[cfg(any(target_os = "windows", target_os = "linux"))]
pub mod platform_gl;
/// Safe HSA/AMDGPU runtime wrapper skeleton (probe + typed errors, no fake execution).
pub mod platform_hsa;
pub mod platform_net;
/// Safe 4-lane SIMD kernels (SSE2/AVX2/NEON) with scalar fallback for GA backend.
pub mod platform_simd;
pub mod platform_time;
#[cfg(target_os = "windows")]
pub mod platform_wasapi;
#[cfg(target_os = "windows")]
pub mod platform_win32;
#[cfg(target_os = "linux")]
pub mod platform_x11;
/// Plugin registry and lifecycle hooks for registering engine extensions.
pub mod plugin;
pub mod profile;
/// Ragdoll / articulated-chain builder on top of the deterministic physics world.
pub mod ragdoll;
pub mod render;
pub mod replay;
pub mod resource;
pub mod runtime;
/// Scenario document model (chapters/scenes/objectives/dialogues/variables) for writers.
pub mod scenario;
/// Deterministic story/scenario runtime core (progress, dialogue, OGON saves).
pub mod scenario_runtime;
pub mod script_runtime;
pub mod shader;
/// Shader DSL parsing and deterministic GLSL code generation.
pub mod shader_dsl;
pub mod skeleton;
pub mod skinning;
pub mod spatial;
pub mod third_person_camera;
pub mod types;
pub mod ui;
pub mod ui_core;
pub mod ui_dialogue;
pub mod ui_dock;
pub mod ui_dock_ui;
pub mod ui_ga;
pub mod ui_hud;
pub mod ui_hud_anim;
pub mod ui_immediate;
pub mod ui_node_editor;
pub mod ui_render;
pub mod ui_text;
/// Video/NLE project model, CPU frame compositor, and PNG export.
pub mod video;
pub use runtime::{ExecutionError, Executor, NodeKernel, Value};

/// Stable identifier assigned to a node for the lifetime of a graph.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct NodeId(u64);

impl NodeId {
    #[must_use]
    /// Return the raw numeric node identifier.
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// A directed connection between a source output and destination input.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Connection {
    /// Source node that produces the value.
    pub source: NodeId,
    /// Output port index on the source node.
    pub source_port: u32,
    /// Destination node that consumes the value.
    pub destination: NodeId,
    /// Input port index on the destination node.
    pub destination_port: u32,
}

/// Errors produced by graph construction, mutation, and serialization.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GraphError {
    /// Connection references a node that does not exist.
    UnknownNode(NodeId),
    /// Port index is out of range for the referenced node.
    InvalidPort {
        /// Node whose port index is invalid.
        node: NodeId,
        /// Out-of-range port index.
        port: u32,
    },
    /// Source and destination port types are incompatible.
    PortTypeMismatch {
        /// Declared type of the source output.
        source: String,
        /// Declared type of the destination input.
        destination: String,
    },
    /// Destination input already has a connection.
    InputAlreadyConnected {
        /// Node owning the already connected input.
        node: NodeId,
        /// Input port index that is already connected.
        port: u32,
    },
    /// Connection would introduce a directed cycle.
    Cycle,
    /// Node identifier space is exhausted.
    IdExhausted,
    /// A graph or node limit would be exceeded.
    LimitExceeded(String),
    /// Serialized schema version is not supported.
    UnsupportedSchema(u32),
    /// Serialized graph data is malformed or cannot be written.
    Serialization(String),
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownNode(id) => write!(f, "unknown node {}", id.get()),
            Self::InvalidPort { node, port } => {
                write!(f, "invalid port {port} on node {}", node.get())
            }
            Self::PortTypeMismatch {
                source,
                destination,
            } => write!(f, "cannot connect {source} to {destination}"),
            Self::InputAlreadyConnected { node, port } => write!(
                f,
                "input {port} on node {} is already connected",
                node.get()
            ),
            Self::Cycle => f.write_str("connection would create a cycle"),
            Self::IdExhausted => f.write_str("node identifier space exhausted"),
            Self::LimitExceeded(message) => write!(f, "graph limit exceeded: {message}"),
            Self::UnsupportedSchema(version) => {
                write!(f, "unsupported graph schema version {version}")
            }
            Self::Serialization(message) => write!(f, "graph serialization error: {message}"),
        }
    }
}

impl std::error::Error for GraphError {}

/// A compute node with declared port types. Payload and execution remain backend-owned.
#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    name: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    parameters: BTreeMap<String, Value>,
}

impl Node {
    #[must_use]
    /// Create a node with the given name, input types, and output types; parameters start empty.
    pub fn new(name: impl Into<String>, inputs: Vec<String>, outputs: Vec<String>) -> Self {
        Self {
            name: name.into(),
            inputs,
            outputs,
            parameters: BTreeMap::new(),
        }
    }

    #[must_use]
    /// Return the node display name.
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    /// Return the declared input port types in port order.
    pub fn input_types(&self) -> &[String] {
        &self.inputs
    }

    #[must_use]
    /// Return the declared output port types in port order.
    pub fn output_types(&self) -> &[String] {
        &self.outputs
    }

    #[must_use]
    /// Look up a parameter by name, or `None` if it is not set.
    pub fn parameter(&self, name: &str) -> Option<&Value> {
        self.parameters.get(name)
    }

    /// Set a parameter without limit checks and return the previous value, if any.
    pub fn set_parameter(&mut self, name: impl Into<String>, value: Value) -> Option<Value> {
        self.parameters.insert(name.into(), value)
    }

    /// Set a parameter with name/count limit checks.
    pub fn try_set_parameter(
        &mut self,
        name: impl Into<String>,
        value: Value,
    ) -> Result<Option<Value>, GraphError> {
        let name = name.into();
        ensure_graph_limit(
            name.chars().count(),
            MAX_PARAMETER_NAME_CHARS,
            "parameter name length",
        )?;
        if !self.parameters.contains_key(&name) {
            ensure_graph_limit(
                self.parameters.len().saturating_add(1),
                MAX_NODE_PARAMETERS,
                "node parameter count",
            )?;
        }
        Ok(self.parameters.insert(name, value))
    }
}

/// Maximum integer that can round-trip exactly through the engine JSON number (`f64`).
/// Graph node IDs and `next_id` are serialized as JSON numbers, so values above this
/// limit are rejected instead of being silently rounded.
const MAX_JSON_SAFE_INTEGER: u64 = (1_u64 << 53) - 1;

/// Maximum number of nodes in a graph.
pub const MAX_GRAPH_NODES: usize = 65_536;
/// Maximum number of connections in a graph.
pub const MAX_GRAPH_CONNECTIONS: usize = 262_144;
/// Maximum number of input or output ports on a single node.
pub const MAX_NODE_PORTS: usize = 256;
/// Maximum number of parameters on a single node.
pub const MAX_NODE_PARAMETERS: usize = 1_024;
/// Maximum node name length in Unicode scalar values.
pub const MAX_NODE_NAME_CHARS: usize = 256;
/// Maximum parameter name length in Unicode scalar values.
pub const MAX_PARAMETER_NAME_CHARS: usize = 256;

fn ensure_json_safe_id(value: u64, what: &str) -> Result<(), GraphError> {
    if value > MAX_JSON_SAFE_INTEGER {
        return Err(GraphError::Serialization(format!(
            "{what} {value} exceeds the exact JSON integer limit {MAX_JSON_SAFE_INTEGER} (2^53 - 1)"
        )));
    }
    Ok(())
}

fn ensure_graph_limit(value: usize, limit: usize, what: &str) -> Result<(), GraphError> {
    if value > limit {
        return Err(GraphError::LimitExceeded(format!(
            "{what} is {value} but limit is {limit}"
        )));
    }
    Ok(())
}

fn validate_node(node: &Node) -> Result<(), GraphError> {
    ensure_graph_limit(
        node.name().chars().count(),
        MAX_NODE_NAME_CHARS,
        "node name length",
    )?;
    ensure_graph_limit(node.inputs.len(), MAX_NODE_PORTS, "node input port count")?;
    ensure_graph_limit(node.outputs.len(), MAX_NODE_PORTS, "node output port count")?;
    ensure_graph_limit(
        node.parameters.len(),
        MAX_NODE_PARAMETERS,
        "node parameter count",
    )?;
    for key in node.parameters.keys() {
        ensure_graph_limit(
            key.chars().count(),
            MAX_PARAMETER_NAME_CHARS,
            "parameter name length",
        )?;
    }
    Ok(())
}

/// Directed acyclic node graph. Mutations preserve graph invariants atomically.
#[derive(Clone, Debug)]
pub struct Graph {
    nodes: BTreeMap<NodeId, Node>,
    connections: BTreeSet<Connection>,
    next_id: u64,
}

impl Default for Graph {
    fn default() -> Self {
        Self {
            nodes: BTreeMap::new(),
            connections: BTreeSet::new(),
            next_id: 1,
        }
    }
}

impl Graph {
    #[must_use]
    /// Create an empty graph with its identifier counter starting at one.
    pub fn new() -> Self {
        Self::default()
    }

    /// Serialize using a versioned, stable JSON schema with the engine's own writer.
    pub fn to_json(&self) -> Result<String, GraphError> {
        use json::Value as Json;
        ensure_json_safe_id(self.next_id, "next_id")?;
        let mut document = Json::object();
        document
            .insert("schema_version", Json::number(1.0).map_err(json_error)?)
            .map_err(json_error)?;
        document
            .insert(
                "next_id",
                Json::number(self.next_id as f64).map_err(json_error)?,
            )
            .map_err(json_error)?;
        let mut nodes = Vec::with_capacity(self.nodes.len());
        for (id, node) in &self.nodes {
            ensure_json_safe_id(id.get(), "node id")?;
            let mut record = Json::object();
            record
                .insert("id", Json::number(id.get() as f64).map_err(json_error)?)
                .map_err(json_error)?;
            record
                .insert("node", node_to_json(node)?)
                .map_err(json_error)?;
            nodes.push(record);
        }
        document
            .insert("nodes", Json::Array(nodes))
            .map_err(json_error)?;
        let connections = self
            .connections
            .iter()
            .map(|connection| {
                let mut value = Json::object();
                value
                    .insert(
                        "source",
                        Json::number(connection.source.get() as f64).map_err(json_error)?,
                    )
                    .map_err(json_error)?;
                value
                    .insert(
                        "source_port",
                        Json::number(f64::from(connection.source_port)).map_err(json_error)?,
                    )
                    .map_err(json_error)?;
                value
                    .insert(
                        "destination",
                        Json::number(connection.destination.get() as f64).map_err(json_error)?,
                    )
                    .map_err(json_error)?;
                value
                    .insert(
                        "destination_port",
                        Json::number(f64::from(connection.destination_port)).map_err(json_error)?,
                    )
                    .map_err(json_error)?;
                Ok(value)
            })
            .collect::<Result<Vec<_>, GraphError>>()?;
        document
            .insert("connections", Json::Array(connections))
            .map_err(json_error)?;
        json::to_string_pretty(&document).map_err(json_error)
    }

    /// Load a graph transactionally. Invalid schemas, duplicate IDs, dangling edges,
    /// type mismatches, and cycles are rejected without exposing a partial graph.
    pub fn from_json(text: &str) -> Result<Self, GraphError> {
        use json::Value as Json;
        let document = json::parse(text).map_err(json_error)?;
        let version = document
            .get("schema_version")
            .and_then(Json::as_u64)
            .ok_or_else(|| GraphError::Serialization("missing schema_version".into()))?;
        if version != 1 {
            return Err(GraphError::UnsupportedSchema(version as u32));
        }
        let next_id = document
            .get("next_id")
            .and_then(Json::as_u64)
            .ok_or_else(|| GraphError::Serialization("missing next_id".into()))?;
        ensure_json_safe_id(next_id, "next_id")?;
        let records = document
            .get("nodes")
            .and_then(Json::as_array)
            .ok_or_else(|| GraphError::Serialization("missing nodes".into()))?;
        let edges = document
            .get("connections")
            .and_then(Json::as_array)
            .ok_or_else(|| GraphError::Serialization("missing connections".into()))?;
        ensure_graph_limit(records.len(), MAX_GRAPH_NODES, "node count")?;
        ensure_graph_limit(edges.len(), MAX_GRAPH_CONNECTIONS, "connection count")?;
        let mut graph = Self::new();
        let mut maximum_id = 0;
        for record in records {
            let raw_id = record
                .get("id")
                .and_then(Json::as_u64)
                .ok_or_else(|| GraphError::Serialization("invalid node id".into()))?;
            ensure_json_safe_id(raw_id, "node id")?;
            let id = NodeId(raw_id);
            let node = node_from_json(
                record
                    .get("node")
                    .ok_or_else(|| GraphError::Serialization("missing node payload".into()))?,
            )?;
            validate_node(&node)?;
            if id.get() == 0 || graph.nodes.insert(id, node).is_some() {
                return Err(GraphError::Serialization(
                    "node IDs must be unique and nonzero".into(),
                ));
            }
            maximum_id = maximum_id.max(id.get());
        }
        if next_id == 0 || next_id <= maximum_id {
            return Err(GraphError::Serialization(
                "next_id must exceed every persisted node ID".into(),
            ));
        }
        graph.next_id = next_id;
        for edge in edges {
            graph.connect(connection_from_json(edge)?)?;
        }
        Ok(graph)
    }

    /// Add a validated node and return its freshly allocated identifier.
    pub fn add_node(&mut self, node: Node) -> Result<NodeId, GraphError> {
        if self.next_id >= MAX_JSON_SAFE_INTEGER {
            return Err(GraphError::IdExhausted);
        }
        ensure_graph_limit(
            self.nodes.len().saturating_add(1),
            MAX_GRAPH_NODES,
            "node count",
        )?;
        validate_node(&node)?;
        let id = NodeId(self.next_id);
        self.next_id = self.next_id.checked_add(1).ok_or(GraphError::IdExhausted)?;
        self.nodes.insert(id, node);
        Ok(id)
    }

    /// Remove a node and all incident connections, returning the removed node.
    pub fn remove_node(&mut self, id: NodeId) -> Result<Node, GraphError> {
        let node = self.nodes.remove(&id).ok_or(GraphError::UnknownNode(id))?;
        self.connections
            .retain(|c| c.source != id && c.destination != id);
        Ok(node)
    }

    #[must_use]
    /// Look up a node by identifier.
    pub fn node(&self, id: NodeId) -> Option<&Node> {
        self.nodes.get(&id)
    }

    /// Look up a node mutably by identifier.
    pub fn node_mut(&mut self, id: NodeId) -> Option<&mut Node> {
        self.nodes.get_mut(&id)
    }

    /// Iterate over nodes in ascending identifier order.
    pub fn nodes(&self) -> impl Iterator<Item = (NodeId, &Node)> {
        self.nodes.iter().map(|(id, node)| (*id, node))
    }

    /// Iterate over connections in deterministic set order.
    pub fn connections(&self) -> impl Iterator<Item = &Connection> {
        self.connections.iter()
    }

    /// Connect mismatched port types through a registered converter node. The mutation
    /// is rolled back (including the intermediate node) if either edge is invalid.
    pub fn connect_converting(
        &mut self,
        connection: Connection,
        converters: &types::TypeRegistry,
    ) -> Result<(), GraphError> {
        let source = self
            .nodes
            .get(&connection.source)
            .ok_or(GraphError::UnknownNode(connection.source))?;
        let destination = self
            .nodes
            .get(&connection.destination)
            .ok_or(GraphError::UnknownNode(connection.destination))?;
        let source_type = source
            .outputs
            .get(connection.source_port as usize)
            .ok_or(GraphError::InvalidPort {
                node: connection.source,
                port: connection.source_port,
            })?
            .clone();
        let destination_type = destination
            .inputs
            .get(connection.destination_port as usize)
            .ok_or(GraphError::InvalidPort {
                node: connection.destination,
                port: connection.destination_port,
            })?
            .clone();
        if source_type == destination_type {
            return self.connect(connection);
        }
        if !converters.can_convert(&source_type, &destination_type) {
            return Err(GraphError::PortTypeMismatch {
                source: source_type,
                destination: destination_type,
            });
        }
        let mut converter = Node::new(
            "Convert",
            vec![source_type.clone()],
            vec![destination_type.clone()],
        );
        converter.set_parameter("target", Value::Text(destination_type));
        let converter_id = self.add_node(converter)?;
        let first = Connection {
            source: connection.source,
            source_port: connection.source_port,
            destination: converter_id,
            destination_port: 0,
        };
        let second = Connection {
            source: converter_id,
            source_port: 0,
            destination: connection.destination,
            destination_port: connection.destination_port,
        };
        if let Err(error) = self.connect(first).and_then(|()| self.connect(second)) {
            let _ = self.remove_node(converter_id);
            return Err(error);
        }
        Ok(())
    }

    /// Connect two ports after validating types, uniqueness, limits, and acyclicity.
    pub fn connect(&mut self, connection: Connection) -> Result<(), GraphError> {
        let source = self
            .nodes
            .get(&connection.source)
            .ok_or(GraphError::UnknownNode(connection.source))?;
        let destination = self
            .nodes
            .get(&connection.destination)
            .ok_or(GraphError::UnknownNode(connection.destination))?;
        let source_type =
            source
                .outputs
                .get(connection.source_port as usize)
                .ok_or(GraphError::InvalidPort {
                    node: connection.source,
                    port: connection.source_port,
                })?;
        let destination_type = destination
            .inputs
            .get(connection.destination_port as usize)
            .ok_or(GraphError::InvalidPort {
                node: connection.destination,
                port: connection.destination_port,
            })?;
        if source_type != destination_type {
            return Err(GraphError::PortTypeMismatch {
                source: source_type.clone(),
                destination: destination_type.clone(),
            });
        }
        if self.connections.contains(&connection) {
            return Ok(());
        }
        if self.connections.iter().any(|c| {
            c.destination == connection.destination
                && c.destination_port == connection.destination_port
        }) {
            return Err(GraphError::InputAlreadyConnected {
                node: connection.destination,
                port: connection.destination_port,
            });
        }
        ensure_graph_limit(
            self.connections.len().saturating_add(1),
            MAX_GRAPH_CONNECTIONS,
            "connection count",
        )?;

        // Check cycle before commit so a failed mutation never leaves partial state.
        if connection.source == connection.destination
            || self.reachable(connection.destination, connection.source)
        {
            return Err(GraphError::Cycle);
        }
        self.connections.insert(connection);
        Ok(())
    }

    /// Remove a connection, returning whether it was present.
    pub fn disconnect(&mut self, connection: Connection) -> bool {
        self.connections.remove(&connection)
    }

    /// Return a deterministic topological order, or `Cycle` if invariants were violated.
    pub fn topological_order(&self) -> Result<Vec<NodeId>, GraphError> {
        let mut indegree: BTreeMap<NodeId, usize> = self.nodes.keys().map(|id| (*id, 0)).collect();
        let mut outgoing: BTreeMap<NodeId, Vec<NodeId>> = BTreeMap::new();
        for edge in &self.connections {
            *indegree
                .get_mut(&edge.destination)
                .ok_or(GraphError::UnknownNode(edge.destination))? += 1;
            outgoing
                .entry(edge.source)
                .or_default()
                .push(edge.destination);
        }
        let mut ready: VecDeque<NodeId> = indegree
            .iter()
            .filter_map(|(id, degree)| (*degree == 0).then_some(*id))
            .collect();
        let mut result = Vec::with_capacity(self.nodes.len());
        while let Some(id) = ready.pop_front() {
            result.push(id);
            if let Some(neighbors) = outgoing.get(&id) {
                for neighbor in neighbors {
                    let degree = indegree
                        .get_mut(neighbor)
                        .ok_or(GraphError::UnknownNode(*neighbor))?;
                    *degree -= 1;
                    if *degree == 0 {
                        ready.push_back(*neighbor);
                    }
                }
            }
        }
        if result.len() == self.nodes.len() {
            Ok(result)
        } else {
            Err(GraphError::Cycle)
        }
    }

    /// Return the direct source nodes feeding the given node in deterministic order.
    pub fn dependencies(&self, id: NodeId) -> Result<Vec<NodeId>, GraphError> {
        if !self.nodes.contains_key(&id) {
            return Err(GraphError::UnknownNode(id));
        }
        Ok(self
            .connections
            .iter()
            .filter(|edge| edge.destination == id)
            .map(|edge| edge.source)
            .collect())
    }

    /// Return roots and their transitive dependencies for targeted execution.
    pub fn upstream(&self, roots: &[NodeId]) -> Result<BTreeSet<NodeId>, GraphError> {
        let mut visited = BTreeSet::new();
        let mut queue = VecDeque::new();
        for &root in roots {
            if !self.nodes.contains_key(&root) {
                return Err(GraphError::UnknownNode(root));
            }
            if visited.insert(root) {
                queue.push_back(root);
            }
        }
        while let Some(id) = queue.pop_front() {
            for edge in self
                .connections
                .iter()
                .filter(|edge| edge.destination == id)
            {
                if visited.insert(edge.source) {
                    queue.push_back(edge.source);
                }
            }
        }
        Ok(visited)
    }

    /// Return all downstream nodes, including the root, in breadth-first order.
    #[must_use]
    pub fn downstream(&self, root: NodeId) -> Vec<NodeId> {
        if !self.nodes.contains_key(&root) {
            return Vec::new();
        }
        let mut visited = BTreeSet::from([root]);
        let mut queue = VecDeque::from([root]);
        let mut result = Vec::new();
        while let Some(id) = queue.pop_front() {
            result.push(id);
            for edge in self.connections.iter().filter(|edge| edge.source == id) {
                if visited.insert(edge.destination) {
                    queue.push_back(edge.destination);
                }
            }
        }
        result
    }

    fn reachable(&self, from: NodeId, target: NodeId) -> bool {
        let mut visited = BTreeSet::new();
        let mut queue = VecDeque::from([from]);
        while let Some(id) = queue.pop_front() {
            if id == target {
                return true;
            }
            if !visited.insert(id) {
                continue;
            }
            queue.extend(
                self.connections
                    .iter()
                    .filter(|edge| edge.source == id)
                    .map(|edge| edge.destination),
            );
        }
        false
    }
}

fn json_error(error: json::JsonError) -> GraphError {
    GraphError::Serialization(error.to_string())
}

fn node_to_json(node: &Node) -> Result<json::Value, GraphError> {
    use json::Value as Json;
    let mut value = Json::object();
    value
        .insert("name", Json::string(&node.name))
        .map_err(json_error)?;
    value
        .insert(
            "inputs",
            Json::Array(node.inputs.iter().cloned().map(Json::string).collect()),
        )
        .map_err(json_error)?;
    value
        .insert(
            "outputs",
            Json::Array(node.outputs.iter().cloned().map(Json::string).collect()),
        )
        .map_err(json_error)?;
    let mut parameters = Vec::with_capacity(node.parameters.len());
    for (key, parameter) in &node.parameters {
        parameters.push((key.clone(), parameter.to_json_value().map_err(json_error)?));
    }
    value
        .insert("parameters", Json::Object(parameters))
        .map_err(json_error)?;
    Ok(value)
}

fn node_from_json(value: &json::Value) -> Result<Node, GraphError> {
    use json::Value as Json;
    let name = value
        .get("name")
        .and_then(Json::as_str)
        .ok_or_else(|| GraphError::Serialization("missing node name".into()))?;
    let string_list = |field: &str| -> Result<Vec<String>, GraphError> {
        let array = value
            .get(field)
            .and_then(Json::as_array)
            .ok_or_else(|| GraphError::Serialization(format!("missing node {field}")))?;
        array
            .iter()
            .map(|item| {
                item.as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| GraphError::Serialization(format!("invalid node {field}")))
            })
            .collect()
    };
    let mut node = Node::new(name, string_list("inputs")?, string_list("outputs")?);
    if let Some(entries) = value.get("parameters").and_then(Json::as_object) {
        for (key, parameter) in entries {
            node.set_parameter(key, Value::from_json_value(parameter).map_err(json_error)?);
        }
    }
    Ok(node)
}

fn connection_from_json(value: &json::Value) -> Result<Connection, GraphError> {
    use json::Value as Json;
    let field = |name: &str| -> Result<u64, GraphError> {
        value
            .get(name)
            .and_then(Json::as_u64)
            .ok_or_else(|| GraphError::Serialization(format!("invalid connection {name}")))
    };
    Ok(Connection {
        source: NodeId(field("source")?),
        source_port: u32::try_from(field("source_port")?)
            .map_err(|_| GraphError::Serialization("connection source_port out of range".into()))?,
        destination: NodeId(field("destination")?),
        destination_port: u32::try_from(field("destination_port")?).map_err(|_| {
            GraphError::Serialization("connection destination_port out of range".into())
        })?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn number_node(name: &str) -> Node {
        Node::new(name, vec!["number".into()], vec!["number".into()])
    }
    fn edge(source: NodeId, destination: NodeId) -> Connection {
        Connection {
            source,
            source_port: 0,
            destination,
            destination_port: 0,
        }
    }

    #[test]
    fn connects_and_sorts_deterministically() {
        let mut graph = Graph::new();
        let a = graph.add_node(number_node("a")).unwrap();
        let b = graph.add_node(number_node("b")).unwrap();
        let c = graph.add_node(number_node("c")).unwrap();
        graph.connect(edge(a, c)).unwrap();
        graph.connect(edge(a, b)).unwrap();
        assert_eq!(graph.topological_order().unwrap(), vec![a, b, c]);
    }

    #[test]
    fn rejects_cycles_without_mutating_graph() {
        let mut graph = Graph::new();
        let a = graph.add_node(number_node("a")).unwrap();
        let b = graph.add_node(number_node("b")).unwrap();
        graph.connect(edge(a, b)).unwrap();
        assert_eq!(graph.connect(edge(b, a)), Err(GraphError::Cycle));
        assert_eq!(graph.connections().count(), 1);
    }

    #[test]
    fn validates_types_ports_and_single_input() {
        let mut graph = Graph::new();
        let source = graph
            .add_node(Node::new("source", vec![], vec!["text".into()]))
            .unwrap();
        let sink = graph
            .add_node(Node::new("sink", vec!["number".into()], vec![]))
            .unwrap();
        assert!(matches!(
            graph.connect(edge(source, sink)),
            Err(GraphError::PortTypeMismatch { .. })
        ));
        let missing = Connection {
            source,
            source_port: 2,
            destination: sink,
            destination_port: 0,
        };
        assert!(matches!(
            graph.connect(missing),
            Err(GraphError::InvalidPort { .. })
        ));
    }

    #[test]
    fn versioned_json_round_trip_preserves_graph() {
        let mut graph = Graph::new();
        let source = graph
            .add_node(Node::new("source", vec![], vec!["number".into()]))
            .unwrap();
        let sink = graph
            .add_node(Node::new("sink", vec!["number".into()], vec![]))
            .unwrap();
        graph
            .node_mut(source)
            .unwrap()
            .set_parameter("value", Value::Number(3.5));
        graph
            .connect(Connection {
                source,
                source_port: 0,
                destination: sink,
                destination_port: 0,
            })
            .unwrap();
        let restored = Graph::from_json(&graph.to_json().unwrap()).unwrap();
        assert_eq!(
            restored
                .nodes()
                .map(|(id, node)| (id, node.name().to_owned()))
                .collect::<Vec<_>>(),
            graph
                .nodes()
                .map(|(id, node)| (id, node.name().to_owned()))
                .collect::<Vec<_>>()
        );
        assert_eq!(restored.connections().count(), 1);
        assert_eq!(
            restored.node(source).unwrap().parameter("value"),
            Some(&Value::Number(3.5))
        );
    }

    #[test]
    fn rejects_unknown_schema_version() {
        let json = r#"{"schema_version":99,"next_id":1,"nodes":[],"connections":[]}"#;
        assert_eq!(
            Graph::from_json(json).unwrap_err(),
            GraphError::UnsupportedSchema(99)
        );
    }

    #[test]
    fn removes_incident_edges_and_traverses_dependents() {
        let mut graph = Graph::new();
        let a = graph.add_node(number_node("a")).unwrap();
        let b = graph.add_node(number_node("b")).unwrap();
        let c = graph.add_node(number_node("c")).unwrap();
        graph.connect(edge(a, b)).unwrap();
        graph.connect(edge(b, c)).unwrap();
        assert_eq!(graph.downstream(a), vec![a, b, c]);
        graph.remove_node(b).unwrap();
        assert!(graph.connections().next().is_none());
    }

    #[test]
    fn json_safe_id_boundary_is_enforced() {
        let max = super::MAX_JSON_SAFE_INTEGER;
        let ok = format!(r#"{{"schema_version":1,"next_id":{max},"nodes":[],"connections":[]}}"#);
        let graph = Graph::from_json(&ok).unwrap();
        let json = graph.to_json().unwrap();
        assert!(json.contains(&format!("\"next_id\": {max}")));
        Graph::from_json(&json).unwrap();

        let too_large = format!(
            r#"{{"schema_version":1,"next_id":{},"nodes":[],"connections":[]}}"#,
            max + 1
        );
        let err = Graph::from_json(&too_large).unwrap_err();
        assert!(matches!(err, GraphError::Serialization(message) if message.contains("next_id")));

        let bad_node_id = format!(
            r#"{{"schema_version":1,"next_id":{max},"nodes":[{{"id":{},"node":{{"name":"n","inputs":[],"outputs":[],"parameters":{{}}}}}}],"connections":[]}}"#,
            max + 1
        );
        let err = Graph::from_json(&bad_node_id).unwrap_err();
        assert!(matches!(err, GraphError::Serialization(message) if message.contains("node id")));

        let mut graph = Graph::new();
        graph.next_id = max;
        let err = graph.add_node(Node::new("n", vec![], vec![])).unwrap_err();
        assert_eq!(err, GraphError::IdExhausted);
    }

    #[test]
    fn graph_limits_are_enforced() {
        let mut graph = Graph::new();
        let too_many_ports = Node::new("wide", vec!["n".into(); super::MAX_NODE_PORTS + 1], vec![]);
        let err = graph.add_node(too_many_ports).unwrap_err();
        assert!(
            matches!(err, GraphError::LimitExceeded(message) if message.contains("input port"))
        );

        let mut node = Node::new("n", vec![], vec![]);
        let err = node
            .try_set_parameter(
                "x".repeat(super::MAX_PARAMETER_NAME_CHARS + 1),
                Value::Bool(true),
            )
            .unwrap_err();
        assert!(
            matches!(err, GraphError::LimitExceeded(message) if message.contains("parameter name length"))
        );

        let mut limited = Graph::new();
        for index in 0..super::MAX_NODE_PORTS {
            let name = format!("n{index}");
            limited.add_node(Node::new(name, vec![], vec![])).unwrap();
        }
        let mut full = Node::new("full", vec![], vec![]);
        for index in 0..super::MAX_NODE_PARAMETERS {
            full.try_set_parameter(format!("p{index}"), Value::Integer(index as i64))
                .unwrap();
        }
        let err = full
            .try_set_parameter("overflow", Value::Bool(true))
            .unwrap_err();
        assert!(
            matches!(err, GraphError::LimitExceeded(message) if message.contains("parameter count"))
        );

        let mut conn_graph = Graph::new();
        let source = conn_graph
            .add_node(Node::new(
                "src",
                vec![],
                vec!["n".into(); super::MAX_NODE_PORTS],
            ))
            .unwrap();
        let sink = conn_graph
            .add_node(Node::new(
                "sink",
                vec!["n".into(); super::MAX_NODE_PORTS],
                vec![],
            ))
            .unwrap();
        for port in 0..super::MAX_NODE_PORTS {
            conn_graph
                .connect(Connection {
                    source,
                    source_port: port as u32,
                    destination: sink,
                    destination_port: port as u32,
                })
                .unwrap();
        }
        // Boundary: MAX_NODE_PORTS connections on a node are accepted.
        assert_eq!(conn_graph.connections().count(), super::MAX_NODE_PORTS);
    }
}
