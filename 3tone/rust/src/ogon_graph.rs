//! Bridge between the engine [`Graph`] runtime model and the canonical OGON v1
//! format implemented by [`crate::ogon`].
//!
//! # Canonical graph document
//!
//! A graph is stored as a canonical OGON v1 document with fixed metadata,
//! deterministic sorted nodes and edges:
//!
//! ```text
//! #!ogon version 1.0
//! #!format "3tone.graph"
//! #!next_id "3"
//! #!schema "3tone.graph.v1"
//! @Node 1 (inputs=[], kind="ConstantFloat", outputs=["number"], params=[{name="value", value={type="number", value=3.5}}])
//! @Node 2 (inputs=["number"], kind="Sink", outputs=[], params=[])
//! # 1 connection> 2
//! ```
//!
//! * Nodes are emitted in ascending numeric identifier order; their id is the
//!   decimal graph [`NodeId`]. Node kind is the [`Node::name`] attribute,
//!   declared port types are string arrays, and parameters are a sorted list of
//!   `{name=..., value=...}` records (a list rather than an object so even an
//!   empty parameter name, which the graph model permits, round-trips).
//! * Runtime `Value` parameters use an explicit tagged OGON object
//!   `{type=..., value=...}`. Integer and float values stay distinct, byte
//!   buffers use canonical OGON Base64, and GA values use the schema-2
//!   descriptor/context representation exposed by `crate::ga_field::GaValue`.
//! * Graph connections become directed `connection` hyperedges with `out` and
//!   `in` endpoint roles and explicit port numbers. Connections are emitted in
//!   [`Connection`] order and duplicate edges are rejected on import.
//! * The next identifier counter is preserved in `#!next_id` so importing a
//!   graph and allocating another node yields the same identifier as the
//!   original graph, including after node removal or sparse JSON import.
//!
//! # Contracts and invariants
//!
//! * Only [`crate::ogon`] parses or writes OGON text; this module never embeds
//!   JSON text inside an `.ogon` document.
//! * Conversion is transactional: errors return a typed `OgonGraphError` and
//!   no partial `Graph` is exposed.
//! * Import validates the format/schema metadata, node identifiers, node and
//!   edge limits, parameter names and types, finite numeric payloads, duplicate
//!   nodes/parameters/edges, unknown endpoints, ports, port types, input
//!   uniqueness, and acyclicity (through the graph's own mutation API).
//! * Shared handles (`Texture`, `Mesh`, `GaField`) are intentionally rejected
//!   as inline parameters with a typed error, matching the graph JSON contract.
//! * All emitted text and inspection summaries are deterministic.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;
use std::fmt::Write as _;
use std::path::Path;

use crate::ga::{Motor, Pga3d};
use crate::ga_field::GaValue;
use crate::json;
use crate::ogon::{
    OgonDocument, OgonEdge, OgonEndpoint, OgonError, OgonGraph, OgonLimits, OgonMetadata, OgonNode,
    OgonParseOptions, OgonRole, OgonValue, OGON_VERSION,
};
use crate::runtime::Value;
use crate::{
    Connection, Graph, GraphError, Node, NodeId, MAX_GRAPH_CONNECTIONS, MAX_GRAPH_NODES,
    MAX_NODE_NAME_CHARS, MAX_NODE_PARAMETERS, MAX_NODE_PORTS, MAX_PARAMETER_NAME_CHARS,
};

/// Value of the canonical graph document `format` metadata entry.
pub const GRAPH_FORMAT: &str = "3tone.graph";
/// Value of the canonical graph document `schema` metadata entry.
pub const GRAPH_SCHEMA: &str = "3tone.graph.v1";
/// OGON node type used for graph nodes.
pub const GRAPH_NODE_TYPE: &str = "Node";
/// OGON directed hyperedge type used for graph connections.
pub const GRAPH_EDGE_TYPE: &str = "connection";

/// Largest identifier that is exact in the engine graph's JSON representation.
/// Kept in sync with `MAX_JSON_SAFE_INTEGER` in the crate root.
const MAX_GRAPH_SAFE_ID: u64 = (1_u64 << 53) - 1;

const META_FORMAT: &str = "format";
const META_SCHEMA: &str = "schema";
const META_NEXT_ID: &str = "next_id";

const ATTR_KIND: &str = "kind";
const ATTR_INPUTS: &str = "inputs";
const ATTR_OUTPUTS: &str = "outputs";
const ATTR_PARAMS: &str = "params";

const VALUE_KEY_TYPE: &str = "type";
const VALUE_KEY_PAYLOAD: &str = "value";
const PARAM_KEY_NAME: &str = "name";

const VALUE_BOOL: &str = "bool";
const VALUE_INTEGER: &str = "integer";
const VALUE_NUMBER: &str = "number";
const VALUE_VEC2: &str = "vec2";
const VALUE_VEC3: &str = "vec3";
const VALUE_QUATERNION: &str = "quaternion";
const VALUE_MATRIX4: &str = "matrix4";
const VALUE_TEXT: &str = "text";
const VALUE_BYTES: &str = "bytes";
const VALUE_PGA3D: &str = "pga3d";
const VALUE_MOTOR: &str = "motor";
const VALUE_GA_VALUE: &str = "ga_value";

/// Typed errors produced by graph <-> OGON conversion and validation.
///
/// Every variant formats with a Russian [`fmt::Display`] message. Errors
/// originating in OGON parsing/serialization or graph mutation preserve the
/// underlying error as [`Error::source`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OgonGraphError {
    /// Underlying OGON syntax, limit, or serialization error.
    Ogon(OgonError),
    /// Underlying graph mutation/validation error.
    Graph(GraphError),
    /// Required metadata or a metadata value is invalid.
    Metadata {
        /// Metadata key.
        key: String,
        /// Russian description.
        message: String,
    },
    /// Document format metadata is not the graph format.
    UnsupportedFormat {
        /// Format value found in the document.
        found: String,
    },
    /// Document schema metadata is not the supported graph schema.
    UnsupportedSchema {
        /// Schema value found in the document.
        found: String,
    },
    /// OGON node type is not supported by the graph bridge.
    UnsupportedNodeType {
        /// Source node identifier.
        node_id: String,
        /// Unknown OGON node type name.
        type_name: String,
    },
    /// Node payload or attribute is malformed.
    InvalidNode {
        /// Source node identifier.
        node: String,
        /// Russian description.
        message: String,
    },
    /// Connection references a node absent from the graph.
    UnknownNode {
        /// Missing numeric node id.
        node: u64,
    },
    /// Parameter value is malformed or has the wrong type.
    InvalidValue {
        /// Source node identifier.
        node: String,
        /// Parameter name.
        parameter: String,
        /// Russian description.
        message: String,
    },
    /// Parameter value contains NaN or infinity.
    NonFinite {
        /// Source node identifier.
        node: String,
        /// Parameter name.
        parameter: String,
        /// Russian description.
        message: String,
    },
    /// Parameter value cannot be represented inline in OGON.
    UnsupportedValue {
        /// Source node identifier.
        node: String,
        /// Parameter name.
        parameter: String,
        /// Runtime value type name.
        kind: String,
    },
    /// Hyperedge is not a valid graph connection.
    InvalidEdge {
        /// Russian description.
        message: String,
    },
    /// The same connection appears more than once.
    DuplicateConnection {
        /// Source node id.
        source: u64,
        /// Source output port.
        source_port: u32,
        /// Destination node id.
        destination: u64,
        /// Destination input port.
        destination_port: u32,
    },
    /// Document contains content that is not part of the graph format.
    InvalidDocument {
        /// Russian description.
        message: String,
    },
    /// Internal bridge invariant failure or JSON export introspection error.
    Internal {
        /// Russian description.
        message: String,
    },
}

impl fmt::Display for OgonGraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ogon(error) => write!(f, "ошибка OGON: {error}"),
            Self::Graph(error) => write_graph_error(f, error),
            Self::Metadata { key, message } => {
                write!(f, "ошибка метаданных OGON-графа «{key}»: {message}")
            }
            Self::UnsupportedFormat { found } => write!(
                f,
                "неподдерживаемый формат OGON-графа «{found}» (ожидался «{GRAPH_FORMAT}»)"
            ),
            Self::UnsupportedSchema { found } => write!(
                f,
                "неподдерживаемая схема OGON-графа «{found}» (ожидалась «{GRAPH_SCHEMA}»)"
            ),
            Self::UnsupportedNodeType {
                node_id,
                type_name,
            } => write!(
                f,
                "узел «{node_id}» имеет неподдерживаемый тип «{type_name}» (ожидался «{GRAPH_NODE_TYPE}»)"
            ),
            Self::InvalidNode { node, message } => {
                write!(f, "некорректный узел «{node}»: {message}")
            }
            Self::UnknownNode { node } => {
                write!(f, "связь ссылается на несуществующий узел {node}")
            }
            Self::InvalidValue {
                node,
                parameter,
                message,
            } => write!(
                f,
                "некорректное значение параметра «{parameter}» узла «{node}»: {message}"
            ),
            Self::NonFinite {
                node,
                parameter,
                message,
            } => write!(
                f,
                "недопустимое нечисловое значение (NaN/бесконечность) параметра «{parameter}» узла «{node}»: {message}"
            ),
            Self::UnsupportedValue {
                node,
                parameter,
                kind,
            } => write!(
                f,
                "значение типа «{kind}» параметра «{parameter}» узла «{node}» нельзя сохранить в OGON"
            ),
            Self::InvalidEdge { message } => {
                write!(f, "некорректное гиперребро OGON-графа: {message}")
            }
            Self::DuplicateConnection {
                source,
                source_port,
                destination,
                destination_port,
            } => write!(
                f,
                "связь {source}:{source_port} → {destination}:{destination_port} повторяется"
            ),
            Self::InvalidDocument { message } => {
                write!(f, "некорректный документ OGON-графа: {message}")
            }
            Self::Internal { message } => write!(f, "внутренняя ошибка OGON-графа: {message}"),
        }
    }
}

fn write_graph_error(f: &mut fmt::Formatter<'_>, error: &GraphError) -> fmt::Result {
    match error {
        GraphError::UnknownNode(id) => write!(f, "неизвестный узел графа {}", id.get()),
        GraphError::InvalidPort { node, port } => {
            write!(f, "некорректный порт {port} узла {}", node.get())
        }
        GraphError::PortTypeMismatch {
            source,
            destination,
        } => write!(f, "несовместимые типы портов: «{source}» и «{destination}»"),
        GraphError::InputAlreadyConnected { node, port } => {
            write!(f, "вход {port} узла {} уже подключён", node.get())
        }
        GraphError::Cycle => f.write_str("связь создаёт цикл графа"),
        GraphError::IdExhausted => f.write_str("пространство идентификаторов узлов исчерпано"),
        GraphError::LimitExceeded(message) => {
            write!(f, "превышен лимит графа: {message}")
        }
        GraphError::UnsupportedSchema(version) => {
            write!(f, "неподдерживаемая версия схемы графа {version}")
        }
        GraphError::Serialization(message) => {
            write!(f, "ошибка сериализации графа: {message}")
        }
    }
}

impl Error for OgonGraphError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Ogon(error) => Some(error),
            Self::Graph(error) => Some(error),
            _ => None,
        }
    }
}

impl From<OgonError> for OgonGraphError {
    fn from(error: OgonError) -> Self {
        Self::Ogon(error)
    }
}

impl From<GraphError> for OgonGraphError {
    fn from(error: GraphError) -> Self {
        Self::Graph(error)
    }
}

/// Summary of an arbitrary OGON document used by `inspect-ogon`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OgonInspection {
    /// OGON version metadata, if declared.
    pub version: Option<String>,
    /// Document author metadata, if declared.
    pub author: Option<String>,
    /// Document description metadata, if declared.
    pub description: Option<String>,
    /// Custom metadata entries, sorted by key.
    pub metadata: BTreeMap<String, String>,
    /// Number of graph nodes.
    pub node_count: usize,
    /// Number of graph hyperedges.
    pub edge_count: usize,
    /// Node type occurrence counts, sorted by type name.
    pub node_types: BTreeMap<String, usize>,
    /// Node tag occurrence counts, sorted by tag.
    pub node_tags: BTreeMap<String, usize>,
    /// Edge type occurrence counts, sorted by canonical type label.
    pub edge_types: BTreeMap<String, usize>,
    /// Edge tag occurrence counts, sorted by tag.
    pub edge_tags: BTreeMap<String, usize>,
    /// Number of `@data` blocks.
    pub data_block_count: usize,
    /// Number of `@table` blocks.
    pub table_count: usize,
    /// Number of `@template` definitions.
    pub template_count: usize,
    /// Number of schemas (node and edge definitions).
    pub schema_count: usize,
}

/// Build a deterministic inspection summary for any parsed OGON document.
#[must_use]
pub fn inspect_document(document: &OgonDocument) -> OgonInspection {
    let mut node_types = BTreeMap::new();
    let mut node_tags = BTreeMap::new();
    for node in &document.graph.nodes {
        increment(&mut node_types, &node.type_name);
        for tag in &node.tags {
            increment(&mut node_tags, tag);
        }
    }
    let mut edge_types = BTreeMap::new();
    let mut edge_tags = BTreeMap::new();
    for edge in &document.graph.edges {
        increment(&mut edge_types, &edge_type_label(edge));
        for tag in &edge.tags {
            increment(&mut edge_tags, tag);
        }
    }
    OgonInspection {
        version: document.metadata.version.clone(),
        author: document.metadata.author.clone(),
        description: document.metadata.description.clone(),
        metadata: document.metadata.custom.clone(),
        node_count: document.graph.nodes.len(),
        edge_count: document.graph.edges.len(),
        node_types,
        node_tags,
        edge_types,
        edge_tags,
        data_block_count: document.graph.data_blocks.len(),
        table_count: document.graph.tables.len(),
        template_count: document.graph.templates.len(),
        schema_count: document.schemas.len(),
    }
}

fn increment(map: &mut BTreeMap<String, usize>, key: &str) {
    let entry = map.entry(key.to_owned()).or_insert(0);
    *entry = entry.saturating_add(1);
}

fn edge_type_label(edge: &OgonEdge) -> String {
    let forward = if edge.forward_type.is_empty() {
        "(без типа)"
    } else {
        edge.forward_type.as_str()
    };
    if edge.bidirectional {
        let backward = if edge.backward_type.is_empty() {
            "(без типа)"
        } else {
            edge.backward_type.as_str()
        };
        format!("<{backward}|{forward}>")
    } else {
        forward.to_owned()
    }
}

/// Render an inspection summary as deterministic Russian text.
#[must_use]
pub fn format_inspection(inspection: &OgonInspection, path: &str) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "OGON-документ: {path}");
    let _ = writeln!(
        out,
        "Версия OGON: {}",
        inspection.version.as_deref().unwrap_or("не указана")
    );
    if let Some(author) = &inspection.author {
        let _ = writeln!(out, "Автор: {author}");
    }
    if let Some(description) = &inspection.description {
        let _ = writeln!(out, "Описание: {description}");
    }
    if inspection.metadata.is_empty() {
        out.push_str("Метаданные: нет\n");
    } else {
        let entries = inspection
            .metadata
            .iter()
            .map(|(key, value)| format!("{key}={value:?}"))
            .collect::<Vec<_>>();
        let _ = writeln!(out, "Метаданные: {}", entries.join(", "));
    }
    let _ = writeln!(out, "Узлов: {}", inspection.node_count);
    let _ = writeln!(out, "Гиперрёбер: {}", inspection.edge_count);
    append_counts(&mut out, "Типы узлов", &inspection.node_types);
    append_counts(&mut out, "Теги узлов", &inspection.node_tags);
    append_counts(&mut out, "Типы гиперрёбер", &inspection.edge_types);
    append_counts(&mut out, "Теги гиперрёбер", &inspection.edge_tags);
    let _ = writeln!(
        out,
        "Блоки @data: {}, @table: {}, @template: {}, @schema: {}",
        inspection.data_block_count,
        inspection.table_count,
        inspection.template_count,
        inspection.schema_count
    );
    out
}

fn append_counts(out: &mut String, title: &str, counts: &BTreeMap<String, usize>) {
    if counts.is_empty() {
        let _ = writeln!(out, "{title}: нет");
        return;
    }
    let parts = counts
        .iter()
        .map(|(name, count)| format!("{name} — {count}"))
        .collect::<Vec<_>>();
    let _ = writeln!(out, "{title}: {}", parts.join(", "));
}

fn default_graph_limits() -> OgonLimits {
    let mut limits = OgonLimits::default();
    if limits.max_nodes < MAX_GRAPH_NODES {
        limits.max_nodes = MAX_GRAPH_NODES;
    }
    if limits.max_edges < MAX_GRAPH_CONNECTIONS {
        limits.max_edges = MAX_GRAPH_CONNECTIONS;
    }
    limits
}

fn default_graph_parse_options() -> OgonParseOptions {
    OgonParseOptions::default().with_limits(default_graph_limits())
}

/// Convert an engine graph into a canonical OGON document model.
///
/// The returned document always contains `#!ogon version`, `format`, `schema`
/// and `next_id` metadata, sorted `@Node` entries and directed `connection`
/// hyperedges. Values that cannot be represented inline (shared handles,
/// non-finite numbers) or exceed graph limits return a typed error.
pub fn graph_to_document(graph: &Graph) -> Result<OgonDocument, OgonGraphError> {
    check_graph_limits(graph)?;
    let mut export = graph_export_snapshot(graph)?;
    let mut ogon_graph = OgonGraph::new();
    for (id, node) in graph.nodes() {
        let id_value = id.get();
        let id_text = id_value.to_string();
        if id_value == 0 || id_value > MAX_GRAPH_SAFE_ID {
            return Err(OgonGraphError::InvalidNode {
                node: id_text,
                message: format!("идентификатор узла вне диапазона 1..={MAX_GRAPH_SAFE_ID}"),
            });
        }
        let parameter_names =
            export
                .parameter_names
                .remove(&id_value)
                .ok_or_else(|| OgonGraphError::Internal {
                    message: format!(
                    "внутреннее представление графа не содержит список параметров узла {id_value}"
                ),
                })?;
        let ogon_node = node_to_ogon(id, node, &parameter_names)?;
        ogon_graph.add_node(ogon_node)?;
    }
    if !export.parameter_names.is_empty() {
        return Err(OgonGraphError::Internal {
            message: "внутреннее представление графа содержит лишние узлы".to_owned(),
        });
    }
    for connection in graph.connections() {
        let edge = connection_to_ogon(connection)?;
        ogon_graph.add_edge(edge)?;
    }
    if export.next_id == 0 || export.next_id > MAX_GRAPH_SAFE_ID {
        return Err(OgonGraphError::Metadata {
            key: META_NEXT_ID.to_owned(),
            message: format!(
                "счётчик идентификаторов {} вне диапазона 1..={MAX_GRAPH_SAFE_ID}",
                export.next_id
            ),
        });
    }
    let mut custom = BTreeMap::new();
    custom.insert(META_FORMAT.to_owned(), GRAPH_FORMAT.to_owned());
    custom.insert(META_NEXT_ID.to_owned(), export.next_id.to_string());
    custom.insert(META_SCHEMA.to_owned(), GRAPH_SCHEMA.to_owned());
    let metadata = OgonMetadata {
        version: Some(OGON_VERSION.to_owned()),
        author: None,
        description: None,
        custom,
    };
    Ok(OgonDocument::from_graph(ogon_graph, metadata))
}

/// Serialize an engine graph into canonical deterministic OGON v1 text.
///
/// Uses default OGON limits widened to the engine graph's node/connection
/// limits; use [`graph_to_ogon_with_limits`] to enforce stricter custom limits.
pub fn graph_to_ogon(graph: &Graph) -> Result<String, OgonGraphError> {
    graph_to_ogon_with_limits(graph, &default_graph_limits())
}

/// Serialize an engine graph into deterministic OGON v1 text with explicit limits.
pub fn graph_to_ogon_with_limits(
    graph: &Graph,
    limits: &OgonLimits,
) -> Result<String, OgonGraphError> {
    let document = graph_to_document(graph)?;
    Ok(document.to_ogon_with_limits(limits)?)
}

/// Convert a parsed canonical OGON graph document back into an engine graph.
///
/// The input must use the `3tone.graph` format, the `3tone.graph.v1` schema,
/// only `@Node` nodes, only `connection` hyperedges, and no data/table/
/// template/schema blocks. All graph invariants (limits, ports, types,
/// uniqueness, acyclicity) are validated before returning.
pub fn document_to_graph(document: &OgonDocument) -> Result<Graph, OgonGraphError> {
    let next_id = validate_graph_metadata(document)?;
    validate_document_contents(document)?;
    let nodes = parse_document_nodes(document)?;
    if let Some(max_id) = nodes.keys().next_back().copied() {
        if next_id <= max_id {
            return Err(OgonGraphError::Metadata {
                key: META_NEXT_ID.to_owned(),
                message: format!(
                    "значение {next_id} должно превышать максимальный идентификатор узла {max_id}"
                ),
            });
        }
    }
    let connections = parse_document_connections(document, &nodes)?;
    let direct = is_sequential(&nodes)
        && next_id
            == u64::try_from(nodes.len())
                .ok()
                .and_then(|count| count.checked_add(1))
                .ok_or_else(|| OgonGraphError::InvalidDocument {
                    message: "переполнение числа узлов графа".to_owned(),
                })?;
    let mut graph = if direct {
        let mut graph = Graph::new();
        for (expected, parsed) in nodes.values().enumerate() {
            let expected_id = u64::try_from(expected)
                .ok()
                .and_then(|value| value.checked_add(1))
                .ok_or_else(|| OgonGraphError::Internal {
                    message: "переполнение идентификатора узла".to_owned(),
                })?;
            let node = Node::new(
                parsed.kind.clone(),
                parsed.inputs.clone(),
                parsed.outputs.clone(),
            );
            let actual = graph.add_node(node)?;
            if actual.get() != expected_id {
                return Err(OgonGraphError::Internal {
                    message: format!(
                        "ожидался идентификатор узла {expected_id}, получен {}",
                        actual.get()
                    ),
                });
            }
        }
        graph
    } else {
        // `Graph` exposes no explicit-id constructor, so sparse identifiers and a
        // custom `next_id` are materialized through the graph's existing JSON loader
        // with empty parameter maps; parsed OGON values are then installed directly.
        let scaffold = build_scaffold_json(next_id, &nodes)?;
        Graph::from_json(&scaffold)?
    };
    let mut id_map = BTreeMap::new();
    for (node_id, _) in graph.nodes() {
        id_map.insert(node_id.get(), node_id);
    }
    if id_map.len() != nodes.len() {
        return Err(OgonGraphError::Internal {
            message: "число узлов восстановленного графа не совпадает с документом".to_owned(),
        });
    }
    populate_parameters(&mut graph, &id_map, nodes)?;
    connect_edges(&mut graph, &id_map, connections)?;
    graph.topological_order()?;
    Ok(graph)
}

/// Strictly parse OGON v1 text as a canonical engine graph.
///
/// Includes are rejected, graph limits are enforced, and all document
/// invariants are checked transactionally.
pub fn graph_from_ogon(text: &str) -> Result<Graph, OgonGraphError> {
    let options = default_graph_parse_options();
    let document = OgonDocument::parse_with_options(text, &options)?;
    document_to_graph(&document)
}

/// Strictly parse OGON v1 text as an engine graph with explicit parser options.
pub fn graph_from_ogon_with_options(
    text: &str,
    options: &OgonParseOptions,
) -> Result<Graph, OgonGraphError> {
    let document = OgonDocument::parse_with_options(text, options)?;
    document_to_graph(&document)
}

/// Strictly parse an `.ogon` file as an engine graph.
///
/// Includes are rejected by the default graph parse options; I/O and parse
/// errors are returned as typed [`OgonGraphError`] values.
pub fn graph_from_ogon_file(path: impl AsRef<Path>) -> Result<Graph, OgonGraphError> {
    let options = default_graph_parse_options();
    let document = OgonDocument::parse_file_with_options(path, &options)?;
    document_to_graph(&document)
}

/// Convert external graph JSON text into canonical OGON text.
pub fn graph_json_to_ogon(json_text: &str) -> Result<String, OgonGraphError> {
    let graph = Graph::from_json(json_text)?;
    graph_to_ogon(&graph)
}

/// Convert canonical graph OGON text into external graph JSON text.
pub fn graph_ogon_to_json(ogon_text: &str) -> Result<String, OgonGraphError> {
    let graph = graph_from_ogon(ogon_text)?;
    Ok(graph.to_json()?)
}

fn check_graph_limits(graph: &Graph) -> Result<(), OgonGraphError> {
    let node_count = graph.nodes().count();
    if node_count > MAX_GRAPH_NODES {
        return Err(OgonGraphError::Graph(GraphError::LimitExceeded(format!(
            "node count is {node_count} but limit is {MAX_GRAPH_NODES}"
        ))));
    }
    let connection_count = graph.connections().count();
    if connection_count > MAX_GRAPH_CONNECTIONS {
        return Err(OgonGraphError::Graph(GraphError::LimitExceeded(format!(
            "connection count is {connection_count} but limit is {MAX_GRAPH_CONNECTIONS}"
        ))));
    }
    Ok(())
}

struct GraphExport {
    next_id: u64,
    parameter_names: BTreeMap<u64, Vec<String>>,
}

fn graph_export_snapshot(graph: &Graph) -> Result<GraphExport, OgonGraphError> {
    // `Node` has no public parameter iterator and `Graph` hides `next_id`; the
    // existing graph serializer is used only to enumerate names and the counter,
    // while parameter values are read back exactly from `Node::parameter`.
    let text = graph.to_json().map_err(map_graph_export_error)?;
    let parsed = json::parse(&text).map_err(|error| OgonGraphError::Internal {
        message: format!("не удалось разобрать внутреннее представление графа: {error}"),
    })?;
    let next_id = parsed
        .get("next_id")
        .and_then(json::Value::as_u64)
        .ok_or_else(|| OgonGraphError::Internal {
            message: "внутреннее представление графа не содержит корректный next_id".to_owned(),
        })?;
    let records = parsed
        .get("nodes")
        .and_then(json::Value::as_array)
        .ok_or_else(|| OgonGraphError::Internal {
            message: "внутреннее представление графа не содержит список узлов".to_owned(),
        })?;
    let mut parameter_names = BTreeMap::new();
    for record in records {
        let id = record
            .get("id")
            .and_then(json::Value::as_u64)
            .ok_or_else(|| OgonGraphError::Internal {
                message: "внутреннее представление графа содержит некорректный id узла".to_owned(),
            })?;
        let entries = record
            .get("node")
            .and_then(|node| node.get("parameters"))
            .and_then(json::Value::as_object)
            .ok_or_else(|| OgonGraphError::Internal {
                message: format!("внутреннее представление узла {id} не содержит параметров"),
            })?;
        let names = entries
            .iter()
            .map(|(name, _)| name.clone())
            .collect::<Vec<_>>();
        if parameter_names.insert(id, names).is_some() {
            return Err(OgonGraphError::Internal {
                message: format!("внутреннее представление графа повторяет узел {id}"),
            });
        }
    }
    Ok(GraphExport {
        next_id,
        parameter_names,
    })
}

fn map_graph_export_error(error: GraphError) -> OgonGraphError {
    if let GraphError::Serialization(message) = &error {
        if message.contains("нечисловое значение") {
            return OgonGraphError::NonFinite {
                node: "граф".to_owned(),
                parameter: "неизвестный".to_owned(),
                message: message.clone(),
            };
        }
        if message.contains("нельзя сериализовать") {
            let kind = message
                .split("типа ")
                .nth(1)
                .and_then(|rest| rest.split(" нельзя").next())
                .unwrap_or("неизвестный")
                .to_owned();
            return OgonGraphError::UnsupportedValue {
                node: "граф".to_owned(),
                parameter: "неизвестный".to_owned(),
                kind,
            };
        }
    }
    OgonGraphError::Graph(error)
}

fn node_to_ogon(
    id: NodeId,
    node: &Node,
    parameter_names: &[String],
) -> Result<OgonNode, OgonGraphError> {
    let id_text = id.get().to_string();
    let kind_chars = node.name().chars().count();
    if kind_chars > MAX_NODE_NAME_CHARS {
        return Err(OgonGraphError::InvalidNode {
            node: id_text,
            message: format!("длина имени {kind_chars} превышает лимит {MAX_NODE_NAME_CHARS}"),
        });
    }
    if node.input_types().len() > MAX_NODE_PORTS {
        return Err(OgonGraphError::InvalidNode {
            node: id_text,
            message: format!(
                "число входных портов {} превышает лимит {MAX_NODE_PORTS}",
                node.input_types().len()
            ),
        });
    }
    if node.output_types().len() > MAX_NODE_PORTS {
        return Err(OgonGraphError::InvalidNode {
            node: id_text,
            message: format!(
                "число выходных портов {} превышает лимит {MAX_NODE_PORTS}",
                node.output_types().len()
            ),
        });
    }
    if parameter_names.len() > MAX_NODE_PARAMETERS {
        return Err(OgonGraphError::InvalidNode {
            node: id_text,
            message: format!(
                "число параметров {} превышает лимит {MAX_NODE_PARAMETERS}",
                parameter_names.len()
            ),
        });
    }
    let mut names = parameter_names.to_vec();
    names.sort();
    let mut params = Vec::with_capacity(names.len());
    for name in names {
        let name_chars = name.chars().count();
        if name_chars > MAX_PARAMETER_NAME_CHARS {
            return Err(OgonGraphError::InvalidNode {
                node: id_text,
                message: format!(
                    "длина имени параметра «{name}» ({name_chars}) превышает лимит {MAX_PARAMETER_NAME_CHARS}"
                ),
            });
        }
        let value = node
            .parameter(&name)
            .ok_or_else(|| OgonGraphError::Internal {
                message: format!("узел {id_text} не содержит заявленный параметр «{name}»"),
            })?;
        let encoded = encode_value(value, &id_text, &name)?;
        let mut entry = BTreeMap::new();
        entry.insert(PARAM_KEY_NAME.to_owned(), OgonValue::String(name.clone()));
        entry.insert(VALUE_KEY_PAYLOAD.to_owned(), encoded);
        params.push(OgonValue::Object(entry));
    }
    let mut attributes = BTreeMap::new();
    attributes.insert(
        ATTR_KIND.to_owned(),
        OgonValue::String(node.name().to_owned()),
    );
    attributes.insert(ATTR_INPUTS.to_owned(), string_array(node.input_types()));
    attributes.insert(ATTR_OUTPUTS.to_owned(), string_array(node.output_types()));
    attributes.insert(ATTR_PARAMS.to_owned(), OgonValue::Array(params));
    Ok(OgonNode {
        type_name: GRAPH_NODE_TYPE.to_owned(),
        id: id_text,
        tags: Vec::new(),
        attributes,
    })
}

fn string_array(values: &[String]) -> OgonValue {
    OgonValue::Array(
        values
            .iter()
            .map(|value| OgonValue::String(value.clone()))
            .collect(),
    )
}

fn connection_to_ogon(connection: &Connection) -> Result<OgonEdge, OgonGraphError> {
    let source = connection.source.get();
    let destination = connection.destination.get();
    if source == 0
        || source > MAX_GRAPH_SAFE_ID
        || destination == 0
        || destination > MAX_GRAPH_SAFE_ID
    {
        return Err(OgonGraphError::InvalidEdge {
            message: format!(
                "идентификатор узла связи {source} → {destination} вне диапазона 1..={MAX_GRAPH_SAFE_ID}"
            ),
        });
    }
    Ok(OgonEdge::directed(
        GRAPH_EDGE_TYPE,
        vec![OgonEndpoint::new(
            source.to_string(),
            connection.source_port,
            OgonRole::Out,
        )],
        vec![OgonEndpoint::new(
            destination.to_string(),
            connection.destination_port,
            OgonRole::In,
        )],
    ))
}

fn encode_value(value: &Value, node: &str, parameter: &str) -> Result<OgonValue, OgonGraphError> {
    value
        .validate_finite()
        .map_err(|message| OgonGraphError::NonFinite {
            node: node.to_owned(),
            parameter: parameter.to_owned(),
            message,
        })?;
    let (tag, payload) = match value {
        Value::Bool(inner) => (VALUE_BOOL, OgonValue::Bool(*inner)),
        Value::Integer(inner) => (VALUE_INTEGER, OgonValue::Int(*inner)),
        Value::Number(inner) => (VALUE_NUMBER, OgonValue::Float(*inner)),
        Value::Vector2(values) => (VALUE_VEC2, float_array(values)),
        Value::Vector3(values) => (VALUE_VEC3, float_array(values)),
        Value::Quaternion(values) => (VALUE_QUATERNION, float_array(values)),
        Value::Matrix4(values) => (VALUE_MATRIX4, float_array(values)),
        Value::Text(text) => (VALUE_TEXT, OgonValue::String(text.clone())),
        Value::Bytes(bytes) => (VALUE_BYTES, OgonValue::Base64(bytes.clone())),
        Value::Pga3d(multivector) => (VALUE_PGA3D, coefficients_value(multivector.coefficients())),
        Value::Motor(motor) => (VALUE_MOTOR, coefficients_value(motor.coefficients())),
        Value::GaValue(ga_value) => {
            let json_value =
                ga_value
                    .to_typed_json_value()
                    .map_err(|error| OgonGraphError::InvalidValue {
                        node: node.to_owned(),
                        parameter: parameter.to_owned(),
                        message: format!("не удалось сериализовать GA-значение: {error}"),
                    })?;
            let payload = json_to_ogon_value(&json_value, node, parameter)?;
            (VALUE_GA_VALUE, payload)
        }
        Value::Texture(_) | Value::Mesh(_) | Value::GaField(_) => {
            return Err(OgonGraphError::UnsupportedValue {
                node: node.to_owned(),
                parameter: parameter.to_owned(),
                kind: value.type_name().to_owned(),
            })
        }
    };
    let mut object = BTreeMap::new();
    object.insert(VALUE_KEY_TYPE.to_owned(), OgonValue::String(tag.to_owned()));
    object.insert(VALUE_KEY_PAYLOAD.to_owned(), payload);
    Ok(OgonValue::Object(object))
}

fn float_array(values: &[f32]) -> OgonValue {
    OgonValue::Array(
        values
            .iter()
            .map(|value| OgonValue::Float(f64::from(*value)))
            .collect(),
    )
}

fn coefficients_value(values: &[f32; 16]) -> OgonValue {
    float_array(values)
}

fn json_to_ogon_value(
    value: &json::Value,
    node: &str,
    parameter: &str,
) -> Result<OgonValue, OgonGraphError> {
    use json::Value as Json;
    match value {
        Json::Null => Ok(OgonValue::Null),
        Json::Bool(inner) => Ok(OgonValue::Bool(*inner)),
        Json::Number(inner) => {
            if inner.is_finite() {
                Ok(OgonValue::Float(*inner))
            } else {
                Err(OgonGraphError::NonFinite {
                    node: node.to_owned(),
                    parameter: parameter.to_owned(),
                    message: "нечисловое значение GA".to_owned(),
                })
            }
        }
        Json::String(text) => Ok(OgonValue::String(text.clone())),
        Json::Array(items) => {
            let mut converted = Vec::with_capacity(items.len());
            for item in items {
                converted.push(json_to_ogon_value(item, node, parameter)?);
            }
            Ok(OgonValue::Array(converted))
        }
        Json::Object(entries) => {
            let mut map = BTreeMap::new();
            for (key, item) in entries {
                if map
                    .insert(key.clone(), json_to_ogon_value(item, node, parameter)?)
                    .is_some()
                {
                    return Err(OgonGraphError::InvalidValue {
                        node: node.to_owned(),
                        parameter: parameter.to_owned(),
                        message: format!("поле «{key}» GA-значения повторяется"),
                    });
                }
            }
            Ok(OgonValue::Object(map))
        }
    }
}

fn decode_value(value: &OgonValue, node: &str, parameter: &str) -> Result<Value, OgonGraphError> {
    let object = value
        .as_object()
        .ok_or_else(|| OgonGraphError::InvalidValue {
            node: node.to_owned(),
            parameter: parameter.to_owned(),
            message: format!(
                "ожидался объект {{type=..., value=...}}, получено {}",
                value.type_name()
            ),
        })?;
    if object.len() != 2
        || !object.contains_key(VALUE_KEY_TYPE)
        || !object.contains_key(VALUE_KEY_PAYLOAD)
    {
        return Err(OgonGraphError::InvalidValue {
            node: node.to_owned(),
            parameter: parameter.to_owned(),
            message: "объект значения должен содержать ровно поля type и value".to_owned(),
        });
    }
    let tag = object
        .get(VALUE_KEY_TYPE)
        .and_then(OgonValue::as_str)
        .ok_or_else(|| OgonGraphError::InvalidValue {
            node: node.to_owned(),
            parameter: parameter.to_owned(),
            message: "поле type должно быть строкой".to_owned(),
        })?;
    let payload = object
        .get(VALUE_KEY_PAYLOAD)
        .ok_or_else(|| OgonGraphError::InvalidValue {
            node: node.to_owned(),
            parameter: parameter.to_owned(),
            message: "отсутствует поле value".to_owned(),
        })?;
    decode_payload(tag, payload, node, parameter)
}

fn decode_payload(
    tag: &str,
    payload: &OgonValue,
    node: &str,
    parameter: &str,
) -> Result<Value, OgonGraphError> {
    let decoded = match tag {
        VALUE_BOOL => Value::Bool(
            payload
                .as_bool()
                .ok_or_else(|| invalid_payload(node, parameter, "bool", payload.type_name()))?,
        ),
        VALUE_INTEGER => Value::Integer(
            payload
                .as_int()
                .ok_or_else(|| invalid_payload(node, parameter, "integer", payload.type_name()))?,
        ),
        VALUE_NUMBER => Value::Number(decoded_float(payload, node, parameter)?),
        VALUE_VEC2 => Value::Vector2(decode_float_array::<2>(payload, node, parameter)?),
        VALUE_VEC3 => Value::Vector3(decode_float_array::<3>(payload, node, parameter)?),
        VALUE_QUATERNION => Value::Quaternion(decode_float_array::<4>(payload, node, parameter)?),
        VALUE_MATRIX4 => Value::Matrix4(decode_float_array::<16>(payload, node, parameter)?),
        VALUE_TEXT => Value::Text(
            payload
                .as_str()
                .ok_or_else(|| invalid_payload(node, parameter, "text", payload.type_name()))?
                .to_owned(),
        ),
        VALUE_BYTES => Value::Bytes(
            payload
                .as_base64()
                .ok_or_else(|| invalid_payload(node, parameter, "bytes", payload.type_name()))?
                .to_vec(),
        ),
        VALUE_PGA3D => {
            let coefficients = decode_float_array::<16>(payload, node, parameter)?;
            let multivector = Pga3d::from_coefficients(coefficients).map_err(|error| {
                OgonGraphError::InvalidValue {
                    node: node.to_owned(),
                    parameter: parameter.to_owned(),
                    message: format!("некорректные коэффициенты PGA3D: {error}"),
                }
            })?;
            Value::Pga3d(multivector)
        }
        VALUE_MOTOR => {
            let coefficients = decode_float_array::<16>(payload, node, parameter)?;
            let motor = Motor::from_coefficients(coefficients).map_err(|error| {
                OgonGraphError::InvalidValue {
                    node: node.to_owned(),
                    parameter: parameter.to_owned(),
                    message: format!("некорректный мотор: {error}"),
                }
            })?;
            Value::Motor(motor)
        }
        VALUE_GA_VALUE => {
            let json_value = ogon_to_json_value(payload, node, parameter)?;
            let ga_value = GaValue::from_json_value(&json_value).map_err(|error| {
                OgonGraphError::InvalidValue {
                    node: node.to_owned(),
                    parameter: parameter.to_owned(),
                    message: format!("некорректное GA-значение: {error}"),
                }
            })?;
            Value::GaValue(ga_value)
        }
        other => {
            return Err(OgonGraphError::InvalidValue {
                node: node.to_owned(),
                parameter: parameter.to_owned(),
                message: format!("неизвестный тип значения «{other}»"),
            })
        }
    };
    Ok(decoded)
}

fn invalid_payload(node: &str, parameter: &str, expected: &str, actual: &str) -> OgonGraphError {
    OgonGraphError::InvalidValue {
        node: node.to_owned(),
        parameter: parameter.to_owned(),
        message: format!("ожидалось значение {expected}, получено {actual}"),
    }
}

fn decoded_float(value: &OgonValue, node: &str, parameter: &str) -> Result<f64, OgonGraphError> {
    let number = match value {
        OgonValue::Float(inner) => *inner,
        other => return Err(invalid_payload(node, parameter, "float", other.type_name())),
    };
    if !number.is_finite() {
        return Err(OgonGraphError::NonFinite {
            node: node.to_owned(),
            parameter: parameter.to_owned(),
            message: "число не конечно (NaN/бесконечность)".to_owned(),
        });
    }
    Ok(number)
}

fn decode_float_array<const N: usize>(
    payload: &OgonValue,
    node: &str,
    parameter: &str,
) -> Result<[f32; N], OgonGraphError> {
    let items = payload
        .as_array()
        .ok_or_else(|| invalid_payload(node, parameter, "array", payload.type_name()))?;
    if items.len() != N {
        return Err(OgonGraphError::InvalidValue {
            node: node.to_owned(),
            parameter: parameter.to_owned(),
            message: format!(
                "ожидался массив из {N} чисел, получено {} элементов",
                items.len()
            ),
        });
    }
    let mut result = [0.0_f32; N];
    for (index, item) in items.iter().enumerate() {
        let number = match item {
            OgonValue::Float(inner) => *inner,
            OgonValue::Int(inner) => *inner as f64,
            other => {
                return Err(invalid_payload(
                    node,
                    parameter,
                    "number",
                    other.type_name(),
                ))
            }
        };
        if !number.is_finite() {
            return Err(OgonGraphError::NonFinite {
                node: node.to_owned(),
                parameter: parameter.to_owned(),
                message: "элемент массива не конечен (NaN/бесконечность)".to_owned(),
            });
        }
        let narrowed = number as f32;
        if !narrowed.is_finite() {
            return Err(OgonGraphError::InvalidValue {
                node: node.to_owned(),
                parameter: parameter.to_owned(),
                message: format!("элемент {index} вне диапазона f32"),
            });
        }
        if let Some(slot) = result.get_mut(index) {
            *slot = narrowed;
        }
    }
    Ok(result)
}

fn ogon_to_json_value(
    value: &OgonValue,
    node: &str,
    parameter: &str,
) -> Result<json::Value, OgonGraphError> {
    use json::Value as Json;
    match value {
        OgonValue::Null => Ok(Json::Null),
        OgonValue::Bool(inner) => Ok(Json::Bool(*inner)),
        OgonValue::Int(inner) => {
            Json::number(*inner as f64).map_err(|error| OgonGraphError::NonFinite {
                node: node.to_owned(),
                parameter: parameter.to_owned(),
                message: error.to_string(),
            })
        }
        OgonValue::Float(inner) => {
            if !inner.is_finite() {
                return Err(OgonGraphError::NonFinite {
                    node: node.to_owned(),
                    parameter: parameter.to_owned(),
                    message: "число GA-значения не конечно".to_owned(),
                });
            }
            Json::number(*inner).map_err(|error| OgonGraphError::NonFinite {
                node: node.to_owned(),
                parameter: parameter.to_owned(),
                message: error.to_string(),
            })
        }
        OgonValue::String(text) => Ok(Json::String(text.clone())),
        OgonValue::Array(items) => {
            let mut converted = Vec::with_capacity(items.len());
            for item in items {
                converted.push(ogon_to_json_value(item, node, parameter)?);
            }
            Ok(Json::Array(converted))
        }
        OgonValue::Object(entries) => {
            let mut converted = Vec::with_capacity(entries.len());
            for (key, item) in entries {
                converted.push((key.clone(), ogon_to_json_value(item, node, parameter)?));
            }
            Ok(Json::Object(converted))
        }
        OgonValue::Ref(_) | OgonValue::Base64(_) => Err(OgonGraphError::InvalidValue {
            node: node.to_owned(),
            parameter: parameter.to_owned(),
            message: format!("тип {} недопустим внутри GA-значения", value.type_name()),
        }),
    }
}

fn validate_graph_metadata(document: &OgonDocument) -> Result<u64, OgonGraphError> {
    if document.metadata.version.is_none() {
        return Err(OgonGraphError::Metadata {
            key: "version".to_owned(),
            message: "отсутствует директива #!ogon version".to_owned(),
        });
    }
    let format =
        document
            .metadata
            .custom
            .get(META_FORMAT)
            .ok_or_else(|| OgonGraphError::Metadata {
                key: META_FORMAT.to_owned(),
                message: "отсутствует обязательное поле метаданных".to_owned(),
            })?;
    if format != GRAPH_FORMAT {
        return Err(OgonGraphError::UnsupportedFormat {
            found: format.clone(),
        });
    }
    let schema =
        document
            .metadata
            .custom
            .get(META_SCHEMA)
            .ok_or_else(|| OgonGraphError::Metadata {
                key: META_SCHEMA.to_owned(),
                message: "отсутствует обязательное поле метаданных".to_owned(),
            })?;
    if schema != GRAPH_SCHEMA {
        return Err(OgonGraphError::UnsupportedSchema {
            found: schema.clone(),
        });
    }
    let raw_next_id =
        document
            .metadata
            .custom
            .get(META_NEXT_ID)
            .ok_or_else(|| OgonGraphError::Metadata {
                key: META_NEXT_ID.to_owned(),
                message: "отсутствует обязательное поле метаданных".to_owned(),
            })?;
    if raw_next_id.is_empty() || !raw_next_id.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(OgonGraphError::Metadata {
            key: META_NEXT_ID.to_owned(),
            message: format!("значение «{raw_next_id}» не является целым числом"),
        });
    }
    let next_id = raw_next_id
        .parse::<u64>()
        .map_err(|_| OgonGraphError::Metadata {
            key: META_NEXT_ID.to_owned(),
            message: format!("значение «{raw_next_id}» вне диапазона u64"),
        })?;
    if next_id == 0 || next_id > MAX_GRAPH_SAFE_ID {
        return Err(OgonGraphError::Metadata {
            key: META_NEXT_ID.to_owned(),
            message: format!("значение {next_id} вне диапазона 1..={MAX_GRAPH_SAFE_ID}"),
        });
    }
    Ok(next_id)
}

fn validate_document_contents(document: &OgonDocument) -> Result<(), OgonGraphError> {
    if !document.graph.data_blocks.is_empty()
        || !document.graph.tables.is_empty()
        || !document.graph.templates.is_empty()
        || !document.schemas.is_empty()
    {
        return Err(OgonGraphError::InvalidDocument {
            message: "документ OGON-графа не должен содержать @data/@table/@template/@schema"
                .to_owned(),
        });
    }
    if document.graph.nodes.len() > MAX_GRAPH_NODES {
        return Err(OgonGraphError::Graph(GraphError::LimitExceeded(format!(
            "node count is {} but limit is {MAX_GRAPH_NODES}",
            document.graph.nodes.len()
        ))));
    }
    if document.graph.edges.len() > MAX_GRAPH_CONNECTIONS {
        return Err(OgonGraphError::Graph(GraphError::LimitExceeded(format!(
            "connection count is {} but limit is {MAX_GRAPH_CONNECTIONS}",
            document.graph.edges.len()
        ))));
    }
    Ok(())
}

struct ParsedNode {
    id: u64,
    kind: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    parameters: BTreeMap<String, Value>,
}

fn parse_document_nodes(
    document: &OgonDocument,
) -> Result<BTreeMap<u64, ParsedNode>, OgonGraphError> {
    let mut nodes = BTreeMap::new();
    for node in &document.graph.nodes {
        let parsed = parse_graph_node(node)?;
        if nodes.insert(parsed.id, parsed).is_some() {
            return Err(OgonGraphError::InvalidNode {
                node: node.id.clone(),
                message: "идентификатор узла повторяется".to_owned(),
            });
        }
    }
    Ok(nodes)
}

fn parse_graph_node(node: &OgonNode) -> Result<ParsedNode, OgonGraphError> {
    if node.type_name != GRAPH_NODE_TYPE {
        return Err(OgonGraphError::UnsupportedNodeType {
            node_id: node.id.clone(),
            type_name: node.type_name.clone(),
        });
    }
    if !node.tags.is_empty() {
        return Err(OgonGraphError::InvalidNode {
            node: node.id.clone(),
            message: "теги узла не поддерживаются форматом графа".to_owned(),
        });
    }
    let id = parse_node_id(&node.id).map_err(|message| OgonGraphError::InvalidNode {
        node: node.id.clone(),
        message,
    })?;
    for key in node.attributes.keys() {
        if !matches!(
            key.as_str(),
            ATTR_KIND | ATTR_INPUTS | ATTR_OUTPUTS | ATTR_PARAMS
        ) {
            return Err(OgonGraphError::InvalidNode {
                node: node.id.clone(),
                message: format!("неизвестный атрибут узла «{key}»"),
            });
        }
    }
    let kind = required_string(&node.attributes, ATTR_KIND, &node.id)?;
    let inputs = required_string_array(&node.attributes, ATTR_INPUTS, &node.id)?;
    let outputs = required_string_array(&node.attributes, ATTR_OUTPUTS, &node.id)?;
    let parameters = match node.attributes.get(ATTR_PARAMS) {
        None => BTreeMap::new(),
        Some(value) => parse_parameters(value, &node.id)?,
    };
    validate_parsed_node_limits(
        parsed_limits(
            kind.chars().count(),
            inputs.len(),
            outputs.len(),
            parameters.len(),
        ),
        &node.id,
    )?;
    for name in parameters.keys() {
        let chars = name.chars().count();
        if chars > MAX_PARAMETER_NAME_CHARS {
            return Err(OgonGraphError::InvalidNode {
                node: node.id.clone(),
                message: format!(
                    "длина имени параметра «{name}» ({chars}) превышает лимит {MAX_PARAMETER_NAME_CHARS}"
                ),
            });
        }
    }
    Ok(ParsedNode {
        id,
        kind,
        inputs,
        outputs,
        parameters,
    })
}

struct NodeSize {
    kind_chars: usize,
    inputs: usize,
    outputs: usize,
    parameters: usize,
}

fn parsed_limits(kind_chars: usize, inputs: usize, outputs: usize, parameters: usize) -> NodeSize {
    NodeSize {
        kind_chars,
        inputs,
        outputs,
        parameters,
    }
}

fn validate_parsed_node_limits(size: NodeSize, node: &str) -> Result<(), OgonGraphError> {
    if size.kind_chars > MAX_NODE_NAME_CHARS {
        return Err(OgonGraphError::InvalidNode {
            node: node.to_owned(),
            message: format!(
                "длина имени {} превышает лимит {MAX_NODE_NAME_CHARS}",
                size.kind_chars
            ),
        });
    }
    if size.inputs > MAX_NODE_PORTS {
        return Err(OgonGraphError::InvalidNode {
            node: node.to_owned(),
            message: format!(
                "число входных портов {} превышает лимит {MAX_NODE_PORTS}",
                size.inputs
            ),
        });
    }
    if size.outputs > MAX_NODE_PORTS {
        return Err(OgonGraphError::InvalidNode {
            node: node.to_owned(),
            message: format!(
                "число выходных портов {} превышает лимит {MAX_NODE_PORTS}",
                size.outputs
            ),
        });
    }
    if size.parameters > MAX_NODE_PARAMETERS {
        return Err(OgonGraphError::InvalidNode {
            node: node.to_owned(),
            message: format!(
                "число параметров {} превышает лимит {MAX_NODE_PARAMETERS}",
                size.parameters
            ),
        });
    }
    Ok(())
}

fn parse_node_id(raw: &str) -> Result<u64, String> {
    if raw.is_empty() || !raw.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err("идентификатор узла должен быть целым положительным числом".to_owned());
    }
    let value = raw
        .parse::<u64>()
        .map_err(|_| "идентификатор узла вне диапазона u64".to_owned())?;
    if value == 0 {
        return Err("идентификатор узла не может быть нулём".to_owned());
    }
    if value > MAX_GRAPH_SAFE_ID {
        return Err(format!(
            "идентификатор узла вне диапазона 1..={MAX_GRAPH_SAFE_ID}"
        ));
    }
    if value.to_string() != raw {
        return Err("неканоническая запись идентификатора узла (ведущие нули)".to_owned());
    }
    Ok(value)
}

fn required_string(
    attributes: &BTreeMap<String, OgonValue>,
    key: &str,
    node: &str,
) -> Result<String, OgonGraphError> {
    let value = attributes
        .get(key)
        .ok_or_else(|| OgonGraphError::InvalidNode {
            node: node.to_owned(),
            message: format!("отсутствует обязательный атрибут «{key}»"),
        })?;
    value
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| OgonGraphError::InvalidNode {
            node: node.to_owned(),
            message: format!(
                "атрибут «{key}» должен быть строкой, получено {}",
                value.type_name()
            ),
        })
}

fn required_string_array(
    attributes: &BTreeMap<String, OgonValue>,
    key: &str,
    node: &str,
) -> Result<Vec<String>, OgonGraphError> {
    let value = attributes
        .get(key)
        .ok_or_else(|| OgonGraphError::InvalidNode {
            node: node.to_owned(),
            message: format!("отсутствует обязательный атрибут «{key}»"),
        })?;
    let items = value
        .as_array()
        .ok_or_else(|| OgonGraphError::InvalidNode {
            node: node.to_owned(),
            message: format!(
                "атрибут «{key}» должен быть массивом строк, получено {}",
                value.type_name()
            ),
        })?;
    let mut result = Vec::with_capacity(items.len());
    for item in items {
        let text = item.as_str().ok_or_else(|| OgonGraphError::InvalidNode {
            node: node.to_owned(),
            message: format!(
                "элемент атрибута «{key}» должен быть строкой, получено {}",
                item.type_name()
            ),
        })?;
        result.push(text.to_owned());
    }
    Ok(result)
}

fn parse_parameters(
    value: &OgonValue,
    node: &str,
) -> Result<BTreeMap<String, Value>, OgonGraphError> {
    let entries = value
        .as_array()
        .ok_or_else(|| OgonGraphError::InvalidNode {
            node: node.to_owned(),
            message: format!(
                "атрибут «{ATTR_PARAMS}» должен быть массивом записей {{name=..., value=...}}"
            ),
        })?;
    let mut parameters = BTreeMap::new();
    for entry in entries {
        let (name, raw_value) = parse_parameter_entry(entry, node)?;
        let decoded = decode_value(raw_value, node, &name)?;
        if parameters.insert(name.clone(), decoded).is_some() {
            return Err(OgonGraphError::InvalidValue {
                node: node.to_owned(),
                parameter: name,
                message: "параметр повторяется".to_owned(),
            });
        }
    }
    Ok(parameters)
}

fn parse_parameter_entry<'a>(
    entry: &'a OgonValue,
    node: &str,
) -> Result<(String, &'a OgonValue), OgonGraphError> {
    let object = entry
        .as_object()
        .ok_or_else(|| OgonGraphError::InvalidNode {
            node: node.to_owned(),
            message: "запись параметра должна быть объектом {name=..., value=...}".to_owned(),
        })?;
    if object.len() != 2
        || !object.contains_key(PARAM_KEY_NAME)
        || !object.contains_key(VALUE_KEY_PAYLOAD)
    {
        return Err(OgonGraphError::InvalidNode {
            node: node.to_owned(),
            message: "запись параметра должна содержать ровно поля name и value".to_owned(),
        });
    }
    let name = object
        .get(PARAM_KEY_NAME)
        .and_then(OgonValue::as_str)
        .ok_or_else(|| OgonGraphError::InvalidNode {
            node: node.to_owned(),
            message: "поле name записи параметра должно быть строкой".to_owned(),
        })?;
    let raw_value = object
        .get(VALUE_KEY_PAYLOAD)
        .ok_or_else(|| OgonGraphError::InvalidNode {
            node: node.to_owned(),
            message: "в записи параметра отсутствует поле value".to_owned(),
        })?;
    Ok((name.to_owned(), raw_value))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct ParsedConnection {
    source: u64,
    source_port: u32,
    destination: u64,
    destination_port: u32,
}

fn parse_document_connections(
    document: &OgonDocument,
    nodes: &BTreeMap<u64, ParsedNode>,
) -> Result<Vec<ParsedConnection>, OgonGraphError> {
    let mut unique = BTreeSet::new();
    for edge in &document.graph.edges {
        let connection = parse_graph_edge(edge)?;
        if !unique.insert(connection) {
            return Err(OgonGraphError::DuplicateConnection {
                source: connection.source,
                source_port: connection.source_port,
                destination: connection.destination,
                destination_port: connection.destination_port,
            });
        }
    }
    let mut connections = Vec::with_capacity(unique.len());
    for connection in unique {
        if !nodes.contains_key(&connection.source) {
            return Err(OgonGraphError::UnknownNode {
                node: connection.source,
            });
        }
        if !nodes.contains_key(&connection.destination) {
            return Err(OgonGraphError::UnknownNode {
                node: connection.destination,
            });
        }
        connections.push(connection);
    }
    Ok(connections)
}

fn parse_graph_edge(edge: &OgonEdge) -> Result<ParsedConnection, OgonGraphError> {
    if edge.bidirectional || !edge.backward_endpoints.is_empty() || !edge.backward_type.is_empty() {
        return Err(OgonGraphError::InvalidEdge {
            message: "двунаправленные гиперребра не поддерживаются связями графа".to_owned(),
        });
    }
    if edge.forward_type != GRAPH_EDGE_TYPE {
        return Err(OgonGraphError::InvalidEdge {
            message: format!(
                "тип гиперребра «{}» не поддерживается (ожидался «{GRAPH_EDGE_TYPE}»)",
                edge.forward_type
            ),
        });
    }
    if !edge.attributes.is_empty() {
        return Err(OgonGraphError::InvalidEdge {
            message: "атрибуты гиперребра не поддерживаются".to_owned(),
        });
    }
    if !edge.tags.is_empty() {
        return Err(OgonGraphError::InvalidEdge {
            message: "теги гиперребра не поддерживаются".to_owned(),
        });
    }
    if edge.forward_endpoints.len() != 2 {
        return Err(OgonGraphError::InvalidEdge {
            message: format!(
                "связь должна содержать ровно две конечные точки, получено {}",
                edge.forward_endpoints.len()
            ),
        });
    }
    let source = edge
        .forward_endpoints
        .first()
        .ok_or_else(|| OgonGraphError::InvalidEdge {
            message: "отсутствует исходная конечная точка".to_owned(),
        })?;
    let target = edge
        .forward_endpoints
        .get(1)
        .ok_or_else(|| OgonGraphError::InvalidEdge {
            message: "отсутствует целевая конечная точка".to_owned(),
        })?;
    if source.role != OgonRole::Out {
        return Err(OgonGraphError::InvalidEdge {
            message: "исходная конечная точка должна иметь роль out".to_owned(),
        });
    }
    if target.role != OgonRole::In {
        return Err(OgonGraphError::InvalidEdge {
            message: "целевая конечная точка должна иметь роль in".to_owned(),
        });
    }
    let source_id =
        parse_node_id(&source.node_id).map_err(|message| OgonGraphError::InvalidEdge {
            message: format!("источник «{}»: {message}", source.node_id),
        })?;
    let destination_id =
        parse_node_id(&target.node_id).map_err(|message| OgonGraphError::InvalidEdge {
            message: format!("приёмник «{}»: {message}", target.node_id),
        })?;
    Ok(ParsedConnection {
        source: source_id,
        source_port: source.port,
        destination: destination_id,
        destination_port: target.port,
    })
}

fn is_sequential(nodes: &BTreeMap<u64, ParsedNode>) -> bool {
    for (index, id) in nodes.keys().enumerate() {
        let Some(expected) = u64::try_from(index)
            .ok()
            .and_then(|value| value.checked_add(1))
        else {
            return false;
        };
        if *id != expected {
            return false;
        }
    }
    true
}

fn build_scaffold_json(
    next_id: u64,
    nodes: &BTreeMap<u64, ParsedNode>,
) -> Result<String, OgonGraphError> {
    use json::Value as Json;
    let mut document = Json::object();
    insert_json(&mut document, "schema_version", json_number(1.0)?)?;
    insert_json(&mut document, "next_id", json_number(next_id as f64)?)?;
    let mut records = Vec::with_capacity(nodes.len());
    for (id, parsed) in nodes {
        let mut record = Json::object();
        insert_json(&mut record, "id", json_number(*id as f64)?)?;
        let mut payload = Json::object();
        insert_json(&mut payload, "name", Json::string(parsed.kind.clone()))?;
        insert_json(
            &mut payload,
            "inputs",
            Json::Array(
                parsed
                    .inputs
                    .iter()
                    .map(|value| Json::string(value.clone()))
                    .collect(),
            ),
        )?;
        insert_json(
            &mut payload,
            "outputs",
            Json::Array(
                parsed
                    .outputs
                    .iter()
                    .map(|value| Json::string(value.clone()))
                    .collect(),
            ),
        )?;
        insert_json(&mut payload, "parameters", Json::object())?;
        insert_json(&mut record, "node", payload)?;
        records.push(record);
    }
    insert_json(&mut document, "nodes", Json::Array(records))?;
    insert_json(&mut document, "connections", Json::Array(Vec::new()))?;
    json::to_string_pretty(&document).map_err(|error| OgonGraphError::Internal {
        message: format!("не удалось подготовить каркас графа: {error}"),
    })
}

fn json_number(value: f64) -> Result<json::Value, OgonGraphError> {
    json::Value::number(value).map_err(|error| OgonGraphError::Internal {
        message: format!("не удалось подготовить каркас графа: {error}"),
    })
}

fn insert_json(
    object: &mut json::Value,
    key: &str,
    value: json::Value,
) -> Result<(), OgonGraphError> {
    object
        .insert(key, value)
        .map_err(|error| OgonGraphError::Internal {
            message: format!("не удалось подготовить каркас графа: {error}"),
        })
}

fn populate_parameters(
    graph: &mut Graph,
    id_map: &BTreeMap<u64, NodeId>,
    nodes: BTreeMap<u64, ParsedNode>,
) -> Result<(), OgonGraphError> {
    for (id, parsed) in nodes {
        let node_id = id_map
            .get(&id)
            .copied()
            .ok_or_else(|| OgonGraphError::Internal {
                message: format!("узел {id} отсутствует в восстановленном графе"),
            })?;
        let node = graph
            .node_mut(node_id)
            .ok_or_else(|| OgonGraphError::Internal {
                message: format!("узел {id} недоступен для изменения"),
            })?;
        for (name, value) in parsed.parameters {
            node.try_set_parameter(name, value)?;
        }
    }
    Ok(())
}

fn connect_edges(
    graph: &mut Graph,
    id_map: &BTreeMap<u64, NodeId>,
    connections: Vec<ParsedConnection>,
) -> Result<(), OgonGraphError> {
    for parsed in connections {
        let source = id_map
            .get(&parsed.source)
            .copied()
            .ok_or(OgonGraphError::UnknownNode {
                node: parsed.source,
            })?;
        let destination =
            id_map
                .get(&parsed.destination)
                .copied()
                .ok_or(OgonGraphError::UnknownNode {
                    node: parsed.destination,
                })?;
        graph.connect(Connection {
            source,
            source_port: parsed.source_port,
            destination,
            destination_port: parsed.destination_port,
        })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ga_field::{
        AlgebraKind, ClockId, DomainRole, FrameId, GaValueDescriptor, GeometryKind, GradeMask,
        ObjectContext, TimePoint, UnitDimension, UnitSystemId,
    };
    use std::sync::Arc;

    fn number_edge(source: NodeId, destination: NodeId) -> Connection {
        Connection {
            source,
            source_port: 0,
            destination,
            destination_port: 0,
        }
    }

    fn sample_graph() -> Graph {
        let mut graph = Graph::new();
        let constant = graph
            .add_node(Node::new("ConstantFloat", vec![], vec!["number".into()]))
            .unwrap();
        let sink = graph
            .add_node(Node::new("Sink", vec!["number".into()], vec![]))
            .unwrap();
        let node = graph.node_mut(constant).unwrap();
        node.try_set_parameter("value", Value::Number(3.5)).unwrap();
        node.try_set_parameter("flag", Value::Bool(true)).unwrap();
        node.try_set_parameter("count", Value::Integer(-42))
            .unwrap();
        node.try_set_parameter("text", Value::Text("привет\n\"ogon\"".into()))
            .unwrap();
        graph.connect(number_edge(constant, sink)).unwrap();
        graph
    }

    fn pga(coefficients: [f32; 16]) -> Pga3d {
        Pga3d::from_coefficients(coefficients).unwrap()
    }

    fn typed_ga_value() -> GaValue {
        let mut coefficients = [0.0_f32; 16];
        coefficients[0] = 1.0;
        coefficients[3] = 2.5;
        let descriptor = GaValueDescriptor::new(
            AlgebraKind::Pga3d,
            GeometryKind::Point,
            GradeMask::from_grades(&[1, 3]),
            UnitDimension::Meter,
        );
        let context = ObjectContext {
            frame: FrameId(2),
            units: UnitSystemId(1),
            time: Some(TimePoint::new(ClockId(0), 42)),
        };
        GaValue::typed_with_context(pga(coefficients), DomainRole::Geometry, descriptor, context)
            .unwrap()
    }

    fn full_value_graph() -> Graph {
        let mut graph = Graph::new();
        let node = graph
            .add_node(Node::new(
                "AllValues",
                vec!["number".into()],
                vec!["number".into()],
            ))
            .unwrap();
        let values = [
            ("bool", Value::Bool(false)),
            ("int_min", Value::Integer(i64::MIN)),
            ("int_max", Value::Integer(i64::MAX)),
            ("int_neg", Value::Integer(-7)),
            ("number", Value::Number(-0.125)),
            ("vec2", Value::Vector2([1.0, -2.5])),
            ("vec3", Value::Vector3([1.0, 2.0, 3.0])),
            ("quat", Value::Quaternion([0.0, 0.0, 0.0, 1.0])),
            ("matrix", Value::Matrix4([1.0; 16])),
            ("text", Value::Text("строка\t\\\n".into())),
            ("empty_name_target", Value::Text("ok".into())),
            ("bytes", Value::Bytes(vec![0, 1, 2, 250, 255])),
            ("pga", Value::Pga3d(pga([0.5; 16]))),
            ("motor", Value::Motor(Motor::identity())),
            ("ga", Value::GaValue(typed_ga_value())),
        ];
        let node_mut = graph.node_mut(node).unwrap();
        for (name, value) in values {
            node_mut.try_set_parameter(name, value).unwrap();
        }
        node_mut
            .try_set_parameter("", Value::Text("empty parameter name".into()))
            .unwrap();
        graph
    }

    fn assert_graphs_equal(left: &Graph, right: &Graph) {
        let left_nodes = left
            .nodes()
            .map(|(id, node)| {
                (
                    id.get(),
                    node.name().to_owned(),
                    node.input_types().to_vec(),
                    node.output_types().to_vec(),
                )
            })
            .collect::<Vec<_>>();
        let right_nodes = right
            .nodes()
            .map(|(id, node)| {
                (
                    id.get(),
                    node.name().to_owned(),
                    node.input_types().to_vec(),
                    node.output_types().to_vec(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(left_nodes, right_nodes);
        let left_edges = left.connections().copied().collect::<Vec<_>>();
        let right_edges = right.connections().copied().collect::<Vec<_>>();
        assert_eq!(left_edges, right_edges);
        let snapshot = graph_export_snapshot(left).unwrap();
        for (id, left_node) in left.nodes() {
            let right_node = right.node(id).unwrap();
            let names = snapshot.parameter_names.get(&id.get()).unwrap();
            for name in names {
                assert_eq!(left_node.parameter(name), right_node.parameter(name));
            }
        }
        assert_eq!(
            next_id_of(left),
            next_id_of(right),
            "next_id must round-trip"
        );
    }

    fn next_id_of(graph: &Graph) -> u64 {
        graph_export_snapshot(graph).unwrap().next_id
    }

    fn number_type() -> String {
        "number".to_owned()
    }

    #[test]
    fn canonical_roundtrip_preserves_graph_semantics() {
        let graph = sample_graph();
        let ogon = graph_to_ogon(&graph).unwrap();
        assert!(ogon.starts_with("#!ogon version 1.0\n"));
        assert!(ogon.contains("#!format \"3tone.graph\"\n"));
        assert!(ogon.contains("#!schema \"3tone.graph.v1\"\n"));
        assert!(ogon.contains("#!next_id \"3\"\n"));
        assert!(ogon.contains("@Node 1 "));
        assert!(ogon.contains("@Node 2 "));
        assert!(ogon.contains("# 1 connection> 2\n"));
        let restored = graph_from_ogon(&ogon).unwrap();
        assert_graphs_equal(&graph, &restored);
        assert_eq!(restored.nodes().count(), 2);
        assert_eq!(restored.connections().count(), 1);
        let first_node = restored.nodes().next().unwrap().1;
        assert_eq!(first_node.name(), "ConstantFloat");
    }

    #[test]
    fn serialization_is_deterministic_and_order_independent() {
        let graph = full_value_graph();
        let first = graph_to_ogon(&graph).unwrap();
        let second = graph_to_ogon(&graph).unwrap();
        assert_eq!(first, second);
        let document = graph_to_document(&graph).unwrap();
        let from_doc = document.to_ogon().unwrap();
        assert_eq!(first, from_doc);

        let reordered = "// comment before metadata\n\
            #!ogon version 1.0\n\
            #!schema \"3tone.graph.v1\"\n\
            #!format \"3tone.graph\"\n\
            #!next_id \"2\"\n\
            @Node 1 (kind=\"AllValues\", inputs=[\"number\"], outputs=[\"number\"], params=[{value={type=\"number\", value=1.0}, name=\"b\"}, {name=\"a\", value={type=\"text\", value=\"x\"}}])\n";
        let parsed = graph_from_ogon(reordered).unwrap();
        let canonical = graph_to_ogon(&parsed).unwrap();
        assert!(canonical.contains("inputs=[\"number\"]"));
        assert!(canonical.contains("kind=\"AllValues\""));
        assert!(canonical.find("name=\"a\"").unwrap() < canonical.find("name=\"b\"").unwrap());
        assert!(canonical.find("@Node 1").unwrap() > canonical.find("#!ogon").unwrap());
    }

    #[test]
    fn all_runtime_value_variants_roundtrip_without_loss() {
        let graph = full_value_graph();
        let ogon = graph_to_ogon(&graph).unwrap();
        assert!(ogon.contains("type=\"bytes\""));
        assert!(ogon.contains("BASE64:"));
        assert!(ogon.contains("type=\"ga_value\""));
        let restored = graph_from_ogon(&ogon).unwrap();
        let node_id = restored.nodes().next().unwrap().0;
        let node = restored.node(node_id).unwrap();
        let original = graph.node(node_id).unwrap();
        let snapshot = graph_export_snapshot(&graph).unwrap();
        for name in snapshot.parameter_names.get(&node_id.get()).unwrap() {
            let expected = original.parameter(name);
            let actual = node.parameter(name);
            assert_eq!(expected, actual, "parameter {name} mismatch");
        }
        assert_eq!(node.parameter("int_max"), Some(&Value::Integer(i64::MAX)));
        assert_eq!(node.parameter("int_min"), Some(&Value::Integer(i64::MIN)));
        assert_eq!(
            node.parameter("ga"),
            original.parameter("ga"),
            "typed GA descriptor/context must round-trip"
        );
        assert_eq!(
            node.parameter(""),
            Some(&Value::Text("empty parameter name".into()))
        );
    }

    #[test]
    fn ports_roles_and_multiple_connections_roundtrip() {
        let mut graph = Graph::new();
        let source = graph
            .add_node(Node::new(
                "Source",
                vec![],
                vec![number_type(), number_type(), number_type()],
            ))
            .unwrap();
        let sink = graph
            .add_node(Node::new(
                "Sink",
                vec![number_type(), number_type(), number_type()],
                vec![],
            ))
            .unwrap();
        graph
            .connect(Connection {
                source,
                source_port: 2,
                destination: sink,
                destination_port: 1,
            })
            .unwrap();
        graph
            .connect(Connection {
                source,
                source_port: 0,
                destination: sink,
                destination_port: 0,
            })
            .unwrap();
        let ogon = graph_to_ogon(&graph).unwrap();
        assert!(ogon.contains("1:2 connection> 2:1"));
        assert!(ogon.contains("1 connection> 2"));
        let restored = graph_from_ogon(&ogon).unwrap();
        assert_graphs_equal(&graph, &restored);
        assert_eq!(
            restored
                .connections()
                .find(|edge| edge.source_port == 2)
                .map(|edge| edge.destination_port),
            Some(1)
        );
    }

    #[test]
    fn sparse_ids_and_next_id_survive_scaffold_path() {
        let json = r#"{
            "schema_version": 1,
            "next_id": 42,
            "nodes": [
                {"id": 5, "node": {"name": "A", "inputs": [], "outputs": ["number"], "parameters": {"x": {"type": "integer", "value": 7.0}}}},
                {"id": 10, "node": {"name": "B", "inputs": ["number"], "outputs": [], "parameters": {}}}
            ],
            "connections": [
                {"source": 5, "source_port": 0, "destination": 10, "destination_port": 0}
            ]
        }"#;
        let graph = Graph::from_json(json).unwrap();
        let ogon = graph_to_ogon(&graph).unwrap();
        assert!(ogon.contains("#!next_id \"42\"\n"));
        assert!(ogon.contains("@Node 5 "));
        assert!(ogon.contains("@Node 10 "));
        let restored = graph_from_ogon(&ogon).unwrap();
        assert_graphs_equal(&graph, &restored);
        let mut restored = restored;
        let new_id = restored.add_node(Node::new("C", vec![], vec![])).unwrap();
        assert_eq!(new_id.get(), 42);
        let restored_nodes = restored
            .nodes()
            .map(|(id, node)| {
                (
                    id.get(),
                    node.name().to_owned(),
                    node.parameter("x").cloned(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            restored_nodes,
            vec![
                (5, "A".to_owned(), Some(Value::Integer(7))),
                (10, "B".to_owned(), None),
                (42, "C".to_owned(), None),
            ]
        );
    }

    #[test]
    fn removal_gap_preserves_next_id_and_empty_custom_next_id() {
        let mut graph = Graph::new();
        let first = graph.add_node(Node::new("A", vec![], vec![])).unwrap();
        let second = graph.add_node(Node::new("B", vec![], vec![])).unwrap();
        let third = graph.add_node(Node::new("C", vec![], vec![])).unwrap();
        graph.remove_node(third).unwrap();
        assert_eq!((first.get(), second.get()), (1, 2));
        let ogon = graph_to_ogon(&graph).unwrap();
        assert!(ogon.contains("#!next_id \"4\"\n"));
        let mut restored = graph_from_ogon(&ogon).unwrap();
        assert_eq!(restored.nodes().count(), 2);
        assert_eq!(
            restored
                .add_node(Node::new("D", vec![], vec![]))
                .unwrap()
                .get(),
            4
        );

        let empty =
            Graph::from_json(r#"{"schema_version":1,"next_id":9,"nodes":[],"connections":[]}"#)
                .unwrap();
        let ogon = graph_to_ogon(&empty).unwrap();
        assert!(ogon.contains("#!next_id \"9\"\n"));
        let mut restored = graph_from_ogon(&ogon).unwrap();
        assert_eq!(restored.nodes().count(), 0);
        assert_eq!(
            restored
                .add_node(Node::new("E", vec![], vec![]))
                .unwrap()
                .get(),
            9
        );
    }

    #[test]
    fn json_ogon_helpers_preserve_graph() {
        let mut graph = Graph::new();
        let constant = graph
            .add_node(Node::new("ConstantFloat", vec![], vec!["number".into()]))
            .unwrap();
        let sink = graph
            .add_node(Node::new("Sink", vec!["number".into()], vec![]))
            .unwrap();
        let node = graph.node_mut(constant).unwrap();
        node.try_set_parameter("value", Value::Number(3.5)).unwrap();
        node.try_set_parameter("count", Value::Integer(42)).unwrap();
        node.try_set_parameter("flag", Value::Bool(false)).unwrap();
        graph.connect(number_edge(constant, sink)).unwrap();
        let json = graph.to_json().unwrap();
        let ogon = graph_json_to_ogon(&json).unwrap();
        let back_json = graph_ogon_to_json(&ogon).unwrap();
        assert_eq!(json, back_json);
        let restored = Graph::from_json(&back_json).unwrap();
        assert_graphs_equal(&graph, &restored);
    }

    #[test]
    fn rejects_non_finite_values_and_unsupported_handles() {
        let mut graph = Graph::new();
        let id = graph.add_node(Node::new("N", vec![], vec![])).unwrap();
        graph
            .node_mut(id)
            .unwrap()
            .set_parameter("nan", Value::Number(f64::NAN));
        let error = graph_to_ogon(&graph).unwrap_err();
        assert!(matches!(error, OgonGraphError::NonFinite { .. }));
        assert!(contains_cyrillic(&error.to_string()));

        graph
            .node_mut(id)
            .unwrap()
            .set_parameter("nan", Value::Number(1.0));
        graph
            .node_mut(id)
            .unwrap()
            .set_parameter("inf", Value::Vector3([0.0, f64::INFINITY as f32, 0.0]));
        let error = graph_to_ogon(&graph).unwrap_err();
        assert!(matches!(error, OgonGraphError::NonFinite { .. }));

        graph
            .node_mut(id)
            .unwrap()
            .set_parameter("inf", Value::Number(1.0));
        let mesh = crate::assets::MeshAsset::from_obj(
            "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n",
        )
        .unwrap();
        graph
            .node_mut(id)
            .unwrap()
            .set_parameter("mesh", Value::Mesh(Arc::new(mesh)));
        let error = graph_to_ogon(&graph).unwrap_err();
        assert!(matches!(error, OgonGraphError::UnsupportedValue { .. }));
        assert!(contains_cyrillic(&error.to_string()));
    }

    #[test]
    fn rejects_non_finite_decoded_values() {
        let mut node = OgonNode::new(GRAPH_NODE_TYPE, "1");
        node.attributes
            .insert(ATTR_KIND.to_owned(), OgonValue::String("N".to_owned()));
        node.attributes
            .insert(ATTR_INPUTS.to_owned(), OgonValue::Array(Vec::new()));
        node.attributes
            .insert(ATTR_OUTPUTS.to_owned(), OgonValue::Array(Vec::new()));
        let mut value_object = BTreeMap::new();
        value_object.insert(
            VALUE_KEY_TYPE.to_owned(),
            OgonValue::String(VALUE_NUMBER.to_owned()),
        );
        value_object.insert(VALUE_KEY_PAYLOAD.to_owned(), OgonValue::Float(f64::NAN));
        let mut entry = BTreeMap::new();
        entry.insert(PARAM_KEY_NAME.to_owned(), OgonValue::String("x".to_owned()));
        entry.insert(
            VALUE_KEY_PAYLOAD.to_owned(),
            OgonValue::Object(value_object),
        );
        node.attributes.insert(
            ATTR_PARAMS.to_owned(),
            OgonValue::Array(vec![OgonValue::Object(entry)]),
        );
        let mut graph = OgonGraph::new();
        graph.add_node(node).unwrap();
        let mut custom = BTreeMap::new();
        custom.insert(META_FORMAT.to_owned(), GRAPH_FORMAT.to_owned());
        custom.insert(META_SCHEMA.to_owned(), GRAPH_SCHEMA.to_owned());
        custom.insert(META_NEXT_ID.to_owned(), "2".to_owned());
        let document = OgonDocument::from_graph(
            graph,
            OgonMetadata {
                version: Some(OGON_VERSION.to_owned()),
                author: None,
                description: None,
                custom,
            },
        );
        let error = document_to_graph(&document).unwrap_err();
        assert!(matches!(error, OgonGraphError::NonFinite { .. }));
    }

    #[test]
    fn rejects_bad_metadata_and_document_content() {
        let cases = [
            "#!ogon version 1.0\n#!schema \"3tone.graph.v1\"\n#!next_id \"1\"\n",
            "#!ogon version 1.0\n#!format \"unknown\"\n#!schema \"3tone.graph.v1\"\n#!next_id \"1\"\n",
            "#!ogon version 1.0\n#!format \"3tone.graph\"\n#!schema \"3tone.graph.v2\"\n#!next_id \"1\"\n",
            "#!ogon version 1.0\n#!format \"3tone.graph\"\n#!schema \"3tone.graph.v1\"\n",
            "#!ogon version 1.0\n#!format \"3tone.graph\"\n#!schema \"3tone.graph.v1\"\n#!next_id \"abc\"\n",
            "#!ogon version 1.0\n#!format \"3tone.graph\"\n#!schema \"3tone.graph.v1\"\n#!next_id \"0\"\n",
            "#!format \"3tone.graph\"\n#!schema \"3tone.graph.v1\"\n#!next_id \"1\"\n",
        ];
        for source in cases {
            let error = graph_from_ogon(source).unwrap_err();
            assert!(contains_cyrillic(&error.to_string()), "{error}");
        }

        let wrong_format = "#!ogon version 1.0\n#!format \"other\"\n#!schema \"3tone.graph.v1\"\n#!next_id \"1\"\n";
        assert!(matches!(
            graph_from_ogon(wrong_format),
            Err(OgonGraphError::UnsupportedFormat { .. })
        ));
        let wrong_schema =
            "#!ogon version 1.0\n#!format \"3tone.graph\"\n#!schema \"other\"\n#!next_id \"1\"\n";
        assert!(matches!(
            graph_from_ogon(wrong_schema),
            Err(OgonGraphError::UnsupportedSchema { .. })
        ));

        let with_data = "#!ogon version 1.0\n#!format \"3tone.graph\"\n#!schema \"3tone.graph.v1\"\n#!next_id \"1\"\n@data \"x\" { a=1 }\n";
        assert!(matches!(
            graph_from_ogon(with_data),
            Err(OgonGraphError::InvalidDocument { .. })
        ));

        let header = "#!ogon version 1.0\n#!format \"3tone.graph\"\n#!schema \"3tone.graph.v1\"\n#!next_id \"2\"\n";
        let unknown_type = format!("{header}@Other 1\n");
        assert!(matches!(
            graph_from_ogon(&unknown_type),
            Err(OgonGraphError::UnsupportedNodeType { .. })
        ));
        let tagged =
            format!("{header}@Node 1 [tag] (kind=\"A\", inputs=[], outputs=[], params=[])\n");
        assert!(matches!(
            graph_from_ogon(&tagged),
            Err(OgonGraphError::InvalidNode { .. })
        ));
        let leading_zero =
            format!("{header}@Node 01 (kind=\"A\", inputs=[], outputs=[], params=[])\n");
        assert!(matches!(
            graph_from_ogon(&leading_zero),
            Err(OgonGraphError::InvalidNode { .. })
        ));
        let zero_id = format!("{header}@Node 0 (kind=\"A\", inputs=[], outputs=[], params=[])\n");
        assert!(matches!(
            graph_from_ogon(&zero_id),
            Err(OgonGraphError::InvalidNode { .. })
        ));
        let duplicate_node = format!(
            "{header}@Node 1 (kind=\"A\", inputs=[], outputs=[], params=[])\n@Node 1 (kind=\"B\", inputs=[], outputs=[], params=[])\n"
        );
        assert!(matches!(
            graph_from_ogon(&duplicate_node),
            Err(OgonGraphError::Ogon(_))
        ));
        let unknown_attr =
            format!("{header}@Node 1 (kind=\"A\", inputs=[], outputs=[], params=[], extra=1)\n");
        assert!(matches!(
            graph_from_ogon(&unknown_attr),
            Err(OgonGraphError::InvalidNode { .. })
        ));
        let missing_kind = format!("{header}@Node 1 (inputs=[], outputs=[], params=[])\n");
        assert!(matches!(
            graph_from_ogon(&missing_kind),
            Err(OgonGraphError::InvalidNode { .. })
        ));
    }

    #[test]
    fn rejects_malformed_values_and_unknown_tags() {
        let header = "#!ogon version 1.0\n#!format \"3tone.graph\"\n#!schema \"3tone.graph.v1\"\n#!next_id \"2\"\n";
        let unknown_tag = format!(
            "{header}@Node 1 (kind=\"A\", inputs=[], outputs=[], params=[{{name=\"x\", value={{type=\"bogus\", value=1}}}}])\n"
        );
        let error = graph_from_ogon(&unknown_tag).unwrap_err();
        assert!(matches!(error, OgonGraphError::InvalidValue { .. }));
        assert!(contains_cyrillic(&error.to_string()));

        let wrong_vec_len = format!(
            "{header}@Node 1 (kind=\"A\", inputs=[], outputs=[], params=[{{name=\"v\", value={{type=\"vec3\", value=[1.0, 2.0]}}}}])\n"
        );
        assert!(matches!(
            graph_from_ogon(&wrong_vec_len),
            Err(OgonGraphError::InvalidValue { .. })
        ));
        let float_overflow = format!(
            "{header}@Node 1 (kind=\"A\", inputs=[], outputs=[], params=[{{name=\"v\", value={{type=\"vec2\", value=[1.0, 1e40]}}}}])\n"
        );
        assert!(matches!(
            graph_from_ogon(&float_overflow),
            Err(OgonGraphError::InvalidValue { .. })
        ));
        let bad_motor = format!(
            "{header}@Node 1 (kind=\"A\", inputs=[], outputs=[], params=[{{name=\"m\", value={{type=\"motor\", value=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}}}}])\n"
        );
        assert!(matches!(
            graph_from_ogon(&bad_motor),
            Err(OgonGraphError::InvalidValue { .. })
        ));
        let duplicate_param = format!(
            "{header}@Node 1 (kind=\"A\", inputs=[], outputs=[], params=[{{name=\"x\", value={{type=\"number\", value=1.0}}}}, {{name=\"x\", value={{type=\"number\", value=2.0}}}}])\n"
        );
        let error = graph_from_ogon(&duplicate_param).unwrap_err();
        assert!(matches!(error, OgonGraphError::InvalidValue { .. }));
        assert!(error.to_string().contains("повторяется"));
        let wrong_number_payload = format!(
            "{header}@Node 1 (kind=\"A\", inputs=[], outputs=[], params=[{{name=\"x\", value={{type=\"number\", value=true}}}}])\n"
        );
        assert!(matches!(
            graph_from_ogon(&wrong_number_payload),
            Err(OgonGraphError::InvalidValue { .. })
        ));
        let extra_value_key = format!(
            "{header}@Node 1 (kind=\"A\", inputs=[], outputs=[], params=[{{name=\"x\", value={{type=\"number\", value=1.0, extra=2}}}}])\n"
        );
        assert!(matches!(
            graph_from_ogon(&extra_value_key),
            Err(OgonGraphError::InvalidValue { .. })
        ));
    }

    #[test]
    fn rejects_invalid_connections_and_graph_invariants() {
        let header = "#!ogon version 1.0\n#!format \"3tone.graph\"\n#!schema \"3tone.graph.v1\"\n#!next_id \"4\"\n";
        let nodes = "@Node 1 (kind=\"A\", inputs=[\"number\"], outputs=[\"number\"], params=[])\n@Node 2 (kind=\"B\", inputs=[\"number\"], outputs=[\"number\"], params=[])\n";
        let valid = format!("{header}{nodes}# 1 connection> 2\n");
        assert!(graph_from_ogon(&valid).is_ok());

        let unknown = format!("{header}{nodes}# 1 connection> 9\n");
        assert!(matches!(
            graph_from_ogon(&unknown),
            Err(OgonGraphError::UnknownNode { node: 9 })
        ));
        let duplicate = format!("{header}{nodes}# 1 connection> 2\n# 1 connection> 2\n");
        assert!(matches!(
            graph_from_ogon(&duplicate),
            Err(OgonGraphError::DuplicateConnection { .. })
        ));
        let cycle = format!("{header}{nodes}# 1 connection> 2\n# 2 connection> 1\n");
        assert!(matches!(
            graph_from_ogon(&cycle),
            Err(OgonGraphError::Graph(GraphError::Cycle))
        ));
        let bad_port = format!("{header}{nodes}# 1:5 connection> 2:0\n");
        assert!(matches!(
            graph_from_ogon(&bad_port),
            Err(OgonGraphError::Graph(GraphError::InvalidPort { .. }))
        ));
        let mismatch_nodes = "@Node 1 (kind=\"A\", inputs=[], outputs=[\"number\"], params=[])\n@Node 2 (kind=\"B\", inputs=[\"text\"], outputs=[], params=[])\n";
        let mismatch = format!("{header}{mismatch_nodes}# 1 connection> 2\n");
        assert!(matches!(
            graph_from_ogon(&mismatch),
            Err(OgonGraphError::Graph(GraphError::PortTypeMismatch { .. }))
        ));
        let bad_type = format!("{header}{nodes}# 1 flow> 2\n");
        assert!(matches!(
            graph_from_ogon(&bad_type),
            Err(OgonGraphError::InvalidEdge { .. })
        ));
        let bidirectional = format!("{header}{nodes}# 1 <connection|connection> 2\n");
        assert!(matches!(
            graph_from_ogon(&bidirectional),
            Err(OgonGraphError::InvalidEdge { .. })
        ));
        let edge_attr = format!("{header}{nodes}# 1 connection> 2 (x=1)\n");
        assert!(matches!(
            graph_from_ogon(&edge_attr),
            Err(OgonGraphError::InvalidEdge { .. })
        ));
        let three_endpoints = format!(
            "{header}{nodes}@Node 3 (kind=\"C\", inputs=[\"number\"], outputs=[], params=[])\n# 1 connection> (2, 3)\n"
        );
        assert!(matches!(
            graph_from_ogon(&three_endpoints),
            Err(OgonGraphError::InvalidEdge { .. })
        ));

        let include = format!("{header}@include \"x.ogon\"\n");
        assert!(matches!(
            graph_from_ogon(&include),
            Err(OgonGraphError::Ogon(OgonError::IncludeNotAllowed { .. }))
        ));
    }

    #[test]
    fn rejects_limit_violations_and_bad_node_shapes() {
        let header = "#!ogon version 1.0\n#!format \"3tone.graph\"\n#!schema \"3tone.graph.v1\"\n#!next_id \"2\"\n";
        let many_inputs = vec!["\"number\""; MAX_NODE_PORTS + 1].join(", ");
        let source = format!(
            "{header}@Node 1 (kind=\"A\", inputs=[{many_inputs}], outputs=[], params=[])\n"
        );
        let error = graph_from_ogon(&source).unwrap_err();
        assert!(matches!(error, OgonGraphError::InvalidNode { .. }));

        let long_kind = "x".repeat(MAX_NODE_NAME_CHARS + 1);
        let source =
            format!("{header}@Node 1 (kind=\"{long_kind}\", inputs=[], outputs=[], params=[])\n");
        assert!(matches!(
            graph_from_ogon(&source),
            Err(OgonGraphError::InvalidNode { .. })
        ));

        let long_param = "p".repeat(MAX_PARAMETER_NAME_CHARS + 1);
        let source = format!(
            "{header}@Node 1 (kind=\"A\", inputs=[], outputs=[], params=[{{name=\"{long_param}\", value={{type=\"number\", value=1.0}}}}])\n"
        );
        assert!(matches!(
            graph_from_ogon(&source),
            Err(OgonGraphError::InvalidNode { .. })
        ));

        let mut entries = Vec::with_capacity(MAX_NODE_PARAMETERS + 1);
        for index in 0..=MAX_NODE_PARAMETERS {
            entries.push(format!(
                "{{name=\"p{index}\", value={{type=\"number\", value=1.0}}}}"
            ));
        }
        let source = format!(
            "{header}@Node 1 (kind=\"A\", inputs=[], outputs=[], params=[{}])\n",
            entries.join(", ")
        );
        assert!(matches!(
            graph_from_ogon(&source),
            Err(OgonGraphError::InvalidNode { .. })
        ));

        let limits = OgonLimits {
            max_nodes: 1,
            ..OgonLimits::default()
        };
        let two_nodes = format!(
            "{header}@Node 1 (kind=\"A\", inputs=[], outputs=[], params=[])\n@Node 2 (kind=\"B\", inputs=[], outputs=[], params=[])\n"
        );
        let options = OgonParseOptions::default().with_limits(limits);
        assert!(matches!(
            graph_from_ogon_with_options(&two_nodes, &options),
            Err(OgonGraphError::Ogon(OgonError::Limit { .. }))
        ));

        let graph = sample_graph();
        let limits = OgonLimits {
            max_nodes: 0,
            ..OgonLimits::default()
        };
        assert!(matches!(
            graph_to_ogon_with_limits(&graph, &limits),
            Err(OgonGraphError::Ogon(OgonError::Limit { .. }))
        ));
    }

    #[test]
    fn rejects_next_id_not_greater_than_nodes() {
        let source = "#!ogon version 1.0\n#!format \"3tone.graph\"\n#!schema \"3tone.graph.v1\"\n#!next_id \"1\"\n@Node 1 (kind=\"A\", inputs=[], outputs=[], params=[])\n";
        let error = graph_from_ogon(source).unwrap_err();
        assert!(matches!(error, OgonGraphError::Metadata { .. }));
        assert!(contains_cyrillic(&error.to_string()));
    }

    #[test]
    fn document_to_graph_accepts_programmatic_document() {
        let mut graph = OgonGraph::new();
        let mut node = OgonNode::new(GRAPH_NODE_TYPE, "3");
        node.attributes
            .insert(ATTR_KIND.to_owned(), OgonValue::String("A".to_owned()));
        node.attributes
            .insert(ATTR_INPUTS.to_owned(), OgonValue::Array(Vec::new()));
        node.attributes.insert(
            ATTR_OUTPUTS.to_owned(),
            OgonValue::Array(vec![OgonValue::String("number".to_owned())]),
        );
        node.attributes
            .insert(ATTR_PARAMS.to_owned(), OgonValue::Array(Vec::new()));
        graph.add_node(node).unwrap();
        let mut custom = BTreeMap::new();
        custom.insert(META_FORMAT.to_owned(), GRAPH_FORMAT.to_owned());
        custom.insert(META_SCHEMA.to_owned(), GRAPH_SCHEMA.to_owned());
        custom.insert(META_NEXT_ID.to_owned(), "7".to_owned());
        let document = OgonDocument::from_graph(
            graph,
            OgonMetadata {
                version: Some(OGON_VERSION.to_owned()),
                author: Some("автор".to_owned()),
                description: Some("описание".to_owned()),
                custom,
            },
        );
        let restored = document_to_graph(&document).unwrap();
        assert_eq!(restored.nodes().count(), 1);
        let (id, _) = restored.nodes().next().unwrap();
        assert_eq!(id.get(), 3);
        let mut restored = restored;
        assert_eq!(
            restored
                .add_node(Node::new("B", vec![], vec![]))
                .unwrap()
                .get(),
            7
        );
    }

    #[test]
    fn inspection_summary_is_deterministic_and_complete() {
        let source = "#!ogon version 1.0\n#!author \"A\"\n#!description \"D\"\n#!custom \"V\"\n\
            @Alpha a [one, two] (x=1)\n@Beta b [two] (y=2)\n@Alpha c [one]\n\
            # (a) act> (b, c)\n# (b) <rev|fwd> (c)\n@data \"D\" { a=1 }\n";
        let document = OgonDocument::parse(source).unwrap();
        let summary = inspect_document(&document);
        assert_eq!(summary.version.as_deref(), Some("1.0"));
        assert_eq!(summary.author.as_deref(), Some("A"));
        assert_eq!(summary.description.as_deref(), Some("D"));
        assert_eq!(
            summary.metadata.get("custom").map(String::as_str),
            Some("V")
        );
        assert_eq!(summary.node_count, 3);
        assert_eq!(summary.edge_count, 2);
        assert_eq!(summary.node_types.get("Alpha"), Some(&2));
        assert_eq!(summary.node_types.get("Beta"), Some(&1));
        assert_eq!(summary.node_tags.get("one"), Some(&2));
        assert_eq!(summary.node_tags.get("two"), Some(&2));
        assert_eq!(summary.edge_types.get("act"), Some(&1));
        assert_eq!(summary.edge_types.get("<rev|fwd>"), Some(&1));
        assert_eq!(summary.data_block_count, 1);
        let first = format_inspection(&summary, "x.ogon");
        let second = format_inspection(&summary, "x.ogon");
        assert_eq!(first, second);
        assert!(first.contains("OGON-документ: x.ogon"));
        assert!(first.contains("Версия OGON: 1.0"));
        assert!(first.contains("Автор: A"));
        assert!(first.contains("Описание: D"));
        assert!(first.contains("Метаданные: custom=\"V\""));
        assert!(first.contains("Узлов: 3"));
        assert!(first.contains("Гиперрёбер: 2"));
        assert!(first.contains("Типы узлов: Alpha — 2, Beta — 1"));
        assert!(first.contains("Теги узлов: one — 2, two — 2"));
        assert!(first.contains("Типы гиперрёбер: <rev|fwd> — 1, act — 1"));
        assert!(first.contains("Блоки @data: 1"));

        let empty = OgonDocument::new();
        let summary = inspect_document(&empty);
        assert!(format_inspection(&summary, "empty.ogon").contains("Типы узлов: нет"));
        assert!(format_inspection(&summary, "empty.ogon").contains("Метаданные: нет"));
    }

    #[test]
    fn errors_are_russian_and_expose_sources() {
        let error = graph_from_ogon("not ogon").unwrap_err();
        assert!(contains_cyrillic(&error.to_string()));
        assert!(error.source().is_some());
        let mut graph = Graph::new();
        let id = graph.add_node(Node::new("N", vec![], vec![])).unwrap();
        graph
            .node_mut(id)
            .unwrap()
            .set_parameter("nan", Value::Number(f64::NAN));
        let error = graph_to_ogon(&graph).unwrap_err();
        assert!(matches!(error, OgonGraphError::NonFinite { .. }));
        assert!(contains_cyrillic(&error.to_string()));
        let cycle_error = OgonGraphError::Graph(GraphError::Cycle);
        assert_eq!(cycle_error.to_string(), "связь создаёт цикл графа");
        let unknown_error = OgonGraphError::UnknownNode { node: 9 };
        assert_eq!(
            unknown_error.to_string(),
            "связь ссылается на несуществующий узел 9"
        );
    }

    #[test]
    fn large_deterministic_roundtrip_smoke() {
        let mut graph = Graph::new();
        let mut previous = None;
        for index in 0..128 {
            let id = graph
                .add_node(Node::new(
                    "Chain",
                    vec!["number".into()],
                    vec!["number".into()],
                ))
                .unwrap();
            graph
                .node_mut(id)
                .unwrap()
                .try_set_parameter("index", Value::Integer(index))
                .unwrap();
            if let Some(previous) = previous {
                graph.connect(number_edge(previous, id)).unwrap();
            }
            previous = Some(id);
        }
        let first = graph_to_ogon(&graph).unwrap();
        let second = graph_to_ogon(&graph).unwrap();
        assert_eq!(first, second);
        let restored = graph_from_ogon(&first).unwrap();
        assert_eq!(restored.nodes().count(), 128);
        assert_eq!(restored.connections().count(), 127);
        assert_eq!(graph_to_ogon(&restored).unwrap(), first);
        let empty_error = graph_from_ogon("").unwrap_err();
        assert!(contains_cyrillic(&empty_error.to_string()));
    }

    fn contains_cyrillic(text: &str) -> bool {
        text.chars()
            .any(|ch| matches!(ch, 'А'..='Я' | 'а'..='я' | 'Ё' | 'ё'))
    }
}
