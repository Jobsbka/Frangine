//! Graph baking: evaluate an upstream subgraph to a texture or mesh asset, persist it,
//! and replace the subgraph with a single `AssetNode` while preserving downstream edges.
//!
//! Ported from the legacy `core/baking.cpp` pipeline with transactional validation:
//! dependency collection, execution, asset serialization, node rewiring, and cleanup of
//! nodes that are no longer referenced outside the baked subgraph.
//!
//! The config-driven pack pipeline ([`bake_pack_from_config`]) applies strict schema
//! validation (versioned fields, limits, path safety, output conflicts) and writes the
//! output pack atomically through a sibling temp file, so a failed run never leaves a
//! truncated pack or a temporary file behind.

use std::collections::BTreeSet;
use std::fmt;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::pack::PackCompression;

use crate::assets::{AssetError, AssetManager, MeshAsset, TextureAsset};
use crate::nodes::{register_asset_kernels, register_core_kernels};
use crate::runtime::{ExecutionError, Executor, Value};
use crate::{Connection, Graph, GraphError, Node, NodeId};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
/// Asset kind produced by baking a subgraph.
pub enum AssetKind {
    /// Texture asset.
    Texture,
    /// Mesh asset.
    Mesh,
}

impl AssetKind {
    #[must_use]
    /// Parse an asset kind name.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "texture" => Some(Self::Texture),
            "mesh" => Some(Self::Mesh),
            _ => None,
        }
    }

    #[must_use]
    /// Return the canonical asset kind name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Texture => "texture",
            Self::Mesh => "mesh",
        }
    }
}

#[derive(Debug)]
/// Errors produced by graph baking.
pub enum BakeError {
    /// Graph structure or serialization error.
    Graph(GraphError),
    /// Graph execution error.
    Execution(ExecutionError),
    /// Asset saving error.
    Asset(AssetError),
    /// Baked subgraph contains no nodes.
    EmptySubgraph,
    /// Baked subgraph produced no output value.
    NoOutput,
    /// Baked value has an unexpected asset type.
    UnexpectedAssetType {
        /// Asset kind expected by the bake call.
        expected: AssetKind,
        /// Runtime type name of the produced value.
        actual: &'static str,
    },
}
impl fmt::Display for BakeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Graph(error) => write!(f, "bake graph error: {error}"),
            Self::Execution(error) => write!(f, "bake execution error: {error}"),
            Self::Asset(error) => write!(f, "bake asset error: {error}"),
            Self::EmptySubgraph => f.write_str("bake subgraph: no nodes found"),
            Self::NoOutput => f.write_str("bake subgraph produced no output"),
            Self::UnexpectedAssetType { expected, actual } => write!(
                f,
                "bake subgraph produced {actual}, expected {}",
                expected.name()
            ),
        }
    }
}
impl std::error::Error for BakeError {}
impl From<GraphError> for BakeError {
    fn from(value: GraphError) -> Self {
        Self::Graph(value)
    }
}
impl From<ExecutionError> for BakeError {
    fn from(value: ExecutionError) -> Self {
        Self::Execution(value)
    }
}
impl From<AssetError> for BakeError {
    fn from(value: AssetError) -> Self {
        Self::Asset(value)
    }
}

/// Return the root and all transitive upstream dependencies in deterministic
/// topological order (dependencies first), matching the legacy `collectDependencies`.
pub fn collect_dependencies(graph: &Graph, root_id: NodeId) -> Result<Vec<NodeId>, GraphError> {
    let selected = graph.upstream(&[root_id])?;
    let order = graph.topological_order()?;
    Ok(order
        .into_iter()
        .filter(|id| selected.contains(id))
        .collect())
}

/// Asset payload staged for persistence after the graph rewiring has succeeded.
enum StagedAsset {
    /// Encoded texture asset.
    Texture(TextureAsset),
    /// Encoded mesh asset.
    Mesh(MeshAsset),
}

/// Type-check the baked value against `asset_kind` and stage it for persistence so a
/// mismatch fails before any graph state is touched.
fn stage_asset(asset_kind: AssetKind, value: &Value) -> Result<StagedAsset, BakeError> {
    match (asset_kind, value) {
        (AssetKind::Texture, Value::Texture(texture)) => {
            Ok(StagedAsset::Texture((**texture).clone()))
        }
        (AssetKind::Mesh, Value::Mesh(mesh)) => Ok(StagedAsset::Mesh((**mesh).clone())),
        (expected, other) => Err(BakeError::UnexpectedAssetType {
            expected,
            actual: other.type_name(),
        }),
    }
}

/// Bake `root_id` and its dependencies into `asset_path` and replace the subgraph with a
/// new `AssetNode`. Built-in core kernels and the filesystem `AssetNode` kernel are
/// available; use [`bake_subgraph_with`] to register additional node kinds first.
pub fn bake_subgraph(
    graph: &mut Graph,
    root_id: NodeId,
    asset_path: &Path,
    asset_kind: AssetKind,
    manager: &Arc<AssetManager>,
) -> Result<NodeId, BakeError> {
    bake_subgraph_with(graph, root_id, asset_path, asset_kind, manager, |_| {})
}

/// Like [`bake_subgraph`], but lets the caller register custom kernels (for example a
/// procedural texture or mesh generator) on the executor before evaluation.
///
/// Graph mutations are transactional: the graph is updated only after all
/// rewiring/removal steps succeed and the baked asset is written. On any error the
/// graph remains unchanged, and the asset file is written only after every graph
/// mutation has succeeded.
pub fn bake_subgraph_with<F>(
    graph: &mut Graph,
    root_id: NodeId,
    asset_path: &Path,
    asset_kind: AssetKind,
    manager: &Arc<AssetManager>,
    configure: F,
) -> Result<NodeId, BakeError>
where
    F: FnOnce(&mut Executor<'_>),
{
    let subgraph = collect_dependencies(graph, root_id)?;
    if subgraph.is_empty() {
        return Err(BakeError::EmptySubgraph);
    }
    validate_rewire(graph, root_id, asset_kind)?;

    let result = {
        let mut executor = Executor::new(graph);
        register_core_kernels(&mut executor);
        register_asset_kernels(&mut executor, Arc::clone(manager));
        configure(&mut executor);
        let outputs = executor.run_to(&[root_id])?;
        outputs
            .get(&root_id)
            .and_then(|values| values.first())
            .cloned()
            .ok_or(BakeError::NoOutput)?
    };

    // Type-check and stage the asset before mutating any graph state.
    let staged = stage_asset(asset_kind, &result)?;

    let mut new_graph = graph.clone();
    let asset_node = || {
        let mut node = Node::new("AssetNode", Vec::new(), vec![asset_kind.name().to_owned()]);
        node.set_parameter(
            "path",
            Value::Text(asset_path.to_string_lossy().into_owned()),
        );
        node.set_parameter("assetType", Value::Text(asset_kind.name().to_owned()));
        node
    };
    let asset_id = new_graph.add_node(asset_node())?;

    let outgoing = new_graph
        .connections()
        .filter(|connection| connection.source == root_id)
        .copied()
        .collect::<Vec<_>>();
    for connection in outgoing {
        new_graph.disconnect(connection);
        new_graph.connect(Connection {
            source: asset_id,
            source_port: 0,
            destination: connection.destination,
            destination_port: connection.destination_port,
        })?;
    }

    // Keep baked nodes that still feed nodes outside the baked subgraph, directly or
    // transitively through other surviving nodes. `subgraph` is topologically ordered
    // (dependencies first), so visiting it in reverse resolves every keep decision
    // before the producers of a kept node are examined; nodes whose consumers were all
    // baked away are removed together with their edges.
    let subgraph_set = subgraph.iter().copied().collect::<BTreeSet<_>>();
    let mut keep = BTreeSet::new();
    for &id in subgraph.iter().rev() {
        let feeds_outside = new_graph.connections().any(|connection| {
            connection.source == id
                && (!subgraph_set.contains(&connection.destination)
                    || keep.contains(&connection.destination))
        });
        if feeds_outside {
            keep.insert(id);
        }
    }
    for id in subgraph {
        if !keep.contains(&id) {
            // Every id comes from the collected subgraph and is removed exactly once.
            let _ = new_graph.remove_node(id);
        }
    }

    // Persist only after all graph mutations succeeded: a save failure discards
    // `new_graph`, leaving the original graph untouched.
    match staged {
        StagedAsset::Texture(texture) => manager.save_texture(asset_path, texture)?,
        StagedAsset::Mesh(mesh) => manager.save_mesh(asset_path, mesh)?,
    }

    *graph = new_graph;
    Ok(asset_id)
}

fn validate_rewire(
    graph: &Graph,
    root_id: NodeId,
    asset_kind: AssetKind,
) -> Result<(), GraphError> {
    let expected = asset_kind.name();
    for connection in graph
        .connections()
        .filter(|connection| connection.source == root_id)
    {
        let destination = graph
            .node(connection.destination)
            .ok_or(GraphError::UnknownNode(connection.destination))?;
        let input_type = destination
            .input_types()
            .get(connection.destination_port as usize)
            .ok_or(GraphError::InvalidPort {
                node: connection.destination,
                port: connection.destination_port,
            })?;
        if input_type != expected {
            return Err(GraphError::PortTypeMismatch {
                source: expected.to_owned(),
                destination: input_type.clone(),
            });
        }
    }
    Ok(())
}

/// Maximum number of entries accepted by [`BakeConfig`].
pub const MAX_BAKE_ENTRIES: usize = 16_384;
/// Maximum size of a single source file accepted by CLI bake.
pub const MAX_BAKE_SOURCE_BYTES: usize = 512 * 1024 * 1024;
/// Maximum total logical payload size accepted by CLI bake.
pub const MAX_BAKE_TOTAL_BYTES: usize = 512 * 1024 * 1024;
/// Maximum UTF-8 byte length of a bake entry name.
pub const MAX_BAKE_NAME_BYTES: usize = 4096;
/// Maximum size of a bake config file accepted by CLI bake. This bound comfortably
/// fits a version-1 config with [`MAX_BAKE_ENTRIES`] entries, full-length names, and
/// realistic source paths while preventing unbounded memory use while parsing.
pub const MAX_BAKE_CONFIG_BYTES: usize = 64 * 1024 * 1024;
/// Supported bake config version.
pub const BAKE_CONFIG_VERSION: u32 = 1;

/// Source kind for one bake entry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BakeInputKind {
    /// Image source imported as `TextureAsset`.
    Texture,
    /// OBJ/mesh source imported as `MeshAsset`.
    Mesh,
    /// Native asset JSON (`.3nasset` / `.json`) packed as blob.
    Native,
    /// Graph JSON validated and inspected, then packed as blob.
    Graph,
    /// Raw bytes packed as blob.
    Blob,
}

impl BakeInputKind {
    #[must_use]
    /// Return the canonical input kind name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Texture => "texture",
            Self::Mesh => "mesh",
            Self::Native => "native",
            Self::Graph => "graph",
            Self::Blob => "blob",
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        match name {
            "texture" => Some(Self::Texture),
            "mesh" => Some(Self::Mesh),
            "native" => Some(Self::Native),
            "graph" => Some(Self::Graph),
            "blob" => Some(Self::Blob),
            _ => None,
        }
    }
}

/// Typed errors returned by CLI/config bake.
#[derive(Debug)]
pub enum BakeConfigError {
    /// Filesystem/read/write failure.
    Io(std::io::Error),
    /// JSON parsing/shape error.
    Json(crate::json::JsonError),
    /// Invalid or unsupported bake config.
    InvalidConfig(String),
    /// A referenced source file was not found.
    MissingSource {
        /// Entry name referencing the source.
        name: String,
        /// Path of the missing source file.
        source: PathBuf,
    },
    /// Duplicate entry name.
    DuplicateName(String),
    /// Entry/source/total limit exceeded.
    LimitExceeded(String),
    /// Texture import/encoding failure.
    Texture(String),
    /// Mesh import/encoding failure.
    Mesh(String),
    /// Native asset validation/import failure.
    Native(String),
    /// Graph validation failure.
    Graph(String),
    /// Pack build/write failure.
    Pack(crate::pack::PackError),
}

impl fmt::Display for BakeConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(f, "ошибка ввода-вывода: {error}"),
            Self::Json(error) => write!(f, "ошибка JSON: {error}"),
            Self::InvalidConfig(message) => write!(f, "некорректный bake-конфиг: {message}"),
            Self::MissingSource { name, source } => write!(
                f,
                "исходный файл для записи '{name}' не найден: {}",
                source.display()
            ),
            Self::DuplicateName(name) => write!(f, "дублирующееся имя записи bake: '{name}'"),
            Self::LimitExceeded(message) => write!(f, "превышен лимит bake: {message}"),
            Self::Texture(message) => write!(f, "ошибка текстуры: {message}"),
            Self::Mesh(message) => write!(f, "ошибка меша: {message}"),
            Self::Native(message) => write!(f, "ошибка native-ассета: {message}"),
            Self::Graph(message) => write!(f, "ошибка графа: {message}"),
            Self::Pack(error) => write!(f, "ошибка упаковки: {error}"),
        }
    }
}

impl std::error::Error for BakeConfigError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Json(error) => Some(error),
            Self::Pack(error) => Some(error),
            Self::InvalidConfig(_)
            | Self::MissingSource { .. }
            | Self::DuplicateName(_)
            | Self::LimitExceeded(_)
            | Self::Texture(_)
            | Self::Mesh(_)
            | Self::Native(_)
            | Self::Graph(_) => None,
        }
    }
}

impl From<std::io::Error> for BakeConfigError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}
impl From<crate::json::JsonError> for BakeConfigError {
    fn from(value: crate::json::JsonError) -> Self {
        Self::Json(value)
    }
}
impl From<crate::pack::PackError> for BakeConfigError {
    fn from(value: crate::pack::PackError) -> Self {
        Self::Pack(value)
    }
}

/// One source entry in a bake config.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BakeEntryConfig {
    /// Stable entry name in the output pack.
    pub name: String,
    /// Optional explicit kind; when absent kind is inferred from source extension.
    pub kind: Option<BakeInputKind>,
    /// Source path (absolute or relative to config directory).
    pub source: PathBuf,
}

/// Deterministic bake config (`asset-config`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BakeConfig {
    /// Config version; must be [`BAKE_CONFIG_VERSION`].
    pub version: u32,
    /// Entries to validate and pack.
    pub entries: Vec<BakeEntryConfig>,
}

/// One baked entry in the deterministic report.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BakeReportEntry {
    /// Entry name in pack.
    pub name: String,
    /// Resolved kind.
    pub kind: BakeInputKind,
    /// Source path (normalized string for report).
    pub source: String,
    /// Logical payload bytes written to pack.
    pub logical_bytes: usize,
}

/// Deterministic bake report.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BakeReport {
    /// Config version.
    pub config_version: u32,
    /// Config source path.
    pub config_path: String,
    /// Output pack path.
    pub output_pack: String,
    /// Number of entries.
    pub entry_count: usize,
    /// Sum of logical bytes.
    pub total_logical_bytes: usize,
    /// Per-entry details in deterministic (name-sorted) order.
    pub entries: Vec<BakeReportEntry>,
}

fn validate_bake_name(name: &str) -> Result<(), String> {
    if name.is_empty() {
        return Err("name пустой".to_owned());
    }
    if name.len() > MAX_BAKE_NAME_BYTES {
        return Err(format!(
            "name слишком длинный: {} байт (лимит {MAX_BAKE_NAME_BYTES})",
            name.len()
        ));
    }
    if name.starts_with('/') || name.starts_with('\\') {
        return Err("name не должен быть абсолютным путём".to_owned());
    }
    if name.contains("..") || name.contains(':') || name.contains('\\') {
        return Err("name содержит запрещённый путь/сегмент".to_owned());
    }
    if name.chars().any(char::is_control) {
        return Err("name содержит управляющие символы".to_owned());
    }
    Ok(())
}

fn infer_bake_kind(source: &Path) -> Option<BakeInputKind> {
    let ext = source
        .extension()
        .and_then(|v| v.to_str())
        .map(str::to_ascii_lowercase);
    match ext.as_deref() {
        Some("png" | "bmp" | "tga") => Some(BakeInputKind::Texture),
        Some("obj") => Some(BakeInputKind::Mesh),
        Some("3nasset") => Some(BakeInputKind::Native),
        Some("bin" | "blob") => Some(BakeInputKind::Blob),
        Some("json") => {
            let name = source
                .file_name()
                .and_then(|v| v.to_str())
                .map(str::to_ascii_lowercase)
                .unwrap_or_default();
            if name.ends_with(".graph.json") {
                Some(BakeInputKind::Graph)
            } else {
                Some(BakeInputKind::Native)
            }
        }
        _ => None,
    }
}

fn resolve_source_path(config_path: &Path, source: &Path) -> PathBuf {
    if source.is_absolute() {
        source.to_path_buf()
    } else {
        let base = config_path.parent().unwrap_or_else(|| Path::new("."));
        base.join(source)
    }
}

fn read_source_bytes(path: &Path, name: &str) -> Result<Vec<u8>, BakeConfigError> {
    let metadata = fs::metadata(path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            BakeConfigError::MissingSource {
                name: name.to_owned(),
                source: path.to_path_buf(),
            }
        } else {
            BakeConfigError::Io(error)
        }
    })?;
    if metadata.len() > MAX_BAKE_SOURCE_BYTES as u64 {
        return Err(BakeConfigError::LimitExceeded(format!(
            "исходный файл '{name}' слишком большой: {} байт (лимит {MAX_BAKE_SOURCE_BYTES})",
            metadata.len()
        )));
    }
    let bytes = fs::read(path)?;
    if bytes.len() > MAX_BAKE_SOURCE_BYTES {
        return Err(BakeConfigError::LimitExceeded(format!(
            "исходный файл '{name}' слишком большой после чтения: {} байт (лимит {MAX_BAKE_SOURCE_BYTES})",
            bytes.len()
        )));
    }
    Ok(bytes)
}

impl BakeConfig {
    /// Parse bake config from JSON text.
    pub fn from_json_str(text: &str) -> Result<Self, BakeConfigError> {
        let value = crate::json::parse(text)?;
        Self::from_json_value(&value)
    }

    /// Parse bake config from JSON value.
    pub fn from_json_value(value: &crate::json::Value) -> Result<Self, BakeConfigError> {
        use crate::json::Value as Json;
        let Json::Object(_) = value else {
            return Err(BakeConfigError::InvalidConfig(
                "корень должен быть объектом".to_owned(),
            ));
        };
        let version = parse_bake_version(value)?;
        let entries_value = value
            .get("entries")
            .ok_or_else(|| BakeConfigError::InvalidConfig("отсутствует поле entries".to_owned()))?;
        let Json::Array(entries) = entries_value else {
            return Err(BakeConfigError::InvalidConfig(
                "entries должен быть массивом".to_owned(),
            ));
        };
        if entries.is_empty() {
            return Err(BakeConfigError::InvalidConfig(
                "entries не должен быть пустым".to_owned(),
            ));
        }
        if entries.len() > MAX_BAKE_ENTRIES {
            return Err(BakeConfigError::LimitExceeded(format!(
                "слишком много записей: {} (лимит {MAX_BAKE_ENTRIES})",
                entries.len()
            )));
        }
        let mut out = Vec::with_capacity(entries.len());
        for (index, entry) in entries.iter().enumerate() {
            out.push(parse_bake_entry(index, entry)?);
        }
        Ok(Self {
            version,
            entries: out,
        })
    }
}

fn parse_bake_version(value: &crate::json::Value) -> Result<u32, BakeConfigError> {
    use crate::json::Value as Json;
    let version = match value.get("version") {
        Some(Json::Number(number)) if number.is_finite() && *number >= 0.0 => {
            let rounded = number.round();
            if (*number - rounded).abs() > f64::EPSILON {
                return Err(BakeConfigError::InvalidConfig(
                    "version должен быть целым числом".to_owned(),
                ));
            }
            if rounded > f64::from(u32::MAX) {
                return Err(BakeConfigError::InvalidConfig(
                    "version слишком большой".to_owned(),
                ));
            }
            let text = format!("{rounded:.0}");
            text.parse::<u32>()
                .map_err(|_| BakeConfigError::InvalidConfig("version слишком большой".to_owned()))?
        }
        Some(_) => {
            return Err(BakeConfigError::InvalidConfig(
                "version должен быть целым".to_owned(),
            ))
        }
        None => {
            return Err(BakeConfigError::InvalidConfig(
                "отсутствует поле version".to_owned(),
            ))
        }
    };
    if version != BAKE_CONFIG_VERSION {
        return Err(BakeConfigError::InvalidConfig(format!(
            "неподдерживаемая версия конфига: {version} (ожидается {BAKE_CONFIG_VERSION})"
        )));
    }
    Ok(version)
}

fn parse_bake_entry(
    index: usize,
    entry: &crate::json::Value,
) -> Result<BakeEntryConfig, BakeConfigError> {
    use crate::json::Value as Json;
    let Json::Object(_) = entry else {
        return Err(BakeConfigError::InvalidConfig(format!(
            "entries[{index}] должен быть объектом"
        )));
    };
    let name = match entry.get("name") {
        Some(Json::String(name)) => name.clone(),
        Some(_) => {
            return Err(BakeConfigError::InvalidConfig(format!(
                "entries[{index}].name должен быть строкой"
            )))
        }
        None => {
            return Err(BakeConfigError::InvalidConfig(format!(
                "entries[{index}].name отсутствует"
            )))
        }
    };
    validate_bake_name(&name)
        .map_err(|msg| BakeConfigError::InvalidConfig(format!("entries[{index}]: {msg}")))?;
    let kind = match entry.get("kind") {
        None | Some(Json::Null) => None,
        Some(Json::String(kind)) => Some(BakeInputKind::from_name(kind).ok_or_else(|| {
            BakeConfigError::InvalidConfig(format!(
                "entries[{index}].kind имеет неизвестное значение '{kind}'"
            ))
        })?),
        Some(_) => {
            return Err(BakeConfigError::InvalidConfig(format!(
                "entries[{index}].kind должен быть строкой"
            )))
        }
    };
    let source = match entry.get("source") {
        Some(Json::String(source)) => source.clone(),
        Some(_) => {
            return Err(BakeConfigError::InvalidConfig(format!(
                "entries[{index}].source должен быть строкой"
            )))
        }
        None => {
            return Err(BakeConfigError::InvalidConfig(format!(
                "entries[{index}].source отсутствует"
            )))
        }
    };
    if source.trim().is_empty() {
        return Err(BakeConfigError::InvalidConfig(format!(
            "entries[{index}].source пустой"
        )));
    }
    if source.chars().any(char::is_control) {
        return Err(BakeConfigError::InvalidConfig(format!(
            "entries[{index}].source содержит управляющие символы"
        )));
    }
    Ok(BakeEntryConfig {
        name,
        kind,
        source: PathBuf::from(source),
    })
}

impl BakeReport {
    /// Render deterministic JSON report.
    pub fn to_json_string(&self) -> Result<String, BakeConfigError> {
        use crate::json::Value as Json;
        let mut root = Json::object();
        root.insert(
            "config_version",
            Json::Number(f64::from(self.config_version)),
        )?;
        root.insert("config_path", Json::String(self.config_path.clone()))?;
        root.insert("output_pack", Json::String(self.output_pack.clone()))?;
        root.insert("entry_count", Json::Number(self.entry_count as f64))?;
        root.insert(
            "total_logical_bytes",
            Json::Number(self.total_logical_bytes as f64),
        )?;
        let mut entries = Vec::with_capacity(self.entries.len());
        for entry in &self.entries {
            let mut obj = Json::object();
            obj.insert("name", Json::String(entry.name.clone()))?;
            obj.insert("kind", Json::String(entry.kind.as_str().to_owned()))?;
            obj.insert("source", Json::String(entry.source.clone()))?;
            obj.insert("logical_bytes", Json::Number(entry.logical_bytes as f64))?;
            entries.push(obj);
        }
        root.insert("entries", Json::Array(entries))?;
        crate::json::to_string_pretty(&root).map_err(BakeConfigError::Json)
    }
}

/// Bake assets from a config file into a deterministic 3PAK and return report.
///
/// The config format is JSON version 1:
/// `{ "version": 1, "entries": [{"name":"...", "kind":"texture|mesh|native|graph|blob", "source":"..."}] }`
/// `kind` is optional; when omitted it is inferred from file extension.
fn write_atomic_file(path: &Path, bytes: &[u8]) -> Result<(), BakeConfigError> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty());
    if let Some(parent) = parent {
        fs::create_dir_all(parent)?;
    }
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| {
            BakeConfigError::InvalidConfig(format!(
                "некорректное имя выходного файла пака: {}",
                path.display()
            ))
        })?;
    let temp_name = format!(
        ".{file_name}.tmp-{}-{}",
        std::process::id(),
        unique_temp_id()
    );
    let temp_path = match parent {
        Some(parent) => parent.join(temp_name),
        None => PathBuf::from(temp_name),
    };
    let write_result = (|| -> Result<(), BakeConfigError> {
        let mut file = fs::File::create(&temp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        match fs::rename(&temp_path, path) {
            Ok(()) => Ok(()),
            Err(rename_error) => {
                if path.exists() {
                    fs::remove_file(path)?;
                    fs::rename(&temp_path, path)?;
                    Ok(())
                } else {
                    Err(BakeConfigError::Io(rename_error))
                }
            }
        }
    })();
    if write_result.is_err() && temp_path.exists() {
        let _ = fs::remove_file(&temp_path);
    }
    write_result
}

fn unique_temp_id() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let pid = u64::from(std::process::id());
    (nanos as u64) ^ pid.rotate_left(32) ^ 0x9E37_79B9_7F4A_7C15
}

fn read_config_text(config_path: &Path) -> Result<String, BakeConfigError> {
    let metadata = fs::metadata(config_path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            BakeConfigError::InvalidConfig(format!(
                "файл конфига не найден: {}",
                config_path.display()
            ))
        } else {
            BakeConfigError::Io(error)
        }
    })?;
    if metadata.len() > MAX_BAKE_CONFIG_BYTES as u64 {
        return Err(BakeConfigError::LimitExceeded(format!(
            "файл конфига слишком большой: {} байт (лимит {MAX_BAKE_CONFIG_BYTES})",
            metadata.len()
        )));
    }
    let bytes = fs::read(config_path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            BakeConfigError::InvalidConfig(format!(
                "файл конфига не найден: {}",
                config_path.display()
            ))
        } else {
            BakeConfigError::Io(error)
        }
    })?;
    if bytes.len() > MAX_BAKE_CONFIG_BYTES {
        return Err(BakeConfigError::LimitExceeded(format!(
            "файл конфига слишком большой после чтения: {} байт (лимит {MAX_BAKE_CONFIG_BYTES})",
            bytes.len()
        )));
    }
    std::str::from_utf8(&bytes)
        .map(str::to_owned)
        .map_err(|error| {
            BakeConfigError::InvalidConfig(format!("файл конфига должен быть UTF-8: {error}"))
        })
}

pub fn bake_pack_from_config(
    config_path: &Path,
    output_pack: &Path,
) -> Result<BakeReport, BakeConfigError> {
    let config_text = read_config_text(config_path)?;
    let config = BakeConfig::from_json_str(&config_text)?;
    bake_pack_with_config(config_path, &config, output_pack)
}

fn normalize_conflict_path(path: &Path) -> PathBuf {
    // Lexical normalization is enough for conflict detection without touching the FS.
    let mut parts: Vec<std::ffi::OsString> = Vec::new();
    let mut prefix: Option<std::ffi::OsString> = None;
    let mut has_root = false;
    for component in path.components() {
        match component {
            std::path::Component::Prefix(value) => {
                prefix = Some(value.as_os_str().to_os_string());
            }
            std::path::Component::RootDir => {
                has_root = true;
                parts.clear();
            }
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if parts.is_empty() {
                    if !has_root {
                        parts.push(std::ffi::OsString::from(".."));
                    }
                } else {
                    parts.pop();
                }
            }
            std::path::Component::Normal(value) => parts.push(value.to_os_string()),
        }
    }
    let mut out = PathBuf::new();
    if let Some(prefix) = prefix {
        out.push(prefix);
    }
    if has_root {
        out.push(std::path::MAIN_SEPARATOR.to_string());
    }
    for part in parts {
        out.push(part);
    }
    if out.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        out
    }
}

fn paths_conflict(left: &Path, right: &Path) -> bool {
    normalize_conflict_path(left) == normalize_conflict_path(right)
}

fn validate_source_path(source: &Path, name: &str) -> Result<(), BakeConfigError> {
    let text = source.to_string_lossy();
    if text.is_empty() {
        return Err(BakeConfigError::InvalidConfig(format!(
            "запись '{name}': source пустой"
        )));
    }
    if text.chars().any(char::is_control) {
        return Err(BakeConfigError::InvalidConfig(format!(
            "запись '{name}': source содержит управляющие символы"
        )));
    }
    Ok(())
}

fn bake_pack_with_config(
    config_path: &Path,
    config: &BakeConfig,
    output_pack: &Path,
) -> Result<BakeReport, BakeConfigError> {
    if output_pack.as_os_str().is_empty() {
        return Err(BakeConfigError::InvalidConfig(
            "путь выходного пака пустой".to_owned(),
        ));
    }
    if output_pack.to_string_lossy().chars().any(char::is_control) {
        return Err(BakeConfigError::InvalidConfig(
            "путь выходного пака содержит управляющие символы".to_owned(),
        ));
    }
    if config.entries.is_empty() {
        return Err(BakeConfigError::InvalidConfig(
            "entries не должен быть пустым".to_owned(),
        ));
    }
    if config.entries.len() > MAX_BAKE_ENTRIES {
        return Err(BakeConfigError::LimitExceeded(format!(
            "слишком много записей: {} (лимит {MAX_BAKE_ENTRIES})",
            config.entries.len()
        )));
    }

    // Deterministic order: sort by name; reject duplicates.
    let mut entries = config.entries.clone();
    entries.sort_by(|a, b| a.name.cmp(&b.name).then_with(|| a.source.cmp(&b.source)));
    for pair in entries.windows(2) {
        if pair[0].name == pair[1].name {
            return Err(BakeConfigError::DuplicateName(pair[0].name.clone()));
        }
    }

    for entry in &entries {
        validate_bake_name(&entry.name).map_err(|msg| {
            BakeConfigError::InvalidConfig(format!("запись '{}': {msg}", entry.name))
        })?;
        validate_source_path(&entry.source, &entry.name)?;
        let source_path = resolve_source_path(config_path, &entry.source);
        if paths_conflict(&source_path, output_pack) {
            return Err(BakeConfigError::InvalidConfig(format!(
                "запись '{}' конфликтует с выходным паком: {}",
                entry.name,
                output_pack.display()
            )));
        }
        if paths_conflict(&source_path, config_path) {
            return Err(BakeConfigError::InvalidConfig(format!(
                "запись '{}' конфликтует с конфигом: {}",
                entry.name,
                config_path.display()
            )));
        }
    }
    if paths_conflict(output_pack, config_path) {
        return Err(BakeConfigError::InvalidConfig(format!(
            "выходной пак конфликтует с конфигом: {}",
            output_pack.display()
        )));
    }

    let mut writer = crate::pack::PackWriter::new();
    let mut report_entries = Vec::with_capacity(entries.len());
    let mut total_logical_bytes: usize = 0;

    for entry in &entries {
        let (source_path, kind, logical_bytes) = bake_one_entry(&mut writer, config_path, entry)?;
        total_logical_bytes = total_logical_bytes
            .checked_add(logical_bytes)
            .ok_or_else(|| {
                BakeConfigError::LimitExceeded("переполнение суммарного размера".to_owned())
            })?;
        if total_logical_bytes > MAX_BAKE_TOTAL_BYTES {
            return Err(BakeConfigError::LimitExceeded(format!(
                "суммарный размер payload слишком большой: {total_logical_bytes} байт (лимит {MAX_BAKE_TOTAL_BYTES})"
            )));
        }

        report_entries.push(BakeReportEntry {
            name: entry.name.clone(),
            kind,
            source: source_path.display().to_string(),
            logical_bytes,
        });
    }

    let bytes = writer.build()?;
    write_atomic_file(output_pack, &bytes)?;

    Ok(BakeReport {
        config_version: config.version,
        config_path: config_path.display().to_string(),
        output_pack: output_pack.display().to_string(),
        entry_count: report_entries.len(),
        total_logical_bytes,
        entries: report_entries,
    })
}

fn bake_one_entry(
    writer: &mut crate::pack::PackWriter,
    config_path: &Path,
    entry: &BakeEntryConfig,
) -> Result<(PathBuf, BakeInputKind, usize), BakeConfigError> {
    let source_path = resolve_source_path(config_path, &entry.source);
    let kind = entry
        .kind
        .or_else(|| infer_bake_kind(&source_path))
        .ok_or_else(|| {
            BakeConfigError::InvalidConfig(format!(
                "не удалось определить тип для записи '{}' (source: {}), укажите поле kind",
                entry.name,
                entry.source.display()
            ))
        })?;
    let logical_bytes = match kind {
        BakeInputKind::Texture => bake_texture_entry(writer, &source_path, &entry.name)?,
        BakeInputKind::Mesh => bake_mesh_entry(writer, &source_path, &entry.name)?,
        BakeInputKind::Native => bake_native_entry(writer, &source_path, &entry.name)?,
        BakeInputKind::Graph => bake_graph_entry(writer, &source_path, &entry.name)?,
        BakeInputKind::Blob => bake_blob_entry(writer, &source_path, &entry.name)?,
    };
    Ok((source_path, kind, logical_bytes))
}

fn bake_texture_entry(
    writer: &mut crate::pack::PackWriter,
    source_path: &Path,
    name: &str,
) -> Result<usize, BakeConfigError> {
    // Enforce source size limit before decode.
    let _ = read_source_bytes(source_path, name)?;
    let texture = crate::image::load_image(source_path)
        .map_err(|error| BakeConfigError::Texture(format!("{}: {error}", source_path.display())))?;
    let payload = texture.to_bytes();
    let len = payload.len();
    writer.add_texture_with_compression(name, &texture, PackCompression::Lz)?;
    Ok(len)
}

fn bake_mesh_entry(
    writer: &mut crate::pack::PackWriter,
    source_path: &Path,
    name: &str,
) -> Result<usize, BakeConfigError> {
    let bytes = read_source_bytes(source_path, name)?;
    let text = std::str::from_utf8(&bytes).map_err(|error| {
        BakeConfigError::Mesh(format!(
            "{}: OBJ должен быть UTF-8: {error}",
            source_path.display()
        ))
    })?;
    let mesh = crate::assets::MeshAsset::from_obj(text)
        .map_err(|error| BakeConfigError::Mesh(format!("{}: {error}", source_path.display())))?;
    let payload = mesh
        .to_bytes()
        .map_err(|error| BakeConfigError::Mesh(format!("{}: {error}", source_path.display())))?;
    let len = payload.len();
    writer.add_mesh_with_compression(name, &mesh, PackCompression::Lz)?;
    Ok(len)
}

fn bake_native_entry(
    writer: &mut crate::pack::PackWriter,
    source_path: &Path,
    name: &str,
) -> Result<usize, BakeConfigError> {
    let bytes = read_source_bytes(source_path, name)?;
    let text = std::str::from_utf8(&bytes).map_err(|error| {
        BakeConfigError::Native(format!(
            "{}: native-ассет должен быть UTF-8 JSON: {error}",
            source_path.display()
        ))
    })?;
    let value = crate::json::parse(text)
        .map_err(|error| BakeConfigError::Native(format!("{}: {error}", source_path.display())))?;
    let asset = crate::native_asset::NativeAsset::from_json_value(&value)
        .map_err(|error| BakeConfigError::Native(format!("{}: {error}", source_path.display())))?;
    // Canonicalize JSON payload for deterministic output.
    let canonical =
        crate::json::to_string(&asset.to_json_value().map_err(|error| {
            BakeConfigError::Native(format!("{}: {error}", source_path.display()))
        })?)
        .map_err(|error| BakeConfigError::Native(format!("{}: {error}", source_path.display())))?;
    let payload = canonical.into_bytes();
    let len = payload.len();
    writer.add_blob_with_compression(name, payload, PackCompression::Lz)?;
    Ok(len)
}

fn bake_graph_entry(
    writer: &mut crate::pack::PackWriter,
    source_path: &Path,
    name: &str,
) -> Result<usize, BakeConfigError> {
    let bytes = read_source_bytes(source_path, name)?;
    let text = std::str::from_utf8(&bytes).map_err(|error| {
        BakeConfigError::Graph(format!(
            "{}: graph JSON должен быть UTF-8: {error}",
            source_path.display()
        ))
    })?;
    let graph = Graph::from_json(text)
        .map_err(|error| BakeConfigError::Graph(format!("{}: {error}", source_path.display())))?;
    let canonical = graph
        .to_json()
        .map_err(|error| BakeConfigError::Graph(format!("{}: {error}", source_path.display())))?;
    let payload = canonical.into_bytes();
    let len = payload.len();
    writer.add_blob_with_compression(name, payload, PackCompression::Lz)?;
    Ok(len)
}

fn bake_blob_entry(
    writer: &mut crate::pack::PackWriter,
    source_path: &Path,
    name: &str,
) -> Result<usize, BakeConfigError> {
    let bytes = read_source_bytes(source_path, name)?;
    let len = bytes.len();
    writer.add_blob_with_compression(name, bytes, PackCompression::Lz)?;
    Ok(len)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::{MeshAsset, TextureAsset, Vertex3};
    use crate::{Node, Value};
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    fn temp_path(extension: &str) -> std::path::PathBuf {
        let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "threetone-bake-{}-{id}.{extension}",
            std::process::id()
        ))
    }

    fn texture_bytes() -> Vec<u8> {
        vec![1, 2, 3, 4, 5, 6, 7, 255]
    }

    fn texture() -> TextureAsset {
        TextureAsset::new(2, 1, texture_bytes()).unwrap()
    }

    #[test]
    fn collects_upstream_dependencies_in_topological_order() {
        let mut graph = Graph::new();
        let first = graph
            .add_node(Node::new("Source", vec![], vec!["texture".into()]))
            .unwrap();
        let second = graph
            .add_node(Node::new(
                "Transform",
                vec!["texture".into()],
                vec!["texture".into()],
            ))
            .unwrap();
        let unrelated = graph
            .add_node(Node::new("Other", vec![], vec!["number".into()]))
            .unwrap();
        graph
            .connect(Connection {
                source: first,
                source_port: 0,
                destination: second,
                destination_port: 0,
            })
            .unwrap();
        let deps = collect_dependencies(&graph, second).unwrap();
        assert_eq!(deps, vec![first, second]);
        assert!(!deps.contains(&unrelated));
        graph.remove_node(first).unwrap();
        assert!(matches!(
            collect_dependencies(&graph, first),
            Err(GraphError::UnknownNode(_))
        ));
    }

    #[test]
    fn bakes_texture_subgraph_replaces_nodes_and_persists_asset() {
        let path = temp_path("3tex");
        let manager = Arc::new(AssetManager::new());
        let mut graph = Graph::new();
        let source = graph
            .add_node(Node::new(
                "ProceduralTexture",
                vec![],
                vec!["texture".into()],
            ))
            .unwrap();
        let transform = graph
            .add_node(Node::new(
                "TextureTransform",
                vec!["texture".into()],
                vec!["texture".into()],
            ))
            .unwrap();
        let sink = graph
            .add_node(Node::new(
                "TextureSink",
                vec!["texture".into()],
                vec!["number".into()],
            ))
            .unwrap();
        graph
            .connect(Connection {
                source,
                source_port: 0,
                destination: transform,
                destination_port: 0,
            })
            .unwrap();
        graph
            .connect(Connection {
                source: transform,
                source_port: 0,
                destination: sink,
                destination_port: 0,
            })
            .unwrap();

        let expected = texture();
        let asset_id = bake_subgraph_with(
            &mut graph,
            transform,
            &path,
            AssetKind::Texture,
            &manager,
            |executor| {
                executor.register_kind("ProceduralTexture", |_: &[Value]| {
                    Ok(vec![Value::Texture(Arc::new(texture()))])
                });
                executor.register_kind("TextureTransform", |inputs: &[Value]| {
                    let [Value::Texture(texture)] = inputs else {
                        return Err("expected one texture".into());
                    };
                    Ok(vec![Value::Texture(Arc::clone(texture))])
                });
            },
        )
        .unwrap();

        // The baked asset is persisted and the new node loads it back.
        assert_eq!(manager.load_texture(&path).unwrap().as_ref(), &expected);
        assert!(graph.node(source).is_none());
        assert!(graph.node(transform).is_none());
        assert!(graph.node(sink).is_some());
        let asset_node = graph.node(asset_id).unwrap();
        assert_eq!(asset_node.name(), "AssetNode");
        assert_eq!(
            asset_node.parameter("path"),
            Some(&Value::Text(path.to_string_lossy().into_owned()))
        );
        assert_eq!(
            asset_node.parameter("assetType"),
            Some(&Value::Text("texture".into()))
        );
        let incoming = graph
            .connections()
            .filter(|connection| connection.destination == sink)
            .collect::<Vec<_>>();
        assert_eq!(incoming.len(), 1);
        assert_eq!(incoming[0].source, asset_id);
        assert_eq!(incoming[0].source_port, 0);

        let mut executor = Executor::new(&graph);
        register_asset_kernels(&mut executor, Arc::clone(&manager));
        let outputs = executor.run_to(&[asset_id]).unwrap();
        assert!(matches!(
            &outputs[&asset_id][..],
            [Value::Texture(texture)] if texture.as_ref() == &expected
        ));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn bakes_mesh_and_keeps_shared_upstream_nodes() {
        let path = temp_path("3msh");
        let manager = Arc::new(AssetManager::new());
        let mut graph = Graph::new();
        let source = graph
            .add_node(Node::new("ProceduralMesh", vec![], vec!["mesh".into()]))
            .unwrap();
        let transform = graph
            .add_node(Node::new(
                "MeshTransform",
                vec!["mesh".into()],
                vec!["mesh".into()],
            ))
            .unwrap();
        let baked_sink = graph
            .add_node(Node::new(
                "MeshSink",
                vec!["mesh".into()],
                vec!["number".into()],
            ))
            .unwrap();
        let shared_sink = graph
            .add_node(Node::new(
                "SharedSink",
                vec!["mesh".into()],
                vec!["number".into()],
            ))
            .unwrap();
        graph
            .connect(Connection {
                source,
                source_port: 0,
                destination: transform,
                destination_port: 0,
            })
            .unwrap();
        graph
            .connect(Connection {
                source: transform,
                source_port: 0,
                destination: baked_sink,
                destination_port: 0,
            })
            .unwrap();
        graph
            .connect(Connection {
                source,
                source_port: 0,
                destination: shared_sink,
                destination_port: 0,
            })
            .unwrap();

        let mesh =
            MeshAsset::new(vec![Vertex3::new([0.0, 0.0, 0.0], [0.0, 0.0])], vec![0]).unwrap();
        let expected = mesh.clone();
        let asset_id = bake_subgraph_with(
            &mut graph,
            transform,
            &path,
            AssetKind::Mesh,
            &manager,
            |executor| {
                executor.register_kind("ProceduralMesh", move |_: &[Value]| {
                    Ok(vec![Value::Mesh(Arc::new(mesh.clone()))])
                });
                executor.register_kind("MeshTransform", |inputs: &[Value]| {
                    let [Value::Mesh(mesh)] = inputs else {
                        return Err("expected one mesh".into());
                    };
                    Ok(vec![Value::Mesh(Arc::clone(mesh))])
                });
            },
        )
        .unwrap();

        assert_eq!(manager.load_mesh(&path).unwrap().as_ref(), &expected);
        // The transform node is baked away, but the source is still used outside.
        assert!(graph.node(transform).is_none());
        assert!(graph.node(source).is_some());
        assert_eq!(
            graph
                .connections()
                .filter(|connection| connection.source == source)
                .count(),
            1
        );
        assert_eq!(
            graph
                .connections()
                .find(|connection| connection.destination == baked_sink)
                .map(|connection| connection.source),
            Some(asset_id)
        );
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn rejects_wrong_asset_type_without_mutating_graph() {
        let path = temp_path("3tex");
        let manager = Arc::new(AssetManager::new());
        let mut graph = Graph::new();
        let source = graph
            .add_node(Node::new(
                "ProceduralTexture",
                vec![],
                vec!["texture".into()],
            ))
            .unwrap();
        let before = graph.to_json().unwrap();
        let error = bake_subgraph_with(
            &mut graph,
            source,
            &path,
            AssetKind::Mesh,
            &manager,
            |executor| {
                executor.register_kind("ProceduralTexture", |_: &[Value]| {
                    Ok(vec![Value::Texture(Arc::new(texture()))])
                });
            },
        );
        assert!(matches!(
            error,
            Err(BakeError::UnexpectedAssetType {
                expected: AssetKind::Mesh,
                actual: "texture"
            })
        ));
        assert_eq!(graph.to_json().unwrap(), before);
        assert!(!path.exists());
    }

    #[test]
    fn rejects_rewire_type_mismatch_before_evaluating() {
        let path = temp_path("3tex");
        let manager = Arc::new(AssetManager::new());
        let mut graph = Graph::new();
        let source = graph
            .add_node(Node::new(
                "ProceduralTexture",
                vec![],
                vec!["texture".into()],
            ))
            .unwrap();
        let texture_sink = graph
            .add_node(Node::new("TextureSink", vec!["texture".into()], vec![]))
            .unwrap();
        graph
            .connect(Connection {
                source,
                source_port: 0,
                destination: texture_sink,
                destination_port: 0,
            })
            .unwrap();
        let before = graph.to_json().unwrap();
        // Graph connections are type-checked, so a mismatch only arises when the requested
        // baked asset kind differs from the destination port type.
        let result = bake_subgraph_with(
            &mut graph,
            source,
            &path,
            AssetKind::Mesh,
            &manager,
            |executor| {
                executor.register_kind("ProceduralTexture", |_: &[Value]| {
                    Err("kernel must not run after validation failure".into())
                });
            },
        );
        assert!(matches!(
            result,
            Err(BakeError::Graph(GraphError::PortTypeMismatch { .. }))
        ));
        assert!(!path.exists());
        assert_eq!(graph.nodes().count(), 2);
        assert_eq!(graph.to_json().unwrap(), before);
    }

    #[test]
    fn rejects_execution_failure_without_mutating_graph() {
        let path = temp_path("3tex");
        let manager = Arc::new(AssetManager::new());
        let mut graph = Graph::new();
        let source = graph
            .add_node(Node::new(
                "ProceduralTexture",
                vec![],
                vec!["texture".into()],
            ))
            .unwrap();
        let sink = graph
            .add_node(Node::new("TextureSink", vec!["texture".into()], vec![]))
            .unwrap();
        graph
            .connect(Connection {
                source,
                source_port: 0,
                destination: sink,
                destination_port: 0,
            })
            .unwrap();
        let before = graph.to_json().unwrap();
        let result = bake_subgraph_with(
            &mut graph,
            source,
            &path,
            AssetKind::Texture,
            &manager,
            |executor| {
                executor.register_kind("ProceduralTexture", |_: &[Value]| Err("boom".into()));
            },
        );
        assert!(matches!(result, Err(BakeError::Execution(_))));
        assert_eq!(graph.to_json().unwrap(), before);
        assert!(!path.exists());
    }

    #[test]
    fn value_to_json_rejects_inline_assets() {
        let texture_value = Value::Texture(Arc::new(texture()));
        assert!(matches!(
            texture_value.to_json_value(),
            Err(crate::json::JsonError::UnsupportedValue("texture"))
        ));
        let mesh = MeshAsset::new(vec![], vec![]).unwrap();
        let mesh_value = Value::Mesh(Arc::new(mesh));
        assert!(matches!(
            mesh_value.to_json_value(),
            Err(crate::json::JsonError::UnsupportedValue("mesh"))
        ));
    }

    #[test]
    fn bake_config_parses_and_validates() {
        let config = BakeConfig::from_json_str(
            r#"{"version":1,"entries":[{"name":"a","kind":"blob","source":"a.bin"}]}"#,
        )
        .expect("config");
        assert_eq!(config.version, 1);
        assert_eq!(config.entries.len(), 1);
        assert_eq!(config.entries[0].kind, Some(BakeInputKind::Blob));

        let err = BakeConfig::from_json_str(r#"{"version":2,"entries":[]}"#).unwrap_err();
        assert!(matches!(err, BakeConfigError::InvalidConfig(_)));

        let err = BakeConfig::from_json_str(
            r#"{"version":1,"entries":[{"name":"../x","kind":"blob","source":"a.bin"}]}"#,
        )
        .unwrap_err();
        assert!(matches!(err, BakeConfigError::InvalidConfig(_)));

        let err = BakeConfig::from_json_str(
            r#"{"version":1,"entries":[{"name":"a","kind":"blob","source":"a.bin"},{"name":"a","kind":"blob","source":"b.bin"}]}"#,
        )
        .expect("parse ok");
        let report = bake_pack_with_config(
            Path::new("C:/tmp/config.json"),
            &err,
            Path::new("C:/tmp/out.3pak"),
        )
        .unwrap_err();
        assert!(matches!(report, BakeConfigError::DuplicateName(_)));
    }

    #[test]
    fn bake_config_rejects_invalid_shapes_and_values() {
        let nan = BakeConfig::from_json_str(
            r#"{"version":NaN,"entries":[{"name":"a","source":"a.bin"}]}"#,
        );
        assert!(nan.is_err());

        let inf = BakeConfig::from_json_str(
            r#"{"version":1e309,"entries":[{"name":"a","source":"a.bin"}]}"#,
        );
        assert!(inf.is_err());

        let wrong_type = BakeConfig::from_json_str(
            r#"{"version":"1","entries":[{"name":"a","source":"a.bin"}]}"#,
        );
        assert!(matches!(wrong_type, Err(BakeConfigError::InvalidConfig(_))));

        let empty = BakeConfig::from_json_str(r#"{"version":1,"entries":[]}"#);
        assert!(matches!(empty, Err(BakeConfigError::InvalidConfig(_))));

        let bad_kind = BakeConfig::from_json_str(
            r#"{"version":1,"entries":[{"name":"a","kind":"wat","source":"a.bin"}]}"#,
        );
        assert!(matches!(bad_kind, Err(BakeConfigError::InvalidConfig(_))));

        let missing_source =
            BakeConfig::from_json_str(r#"{"version":1,"entries":[{"name":"a","kind":"blob"}]}"#);
        assert!(matches!(
            missing_source,
            Err(BakeConfigError::InvalidConfig(_))
        ));

        let empty_name = BakeConfig::from_json_str(
            r#"{"version":1,"entries":[{"name":"","kind":"blob","source":"a.bin"}]}"#,
        );
        assert!(matches!(empty_name, Err(BakeConfigError::InvalidConfig(_))));

        let bad_source = BakeConfig::from_json_str(
            "{\"version\":1,\"entries\":[{\"name\":\"a\",\"kind\":\"blob\",\"source\":\"bad\\u0000.bin\"}]}",
        );
        assert!(matches!(bad_source, Err(BakeConfigError::InvalidConfig(_))));
    }

    #[test]
    fn bake_pack_reports_missing_source_and_conflicts() {
        let base = std::env::temp_dir().join(format!(
            "threetone-bake-cfg-{}-{}",
            std::process::id(),
            unique_temp_id()
        ));
        fs::create_dir_all(&base).unwrap();
        let config_path = base.join("config.json");
        let out_pack = base.join("out.3pak");

        let missing_cfg = BakeConfig::from_json_str(
            r#"{"version":1,"entries":[{"name":"a","kind":"blob","source":"missing.bin"}]}"#,
        )
        .unwrap();
        let missing = bake_pack_with_config(&config_path, &missing_cfg, &out_pack).unwrap_err();
        assert!(matches!(missing, BakeConfigError::MissingSource { .. }));

        let src = base.join("in.bin");
        fs::write(&src, b"payload").unwrap();
        let conflict_cfg = BakeConfig {
            version: 1,
            entries: vec![BakeEntryConfig {
                name: "a".to_owned(),
                kind: Some(BakeInputKind::Blob),
                source: out_pack.clone(),
            }],
        };
        fs::write(&out_pack, b"").unwrap();
        let conflict = bake_pack_with_config(&config_path, &conflict_cfg, &out_pack).unwrap_err();
        assert!(matches!(conflict, BakeConfigError::InvalidConfig(_)));

        let config_conflict = BakeConfig {
            version: 1,
            entries: vec![BakeEntryConfig {
                name: "a".to_owned(),
                kind: Some(BakeInputKind::Blob),
                source: config_path.clone(),
            }],
        };
        let conflict2 =
            bake_pack_with_config(&config_path, &config_conflict, &out_pack).unwrap_err();
        assert!(matches!(conflict2, BakeConfigError::InvalidConfig(_)));

        let _ = fs::remove_file(&src);
        let _ = fs::remove_file(&out_pack);
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn bake_pack_is_deterministic_and_writes_pack() {
        let base = std::env::temp_dir().join(format!(
            "threetone-bake-det-{}-{}",
            std::process::id(),
            unique_temp_id()
        ));
        fs::create_dir_all(&base).unwrap();
        let mut entries = Vec::new();
        let mut logical = 0usize;
        for index in 0..24usize {
            let name = format!("e{index:02}.bin");
            let source = base.join(&name);
            let mut bytes = Vec::with_capacity(256);
            for j in 0..256usize {
                let value = ((index * 31 + j * 7) & 0xFF) as u8;
                bytes.push(value);
            }
            fs::write(&source, &bytes).unwrap();
            logical += bytes.len();
            entries.push(BakeEntryConfig {
                name: format!("entry/{name}"),
                kind: Some(BakeInputKind::Blob),
                source: PathBuf::from(&name),
            });
        }
        // Deliberately shuffled order to ensure deterministic sort.
        entries.reverse();
        let config = BakeConfig {
            version: 1,
            entries,
        };
        let config_path = base.join("bake.json");
        fs::write(&config_path, "{\"version\":1,\"entries\":[]}").unwrap();
        let out1 = base.join("out1.3pak");
        let out2 = base.join("out2.3pak");

        let report1 = bake_pack_with_config(&config_path, &config, &out1).unwrap();
        let report2 = bake_pack_with_config(&config_path, &config, &out2).unwrap();

        assert_eq!(report1.entry_count, 24);
        assert_eq!(report1.total_logical_bytes, logical);
        assert_eq!(report1.entries.len(), 24);
        assert_eq!(report1.entries, report2.entries);
        let names = report1
            .entries
            .iter()
            .map(|e| e.name.clone())
            .collect::<Vec<_>>();
        let mut sorted = names.clone();
        sorted.sort();
        assert_eq!(names, sorted);
        // benchmark-like deterministic check (no time): same inputs => same bytes.
        let bytes1 = fs::read(&out1).unwrap();
        let bytes2 = fs::read(&out2).unwrap();
        assert_eq!(bytes1, bytes2);
        let reader = crate::pack::PackReader::from_bytes(&bytes1).unwrap();
        assert_eq!(reader.names().count(), 24);

        let _ = fs::remove_dir_all(&base);
    }
}
