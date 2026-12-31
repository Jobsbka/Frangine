//! Graph baking: evaluate an upstream subgraph to a texture or mesh asset, persist it,
//! and replace the subgraph with a single `AssetNode` while preserving downstream edges.
//!
//! Ported from the legacy `core/baking.cpp` pipeline with transactional validation:
//! dependency collection, execution, asset serialization, node rewiring, and cleanup of
//! nodes that are no longer referenced outside the baked subgraph.

use std::collections::BTreeSet;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::assets::{AssetError, AssetManager};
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
/// Graph mutations are transactional: the graph is updated only after the baked asset
/// is written and all rewiring/removal steps succeed. On error, the graph remains
/// unchanged.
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

    match (asset_kind, &result) {
        (AssetKind::Texture, Value::Texture(texture)) => {
            manager.save_texture(asset_path, (**texture).clone())?;
        }
        (AssetKind::Mesh, Value::Mesh(mesh)) => {
            manager.save_mesh(asset_path, (**mesh).clone())?;
        }
        (expected, other) => {
            return Err(BakeError::UnexpectedAssetType {
                expected,
                actual: other.type_name(),
            });
        }
    }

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

    let subgraph_set = subgraph.iter().copied().collect::<BTreeSet<_>>();
    for id in subgraph {
        let used_outside = new_graph.connections().any(|connection| {
            connection.source == id && !subgraph_set.contains(&connection.destination)
        });
        if !used_outside {
            let _ = new_graph.remove_node(id);
        }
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
pub const MAX_BAKE_ENTRIES: usize = 4096;
/// Maximum size of a single source file accepted by CLI bake.
pub const MAX_BAKE_SOURCE_BYTES: usize = 512 * 1024 * 1024;
/// Maximum total logical payload size accepted by CLI bake.
pub const MAX_BAKE_TOTAL_BYTES: usize = 512 * 1024 * 1024;
/// Maximum UTF-8 byte length of a bake entry name.
pub const MAX_BAKE_NAME_BYTES: usize = 1024;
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
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            {
                rounded as u32
            }
        }
        Some(_) => {
            return Err(BakeConfigError::InvalidConfig(
                "version должен быть числом".to_owned(),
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
pub fn bake_pack_from_config(
    config_path: &Path,
    output_pack: &Path,
) -> Result<BakeReport, BakeConfigError> {
    let config_text = fs::read_to_string(config_path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            BakeConfigError::InvalidConfig(format!(
                "файл конфига не найден: {}",
                config_path.display()
            ))
        } else {
            BakeConfigError::Io(error)
        }
    })?;
    let config = BakeConfig::from_json_str(&config_text)?;
    bake_pack_with_config(config_path, &config, output_pack)
}

fn bake_pack_with_config(
    config_path: &Path,
    config: &BakeConfig,
    output_pack: &Path,
) -> Result<BakeReport, BakeConfigError> {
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

    writer.write_to_file(output_pack)?;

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
    writer.add_texture(name, &texture)?;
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
    writer.add_mesh(name, &mesh)?;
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
    writer.add_blob(name, payload)?;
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
    writer.add_blob(name, payload)?;
    Ok(len)
}

fn bake_blob_entry(
    writer: &mut crate::pack::PackWriter,
    source_path: &Path,
    name: &str,
) -> Result<usize, BakeConfigError> {
    let bytes = read_source_bytes(source_path, name)?;
    let len = bytes.len();
    writer.add_blob(name, bytes)?;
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
}
