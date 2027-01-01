//! OGON (Open Graph Object Notation) v1 core for 3Tone.
//!
//! OGON is a graph-oriented text format: nodes (`@Type id [tags] (attrs)`),
//! hyperedges (`# sources type> targets`), bidirectional edges
//! (`left <backward|forward> right`), endpoints with ports/roles
//! (`NodeId:port@role`), typed values (including references and Base64 blobs),
//! document metadata (`#!ogon ...`), data/table blocks, schemas, templates and
//! streaming frames separated by `*||*`.
//!
//! # Contracts and invariants
//!
//! * The module is self-contained and uses only `std` (zero dependencies, safe
//!   Rust, MSRV 1.70, edition 2021).
//! * Every parse entry point is transactional: on `Err` no document is
//!   returned, and a failed top-level statement does not leave a partially
//!   mutated graph. Lenient parsing reports recoverable statement errors and
//!   skips the broken line.
//! * All collection orders that affect serialization are deterministic:
//!   nodes and edges keep document order, attributes/objects/data/tables/
//!   schemas/templates/metadata custom keys are sorted (`BTreeMap`), tags keep
//!   their order.
//! * `OgonDocument::to_ogon`/`OgonGraph` serialization validates structural
//!   invariants (finite floats, valid identifiers/references, edge shapes,
//!   limits) and returns a typed `OgonError` instead of emitting broken text.
//! * Quoted strings always parse as `OgonValue::String`. Bare `BASE64:...`
//!   tokens parse as `OgonValue::Base64`; bare `scheme://...` tokens parse as
//!   `OgonValue::Ref`. Serializer outputs canonical bare tokens for Base64 and
//!   references, so parse -> serialize -> parse is lossless.
//! * `@include` is rejected by default with a typed error. When allowed, paths
//!   are resolved inside a canonical root, reject `..`, absolute/drive paths
//!   and symlink escapes, and are bounded by file/size/depth/cycle limits.
//! * Metadata directives use only the canonical `#!ogon` spelling.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::{Component, Path, PathBuf};

/// Current canonical OGON version string.
pub const OGON_VERSION: &str = "1.0";
/// Streaming frame separator line.
pub const OGON_FRAME_SEPARATOR: &str = "*||*";

// ---------------------------------------------------------------------------
// Limits
// ---------------------------------------------------------------------------

/// Resource limits applied by the OGON parser and serializer.
///
/// All counters use checked arithmetic; overflowing counters return a typed
/// `OgonError::Limit` instead of wrapping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OgonLimits {
    /// Maximum source size in bytes for a single parsed buffer/file.
    pub max_input_bytes: usize,
    /// Maximum lexical token budget per parsed buffer.
    pub max_tokens: usize,
    /// Maximum number of nodes in a document.
    pub max_nodes: usize,
    /// Maximum number of edges in a document.
    pub max_edges: usize,
    /// Maximum number of endpoints in a single edge (both directions).
    pub max_endpoints_per_edge: usize,
    /// Maximum number of tags on a single node or edge.
    pub max_tags_per_item: usize,
    /// Maximum number of attributes on a single node or edge.
    pub max_attributes_per_item: usize,
    /// Maximum nesting depth of arrays/objects/values.
    pub max_depth: usize,
    /// Maximum number of elements in one array/object.
    pub max_container_entries: usize,
    /// Maximum UTF-8 byte length of a string value, tag or quoted key.
    pub max_string_bytes: usize,
    /// Maximum byte length of an identifier token.
    pub max_identifier_bytes: usize,
    /// Maximum Base64 payload size (both encoded token and decoded bytes).
    pub max_base64_bytes: usize,
    /// Maximum number of metadata entries.
    pub max_metadata_entries: usize,
    /// Maximum number of `@data` blocks.
    pub max_data_blocks: usize,
    /// Maximum number of `@table` blocks.
    pub max_tables: usize,
    /// Maximum number of `@template` definitions.
    pub max_templates: usize,
    /// Maximum number of schema definitions in a document.
    pub max_schemas: usize,
    /// Maximum rows in a single table.
    pub max_table_rows: usize,
    /// Maximum columns in a single table.
    pub max_table_columns: usize,
    /// Maximum template/use expansion nesting depth.
    pub max_template_depth: usize,
    /// Maximum byte length of a template definition/rendered body.
    pub max_template_body_bytes: usize,
    /// Maximum nested `@include` depth (root file is depth 0).
    pub max_include_depth: usize,
    /// Maximum total number of included files.
    pub max_include_files: usize,
    /// Maximum byte length of a single included file.
    pub max_include_file_bytes: usize,
    /// Maximum total byte length of all included files.
    pub max_include_total_bytes: usize,
    /// Maximum number of frames returned by `parse_stream`.
    pub max_stream_frames: usize,
}

impl Default for OgonLimits {
    fn default() -> Self {
        Self {
            max_input_bytes: 16 * 1024 * 1024,
            max_tokens: 2_000_000,
            max_nodes: 100_000,
            max_edges: 100_000,
            max_endpoints_per_edge: 1024,
            max_tags_per_item: 1024,
            max_attributes_per_item: 4096,
            max_depth: 64,
            max_container_entries: 1_000_000,
            max_string_bytes: 1024 * 1024,
            max_identifier_bytes: 1024,
            max_base64_bytes: 4 * 1024 * 1024,
            max_metadata_entries: 1024,
            max_data_blocks: 10_000,
            max_tables: 10_000,
            max_templates: 10_000,
            max_schemas: 10_000,
            max_table_rows: 100_000,
            max_table_columns: 1024,
            max_template_depth: 16,
            max_template_body_bytes: 1024 * 1024,
            max_include_depth: 16,
            max_include_files: 64,
            max_include_file_bytes: 4 * 1024 * 1024,
            max_include_total_bytes: 32 * 1024 * 1024,
            max_stream_frames: 100_000,
        }
    }
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Position in an OGON source buffer.
///
/// `line` and `column` are 1-based and count Unicode scalar values; `offset` is
/// the 0-based UTF-8 byte offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OgonPosition {
    /// 1-based line number.
    pub line: usize,
    /// 1-based column number in scalar values.
    pub column: usize,
    /// 0-based byte offset.
    pub offset: usize,
}

impl OgonPosition {
    /// Start position of a source buffer.
    #[must_use]
    pub const fn start() -> Self {
        Self {
            line: 1,
            column: 1,
            offset: 0,
        }
    }
}

impl fmt::Display for OgonPosition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "строка {}, колонка {}, смещение {}",
            self.line, self.column, self.offset
        )
    }
}

/// Categories of resource limits enforced by OGON.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OgonLimitKind {
    /// Input byte size limit.
    InputBytes,
    /// Token budget limit.
    Tokens,
    /// Node count limit.
    Nodes,
    /// Edge count limit.
    Edges,
    /// Endpoints per edge limit.
    Endpoints,
    /// Tags per item limit.
    ItemTags,
    /// Attributes per item limit.
    ItemAttributes,
    /// Value nesting depth limit.
    Depth,
    /// Container element count limit.
    ContainerEntries,
    /// String/byte length limit.
    StringBytes,
    /// Identifier length limit.
    IdentifierBytes,
    /// Base64 size limit.
    Base64Bytes,
    /// Metadata entry count limit.
    MetadataEntries,
    /// Data block count limit.
    DataBlocks,
    /// Table count limit.
    Tables,
    /// Template count limit.
    Templates,
    /// Schema count limit.
    Schemas,
    /// Table rows limit.
    TableRows,
    /// Table columns limit.
    TableColumns,
    /// Template expansion depth limit.
    TemplateDepth,
    /// Template body size limit.
    TemplateBodyBytes,
    /// Include nesting depth limit.
    IncludeDepth,
    /// Included files count limit.
    IncludeFiles,
    /// Included single file size limit.
    IncludeFileBytes,
    /// Included files total size limit.
    IncludeTotalBytes,
    /// Stream frame count limit.
    StreamFrames,
}

impl fmt::Display for OgonLimitKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = match self {
            Self::InputBytes => "размер входных данных",
            Self::Tokens => "бюджет токенов",
            Self::Nodes => "число узлов",
            Self::Edges => "число рёбер",
            Self::Endpoints => "число конечных точек ребра",
            Self::ItemTags => "число тегов",
            Self::ItemAttributes => "число атрибутов",
            Self::Depth => "глубина вложенности",
            Self::ContainerEntries => "число элементов контейнера",
            Self::StringBytes => "длина строки",
            Self::IdentifierBytes => "длина идентификатора",
            Self::Base64Bytes => "размер Base64",
            Self::MetadataEntries => "число записей метаданных",
            Self::DataBlocks => "число блоков @data",
            Self::Tables => "число таблиц",
            Self::Templates => "число шаблонов",
            Self::Schemas => "число схем",
            Self::TableRows => "число строк таблицы",
            Self::TableColumns => "число колонок таблицы",
            Self::TemplateDepth => "глубина раскрытия шаблонов",
            Self::TemplateBodyBytes => "размер тела шаблона",
            Self::IncludeDepth => "глубина включений",
            Self::IncludeFiles => "число включаемых файлов",
            Self::IncludeFileBytes => "размер включаемого файла",
            Self::IncludeTotalBytes => "суммарный размер включений",
            Self::StreamFrames => "число кадров потока",
        };
        f.write_str(text)
    }
}

/// Typed OGON error with Russian `Display` messages and source positions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OgonError {
    /// Lexical or grammatical error.
    Syntax {
        /// Error position.
        position: OgonPosition,
        /// Russian description.
        message: String,
    },
    /// A configured resource limit was exceeded.
    Limit {
        /// Which limit was hit.
        kind: OgonLimitKind,
        /// Position when available.
        position: Option<OgonPosition>,
        /// Russian description.
        message: String,
    },
    /// Node id is not unique in the document graph.
    DuplicateNode {
        /// Duplicated node id.
        id: String,
        /// Position when available.
        position: Option<OgonPosition>,
    },
    /// Attribute/object key repeated in one attribute list/object.
    DuplicateAttribute {
        /// Duplicated key.
        key: String,
        /// Error position.
        position: OgonPosition,
    },
    /// Metadata key was specified more than once.
    DuplicateMetadata {
        /// Duplicated metadata key.
        key: String,
        /// Error position.
        position: OgonPosition,
    },
    /// Named data block/table/template/schema repeated.
    DuplicateItem {
        /// Item kind in Russian (for example `"блок данных"`).
        kind: &'static str,
        /// Duplicated name.
        name: String,
        /// Position when available.
        position: Option<OgonPosition>,
    },
    /// Malformed or invalid value.
    InvalidValue {
        /// Error position.
        position: OgonPosition,
        /// Russian description.
        message: String,
    },
    /// Invalid or unsupported reference URI.
    InvalidReference {
        /// Error position.
        position: OgonPosition,
        /// Offending reference text.
        reference: String,
        /// Russian description.
        message: String,
    },
    /// Invalid Base64 token.
    Base64 {
        /// Error position.
        position: OgonPosition,
        /// Russian description.
        message: String,
    },
    /// Document requested an OGON version other than supported v1.
    UnsupportedVersion {
        /// Error position.
        position: OgonPosition,
        /// Requested version text.
        version: String,
    },
    /// `@include` encountered while the include policy is `Reject`.
    IncludeNotAllowed {
        /// Requested include path.
        path: String,
        /// Error position.
        position: OgonPosition,
    },
    /// Unsafe include path (traversal, absolute path, escape from root).
    IncludeUnsafe {
        /// Requested include path.
        path: String,
        /// Error position.
        position: OgonPosition,
        /// Russian reason.
        reason: String,
    },
    /// I/O or UTF-8 error while reading an included file.
    IncludeIo {
        /// Requested include path.
        path: String,
        /// Error position.
        position: OgonPosition,
        /// Russian description.
        message: String,
    },
    /// Include cycle detected.
    IncludeCycle {
        /// Resolved path that closes the cycle.
        path: String,
        /// Error position.
        position: OgonPosition,
    },
    /// I/O error on the root file.
    Io {
        /// Path text.
        path: String,
        /// Russian description.
        message: String,
    },
    /// Schema syntax or validation error.
    Schema {
        /// Position when available.
        position: Option<OgonPosition>,
        /// Russian description.
        message: String,
    },
    /// Template definition/instantiation error.
    Template {
        /// Position when available.
        position: Option<OgonPosition>,
        /// Russian description.
        message: String,
    },
    /// Serializer rejected an invalid model value.
    Serialize {
        /// Russian description.
        message: String,
    },
    /// Programmatic graph/document invariant violation.
    Graph {
        /// Russian description.
        message: String,
    },
    /// Error inside a streaming frame.
    Stream {
        /// Zero-based frame index.
        frame_index: usize,
        /// Underlying parse error.
        source: Box<OgonError>,
    },
}

impl OgonError {
    /// Returns the source position attached to the error when available.
    #[must_use]
    pub fn position(&self) -> Option<OgonPosition> {
        match self {
            Self::Syntax { position, .. }
            | Self::DuplicateAttribute { position, .. }
            | Self::DuplicateMetadata { position, .. }
            | Self::InvalidValue { position, .. }
            | Self::InvalidReference { position, .. }
            | Self::Base64 { position, .. }
            | Self::UnsupportedVersion { position, .. }
            | Self::IncludeNotAllowed { position, .. }
            | Self::IncludeUnsafe { position, .. }
            | Self::IncludeIo { position, .. }
            | Self::IncludeCycle { position, .. } => Some(*position),
            Self::Limit { position, .. }
            | Self::DuplicateNode { position, .. }
            | Self::DuplicateItem { position, .. }
            | Self::Schema { position, .. }
            | Self::Template { position, .. } => *position,
            Self::Stream { source, .. } => source.position(),
            Self::Io { .. } | Self::Serialize { .. } | Self::Graph { .. } => None,
        }
    }
}

fn write_prefixed(
    f: &mut fmt::Formatter<'_>,
    prefix: &str,
    position: Option<OgonPosition>,
    message: &str,
) -> fmt::Result {
    match position {
        Some(pos) => write!(f, "{prefix} ({pos}): {message}"),
        None => write!(f, "{prefix}: {message}"),
    }
}

impl fmt::Display for OgonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Syntax { position, message } => {
                write!(f, "Ошибка синтаксиса OGON ({position}): {message}")
            }
            Self::Limit {
                kind,
                position,
                message,
            } => {
                let prefix = format!("Превышен лимит OGON «{kind}»");
                write_prefixed(f, &prefix, *position, message)
            }
            Self::DuplicateNode { id, position } => write_prefixed(
                f,
                "Ошибка графа OGON",
                *position,
                &format!("узел с идентификатором «{id}» уже объявлен"),
            ),
            Self::DuplicateAttribute { key, position } => {
                write!(f, "Ошибка атрибутов OGON ({position}): ключ «{key}» повторяется")
            }
            Self::DuplicateMetadata { key, position } => {
                write!(f, "Ошибка метаданных OGON ({position}): ключ «{key}» повторяется")
            }
            Self::DuplicateItem {
                kind,
                name,
                position,
            } => write_prefixed(
                f,
                "Ошибка OGON",
                *position,
                &format!("{kind} «{name}» уже объявлен"),
            ),
            Self::InvalidValue { position, message } => {
                write!(f, "Ошибка значения OGON ({position}): {message}")
            }
            Self::InvalidReference {
                position,
                reference,
                message,
            } => write!(
                f,
                "Ошибка ссылки OGON ({position}) для «{reference}»: {message}"
            ),
            Self::Base64 { position, message } => {
                write!(f, "Ошибка Base64 OGON ({position}): {message}")
            }
            Self::UnsupportedVersion {
                position,
                version,
            } => write!(
                f,
                "Неподдерживаемая версия OGON ({position}): «{version}» (поддерживается v1)"
            ),
            Self::IncludeNotAllowed { path, position } => write!(
                f,
                "Включение OGON запрещено ({position}): @include «{path}» требует разрешённого корня"
            ),
            Self::IncludeUnsafe {
                path,
                position,
                reason,
            } => write!(
                f,
                "Небезопасное включение OGON ({position}): путь «{path}» отклонён: {reason}"
            ),
            Self::IncludeIo {
                path,
                position,
                message,
            } => write!(
                f,
                "Ошибка чтения включения OGON ({position}): «{path}»: {message}"
            ),
            Self::IncludeCycle { path, position } => write!(
                f,
                "Циклическое включение OGON ({position}): «{path}» уже включён"
            ),
            Self::Io { path, message } => {
                write!(f, "Ошибка ввода-вывода OGON для «{path}»: {message}")
            }
            Self::Schema { position, message } => write_prefixed(f, "Ошибка схемы OGON", *position, message),
            Self::Template { position, message } => {
                write_prefixed(f, "Ошибка шаблона OGON", *position, message)
            }
            Self::Serialize { message } => {
                write!(f, "Ошибка сериализации OGON: {message}")
            }
            Self::Graph { message } => write!(f, "Ошибка модели OGON: {message}"),
            Self::Stream {
                frame_index,
                source,
            } => write!(f, "Ошибка потока OGON в кадре {frame_index}: {source}"),
        }
    }
}

impl Error for OgonError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Stream { source, .. } => Some(source.as_ref()),
            _ => None,
        }
    }
}

fn syntax_error(position: OgonPosition, message: impl Into<String>) -> OgonError {
    OgonError::Syntax {
        position,
        message: message.into(),
    }
}

fn limit_error(
    kind: OgonLimitKind,
    position: Option<OgonPosition>,
    message: impl Into<String>,
) -> OgonError {
    OgonError::Limit {
        kind,
        position,
        message: message.into(),
    }
}

// ---------------------------------------------------------------------------
// Values and model
// ---------------------------------------------------------------------------

/// OGON value literal.
#[derive(Debug, Clone, PartialEq)]
pub enum OgonValue {
    /// `null`.
    Null,
    /// Boolean literal.
    Bool(bool),
    /// Signed 64-bit integer.
    Int(i64),
    /// Finite IEEE-754 double. Non-finite values are rejected by the serializer.
    Float(f64),
    /// UTF-8 string.
    String(String),
    /// Bare resource reference (`ref://`, `asset://`, ...).
    Ref(String),
    /// Binary blob encoded in OGON as bare `BASE64:...`.
    Base64(Vec<u8>),
    /// Ordered array (`[...]` or tuple `(...)`).
    Array(Vec<OgonValue>),
    /// Deterministically sorted object (`{key=value, ...}`).
    Object(BTreeMap<String, OgonValue>),
}

impl OgonValue {
    /// Human-readable type name.
    #[must_use]
    pub fn type_name(&self) -> &'static str {
        match self {
            Self::Null => "null",
            Self::Bool(_) => "bool",
            Self::Int(_) => "int",
            Self::Float(_) => "float",
            Self::String(_) => "string",
            Self::Ref(_) => "ref",
            Self::Base64(_) => "base64",
            Self::Array(_) => "array",
            Self::Object(_) => "object",
        }
    }

    /// Returns true for `Null`.
    #[must_use]
    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }

    /// Get the inner object map when this is `Object`.
    #[must_use]
    pub fn as_object(&self) -> Option<&BTreeMap<String, OgonValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    /// Get the inner array slice when this is `Array`.
    #[must_use]
    pub fn as_array(&self) -> Option<&[OgonValue]> {
        match self {
            Self::Array(items) => Some(items),
            _ => None,
        }
    }

    /// Get the string slice when this is `String`.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(text) => Some(text),
            _ => None,
        }
    }

    /// Get the integer when this is `Int`.
    #[must_use]
    pub fn as_int(&self) -> Option<i64> {
        match self {
            Self::Int(value) => Some(*value),
            _ => None,
        }
    }

    /// Get the float when this is `Float`.
    #[must_use]
    pub fn as_float(&self) -> Option<f64> {
        match self {
            Self::Float(value) => Some(*value),
            _ => None,
        }
    }

    /// Get the boolean when this is `Bool`.
    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(value) => Some(*value),
            _ => None,
        }
    }

    /// Get the reference URI when this is `Ref`.
    #[must_use]
    pub fn as_ref_uri(&self) -> Option<&str> {
        match self {
            Self::Ref(uri) => Some(uri),
            _ => None,
        }
    }

    /// Get binary bytes when this is `Base64`.
    #[must_use]
    pub fn as_base64(&self) -> Option<&[u8]> {
        match self {
            Self::Base64(bytes) => Some(bytes),
            _ => None,
        }
    }

    /// Look up an object entry.
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&OgonValue> {
        match self {
            Self::Object(map) => map.get(key),
            _ => None,
        }
    }

    /// Look up an array element by index.
    #[must_use]
    pub fn get_index(&self, index: usize) -> Option<&OgonValue> {
        match self {
            Self::Array(items) => items.get(index),
            _ => None,
        }
    }

    /// Serialize this value to a canonical OGON literal using default limits.
    pub fn to_ogon_string(&self) -> Result<String, OgonError> {
        let limits = OgonLimits::default();
        let mut out = String::new();
        write_value(self, &mut out, &limits, 0)?;
        Ok(out)
    }
}

impl From<bool> for OgonValue {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

impl From<i64> for OgonValue {
    fn from(value: i64) -> Self {
        Self::Int(value)
    }
}

impl From<&str> for OgonValue {
    fn from(value: &str) -> Self {
        Self::String(value.to_owned())
    }
}

impl From<String> for OgonValue {
    fn from(value: String) -> Self {
        Self::String(value)
    }
}

/// Endpoint role in a hyperedge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OgonRole {
    /// Input role (`in`).
    In,
    /// Output role (`out`).
    Out,
    /// Bidirectional role (`inout`).
    InOut,
    /// Custom user role (serialized as `@name`).
    Custom(String),
}

impl OgonRole {
    /// Parse a role identifier.
    #[must_use]
    pub fn from_name(name: &str) -> Self {
        match name {
            "in" => Self::In,
            "out" => Self::Out,
            "inout" => Self::InOut,
            other => Self::Custom(other.to_owned()),
        }
    }

    /// Canonical role token.
    #[must_use]
    pub fn as_str(&self) -> &str {
        match self {
            Self::In => "in",
            Self::Out => "out",
            Self::InOut => "inout",
            Self::Custom(name) => name.as_str(),
        }
    }
}

/// Hyperedge endpoint: node reference, port and role.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OgonEndpoint {
    /// Target node id.
    pub node_id: String,
    /// Non-negative port number (0 when omitted).
    pub port: u32,
    /// Endpoint role.
    pub role: OgonRole,
}

impl OgonEndpoint {
    /// Construct a new endpoint.
    #[must_use]
    pub fn new(node_id: impl Into<String>, port: u32, role: OgonRole) -> Self {
        Self {
            node_id: node_id.into(),
            port,
            role,
        }
    }
}

/// Graph node.
#[derive(Debug, Clone, PartialEq)]
pub struct OgonNode {
    /// Node type name (for example `Constant`).
    pub type_name: String,
    /// Unique node identifier inside the graph.
    pub id: String,
    /// Ordered node tags.
    pub tags: Vec<String>,
    /// Sorted node attributes/annotations.
    pub attributes: BTreeMap<String, OgonValue>,
}

impl OgonNode {
    /// Create a node with no tags or attributes.
    #[must_use]
    pub fn new(type_name: impl Into<String>, id: impl Into<String>) -> Self {
        Self {
            type_name: type_name.into(),
            id: id.into(),
            tags: Vec::new(),
            attributes: BTreeMap::new(),
        }
    }

    /// Builder helper: append a tag.
    #[must_use]
    pub fn with_tag(mut self, tag: impl Into<String>) -> Self {
        self.tags.push(tag.into());
        self
    }

    /// Builder helper: insert an attribute.
    #[must_use]
    pub fn with_attribute(mut self, key: impl Into<String>, value: OgonValue) -> Self {
        self.attributes.insert(key.into(), value);
        self
    }

    /// Look up an attribute.
    #[must_use]
    pub fn get_attribute(&self, key: &str) -> Option<&OgonValue> {
        self.attributes.get(key)
    }
}

/// Hyperedge, either directed or bidirectional.
///
/// For a directed edge `forward_endpoints` contains sources followed by targets
/// and `backward_type`/`backward_endpoints` must be empty. For a bidirectional
/// edge `forward_endpoints` describes left -> right and `backward_endpoints`
/// describes right -> left.
#[derive(Debug, Clone, PartialEq)]
pub struct OgonEdge {
    /// Whether the edge is bidirectional.
    pub bidirectional: bool,
    /// Forward direction type (left to right), empty when untyped.
    pub forward_type: String,
    /// Backward direction type (right to left), empty for directed edges.
    pub backward_type: String,
    /// Forward endpoints (sources then targets for directed edges).
    pub forward_endpoints: Vec<OgonEndpoint>,
    /// Backward endpoints (right out endpoints then left in endpoints).
    pub backward_endpoints: Vec<OgonEndpoint>,
    /// Sorted edge attributes.
    pub attributes: BTreeMap<String, OgonValue>,
    /// Ordered edge tags.
    pub tags: Vec<String>,
}

impl OgonEdge {
    /// Construct a directed edge, assigning `out` to sources and `in` to targets.
    #[must_use]
    pub fn directed(
        forward_type: impl Into<String>,
        sources: Vec<OgonEndpoint>,
        targets: Vec<OgonEndpoint>,
    ) -> Self {
        let mut endpoints = Vec::with_capacity(sources.len().saturating_add(targets.len()));
        for mut endpoint in sources {
            endpoint.role = OgonRole::Out;
            endpoints.push(endpoint);
        }
        for mut endpoint in targets {
            endpoint.role = OgonRole::In;
            endpoints.push(endpoint);
        }
        Self {
            bidirectional: false,
            forward_type: forward_type.into(),
            backward_type: String::new(),
            forward_endpoints: endpoints,
            backward_endpoints: Vec::new(),
            attributes: BTreeMap::new(),
            tags: Vec::new(),
        }
    }

    /// Construct a symmetric bidirectional edge from left/right endpoints.
    #[must_use]
    pub fn bidirectional(
        backward_type: impl Into<String>,
        forward_type: impl Into<String>,
        left: Vec<OgonEndpoint>,
        right: Vec<OgonEndpoint>,
    ) -> Self {
        let mut forward = Vec::with_capacity(left.len().saturating_add(right.len()));
        for mut endpoint in left.clone() {
            endpoint.role = OgonRole::Out;
            forward.push(endpoint);
        }
        for mut endpoint in right.clone() {
            endpoint.role = OgonRole::In;
            forward.push(endpoint);
        }
        let mut backward = Vec::with_capacity(right.len().saturating_add(left.len()));
        for mut endpoint in right {
            endpoint.role = OgonRole::Out;
            backward.push(endpoint);
        }
        for mut endpoint in left {
            endpoint.role = OgonRole::In;
            backward.push(endpoint);
        }
        Self {
            bidirectional: true,
            forward_type: forward_type.into(),
            backward_type: backward_type.into(),
            forward_endpoints: forward,
            backward_endpoints: backward,
            attributes: BTreeMap::new(),
            tags: Vec::new(),
        }
    }

    /// Builder helper: insert an edge attribute.
    #[must_use]
    pub fn with_attribute(mut self, key: impl Into<String>, value: OgonValue) -> Self {
        self.attributes.insert(key.into(), value);
        self
    }

    /// Builder helper: append a tag.
    #[must_use]
    pub fn with_tag(mut self, tag: impl Into<String>) -> Self {
        self.tags.push(tag.into());
        self
    }

    /// Look up an edge attribute.
    #[must_use]
    pub fn get_attribute(&self, key: &str) -> Option<&OgonValue> {
        self.attributes.get(key)
    }
}

/// Document metadata extracted from `#!ogon`/`#!` directives.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct OgonMetadata {
    /// Declared OGON version (validated as major version 1).
    pub version: Option<String>,
    /// Document author.
    pub author: Option<String>,
    /// Human-readable document description.
    pub description: Option<String>,
    /// Custom metadata entries, sorted by key.
    pub custom: BTreeMap<String, String>,
}

impl OgonMetadata {
    /// Look up any metadata key (`version`, `author`, `description` or custom).
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&str> {
        match key {
            "version" => self.version.as_deref(),
            "author" => self.author.as_deref(),
            "description" => self.description.as_deref(),
            other => self.custom.get(other).map(String::as_str),
        }
    }

    /// Number of metadata entries.
    #[must_use]
    pub fn len(&self) -> usize {
        let mut count = self.custom.len();
        if self.version.is_some() {
            count = count.saturating_add(1);
        }
        if self.author.is_some() {
            count = count.saturating_add(1);
        }
        if self.description.is_some() {
            count = count.saturating_add(1);
        }
        count
    }

    /// True when there is no metadata.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// `@data` block payload. The stored value is always `OgonValue::Object`.
#[derive(Debug, Clone, PartialEq)]
pub struct OgonDataBlock {
    /// Block name.
    pub name: String,
    /// Block object value.
    pub value: OgonValue,
}

/// `@table` block.
#[derive(Debug, Clone, PartialEq)]
pub struct OgonTable {
    /// Table name.
    pub name: String,
    /// Column names.
    pub columns: Vec<String>,
    /// Rows; each row has exactly `columns.len()` values.
    pub rows: Vec<Vec<OgonValue>>,
}

/// `@template` definition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OgonTemplate {
    /// Template name.
    pub name: String,
    /// Unique parameter names.
    pub params: Vec<String>,
    /// Raw body between the outer braces.
    pub body: String,
}

impl OgonTemplate {
    /// Render a template body with `{{param}}` substitution.
    ///
    /// Placeholders inside a string literal substitute escaped string content
    /// without adding quotes; placeholders outside string literals substitute a
    /// full OGON literal. Missing, unknown or malformed placeholders produce a
    /// typed `OgonError::Template`.
    pub fn render(&self, args: &BTreeMap<String, OgonValue>) -> Result<String, OgonError> {
        self.render_at(args, &OgonLimits::default(), None)
    }

    fn render_at(
        &self,
        args: &BTreeMap<String, OgonValue>,
        limits: &OgonLimits,
        position: Option<OgonPosition>,
    ) -> Result<String, OgonError> {
        for key in args.keys() {
            if !self.params.iter().any(|param| param == key) {
                return Err(OgonError::Template {
                    position,
                    message: format!("шаблон «{}» не имеет параметра «{key}»", self.name),
                });
            }
        }
        let mut rendered = String::new();
        let mut index = 0usize;
        let mut in_string = false;
        let bytes = self.body.as_bytes();
        while index < bytes.len() {
            let rest = self.body.get(index..).unwrap_or("");
            let Some(ch) = rest.chars().next() else {
                break;
            };
            if in_string && ch == '\\' {
                if rendered.len() >= limits.max_template_body_bytes {
                    return Err(limit_error(
                        OgonLimitKind::TemplateBodyBytes,
                        position,
                        "превышен размер результата шаблона",
                    ));
                }
                rendered.push(ch);
                index += ch.len_utf8();
                if let Some(next_rest) = self.body.get(index..) {
                    if let Some(next) = next_rest.chars().next() {
                        rendered.push(next);
                        index += next.len_utf8();
                    }
                }
                continue;
            }
            if ch == '"' {
                in_string = !in_string;
                rendered.push(ch);
                index += ch.len_utf8();
                continue;
            }
            if ch == '{' && bytes.get(index + 1) == Some(&b'{') {
                let (replacement, next_index) =
                    self.render_placeholder(index, in_string, args, limits, position)?;
                if rendered.len().saturating_add(replacement.len()) > limits.max_template_body_bytes
                {
                    return Err(limit_error(
                        OgonLimitKind::TemplateBodyBytes,
                        position,
                        "превышен размер результата шаблона",
                    ));
                }
                rendered.push_str(&replacement);
                index = next_index;
                continue;
            }
            if rendered.len().saturating_add(ch.len_utf8()) > limits.max_template_body_bytes {
                return Err(limit_error(
                    OgonLimitKind::TemplateBodyBytes,
                    position,
                    "превышен размер результата шаблона",
                ));
            }
            rendered.push(ch);
            index += ch.len_utf8();
        }
        Ok(rendered)
    }

    fn render_placeholder(
        &self,
        placeholder_start: usize,
        in_string: bool,
        args: &BTreeMap<String, OgonValue>,
        limits: &OgonLimits,
        position: Option<OgonPosition>,
    ) -> Result<(String, usize), OgonError> {
        let after_open = placeholder_start + 2;
        let found = match self.body.get(after_open..) {
            Some(tail) => tail.find("}}").map(|offset| after_open + offset),
            None => None,
        };
        let Some(close) = found else {
            return Err(OgonError::Template {
                position,
                message: format!(
                    "незакрытая подстановка шаблона «{}» со смещения {placeholder_start}",
                    self.name
                ),
            });
        };
        let raw_name = self.body.get(after_open..close).unwrap_or("").trim();
        if !is_identifier(raw_name) || raw_name.len() > limits.max_identifier_bytes {
            return Err(OgonError::Template {
                position,
                message: format!("некорректное имя параметра шаблона «{raw_name}»"),
            });
        }
        if !self.params.iter().any(|param| param == raw_name) {
            return Err(OgonError::Template {
                position,
                message: format!("шаблон «{}» не имеет параметра «{raw_name}»", self.name),
            });
        }
        let Some(value) = args.get(raw_name) else {
            return Err(OgonError::Template {
                position,
                message: format!("для шаблона «{}» не задан параметр «{raw_name}»", self.name),
            });
        };
        let replacement = if in_string {
            match value {
                OgonValue::String(text) => escape_string_content(text),
                other => escape_string_content(&serialize_value_with_limits(other, limits)?),
            }
        } else {
            serialize_value_with_limits(value, limits)?
        };
        Ok((replacement, close + 2))
    }
}

/// Attribute type accepted by OGON Schema.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OgonSchemaType {
    /// Integer.
    Int,
    /// Floating point (also accepts integer literals during validation).
    Float,
    /// Boolean.
    Bool,
    /// String.
    String,
    /// Reference URI.
    Ref,
    /// Array.
    Array,
    /// Object.
    Object,
    /// Binary/Base64.
    Binary,
    /// Any value.
    Any,
}

impl OgonSchemaType {
    fn from_name(name: &str) -> Option<Self> {
        match name {
            "int" => Some(Self::Int),
            "float" | "double" => Some(Self::Float),
            "bool" => Some(Self::Bool),
            "string" => Some(Self::String),
            "ref" => Some(Self::Ref),
            "array" => Some(Self::Array),
            "object" => Some(Self::Object),
            "binary" | "base64" => Some(Self::Binary),
            "any" => Some(Self::Any),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Int => "int",
            Self::Float => "float",
            Self::Bool => "bool",
            Self::String => "string",
            Self::Ref => "ref",
            Self::Array => "array",
            Self::Object => "object",
            Self::Binary => "binary",
            Self::Any => "any",
        }
    }

    fn matches(self, value: &OgonValue) -> bool {
        match self {
            Self::Any => true,
            Self::Int => matches!(value, OgonValue::Int(_)),
            Self::Float => matches!(value, OgonValue::Float(_) | OgonValue::Int(_)),
            Self::Bool => matches!(value, OgonValue::Bool(_)),
            Self::String => matches!(value, OgonValue::String(_)),
            Self::Ref => matches!(value, OgonValue::Ref(_)),
            Self::Array => matches!(value, OgonValue::Array(_)),
            Self::Object => matches!(value, OgonValue::Object(_)),
            Self::Binary => matches!(value, OgonValue::Base64(_)),
        }
    }
}

/// One attribute declaration in a schema.
#[derive(Debug, Clone, PartialEq)]
pub struct OgonSchemaAttr {
    /// Attribute name.
    pub name: String,
    /// Expected value type.
    pub ty: OgonSchemaType,
    /// Whether the attribute must be present.
    pub required: bool,
    /// Optional default value (validated against `ty`).
    pub default: Option<OgonValue>,
}

/// Node schema definition.
#[derive(Debug, Clone, PartialEq)]
pub struct OgonNodeSchema {
    /// Node type name.
    pub type_name: String,
    /// Declared attributes.
    pub attributes: Vec<OgonSchemaAttr>,
}

/// Edge schema definition. Matches `forward_type` (and `backward_type` for
/// bidirectional edges) and validates edge attributes.
#[derive(Debug, Clone, PartialEq)]
pub struct OgonEdgeSchema {
    /// Edge type name.
    pub type_name: String,
    /// Declared attributes.
    pub attributes: Vec<OgonSchemaAttr>,
}

/// Deterministically sorted collection of node and edge schemas.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct OgonSchemaRegistry {
    /// Node schemas keyed by node type.
    pub nodes: BTreeMap<String, OgonNodeSchema>,
    /// Edge schemas keyed by edge type.
    pub edges: BTreeMap<String, OgonEdgeSchema>,
}

impl OgonSchemaRegistry {
    /// Number of registered schemas.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len().saturating_add(self.edges.len())
    }

    /// True when no schemas are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty() && self.edges.is_empty()
    }

    /// Validate a document against all matching registered schemas.
    ///
    /// Unknown node/edge types without schemas are allowed. Missing required
    /// attributes and attribute type mismatches return `OgonError::Schema`.
    pub fn validate_document(&self, document: &OgonDocument) -> Result<(), OgonError> {
        for node in &document.graph.nodes {
            if let Some(schema) = self.nodes.get(&node.type_name) {
                validate_schema_attrs(
                    &node.attributes,
                    &schema.attributes,
                    &format!("узел «{}» типа «{}»", node.id, node.type_name),
                )?;
            }
        }
        for edge in &document.graph.edges {
            if let Some(schema) = self.edges.get(&edge.forward_type) {
                validate_schema_attrs(
                    &edge.attributes,
                    &schema.attributes,
                    &format!("ребро типа «{}»", edge.forward_type),
                )?;
            }
            if edge.bidirectional
                && edge.backward_type != edge.forward_type
                && !edge.backward_type.is_empty()
            {
                if let Some(schema) = self.edges.get(&edge.backward_type) {
                    validate_schema_attrs(
                        &edge.attributes,
                        &schema.attributes,
                        &format!("обратное ребро типа «{}»", edge.backward_type),
                    )?;
                }
            }
        }
        Ok(())
    }
}

fn validate_schema_attrs(
    attributes: &BTreeMap<String, OgonValue>,
    schema_attrs: &[OgonSchemaAttr],
    subject: &str,
) -> Result<(), OgonError> {
    for attr in schema_attrs {
        match attributes.get(&attr.name) {
            Some(value) if attr.ty.matches(value) => {}
            Some(value) => {
                return Err(OgonError::Schema {
                    position: None,
                    message: format!(
                        "{subject}: атрибут «{}» имеет тип {}, ожидался {}",
                        attr.name,
                        value.type_name(),
                        attr.ty.as_str()
                    ),
                });
            }
            None if attr.required => {
                return Err(OgonError::Schema {
                    position: None,
                    message: format!(
                        "{subject}: отсутствует обязательный атрибут «{}»",
                        attr.name
                    ),
                });
            }
            None => {}
        }
    }
    Ok(())
}

/// Root OGON document.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct OgonDocument {
    /// Document metadata.
    pub metadata: OgonMetadata,
    /// Graph content (nodes, edges, data blocks, tables, templates).
    pub graph: OgonGraph,
    /// Document schemas.
    pub schemas: OgonSchemaRegistry,
}

/// OGON graph content.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct OgonGraph {
    /// Nodes in document order.
    pub nodes: Vec<OgonNode>,
    /// Hyperedges in document order.
    pub edges: Vec<OgonEdge>,
    /// `@data` blocks keyed by name.
    pub data_blocks: BTreeMap<String, OgonValue>,
    /// `@table` blocks keyed by name.
    pub tables: BTreeMap<String, OgonTable>,
    /// `@template` definitions keyed by name.
    pub templates: BTreeMap<String, OgonTemplate>,
}

/// Policy for resolving `@include` directives.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum OgonIncludePolicy {
    /// Reject any `@include` with `OgonError::IncludeNotAllowed`.
    #[default]
    Reject,
    /// Allow includes strictly inside `root`.
    Allow {
        /// Canonical include root directory.
        root: PathBuf,
    },
}

/// Parser options.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OgonParseOptions {
    /// Resource limits.
    pub limits: OgonLimits,
    /// Include policy (rejected by default).
    pub include_policy: OgonIncludePolicy,
    /// If true, validate that every edge endpoint refers to an existing node.
    pub validate_references: bool,
}

impl Default for OgonParseOptions {
    fn default() -> Self {
        Self {
            limits: OgonLimits::default(),
            include_policy: OgonIncludePolicy::Reject,
            validate_references: false,
        }
    }
}

impl OgonParseOptions {
    /// Set a custom include root.
    #[must_use]
    pub fn with_include_root(mut self, root: impl Into<PathBuf>) -> Self {
        self.include_policy = OgonIncludePolicy::Allow { root: root.into() };
        self
    }

    /// Replace resource limits.
    #[must_use]
    pub fn with_limits(mut self, limits: OgonLimits) -> Self {
        self.limits = limits;
        self
    }
}

/// Result of lenient parsing: document plus recoverable statement errors.
#[derive(Debug, Clone, PartialEq)]
pub struct OgonParseResult {
    /// Parsed document fragment.
    pub document: OgonDocument,
    /// Recoverable errors for skipped statements.
    pub errors: Vec<OgonError>,
}

/// Reference resolver used by `resolve_references`.
pub trait OgonResolver {
    /// Resolve a reference URI; `None` keeps the reference unchanged.
    fn resolve(&self, uri: &str) -> Option<OgonValue>;
}

/// Future JSON adapter contract.
///
/// The crate's strict `json` module can implement this trait to convert
/// `OgonValue`/graph trees without adding dependencies to `ogon.rs`.
pub trait OgonJsonBridge {
    /// External JSON-like value type.
    type JsonValue;
    /// Conversion error type.
    type Error;

    /// Convert an OGON value into the external JSON-like representation.
    fn value_to_json(&self, value: &OgonValue) -> Result<Self::JsonValue, Self::Error>;

    /// Convert an external JSON-like value into an OGON value.
    fn json_to_value(&self, json: &Self::JsonValue) -> Result<OgonValue, Self::Error>;
}

impl OgonGraph {
    /// Empty graph.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Find a node by id.
    #[must_use]
    pub fn node_by_id(&self, id: &str) -> Option<&OgonNode> {
        self.nodes.iter().find(|node| node.id == id)
    }

    /// Append a node, rejecting empty identifiers and duplicates.
    pub fn add_node(&mut self, node: OgonNode) -> Result<(), OgonError> {
        if node.id.is_empty() {
            return Err(OgonError::Graph {
                message: "идентификатор узла не может быть пустым".to_owned(),
            });
        }
        if self.nodes.iter().any(|existing| existing.id == node.id) {
            return Err(OgonError::DuplicateNode {
                id: node.id,
                position: None,
            });
        }
        self.nodes.push(node);
        Ok(())
    }

    /// Append an edge.
    pub fn add_edge(&mut self, edge: OgonEdge) -> Result<(), OgonError> {
        if edge.forward_endpoints.is_empty() {
            return Err(OgonError::Graph {
                message: "ребро должно содержать хотя бы одну конечную точку".to_owned(),
            });
        }
        self.edges.push(edge);
        Ok(())
    }

    /// Insert a `@data` block, requiring an object value and unique name.
    pub fn insert_data_block(
        &mut self,
        name: impl Into<String>,
        value: OgonValue,
    ) -> Result<(), OgonError> {
        let name = name.into();
        if !matches!(value, OgonValue::Object(_)) {
            return Err(OgonError::Graph {
                message: format!("блок @data «{name}» должен содержать объект"),
            });
        }
        if self.data_blocks.contains_key(&name) {
            return Err(OgonError::DuplicateItem {
                kind: "блок данных",
                name,
                position: None,
            });
        }
        self.data_blocks.insert(name, value);
        Ok(())
    }

    /// Insert a table, rejecting duplicate names.
    pub fn insert_table(&mut self, table: OgonTable) -> Result<(), OgonError> {
        if self.tables.contains_key(&table.name) {
            return Err(OgonError::DuplicateItem {
                kind: "таблица",
                name: table.name,
                position: None,
            });
        }
        self.tables.insert(table.name.clone(), table);
        Ok(())
    }

    /// Insert a template, rejecting duplicate names.
    pub fn insert_template(&mut self, template: OgonTemplate) -> Result<(), OgonError> {
        if self.templates.contains_key(&template.name) {
            return Err(OgonError::DuplicateItem {
                kind: "шаблон",
                name: template.name,
                position: None,
            });
        }
        self.templates.insert(template.name.clone(), template);
        Ok(())
    }

    /// Validate that all edge endpoints reference existing nodes.
    pub fn validate_references(&self) -> Result<(), OgonError> {
        for edge in &self.edges {
            for endpoint in edge
                .forward_endpoints
                .iter()
                .chain(edge.backward_endpoints.iter())
            {
                if self.node_by_id(&endpoint.node_id).is_none() {
                    return Err(OgonError::Graph {
                        message: format!(
                            "ребро ссылается на несуществующий узел «{}»",
                            endpoint.node_id
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    /// Resolve `Ref` values in node/edge attributes and data blocks in place.
    ///
    /// Returns the number of replaced values. Nested arrays/objects are visited.
    pub fn resolve_references(&mut self, resolver: &dyn OgonResolver) -> usize {
        let mut count = 0usize;
        for node in &mut self.nodes {
            for value in node.attributes.values_mut() {
                count = count.saturating_add(resolve_value(value, resolver));
            }
        }
        for edge in &mut self.edges {
            for value in edge.attributes.values_mut() {
                count = count.saturating_add(resolve_value(value, resolver));
            }
        }
        for value in self.data_blocks.values_mut() {
            count = count.saturating_add(resolve_value(value, resolver));
        }
        count
    }
}

fn resolve_value(value: &mut OgonValue, resolver: &dyn OgonResolver) -> usize {
    match value {
        OgonValue::Ref(uri) => {
            if let Some(replacement) = resolver.resolve(uri) {
                *value = replacement;
                1
            } else {
                0
            }
        }
        OgonValue::Array(items) => {
            let mut count = 0usize;
            for item in items {
                count = count.saturating_add(resolve_value(item, resolver));
            }
            count
        }
        OgonValue::Object(entries) => {
            let mut count = 0usize;
            for item in entries.values_mut() {
                count = count.saturating_add(resolve_value(item, resolver));
            }
            count
        }
        _ => 0,
    }
}

impl OgonDocument {
    /// Empty document.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Wrap an existing graph with metadata and empty schemas.
    #[must_use]
    pub fn from_graph(graph: OgonGraph, metadata: OgonMetadata) -> Self {
        Self {
            metadata,
            graph,
            schemas: OgonSchemaRegistry::default(),
        }
    }

    /// Consume the document and return its graph.
    #[must_use]
    pub fn into_graph(self) -> OgonGraph {
        self.graph
    }

    /// Find a node by id.
    #[must_use]
    pub fn node_by_id(&self, id: &str) -> Option<&OgonNode> {
        self.graph.node_by_id(id)
    }

    /// Parse a strict OGON document with default options (includes rejected).
    pub fn parse(source: &str) -> Result<Self, OgonError> {
        Self::parse_with_options(source, &OgonParseOptions::default())
    }

    /// Parse a strict OGON document with explicit options.
    pub fn parse_with_options(source: &str, options: &OgonParseOptions) -> Result<Self, OgonError> {
        let root = resolve_policy_root(options)?;
        let init = ParserInit {
            current_dir: None,
            root,
            include_stack: Vec::new(),
            include_count: 0,
            include_total_bytes: 0,
            include_depth: 0,
            template_depth: 0,
        };
        let mut parser = Parser::new(source, options, init);
        let mut document = Self::default();
        let _errors = parser.parse_document_into(&mut document, false)?;
        if options.validate_references {
            document.graph.validate_references()?;
        }
        Ok(document)
    }

    /// Parse a document leniently, skipping broken lines and returning errors.
    ///
    /// Limit errors remain fatal; syntax/value/duplicate statement errors are
    /// collected in `OgonParseResult::errors`.
    pub fn parse_lenient(
        source: &str,
        options: &OgonParseOptions,
    ) -> Result<OgonParseResult, OgonError> {
        let root = resolve_policy_root(options)?;
        let init = ParserInit {
            current_dir: None,
            root,
            include_stack: Vec::new(),
            include_count: 0,
            include_total_bytes: 0,
            include_depth: 0,
            template_depth: 0,
        };
        let mut parser = Parser::new(source, options, init);
        let mut document = Self::default();
        let errors = parser.parse_document_into(&mut document, true)?;
        if options.validate_references {
            document.graph.validate_references()?;
        }
        Ok(OgonParseResult { document, errors })
    }

    /// Parse a file; includes are allowed inside the file's parent directory.
    pub fn parse_file(path: impl AsRef<Path>) -> Result<Self, OgonError> {
        let path = path.as_ref();
        let parent = match path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent,
            _ => Path::new("."),
        };
        let options = OgonParseOptions::default().with_include_root(parent);
        Self::parse_file_with_options(path, &options)
    }

    /// Parse a file with explicit options.
    ///
    /// Relative includes resolve against the including file's directory and
    /// may not escape the configured root.
    pub fn parse_file_with_options(
        path: impl AsRef<Path>,
        options: &OgonParseOptions,
    ) -> Result<Self, OgonError> {
        let path = path.as_ref();
        let canonical = std::fs::canonicalize(path).map_err(|error| OgonError::Io {
            path: path.display().to_string(),
            message: error.to_string(),
        })?;
        let content = read_utf8_file_limited(&canonical, options.limits.max_input_bytes).map_err(
            |read_error| match read_error {
                FileReadError::TooLarge => limit_error(
                    OgonLimitKind::InputBytes,
                    None,
                    format!(
                        "файл «{}» превышает лимит {} байт",
                        canonical.display(),
                        options.limits.max_input_bytes
                    ),
                ),
                FileReadError::Io(message) | FileReadError::Utf8(message) => OgonError::Io {
                    path: canonical.display().to_string(),
                    message,
                },
            },
        )?;
        let root = resolve_policy_root(options)?;
        let current_dir = canonical.parent().map(Path::to_path_buf);
        let init = ParserInit {
            current_dir,
            root,
            include_stack: vec![canonical.clone()],
            include_count: 0,
            include_total_bytes: 0,
            include_depth: 0,
            template_depth: 0,
        };
        let mut parser = Parser::new(&content, options, init);
        let mut document = Self::default();
        let _errors = parser.parse_document_into(&mut document, false)?;
        if options.validate_references {
            document.graph.validate_references()?;
        }
        Ok(document)
    }

    /// Deterministic serialization to OGON v1 with default limits.
    pub fn to_ogon(&self) -> Result<String, OgonError> {
        serialize_document(self, &OgonLimits::default())
    }

    /// Deterministic serialization to OGON v1 with explicit limits.
    pub fn to_ogon_with_limits(&self, limits: &OgonLimits) -> Result<String, OgonError> {
        serialize_document(self, limits)
    }

    /// Resolve references in graph attributes and data blocks.
    pub fn resolve_references(&mut self, resolver: &dyn OgonResolver) -> usize {
        self.graph.resolve_references(resolver)
    }
}

/// Parse a `*||*`-separated OGON stream with default options.
pub fn parse_stream(source: &str) -> Result<Vec<OgonDocument>, OgonError> {
    parse_stream_with_options(source, &OgonParseOptions::default())
}

/// Parse a `*||*`-separated OGON stream with explicit options.
///
/// Frames are split on lines whose trimmed content is exactly `*||*`;
/// whitespace-only frames are skipped. Frame errors are wrapped in
/// `OgonError::Stream` with the zero-based non-empty frame index.
pub fn parse_stream_with_options(
    source: &str,
    options: &OgonParseOptions,
) -> Result<Vec<OgonDocument>, OgonError> {
    let mut frames: Vec<&str> = Vec::new();
    let mut start = 0usize;
    let mut offset = 0usize;
    for line in source.split_inclusive('\n') {
        let mut content = line;
        if let Some(rest) = content.strip_suffix('\n') {
            content = rest;
        }
        if let Some(rest) = content.strip_suffix('\r') {
            content = rest;
        }
        let trimmed = content.trim_matches(|ch: char| ch == ' ' || ch == '\t');
        if trimmed == OGON_FRAME_SEPARATOR {
            frames.push(source.get(start..offset).unwrap_or(""));
            start = offset.saturating_add(line.len());
        }
        offset = offset.saturating_add(line.len());
    }
    if start <= source.len() {
        frames.push(source.get(start..source.len()).unwrap_or(""));
    }
    let mut documents = Vec::new();
    for frame in frames {
        if frame.trim().is_empty() {
            continue;
        }
        if documents.len() >= options.limits.max_stream_frames {
            return Err(limit_error(
                OgonLimitKind::StreamFrames,
                None,
                format!(
                    "число кадров потока превышает лимит {}",
                    options.limits.max_stream_frames
                ),
            ));
        }
        match OgonDocument::parse_with_options(frame, options) {
            Ok(document) => documents.push(document),
            Err(error) => {
                return Err(OgonError::Stream {
                    frame_index: documents.len(),
                    source: Box::new(error),
                })
            }
        }
    }
    Ok(documents)
}

fn resolve_policy_root(options: &OgonParseOptions) -> Result<Option<PathBuf>, OgonError> {
    match &options.include_policy {
        OgonIncludePolicy::Reject => Ok(None),
        OgonIncludePolicy::Allow { root } => {
            let canonical = std::fs::canonicalize(root).map_err(|error| OgonError::Io {
                path: root.display().to_string(),
                message: format!("не удалось открыть корень включений: {error}"),
            })?;
            Ok(Some(canonical))
        }
    }
}

// ---------------------------------------------------------------------------
// Base64
// ---------------------------------------------------------------------------

const BASE64_ALPHABET: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Encode bytes into canonical padded standard Base64.
#[must_use]
pub fn base64_encode(data: &[u8]) -> String {
    let mut out = String::new();
    let alphabet = BASE64_ALPHABET.as_bytes();
    let mut index = 0usize;
    while index < data.len() {
        let first = data[index];
        let second = if index + 1 < data.len() {
            data[index + 1]
        } else {
            0
        };
        let third = if index + 2 < data.len() {
            data[index + 2]
        } else {
            0
        };
        let remaining = data.len().saturating_sub(index);
        if let Some(byte) = alphabet.get(usize::from(first >> 2)) {
            out.push(char::from(*byte));
        }
        let second_index = ((usize::from(first) & 0x03) << 4) | (usize::from(second) >> 4);
        if let Some(byte) = alphabet.get(second_index) {
            out.push(char::from(*byte));
        }
        if remaining > 1 {
            let third_index = ((usize::from(second) & 0x0f) << 2) | (usize::from(third) >> 6);
            if let Some(byte) = alphabet.get(third_index) {
                out.push(char::from(*byte));
            }
        } else {
            out.push('=');
        }
        if remaining > 2 {
            let fourth_index = usize::from(third) & 0x3f;
            if let Some(byte) = alphabet.get(fourth_index) {
                out.push(char::from(*byte));
            }
        } else {
            out.push('=');
        }
        index += 3;
    }
    out
}

fn base64_value(byte: u8) -> Option<u8> {
    match byte {
        b'A'..=b'Z' => Some(byte - b'A'),
        b'a'..=b'z' => Some(byte - b'a' + 26),
        b'0'..=b'9' => Some(byte - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

fn decode_base64_inner(input: &str) -> Result<Vec<u8>, String> {
    if input.is_empty() {
        return Ok(Vec::new());
    }
    let bytes = input.as_bytes();
    if bytes.len() % 4 != 0 {
        return Err(format!("длина Base64 {} не кратна 4", bytes.len()));
    }
    let chunk_count = bytes.len() / 4;
    let mut out = Vec::with_capacity(chunk_count * 3);
    for (chunk_index, chunk) in bytes.chunks_exact(4).enumerate() {
        let last_chunk = chunk_index + 1 == chunk_count;
        let c0 = *chunk.first().unwrap_or(&b'=');
        let c1 = *chunk.get(1).unwrap_or(&b'=');
        let c2 = *chunk.get(2).unwrap_or(&b'=');
        let c3 = *chunk.get(3).unwrap_or(&b'=');
        if c0 == b'=' || c1 == b'=' {
            return Err("некорректное расположение заполнителя '=' в Base64".to_owned());
        }
        let v0 = base64_value(c0).ok_or_else(|| "недопустимый символ Base64".to_owned())?;
        let v1 = base64_value(c1).ok_or_else(|| "недопустимый символ Base64".to_owned())?;
        if c2 == b'=' {
            if c3 != b'=' || !last_chunk {
                return Err("некорректное выравнивание Base64".to_owned());
            }
            if (v1 & 0x0f) != 0 {
                return Err("неканонические биты заполнения Base64".to_owned());
            }
            out.push((v0 << 2) | (v1 >> 4));
            continue;
        }
        let v2 = base64_value(c2).ok_or_else(|| "недопустимый символ Base64".to_owned())?;
        if c3 == b'=' {
            if !last_chunk {
                return Err("некорректное выравнивание Base64".to_owned());
            }
            if (v2 & 0x03) != 0 {
                return Err("неканонические биты заполнения Base64".to_owned());
            }
            out.push((v0 << 2) | (v1 >> 4));
            out.push((v1 << 4) | (v2 >> 2));
            continue;
        }
        let v3 = base64_value(c3).ok_or_else(|| "недопустимый символ Base64".to_owned())?;
        out.push((v0 << 2) | (v1 >> 4));
        out.push((v1 << 4) | (v2 >> 2));
        out.push((v2 << 6) | v3);
    }
    Ok(out)
}

/// Strictly decode canonical padded Base64.
pub fn base64_decode(input: &str) -> Result<Vec<u8>, OgonError> {
    decode_base64_inner(input).map_err(|message| OgonError::Base64 {
        position: OgonPosition::start(),
        message,
    })
}

// ---------------------------------------------------------------------------
// Low-level lexical helpers / validation
// ---------------------------------------------------------------------------

fn is_identifier_start(ch: char) -> bool {
    ch == '_' || ch.is_alphabetic()
}

fn is_identifier_continue(ch: char) -> bool {
    ch == '_' || ch.is_alphanumeric()
}

fn is_identifier(text: &str) -> bool {
    let mut chars = text.chars();
    match chars.next() {
        Some(first) if is_identifier_start(first) => chars.all(is_identifier_continue),
        _ => false,
    }
}

fn is_integer_token(text: &str) -> bool {
    let mut chars = text.chars();
    match chars.next() {
        Some('-') => {
            let mut any = false;
            for ch in chars {
                if !ch.is_ascii_digit() {
                    return false;
                }
                any = true;
            }
            any
        }
        Some(first) if first.is_ascii_digit() => {
            for ch in chars {
                if !ch.is_ascii_digit() {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}

fn is_bare_node_id(text: &str) -> bool {
    !text.is_empty() && (is_identifier(text) || is_integer_token(text))
}

fn is_ref_uri(uri: &str) -> Result<(), &'static str> {
    let Some(scheme_end) = uri.find("://") else {
        return Err("отсутствует разделитель «://»");
    };
    let Some(scheme) = uri.get(..scheme_end) else {
        return Err("некорректная схема ссылки");
    };
    let Some(rest) = uri.get(scheme_end + 3..) else {
        return Err("некорректная ссылка");
    };
    if !matches!(
        scheme,
        "asset" | "file" | "ref" | "var" | "bundle" | "http" | "https"
    ) {
        return Err("неизвестная схема ссылки");
    }
    if rest.is_empty() {
        return Err("пустой путь ссылки");
    }
    for ch in rest.chars() {
        if ch.is_control()
            || ch.is_whitespace()
            || matches!(ch, ',' | ';' | '(' | ')' | '[' | ']' | '{' | '}' | '"')
        {
            return Err("ссылка содержит недопустимый символ");
        }
    }
    Ok(())
}

fn validate_identifier_token(
    text: &str,
    limits: &OgonLimits,
    position: OgonPosition,
    what: &str,
) -> Result<(), OgonError> {
    if text.is_empty() || !is_identifier(text) {
        return Err(syntax_error(
            position,
            format!("{what}: ожидался идентификатор"),
        ));
    }
    if text.len() > limits.max_identifier_bytes {
        return Err(limit_error(
            OgonLimitKind::IdentifierBytes,
            Some(position),
            format!(
                "{what}: длина идентификатора {} превышает лимит {}",
                text.len(),
                limits.max_identifier_bytes
            ),
        ));
    }
    Ok(())
}

fn escape_string_content(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            other if other <= '\u{1f}' || other == '\u{7f}' => {
                push_unicode_escape(&mut out, u32::from(other));
            }
            other => out.push(other),
        }
    }
    out
}

fn push_unicode_escape(out: &mut String, code: u32) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push_str("\\u");
    for shift in [12_u32, 8, 4, 0] {
        let index = ((code >> shift) & 0x0f) as usize;
        if let Some(byte) = HEX.get(index) {
            out.push(char::from(*byte));
        }
    }
}

fn write_quoted_string(text: &str, out: &mut String) {
    out.push('"');
    out.push_str(&escape_string_content(text));
    out.push('"');
}

fn write_key_token(key: &str, out: &mut String, limits: &OgonLimits) -> Result<(), OgonError> {
    if key.is_empty() {
        return Err(OgonError::Serialize {
            message: "пустой ключ атрибута/объекта".to_owned(),
        });
    }
    if key.len() > limits.max_string_bytes {
        return Err(limit_error(
            OgonLimitKind::StringBytes,
            None,
            "ключ превышает лимит длины строки",
        ));
    }
    if is_identifier(key) && key.len() <= limits.max_identifier_bytes {
        out.push_str(key);
    } else {
        write_quoted_string(key, out);
    }
    Ok(())
}

fn write_node_id(node_id: &str, out: &mut String, limits: &OgonLimits) -> Result<(), OgonError> {
    if node_id.is_empty() {
        return Err(OgonError::Serialize {
            message: "идентификатор узла не может быть пустым".to_owned(),
        });
    }
    if node_id.len() > limits.max_string_bytes {
        return Err(limit_error(
            OgonLimitKind::StringBytes,
            None,
            "идентификатор узла превышает лимит длины строки",
        ));
    }
    if is_bare_node_id(node_id)
        && (!is_identifier(node_id) || node_id.len() <= limits.max_identifier_bytes)
    {
        out.push_str(node_id);
    } else {
        write_quoted_string(node_id, out);
    }
    Ok(())
}

fn write_tag(tag: &str, out: &mut String, limits: &OgonLimits) -> Result<(), OgonError> {
    if tag.is_empty() || tag.len() > limits.max_string_bytes {
        return Err(OgonError::Serialize {
            message: "тег пустой или превышает лимит длины строки".to_owned(),
        });
    }
    if is_identifier(tag) && tag.len() <= limits.max_identifier_bytes {
        out.push_str(tag);
    } else {
        write_quoted_string(tag, out);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Serializer
// ---------------------------------------------------------------------------

fn serialize_value_with_limits(
    value: &OgonValue,
    limits: &OgonLimits,
) -> Result<String, OgonError> {
    let mut out = String::new();
    write_value(value, &mut out, limits, 0)?;
    Ok(out)
}

fn write_value(
    value: &OgonValue,
    out: &mut String,
    limits: &OgonLimits,
    depth: usize,
) -> Result<(), OgonError> {
    if depth > limits.max_depth {
        return Err(limit_error(
            OgonLimitKind::Depth,
            None,
            format!("глубина значения превышает лимит {}", limits.max_depth),
        ));
    }
    match value {
        OgonValue::Null => out.push_str("null"),
        OgonValue::Bool(true) => out.push_str("true"),
        OgonValue::Bool(false) => out.push_str("false"),
        OgonValue::Int(number) => out.push_str(&number.to_string()),
        OgonValue::Float(number) => {
            if !number.is_finite() {
                return Err(OgonError::Serialize {
                    message: "недопустимое значение float (NaN/бесконечность)".to_owned(),
                });
            }
            let mut formatted = format!("{number:?}");
            if !formatted.contains('.') && !formatted.contains('e') && !formatted.contains('E') {
                formatted.push_str(".0");
            }
            out.push_str(&formatted);
        }
        OgonValue::String(text) => {
            if text.len() > limits.max_string_bytes {
                return Err(limit_error(
                    OgonLimitKind::StringBytes,
                    None,
                    "строка превышает лимит длины",
                ));
            }
            write_quoted_string(text, out);
        }
        OgonValue::Ref(uri) => {
            if uri.len() > limits.max_string_bytes {
                return Err(limit_error(
                    OgonLimitKind::StringBytes,
                    None,
                    "ссылка превышает лимит длины строки",
                ));
            }
            if let Err(reason) = is_ref_uri(uri) {
                return Err(OgonError::InvalidReference {
                    position: OgonPosition::start(),
                    reference: uri.clone(),
                    message: reason.to_owned(),
                });
            }
            out.push_str(uri);
        }
        OgonValue::Base64(bytes) => {
            let encoded = base64_encode(bytes);
            if bytes.len() > limits.max_base64_bytes || encoded.len() > limits.max_base64_bytes {
                return Err(limit_error(
                    OgonLimitKind::Base64Bytes,
                    None,
                    format!(
                        "размер Base64 превышает лимит {} байт",
                        limits.max_base64_bytes
                    ),
                ));
            }
            out.push_str("BASE64:");
            out.push_str(&encoded);
        }
        OgonValue::Array(items) => write_array_value(items, out, limits, depth)?,
        OgonValue::Object(entries) => write_object_value(entries, out, limits, depth)?,
    }
    Ok(())
}

fn write_array_value(
    items: &[OgonValue],
    out: &mut String,
    limits: &OgonLimits,
    depth: usize,
) -> Result<(), OgonError> {
    if items.len() > limits.max_container_entries {
        return Err(limit_error(
            OgonLimitKind::ContainerEntries,
            None,
            format!(
                "число элементов массива {} превышает лимит {}",
                items.len(),
                limits.max_container_entries
            ),
        ));
    }
    out.push('[');
    for (index, item) in items.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        write_value(item, out, limits, depth.saturating_add(1))?;
    }
    out.push(']');
    Ok(())
}

fn write_object_value(
    entries: &BTreeMap<String, OgonValue>,
    out: &mut String,
    limits: &OgonLimits,
    depth: usize,
) -> Result<(), OgonError> {
    if entries.len() > limits.max_container_entries {
        return Err(limit_error(
            OgonLimitKind::ContainerEntries,
            None,
            format!(
                "число элементов объекта {} превышает лимит {}",
                entries.len(),
                limits.max_container_entries
            ),
        ));
    }
    out.push('{');
    for (index, (key, item)) in entries.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        write_key_token(key, out, limits)?;
        out.push('=');
        write_value(item, out, limits, depth.saturating_add(1))?;
    }
    out.push('}');
    Ok(())
}

fn write_attributes(
    attributes: &BTreeMap<String, OgonValue>,
    out: &mut String,
    limits: &OgonLimits,
) -> Result<(), OgonError> {
    if attributes.len() > limits.max_attributes_per_item {
        return Err(limit_error(
            OgonLimitKind::ItemAttributes,
            None,
            format!(
                "число атрибутов {} превышает лимит {}",
                attributes.len(),
                limits.max_attributes_per_item
            ),
        ));
    }
    if attributes.is_empty() {
        return Ok(());
    }
    out.push_str(" (");
    for (index, (key, value)) in attributes.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        write_key_token(key, out, limits)?;
        out.push('=');
        write_value(value, out, limits, 0)?;
    }
    out.push(')');
    Ok(())
}

fn write_tags(tags: &[String], out: &mut String, limits: &OgonLimits) -> Result<(), OgonError> {
    if tags.len() > limits.max_tags_per_item {
        return Err(limit_error(
            OgonLimitKind::ItemTags,
            None,
            format!(
                "число тегов {} превышает лимит {}",
                tags.len(),
                limits.max_tags_per_item
            ),
        ));
    }
    if tags.is_empty() {
        return Ok(());
    }
    out.push_str(" [");
    for (index, tag) in tags.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        write_tag(tag, out, limits)?;
    }
    out.push(']');
    Ok(())
}

fn validate_endpoint(
    endpoint: &OgonEndpoint,
    limits: &OgonLimits,
    context: &str,
) -> Result<(), OgonError> {
    let position = OgonPosition::start();
    if endpoint.node_id.is_empty() {
        return Err(syntax_error(
            position,
            format!("{context}: идентификатор узла не может быть пустым"),
        ));
    }
    if endpoint.node_id.len() > limits.max_string_bytes {
        return Err(limit_error(
            OgonLimitKind::StringBytes,
            None,
            format!("{context}: идентификатор узла слишком длинный"),
        ));
    }
    if endpoint.role.as_str().is_empty() {
        return Err(syntax_error(
            position,
            format!("{context}: роль не может быть пустой"),
        ));
    }
    if endpoint.role.as_str().len() > limits.max_identifier_bytes {
        return Err(limit_error(
            OgonLimitKind::IdentifierBytes,
            None,
            format!("{context}: роль слишком длинная"),
        ));
    }
    Ok(())
}

fn write_endpoint(
    endpoint: &OgonEndpoint,
    out: &mut String,
    limits: &OgonLimits,
    include_role: bool,
) -> Result<(), OgonError> {
    validate_endpoint(endpoint, limits, "конечная точка")?;
    write_node_id(&endpoint.node_id, out, limits)?;
    if endpoint.port != 0 {
        out.push(':');
        out.push_str(&endpoint.port.to_string());
    }
    if include_role {
        out.push('@');
        out.push_str(endpoint.role.as_str());
    }
    Ok(())
}

fn write_endpoint_group(
    endpoints: &[OgonEndpoint],
    out: &mut String,
    limits: &OgonLimits,
    include_role: bool,
) -> Result<(), OgonError> {
    if endpoints.len() == 1 {
        if let Some(endpoint) = endpoints.first() {
            write_endpoint(endpoint, out, limits, include_role)?;
        }
        return Ok(());
    }
    out.push('(');
    for (index, endpoint) in endpoints.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        write_endpoint(endpoint, out, limits, include_role)?;
    }
    out.push(')');
    Ok(())
}

fn validate_version_text(version: &str) -> bool {
    let mut parts = version.split('.');
    let major = parts.next();
    let minor = parts.next();
    let extra = parts.next();
    if extra.is_some() {
        return false;
    }
    let major = match major {
        Some(value) if !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit()) => value,
        _ => return false,
    };
    let minor = match minor {
        Some(value) if !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit()) => value,
        _ => return false,
    };
    matches!(major.parse::<u32>(), Ok(1)) && minor.parse::<u32>().is_ok()
}

fn write_schema_attrs(
    attributes: &[OgonSchemaAttr],
    out: &mut String,
    limits: &OgonLimits,
    context: &str,
) -> Result<(), OgonError> {
    let mut seen = BTreeSet::new();
    for attr in attributes {
        if !is_identifier(&attr.name) || attr.name.len() > limits.max_identifier_bytes {
            return Err(OgonError::Serialize {
                message: format!("{context}: некорректное имя атрибута схемы «{}»", attr.name),
            });
        }
        if !seen.insert(attr.name.clone()) {
            return Err(OgonError::Serialize {
                message: format!("{context}: атрибут схемы «{}» повторяется", attr.name),
            });
        }
        if let Some(default) = &attr.default {
            if !attr.ty.matches(default) {
                return Err(OgonError::Serialize {
                    message: format!(
                        "{context}: значение по умолчанию атрибута «{}» не соответствует типу {}",
                        attr.name,
                        attr.ty.as_str()
                    ),
                });
            }
        }
        out.push_str("    ");
        out.push_str(&attr.name);
        out.push_str(": ");
        out.push_str(attr.ty.as_str());
        out.push_str(if attr.required {
            " required"
        } else {
            " optional"
        });
        if let Some(default) = &attr.default {
            out.push_str(" = ");
            write_value(default, out, limits, 0)?;
        }
        out.push('\n');
    }
    Ok(())
}

fn write_schema_definitions(
    schemas: &OgonSchemaRegistry,
    out: &mut String,
    limits: &OgonLimits,
) -> Result<(), OgonError> {
    if schemas.len() > limits.max_schemas {
        return Err(limit_error(
            OgonLimitKind::Schemas,
            None,
            format!(
                "число схем {} превышает лимит {}",
                schemas.len(),
                limits.max_schemas
            ),
        ));
    }
    for schema in schemas.nodes.values() {
        if schema.type_name.is_empty() || schema.type_name.len() > limits.max_string_bytes {
            return Err(OgonError::Serialize {
                message: "пустое или слишком длинное имя схемы узла".to_owned(),
            });
        }
        out.push_str("@schema ");
        write_quoted_string(&schema.type_name, out);
        out.push_str(" {\n");
        write_schema_attrs(
            &schema.attributes,
            out,
            limits,
            &format!("схема узла «{}»", schema.type_name),
        )?;
        out.push_str("}\n");
    }
    for schema in schemas.edges.values() {
        if schema.type_name.is_empty() || schema.type_name.len() > limits.max_string_bytes {
            return Err(OgonError::Serialize {
                message: "пустое или слишком длинное имя схемы ребра".to_owned(),
            });
        }
        out.push_str("@schema edge ");
        write_quoted_string(&schema.type_name, out);
        out.push_str(" {\n");
        write_schema_attrs(
            &schema.attributes,
            out,
            limits,
            &format!("схема ребра «{}»", schema.type_name),
        )?;
        out.push_str("}\n");
    }
    Ok(())
}

fn write_edge(edge: &OgonEdge, out: &mut String, limits: &OgonLimits) -> Result<(), OgonError> {
    let total_endpoints = edge
        .forward_endpoints
        .len()
        .checked_add(edge.backward_endpoints.len())
        .ok_or_else(|| {
            limit_error(
                OgonLimitKind::Endpoints,
                None,
                "переполнение числа конечных точек",
            )
        })?;
    if total_endpoints > limits.max_endpoints_per_edge {
        return Err(limit_error(
            OgonLimitKind::Endpoints,
            None,
            format!(
                "число конечных точек {} превышает лимит {}",
                total_endpoints, limits.max_endpoints_per_edge
            ),
        ));
    }
    if total_endpoints == 0 {
        return Err(OgonError::Serialize {
            message: "ребро не содержит конечных точек".to_owned(),
        });
    }
    if !edge.bidirectional
        && (!edge.backward_endpoints.is_empty() || !edge.backward_type.is_empty())
    {
        return Err(OgonError::Serialize {
            message: "направленное ребро содержит обратные конечные точки или тип".to_owned(),
        });
    }
    for type_name in [&edge.forward_type, &edge.backward_type] {
        if !type_name.is_empty() {
            validate_identifier_token(type_name, limits, OgonPosition::start(), "тип ребра")
                .map_err(|_| OgonError::Serialize {
                    message: format!("некорректный тип ребра «{type_name}»"),
                })?;
        }
    }
    for endpoint in edge
        .forward_endpoints
        .iter()
        .chain(edge.backward_endpoints.iter())
    {
        validate_endpoint(endpoint, limits, "ребро")?;
    }
    out.push_str("# ");
    if edge.bidirectional {
        write_bidirectional_edge_body(edge, out, limits)?;
    } else {
        write_directed_edge_body(edge, out, limits)?;
    }
    write_attributes(&edge.attributes, out, limits)?;
    write_tags(&edge.tags, out, limits)?;
    out.push('\n');
    Ok(())
}

type EdgeDirectionParts<'a> = (
    &'a [OgonEndpoint],
    &'a [OgonEndpoint],
    &'a [OgonEndpoint],
    &'a [OgonEndpoint],
);

fn write_bidirectional_parts(edge: &OgonEdge) -> Result<EdgeDirectionParts<'_>, OgonError> {
    if edge.forward_endpoints.is_empty() || edge.backward_endpoints.is_empty() {
        return Err(OgonError::Serialize {
            message: "двунаправленное ребро должно иметь оба направления".to_owned(),
        });
    }
    let mut split = 0usize;
    while split < edge.forward_endpoints.len() {
        match edge.forward_endpoints.get(split) {
            Some(endpoint) if endpoint.role == OgonRole::Out => split += 1,
            _ => break,
        }
    }
    if split == 0 || split >= edge.forward_endpoints.len() {
        return Err(OgonError::Serialize {
            message: "двунаправленное ребро не представимо в каноническом виде".to_owned(),
        });
    }
    let left = edge.forward_endpoints.get(..split).unwrap_or_default();
    let right_forward = edge.forward_endpoints.get(split..).unwrap_or_default();
    if right_forward
        .iter()
        .any(|endpoint| endpoint.role != OgonRole::In)
    {
        return Err(OgonError::Serialize {
            message: "прямое направление двунаправленного ребра имеет несогласованные роли"
                .to_owned(),
        });
    }
    let Some(expected_backward_len) = right_forward.len().checked_add(left.len()) else {
        return Err(OgonError::Serialize {
            message: "переполнение числа конечных точек".to_owned(),
        });
    };
    if edge.backward_endpoints.len() != expected_backward_len {
        return Err(OgonError::Serialize {
            message: "обратное направление двунаправленного ребра несимметрично".to_owned(),
        });
    }
    let backward_right = edge
        .backward_endpoints
        .get(..right_forward.len())
        .unwrap_or_default();
    let backward_left = edge
        .backward_endpoints
        .get(right_forward.len()..)
        .unwrap_or_default();
    for (endpoint, reference) in backward_right.iter().zip(right_forward.iter()) {
        if endpoint.role != OgonRole::Out || endpoint.node_id != reference.node_id {
            return Err(OgonError::Serialize {
                message: "обратное направление двунаправленного ребра несимметрично".to_owned(),
            });
        }
    }
    for (endpoint, reference) in backward_left.iter().zip(left.iter()) {
        if endpoint.role != OgonRole::In || endpoint.node_id != reference.node_id {
            return Err(OgonError::Serialize {
                message: "обратное направление двунаправленного ребра несимметрично".to_owned(),
            });
        }
    }
    Ok((left, right_forward, backward_right, backward_left))
}

fn compute_port_override(
    actual: &[OgonEndpoint],
    explicit: &[OgonEndpoint],
    message: &str,
) -> Result<Option<u32>, OgonError> {
    let differs = actual
        .iter()
        .zip(explicit.iter())
        .any(|(endpoint, reference)| endpoint.port != reference.port);
    if !differs {
        return Ok(None);
    }
    let first_port = actual.first().map_or(0, |endpoint| endpoint.port);
    if first_port == 0 || actual.iter().any(|endpoint| endpoint.port != first_port) {
        return Err(OgonError::Serialize {
            message: message.to_owned(),
        });
    }
    Ok(Some(first_port))
}

fn write_bidirectional_edge_body(
    edge: &OgonEdge,
    out: &mut String,
    limits: &OgonLimits,
) -> Result<(), OgonError> {
    let (left, right_forward, backward_right, backward_left) = write_bidirectional_parts(edge)?;
    let left_override = compute_port_override(
        backward_left,
        left,
        "порты обратного направления не представимы в каноническом виде",
    )?;
    let right_override = compute_port_override(
        right_forward,
        backward_right,
        "порты прямого направления не представимы в каноническом виде",
    )?;
    write_endpoint_group(left, out, limits, false)?;
    out.push_str(" <");
    out.push_str(&edge.backward_type);
    if let Some(port) = left_override {
        out.push(':');
        out.push_str(&port.to_string());
    }
    out.push('|');
    out.push_str(&edge.forward_type);
    if let Some(port) = right_override {
        out.push(':');
        out.push_str(&port.to_string());
    }
    out.push_str("> ");
    write_endpoint_group(backward_right, out, limits, false)
}

fn write_directed_edge_body(
    edge: &OgonEdge,
    out: &mut String,
    limits: &OgonLimits,
) -> Result<(), OgonError> {
    let mut split = 0usize;
    while split < edge.forward_endpoints.len() {
        match edge.forward_endpoints.get(split) {
            Some(endpoint) if endpoint.role == OgonRole::Out => split += 1,
            _ => break,
        }
    }
    let sugar = split > 0
        && split < edge.forward_endpoints.len()
        && edge
            .forward_endpoints
            .get(split..)
            .is_some_and(|rest| rest.iter().all(|endpoint| endpoint.role == OgonRole::In));
    if sugar {
        let left = edge.forward_endpoints.get(..split).unwrap_or_default();
        let right = edge.forward_endpoints.get(split..).unwrap_or_default();
        write_endpoint_group(left, out, limits, false)?;
        if !edge.forward_type.is_empty() {
            out.push(' ');
            out.push_str(&edge.forward_type);
        }
        out.push_str("> ");
        write_endpoint_group(right, out, limits, false)
    } else {
        if !edge.forward_type.is_empty() {
            out.push_str(&edge.forward_type);
            out.push(' ');
        }
        out.push('(');
        for (index, endpoint) in edge.forward_endpoints.iter().enumerate() {
            if index > 0 {
                out.push_str(", ");
            }
            write_endpoint(endpoint, out, limits, true)?;
        }
        out.push(')');
        Ok(())
    }
}

fn template_body_balanced(body: &str) -> bool {
    let mut index = 0usize;
    let bytes = body.as_bytes();
    let mut depth = 0usize;
    let mut in_string = false;
    while index < bytes.len() {
        let Some(rest) = body.get(index..) else {
            return false;
        };
        let Some(ch) = rest.chars().next() else {
            break;
        };
        if in_string {
            if ch == '\\' {
                index += 1;
                if let Some(next) = body.get(index..).and_then(|s| s.chars().next()) {
                    index += next.len_utf8();
                }
                continue;
            }
            if ch == '"' {
                in_string = false;
            }
            index += ch.len_utf8();
            continue;
        }
        if ch == '"' {
            in_string = true;
            index += ch.len_utf8();
            continue;
        }
        if ch == '/' {
            if bytes.get(index + 1) == Some(&b'/') {
                index += 2;
                while let Some(next_rest) = body.get(index..) {
                    let Some(next) = next_rest.chars().next() else {
                        break;
                    };
                    index += next.len_utf8();
                    if next == '\n' {
                        break;
                    }
                }
                continue;
            }
            if bytes.get(index + 1) == Some(&b'*') {
                index += 2;
                let mut closed = false;
                while index + 1 < bytes.len() {
                    if bytes.get(index) == Some(&b'*') && bytes.get(index + 1) == Some(&b'/') {
                        index += 2;
                        closed = true;
                        break;
                    }
                    index += 1;
                }
                if !closed {
                    return false;
                }
                continue;
            }
        }
        if ch == '{' {
            if bytes.get(index + 1) == Some(&b'{') {
                index += 2;
                continue;
            }
            depth = match depth.checked_add(1) {
                Some(value) => value,
                None => return false,
            };
        } else if ch == '}' {
            if bytes.get(index + 1) == Some(&b'}') {
                index += 2;
                continue;
            }
            if depth == 0 {
                return false;
            }
            depth -= 1;
        }
        index += ch.len_utf8();
    }
    !in_string && depth == 0
}

fn serialize_document(document: &OgonDocument, limits: &OgonLimits) -> Result<String, OgonError> {
    let mut out = String::new();
    write_metadata(&document.metadata, &mut out, limits)?;
    write_schema_definitions(&document.schemas, &mut out, limits)?;
    write_nodes(&document.graph, &mut out, limits)?;
    write_edges(&document.graph, &mut out, limits)?;
    write_data_blocks(&document.graph, &mut out, limits)?;
    write_tables(&document.graph, &mut out, limits)?;
    write_templates(&document.graph, &mut out, limits)?;
    Ok(out)
}

fn write_metadata(
    metadata: &OgonMetadata,
    out: &mut String,
    limits: &OgonLimits,
) -> Result<(), OgonError> {
    if metadata.len() > limits.max_metadata_entries {
        return Err(limit_error(
            OgonLimitKind::MetadataEntries,
            None,
            format!(
                "число записей метаданных {} превышает лимит {}",
                metadata.len(),
                limits.max_metadata_entries
            ),
        ));
    }
    if let Some(version) = &metadata.version {
        if !validate_version_text(version) {
            return Err(OgonError::Serialize {
                message: format!("неподдерживаемая версия OGON «{version}»"),
            });
        }
        out.push_str("#!ogon version ");
        out.push_str(version);
        out.push('\n');
    }
    if let Some(author) = &metadata.author {
        if author.len() > limits.max_string_bytes {
            return Err(limit_error(
                OgonLimitKind::StringBytes,
                None,
                "автор в метаданных превышает лимит длины",
            ));
        }
        out.push_str("#!author ");
        write_quoted_string(author, out);
        out.push('\n');
    }
    if let Some(description) = &metadata.description {
        if description.len() > limits.max_string_bytes {
            return Err(limit_error(
                OgonLimitKind::StringBytes,
                None,
                "описание в метаданных превышает лимит длины",
            ));
        }
        out.push_str("#!description ");
        write_quoted_string(description, out);
        out.push('\n');
    }
    for (key, value) in &metadata.custom {
        if !is_identifier(key) || key.len() > limits.max_identifier_bytes {
            return Err(OgonError::Serialize {
                message: format!("некорректный ключ метаданных «{key}»"),
            });
        }
        if value.len() > limits.max_string_bytes {
            return Err(limit_error(
                OgonLimitKind::StringBytes,
                None,
                "значение метаданных превышает лимит длины",
            ));
        }
        out.push_str("#!");
        out.push_str(key);
        out.push(' ');
        write_quoted_string(value, out);
        out.push('\n');
    }
    Ok(())
}

fn write_nodes(graph: &OgonGraph, out: &mut String, limits: &OgonLimits) -> Result<(), OgonError> {
    if graph.nodes.len() > limits.max_nodes {
        return Err(limit_error(
            OgonLimitKind::Nodes,
            None,
            format!(
                "число узлов {} превышает лимит {}",
                graph.nodes.len(),
                limits.max_nodes
            ),
        ));
    }
    let mut node_ids = BTreeSet::new();
    for node in &graph.nodes {
        validate_identifier_token(&node.type_name, limits, OgonPosition::start(), "тип узла")?;
        if node.id.is_empty() {
            return Err(OgonError::Serialize {
                message: "идентификатор узла не может быть пустым".to_owned(),
            });
        }
        if node.id.len() > limits.max_string_bytes {
            return Err(limit_error(
                OgonLimitKind::StringBytes,
                None,
                "идентификатор узла превышает лимит длины",
            ));
        }
        if !node_ids.insert(node.id.clone()) {
            return Err(OgonError::DuplicateNode {
                id: node.id.clone(),
                position: None,
            });
        }
        out.push('@');
        out.push_str(&node.type_name);
        out.push(' ');
        write_node_id(&node.id, out, limits)?;
        write_tags(&node.tags, out, limits)?;
        write_attributes(&node.attributes, out, limits)?;
        out.push('\n');
    }
    Ok(())
}

fn write_edges(graph: &OgonGraph, out: &mut String, limits: &OgonLimits) -> Result<(), OgonError> {
    if graph.edges.len() > limits.max_edges {
        return Err(limit_error(
            OgonLimitKind::Edges,
            None,
            format!(
                "число рёбер {} превышает лимит {}",
                graph.edges.len(),
                limits.max_edges
            ),
        ));
    }
    for edge in &graph.edges {
        write_edge(edge, out, limits)?;
    }
    Ok(())
}

fn write_data_blocks(
    graph: &OgonGraph,
    out: &mut String,
    limits: &OgonLimits,
) -> Result<(), OgonError> {
    if graph.data_blocks.len() > limits.max_data_blocks {
        return Err(limit_error(
            OgonLimitKind::DataBlocks,
            None,
            format!(
                "число блоков @data {} превышает лимит {}",
                graph.data_blocks.len(),
                limits.max_data_blocks
            ),
        ));
    }
    for (name, value) in &graph.data_blocks {
        if name.is_empty() || name.len() > limits.max_string_bytes {
            return Err(OgonError::Serialize {
                message: "имя блока @data пустое или слишком длинное".to_owned(),
            });
        }
        if !matches!(value, OgonValue::Object(_)) {
            return Err(OgonError::Serialize {
                message: format!("блок @data «{name}» должен содержать объект"),
            });
        }
        out.push_str("@data ");
        write_quoted_string(name, out);
        out.push(' ');
        write_value(value, out, limits, 0)?;
        out.push('\n');
    }
    Ok(())
}

fn write_tables(graph: &OgonGraph, out: &mut String, limits: &OgonLimits) -> Result<(), OgonError> {
    if graph.tables.len() > limits.max_tables {
        return Err(limit_error(
            OgonLimitKind::Tables,
            None,
            format!(
                "число таблиц {} превышает лимит {}",
                graph.tables.len(),
                limits.max_tables
            ),
        ));
    }
    for table in graph.tables.values() {
        write_table(table, out, limits)?;
    }
    Ok(())
}

fn write_table(table: &OgonTable, out: &mut String, limits: &OgonLimits) -> Result<(), OgonError> {
    if table.name.is_empty() || table.name.len() > limits.max_string_bytes {
        return Err(OgonError::Serialize {
            message: "имя таблицы пустое или слишком длинное".to_owned(),
        });
    }
    if table.columns.len() > limits.max_table_columns {
        return Err(limit_error(
            OgonLimitKind::TableColumns,
            None,
            format!(
                "число колонок {} превышает лимит {}",
                table.columns.len(),
                limits.max_table_columns
            ),
        ));
    }
    if table.rows.len() > limits.max_table_rows {
        return Err(limit_error(
            OgonLimitKind::TableRows,
            None,
            format!(
                "число строк {} превышает лимит {}",
                table.rows.len(),
                limits.max_table_rows
            ),
        ));
    }
    let mut seen_columns = BTreeSet::new();
    for column in &table.columns {
        if column.len() > limits.max_string_bytes {
            return Err(limit_error(
                OgonLimitKind::StringBytes,
                None,
                "имя колонки превышает лимит длины",
            ));
        }
        if !seen_columns.insert(column.clone()) {
            return Err(OgonError::Serialize {
                message: format!("колонка «{column}» повторяется в таблице «{}»", table.name),
            });
        }
    }
    for row in &table.rows {
        if row.len() != table.columns.len() {
            return Err(OgonError::Serialize {
                message: format!(
                    "строка таблицы «{}» содержит {} значений вместо {}",
                    table.name,
                    row.len(),
                    table.columns.len()
                ),
            });
        }
    }
    out.push_str("@table ");
    write_quoted_string(&table.name, out);
    out.push_str(" {\n    columns = [");
    for (index, column) in table.columns.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        write_quoted_string(column, out);
    }
    out.push_str("]\n    rows = [");
    if table.rows.is_empty() {
        out.push_str("]\n");
    } else {
        out.push('\n');
        for (row_index, row) in table.rows.iter().enumerate() {
            out.push_str("        [");
            for (index, value) in row.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                write_value(value, out, limits, 0)?;
            }
            out.push(']');
            if row_index + 1 < table.rows.len() {
                out.push(',');
            }
            out.push('\n');
        }
        out.push_str("    ]\n");
    }
    out.push_str("}\n");
    Ok(())
}

fn write_templates(
    graph: &OgonGraph,
    out: &mut String,
    limits: &OgonLimits,
) -> Result<(), OgonError> {
    if graph.templates.len() > limits.max_templates {
        return Err(limit_error(
            OgonLimitKind::Templates,
            None,
            format!(
                "число шаблонов {} превышает лимит {}",
                graph.templates.len(),
                limits.max_templates
            ),
        ));
    }
    for template in graph.templates.values() {
        write_template(template, out, limits)?;
    }
    Ok(())
}

fn write_template(
    template: &OgonTemplate,
    out: &mut String,
    limits: &OgonLimits,
) -> Result<(), OgonError> {
    if template.name.is_empty() || template.name.len() > limits.max_string_bytes {
        return Err(OgonError::Serialize {
            message: "имя шаблона пустое или слишком длинное".to_owned(),
        });
    }
    if template.body.len() > limits.max_template_body_bytes {
        return Err(limit_error(
            OgonLimitKind::TemplateBodyBytes,
            None,
            "тело шаблона превышает лимит",
        ));
    }
    if !template_body_balanced(&template.body) {
        return Err(OgonError::Serialize {
            message: format!(
                "тело шаблона «{}» имеет несбалансированные скобки",
                template.name
            ),
        });
    }
    let mut seen_params = BTreeSet::new();
    for param in &template.params {
        validate_identifier_token(param, limits, OgonPosition::start(), "параметр шаблона")
            .map_err(|_| OgonError::Serialize {
                message: format!("некорректный параметр шаблона «{param}»"),
            })?;
        if !seen_params.insert(param.clone()) {
            return Err(OgonError::Serialize {
                message: format!("параметр шаблона «{param}» повторяется"),
            });
        }
    }
    out.push_str("@template ");
    write_quoted_string(&template.name, out);
    out.push_str(" (");
    for (index, param) in template.params.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        out.push_str(param);
    }
    out.push_str(") {");
    out.push_str(&template.body);
    out.push_str("}\n");
    Ok(())
}

// ---------------------------------------------------------------------------
// Include/file helpers
// ---------------------------------------------------------------------------

enum FileReadError {
    TooLarge,
    Io(String),
    Utf8(String),
}

fn read_utf8_file_limited(path: &Path, limit: usize) -> Result<String, FileReadError> {
    let file = File::open(path).map_err(|error| FileReadError::Io(error.to_string()))?;
    let take_limit = u64::try_from(limit).map_or(u64::MAX, |value| value.saturating_add(1));
    let mut reader = file.take(take_limit);
    let mut buffer = Vec::new();
    reader
        .read_to_end(&mut buffer)
        .map_err(|error| FileReadError::Io(error.to_string()))?;
    if buffer.len() > limit {
        return Err(FileReadError::TooLarge);
    }
    String::from_utf8(buffer)
        .map_err(|error| FileReadError::Utf8(format!("файл не является корректным UTF-8: {error}")))
}

fn resolve_include_path(
    requested: &str,
    base: &Path,
    root: &Path,
    position: OgonPosition,
) -> Result<PathBuf, OgonError> {
    let unsafe_error = |reason: &str| OgonError::IncludeUnsafe {
        path: requested.to_owned(),
        position,
        reason: reason.to_owned(),
    };
    if requested.is_empty() {
        return Err(unsafe_error("пустой путь"));
    }
    if requested.contains('\0') {
        return Err(unsafe_error("путь содержит нулевой байт"));
    }
    let root_relative = requested.starts_with('/');
    let raw = if root_relative {
        requested.strip_prefix('/').unwrap_or_default()
    } else {
        requested
    };
    if raw.is_empty() {
        return Err(unsafe_error("пустой путь"));
    }
    let relative = Path::new(raw);
    if relative.is_absolute() {
        return Err(unsafe_error("абсолютный путь запрещён"));
    }
    for component in relative.components() {
        match component {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir => {
                return Err(unsafe_error("путь содержит сегмент '..'"));
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err(unsafe_error("абсолютный путь запрещён"));
            }
        }
    }
    let start = if root_relative { root } else { base };
    let candidate = start.join(relative);
    let canonical = std::fs::canonicalize(&candidate).map_err(|error| OgonError::IncludeIo {
        path: requested.to_owned(),
        position,
        message: error.to_string(),
    })?;
    if !canonical.starts_with(root) {
        return Err(unsafe_error("путь выходит за пределы корня включений"));
    }
    if !canonical.is_file() {
        return Err(OgonError::IncludeIo {
            path: requested.to_owned(),
            position,
            message: "цель включения не является файлом".to_owned(),
        });
    }
    Ok(canonical)
}

fn merge_document_fragment(
    target: &mut OgonDocument,
    fragment: &OgonDocument,
    position: Option<OgonPosition>,
    limits: &OgonLimits,
    ignore_existing_templates: bool,
) -> Result<(), OgonError> {
    check_merge_nodes_edges(target, fragment, position, limits)?;
    check_merge_blocks_tables(target, fragment, position, limits)?;
    check_merge_templates_schemas(
        target,
        fragment,
        position,
        limits,
        ignore_existing_templates,
    )?;
    target
        .graph
        .nodes
        .extend(fragment.graph.nodes.iter().cloned());
    target
        .graph
        .edges
        .extend(fragment.graph.edges.iter().cloned());
    for (name, value) in &fragment.graph.data_blocks {
        target.graph.data_blocks.insert(name.clone(), value.clone());
    }
    for (name, table) in &fragment.graph.tables {
        target.graph.tables.insert(name.clone(), table.clone());
    }
    for (name, template) in &fragment.graph.templates {
        if ignore_existing_templates && target.graph.templates.contains_key(name) {
            continue;
        }
        target
            .graph
            .templates
            .insert(name.clone(), template.clone());
    }
    for (name, schema) in &fragment.schemas.nodes {
        target.schemas.nodes.insert(name.clone(), schema.clone());
    }
    for (name, schema) in &fragment.schemas.edges {
        target.schemas.edges.insert(name.clone(), schema.clone());
    }
    Ok(())
}

fn check_merge_nodes_edges(
    target: &OgonDocument,
    fragment: &OgonDocument,
    position: Option<OgonPosition>,
    limits: &OgonLimits,
) -> Result<(), OgonError> {
    let total_nodes = target
        .graph
        .nodes
        .len()
        .checked_add(fragment.graph.nodes.len())
        .ok_or_else(|| limit_error(OgonLimitKind::Nodes, position, "переполнение числа узлов"))?;
    if total_nodes > limits.max_nodes {
        return Err(limit_error(
            OgonLimitKind::Nodes,
            position,
            format!(
                "число узлов {} превышает лимит {}",
                total_nodes, limits.max_nodes
            ),
        ));
    }
    for node in &fragment.graph.nodes {
        if target.graph.node_by_id(&node.id).is_some() {
            return Err(OgonError::DuplicateNode {
                id: node.id.clone(),
                position,
            });
        }
    }
    let total_edges = target
        .graph
        .edges
        .len()
        .checked_add(fragment.graph.edges.len())
        .ok_or_else(|| limit_error(OgonLimitKind::Edges, position, "переполнение числа рёбер"))?;
    if total_edges > limits.max_edges {
        return Err(limit_error(
            OgonLimitKind::Edges,
            position,
            format!(
                "число рёбер {} превышает лимит {}",
                total_edges, limits.max_edges
            ),
        ));
    }
    Ok(())
}

fn check_merge_blocks_tables(
    target: &OgonDocument,
    fragment: &OgonDocument,
    position: Option<OgonPosition>,
    limits: &OgonLimits,
) -> Result<(), OgonError> {
    let total_blocks = target
        .graph
        .data_blocks
        .len()
        .checked_add(fragment.graph.data_blocks.len())
        .ok_or_else(|| {
            limit_error(
                OgonLimitKind::DataBlocks,
                position,
                "переполнение числа блоков @data",
            )
        })?;
    if total_blocks > limits.max_data_blocks {
        return Err(limit_error(
            OgonLimitKind::DataBlocks,
            position,
            format!(
                "число блоков @data {} превышает лимит {}",
                total_blocks, limits.max_data_blocks
            ),
        ));
    }
    for name in fragment.graph.data_blocks.keys() {
        if target.graph.data_blocks.contains_key(name) {
            return Err(OgonError::DuplicateItem {
                kind: "блок данных",
                name: name.clone(),
                position,
            });
        }
    }
    let total_tables = target
        .graph
        .tables
        .len()
        .checked_add(fragment.graph.tables.len())
        .ok_or_else(|| limit_error(OgonLimitKind::Tables, position, "переполнение числа таблиц"))?;
    if total_tables > limits.max_tables {
        return Err(limit_error(
            OgonLimitKind::Tables,
            position,
            format!(
                "число таблиц {} превышает лимит {}",
                total_tables, limits.max_tables
            ),
        ));
    }
    for name in fragment.graph.tables.keys() {
        if target.graph.tables.contains_key(name) {
            return Err(OgonError::DuplicateItem {
                kind: "таблица",
                name: name.clone(),
                position,
            });
        }
    }
    Ok(())
}

fn check_merge_templates_schemas(
    target: &OgonDocument,
    fragment: &OgonDocument,
    position: Option<OgonPosition>,
    limits: &OgonLimits,
    ignore_existing_templates: bool,
) -> Result<(), OgonError> {
    let new_templates = fragment
        .graph
        .templates
        .keys()
        .filter(|name| !(ignore_existing_templates && target.graph.templates.contains_key(*name)))
        .count();
    let total_templates = target
        .graph
        .templates
        .len()
        .checked_add(new_templates)
        .ok_or_else(|| {
            limit_error(
                OgonLimitKind::Templates,
                position,
                "переполнение числа шаблонов",
            )
        })?;
    if total_templates > limits.max_templates {
        return Err(limit_error(
            OgonLimitKind::Templates,
            position,
            format!(
                "число шаблонов {} превышает лимит {}",
                total_templates, limits.max_templates
            ),
        ));
    }
    for name in fragment.graph.templates.keys() {
        if target.graph.templates.contains_key(name) && !ignore_existing_templates {
            return Err(OgonError::DuplicateItem {
                kind: "шаблон",
                name: name.clone(),
                position,
            });
        }
    }
    for name in fragment.schemas.nodes.keys() {
        if target.schemas.nodes.contains_key(name) {
            return Err(OgonError::DuplicateItem {
                kind: "схема узла",
                name: name.clone(),
                position,
            });
        }
    }
    for name in fragment.schemas.edges.keys() {
        if target.schemas.edges.contains_key(name) {
            return Err(OgonError::DuplicateItem {
                kind: "схема ребра",
                name: name.clone(),
                position,
            });
        }
    }
    let total_schemas = target
        .schemas
        .len()
        .checked_add(fragment.schemas.len())
        .ok_or_else(|| limit_error(OgonLimitKind::Schemas, position, "переполнение числа схем"))?;
    if total_schemas > limits.max_schemas {
        return Err(limit_error(
            OgonLimitKind::Schemas,
            position,
            format!(
                "число схем {} превышает лимит {}",
                total_schemas, limits.max_schemas
            ),
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Parser
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct ParserCheckpoint {
    pos: usize,
    line: usize,
    column: usize,
    tokens: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RawEndpoint {
    node_id: String,
    port: u32,
    role: Option<OgonRole>,
}

struct ParserInit {
    current_dir: Option<PathBuf>,
    root: Option<PathBuf>,
    include_stack: Vec<PathBuf>,
    include_count: usize,
    include_total_bytes: usize,
    include_depth: usize,
    template_depth: usize,
}

struct PreparedInclude {
    root: PathBuf,
    canonical: PathBuf,
    content: String,
    new_count: usize,
    new_total: usize,
    new_depth: usize,
}

struct Parser<'a> {
    src: &'a str,
    pos: usize,
    line: usize,
    column: usize,
    options: &'a OgonParseOptions,
    tokens: usize,
    current_dir: Option<PathBuf>,
    root: Option<PathBuf>,
    include_stack: Vec<PathBuf>,
    include_count: usize,
    include_total_bytes: usize,
    include_depth: usize,
    template_depth: usize,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str, options: &'a OgonParseOptions, init: ParserInit) -> Self {
        Self {
            src,
            pos: 0,
            line: 1,
            column: 1,
            options,
            tokens: 0,
            current_dir: init.current_dir,
            root: init.root,
            include_stack: init.include_stack,
            include_count: init.include_count,
            include_total_bytes: init.include_total_bytes,
            include_depth: init.include_depth,
            template_depth: init.template_depth,
        }
    }

    fn limits(&self) -> &'a OgonLimits {
        &self.options.limits
    }

    fn position(&self) -> OgonPosition {
        OgonPosition {
            line: self.line,
            column: self.column,
            offset: self.pos,
        }
    }

    fn checkpoint(&self) -> ParserCheckpoint {
        ParserCheckpoint {
            pos: self.pos,
            line: self.line,
            column: self.column,
            tokens: self.tokens,
        }
    }

    fn restore(&mut self, checkpoint: ParserCheckpoint) {
        self.pos = checkpoint.pos;
        self.line = checkpoint.line;
        self.column = checkpoint.column;
        self.tokens = checkpoint.tokens;
    }

    fn peek(&self) -> Option<char> {
        self.src
            .get(self.pos..)
            .and_then(|rest| rest.chars().next())
    }

    fn starts_with(&self, text: &str) -> bool {
        self.src
            .get(self.pos..)
            .is_some_and(|rest| rest.starts_with(text))
    }

    fn bump(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos = self.pos.saturating_add(ch.len_utf8());
        if ch == '\n' {
            self.line = self.line.saturating_add(1);
            self.column = 1;
        } else {
            self.column = self.column.saturating_add(1);
        }
        Some(ch)
    }

    fn tick(&mut self, position: OgonPosition) -> Result<(), OgonError> {
        let tokens = self.tokens.checked_add(1).ok_or_else(|| {
            limit_error(
                OgonLimitKind::Tokens,
                Some(position),
                "переполнение счётчика токенов",
            )
        })?;
        self.tokens = tokens;
        if tokens > self.limits().max_tokens {
            return Err(limit_error(
                OgonLimitKind::Tokens,
                Some(position),
                format!(
                    "число токенов {} превышает лимит {}",
                    tokens,
                    self.limits().max_tokens
                ),
            ));
        }
        Ok(())
    }

    fn skip_horizontal(&mut self) {
        while let Some(ch) = self.peek() {
            if ch == ' ' || ch == '\t' || ch == '\r' {
                self.bump();
            } else {
                break;
            }
        }
    }

    fn skip_trivia(&mut self) -> Result<(), OgonError> {
        loop {
            match self.peek() {
                Some(' ' | '\t' | '\n' | '\r') => {
                    self.bump();
                }
                Some('/') if self.starts_with("//") => {
                    let position = self.position();
                    self.tick(position)?;
                    self.bump();
                    self.bump();
                    while let Some(ch) = self.peek() {
                        self.bump();
                        if ch == '\n' {
                            break;
                        }
                    }
                }
                Some('/') if self.starts_with("/*") => {
                    let position = self.position();
                    self.tick(position)?;
                    self.bump();
                    self.bump();
                    let mut closed = false;
                    while let Some(ch) = self.peek() {
                        if ch == '*' && self.starts_with("*/") {
                            self.bump();
                            self.bump();
                            closed = true;
                            break;
                        }
                        self.bump();
                    }
                    if !closed {
                        return Err(syntax_error(position, "незакрытый блочный комментарий"));
                    }
                }
                _ => break,
            }
        }
        Ok(())
    }

    fn expect_char(&mut self, expected: char, message: &str) -> Result<(), OgonError> {
        match self.peek() {
            Some(ch) if ch == expected => {
                self.bump();
                Ok(())
            }
            _ => Err(syntax_error(self.position(), message)),
        }
    }

    fn parse_identifier_token(&mut self) -> Result<(String, OgonPosition), OgonError> {
        let position = self.position();
        let first = match self.peek() {
            Some(ch) if is_identifier_start(ch) => ch,
            _ => return Err(syntax_error(position, "ожидался идентификатор")),
        };
        let max_bytes = self.limits().max_identifier_bytes;
        self.tick(position)?;
        let mut text = String::new();
        text.push(first);
        self.bump();
        while let Some(ch) = self.peek() {
            if !is_identifier_continue(ch) {
                break;
            }
            let next_len = text.len().saturating_add(ch.len_utf8());
            if next_len > max_bytes {
                return Err(limit_error(
                    OgonLimitKind::IdentifierBytes,
                    Some(position),
                    format!("длина идентификатора превышает лимит {max_bytes}"),
                ));
            }
            text.push(ch);
            self.bump();
        }
        if text.len() > max_bytes {
            return Err(limit_error(
                OgonLimitKind::IdentifierBytes,
                Some(position),
                format!("длина идентификатора превышает лимит {max_bytes}"),
            ));
        }
        Ok((text, position))
    }

    fn parse_id_or_number_token(&mut self) -> Result<(String, OgonPosition), OgonError> {
        let position = self.position();
        match self.peek() {
            Some('-' | '0'..='9') => {
                self.tick(position)?;
                let max_bytes = self.limits().max_identifier_bytes;
                let mut text = String::new();
                if self.peek() == Some('-') {
                    text.push('-');
                    self.bump();
                    if !matches!(self.peek(), Some(ch) if ch.is_ascii_digit()) {
                        return Err(syntax_error(
                            position,
                            "некорректный числовой идентификатор",
                        ));
                    }
                }
                while let Some(ch) = self.peek() {
                    if !ch.is_ascii_digit() {
                        break;
                    }
                    if text.len().saturating_add(1) > max_bytes {
                        return Err(limit_error(
                            OgonLimitKind::IdentifierBytes,
                            Some(position),
                            format!("длина идентификатора превышает лимит {max_bytes}"),
                        ));
                    }
                    text.push(ch);
                    self.bump();
                }
                if let Some(next) = self.peek() {
                    if is_identifier_continue(next) {
                        return Err(syntax_error(
                            position,
                            "некорректный числовой идентификатор",
                        ));
                    }
                }
                Ok((text, position))
            }
            _ => self.parse_identifier_token(),
        }
    }

    fn read_hex4(&mut self, start: OgonPosition) -> Result<u16, OgonError> {
        let mut value = 0u16;
        for _ in 0..4 {
            let Some(ch) = self.peek() else {
                return Err(syntax_error(
                    start,
                    "незавершённая \\u escape-последовательность",
                ));
            };
            let Some(digit) = ch.to_digit(16) else {
                return Err(syntax_error(
                    start,
                    "некорректная \\u escape-последовательность",
                ));
            };
            value = (value << 4) | (digit as u16);
            self.bump();
        }
        Ok(value)
    }

    fn decode_unicode_escape(&mut self, escape_pos: OgonPosition) -> Result<char, OgonError> {
        let first = self.read_hex4(escape_pos)?;
        if (0xd800..=0xdbff).contains(&first) {
            if !self.starts_with("\\u") {
                return Err(syntax_error(
                    escape_pos,
                    "старший суррогат без парного младшего",
                ));
            }
            self.bump();
            self.bump();
            let second = self.read_hex4(escape_pos)?;
            if !(0xdc00..=0xdfff).contains(&second) {
                return Err(syntax_error(
                    escape_pos,
                    "некорректная суррогатная пара \\u",
                ));
            }
            let combined =
                0x10000u32 + ((u32::from(first) - 0xd800) << 10) + (u32::from(second) - 0xdc00);
            return char::from_u32(combined)
                .ok_or_else(|| syntax_error(escape_pos, "недопустимая кодовая точка \\u"));
        }
        if (0xdc00..=0xdfff).contains(&first) {
            return Err(syntax_error(
                escape_pos,
                "младший суррогат без парного старшего",
            ));
        }
        char::from_u32(u32::from(first))
            .ok_or_else(|| syntax_error(escape_pos, "недопустимая кодовая точка \\u"))
    }

    fn parse_string_token(&mut self) -> Result<(String, OgonPosition), OgonError> {
        let start = self.position();
        if self.peek() != Some('"') {
            return Err(syntax_error(start, "ожидалась строка в двойных кавычках"));
        }
        self.tick(start)?;
        self.bump();
        let max_bytes = self.limits().max_string_bytes;
        let mut text = String::new();
        loop {
            let Some(ch) = self.peek() else {
                return Err(syntax_error(start, "незакрытая строка"));
            };
            if ch == '"' {
                self.bump();
                return Ok((text, start));
            }
            if ch == '\\' {
                let escape_pos = self.position();
                self.bump();
                let Some(escape) = self.peek() else {
                    return Err(syntax_error(
                        escape_pos,
                        "незавершённая escape-последовательность",
                    ));
                };
                let decoded = match escape {
                    '"' => {
                        self.bump();
                        '"'
                    }
                    '\\' => {
                        self.bump();
                        '\\'
                    }
                    '/' => {
                        self.bump();
                        '/'
                    }
                    'b' => {
                        self.bump();
                        '\u{08}'
                    }
                    'f' => {
                        self.bump();
                        '\u{0c}'
                    }
                    'n' => {
                        self.bump();
                        '\n'
                    }
                    'r' => {
                        self.bump();
                        '\r'
                    }
                    't' => {
                        self.bump();
                        '\t'
                    }
                    'u' => {
                        self.bump();
                        self.decode_unicode_escape(escape_pos)?
                    }
                    other => {
                        return Err(syntax_error(
                            escape_pos,
                            format!("неизвестная escape-последовательность «\\{other}»"),
                        ))
                    }
                };
                if text.len().saturating_add(decoded.len_utf8()) > max_bytes {
                    return Err(limit_error(
                        OgonLimitKind::StringBytes,
                        Some(start),
                        format!("длина строки превышает лимит {max_bytes} байт"),
                    ));
                }
                text.push(decoded);
                continue;
            }
            if ch < '\u{20}' || ch == '\u{7f}' {
                return Err(syntax_error(
                    self.position(),
                    "неэкранированный управляющий символ в строке",
                ));
            }
            if text.len().saturating_add(ch.len_utf8()) > max_bytes {
                return Err(limit_error(
                    OgonLimitKind::StringBytes,
                    Some(start),
                    format!("длина строки превышает лимит {max_bytes} байт"),
                ));
            }
            text.push(ch);
            self.bump();
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<OgonValue, OgonError> {
        if depth > self.limits().max_depth {
            return Err(limit_error(
                OgonLimitKind::Depth,
                Some(self.position()),
                format!(
                    "глубина значения превышает лимит {}",
                    self.limits().max_depth
                ),
            ));
        }
        self.skip_trivia()?;
        let position = self.position();
        let Some(ch) = self.peek() else {
            return Err(syntax_error(position, "ожидалось значение"));
        };
        match ch {
            '"' => {
                let (text, _) = self.parse_string_token()?;
                Ok(OgonValue::String(text))
            }
            '[' => self.parse_array(depth),
            '{' => self.parse_object(depth),
            '(' => self.parse_paren_value(depth),
            '-' | '0'..='9' => self.parse_number_token(),
            _ => {
                if self.starts_with("BASE64:") {
                    self.parse_base64_token(position)
                } else {
                    self.parse_word_or_ref_token(position)
                }
            }
        }
    }

    fn parse_number_token(&mut self) -> Result<OgonValue, OgonError> {
        let position = self.position();
        self.tick(position)?;
        let start_offset = self.pos;
        let mut is_float = false;
        if self.peek() == Some('-') {
            self.bump();
        }
        let mut any_digit = false;
        while let Some(ch) = self.peek() {
            if ch.is_ascii_digit() {
                any_digit = true;
                self.bump();
            } else {
                break;
            }
        }
        if !any_digit {
            return Err(syntax_error(position, "ожидалась цифра в числе"));
        }
        if self.peek() == Some('.') {
            is_float = true;
            self.bump();
            let mut fractional = false;
            while let Some(ch) = self.peek() {
                if ch.is_ascii_digit() {
                    fractional = true;
                    self.bump();
                } else {
                    break;
                }
            }
            if !fractional {
                return Err(syntax_error(position, "ожидалась дробная часть числа"));
            }
        }
        if matches!(self.peek(), Some('e' | 'E')) {
            is_float = true;
            self.bump();
            if matches!(self.peek(), Some('+' | '-')) {
                self.bump();
            }
            let mut exponent_digit = false;
            while let Some(ch) = self.peek() {
                if ch.is_ascii_digit() {
                    exponent_digit = true;
                    self.bump();
                } else {
                    break;
                }
            }
            if !exponent_digit {
                return Err(syntax_error(position, "ожидалась цифра в экспоненте"));
            }
        }
        if let Some(next) = self.peek() {
            if !is_value_delimiter(next) {
                return Err(syntax_error(position, "недопустимый символ после числа"));
            }
        }
        let token = self.src.get(start_offset..self.pos).unwrap_or("");
        if is_float {
            match token.parse::<f64>() {
                Ok(value) if value.is_finite() => Ok(OgonValue::Float(value)),
                Ok(_) => Err(OgonError::InvalidValue {
                    position,
                    message: format!("число «{token}» выходит за диапазон конечного float"),
                }),
                Err(_) => Err(syntax_error(
                    position,
                    format!("некорректное число «{token}»"),
                )),
            }
        } else {
            match token.parse::<i64>() {
                Ok(value) => Ok(OgonValue::Int(value)),
                Err(_) => Err(OgonError::InvalidValue {
                    position,
                    message: format!("целое число «{token}» вне диапазона i64"),
                }),
            }
        }
    }

    fn keyword_followed_by_delimiter(&self, keyword: &str) -> bool {
        if !self.starts_with(keyword) {
            return false;
        }
        match self
            .src
            .get(self.pos.saturating_add(keyword.len())..)
            .and_then(|rest| rest.chars().next())
        {
            Some(next) => is_value_delimiter(next),
            None => true,
        }
    }

    fn consume_ascii(&mut self, text: &str) {
        for _ in text.chars() {
            self.bump();
        }
    }

    fn parse_word_or_ref_token(&mut self, position: OgonPosition) -> Result<OgonValue, OgonError> {
        if self.keyword_followed_by_delimiter("true") {
            self.tick(position)?;
            self.consume_ascii("true");
            return Ok(OgonValue::Bool(true));
        }
        if self.keyword_followed_by_delimiter("false") {
            self.tick(position)?;
            self.consume_ascii("false");
            return Ok(OgonValue::Bool(false));
        }
        if self.keyword_followed_by_delimiter("null") {
            self.tick(position)?;
            self.consume_ascii("null");
            return Ok(OgonValue::Null);
        }
        let start_offset = self.pos;
        let mut end_offset = self.pos;
        while let Some(ch) = self.peek() {
            if is_value_delimiter(ch) || matches!(ch, '(' | '[' | '{' | '"') {
                break;
            }
            end_offset = self.pos.saturating_add(ch.len_utf8());
            self.bump();
        }
        let token = self.src.get(start_offset..end_offset).unwrap_or("");
        if token.contains("://") {
            let max_bytes = self.limits().max_string_bytes;
            if token.len() > max_bytes {
                return Err(limit_error(
                    OgonLimitKind::StringBytes,
                    Some(position),
                    format!("ссылка превышает лимит {max_bytes} байт"),
                ));
            }
            self.tick(position)?;
            if let Err(reason) = is_ref_uri(token) {
                return Err(OgonError::InvalidReference {
                    position,
                    reference: token.to_owned(),
                    message: reason.to_owned(),
                });
            }
            return Ok(OgonValue::Ref(token.to_owned()));
        }
        if token.is_empty() {
            return Err(syntax_error(position, "неожиданный символ в значении"));
        }
        Err(syntax_error(
            position,
            format!("неизвестный литерал или значение «{token}»"),
        ))
    }

    fn parse_base64_token(&mut self, position: OgonPosition) -> Result<OgonValue, OgonError> {
        self.tick(position)?;
        self.consume_ascii("BASE64:");
        let start_offset = self.pos;
        let mut end_offset = self.pos;
        while let Some(ch) = self.peek() {
            if ch.is_ascii_alphanumeric() || ch == '+' || ch == '/' || ch == '=' {
                end_offset = self.pos.saturating_add(ch.len_utf8());
                self.bump();
            } else {
                break;
            }
        }
        if let Some(next) = self.peek() {
            if !is_value_delimiter(next) {
                return Err(OgonError::Base64 {
                    position,
                    message: "недопустимый символ в Base64".to_owned(),
                });
            }
        }
        let token = self.src.get(start_offset..end_offset).unwrap_or("");
        let max_bytes = self.limits().max_base64_bytes;
        if token.len() > max_bytes {
            return Err(limit_error(
                OgonLimitKind::Base64Bytes,
                Some(position),
                format!(
                    "размер Base64 {} превышает лимит {max_bytes} байт",
                    token.len()
                ),
            ));
        }
        let decoded = decode_base64_inner(token)
            .map_err(|message| OgonError::Base64 { position, message })?;
        if decoded.len() > max_bytes {
            return Err(limit_error(
                OgonLimitKind::Base64Bytes,
                Some(position),
                format!(
                    "декодированный размер Base64 {} превышает лимит {max_bytes} байт",
                    decoded.len()
                ),
            ));
        }
        Ok(OgonValue::Base64(decoded))
    }

    fn parse_object_key(&mut self) -> Result<(String, OgonPosition), OgonError> {
        let position = self.position();
        let key = if self.peek() == Some('"') {
            let (text, string_pos) = self.parse_string_token()?;
            if text.is_empty() {
                return Err(OgonError::InvalidValue {
                    position: string_pos,
                    message: "ключ не может быть пустым".to_owned(),
                });
            }
            text
        } else {
            let (text, _) = self.parse_identifier_token()?;
            text
        };
        if key.len() > self.limits().max_string_bytes {
            return Err(limit_error(
                OgonLimitKind::StringBytes,
                Some(position),
                "ключ превышает лимит длины строки",
            ));
        }
        Ok((key, position))
    }

    fn parse_array(&mut self, depth: usize) -> Result<OgonValue, OgonError> {
        let start = self.position();
        self.expect_char('[', "ожидался символ '['")?;
        self.skip_trivia()?;
        if self.peek() == Some(']') {
            self.bump();
            return Ok(OgonValue::Array(Vec::new()));
        }
        let mut items = Vec::new();
        loop {
            let item = self.parse_value(depth.saturating_add(1))?;
            if items.len() >= self.limits().max_container_entries {
                return Err(limit_error(
                    OgonLimitKind::ContainerEntries,
                    Some(start),
                    format!(
                        "число элементов массива превышает лимит {}",
                        self.limits().max_container_entries
                    ),
                ));
            }
            items.push(item);
            self.skip_trivia()?;
            match self.peek() {
                Some(',') => {
                    self.bump();
                    self.skip_trivia()?;
                    if self.peek() == Some(']') {
                        return Err(syntax_error(self.position(), "висячая запятая в массиве"));
                    }
                }
                Some(']') => {
                    self.bump();
                    return Ok(OgonValue::Array(items));
                }
                Some(_) => {
                    return Err(syntax_error(
                        self.position(),
                        "ожидалась ',' или ']' в массиве",
                    ))
                }
                None => return Err(syntax_error(start, "незакрытый массив")),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<OgonValue, OgonError> {
        let start = self.position();
        self.expect_char('{', "ожидался символ '{'")?;
        self.skip_trivia()?;
        if self.peek() == Some('}') {
            self.bump();
            return Ok(OgonValue::Object(BTreeMap::new()));
        }
        let mut map = BTreeMap::new();
        loop {
            self.skip_trivia()?;
            let (key, key_pos) = self.parse_object_key()?;
            self.skip_trivia()?;
            if self.peek() == Some('=') {
                self.bump();
            } else if self.peek() != Some('{') {
                return Err(syntax_error(
                    self.position(),
                    "ожидался '=' или '{' после ключа объекта",
                ));
            }
            let value = self.parse_value(depth.saturating_add(1))?;
            if map.contains_key(&key) {
                return Err(OgonError::DuplicateAttribute {
                    key,
                    position: key_pos,
                });
            }
            if map.len() >= self.limits().max_container_entries {
                return Err(limit_error(
                    OgonLimitKind::ContainerEntries,
                    Some(key_pos),
                    format!(
                        "число элементов объекта превышает лимит {}",
                        self.limits().max_container_entries
                    ),
                ));
            }
            map.insert(key, value);
            self.skip_trivia()?;
            match self.peek() {
                Some('}') => {
                    self.bump();
                    return Ok(OgonValue::Object(map));
                }
                Some(',') => {
                    self.bump();
                    self.skip_trivia()?;
                    if self.peek() == Some('}') {
                        return Err(syntax_error(self.position(), "висячая запятая в объекте"));
                    }
                }
                Some(_) => {}
                None => return Err(syntax_error(start, "незакрытый объект")),
            }
        }
    }

    fn parse_paren_value(&mut self, depth: usize) -> Result<OgonValue, OgonError> {
        let start = self.position();
        self.expect_char('(', "ожидался символ '('")?;
        let after_open = self.checkpoint();
        self.skip_trivia()?;
        if self.peek() == Some(')') {
            self.bump();
            return Ok(OgonValue::Array(Vec::new()));
        }
        if let Some(map) = self.try_parse_paren_object(depth)? {
            return Ok(OgonValue::Object(map));
        }
        self.restore(after_open);
        self.skip_trivia()?;
        let mut items = Vec::new();
        loop {
            let item = self.parse_value(depth.saturating_add(1))?;
            if items.len() >= self.limits().max_container_entries {
                return Err(limit_error(
                    OgonLimitKind::ContainerEntries,
                    Some(start),
                    format!(
                        "число элементов кортежа превышает лимит {}",
                        self.limits().max_container_entries
                    ),
                ));
            }
            items.push(item);
            self.skip_trivia()?;
            match self.peek() {
                Some(',') => {
                    self.bump();
                    self.skip_trivia()?;
                    if self.peek() == Some(')') {
                        return Err(syntax_error(self.position(), "висячая запятая в кортеже"));
                    }
                }
                Some(')') => {
                    self.bump();
                    return Ok(OgonValue::Array(items));
                }
                Some(_) => {
                    return Err(syntax_error(
                        self.position(),
                        "ожидалась ',' или ')' в кортеже",
                    ))
                }
                None => return Err(syntax_error(start, "незакрытый кортеж")),
            }
        }
    }

    fn try_parse_paren_object(
        &mut self,
        depth: usize,
    ) -> Result<Option<BTreeMap<String, OgonValue>>, OgonError> {
        let attempt = self.checkpoint();
        let key_pos = self.position();
        let key = match self.peek() {
            Some('"') => {
                let Ok((text, _)) = self.parse_string_token() else {
                    self.restore(attempt);
                    return Ok(None);
                };
                if text.is_empty() {
                    self.restore(attempt);
                    return Ok(None);
                }
                text
            }
            Some(ch) if is_identifier_start(ch) => {
                let Ok((text, _)) = self.parse_identifier_token() else {
                    self.restore(attempt);
                    return Ok(None);
                };
                text
            }
            _ => return Ok(None),
        };
        if key.len() > self.limits().max_string_bytes {
            self.restore(attempt);
            return Ok(None);
        }
        self.skip_trivia()?;
        if self.peek() != Some('=') {
            self.restore(attempt);
            return Ok(None);
        }
        self.bump();
        let value = self.parse_value(depth.saturating_add(1))?;
        let mut map = BTreeMap::new();
        map.insert(key, value);
        loop {
            self.skip_trivia()?;
            match self.peek() {
                Some(')') => {
                    self.bump();
                    return Ok(Some(map));
                }
                Some(',') => {
                    self.bump();
                    self.skip_trivia()?;
                    if self.peek() == Some(')') {
                        return Err(syntax_error(self.position(), "висячая запятая в объекте"));
                    }
                }
                Some(_) => {}
                None => return Err(syntax_error(key_pos, "незакрытый объект")),
            }
            self.skip_trivia()?;
            let (next_key, next_pos) = self.parse_object_key()?;
            self.skip_trivia()?;
            if self.peek() == Some('=') {
                self.bump();
            } else if self.peek() != Some('{') {
                return Err(syntax_error(
                    self.position(),
                    "ожидался '=' или '{' после ключа объекта",
                ));
            }
            let next_value = self.parse_value(depth.saturating_add(1))?;
            if map.contains_key(&next_key) {
                return Err(OgonError::DuplicateAttribute {
                    key: next_key,
                    position: next_pos,
                });
            }
            if map.len() >= self.limits().max_container_entries {
                return Err(limit_error(
                    OgonLimitKind::ContainerEntries,
                    Some(next_pos),
                    format!(
                        "число элементов объекта превышает лимит {}",
                        self.limits().max_container_entries
                    ),
                ));
            }
            map.insert(next_key, next_value);
        }
    }

    fn parse_attribute_list(
        &mut self,
        depth: usize,
    ) -> Result<BTreeMap<String, OgonValue>, OgonError> {
        let start = self.position();
        self.expect_char('(', "ожидался символ '('")?;
        self.skip_trivia()?;
        let mut map = BTreeMap::new();
        if self.peek() == Some(')') {
            self.bump();
            return Ok(map);
        }
        loop {
            self.skip_trivia()?;
            if self.peek().is_none() {
                return Err(syntax_error(start, "незакрытый список атрибутов"));
            }
            let key_pos = self.position();
            let key = if self.peek() == Some('"') {
                let (text, string_pos) = self.parse_string_token()?;
                if text.is_empty() {
                    return Err(OgonError::InvalidValue {
                        position: string_pos,
                        message: "ключ атрибута не может быть пустым".to_owned(),
                    });
                }
                text
            } else {
                let (text, _) = self.parse_identifier_token()?;
                text
            };
            if key.len() > self.limits().max_string_bytes {
                return Err(limit_error(
                    OgonLimitKind::StringBytes,
                    Some(key_pos),
                    "ключ атрибута превышает лимит длины строки",
                ));
            }
            self.skip_trivia()?;
            self.expect_char('=', "ожидался '=' после ключа атрибута")?;
            let value = self.parse_value(depth)?;
            if map.contains_key(&key) {
                return Err(OgonError::DuplicateAttribute {
                    key,
                    position: key_pos,
                });
            }
            if map.len() >= self.limits().max_attributes_per_item {
                return Err(limit_error(
                    OgonLimitKind::ItemAttributes,
                    Some(key_pos),
                    format!(
                        "число атрибутов превышает лимит {}",
                        self.limits().max_attributes_per_item
                    ),
                ));
            }
            map.insert(key, value);
            self.skip_trivia()?;
            match self.peek() {
                Some(',') => {
                    self.bump();
                    self.skip_trivia()?;
                    if self.peek() == Some(')') {
                        return Err(syntax_error(
                            self.position(),
                            "висячая запятая в списке атрибутов",
                        ));
                    }
                }
                Some(')') => {
                    self.bump();
                    return Ok(map);
                }
                Some(_) => {}
                None => return Err(syntax_error(start, "незакрытый список атрибутов")),
            }
        }
    }

    fn parse_tag_groups(&mut self, tags: &mut Vec<String>) -> Result<(), OgonError> {
        loop {
            self.skip_trivia()?;
            if self.peek() != Some('[') {
                break;
            }
            let bracket_pos = self.position();
            self.bump();
            self.skip_trivia()?;
            if self.peek() == Some(']') {
                return Err(syntax_error(bracket_pos, "пустой список тегов"));
            }
            loop {
                self.skip_trivia()?;
                let tag_pos = self.position();
                let tag = if self.peek() == Some('"') {
                    let (text, string_pos) = self.parse_string_token()?;
                    if text.is_empty() {
                        return Err(OgonError::InvalidValue {
                            position: string_pos,
                            message: "тег не может быть пустым".to_owned(),
                        });
                    }
                    text
                } else {
                    let (text, _) = self.parse_identifier_token()?;
                    text
                };
                if tags.len() >= self.limits().max_tags_per_item {
                    return Err(limit_error(
                        OgonLimitKind::ItemTags,
                        Some(tag_pos),
                        format!(
                            "число тегов превышает лимит {}",
                            self.limits().max_tags_per_item
                        ),
                    ));
                }
                tags.push(tag);
                self.skip_trivia()?;
                match self.peek() {
                    Some(',') => {
                        self.bump();
                        self.skip_trivia()?;
                        if self.peek() == Some(']') {
                            return Err(syntax_error(
                                self.position(),
                                "висячая запятая в списке тегов",
                            ));
                        }
                    }
                    Some(']') => {
                        self.bump();
                        break;
                    }
                    Some(_) => {}
                    None => return Err(syntax_error(bracket_pos, "незакрытый список тегов")),
                }
            }
        }
        Ok(())
    }

    fn parse_document_into(
        &mut self,
        document: &mut OgonDocument,
        lenient: bool,
    ) -> Result<Vec<OgonError>, OgonError> {
        if self.src.len() > self.limits().max_input_bytes {
            return Err(limit_error(
                OgonLimitKind::InputBytes,
                None,
                format!(
                    "размер входных данных {} превышает лимит {} байт",
                    self.src.len(),
                    self.limits().max_input_bytes
                ),
            ));
        }
        let mut errors = Vec::new();
        loop {
            self.skip_trivia()?;
            if self.peek().is_none() {
                break;
            }
            let checkpoint = self.checkpoint();
            if let Err(error) = self.parse_statement(document) {
                if lenient
                    && !matches!(
                        error,
                        OgonError::Limit { .. }
                            | OgonError::Io { .. }
                            | OgonError::IncludeNotAllowed { .. }
                            | OgonError::IncludeUnsafe { .. }
                            | OgonError::IncludeIo { .. }
                            | OgonError::IncludeCycle { .. }
                    )
                {
                    errors.push(error);
                    self.restore(checkpoint);
                    let mut advanced = false;
                    while let Some(ch) = self.bump() {
                        advanced = true;
                        if ch == '\n' {
                            break;
                        }
                    }
                    if !advanced && self.peek().is_none() {
                        break;
                    }
                } else {
                    return Err(error);
                }
            }
        }
        Ok(errors)
    }

    fn parse_statement(&mut self, document: &mut OgonDocument) -> Result<(), OgonError> {
        match self.peek() {
            Some('@') => self.parse_at_statement(document),
            Some('#') => {
                let hash_pos = self.position();
                self.bump();
                if self.peek() == Some('!') {
                    self.bump();
                    self.parse_metadata(document, hash_pos)
                } else {
                    self.skip_trivia()?;
                    self.parse_edge_statement(document)
                }
            }
            Some(_) => {
                self.skip_trivia()?;
                self.parse_edge_statement(document)
            }
            None => Ok(()),
        }
    }

    fn parse_at_statement(&mut self, document: &mut OgonDocument) -> Result<(), OgonError> {
        self.bump();
        let (keyword, keyword_pos) = self.parse_identifier_token()?;
        match keyword.as_str() {
            "data" => self.parse_data_block(document),
            "table" => self.parse_table_block(document),
            "include" => self.parse_include(document),
            "template" => self.parse_template_def(document),
            "use" => self.parse_template_use(document),
            "schema" => self.parse_schema_block(document),
            _ => self.parse_node_after_type(document, keyword, keyword_pos),
        }
    }

    fn parse_node_after_type(
        &mut self,
        document: &mut OgonDocument,
        type_name: String,
        type_pos: OgonPosition,
    ) -> Result<(), OgonError> {
        self.skip_trivia()?;
        let mut id: Option<String> = None;
        match self.peek() {
            Some('"') => {
                let (text, string_pos) = self.parse_string_token()?;
                if text.is_empty() {
                    return Err(OgonError::InvalidValue {
                        position: string_pos,
                        message: "идентификатор узла не может быть пустым".to_owned(),
                    });
                }
                if text.len() > self.limits().max_string_bytes {
                    return Err(limit_error(
                        OgonLimitKind::StringBytes,
                        Some(string_pos),
                        "идентификатор узла превышает лимит длины строки",
                    ));
                }
                id = Some(text);
            }
            Some(ch) if ch == '-' || ch.is_ascii_digit() || is_identifier_start(ch) => {
                let (text, _) = self.parse_id_or_number_token()?;
                id = Some(text);
            }
            _ => {}
        }
        let mut tags = Vec::new();
        self.parse_tag_groups(&mut tags)?;
        self.skip_trivia()?;
        let mut attributes = BTreeMap::new();
        if self.peek() == Some('(') {
            attributes = self.parse_attribute_list(0)?;
        }
        self.parse_tag_groups(&mut tags)?;
        if let Some(id) = id {
            let limits = self.limits();
            if document.graph.nodes.len() >= limits.max_nodes {
                return Err(limit_error(
                    OgonLimitKind::Nodes,
                    Some(type_pos),
                    format!("число узлов превышает лимит {}", limits.max_nodes),
                ));
            }
            if document.graph.node_by_id(&id).is_some() {
                return Err(OgonError::DuplicateNode {
                    id,
                    position: Some(type_pos),
                });
            }
            document.graph.nodes.push(OgonNode {
                type_name,
                id,
                tags,
                attributes,
            });
        } else {
            let limits = self.limits();
            let mut body = String::new();
            body.push('@');
            body.push_str(&type_name);
            write_tags(&tags, &mut body, limits)?;
            write_attributes(&attributes, &mut body, limits)?;
            if document.graph.templates.len() >= limits.max_templates {
                return Err(limit_error(
                    OgonLimitKind::Templates,
                    Some(type_pos),
                    format!("число шаблонов превышает лимит {}", limits.max_templates),
                ));
            }
            if document.graph.templates.contains_key(&type_name) {
                return Err(OgonError::DuplicateItem {
                    kind: "шаблон",
                    name: type_name,
                    position: Some(type_pos),
                });
            }
            let template = OgonTemplate {
                name: type_name.clone(),
                params: Vec::new(),
                body,
            };
            document.graph.templates.insert(type_name, template);
        }
        Ok(())
    }

    fn parse_metadata_value(&mut self, directive_pos: OgonPosition) -> Result<String, OgonError> {
        self.skip_horizontal();
        match self.peek() {
            Some('"') => {
                let (text, _) = self.parse_string_token()?;
                self.skip_horizontal();
                if self.starts_with("//") {
                    while let Some(ch) = self.bump() {
                        if ch == '\n' {
                            break;
                        }
                    }
                } else if let Some(ch) = self.peek() {
                    if ch != '\n' && ch != '\r' {
                        return Err(syntax_error(
                            self.position(),
                            "лишние символы после значения метаданных",
                        ));
                    }
                }
                Ok(text)
            }
            None | Some('\n' | '\r') => Ok(String::new()),
            Some(_) => {
                let start = self.pos;
                while let Some(ch) = self.peek() {
                    if ch == '\n' || ch == '\r' {
                        break;
                    }
                    self.bump();
                }
                let raw = self.src.get(start..self.pos).unwrap_or("");
                if raw.chars().any(char::is_control) {
                    return Err(syntax_error(
                        directive_pos,
                        "управляющий символ в значении метаданных",
                    ));
                }
                let trimmed = raw.trim_end_matches([' ', '\t']);
                if trimmed.len() > self.limits().max_string_bytes {
                    return Err(limit_error(
                        OgonLimitKind::StringBytes,
                        Some(directive_pos),
                        "значение метаданных превышает лимит длины строки",
                    ));
                }
                Ok(trimmed.to_owned())
            }
        }
    }

    fn parse_metadata(
        &mut self,
        document: &mut OgonDocument,
        hash_pos: OgonPosition,
    ) -> Result<(), OgonError> {
        self.skip_horizontal();
        if matches!(self.peek(), None | Some('\n' | '\r')) {
            return Err(syntax_error(hash_pos, "ожидался ключ метаданных"));
        }
        let (key, key_pos) = self.parse_identifier_token()?;
        if key == "agon" {
            return Err(syntax_error(
                key_pos,
                "неподдерживаемая директива метаданных; используйте #!ogon",
            ));
        }
        let (metadata_key, metadata_pos, value) = if key == "ogon" {
            self.skip_horizontal();
            if matches!(self.peek(), None | Some('\n' | '\r')) {
                return Err(syntax_error(key_pos, "ожидался ключ директивы #!ogon"));
            }
            let (subkey, subkey_pos) = self.parse_identifier_token()?;
            let value = self.parse_metadata_value(key_pos)?;
            (subkey, subkey_pos, value)
        } else {
            let value = self.parse_metadata_value(key_pos)?;
            (key, key_pos, value)
        };
        self.apply_metadata(document, &metadata_key, value, metadata_pos)
    }

    fn apply_metadata(
        &mut self,
        document: &mut OgonDocument,
        key: &str,
        value: String,
        position: OgonPosition,
    ) -> Result<(), OgonError> {
        match key {
            "version" => {
                if document.metadata.version.is_some() {
                    return Err(OgonError::DuplicateMetadata {
                        key: "version".to_owned(),
                        position,
                    });
                }
                if !validate_version_text(&value) {
                    return Err(OgonError::UnsupportedVersion {
                        position,
                        version: value,
                    });
                }
                self.check_metadata_capacity(document, position)?;
                document.metadata.version = Some(value);
            }
            "author" => {
                if document.metadata.author.is_some() {
                    return Err(OgonError::DuplicateMetadata {
                        key: "author".to_owned(),
                        position,
                    });
                }
                self.check_metadata_value(&value, position)?;
                self.check_metadata_capacity(document, position)?;
                document.metadata.author = Some(value);
            }
            "description" => {
                if document.metadata.description.is_some() {
                    return Err(OgonError::DuplicateMetadata {
                        key: "description".to_owned(),
                        position,
                    });
                }
                self.check_metadata_value(&value, position)?;
                self.check_metadata_capacity(document, position)?;
                document.metadata.description = Some(value);
            }
            other => {
                if other.is_empty()
                    || !is_identifier(other)
                    || other.len() > self.limits().max_identifier_bytes
                {
                    return Err(syntax_error(
                        position,
                        format!("некорректный ключ метаданных «{other}»"),
                    ));
                }
                if document.metadata.custom.contains_key(other) {
                    return Err(OgonError::DuplicateMetadata {
                        key: other.to_owned(),
                        position,
                    });
                }
                self.check_metadata_value(&value, position)?;
                self.check_metadata_capacity(document, position)?;
                document.metadata.custom.insert(other.to_owned(), value);
            }
        }
        Ok(())
    }

    fn check_metadata_capacity(
        &self,
        document: &OgonDocument,
        position: OgonPosition,
    ) -> Result<(), OgonError> {
        let max_entries = self.limits().max_metadata_entries;
        if document.metadata.len() >= max_entries {
            return Err(limit_error(
                OgonLimitKind::MetadataEntries,
                Some(position),
                format!("число записей метаданных превышает лимит {max_entries}"),
            ));
        }
        Ok(())
    }

    fn check_metadata_value(&self, value: &str, position: OgonPosition) -> Result<(), OgonError> {
        let max_bytes = self.limits().max_string_bytes;
        if value.len() > max_bytes {
            return Err(limit_error(
                OgonLimitKind::StringBytes,
                Some(position),
                "значение метаданных превышает лимит длины строки",
            ));
        }
        Ok(())
    }

    fn parse_data_block(&mut self, document: &mut OgonDocument) -> Result<(), OgonError> {
        self.skip_trivia()?;
        let (name, name_pos) = self.parse_string_token()?;
        if name.is_empty() {
            return Err(OgonError::InvalidValue {
                position: name_pos,
                message: "имя блока @data не может быть пустым".to_owned(),
            });
        }
        if name.len() > self.limits().max_string_bytes {
            return Err(limit_error(
                OgonLimitKind::StringBytes,
                Some(name_pos),
                "имя блока @data превышает лимит длины строки",
            ));
        }
        if document.graph.data_blocks.contains_key(&name) {
            return Err(OgonError::DuplicateItem {
                kind: "блок данных",
                name,
                position: Some(name_pos),
            });
        }
        if document.graph.data_blocks.len() >= self.limits().max_data_blocks {
            return Err(limit_error(
                OgonLimitKind::DataBlocks,
                Some(name_pos),
                format!(
                    "число блоков @data превышает лимит {}",
                    self.limits().max_data_blocks
                ),
            ));
        }
        self.skip_trivia()?;
        if self.peek() != Some('{') {
            return Err(syntax_error(
                self.position(),
                "ожидался объект '{' после имени блока @data",
            ));
        }
        let value = self.parse_object(0)?;
        document.graph.data_blocks.insert(name, value);
        Ok(())
    }

    fn parse_table_block(&mut self, document: &mut OgonDocument) -> Result<(), OgonError> {
        self.skip_trivia()?;
        let (name, name_pos) = self.parse_string_token()?;
        if name.is_empty() {
            return Err(OgonError::InvalidValue {
                position: name_pos,
                message: "имя таблицы не может быть пустым".to_owned(),
            });
        }
        if name.len() > self.limits().max_string_bytes {
            return Err(limit_error(
                OgonLimitKind::StringBytes,
                Some(name_pos),
                "имя таблицы превышает лимит длины строки",
            ));
        }
        if document.graph.tables.contains_key(&name) {
            return Err(OgonError::DuplicateItem {
                kind: "таблица",
                name,
                position: Some(name_pos),
            });
        }
        if document.graph.tables.len() >= self.limits().max_tables {
            return Err(limit_error(
                OgonLimitKind::Tables,
                Some(name_pos),
                format!("число таблиц превышает лимит {}", self.limits().max_tables),
            ));
        }
        self.skip_trivia()?;
        self.expect_char('{', "ожидался символ '{' блока @table")?;
        let mut columns: Option<Vec<String>> = None;
        let mut rows: Option<Vec<Vec<OgonValue>>> = None;
        loop {
            self.skip_trivia()?;
            if self.peek() == Some('}') {
                self.bump();
                break;
            }
            if self.peek().is_none() {
                return Err(syntax_error(name_pos, "незакрытый блок @table"));
            }
            let (key, key_pos) = self.parse_identifier_token()?;
            self.skip_trivia()?;
            self.expect_char('=', "ожидался '=' в блоке @table")?;
            self.skip_trivia()?;
            let value_pos = self.position();
            let value = self.parse_value(0)?;
            match key.as_str() {
                "columns" => {
                    if columns.is_some() {
                        return Err(OgonError::DuplicateAttribute {
                            key,
                            position: key_pos,
                        });
                    }
                    columns = Some(self.parse_table_columns(value, value_pos)?);
                }
                "rows" => {
                    if rows.is_some() {
                        return Err(OgonError::DuplicateAttribute {
                            key,
                            position: key_pos,
                        });
                    }
                    rows = Some(self.parse_table_rows(value, value_pos)?);
                }
                other => {
                    return Err(syntax_error(
                        key_pos,
                        format!("неизвестный ключ таблицы «{other}» (ожидались columns или rows)"),
                    ))
                }
            }
            self.skip_trivia()?;
            if self.peek() == Some(',') {
                self.bump();
            }
        }
        Self::finish_table_block(document, name, name_pos, columns, rows)
    }

    fn finish_table_block(
        document: &mut OgonDocument,
        name: String,
        name_pos: OgonPosition,
        columns: Option<Vec<String>>,
        rows: Option<Vec<Vec<OgonValue>>>,
    ) -> Result<(), OgonError> {
        let Some(columns) = columns else {
            return Err(OgonError::Schema {
                position: Some(name_pos),
                message: format!("таблица «{name}» не содержит columns"),
            });
        };
        let Some(rows) = rows else {
            return Err(OgonError::Schema {
                position: Some(name_pos),
                message: format!("таблица «{name}» не содержит rows"),
            });
        };
        for row in &rows {
            if row.len() != columns.len() {
                return Err(OgonError::InvalidValue {
                    position: name_pos,
                    message: format!(
                        "строка таблицы «{name}» содержит {} значений вместо {}",
                        row.len(),
                        columns.len()
                    ),
                });
            }
        }
        document.graph.tables.insert(
            name.clone(),
            OgonTable {
                name,
                columns,
                rows,
            },
        );
        Ok(())
    }

    fn parse_table_columns(
        &self,
        value: OgonValue,
        value_pos: OgonPosition,
    ) -> Result<Vec<String>, OgonError> {
        let OgonValue::Array(items) = value else {
            return Err(OgonError::InvalidValue {
                position: value_pos,
                message: "columns должен быть массивом строк".to_owned(),
            });
        };
        if items.len() > self.limits().max_table_columns {
            return Err(limit_error(
                OgonLimitKind::TableColumns,
                Some(value_pos),
                format!(
                    "число колонок {} превышает лимит {}",
                    items.len(),
                    self.limits().max_table_columns
                ),
            ));
        }
        let mut parsed = Vec::with_capacity(items.len());
        let mut seen = BTreeSet::new();
        for item in items {
            let OgonValue::String(column) = item else {
                return Err(OgonError::InvalidValue {
                    position: value_pos,
                    message: "имена колонок должны быть строками".to_owned(),
                });
            };
            if column.len() > self.limits().max_string_bytes {
                return Err(limit_error(
                    OgonLimitKind::StringBytes,
                    Some(value_pos),
                    "имя колонки превышает лимит длины строки",
                ));
            }
            if !seen.insert(column.clone()) {
                return Err(OgonError::InvalidValue {
                    position: value_pos,
                    message: format!("колонка «{column}» повторяется"),
                });
            }
            parsed.push(column);
        }
        Ok(parsed)
    }

    fn parse_table_rows(
        &self,
        value: OgonValue,
        value_pos: OgonPosition,
    ) -> Result<Vec<Vec<OgonValue>>, OgonError> {
        let OgonValue::Array(items) = value else {
            return Err(OgonError::InvalidValue {
                position: value_pos,
                message: "rows должен быть массивом строк".to_owned(),
            });
        };
        if items.len() > self.limits().max_table_rows {
            return Err(limit_error(
                OgonLimitKind::TableRows,
                Some(value_pos),
                format!(
                    "число строк {} превышает лимит {}",
                    items.len(),
                    self.limits().max_table_rows
                ),
            ));
        }
        let mut parsed_rows = Vec::with_capacity(items.len());
        for item in items {
            let OgonValue::Array(cells) = item else {
                return Err(OgonError::InvalidValue {
                    position: value_pos,
                    message: "каждая строка таблицы должна быть массивом".to_owned(),
                });
            };
            parsed_rows.push(cells);
        }
        Ok(parsed_rows)
    }

    fn parse_include(&mut self, document: &mut OgonDocument) -> Result<(), OgonError> {
        let include_pos = self.position();
        self.skip_trivia()?;
        let (requested, path_pos) = self.parse_string_token()?;
        let (root, limits) = self.check_include_access(&requested, path_pos, include_pos)?;
        let prepared = self.load_include_file(&requested, path_pos, include_pos, root, limits)?;
        let mut new_stack = self.include_stack.clone();
        new_stack.push(prepared.canonical.clone());
        let child_dir = prepared.canonical.parent().map(Path::to_path_buf);
        let mut child_doc = OgonDocument::default();
        let (child_count, child_total) = {
            let init = ParserInit {
                current_dir: child_dir,
                root: Some(prepared.root),
                include_stack: new_stack,
                include_count: prepared.new_count,
                include_total_bytes: prepared.new_total,
                include_depth: prepared.new_depth,
                template_depth: self.template_depth,
            };
            let mut child = Parser::new(&prepared.content, self.options, init);
            child.parse_document_into(&mut child_doc, false)?;
            (child.include_count, child.include_total_bytes)
        };
        self.include_count = child_count;
        self.include_total_bytes = child_total;
        merge_document_fragment(document, &child_doc, Some(path_pos), self.limits(), false)
    }

    fn check_include_access(
        &self,
        requested: &str,
        path_pos: OgonPosition,
        include_pos: OgonPosition,
    ) -> Result<(PathBuf, &'a OgonLimits), OgonError> {
        let allowed = matches!(self.options.include_policy, OgonIncludePolicy::Allow { .. });
        if !allowed {
            return Err(OgonError::IncludeNotAllowed {
                path: requested.to_owned(),
                position: path_pos,
            });
        }
        let Some(root) = self.root.clone() else {
            return Err(OgonError::IncludeNotAllowed {
                path: requested.to_owned(),
                position: path_pos,
            });
        };
        let limits = self.limits();
        if self.include_depth >= limits.max_include_depth {
            return Err(limit_error(
                OgonLimitKind::IncludeDepth,
                Some(include_pos),
                format!(
                    "глубина включений превышает лимит {}",
                    limits.max_include_depth
                ),
            ));
        }
        if self.include_count >= limits.max_include_files {
            return Err(limit_error(
                OgonLimitKind::IncludeFiles,
                Some(include_pos),
                format!(
                    "число включаемых файлов превышает лимит {}",
                    limits.max_include_files
                ),
            ));
        }
        Ok((root, limits))
    }

    fn load_include_file(
        &mut self,
        requested: &str,
        path_pos: OgonPosition,
        include_pos: OgonPosition,
        root: PathBuf,
        limits: &'a OgonLimits,
    ) -> Result<PreparedInclude, OgonError> {
        let base = match &self.current_dir {
            Some(dir) => dir.clone(),
            None => root.clone(),
        };
        let canonical = resolve_include_path(requested, &base, &root, path_pos)?;
        if self.include_stack.iter().any(|entry| entry == &canonical) {
            return Err(OgonError::IncludeCycle {
                path: requested.to_owned(),
                position: path_pos,
            });
        }
        let content =
            read_utf8_file_limited(&canonical, limits.max_include_file_bytes).map_err(|error| {
                match error {
                    FileReadError::TooLarge => limit_error(
                        OgonLimitKind::IncludeFileBytes,
                        Some(path_pos),
                        format!(
                            "размер включаемого файла «{requested}» превышает лимит {} байт",
                            limits.max_include_file_bytes
                        ),
                    ),
                    FileReadError::Io(message) | FileReadError::Utf8(message) => {
                        OgonError::IncludeIo {
                            path: requested.to_owned(),
                            position: path_pos,
                            message,
                        }
                    }
                }
            })?;
        let new_count = self.include_count.checked_add(1).ok_or_else(|| {
            limit_error(
                OgonLimitKind::IncludeFiles,
                Some(include_pos),
                "переполнение числа включаемых файлов",
            )
        })?;
        if new_count > limits.max_include_files {
            return Err(limit_error(
                OgonLimitKind::IncludeFiles,
                Some(include_pos),
                format!(
                    "число включаемых файлов превышает лимит {}",
                    limits.max_include_files
                ),
            ));
        }
        let new_total = self
            .include_total_bytes
            .checked_add(content.len())
            .ok_or_else(|| {
                limit_error(
                    OgonLimitKind::IncludeTotalBytes,
                    Some(include_pos),
                    "переполнение суммарного размера включений",
                )
            })?;
        if new_total > limits.max_include_total_bytes {
            return Err(limit_error(
                OgonLimitKind::IncludeTotalBytes,
                Some(include_pos),
                format!(
                    "суммарный размер включений превышает лимит {} байт",
                    limits.max_include_total_bytes
                ),
            ));
        }
        let new_depth = self.include_depth.checked_add(1).ok_or_else(|| {
            limit_error(
                OgonLimitKind::IncludeDepth,
                Some(include_pos),
                "переполнение глубины включений",
            )
        })?;
        Ok(PreparedInclude {
            root,
            canonical,
            content,
            new_count,
            new_total,
            new_depth,
        })
    }

    fn skip_template_comment(&mut self) -> Result<(), OgonError> {
        let comment_pos = self.position();
        self.bump();
        let second = self.peek();
        self.bump();
        if second == Some('/') {
            while let Some(next) = self.peek() {
                self.bump();
                if next == '\n' {
                    break;
                }
            }
            return Ok(());
        }
        let mut closed = false;
        while let Some(next) = self.peek() {
            if next == '*' && self.starts_with("*/") {
                self.bump();
                self.bump();
                closed = true;
                break;
            }
            self.bump();
        }
        if !closed {
            return Err(syntax_error(
                comment_pos,
                "незакрытый комментарий в шаблоне",
            ));
        }
        Ok(())
    }

    fn capture_template_body(&mut self, open_pos: OgonPosition) -> Result<String, OgonError> {
        let body_start = self.pos;
        let mut depth = 1usize;
        let mut in_string = false;
        let max_bytes = self.limits().max_template_body_bytes;
        loop {
            let Some(ch) = self.peek() else {
                return Err(syntax_error(open_pos, "незакрытый блок шаблона"));
            };
            if in_string {
                if ch == '\\' {
                    self.bump();
                    if self.peek().is_some() {
                        self.bump();
                    }
                } else {
                    if ch == '"' {
                        in_string = false;
                    }
                    self.bump();
                }
                if self.pos.saturating_sub(body_start) > max_bytes {
                    return Err(limit_error(
                        OgonLimitKind::TemplateBodyBytes,
                        Some(open_pos),
                        format!("размер тела шаблона превышает лимит {max_bytes} байт"),
                    ));
                }
                continue;
            }
            if ch == '"' {
                in_string = true;
                self.bump();
                continue;
            }
            if ch == '/' && (self.starts_with("//") || self.starts_with("/*")) {
                self.skip_template_comment()?;
                continue;
            }
            if ch == '{'
                && self
                    .src
                    .get(self.pos.saturating_add(1)..)
                    .is_some_and(|rest| rest.starts_with('{'))
            {
                self.bump();
                self.bump();
                continue;
            }
            if ch == '}'
                && self
                    .src
                    .get(self.pos.saturating_add(1)..)
                    .is_some_and(|rest| rest.starts_with('}'))
            {
                self.bump();
                self.bump();
                continue;
            }
            if ch == '{' {
                depth = depth.checked_add(1).ok_or_else(|| {
                    limit_error(
                        OgonLimitKind::Depth,
                        Some(open_pos),
                        "переполнение вложенности тела шаблона",
                    )
                })?;
                self.bump();
            } else if ch == '}' {
                if depth == 1 {
                    let body_end = self.pos;
                    let body = self.src.get(body_start..body_end).unwrap_or("").to_owned();
                    self.bump();
                    if body.len() > max_bytes {
                        return Err(limit_error(
                            OgonLimitKind::TemplateBodyBytes,
                            Some(open_pos),
                            format!("размер тела шаблона превышает лимит {max_bytes} байт"),
                        ));
                    }
                    return Ok(body);
                }
                depth = depth.saturating_sub(1);
                self.bump();
            } else {
                self.bump();
            }
            if self.pos.saturating_sub(body_start) > max_bytes {
                return Err(limit_error(
                    OgonLimitKind::TemplateBodyBytes,
                    Some(open_pos),
                    format!("размер тела шаблона превышает лимит {max_bytes} байт"),
                ));
            }
        }
    }

    fn parse_template_def(&mut self, document: &mut OgonDocument) -> Result<(), OgonError> {
        self.skip_trivia()?;
        let (name, name_pos) = self.parse_string_token()?;
        if name.is_empty() {
            return Err(OgonError::InvalidValue {
                position: name_pos,
                message: "имя шаблона не может быть пустым".to_owned(),
            });
        }
        if name.len() > self.limits().max_string_bytes {
            return Err(limit_error(
                OgonLimitKind::StringBytes,
                Some(name_pos),
                "имя шаблона превышает лимит длины строки",
            ));
        }
        if document.graph.templates.contains_key(&name) {
            return Err(OgonError::DuplicateItem {
                kind: "шаблон",
                name,
                position: Some(name_pos),
            });
        }
        if document.graph.templates.len() >= self.limits().max_templates {
            return Err(limit_error(
                OgonLimitKind::Templates,
                Some(name_pos),
                format!(
                    "число шаблонов превышает лимит {}",
                    self.limits().max_templates
                ),
            ));
        }
        let params = self.parse_template_params(name_pos)?;
        self.skip_trivia()?;
        let brace_pos = self.position();
        self.expect_char('{', "ожидался '{' тела шаблона")?;
        let body = self.capture_template_body(brace_pos)?;
        if body.len() > self.limits().max_template_body_bytes {
            return Err(limit_error(
                OgonLimitKind::TemplateBodyBytes,
                Some(name_pos),
                "тело шаблона превышает лимит",
            ));
        }
        let template = OgonTemplate {
            name: name.clone(),
            params,
            body,
        };
        document.graph.templates.insert(name, template);
        Ok(())
    }

    fn parse_template_params(&mut self, name_pos: OgonPosition) -> Result<Vec<String>, OgonError> {
        self.skip_trivia()?;
        self.expect_char('(', "ожидался '(' со списком параметров шаблона")?;
        let mut params = Vec::new();
        let mut seen = BTreeSet::new();
        loop {
            self.skip_trivia()?;
            if self.peek() == Some(')') {
                self.bump();
                break;
            }
            if self.peek().is_none() {
                return Err(syntax_error(
                    name_pos,
                    "незакрытый список параметров шаблона",
                ));
            }
            let (param, param_pos) = self.parse_identifier_token()?;
            if !seen.insert(param.clone()) {
                return Err(OgonError::Template {
                    position: Some(param_pos),
                    message: format!("параметр шаблона «{param}» повторяется"),
                });
            }
            if params.len() >= self.limits().max_attributes_per_item {
                return Err(limit_error(
                    OgonLimitKind::ItemAttributes,
                    Some(param_pos),
                    format!(
                        "число параметров шаблона превышает лимит {}",
                        self.limits().max_attributes_per_item
                    ),
                ));
            }
            params.push(param);
            self.skip_trivia()?;
            match self.peek() {
                Some(',') => {
                    self.bump();
                    self.skip_trivia()?;
                    if self.peek() == Some(')') {
                        return Err(syntax_error(
                            self.position(),
                            "висячая запятая в списке параметров шаблона",
                        ));
                    }
                }
                Some(')') => {
                    self.bump();
                    break;
                }
                Some(_) => {}
                None => {
                    return Err(syntax_error(
                        name_pos,
                        "незакрытый список параметров шаблона",
                    ))
                }
            }
        }
        Ok(params)
    }

    fn parse_template_use(&mut self, document: &mut OgonDocument) -> Result<(), OgonError> {
        let use_pos = self.position();
        self.skip_trivia()?;
        let (name, name_pos) = self.parse_string_token()?;
        if name.is_empty() || name.len() > self.limits().max_string_bytes {
            return Err(OgonError::Template {
                position: Some(name_pos),
                message: "некорректное имя шаблона".to_owned(),
            });
        }
        let template = match document.graph.templates.get(&name) {
            Some(template) => template.clone(),
            None => {
                return Err(OgonError::Template {
                    position: Some(name_pos),
                    message: format!("шаблон «{name}» не найден"),
                })
            }
        };
        self.skip_trivia()?;
        let args = self.parse_attribute_list(0)?;
        let limits = self.limits();
        if self.template_depth >= limits.max_template_depth {
            return Err(limit_error(
                OgonLimitKind::TemplateDepth,
                Some(use_pos),
                format!(
                    "глубина раскрытия шаблонов превышает лимит {}",
                    limits.max_template_depth
                ),
            ));
        }
        let rendered = template.render_at(&args, limits, Some(use_pos))?;
        let mut child_doc = OgonDocument::default();
        child_doc.graph.templates = document.graph.templates.clone();
        let (child_count, child_total, child_result) = {
            let init = ParserInit {
                current_dir: self.current_dir.clone(),
                root: self.root.clone(),
                include_stack: self.include_stack.clone(),
                include_count: self.include_count,
                include_total_bytes: self.include_total_bytes,
                include_depth: self.include_depth,
                template_depth: self.template_depth.saturating_add(1),
            };
            let mut child = Parser::new(&rendered, self.options, init);
            let result = child.parse_document_into(&mut child_doc, false);
            (child.include_count, child.include_total_bytes, result)
        };
        self.include_count = child_count;
        self.include_total_bytes = child_total;
        if let Err(error) = child_result {
            return Err(match error {
                OgonError::Limit { .. }
                | OgonError::Io { .. }
                | OgonError::IncludeNotAllowed { .. }
                | OgonError::IncludeUnsafe { .. }
                | OgonError::IncludeIo { .. }
                | OgonError::IncludeCycle { .. } => error,
                other => OgonError::Template {
                    position: Some(use_pos),
                    message: format!("ошибка раскрытия шаблона «{name}»: {other}"),
                },
            });
        }
        merge_document_fragment(document, &child_doc, Some(use_pos), self.limits(), true)
    }

    fn parse_schema_block(&mut self, document: &mut OgonDocument) -> Result<(), OgonError> {
        let schema_pos = self.position();
        let (kind_name, name, name_pos) = self.parse_schema_header()?;
        if name.is_empty() || name.len() > self.limits().max_string_bytes {
            return Err(OgonError::Schema {
                position: Some(name_pos),
                message: "некорректное имя схемы".to_owned(),
            });
        }
        if kind_name {
            if document.schemas.edges.contains_key(&name) {
                return Err(OgonError::DuplicateItem {
                    kind: "схема ребра",
                    name,
                    position: Some(name_pos),
                });
            }
        } else if document.schemas.nodes.contains_key(&name) {
            return Err(OgonError::DuplicateItem {
                kind: "схема узла",
                name,
                position: Some(name_pos),
            });
        }
        if document.schemas.len() >= self.limits().max_schemas {
            return Err(limit_error(
                OgonLimitKind::Schemas,
                Some(name_pos),
                format!("число схем превышает лимит {}", self.limits().max_schemas),
            ));
        }
        self.skip_trivia()?;
        self.expect_char('{', "ожидался '{' блока схемы")?;
        let attrs = self.parse_schema_attrs(schema_pos)?;
        if kind_name {
            document.schemas.edges.insert(
                name.clone(),
                OgonEdgeSchema {
                    type_name: name,
                    attributes: attrs,
                },
            );
        } else {
            document.schemas.nodes.insert(
                name.clone(),
                OgonNodeSchema {
                    type_name: name,
                    attributes: attrs,
                },
            );
        }
        Ok(())
    }

    fn parse_schema_header(&mut self) -> Result<(bool, String, OgonPosition), OgonError> {
        self.skip_trivia()?;
        if self.peek() == Some('"') {
            let (text, pos) = self.parse_string_token()?;
            return Ok((false, text, pos));
        }
        let (first, first_pos) = self.parse_identifier_token()?;
        if first == "edge" || first == "node" {
            self.skip_trivia()?;
            let (text, pos) = if self.peek() == Some('"') {
                self.parse_string_token()?
            } else {
                self.parse_identifier_token()?
            };
            return Ok((first == "edge", text, pos));
        }
        Ok((false, first, first_pos))
    }

    fn parse_schema_attrs(
        &mut self,
        schema_pos: OgonPosition,
    ) -> Result<Vec<OgonSchemaAttr>, OgonError> {
        let mut attrs: Vec<OgonSchemaAttr> = Vec::new();
        let mut seen_attrs = BTreeSet::new();
        loop {
            self.skip_trivia()?;
            if self.peek() == Some('}') {
                self.bump();
                break;
            }
            if self.peek().is_none() {
                return Err(syntax_error(schema_pos, "незакрытый блок схемы"));
            }
            let (attr, attr_pos) = self.parse_schema_attr(&mut seen_attrs)?;
            if attrs.len() >= self.limits().max_attributes_per_item {
                return Err(limit_error(
                    OgonLimitKind::ItemAttributes,
                    Some(attr_pos),
                    format!(
                        "число атрибутов схемы превышает лимит {}",
                        self.limits().max_attributes_per_item
                    ),
                ));
            }
            attrs.push(attr);
            self.skip_trivia()?;
            if matches!(self.peek(), Some(';' | ',')) {
                self.bump();
            }
        }
        Ok(attrs)
    }

    fn parse_schema_attr(
        &mut self,
        seen_attrs: &mut BTreeSet<String>,
    ) -> Result<(OgonSchemaAttr, OgonPosition), OgonError> {
        let mut required_value: Option<bool> = None;
        if self.peek() == Some('@') {
            self.bump();
            let (modifier, modifier_pos) = self.parse_identifier_token()?;
            match modifier.as_str() {
                "optional" => required_value = Some(false),
                "required" => required_value = Some(true),
                other => {
                    return Err(OgonError::Schema {
                        position: Some(modifier_pos),
                        message: format!(
                            "неизвестный модификатор схемы «@{other}» (ожидалось @optional или @required)"
                        ),
                    })
                }
            }
            self.skip_trivia()?;
        }
        let attr_pos = self.position();
        let attr_name = self.parse_schema_attr_name(attr_pos)?;
        if seen_attrs.contains(&attr_name) {
            return Err(OgonError::Schema {
                position: Some(attr_pos),
                message: format!("атрибут схемы «{attr_name}» повторяется"),
            });
        }
        self.skip_trivia()?;
        if self.peek() != Some(':') {
            return Err(syntax_error(
                self.position(),
                "ожидался ':' после имени атрибута схемы",
            ));
        }
        self.bump();
        self.skip_trivia()?;
        let (type_name, type_pos) = self.parse_identifier_token()?;
        let Some(ty) = OgonSchemaType::from_name(&type_name) else {
            return Err(OgonError::Schema {
                position: Some(type_pos),
                message: format!("неизвестный тип схемы «{type_name}»"),
            });
        };
        let (required_value, default) =
            self.parse_schema_attr_suffix(&attr_name, ty, required_value)?;
        seen_attrs.insert(attr_name.clone());
        Ok((
            OgonSchemaAttr {
                name: attr_name,
                ty,
                required: required_value.unwrap_or(true),
                default,
            },
            attr_pos,
        ))
    }

    fn parse_schema_attr_name(&mut self, attr_pos: OgonPosition) -> Result<String, OgonError> {
        let attr_name = if self.peek() == Some('"') {
            let (text, string_pos) = self.parse_string_token()?;
            if !is_identifier(&text) || text.len() > self.limits().max_identifier_bytes {
                return Err(OgonError::Schema {
                    position: Some(string_pos),
                    message: format!("некорректное имя атрибута схемы «{text}»"),
                });
            }
            text
        } else {
            let (text, _) = self.parse_identifier_token()?;
            text
        };
        if !is_identifier(&attr_name) || attr_name.len() > self.limits().max_identifier_bytes {
            return Err(OgonError::Schema {
                position: Some(attr_pos),
                message: format!("некорректное имя атрибута схемы «{attr_name}»"),
            });
        }
        Ok(attr_name)
    }

    fn parse_schema_attr_suffix(
        &mut self,
        attr_name: &str,
        ty: OgonSchemaType,
        mut required_value: Option<bool>,
    ) -> Result<(Option<bool>, Option<OgonValue>), OgonError> {
        let mut default: Option<OgonValue> = None;
        let line_before = self.line;
        let before_suffix = self.checkpoint();
        self.skip_trivia()?;
        if self.line == line_before {
            match self.peek() {
                Some('(') => {
                    self.bump();
                    self.skip_trivia()?;
                    let (modifier, modifier_pos) = self.parse_identifier_token()?;
                    let value = match modifier.as_str() {
                        "required" => true,
                        "optional" => false,
                        other => {
                            return Err(OgonError::Schema {
                                position: Some(modifier_pos),
                                message: format!("неизвестный модификатор схемы «{other}»"),
                            })
                        }
                    };
                    apply_schema_required_modifier(&mut required_value, value, modifier_pos)?;
                    self.skip_trivia()?;
                    self.expect_char(')', "ожидался ')' после модификатора схемы")?;
                }
                Some('=') => {
                    default = Some(self.parse_schema_default(attr_name, ty)?);
                }
                Some(ch) if is_identifier_start(ch) => {
                    let before_word = self.checkpoint();
                    let (word, word_pos) = self.parse_identifier_token()?;
                    match word.as_str() {
                        "required" | "optional" => {
                            apply_schema_required_modifier(
                                &mut required_value,
                                word == "required",
                                word_pos,
                            )?;
                        }
                        _ => self.restore(before_word),
                    }
                }
                _ => self.restore(before_suffix),
            }
        } else {
            self.restore(before_suffix);
        }
        if default.is_none() {
            let line_now = self.line;
            let before_default = self.checkpoint();
            self.skip_trivia()?;
            if self.line == line_now && self.peek() == Some('=') {
                default = Some(self.parse_schema_default(attr_name, ty)?);
            } else {
                self.restore(before_default);
            }
        }
        Ok((required_value, default))
    }

    fn parse_schema_default(
        &mut self,
        attr_name: &str,
        ty: OgonSchemaType,
    ) -> Result<OgonValue, OgonError> {
        self.bump();
        self.skip_trivia()?;
        let value_pos = self.position();
        let value = self.parse_value(0)?;
        if !ty.matches(&value) {
            return Err(OgonError::Schema {
                position: Some(value_pos),
                message: format!(
                    "значение по умолчанию атрибута «{attr_name}» не соответствует типу {}",
                    ty.as_str()
                ),
            });
        }
        Ok(value)
    }

    fn parse_port_number(&mut self) -> Result<u32, OgonError> {
        let position = self.position();
        let mut digits = String::new();
        while let Some(ch) = self.peek() {
            if ch.is_ascii_digit() {
                digits.push(ch);
                self.bump();
            } else {
                break;
            }
        }
        if digits.is_empty() {
            return Err(syntax_error(position, "ожидался номер порта"));
        }
        if let Some(next) = self.peek() {
            if is_identifier_continue(next) {
                return Err(syntax_error(position, "некорректный номер порта"));
            }
        }
        self.tick(position)?;
        match digits.parse::<u32>() {
            Ok(value) => Ok(value),
            Err(_) => Err(OgonError::InvalidValue {
                position,
                message: format!("номер порта «{digits}» вне диапазона u32"),
            }),
        }
    }

    fn parse_single_endpoint(&mut self) -> Result<RawEndpoint, OgonError> {
        let position = self.position();
        let node_id = match self.peek() {
            Some('"') => {
                let (text, string_pos) = self.parse_string_token()?;
                if text.is_empty() {
                    return Err(OgonError::InvalidValue {
                        position: string_pos,
                        message: "идентификатор узла не может быть пустым".to_owned(),
                    });
                }
                text
            }
            Some(ch) if ch == '-' || ch.is_ascii_digit() || is_identifier_start(ch) => {
                let (text, _) = self.parse_id_or_number_token()?;
                text
            }
            _ => return Err(syntax_error(position, "ожидалась конечная точка")),
        };
        let mut port = 0u32;
        if self.peek() == Some(':') {
            self.bump();
            port = self.parse_port_number()?;
        }
        let mut role = None;
        if self.peek() == Some('@') {
            self.bump();
            let (role_name, role_pos) = self.parse_identifier_token()?;
            if role_name.is_empty() || role_name.len() > self.limits().max_identifier_bytes {
                return Err(syntax_error(role_pos, "некорректная роль конечной точки"));
            }
            role = Some(OgonRole::from_name(&role_name));
        }
        Ok(RawEndpoint {
            node_id,
            port,
            role,
        })
    }

    fn parse_endpoint_list(&mut self) -> Result<Vec<RawEndpoint>, OgonError> {
        self.skip_trivia()?;
        let Some(first) = self.peek() else {
            return Err(syntax_error(
                self.position(),
                "ожидался список конечных точек",
            ));
        };
        if first == '(' {
            let start = self.position();
            self.bump();
            self.skip_trivia()?;
            if self.peek() == Some(')') {
                return Err(syntax_error(start, "пустой список конечных точек"));
            }
            let mut endpoints = Vec::new();
            loop {
                self.skip_trivia()?;
                let endpoint = self.parse_single_endpoint()?;
                if endpoints.len() >= self.limits().max_endpoints_per_edge {
                    return Err(limit_error(
                        OgonLimitKind::Endpoints,
                        Some(start),
                        format!(
                            "число конечных точек превышает лимит {}",
                            self.limits().max_endpoints_per_edge
                        ),
                    ));
                }
                endpoints.push(endpoint);
                self.skip_trivia()?;
                match self.peek() {
                    Some(',') => {
                        self.bump();
                        self.skip_trivia()?;
                        if self.peek() == Some(')') {
                            return Err(syntax_error(
                                self.position(),
                                "висячая запятая в списке конечных точек",
                            ));
                        }
                    }
                    Some(')') => {
                        self.bump();
                        break;
                    }
                    Some(_) => {}
                    None => return Err(syntax_error(start, "незакрытый список конечных точек")),
                }
            }
            Ok(endpoints)
        } else if first == '"'
            || first == '-'
            || first.is_ascii_digit()
            || is_identifier_start(first)
        {
            Ok(vec![self.parse_single_endpoint()?])
        } else {
            Err(syntax_error(self.position(), "ожидалась конечная точка"))
        }
    }

    fn parse_edge_attrs_and_tags(&mut self, edge: &mut OgonEdge) -> Result<(), OgonError> {
        self.skip_trivia()?;
        if self.peek() == Some('(') {
            edge.attributes = self.parse_attribute_list(0)?;
        }
        let mut tags = Vec::new();
        self.parse_tag_groups(&mut tags)?;
        edge.tags = tags;
        Ok(())
    }

    fn push_edge(
        &mut self,
        document: &mut OgonDocument,
        edge: OgonEdge,
        position: OgonPosition,
    ) -> Result<(), OgonError> {
        let total = edge
            .forward_endpoints
            .len()
            .checked_add(edge.backward_endpoints.len())
            .ok_or_else(|| {
                limit_error(
                    OgonLimitKind::Endpoints,
                    Some(position),
                    "переполнение числа конечных точек",
                )
            })?;
        if total > self.limits().max_endpoints_per_edge {
            return Err(limit_error(
                OgonLimitKind::Endpoints,
                Some(position),
                format!(
                    "число конечных точек {} превышает лимит {}",
                    total,
                    self.limits().max_endpoints_per_edge
                ),
            ));
        }
        if document.graph.edges.len() >= self.limits().max_edges {
            return Err(limit_error(
                OgonLimitKind::Edges,
                Some(position),
                format!("число рёбер превышает лимит {}", self.limits().max_edges),
            ));
        }
        document.graph.edges.push(edge);
        Ok(())
    }

    fn build_directed_edge(
        left: &[RawEndpoint],
        right: &[RawEndpoint],
        edge_type: String,
    ) -> Result<OgonEdge, OgonError> {
        let mut endpoints = Vec::new();
        for endpoint in left {
            endpoints.push(OgonEndpoint::new(
                endpoint.node_id.clone(),
                endpoint.port,
                endpoint.role.clone().unwrap_or(OgonRole::Out),
            ));
        }
        for endpoint in right {
            endpoints.push(OgonEndpoint::new(
                endpoint.node_id.clone(),
                endpoint.port,
                endpoint.role.clone().unwrap_or(OgonRole::In),
            ));
        }
        Ok(OgonEdge {
            bidirectional: false,
            forward_type: edge_type,
            backward_type: String::new(),
            forward_endpoints: endpoints,
            backward_endpoints: Vec::new(),
            attributes: BTreeMap::new(),
            tags: Vec::new(),
        })
    }

    fn build_generic_edge(
        edge_type: String,
        raw: Vec<RawEndpoint>,
        position: OgonPosition,
    ) -> Result<OgonEdge, OgonError> {
        let mut endpoints = Vec::with_capacity(raw.len());
        for endpoint in raw {
            endpoints.push(OgonEndpoint::new(
                endpoint.node_id,
                endpoint.port,
                endpoint.role.unwrap_or(OgonRole::InOut),
            ));
        }
        if endpoints.is_empty() {
            return Err(syntax_error(position, "гиперребро без конечных точек"));
        }
        Ok(OgonEdge {
            bidirectional: false,
            forward_type: edge_type,
            backward_type: String::new(),
            forward_endpoints: endpoints,
            backward_endpoints: Vec::new(),
            attributes: BTreeMap::new(),
            tags: Vec::new(),
        })
    }

    fn build_bidirectional_edge(
        left: &[RawEndpoint],
        right: &[RawEndpoint],
        backward_type: String,
        forward_type: String,
        left_override: Option<u32>,
        right_override: Option<u32>,
        position: OgonPosition,
    ) -> Result<OgonEdge, OgonError> {
        for endpoint in left {
            if let Some(role) = &endpoint.role {
                if *role != OgonRole::Out {
                    return Err(syntax_error(
                        position,
                        "в двунаправленном ребре левая сторона должна иметь роль out",
                    ));
                }
            }
        }
        for endpoint in right {
            if let Some(role) = &endpoint.role {
                if *role != OgonRole::In {
                    return Err(syntax_error(
                        position,
                        "в двунаправленном ребре правая сторона должна иметь роль in",
                    ));
                }
            }
        }
        let mut forward = Vec::new();
        for endpoint in left {
            forward.push(OgonEndpoint::new(
                endpoint.node_id.clone(),
                endpoint.port,
                OgonRole::Out,
            ));
        }
        for endpoint in right {
            let mut port = endpoint.port;
            if let Some(override_port) = right_override {
                if override_port != 0 {
                    port = override_port;
                }
            }
            forward.push(OgonEndpoint::new(
                endpoint.node_id.clone(),
                port,
                OgonRole::In,
            ));
        }
        let mut backward = Vec::new();
        for endpoint in right {
            backward.push(OgonEndpoint::new(
                endpoint.node_id.clone(),
                endpoint.port,
                OgonRole::Out,
            ));
        }
        for endpoint in left {
            let mut port = endpoint.port;
            if let Some(override_port) = left_override {
                if override_port != 0 {
                    port = override_port;
                }
            }
            backward.push(OgonEndpoint::new(
                endpoint.node_id.clone(),
                port,
                OgonRole::In,
            ));
        }
        Ok(OgonEdge {
            bidirectional: true,
            forward_type,
            backward_type,
            forward_endpoints: forward,
            backward_endpoints: backward,
            attributes: BTreeMap::new(),
            tags: Vec::new(),
        })
    }

    fn parse_bidirectional_marker(
        &mut self,
    ) -> Result<(String, String, Option<u32>, Option<u32>), OgonError> {
        self.skip_trivia()?;
        let backward_type = self.parse_optional_edge_type()?;
        let mut left_override = None;
        if self.peek() == Some(':') {
            self.bump();
            left_override = Some(self.parse_port_number()?);
            self.skip_trivia()?;
        }
        if self.peek() == Some('|') {
            self.bump();
            self.skip_trivia()?;
            let forward_type = self.parse_optional_edge_type()?;
            let mut right_override = None;
            if self.peek() == Some(':') {
                self.bump();
                right_override = Some(self.parse_port_number()?);
                self.skip_trivia()?;
            }
            if self.peek() != Some('>') {
                return Err(syntax_error(
                    self.position(),
                    "ожидался '>' в двунаправленном ребре",
                ));
            }
            self.bump();
            return Ok((backward_type, forward_type, left_override, right_override));
        }
        if self.peek() == Some('>') {
            self.bump();
            return Ok((
                backward_type.clone(),
                backward_type,
                left_override,
                left_override,
            ));
        }
        Err(syntax_error(
            self.position(),
            "ожидался '|' или '>' в двунаправленном ребре",
        ))
    }

    fn parse_optional_edge_type(&mut self) -> Result<String, OgonError> {
        let mut edge_type = String::new();
        if let Some(ch) = self.peek() {
            if is_identifier_start(ch) {
                let (text, _) = self.parse_identifier_token()?;
                edge_type = text;
                self.skip_trivia()?;
            }
        }
        Ok(edge_type)
    }

    fn parse_directed_or_generic_tail(
        &mut self,
        document: &mut OgonDocument,
        start: OgonPosition,
        left_raw: Vec<RawEndpoint>,
        left_parenthesized: bool,
    ) -> Result<(), OgonError> {
        let mut edge_type = String::new();
        let mut has_type = false;
        if let Some(ch) = self.peek() {
            if is_identifier_start(ch) {
                let (text, _) = self.parse_identifier_token()?;
                edge_type = text;
                has_type = true;
                self.skip_trivia()?;
            }
        }
        if self.peek() == Some('>') {
            self.bump();
            self.skip_trivia()?;
            let right_raw = self.parse_endpoint_list()?;
            let mut edge = Self::build_directed_edge(&left_raw, &right_raw, edge_type)?;
            self.parse_edge_attrs_and_tags(&mut edge)?;
            return self.push_edge(document, edge, start);
        }
        if has_type {
            let starts_endpoint = match self.peek() {
                Some('(' | '"' | '-') => true,
                Some(ch) if ch.is_ascii_digit() || is_identifier_start(ch) => true,
                _ => false,
            };
            if !starts_endpoint {
                return Err(syntax_error(
                    self.position(),
                    "ожидался '>' после типа ребра",
                ));
            }
            let right_raw = self.parse_endpoint_list()?;
            let mut edge = Self::build_bidirectional_edge(
                &left_raw,
                &right_raw,
                edge_type.clone(),
                edge_type,
                None,
                None,
                start,
            )?;
            self.parse_edge_attrs_and_tags(&mut edge)?;
            return self.push_edge(document, edge, start);
        }
        if left_parenthesized && matches!(self.peek(), None | Some('(' | '[' | '@' | '#')) {
            let mut edge = Self::build_generic_edge(String::new(), left_raw, start)?;
            self.parse_edge_attrs_and_tags(&mut edge)?;
            return self.push_edge(document, edge, start);
        }
        Err(syntax_error(
            self.position(),
            "ожидался тип ребра или символ '>'",
        ))
    }

    fn parse_edge_statement(&mut self, document: &mut OgonDocument) -> Result<(), OgonError> {
        self.skip_trivia()?;
        let start = self.position();
        let Some(first) = self.peek() else {
            return Err(syntax_error(start, "ожидалось гиперребро"));
        };
        if is_identifier_start(first) {
            let lookahead = self.checkpoint();
            let (token, _) = self.parse_identifier_token()?;
            self.skip_trivia()?;
            if self.peek() == Some('(') {
                let raw = self.parse_endpoint_list()?;
                let mut edge = Self::build_generic_edge(token, raw, start)?;
                self.parse_edge_attrs_and_tags(&mut edge)?;
                return self.push_edge(document, edge, start);
            }
            self.restore(lookahead);
        }
        let left_parenthesized = self.peek() == Some('(');
        let left_raw = self.parse_endpoint_list()?;
        self.skip_trivia()?;
        if self.peek() == Some('<') {
            self.bump();
            let (backward_type, forward_type, left_override, right_override) =
                self.parse_bidirectional_marker()?;
            self.skip_trivia()?;
            let right_raw = self.parse_endpoint_list()?;
            let mut edge = Self::build_bidirectional_edge(
                &left_raw,
                &right_raw,
                backward_type,
                forward_type,
                left_override,
                right_override,
                start,
            )?;
            self.parse_edge_attrs_and_tags(&mut edge)?;
            self.push_edge(document, edge, start)
        } else {
            self.parse_directed_or_generic_tail(document, start, left_raw, left_parenthesized)
        }
    }
}

fn is_value_delimiter(ch: char) -> bool {
    ch.is_whitespace() || matches!(ch, ',' | ')' | ']' | '}' | ';')
}

fn apply_schema_required_modifier(
    required: &mut Option<bool>,
    value: bool,
    position: OgonPosition,
) -> Result<(), OgonError> {
    if let Some(previous) = *required {
        if previous != value {
            return Err(OgonError::Schema {
                position: Some(position),
                message: "противоречивые модификаторы обязательности атрибута".to_owned(),
            });
        }
    }
    *required = Some(value);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Write as _;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    struct TextBridge;

    impl OgonJsonBridge for TextBridge {
        type JsonValue = String;
        type Error = String;

        fn value_to_json(&self, value: &OgonValue) -> Result<String, String> {
            value.to_ogon_string().map_err(|error| error.to_string())
        }

        fn json_to_value(&self, json: &String) -> Result<OgonValue, String> {
            Ok(OgonValue::String(json.clone()))
        }
    }

    fn fnv1a(bytes: &[u8]) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for byte in bytes {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        hash
    }

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let id = NEXT_TEMP.fetch_add(1, Ordering::SeqCst);
            let mut path = std::env::temp_dir();
            path.push(format!("ogon_unit_{}_{}_{}", std::process::id(), label, id));
            if path.exists() {
                fs::remove_dir_all(&path).expect("clean temp dir");
            }
            fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }

        fn write(&self, relative: &str, text: &str) -> PathBuf {
            let full = self.path.join(relative);
            if let Some(parent) = full.parent() {
                fs::create_dir_all(parent).expect("create parent dir");
            }
            fs::write(&full, text).expect("write temp file");
            full
        }

        fn write_bytes(&self, relative: &str, bytes: &[u8]) -> PathBuf {
            let full = self.path.join(relative);
            if let Some(parent) = full.parent() {
                fs::create_dir_all(parent).expect("create parent dir");
            }
            fs::write(&full, bytes).expect("write temp bytes");
            full
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn parse_ok(source: &str) -> OgonDocument {
        OgonDocument::parse(source).expect("parse should succeed")
    }

    fn parse_err(source: &str) -> OgonError {
        OgonDocument::parse(source).expect_err("parse should fail")
    }

    #[test]
    fn basic_nodes_comments_and_types() {
        let source = r#"
// line comment
@Constant 1 (value=7, flag=true, ratio=1.5, none=null, text="hello\nworld")
@Multiply m1 [pure, Math] (factor=2)
/* block
   comment */
@Player "archer 01" [MainCamera] [EditorHidden, "Кириллица"] (health=100)
"#;
        let document = parse_ok(source);
        assert_eq!(document.graph.nodes.len(), 3);
        let constant = document.node_by_id("1").expect("constant");
        assert_eq!(constant.type_name, "Constant");
        assert_eq!(constant.get_attribute("value"), Some(&OgonValue::Int(7)));
        assert_eq!(constant.get_attribute("flag"), Some(&OgonValue::Bool(true)));
        assert_eq!(
            constant.get_attribute("ratio"),
            Some(&OgonValue::Float(1.5))
        );
        assert_eq!(constant.get_attribute("none"), Some(&OgonValue::Null));
        assert_eq!(
            constant.get_attribute("text").and_then(OgonValue::as_str),
            Some("hello\nworld")
        );
        let multiply = document.node_by_id("m1").expect("multiply");
        assert_eq!(multiply.tags, vec!["pure", "Math"]);
        assert_eq!(multiply.get_attribute("factor"), Some(&OgonValue::Int(2)));
        let player = document.node_by_id("archer 01").expect("player");
        assert_eq!(player.tags, vec!["MainCamera", "EditorHidden", "Кириллица"]);
    }

    #[test]
    fn values_arrays_objects_nested_and_roundtrip() {
        let source = r#"
@Waypoint 10 (path=[(1,2), (3,4)], position=(x=10, y=0, z=5.5), nested={a=[1, true, null], "key with space"="v"})
"#;
        let document = parse_ok(source);
        let node = document.node_by_id("10").expect("node");
        let path = node
            .get_attribute("path")
            .and_then(OgonValue::as_array)
            .expect("path array");
        assert_eq!(path.len(), 2);
        assert_eq!(
            path[0],
            OgonValue::Array(vec![OgonValue::Int(1), OgonValue::Int(2)])
        );
        let position = node
            .get_attribute("position")
            .and_then(OgonValue::as_object)
            .expect("position object");
        assert_eq!(position.get("x"), Some(&OgonValue::Int(10)));
        assert_eq!(position.get("z"), Some(&OgonValue::Float(5.5)));
        let nested = node
            .get_attribute("nested")
            .and_then(OgonValue::as_object)
            .expect("nested object");
        assert_eq!(
            nested.get("a"),
            Some(&OgonValue::Array(vec![
                OgonValue::Int(1),
                OgonValue::Bool(true),
                OgonValue::Null
            ]))
        );
        assert_eq!(
            nested.get("key with space"),
            Some(&OgonValue::String("v".to_owned()))
        );
        let serialized = document.to_ogon().expect("serialize");
        let reparsed = parse_ok(&serialized);
        assert_eq!(document, reparsed);
        assert_eq!(serialized, reparsed.to_ogon().expect("serialize again"));
    }

    #[test]
    fn full_document_roundtrip_deterministic() {
        let source = r#"
#!ogon version 1.0
#!author "ArxTech Team"
#!description "Полный граф"
#!project "3Tone"
@schema "Constant" {
    value: int required
    @optional label: string = "x"
}
@schema edge "dataflow" {
    from: int required
    @optional priority: int
}
@Constant 1 [core] (value=5)
@Multiply m1 [compute] (factor=3.0)
# (1, m1) dataflow> 2:1 (priority=1) [fast]
# A <control|status> B (weight=2.5) [bi]
@template "Spawn" (kind, count) {
@Node "{{kind}}" (count={{count}})
}
@data "Settings" { volume=0.8, fullscreen=true, layers=["Default","Игрок"] }
@table "Loot" { columns=["Item","Price"] rows=[["Меч",10],["Щит",5]] }
"#;
        let document = parse_ok(source);
        assert_eq!(document.metadata.version.as_deref(), Some("1.0"));
        assert_eq!(document.metadata.author.as_deref(), Some("ArxTech Team"));
        assert_eq!(
            document.metadata.description.as_deref(),
            Some("Полный граф")
        );
        assert_eq!(
            document.metadata.custom.get("project").map(String::as_str),
            Some("3Tone")
        );
        assert_eq!(document.graph.nodes.len(), 2);
        assert_eq!(document.graph.edges.len(), 2);
        assert_eq!(document.schemas.nodes.len(), 1);
        assert_eq!(document.schemas.edges.len(), 1);
        let first = document.to_ogon().expect("serialize");
        let second = document.to_ogon().expect("serialize again");
        assert_eq!(first, second);
        let reparsed = parse_ok(&first);
        assert_eq!(document, reparsed);
        assert_eq!(first, reparsed.to_ogon().expect("serialize reparsed"));
        let again = parse_ok(&reparsed.to_ogon().expect("serialize"));
        assert_eq!(reparsed, again);
    }

    #[test]
    fn metadata_ogon_directives_and_rejections() {
        let document = parse_ok(
            "#!ogon version 1.0\n#!author \"A\\nB\"\n#!description Описание\n#!custom \"значение\"\n",
        );
        assert_eq!(document.metadata.version.as_deref(), Some("1.0"));
        assert_eq!(document.metadata.author.as_deref(), Some("A\nB"));
        assert_eq!(document.metadata.description.as_deref(), Some("Описание"));
        assert_eq!(
            document.metadata.custom.get("custom").map(String::as_str),
            Some("значение")
        );
        assert_eq!(document.metadata.get("version"), Some("1.0"));
        let serialized = document.to_ogon().expect("serialize");
        assert!(serialized.starts_with("#!ogon version 1.0\n"));
        assert_eq!(parse_ok(&serialized), document);
        let direct = parse_ok("#!version 1.2\n");
        assert_eq!(direct.metadata.version.as_deref(), Some("1.2"));

        assert!(matches!(
            parse_err("#!ogon version 2.0\n"),
            OgonError::UnsupportedVersion { .. }
        ));
        assert!(matches!(
            parse_err("#!ogon version 1.0\n#!version 1.0\n"),
            OgonError::DuplicateMetadata { .. }
        ));
        assert!(matches!(parse_err("#!ogon\n"), OgonError::Syntax { .. }));
        assert!(matches!(
            parse_err("#!ogon version 1.0\n#!author \"a\"\n#!author \"b\"\n"),
            OgonError::DuplicateMetadata { .. }
        ));
    }

    #[test]
    fn base64_codec_and_limits() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_decode("").expect("empty"), Vec::<u8>::new());
        assert_eq!(base64_decode("Zm9v").expect("foo"), b"foo");
        let all: Vec<u8> = (0u8..=255).collect();
        let encoded = base64_encode(&all);
        assert_eq!(base64_decode(&encoded).expect("roundtrip"), all);
        let png = base64_decode("iVBORw0KGgo=").expect("png header");
        assert_eq!(png.len(), 8);
        assert_eq!(&png[..4], &[0x89, 0x50, 0x4E, 0x47]);

        assert!(matches!(
            base64_decode("abc"),
            Err(OgonError::Base64 { .. })
        ));
        assert!(matches!(
            base64_decode("ab$d"),
            Err(OgonError::Base64 { .. })
        ));
        assert!(matches!(
            base64_decode("a==="),
            Err(OgonError::Base64 { .. })
        ));
        assert!(matches!(
            base64_decode("AB=="),
            Err(OgonError::Base64 { .. })
        ));

        let document = parse_ok("@Img 1 (data=BASE64:aGVsbG8=, quoted=\"BASE64:aGVsbG8=\")");
        let node = document.node_by_id("1").expect("img");
        assert_eq!(
            node.get_attribute("data"),
            Some(&OgonValue::Base64(b"hello".to_vec()))
        );
        assert_eq!(
            node.get_attribute("quoted"),
            Some(&OgonValue::String("BASE64:aGVsbG8=".to_owned()))
        );
        let serialized = document.to_ogon().expect("serialize");
        assert!(serialized.contains("data=BASE64:aGVsbG8="));
        assert_eq!(parse_ok(&serialized), document);

        let limits = OgonLimits {
            max_base64_bytes: 4,
            ..OgonLimits::default()
        };
        let options = OgonParseOptions::default().with_limits(limits);
        let error = OgonDocument::parse_with_options("@Img 1 (data=BASE64:aGVsbG8=)", &options)
            .expect_err("limit");
        assert!(matches!(
            error,
            OgonError::Limit {
                kind: OgonLimitKind::Base64Bytes,
                ..
            }
        ));
    }

    struct MapResolver {
        map: BTreeMap<String, OgonValue>,
    }

    impl OgonResolver for MapResolver {
        fn resolve(&self, uri: &str) -> Option<OgonValue> {
            self.map.get(uri).cloned()
        }
    }

    #[test]
    fn refs_resolver_and_validation() {
        let source = r#"
@N 1 (a=asset://models/hero.fbx, b=file:///tmp/x, c=ref://55, d=var://v, e=bundle://b, f=http://x.y, g=https://x.y, quoted="ref://55")
"#;
        let mut document = parse_ok(source);
        let node = document.node_by_id("1").expect("node");
        assert_eq!(
            node.get_attribute("a"),
            Some(&OgonValue::Ref("asset://models/hero.fbx".to_owned()))
        );
        assert_eq!(
            node.get_attribute("c"),
            Some(&OgonValue::Ref("ref://55".to_owned()))
        );
        assert_eq!(
            node.get_attribute("quoted"),
            Some(&OgonValue::String("ref://55".to_owned()))
        );
        assert_eq!(
            node.get_attribute("f"),
            Some(&OgonValue::Ref("http://x.y".to_owned()))
        );
        let serialized = document.to_ogon().expect("serialize");
        assert_eq!(parse_ok(&serialized), document);

        let mut map = BTreeMap::new();
        map.insert("ref://55".to_owned(), OgonValue::Int(99));
        map.insert("var://v".to_owned(), OgonValue::String("ok".to_owned()));
        let resolver = MapResolver { map };
        assert_eq!(document.resolve_references(&resolver), 2);
        let node = document.node_by_id("1").expect("node");
        assert_eq!(node.get_attribute("c"), Some(&OgonValue::Int(99)));
        assert_eq!(
            node.get_attribute("d"),
            Some(&OgonValue::String("ok".to_owned()))
        );

        assert!(matches!(
            parse_err("@N 1 (a=ftp://host/x)"),
            OgonError::InvalidReference { .. }
        ));
        assert!(matches!(
            parse_err("@N 1 (a=ref://)"),
            OgonError::InvalidReference { .. }
        ));
        let nested = parse_ok("@N 1 (items=[ref://1, {x=ref://2}])");
        let resolver = MapResolver {
            map: BTreeMap::new(),
        };
        let mut nested_mut = nested.clone();
        assert_eq!(nested_mut.resolve_references(&resolver), 0);
        let mut nested_map = BTreeMap::new();
        nested_map.insert("ref://1".to_owned(), OgonValue::Bool(true));
        nested_map.insert("ref://2".to_owned(), OgonValue::Bool(false));
        let mut nested_doc = parse_ok("@N 1 (items=[ref://1, {x=ref://2}])");
        let count = nested_doc.resolve_references(&MapResolver { map: nested_map });
        assert_eq!(count, 2);

        let doc = parse_ok("# A > B");
        let error = doc.graph.validate_references().expect_err("missing nodes");
        assert!(matches!(error, OgonError::Graph { .. }));
        let options = OgonParseOptions {
            validate_references: true,
            ..OgonParseOptions::default()
        };
        let err = OgonDocument::parse_with_options("@A 1\n# 1 > 2\n", &options)
            .expect_err("missing node 2");
        assert!(matches!(err, OgonError::Graph { .. }));
        let ok = OgonDocument::parse_with_options("@A 1\n@B 2\n# 1 > 2\n", &options)
            .expect("valid refs");
        assert_eq!(ok.graph.nodes.len(), 2);

        let mut bad_doc = OgonDocument::new();
        bad_doc
            .graph
            .add_node(OgonNode::new("A", "1").with_attribute("r", OgonValue::Ref("bad".to_owned())))
            .expect("add");
        let error = bad_doc.to_ogon().expect_err("bad ref");
        assert!(matches!(error, OgonError::InvalidReference { .. }));
    }

    #[test]
    fn directed_edges_sugar_generic_roles() {
        let source = r#"
@A 1
@B 2
@C 3
# 1 > 2
# 1 dataflow> 2
# (1, 2) dataflow> (3:1, 2:2) (priority=2) [fast, "доп"]
# (1@inout, 2@in, 3@out)
"#;
        let document = parse_ok(source);
        assert_eq!(document.graph.edges.len(), 4);
        let edge0 = &document.graph.edges[0];
        assert!(!edge0.bidirectional);
        assert_eq!(edge0.forward_type, "");
        assert_eq!(
            edge0.forward_endpoints,
            vec![
                OgonEndpoint::new("1", 0, OgonRole::Out),
                OgonEndpoint::new("2", 0, OgonRole::In)
            ]
        );
        let edge1 = &document.graph.edges[1];
        assert_eq!(edge1.forward_type, "dataflow");
        let edge2 = &document.graph.edges[2];
        assert_eq!(
            edge2.forward_endpoints,
            vec![
                OgonEndpoint::new("1", 0, OgonRole::Out),
                OgonEndpoint::new("2", 0, OgonRole::Out),
                OgonEndpoint::new("3", 1, OgonRole::In),
                OgonEndpoint::new("2", 2, OgonRole::In)
            ]
        );
        assert_eq!(edge2.get_attribute("priority"), Some(&OgonValue::Int(2)));
        assert_eq!(edge2.tags, vec!["fast", "доп"]);
        let edge3 = &document.graph.edges[3];
        assert_eq!(
            edge3.forward_endpoints,
            vec![
                OgonEndpoint::new("1", 0, OgonRole::InOut),
                OgonEndpoint::new("2", 0, OgonRole::In),
                OgonEndpoint::new("3", 0, OgonRole::Out)
            ]
        );
        let serialized = document.to_ogon().expect("serialize");
        let reparsed = parse_ok(&serialized);
        assert_eq!(document, reparsed);

        let generic = parse_ok("@Dataflow 1 (priority=\"high\")\n# (1@inout, 2@in) (x=1)");
        assert_eq!(generic.graph.nodes.len(), 1);
        assert_eq!(generic.graph.edges.len(), 1);
        assert_eq!(
            generic.graph.edges[0].forward_endpoints[0].role,
            OgonRole::InOut
        );
        let generic_ser = generic.to_ogon().expect("serialize");
        assert!(generic_ser.contains("(1@inout, 2@in)"));
        assert_eq!(parse_ok(&generic_ser), generic);
    }

    #[test]
    fn bidirectional_edges_ports_symmetric_extended() {
        let source = r"
@A 1
@B 2
# 1:1 <sync:2|sync:3> 2:2 [fast]
# A <control|status> B (weight=2.5)
# A <sync> B
# (A, B) sync (C, D)
";
        let document = parse_ok(source);
        assert_eq!(document.graph.edges.len(), 4);
        let edge = &document.graph.edges[0];
        assert!(edge.bidirectional);
        assert_eq!(edge.backward_type, "sync");
        assert_eq!(edge.forward_type, "sync");
        assert_eq!(
            edge.forward_endpoints,
            vec![
                OgonEndpoint::new("1", 1, OgonRole::Out),
                OgonEndpoint::new("2", 3, OgonRole::In)
            ]
        );
        assert_eq!(
            edge.backward_endpoints,
            vec![
                OgonEndpoint::new("2", 2, OgonRole::Out),
                OgonEndpoint::new("1", 2, OgonRole::In)
            ]
        );
        assert_eq!(edge.tags, vec!["fast"]);
        let edge1 = &document.graph.edges[1];
        assert_eq!(edge1.backward_type, "control");
        assert_eq!(edge1.forward_type, "status");
        assert_eq!(edge1.get_attribute("weight"), Some(&OgonValue::Float(2.5)));
        let edge2 = &document.graph.edges[2];
        assert_eq!(edge2.backward_type, "sync");
        assert_eq!(edge2.forward_type, "sync");
        let edge3 = &document.graph.edges[3];
        assert!(edge3.bidirectional);
        assert_eq!(edge3.forward_type, "sync");
        assert_eq!(edge3.backward_type, "sync");
        assert_eq!(edge3.forward_endpoints.len(), 4);
        assert_eq!(
            edge3.forward_endpoints[0],
            OgonEndpoint::new("A", 0, OgonRole::Out)
        );
        assert_eq!(
            edge3.forward_endpoints[3],
            OgonEndpoint::new("D", 0, OgonRole::In)
        );
        let serialized = document.to_ogon().expect("serialize");
        let reparsed = parse_ok(&serialized);
        assert_eq!(document, reparsed);
        assert_eq!(serialized, reparsed.to_ogon().expect("serialize again"));

        let multi = parse_ok("# (1:1, 2:1) <type1:1|type2:2> (3:2, 4:2)");
        assert_eq!(multi.graph.edges[0].forward_endpoints.len(), 4);
        assert_eq!(multi.graph.edges[0].backward_endpoints.len(), 4);
        let serialized_multi = multi.to_ogon().expect("serialize");
        assert_eq!(parse_ok(&serialized_multi), multi);
    }

    #[test]
    fn edge_parse_errors_and_serializer_shape_errors() {
        assert!(matches!(parse_err("# () > 2"), OgonError::Syntax { .. }));
        assert!(matches!(parse_err("# 1 > ()"), OgonError::Syntax { .. }));
        assert!(matches!(parse_err("# 1:abc > 2"), OgonError::Syntax { .. }));
        assert!(matches!(
            parse_err("@A 1\n@B 2\n# 1:4294967296 > 2"),
            OgonError::InvalidValue { .. }
        ));
        assert!(matches!(
            parse_err("# 1 <sync| 2"),
            OgonError::Syntax { .. }
        ));
        assert!(matches!(
            parse_err("# A@in <x|y> B"),
            OgonError::Syntax { .. }
        ));
        assert!(matches!(
            parse_err("# A <x|y> B@out"),
            OgonError::Syntax { .. }
        ));
        assert!(matches!(parse_err("# 1 >"), OgonError::Syntax { .. }));

        let mut document = OgonDocument::new();
        let mut edge = OgonEdge::directed(
            "flow",
            vec![OgonEndpoint::new("1", 0, OgonRole::Out)],
            vec![OgonEndpoint::new("2", 0, OgonRole::In)],
        );
        edge.backward_endpoints
            .push(OgonEndpoint::new("3", 0, OgonRole::Out));
        document.graph.edges.push(edge);
        assert!(matches!(
            document.to_ogon(),
            Err(OgonError::Serialize { .. })
        ));

        let mut bad_bidir = OgonDocument::new();
        bad_bidir.graph.edges.push(OgonEdge {
            bidirectional: true,
            forward_type: "x".to_owned(),
            backward_type: "y".to_owned(),
            forward_endpoints: vec![
                OgonEndpoint::new("A", 0, OgonRole::Out),
                OgonEndpoint::new("B", 0, OgonRole::In),
            ],
            backward_endpoints: vec![
                OgonEndpoint::new("B", 0, OgonRole::Out),
                OgonEndpoint::new("C", 0, OgonRole::In),
            ],
            attributes: BTreeMap::new(),
            tags: Vec::new(),
        });
        assert!(matches!(
            bad_bidir.to_ogon(),
            Err(OgonError::Serialize { .. })
        ));

        let mut empty_edge = OgonDocument::new();
        empty_edge.graph.edges.push(OgonEdge {
            bidirectional: false,
            forward_type: String::new(),
            backward_type: String::new(),
            forward_endpoints: Vec::new(),
            backward_endpoints: Vec::new(),
            attributes: BTreeMap::new(),
            tags: Vec::new(),
        });
        assert!(matches!(
            empty_edge.to_ogon(),
            Err(OgonError::Serialize { .. })
        ));
    }

    #[test]
    fn data_and_table_blocks() {
        let source = r#"
@data "Physics" {
    gravity = -9.81
    substeps = 4
    layers = ["Default", "Игрок"]
    contacts {
        offset = 0.1
        iterations = 10
    }
}
@table "Loot" {
    columns = ["Item", "Weight"]
    rows = [
        ["Меч", 10],
        ["Щит", 5]
    ]
}
@table "Empty" { rows = [] columns = [] }
"#;
        let document = parse_ok(source);
        let physics = document.graph.data_blocks.get("Physics").expect("data");
        let object = physics.as_object().expect("object");
        assert_eq!(object.get("gravity"), Some(&OgonValue::Float(-9.81)));
        assert_eq!(
            object
                .get("contacts")
                .and_then(OgonValue::as_object)
                .and_then(|c| c.get("iterations")),
            Some(&OgonValue::Int(10))
        );
        let table = document.graph.tables.get("Loot").expect("table");
        assert_eq!(table.columns, vec!["Item", "Weight"]);
        assert_eq!(table.rows.len(), 2);
        assert_eq!(table.rows[0][0], OgonValue::String("Меч".to_owned()));
        let serialized = document.to_ogon().expect("serialize");
        assert_eq!(parse_ok(&serialized), document);

        assert!(matches!(
            parse_err("@data \"A\" { x=1 }\n@data \"A\" { x=2 }"),
            OgonError::DuplicateItem { .. }
        ));
        assert!(matches!(
            parse_err("@table \"T\" { columns=[\"a\"] rows=[[1,2]] }"),
            OgonError::InvalidValue { .. }
        ));
        assert!(matches!(
            parse_err("@table \"T\" { columns=[\"a\",\"a\"] rows=[] }"),
            OgonError::InvalidValue { .. }
        ));
        assert!(matches!(
            parse_err("@table \"T\" { columns=[\"a\"] }"),
            OgonError::Schema { .. }
        ));
        assert!(matches!(
            parse_err("@table \"T\" { columns=[\"a\"] rows=[] unknown=1 }"),
            OgonError::Syntax { .. }
        ));
        assert!(matches!(
            parse_err("@table \"T\" { columns=[\"a\"] rows=[1] }"),
            OgonError::InvalidValue { .. }
        ));
        assert!(matches!(
            parse_err("@table \"T\" { columns=\"a\" rows=[] }"),
            OgonError::InvalidValue { .. }
        ));
        assert!(matches!(
            parse_err("@data \"A\" { x=1, x=2 }"),
            OgonError::DuplicateAttribute { .. }
        ));
    }

    #[test]
    fn schemas_parse_validate_roundtrip() {
        let source = r#"
@schema "Constant" {
    value: int required
    @optional label: string = "x"
    weight: double
    meta: object
    flag: bool
    uri: ref
    blob: binary
    arr: array
    anyv: any
}
@schema edge "dataflow" {
    priority: int required
    @optional note: string
}
@schema node "Named" {
    x: int optional
    y: float (required)
    z: int = 3
}
"#;
        let document = parse_ok(source);
        let constant = document.schemas.nodes.get("Constant").expect("schema");
        assert_eq!(constant.attributes.len(), 9);
        assert!(constant.attributes[0].required);
        assert_eq!(constant.attributes[0].ty, OgonSchemaType::Int);
        assert!(!constant.attributes[1].required);
        assert_eq!(
            constant.attributes[1].default,
            Some(OgonValue::String("x".to_owned()))
        );
        assert_eq!(constant.attributes[2].ty, OgonSchemaType::Float);
        let named = document.schemas.nodes.get("Named").expect("named");
        assert!(!named.attributes[0].required);
        assert!(named.attributes[1].required);
        assert_eq!(named.attributes[2].default, Some(OgonValue::Int(3)));
        let edge_schema = document.schemas.edges.get("dataflow").expect("edge schema");
        assert!(edge_schema.attributes[0].required);
        let serialized = document.to_ogon().expect("serialize schema");
        assert_eq!(parse_ok(&serialized), document);

        let valid = parse_ok(
            "@Constant 1 (value=1, label=\"ok\", weight=2, meta={a=1}, flag=true, uri=ref://1, blob=BASE64:aGVsbG8=, arr=[1], anyv=null)\n# 1 dataflow> 1 (priority=5) [x]",
        );
        assert!(document.schemas.validate_document(&valid).is_ok());

        let missing = parse_ok("@Constant 1 (label=\"ok\")");
        let error = document
            .schemas
            .validate_document(&missing)
            .expect_err("missing required");
        assert!(matches!(error, OgonError::Schema { .. }));
        assert!(error.to_string().contains("value"));

        let wrong = parse_ok("@Constant 1 (value=\"x\")");
        assert!(matches!(
            document.schemas.validate_document(&wrong),
            Err(OgonError::Schema { .. })
        ));

        let edge_missing = parse_ok("# 1 dataflow> 2");
        assert!(matches!(
            document.schemas.validate_document(&edge_missing),
            Err(OgonError::Schema { .. })
        ));

        assert!(matches!(
            parse_err("@schema \"Bad\" { x: int = \"s\" }"),
            OgonError::Schema { .. }
        ));
        assert!(matches!(
            parse_err("@schema \"Bad\" { x: nope }"),
            OgonError::Schema { .. }
        ));
        assert!(matches!(
            parse_err("@schema \"Bad\" { x: int }\n@schema \"Bad\" { y: int }"),
            OgonError::DuplicateItem { .. }
        ));
        assert!(matches!(
            parse_err("@schema \"Bad\" { x: int\n x: string }"),
            OgonError::Schema { .. }
        ));
        assert!(matches!(
            parse_err("@schema \"Bad\" { @optional x: int (required) }"),
            OgonError::Schema { .. }
        ));
        assert!(matches!(
            parse_err("@schema \"Bad\" { @weird x: int }"),
            OgonError::Schema { .. }
        ));
        assert!(matches!(
            parse_err("@schema \"Bad\" { x: int"),
            OgonError::Syntax { .. }
        ));
    }

    #[test]
    fn templates_define_use_escape_nested() {
        let source = r#"
@template "Spawn" (type, count) {
@Enemy "enemy_001" (species="{{type}}", count={{count}})
}
@use "Spawn" (type="Orc", count=5)
@template "Inner" (id) { @Leaf "{{id}}" }
@template "Outer" (id) { @use "Inner" (id="{{id}}") }
@use "Outer" (id="leaf-1")
@template "Wrap" (value) { @N "n1" (s="{{value}}", raw={{value}}) }
@use "Wrap" (value="a\"b\\c\n")
@MyTemplateClass
"#;
        let document = parse_ok(source);
        let enemy = document.node_by_id("enemy_001").expect("enemy");
        assert_eq!(
            enemy.get_attribute("species"),
            Some(&OgonValue::String("Orc".to_owned()))
        );
        assert_eq!(enemy.get_attribute("count"), Some(&OgonValue::Int(5)));
        let leaf = document.node_by_id("leaf-1").expect("leaf");
        assert_eq!(leaf.type_name, "Leaf");
        let wrapped = document.node_by_id("n1").expect("n1");
        let expected = OgonValue::String("a\"b\\c\n".to_owned());
        assert_eq!(wrapped.get_attribute("s"), Some(&expected));
        assert_eq!(wrapped.get_attribute("raw"), Some(&expected));
        let auto = document
            .graph
            .templates
            .get("MyTemplateClass")
            .expect("auto template");
        assert_eq!(auto.body, "@MyTemplateClass");
        let serialized = document.to_ogon().expect("serialize");
        let reparsed = parse_ok(&serialized);
        assert_eq!(document, reparsed);
    }

    #[test]
    fn template_errors_and_limits() {
        assert!(matches!(
            parse_err("@use \"Missing\" ()"),
            OgonError::Template { .. }
        ));
        assert!(matches!(
            parse_err("@template \"T\" (x) { @N \"a\" (v={{x}}) }\n@use \"T\" ()"),
            OgonError::Template { .. }
        ));
        assert!(matches!(
            parse_err("@template \"T\" (x) { @N \"a\" (v={{x}}) }\n@use \"T\" (x=1, y=2)"),
            OgonError::Template { .. }
        ));
        assert!(matches!(
            parse_err("@template \"T\" () { @N \"a\" (v={{bad}}) }\n@use \"T\" ()"),
            OgonError::Template { .. }
        ));
        assert!(matches!(
            parse_err("@template \"T\" () { @N \"a\" (v={{x) }\n@use \"T\" ()"),
            OgonError::Template { .. }
        ));
        assert!(matches!(
            parse_err("@template \"T\" (x, x) { @N \"a\" }"),
            OgonError::Template { .. }
        ));
        assert!(matches!(
            parse_err("@template \"T\" () { @N \"a\""),
            OgonError::Syntax { .. }
        ));
        let limits = OgonLimits {
            max_template_depth: 4,
            ..OgonLimits::default()
        };
        let error = OgonDocument::parse_with_options(
            "@template \"Loop\" () { @use \"Loop\" () }\n@use \"Loop\" ()",
            &OgonParseOptions::default().with_limits(limits),
        )
        .expect_err("recursive template");
        assert!(matches!(
            error,
            OgonError::Limit {
                kind: OgonLimitKind::TemplateDepth,
                ..
            }
        ));
        let limits = OgonLimits {
            max_template_body_bytes: 16,
            ..OgonLimits::default()
        };
        let error = OgonDocument::parse_with_options(
            "@template \"T\" () { @Node \"a\" (v=123456789012345) }",
            &OgonParseOptions::default().with_limits(limits),
        )
        .expect_err("body limit");
        assert!(matches!(
            error,
            OgonError::Limit {
                kind: OgonLimitKind::TemplateBodyBytes,
                ..
            }
        ));
        let long_body = format!(
            "@template \"T\" (x) {{ @Node \"a\" (v=\"{{{{x}}}}\") }}\n@use \"T\" (x=\"{}\")",
            "a".repeat(40)
        );
        let error = OgonDocument::parse_with_options(
            &long_body,
            &OgonParseOptions::default().with_limits(OgonLimits {
                max_template_body_bytes: 24,
                ..OgonLimits::default()
            }),
        )
        .expect_err("rendered limit");
        assert!(matches!(
            error,
            OgonError::Limit {
                kind: OgonLimitKind::TemplateBodyBytes,
                ..
            }
        ));
    }

    #[test]
    fn include_rejected_and_safe_resolution() {
        let temp = TempDir::new("include_ok");
        temp.write(
            "sub/child.ogon",
            "#!ogon version 1.0\n@Child 1 [c] (v=2)\n@Inner 2\n# 1 dataflow> 2\n@data \"D\" { a=1 }\n@table \"T\" { columns=[\"x\"] rows=[[1]] }\n@template \"Temp\" (a) { @T \"{{a}}\" }\n@schema \"Child\" { v: int required }\n",
        );
        let main = temp.write(
            "main.ogon",
            "#!ogon version 1.0\n@Root root (x=1)\n@include \"sub/child.ogon\"\n",
        );
        let document = OgonDocument::parse_file(&main).expect("parse file include");
        assert_eq!(document.graph.nodes.len(), 3);
        assert!(document.node_by_id("root").is_some());
        assert!(document.node_by_id("1").is_some());
        assert_eq!(document.graph.edges.len(), 1);
        assert!(document.graph.data_blocks.contains_key("D"));
        assert!(document.graph.tables.contains_key("T"));
        assert!(document.graph.templates.contains_key("Temp"));
        assert!(document.schemas.nodes.contains_key("Child"));
        let serialized = document.to_ogon().expect("serialize");
        assert_eq!(parse_ok(&serialized), document);

        let root_relative = temp.write("main2.ogon", "@Root 0\n@include \"/sub/child.ogon\"\n");
        let options = OgonParseOptions::default().with_include_root(&temp.path);
        let doc2 = OgonDocument::parse_file_with_options(&root_relative, &options)
            .expect("root-relative include");
        assert_eq!(doc2.graph.nodes.len(), 3);

        let no_root = parse_err("@include \"sub/child.ogon\"");
        assert!(matches!(no_root, OgonError::IncludeNotAllowed { .. }));
        let synthetic_with_root = OgonDocument::parse_with_options(
            "@include \"sub/child.ogon\"",
            &OgonParseOptions::default().with_include_root(&temp.path),
        )
        .expect("synthetic root include");
        assert_eq!(synthetic_with_root.graph.nodes.len(), 2);
        assert!(matches!(
            OgonDocument::parse_file(temp.path.join("missing.ogon")),
            Err(OgonError::Io { .. })
        ));
    }

    #[test]
    fn include_traversal_and_cycles() {
        let temp = TempDir::new("include_safety");
        temp.write("outside.ogon", "@Outside 1\n");
        let traversal = temp.write("root/main.ogon", "@include \"../outside.ogon\"\n");
        let root = temp.path.join("root");
        let options = OgonParseOptions::default().with_include_root(&root);
        let error = OgonDocument::parse_file_with_options(&traversal, &options)
            .expect_err("traversal rejected");
        assert!(matches!(error, OgonError::IncludeUnsafe { .. }));

        let nul_main = temp.write("root/nul.ogon", "@include \"a\\u0000b\"\n");
        let error = OgonDocument::parse_file_with_options(&nul_main, &options)
            .expect_err("nul path rejected");
        assert!(matches!(error, OgonError::IncludeUnsafe { .. }));

        if cfg!(windows) {
            let secret = temp.write("secret.ogon", "@Secret 1\n");
            let absolute = secret.to_string_lossy().replace('\\', "/");
            let abs_source = format!("@include \"{absolute}\"\n");
            let abs_main = temp.write("root/abs.ogon", &abs_source);
            let error = OgonDocument::parse_file_with_options(&abs_main, &options)
                .expect_err("absolute path rejected");
            assert!(matches!(error, OgonError::IncludeUnsafe { .. }));
        }

        let a = temp.write("cyc/a.ogon", "@include \"b.ogon\"\n");
        temp.write("cyc/b.ogon", "@include \"a.ogon\"\n");
        let cyc_options = OgonParseOptions::default().with_include_root(temp.path.join("cyc"));
        let error = OgonDocument::parse_file_with_options(&a, &cyc_options).expect_err("cycle");
        assert!(matches!(error, OgonError::IncludeCycle { .. }));

        let self_inc = temp.write("self.ogon", "@include \"self.ogon\"\n");
        let self_opts = OgonParseOptions::default().with_include_root(&temp.path);
        let error =
            OgonDocument::parse_file_with_options(&self_inc, &self_opts).expect_err("self cycle");
        assert!(matches!(error, OgonError::IncludeCycle { .. }));
    }

    #[test]
    fn include_limits_and_merge_errors() {
        let temp = TempDir::new("include_limits");
        let depth_main = temp.write("depth/a.ogon", "@include \"b.ogon\"\n");
        temp.write("depth/b.ogon", "@include \"c.ogon\"\n");
        temp.write("depth/c.ogon", "@C 1\n");
        let depth_opts = OgonParseOptions {
            limits: OgonLimits {
                max_include_depth: 1,
                ..OgonLimits::default()
            },
            ..OgonParseOptions::default().with_include_root(temp.path.join("depth"))
        };
        let error =
            OgonDocument::parse_file_with_options(&depth_main, &depth_opts).expect_err("depth");
        assert!(matches!(
            error,
            OgonError::Limit {
                kind: OgonLimitKind::IncludeDepth,
                ..
            }
        ));

        let size_main = temp.write("size/main.ogon", "@include \"big.ogon\"\n");
        temp.write("size/big.ogon", "@Big 1 (value=\"1234567890\")\n");
        let size_opts = OgonParseOptions {
            limits: OgonLimits {
                max_include_file_bytes: 8,
                ..OgonLimits::default()
            },
            ..OgonParseOptions::default().with_include_root(temp.path.join("size"))
        };
        let error =
            OgonDocument::parse_file_with_options(&size_main, &size_opts).expect_err("file size");
        assert!(matches!(
            error,
            OgonError::Limit {
                kind: OgonLimitKind::IncludeFileBytes,
                ..
            }
        ));

        let total_main = temp.write(
            "total/main.ogon",
            "@include \"one.ogon\"\n@include \"two.ogon\"\n",
        );
        temp.write("total/one.ogon", "@One 1\n");
        temp.write("total/two.ogon", "@Two 2\n");
        let total_opts = OgonParseOptions {
            limits: OgonLimits {
                max_include_total_bytes: 9,
                ..OgonLimits::default()
            },
            ..OgonParseOptions::default().with_include_root(temp.path.join("total"))
        };
        let error = OgonDocument::parse_file_with_options(&total_main, &total_opts)
            .expect_err("total size");
        assert!(matches!(
            error,
            OgonError::Limit {
                kind: OgonLimitKind::IncludeTotalBytes,
                ..
            }
        ));
        let files_opts = OgonParseOptions {
            limits: OgonLimits {
                max_include_files: 1,
                ..OgonLimits::default()
            },
            ..OgonParseOptions::default().with_include_root(temp.path.join("total"))
        };
        let error = OgonDocument::parse_file_with_options(&total_main, &files_opts)
            .expect_err("files limit");
        assert!(matches!(
            error,
            OgonError::Limit {
                kind: OgonLimitKind::IncludeFiles,
                ..
            }
        ));

        let missing_main = temp.write("missing/main.ogon", "@include \"nope.ogon\"\n");
        let error = OgonDocument::parse_file_with_options(
            &missing_main,
            &OgonParseOptions::default().with_include_root(temp.path.join("missing")),
        )
        .expect_err("missing include");
        assert!(matches!(error, OgonError::IncludeIo { .. }));

        let invalid_utf8 = temp.write_bytes("utf/main.ogon", b"@include \"bad.ogon\"\n");
        temp.write_bytes("utf/bad.ogon", &[0xFF, 0xFE, 0xFD]);
        let error = OgonDocument::parse_file_with_options(
            &invalid_utf8,
            &OgonParseOptions::default().with_include_root(temp.path.join("utf")),
        )
        .expect_err("invalid utf8");
        assert!(matches!(error, OgonError::IncludeIo { .. }));

        let duplicate_main = temp.write("dup/main.ogon", "@Same 1\n@include \"child.ogon\"\n");
        temp.write("dup/child.ogon", "@Same 1\n");
        let error = OgonDocument::parse_file_with_options(
            &duplicate_main,
            &OgonParseOptions::default().with_include_root(temp.path.join("dup")),
        )
        .expect_err("duplicate node");
        assert!(matches!(error, OgonError::DuplicateNode { .. }));
    }

    #[test]
    fn stream_frames_and_errors() {
        let source = "@event \"Jump\" (height=2.5)\n*||*\n@event \"Land\" (surface=\"grass\")\r\n  *||*  \r\n# 1 control> 2 (priority=\"high\")\n";
        let documents = parse_stream(source).expect("stream");
        assert_eq!(documents.len(), 3);
        assert_eq!(
            documents[0]
                .node_by_id("Jump")
                .and_then(|node| node.get_attribute("height")),
            Some(&OgonValue::Float(2.5))
        );
        assert_eq!(
            documents[1]
                .node_by_id("Land")
                .and_then(|node| node.get_attribute("surface")),
            Some(&OgonValue::String("grass".to_owned()))
        );
        assert_eq!(documents[2].graph.edges.len(), 1);
        let empty = parse_stream("").expect("empty stream");
        assert!(empty.is_empty());
        let skipped = parse_stream("*||*\n@A 1\n*||*\n\n").expect("skip empty");
        assert_eq!(skipped.len(), 1);

        let error = parse_stream("@A 1\n*||*\n@B (x=\n").expect_err("frame error");
        match error {
            OgonError::Stream {
                frame_index,
                source,
            } => {
                assert_eq!(frame_index, 1);
                assert!(matches!(*source, OgonError::Syntax { .. }));
                assert!(error_str_contains(&source, "Ошибка синтаксиса OGON"));
            }
            other => panic!("unexpected error: {other:?}"),
        }
        let options = OgonParseOptions {
            limits: OgonLimits {
                max_stream_frames: 1,
                ..OgonLimits::default()
            },
            ..OgonParseOptions::default()
        };
        let error =
            parse_stream_with_options("@A 1\n*||*\n@B 2\n", &options).expect_err("frame limit");
        assert!(matches!(
            error,
            OgonError::Limit {
                kind: OgonLimitKind::StreamFrames,
                ..
            }
        ));
    }

    fn error_str_contains(error: &OgonError, text: &str) -> bool {
        error.to_string().contains(text)
    }

    fn options_with(update: impl FnOnce(&mut OgonLimits)) -> OgonParseOptions {
        let mut limits = OgonLimits::default();
        update(&mut limits);
        OgonParseOptions::default().with_limits(limits)
    }

    fn parse_limit_kind(source: &str, update: impl FnOnce(&mut OgonLimits)) -> OgonLimitKind {
        let error = OgonDocument::parse_with_options(source, &options_with(update))
            .expect_err("expected limit error");
        match error {
            OgonError::Limit { kind, .. } => kind,
            other => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn limits_parser_core() {
        assert_eq!(
            parse_limit_kind("@Node 1", |limits| limits.max_input_bytes = 3),
            OgonLimitKind::InputBytes
        );
        assert_eq!(
            parse_limit_kind("@A 1\n@B 2\n", |limits| limits.max_tokens = 2),
            OgonLimitKind::Tokens
        );
        assert_eq!(
            parse_limit_kind("@A 1\n@B 2\n", |limits| limits.max_nodes = 1),
            OgonLimitKind::Nodes
        );
        assert_eq!(
            parse_limit_kind("@A 1\n@B 2\n# 1 > 2\n# 2 > 1\n", |limits| {
                limits.max_edges = 1;
            }),
            OgonLimitKind::Edges
        );
        assert_eq!(
            parse_limit_kind("# A > (B, C)", |limits| {
                limits.max_endpoints_per_edge = 1;
            }),
            OgonLimitKind::Endpoints
        );
        assert_eq!(
            parse_limit_kind("@N 1 [a, b]", |limits| limits.max_tags_per_item = 1),
            OgonLimitKind::ItemTags
        );
        assert_eq!(
            parse_limit_kind("@N 1 (a=1, b=2)", |limits| {
                limits.max_attributes_per_item = 1;
            }),
            OgonLimitKind::ItemAttributes
        );
        assert_eq!(
            parse_limit_kind("@N 1 (v=[[[1]]])", |limits| limits.max_depth = 1),
            OgonLimitKind::Depth
        );
        assert_eq!(
            parse_limit_kind("@N 1 (v=[1, 2])", |limits| {
                limits.max_container_entries = 1;
            }),
            OgonLimitKind::ContainerEntries
        );
        assert_eq!(
            parse_limit_kind("@N 1 (v=\"abcd\")", |limits| {
                limits.max_string_bytes = 3;
            }),
            OgonLimitKind::StringBytes
        );
        assert_eq!(
            parse_limit_kind("@Long 1", |limits| limits.max_identifier_bytes = 2),
            OgonLimitKind::IdentifierBytes
        );
        assert_eq!(
            parse_limit_kind("#!author \"a\"\n#!custom \"b\"\n", |limits| {
                limits.max_metadata_entries = 1;
            }),
            OgonLimitKind::MetadataEntries
        );
        assert_eq!(
            parse_limit_kind("@data \"A\" {}\n@data \"B\" {}\n", |limits| {
                limits.max_data_blocks = 1;
            }),
            OgonLimitKind::DataBlocks
        );
        assert_eq!(
            parse_limit_kind(
                "@table \"A\" { columns=[] rows=[] }\n@table \"B\" { columns=[] rows=[] }\n",
                |limits| {
                    limits.max_tables = 1;
                }
            ),
            OgonLimitKind::Tables
        );
        assert_eq!(
            parse_limit_kind(
                "@template \"A\" () { @A }\n@template \"B\" () { @B }\n",
                |limits| limits.max_templates = 1
            ),
            OgonLimitKind::Templates
        );
        assert_eq!(
            parse_limit_kind(
                "@schema \"A\" { x: int }\n@schema \"B\" { y: int }\n",
                |limits| limits.max_schemas = 1
            ),
            OgonLimitKind::Schemas
        );
    }

    #[test]
    fn limits_table_and_zero_depth() {
        assert_eq!(
            parse_limit_kind(
                "@table \"A\" { columns=[\"x\"] rows=[[1],[2]] }\n",
                |limits| limits.max_table_rows = 1
            ),
            OgonLimitKind::TableRows
        );
        assert_eq!(
            parse_limit_kind(
                "@table \"A\" { columns=[\"x\",\"y\"] rows=[] }\n",
                |limits| limits.max_table_columns = 1
            ),
            OgonLimitKind::TableColumns
        );
        let scalar = OgonDocument::parse_with_options(
            "@N 1 (v=1)",
            &options_with(|limits| limits.max_depth = 0),
        )
        .expect("scalar fits zero depth");
        assert_eq!(scalar.graph.nodes.len(), 1);
    }

    #[test]
    fn serializer_limits() {
        let mut document = OgonDocument::new();
        let mut node = OgonNode::new("Node", "1").with_attribute(
            "v",
            OgonValue::Array(vec![OgonValue::Int(1), OgonValue::Int(2)]),
        );
        node.tags = vec!["a".to_owned(), "b".to_owned()];
        node.attributes
            .insert("w".to_owned(), OgonValue::String("abc".to_owned()));
        document.graph.nodes.push(node);
        document.graph.edges.push(OgonEdge::directed(
            "flow",
            vec![OgonEndpoint::new("1", 0, OgonRole::Out)],
            vec![OgonEndpoint::new("2", 0, OgonRole::In)],
        ));
        assert!(matches!(
            document.to_ogon_with_limits(&OgonLimits {
                max_nodes: 0,
                ..OgonLimits::default()
            }),
            Err(OgonError::Limit {
                kind: OgonLimitKind::Nodes,
                ..
            })
        ));
        assert!(matches!(
            document.to_ogon_with_limits(&OgonLimits {
                max_edges: 0,
                ..OgonLimits::default()
            }),
            Err(OgonError::Limit {
                kind: OgonLimitKind::Edges,
                ..
            })
        ));
        assert!(matches!(
            document.to_ogon_with_limits(&OgonLimits {
                max_depth: 0,
                ..OgonLimits::default()
            }),
            Err(OgonError::Limit {
                kind: OgonLimitKind::Depth,
                ..
            })
        ));
        assert!(matches!(
            document.to_ogon_with_limits(&OgonLimits {
                max_container_entries: 1,
                ..OgonLimits::default()
            }),
            Err(OgonError::Limit {
                kind: OgonLimitKind::ContainerEntries,
                ..
            })
        ));
        assert!(matches!(
            document.to_ogon_with_limits(&OgonLimits {
                max_attributes_per_item: 1,
                ..OgonLimits::default()
            }),
            Err(OgonError::Limit {
                kind: OgonLimitKind::ItemAttributes,
                ..
            })
        ));
        assert!(matches!(
            document.to_ogon_with_limits(&OgonLimits {
                max_tags_per_item: 1,
                ..OgonLimits::default()
            }),
            Err(OgonError::Limit {
                kind: OgonLimitKind::ItemTags,
                ..
            })
        ));
        assert!(matches!(
            document.to_ogon_with_limits(&OgonLimits {
                max_string_bytes: 2,
                ..OgonLimits::default()
            }),
            Err(OgonError::Limit {
                kind: OgonLimitKind::StringBytes,
                ..
            })
        ));
    }

    #[test]
    fn serializer_validation_errors() {
        let mut bad_version = OgonDocument::new();
        bad_version.metadata.version = Some("2.0".to_owned());
        assert!(matches!(
            bad_version.to_ogon(),
            Err(OgonError::Serialize { .. })
        ));
        let mut duplicate = OgonDocument::new();
        duplicate.graph.nodes.push(OgonNode::new("A", "1"));
        duplicate.graph.nodes.push(OgonNode::new("A", "1"));
        assert!(matches!(
            duplicate.to_ogon(),
            Err(OgonError::DuplicateNode { .. })
        ));
        let mut bad_data = OgonDocument::new();
        bad_data
            .graph
            .data_blocks
            .insert("D".to_owned(), OgonValue::Int(1));
        assert!(matches!(
            bad_data.to_ogon(),
            Err(OgonError::Serialize { .. })
        ));
        let mut bad_table = OgonDocument::new();
        bad_table.graph.tables.insert(
            "T".to_owned(),
            OgonTable {
                name: "T".to_owned(),
                columns: vec!["a".to_owned()],
                rows: vec![vec![OgonValue::Int(1), OgonValue::Int(2)]],
            },
        );
        assert!(matches!(
            bad_table.to_ogon(),
            Err(OgonError::Serialize { .. })
        ));
        let mut bad_template = OgonDocument::new();
        bad_template.graph.templates.insert(
            "T".to_owned(),
            OgonTemplate {
                name: "T".to_owned(),
                params: Vec::new(),
                body: "@N {".to_owned(),
            },
        );
        assert!(matches!(
            bad_template.to_ogon(),
            Err(OgonError::Serialize { .. })
        ));
        let mut bad_node = OgonDocument::new();
        bad_node.graph.nodes.push(OgonNode::new("bad type", "1"));
        assert!(bad_node.to_ogon().is_err());
        let mut bad_tag = OgonDocument::new();
        bad_tag
            .graph
            .nodes
            .push(OgonNode::new("A", "1").with_tag(""));
        assert!(matches!(
            bad_tag.to_ogon(),
            Err(OgonError::Serialize { .. })
        ));
        let mut bad_edge = OgonDocument::new();
        bad_edge.graph.edges.push(OgonEdge {
            bidirectional: false,
            forward_type: "bad type".to_owned(),
            backward_type: String::new(),
            forward_endpoints: vec![OgonEndpoint::new("A", 0, OgonRole::Out)],
            backward_endpoints: Vec::new(),
            attributes: BTreeMap::new(),
            tags: Vec::new(),
        });
        assert!(matches!(
            bad_edge.to_ogon(),
            Err(OgonError::Serialize { .. })
        ));
    }

    #[test]
    fn numbers_overflow_nan_inf() {
        let document = parse_ok(
            "@N 1 (max=9223372036854775807, min=-9223372036854775808, e=1e3, small=2.5e-2, negzero=-0.0)",
        );
        let node = document.node_by_id("1").expect("node");
        assert_eq!(node.get_attribute("max"), Some(&OgonValue::Int(i64::MAX)));
        assert_eq!(node.get_attribute("min"), Some(&OgonValue::Int(i64::MIN)));
        assert_eq!(node.get_attribute("e"), Some(&OgonValue::Float(1000.0)));
        assert_eq!(node.get_attribute("small"), Some(&OgonValue::Float(0.025)));
        let negzero = node
            .get_attribute("negzero")
            .and_then(OgonValue::as_float)
            .expect("negzero");
        assert!(negzero.is_sign_negative());
        assert_eq!(parse_ok(&document.to_ogon().expect("serialize")), document);

        for source in [
            "@N 1 (v=9223372036854775808)",
            "@N 1 (v=-9223372036854775809)",
            "@N 1 (v=1e999)",
        ] {
            assert!(
                matches!(parse_err(source), OgonError::InvalidValue { .. }),
                "{source}"
            );
        }
        for source in [
            "@N 1 (v=NaN)",
            "@N 1 (v=inf)",
            "@N 1 (v=Infinity)",
            "@N 1 (v=1.)",
            "@N 1 (v=.5)",
            "@N 1 (v=1e)",
            "@N 1 (v=12abc)",
        ] {
            assert!(
                matches!(parse_err(source), OgonError::Syntax { .. }),
                "{source}"
            );
        }
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                OgonValue::Float(bad).to_ogon_string(),
                Err(OgonError::Serialize { .. })
            ));
        }
        assert_eq!(
            OgonValue::Float(2.0).to_ogon_string().expect("float"),
            "2.0"
        );
        for value in [
            0.1_f64,
            -0.0_f64,
            1e20_f64,
            1e-20_f64,
            f64::MIN_POSITIVE,
            f64::MAX,
        ] {
            let literal = OgonValue::Float(value)
                .to_ogon_string()
                .expect("serialize float");
            let doc = parse_ok(&format!("@N 1 (v={literal})"));
            let parsed = doc
                .node_by_id("1")
                .and_then(|node| node.get_attribute("v"))
                .and_then(OgonValue::as_float)
                .expect("parsed float");
            assert_eq!(parsed.to_bits(), value.to_bits(), "{literal}");
        }
    }

    #[test]
    fn strings_unicode_escape_and_positions() {
        let source = r#"@N 1 (s="Привет, мир! \"кот\" \\ \t \n \r \b \f \u0410 \uD83D\uDE00")"#;
        let document = parse_ok(source);
        let expected = "Привет, мир! \"кот\" \\ \t \n \r \u{08} \u{0c} А 😀";
        assert_eq!(
            document
                .node_by_id("1")
                .and_then(|node| node.get_attribute("s"))
                .and_then(OgonValue::as_str),
            Some(expected)
        );
        let serialized = document.to_ogon().expect("serialize unicode");
        assert_eq!(parse_ok(&serialized), document);
        assert!(serialized.contains("Привет"));

        let raw_control = format!("@N 1 (s=\"a{}\")", '\u{0001}');
        assert!(matches!(parse_err(&raw_control), OgonError::Syntax { .. }));
        for source in [
            r#"@N 1 (s="\x")"#,
            "@N 1 (s=\"abc",
            r#"@N 1 (s="\u12")"#,
            r#"@N 1 (s="\uD800")"#,
            r#"@N 1 (s="\uDC00")"#,
            r#"@N 1 (s="\uZZZZ")"#,
            r#"@N 1 (s="\uD800\u0041")"#,
        ] {
            assert!(
                matches!(parse_err(source), OgonError::Syntax { .. }),
                "{source}"
            );
        }

        let unicode_doc = parse_ok("@Узел \"идентификатор\" (ключ=\"значение\", число=42) [тег]");
        let unicode_node = unicode_doc
            .node_by_id("идентификатор")
            .expect("unicode node");
        assert_eq!(unicode_node.type_name, "Узел");
        assert_eq!(unicode_node.tags, vec!["тег"]);
        assert_eq!(
            unicode_node.get_attribute("ключ"),
            Some(&OgonValue::String("значение".to_owned()))
        );
        let unicode_ser = unicode_doc.to_ogon().expect("serialize unicode doc");
        assert_eq!(parse_ok(&unicode_ser), unicode_doc);

        let error = parse_err("@Node 1\n@Bad 2 (x=)\n");
        let position = error.position().expect("position");
        assert_eq!(position.line, 2);
        assert_eq!(position.column, 11);
        assert_eq!(position.offset, 18);
        let display = error.to_string();
        assert!(display.contains("Ошибка синтаксиса OGON"));
        assert!(display.contains("строка 2, колонка 11, смещение 18"));
        let boxed: Box<dyn std::error::Error> = Box::new(error);
        assert!(boxed.to_string().contains("Ошибка синтаксиса OGON"));
    }

    #[test]
    fn lenient_parse_recovers_and_no_partial_mutation() {
        let broken = "@Good 1\n@Bad (oops\n@Good 2 (value=42)\n# 1 broken>\n@Good 3\n";
        assert!(OgonDocument::parse(broken).is_err());
        let result =
            OgonDocument::parse_lenient(broken, &OgonParseOptions::default()).expect("lenient");
        assert_eq!(result.errors.len(), 2);
        assert!(result.document.node_by_id("1").is_some());
        assert!(result.document.node_by_id("2").is_some());
        assert!(result.document.node_by_id("3").is_some());
        assert!(!result.document.graph.templates.contains_key("Bad"));
        assert_eq!(
            result
                .document
                .node_by_id("2")
                .and_then(|node| node.get_attribute("value")),
            Some(&OgonValue::Int(42))
        );
        assert!(result.document.graph.edges.is_empty());
        assert!(result
            .errors
            .iter()
            .all(|error| error.to_string().contains("OGON")));
        let options = options_with(|limits| limits.max_tokens = 2);
        assert!(matches!(
            OgonDocument::parse_lenient("@A 1\n@B 2\n", &options),
            Err(OgonError::Limit {
                kind: OgonLimitKind::Tokens,
                ..
            })
        ));
    }

    #[test]
    fn malformed_inputs_and_empty_document() {
        let empty = parse_ok("");
        assert!(empty.metadata.is_empty());
        assert!(empty.graph.nodes.is_empty());
        assert!(empty.graph.edges.is_empty());
        assert_eq!(empty.to_ogon().expect("serialize empty"), "");
        assert_eq!(parse_ok(&empty.to_ogon().expect("serialize")), empty);
        let comments_only = parse_ok("// comment\n/* block */\n  \n");
        assert!(comments_only.graph.nodes.is_empty());

        for source in [
            "@N 1 (a=[1,])",
            "@N 1 (a={x=1,})",
            "@N 1 (a=)",
            "@N 1 [tag",
            "@N 1 [a,]",
            "@N 1 (a=1",
            "@N 1 (a=1))",
            "@",
            "@N 1 (a=1; b=2)",
            "/* unterminated",
            "@N 1 (a= +1)",
            "@N 1 (a=unknown)",
            "@N 1 (a=[)",
            "@N 1 (a={x})",
            "@N 1 (a=(x=1,)",
            "@N 1 \"bad id\" extra",
        ] {
            assert!(
                OgonDocument::parse(source).is_err(),
                "source should fail: {source}"
            );
        }
    }

    #[test]
    fn comments_inside_strings_and_hash_edges() {
        let document = parse_ok(
            "@N 1 (s=\"a // b /* c */\", t=\"# not comment\")\n// # 1 > 2\n# 1 > 2\n# 2 > 1\n",
        );
        let node = document.node_by_id("1").expect("node");
        assert_eq!(
            node.get_attribute("s").and_then(OgonValue::as_str),
            Some("a // b /* c */")
        );
        assert_eq!(
            node.get_attribute("t").and_then(OgonValue::as_str),
            Some("# not comment")
        );
        assert_eq!(document.graph.edges.len(), 2);
    }

    #[test]
    fn model_serializer_validation_graph_api() {
        let mut graph = OgonGraph::new();
        graph
            .add_node(
                OgonNode::new("A", "1")
                    .with_tag("t")
                    .with_attribute("x", OgonValue::Int(1)),
            )
            .expect("add node");
        assert!(matches!(
            graph.add_node(OgonNode::new("A", "1")),
            Err(OgonError::DuplicateNode { .. })
        ));
        assert!(matches!(
            graph.add_node(OgonNode::new("A", "")),
            Err(OgonError::Graph { .. })
        ));
        assert!(matches!(
            graph.add_edge(OgonEdge {
                bidirectional: false,
                forward_type: String::new(),
                backward_type: String::new(),
                forward_endpoints: Vec::new(),
                backward_endpoints: Vec::new(),
                attributes: BTreeMap::new(),
                tags: Vec::new(),
            }),
            Err(OgonError::Graph { .. })
        ));
        graph
            .add_edge(OgonEdge::directed(
                "flow",
                vec![OgonEndpoint::new("1", 0, OgonRole::Out)],
                vec![OgonEndpoint::new("1", 1, OgonRole::In)],
            ))
            .expect("add edge");
        graph
            .insert_data_block("D", OgonValue::Object(BTreeMap::new()))
            .expect("data");
        assert!(matches!(
            graph.insert_data_block("D", OgonValue::Object(BTreeMap::new())),
            Err(OgonError::DuplicateItem { .. })
        ));
        assert!(matches!(
            graph.insert_data_block("Bad", OgonValue::Int(1)),
            Err(OgonError::Graph { .. })
        ));
        graph
            .insert_table(OgonTable {
                name: "T".to_owned(),
                columns: vec!["a".to_owned()],
                rows: vec![vec![OgonValue::Int(1)]],
            })
            .expect("table");
        assert!(matches!(
            graph.insert_table(OgonTable {
                name: "T".to_owned(),
                columns: Vec::new(),
                rows: Vec::new(),
            }),
            Err(OgonError::DuplicateItem { .. })
        ));
        graph
            .insert_template(OgonTemplate {
                name: "Tpl".to_owned(),
                params: vec!["x".to_owned()],
                body: "@N \"a\" (v={{x}})".to_owned(),
            })
            .expect("template");
        assert!(matches!(
            graph.insert_template(OgonTemplate {
                name: "Tpl".to_owned(),
                params: Vec::new(),
                body: String::new(),
            }),
            Err(OgonError::DuplicateItem { .. })
        ));
        graph.validate_references().expect("edge refs valid");
        let metadata = OgonMetadata {
            version: Some("1.0".to_owned()),
            author: Some("me".to_owned()),
            description: Some("desc".to_owned()),
            custom: BTreeMap::from([("k".to_owned(), "v".to_owned())]),
        };
        let document = OgonDocument::from_graph(graph, metadata);
        assert_eq!(document.metadata.len(), 4);
        assert_eq!(document.metadata.get("k"), Some("v"));
        assert!(document.node_by_id("1").is_some());
        let serialized = document.to_ogon().expect("serialize model");
        assert_eq!(parse_ok(&serialized), document);
        let back = document.clone().into_graph();
        assert_eq!(back.nodes.len(), 1);
    }

    #[test]
    fn template_and_value_helpers() {
        let template = OgonTemplate {
            name: "Tpl".to_owned(),
            params: vec!["x".to_owned()],
            body: "@N \"a\" (v={{x}})".to_owned(),
        };
        let args = BTreeMap::from([("x".to_owned(), OgonValue::Int(7))]);
        assert_eq!(template.render(&args).expect("render"), "@N \"a\" (v=7)");
        assert!(template.render(&BTreeMap::new()).is_err());

        let value = OgonValue::from("text");
        assert_eq!(value.type_name(), "string");
        assert_eq!(value.as_str(), Some("text"));
        assert_eq!(OgonValue::from(true).as_bool(), Some(true));
        assert_eq!(OgonValue::from(5_i64).as_int(), Some(5));
        assert_eq!(OgonValue::Float(1.5).as_float(), Some(1.5));
        assert_eq!(OgonValue::Null.get("x"), None);
        assert_eq!(
            OgonValue::Array(vec![OgonValue::Int(1)]).get_index(0),
            Some(&OgonValue::Int(1))
        );
        assert_eq!(OgonRole::from_name("in"), OgonRole::In);
        assert_eq!(OgonRole::from_name("out"), OgonRole::Out);
        assert_eq!(OgonRole::from_name("inout"), OgonRole::InOut);
        assert_eq!(OgonRole::from_name("custom").as_str(), "custom");
        assert!(OgonSchemaRegistry::default().is_empty());

        let bridge = TextBridge;
        let json = bridge.value_to_json(&OgonValue::Int(3)).expect("to json");
        assert_eq!(json, "3");
        assert_eq!(
            bridge.json_to_value(&json).expect("from json"),
            OgonValue::String("3".to_owned())
        );
    }

    #[test]
    fn deterministic_benchmark_smoke() {
        let mut source = String::from("#!ogon version 1.0\n");
        for index in 0..400 {
            writeln!(
                source,
                "@Node {index} [bench, \"группа\"] (value={index}, name=\"узел {index}\", data=[{index}, true, null])"
            )
            .expect("write source");
        }
        for index in 0..399 {
            writeln!(source, "# {index} dataflow> {} (weight={index})", index + 1)
                .expect("write source");
        }
        writeln!(
            source,
            "@data \"Stats\" {{ count=400, tags=[\"a\",\"b\"] }}"
        )
        .expect("write source");
        writeln!(
            source,
            "@table \"Grid\" {{ columns=[\"id\",\"val\"] rows=[[1,10],[2,20]] }}"
        )
        .expect("write source");

        let first_doc = parse_ok(&source);
        let second_doc = parse_ok(&source);
        assert_eq!(first_doc, second_doc);
        assert_eq!(first_doc.graph.nodes.len(), 400);
        assert_eq!(first_doc.graph.edges.len(), 399);
        assert_eq!(first_doc.graph.data_blocks.len(), 1);
        assert_eq!(first_doc.graph.tables.len(), 1);

        let first = first_doc.to_ogon().expect("serialize first");
        let second = second_doc.to_ogon().expect("serialize second");
        assert_eq!(first, second);
        let reparsed = parse_ok(&first);
        assert_eq!(reparsed, first_doc);
        assert_eq!(reparsed.to_ogon().expect("serialize reparsed"), first);

        assert_eq!(fnv1a(first.as_bytes()), fnv1a(second.as_bytes()));
        assert_eq!(
            fnv1a(first.as_bytes()),
            fnv1a(parse_ok(&second).to_ogon().expect("third").as_bytes())
        );
    }
}
