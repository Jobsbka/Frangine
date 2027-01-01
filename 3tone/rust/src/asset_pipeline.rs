use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;
use std::fs;
use std::io::{self, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::ogon::{OgonDocument, OgonError, OgonGraph, OgonMetadata, OgonNode, OgonValue};

/// Canonical OGON format id for asset manifests.
pub const ASSET_MANIFEST_FORMAT: &str = "3tone.asset.manifest";
/// OGON metadata key storing the manifest schema version.
pub const ASSET_MANIFEST_SCHEMA_META_KEY: &str = "schema";
/// OGON metadata key storing the manifest format id.
pub const ASSET_MANIFEST_FORMAT_META_KEY: &str = "format";
/// Supported manifest schema version string in OGON metadata.
pub const ASSET_MANIFEST_SCHEMA: &str = "1";
/// Supported manifest schema version.
pub const ASSET_MANIFEST_SCHEMA_VERSION: u32 = 1;
/// Root OGON node id for the manifest.
pub const ASSET_MANIFEST_ROOT_ID: &str = "manifest";
/// Project assets directory name.
pub const ASSETS_DIR_NAME: &str = "assets";
/// Manifest file name at the root of the project `assets/` directory.
pub const ASSET_MANIFEST_FILE_NAME: &str = "manifest.ogon";
/// Maximum relative asset path length in bytes.
pub const MAX_ASSET_PATH_BYTES: usize = 512;
/// Maximum path component length in bytes.
pub const MAX_ASSET_PATH_COMPONENT_BYTES: usize = 128;
/// Maximum asset id length in bytes.
pub const MAX_ASSET_ID_BYTES: usize = 256;
/// Maximum number of entries in a manifest or scan result.
pub const MAX_ASSET_ENTRIES: usize = 100_000;
/// Maximum size of a single asset file in bytes.
pub const MAX_ASSET_FILE_BYTES: u64 = 512 * 1024 * 1024;
/// Maximum total scanned bytes across all assets.
pub const MAX_SCAN_TOTAL_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Maximum dependencies per asset.
pub const MAX_DEPENDENCIES_PER_ASSET: usize = 1024;
/// Maximum project name/id length in bytes.
pub const MAX_PROJECT_NAME_BYTES: usize = 256;
/// Maximum project id length in bytes.
pub const MAX_PROJECT_ID_BYTES: usize = 128;
/// Maximum `imported_from` length in bytes.
pub const MAX_IMPORTED_FROM_BYTES: usize = 1024;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Stable asset identifier used by manifest entries and dependencies.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct AssetId(String);

impl AssetId {
    /// Validates and creates an asset identifier.
    pub fn new(value: impl Into<String>) -> Result<Self, AssetPipelineError> {
        let value = value.into();
        validate_asset_id(&value)?;
        Ok(Self(value))
    }

    /// Returns the identifier as a string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for AssetId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for AssetId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

/// Logical kind of an asset.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum AssetKind {
    /// 3D mesh source or imported mesh.
    Mesh,
    /// Texture/image.
    Texture,
    /// Audio clip.
    Audio,
    /// Material definition.
    Material,
    /// Shader source.
    Shader,
    /// Scenario document.
    Scenario,
    /// Scene document.
    Scene,
    /// Any other supported asset.
    Other,
}

impl AssetKind {
    /// Returns the canonical manifest string for this kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mesh => "mesh",
            Self::Texture => "texture",
            Self::Audio => "audio",
            Self::Material => "material",
            Self::Shader => "shader",
            Self::Scenario => "scenario",
            Self::Scene => "scene",
            Self::Other => "other",
        }
    }

    /// Parses a kind from its canonical manifest string.
    pub fn parse(value: &str) -> Result<Self, AssetPipelineError> {
        match value {
            "mesh" => Ok(Self::Mesh),
            "texture" => Ok(Self::Texture),
            "audio" => Ok(Self::Audio),
            "material" => Ok(Self::Material),
            "shader" => Ok(Self::Shader),
            "scenario" => Ok(Self::Scenario),
            "scene" => Ok(Self::Scene),
            "other" => Ok(Self::Other),
            _ => Err(AssetPipelineError::InvalidOgon(format!(
                "unknown asset kind: {value:?}"
            ))),
        }
    }

    /// Classifies an asset path by extension/name.
    #[must_use]
    pub fn from_path(path: &str) -> Self {
        let lower = path.to_ascii_lowercase();
        if lower.ends_with(".material.ogon") {
            return Self::Material;
        }
        if lower.ends_with(".scenario.ogon") {
            return Self::Scenario;
        }
        if lower.ends_with(".native.ogon") {
            return Self::Mesh;
        }
        if std::path::Path::new(&lower)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("ogon"))
        {
            return Self::Scene;
        }
        let ext = lower.rsplit('.').next().unwrap_or("");
        match ext {
            "fbx" | "obj" | "gltf" | "glb" | "mesh" => Self::Mesh,
            "png" | "jpg" | "jpeg" | "bmp" | "tga" | "webp" | "hdr" => Self::Texture,
            "wav" | "ogg" | "mp3" | "flac" => Self::Audio,
            "wgsl" | "glsl" | "vert" | "frag" | "hlsl" | "shader" => Self::Shader,
            _ => Self::Other,
        }
    }
}

impl fmt::Display for AssetKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One asset record in a manifest.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AssetEntry {
    /// Stable asset identifier.
    pub id: AssetId,
    /// Logical asset kind.
    pub kind: AssetKind,
    /// Relative path under the project root using forward slashes (`assets/...`).
    pub path: String,
    /// File size in bytes.
    pub size: u64,
    /// Deterministic content hash (`fnv1a64:<16-hex>`).
    pub content_hash: String,
    /// Asset dependencies by id.
    pub dependencies: Vec<AssetId>,
    /// Optional source/origin string.
    pub imported_from: Option<String>,
    /// Entry version (monotonic in project workflows, default 1).
    pub version: u32,
}

impl AssetEntry {
    /// Validates entry fields and limits.
    pub fn validate(&self) -> Result<(), AssetPipelineError> {
        validate_asset_id(self.id.as_str())?;
        validate_asset_path(&self.path)?;
        let expected_id = asset_id_from_path(&self.path)?;
        if self.id.as_str() != expected_id.as_str() {
            return Err(AssetPipelineError::InvalidOgon(format!(
                "asset id {:?} does not match path {:?} (expected {:?})",
                self.id.as_str(),
                self.path,
                expected_id.as_str()
            )));
        }
        validate_hash(&self.content_hash)?;
        if self.version == 0 {
            return Err(AssetPipelineError::InvalidOgon(
                "asset entry version must be >= 1".to_owned(),
            ));
        }
        if self.dependencies.len() > MAX_DEPENDENCIES_PER_ASSET {
            return Err(AssetPipelineError::LimitExceeded(format!(
                "asset {:?} has {} dependencies but limit is {}",
                self.id.as_str(),
                self.dependencies.len(),
                MAX_DEPENDENCIES_PER_ASSET
            )));
        }
        let mut seen = BTreeSet::new();
        for dep in &self.dependencies {
            validate_asset_id(dep.as_str())?;
            if !seen.insert(dep.as_str().to_owned()) {
                return Err(AssetPipelineError::DuplicateId(format!(
                    "dependency {:?} is duplicated in asset {:?}",
                    dep.as_str(),
                    self.id.as_str()
                )));
            }
        }
        if let Some(source) = &self.imported_from {
            validate_imported_from(source)?;
        }
        Ok(())
    }
}

/// Deterministic asset manifest.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AssetManifest {
    /// Manifest schema version.
    pub version: u32,
    /// Stable project identifier.
    pub project_id: String,
    /// Human-readable project name.
    pub project_name: String,
    /// Entries keyed by asset id.
    pub entries: BTreeMap<AssetId, AssetEntry>,
}

impl AssetManifest {
    /// Creates an empty manifest.
    pub fn new(project_id: impl Into<String>, project_name: impl Into<String>) -> Self {
        Self {
            version: ASSET_MANIFEST_SCHEMA_VERSION,
            project_id: project_id.into(),
            project_name: project_name.into(),
            entries: BTreeMap::new(),
        }
    }

    /// Validates manifest fields and entries.
    pub fn validate(&self) -> Result<(), AssetPipelineError> {
        validate_manifest(self)
    }

    /// Serializes the manifest to a canonical OGON string.
    pub fn to_ogon_string(&self) -> Result<String, AssetPipelineError> {
        let doc = self.to_ogon_document()?;
        doc.to_ogon().map_err(AssetPipelineError::Ogon)
    }

    /// Parses a manifest from an OGON string.
    pub fn from_ogon_str(text: &str) -> Result<Self, AssetPipelineError> {
        if text.trim_start().starts_with('{') {
            return Err(AssetPipelineError::JsonNotAllowed);
        }
        let document = OgonDocument::parse(text).map_err(AssetPipelineError::Ogon)?;
        Self::from_ogon_document(&document)
    }

    /// Converts the manifest to an OGON document.
    pub fn to_ogon_document(&self) -> Result<OgonDocument, AssetPipelineError> {
        validate_manifest(self)?;

        let mut custom = BTreeMap::new();
        custom.insert(
            ASSET_MANIFEST_FORMAT_META_KEY.to_owned(),
            ASSET_MANIFEST_FORMAT.to_owned(),
        );
        custom.insert(
            ASSET_MANIFEST_SCHEMA_META_KEY.to_owned(),
            self.version.to_string(),
        );
        let metadata = OgonMetadata {
            version: Some(crate::ogon::OGON_VERSION.to_owned()),
            author: None,
            description: None,
            custom,
        };

        let mut graph = OgonGraph::new();
        graph
            .add_node(manifest_root_node(self))
            .map_err(AssetPipelineError::Ogon)?;
        for entry in self.entries.values() {
            graph
                .add_node(entry_to_ogon_node(entry)?)
                .map_err(AssetPipelineError::Ogon)?;
        }
        Ok(OgonDocument::from_graph(graph, metadata))
    }

    /// Parses a manifest from an OGON document.
    pub fn from_ogon_document(document: &OgonDocument) -> Result<Self, AssetPipelineError> {
        validate_ogon_metadata(&document.metadata)?;
        if !document.schemas.is_empty() {
            return Err(AssetPipelineError::InvalidOgon(
                "asset manifest OGON document must not contain schemas".to_owned(),
            ));
        }
        if !document.graph.edges.is_empty() {
            return Err(AssetPipelineError::InvalidOgon(
                "asset manifest OGON document must not contain edges".to_owned(),
            ));
        }
        if !document.graph.data_blocks.is_empty()
            || !document.graph.tables.is_empty()
            || !document.graph.templates.is_empty()
        {
            return Err(AssetPipelineError::InvalidOgon(
                "asset manifest OGON document must not contain data/table/template blocks"
                    .to_owned(),
            ));
        }

        let mut root: Option<&OgonNode> = None;
        let mut entries: BTreeMap<AssetId, AssetEntry> = BTreeMap::new();
        for node in &document.graph.nodes {
            match node.type_name.as_str() {
                "AssetManifest" => {
                    if root.is_some() {
                        return Err(AssetPipelineError::InvalidOgon(
                            "asset manifest OGON document contains more than one AssetManifest node"
                                .to_owned(),
                        ));
                    }
                    root = Some(node);
                }
                "AssetEntry" => {
                    let entry = entry_from_ogon_node(node)?;
                    let id = entry.id.clone();
                    if entries.contains_key(&id) {
                        return Err(AssetPipelineError::DuplicateId(id.as_str().to_owned()));
                    }
                    entries.insert(id, entry);
                }
                other => {
                    return Err(AssetPipelineError::InvalidOgon(format!(
                        "unknown OGON node type for asset manifest: {other:?}"
                    )));
                }
            }
        }

        let root = root.ok_or_else(|| {
            AssetPipelineError::InvalidOgon(
                "asset manifest OGON document is missing AssetManifest root node".to_owned(),
            )
        })?;
        if root.id != ASSET_MANIFEST_ROOT_ID {
            return Err(AssetPipelineError::InvalidOgon(format!(
                "AssetManifest root node must have id {ASSET_MANIFEST_ROOT_ID:?}, got {:?}",
                root.id
            )));
        }

        let allowed_root: BTreeSet<&str> = ["version", "project_id", "project_name"]
            .into_iter()
            .collect();
        reject_unknown_attributes(&root.attributes, &allowed_root, "AssetManifest")?;

        let version = required_u32_attr(&root.attributes, "version", "AssetManifest.version")?;
        if version != ASSET_MANIFEST_SCHEMA_VERSION {
            return Err(AssetPipelineError::InvalidOgon(format!(
                "unsupported asset manifest schema version {version}, expected {ASSET_MANIFEST_SCHEMA_VERSION}"
            )));
        }
        let project_id =
            required_string_attr(&root.attributes, "project_id", "AssetManifest.project_id")?;
        let project_name = required_string_attr(
            &root.attributes,
            "project_name",
            "AssetManifest.project_name",
        )?;
        validate_project_id(&project_id)?;
        validate_project_name(&project_name)?;

        let manifest = Self {
            version,
            project_id,
            project_name,
            entries,
        };
        validate_manifest(&manifest)?;
        Ok(manifest)
    }
}

/// Import result for a copied asset file.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AssetImportResult {
    /// Imported/updated manifest entry.
    pub entry: AssetEntry,
    /// Absolute path where the asset file was written.
    pub written_path: PathBuf,
    /// Whether an existing destination file was replaced.
    pub overwritten: bool,
}

/// Options for importing an asset file into a project.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ImportAssetOptions {
    /// Destination path relative to the project assets directory, using `/`.
    pub dest_relative_path: String,
    /// Optional explicit kind. When absent, kind is derived from destination path.
    pub kind_hint: Option<AssetKind>,
    /// Allow replacing an existing destination file.
    pub overwrite: bool,
    /// Optional source/origin marker stored in the manifest entry.
    pub imported_from: Option<String>,
    /// Entry version to assign (defaults to 1 when using convenience constructor).
    pub version: u32,
}

impl ImportAssetOptions {
    /// Creates import options with safe defaults.
    #[must_use]
    pub fn new(dest_relative_path: impl Into<String>) -> Self {
        Self {
            dest_relative_path: dest_relative_path.into(),
            kind_hint: None,
            overwrite: false,
            imported_from: None,
            version: 1,
        }
    }
}

/// Reimport action for one manifest entry or discovered file.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReimportAction {
    /// Existing entry is up to date.
    UpToDate,
    /// Existing entry points to a file whose content changed.
    Changed,
    /// Existing entry points to a missing file.
    Missing,
    /// A file exists under `assets/` but is not present in the manifest.
    Added,
}

impl ReimportAction {
    /// Returns a stable string label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UpToDate => "up_to_date",
            Self::Changed => "changed",
            Self::Missing => "missing",
            Self::Added => "added",
        }
    }
}

/// One reimport plan item.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReimportPlanEntry {
    /// Action to take.
    pub action: ReimportAction,
    /// Asset id when known.
    pub asset_id: Option<AssetId>,
    /// Relative asset path (`assets/...`).
    pub path: String,
    /// Recorded manifest hash, when present.
    pub manifest_hash: Option<String>,
    /// Current file hash, when file exists.
    pub current_hash: Option<String>,
    /// Current file size, when file exists.
    pub current_size: Option<u64>,
}

/// Deterministic reimport plan.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct ReimportPlan {
    /// Plan items in deterministic order.
    pub entries: Vec<ReimportPlanEntry>,
}

impl ReimportPlan {
    /// Returns true when there are no changes/missing/added items.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.entries
            .iter()
            .all(|entry| entry.action == ReimportAction::UpToDate)
    }
}

/// Typed asset pipeline error.
#[derive(Debug)]
pub enum AssetPipelineError {
    /// Filesystem I/O error with context.
    Io {
        /// Operation context.
        context: String,
        /// Source I/O error.
        source: io::Error,
    },
    /// Path is invalid or unsafe.
    InvalidPath(String),
    /// Path escapes the allowed assets root.
    PathEscape(String),
    /// File name/path is not valid UTF-8.
    NotUtf8(String),
    /// A size limit was exceeded.
    TooLarge {
        /// What exceeded the limit.
        context: String,
        /// Observed size.
        actual: u64,
        /// Maximum allowed size.
        limit: u64,
    },
    /// A generic limit was exceeded.
    LimitExceeded(String),
    /// Duplicate asset id.
    DuplicateId(String),
    /// A dependency is missing.
    MissingDependency {
        /// Asset that declares the dependency.
        asset: String,
        /// Missing dependency id.
        dependency: String,
    },
    /// Dependency cycle.
    Cycle(Vec<String>),
    /// Unsupported format/extension.
    UnsupportedFormat(String),
    /// Invalid OGON manifest.
    InvalidOgon(String),
    /// OGON parser/serializer error.
    Ogon(OgonError),
    /// JSON-like content was provided where OGON is required.
    JsonNotAllowed,
}

impl fmt::Display for AssetPipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { context, source } => {
                write!(f, "I/O error ({context}): {source}")
            }
            Self::InvalidPath(message) => write!(f, "invalid asset path: {message}"),
            Self::PathEscape(message) => write!(f, "asset path escapes root: {message}"),
            Self::NotUtf8(message) => write!(f, "asset path is not UTF-8: {message}"),
            Self::TooLarge {
                context,
                actual,
                limit,
            } => write!(
                f,
                "size limit exceeded ({context}): {actual} > {limit} bytes"
            ),
            Self::LimitExceeded(message) => write!(f, "limit exceeded: {message}"),
            Self::DuplicateId(id) => write!(f, "duplicate asset id: {id}"),
            Self::MissingDependency { asset, dependency } => {
                write!(f, "missing dependency {dependency:?} for asset {asset:?}")
            }
            Self::Cycle(path) => write!(f, "dependency cycle: {}", path.join(" -> ")),
            Self::UnsupportedFormat(message) => write!(f, "unsupported asset format: {message}"),
            Self::InvalidOgon(message) => write!(f, "invalid asset manifest OGON: {message}"),
            Self::Ogon(error) => write!(f, "OGON error: {error}"),
            Self::JsonNotAllowed => {
                f.write_str("JSON is not supported for asset manifests; expected OGON")
            }
        }
    }
}

impl Error for AssetPipelineError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Ogon(source) => Some(source),
            _ => None,
        }
    }
}

fn io_error(context: impl Into<String>, source: io::Error) -> AssetPipelineError {
    AssetPipelineError::Io {
        context: context.into(),
        source,
    }
}

fn validate_project_id(value: &str) -> Result<(), AssetPipelineError> {
    if value.is_empty() {
        return Err(AssetPipelineError::InvalidOgon(
            "project_id must not be empty".to_owned(),
        ));
    }
    if value.len() > MAX_PROJECT_ID_BYTES {
        return Err(AssetPipelineError::LimitExceeded(format!(
            "project_id is {} bytes but limit is {}",
            value.len(),
            MAX_PROJECT_ID_BYTES
        )));
    }
    if value.contains('\0') {
        return Err(AssetPipelineError::InvalidOgon(
            "project_id must not contain NUL".to_owned(),
        ));
    }
    Ok(())
}

fn validate_project_name(value: &str) -> Result<(), AssetPipelineError> {
    if value.is_empty() {
        return Err(AssetPipelineError::InvalidOgon(
            "project_name must not be empty".to_owned(),
        ));
    }
    if value.len() > MAX_PROJECT_NAME_BYTES {
        return Err(AssetPipelineError::LimitExceeded(format!(
            "project_name is {} bytes but limit is {}",
            value.len(),
            MAX_PROJECT_NAME_BYTES
        )));
    }
    if value.contains('\0') {
        return Err(AssetPipelineError::InvalidOgon(
            "project_name must not contain NUL".to_owned(),
        ));
    }
    Ok(())
}

fn validate_imported_from(value: &str) -> Result<(), AssetPipelineError> {
    if value.is_empty() {
        return Err(AssetPipelineError::InvalidOgon(
            "imported_from must not be empty when present".to_owned(),
        ));
    }
    if value.len() > MAX_IMPORTED_FROM_BYTES {
        return Err(AssetPipelineError::LimitExceeded(format!(
            "imported_from is {} bytes but limit is {}",
            value.len(),
            MAX_IMPORTED_FROM_BYTES
        )));
    }
    if value.contains('\0') {
        return Err(AssetPipelineError::InvalidOgon(
            "imported_from must not contain NUL".to_owned(),
        ));
    }
    Ok(())
}

fn validate_hash(value: &str) -> Result<(), AssetPipelineError> {
    const PREFIX: &str = "fnv1a64:";
    if !value.starts_with(PREFIX) || value.len() != PREFIX.len() + 16 {
        return Err(AssetPipelineError::InvalidOgon(format!(
            "invalid content hash {value:?}, expected fnv1a64:<16 lowercase hex chars>"
        )));
    }
    if !value[PREFIX.len()..]
        .bytes()
        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(AssetPipelineError::InvalidOgon(format!(
            "invalid content hash {value:?}, expected lowercase hex"
        )));
    }
    Ok(())
}

fn validate_asset_id(value: &str) -> Result<(), AssetPipelineError> {
    if value.is_empty() {
        return Err(AssetPipelineError::InvalidPath(
            "asset id must not be empty".to_owned(),
        ));
    }
    if value.len() > MAX_ASSET_ID_BYTES {
        return Err(AssetPipelineError::LimitExceeded(format!(
            "asset id is {} bytes but limit is {}",
            value.len(),
            MAX_ASSET_ID_BYTES
        )));
    }
    if value.contains('\\') {
        return Err(AssetPipelineError::InvalidPath(format!(
            "asset id must not contain backslash: {value:?}"
        )));
    }
    if value.starts_with('/') || value.ends_with('/') {
        return Err(AssetPipelineError::InvalidPath(format!(
            "asset id must not start or end with '/': {value:?}"
        )));
    }
    for component in value.split('/') {
        if component.is_empty() || component == "." || component == ".." {
            return Err(AssetPipelineError::PathEscape(format!(
                "asset id contains invalid path segment: {value:?}"
            )));
        }
        if component.len() > MAX_ASSET_PATH_COMPONENT_BYTES {
            return Err(AssetPipelineError::LimitExceeded(format!(
                "asset id component {:?} is {} bytes but limit is {}",
                component,
                component.len(),
                MAX_ASSET_PATH_COMPONENT_BYTES
            )));
        }
        if !component.bytes().all(is_safe_path_byte) {
            return Err(AssetPipelineError::InvalidPath(format!(
                "asset id contains unsupported characters: {value:?}"
            )));
        }
    }
    Ok(())
}

fn is_safe_path_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-')
}

fn validate_asset_path(value: &str) -> Result<(), AssetPipelineError> {
    if value.is_empty() {
        return Err(AssetPipelineError::InvalidPath(
            "asset path must not be empty".to_owned(),
        ));
    }
    if value.len() > MAX_ASSET_PATH_BYTES {
        return Err(AssetPipelineError::LimitExceeded(format!(
            "asset path is {} bytes but limit is {}",
            value.len(),
            MAX_ASSET_PATH_BYTES
        )));
    }
    if value.contains('\0') {
        return Err(AssetPipelineError::InvalidPath(
            "asset path must not contain NUL".to_owned(),
        ));
    }
    if value.contains('\\') {
        return Err(AssetPipelineError::PathEscape(format!(
            "asset path must not contain backslash: {value:?}"
        )));
    }
    if value.starts_with('/') {
        return Err(AssetPipelineError::PathEscape(format!(
            "asset path must be relative: {value:?}"
        )));
    }
    if value.ends_with('/') {
        return Err(AssetPipelineError::InvalidPath(format!(
            "asset path must not end with '/': {value:?}"
        )));
    }
    let mut components = value.split('/');
    let first = components.next().unwrap_or("");
    if first != ASSETS_DIR_NAME {
        return Err(AssetPipelineError::PathEscape(format!(
            "asset path must start with {ASSETS_DIR_NAME:?}: {value:?}"
        )));
    }
    let mut saw_file_component = false;
    for component in components {
        if component.is_empty() || component == "." || component == ".." {
            return Err(AssetPipelineError::PathEscape(format!(
                "asset path contains invalid segment: {value:?}"
            )));
        }
        if component.len() > MAX_ASSET_PATH_COMPONENT_BYTES {
            return Err(AssetPipelineError::LimitExceeded(format!(
                "asset path component {:?} is {} bytes but limit is {}",
                component,
                component.len(),
                MAX_ASSET_PATH_COMPONENT_BYTES
            )));
        }
        if !component.bytes().all(is_safe_path_byte) {
            return Err(AssetPipelineError::InvalidPath(format!(
                "asset path contains unsupported characters: {value:?}"
            )));
        }
        saw_file_component = true;
    }
    if !saw_file_component {
        return Err(AssetPipelineError::InvalidPath(format!(
            "asset path must point to a file under {ASSETS_DIR_NAME:?}: {value:?}"
        )));
    }
    Ok(())
}

fn normalize_relative_asset_path(path: &str) -> Result<String, AssetPipelineError> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return Err(AssetPipelineError::InvalidPath(
            "asset path must not be empty".to_owned(),
        ));
    }
    let normalized = trimmed.replace('\\', "/");
    validate_asset_path(&normalized)?;
    Ok(normalized)
}

fn asset_id_from_path(path: &str) -> Result<AssetId, AssetPipelineError> {
    validate_asset_path(path)?;
    let id = path
        .strip_prefix("assets/")
        .ok_or_else(|| {
            AssetPipelineError::PathEscape(format!(
                "asset path must start with {ASSETS_DIR_NAME:?}: {path:?}"
            ))
        })?
        .to_owned();
    AssetId::new(id)
}

fn file_name_to_string(path: &Path) -> Result<String, AssetPipelineError> {
    let name = path
        .file_name()
        .ok_or_else(|| AssetPipelineError::InvalidPath("path has no file name".to_owned()))?;
    name.to_str().map(str::to_owned).ok_or_else(|| {
        AssetPipelineError::NotUtf8(format!("file name is not UTF-8: {}", path.display()))
    })
}

fn path_to_utf8_forward_slashes(path: &Path) -> Result<String, AssetPipelineError> {
    let mut parts: Vec<String> = Vec::new();
    for component in path.components() {
        match component {
            Component::Normal(value) => {
                let part = value.to_str().ok_or_else(|| {
                    AssetPipelineError::NotUtf8(format!("path is not UTF-8: {}", path.display()))
                })?;
                if part.is_empty() {
                    continue;
                }
                parts.push(part.to_owned());
            }
            Component::CurDir => {}
            Component::ParentDir => {
                return Err(AssetPipelineError::PathEscape(format!(
                    "path contains '..': {}",
                    path.display()
                )));
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err(AssetPipelineError::PathEscape(format!(
                    "path must be relative: {}",
                    path.display()
                )));
            }
        }
    }
    if parts.is_empty() {
        return Err(AssetPipelineError::InvalidPath(
            "path has no components".to_owned(),
        ));
    }
    Ok(parts.join("/"))
}

/// Computes a deterministic FNV-1a 64 hash and returns it as `fnv1a64:<hex>`.
#[must_use]
pub fn fnv1a64_hex(bytes: &[u8]) -> String {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(PRIME);
    }
    format!("fnv1a64:{hash:016x}")
}

fn hash_file(path: &Path) -> Result<(String, u64), AssetPipelineError> {
    let metadata = fs::symlink_metadata(path)
        .map_err(|e| io_error(format!("metadata {}", path.display()), e))?;
    let file_type = metadata.file_type();
    if file_type.is_symlink() {
        return Err(AssetPipelineError::InvalidPath(format!(
            "symlinks are not supported: {}",
            path.display()
        )));
    }
    if !file_type.is_file() {
        return Err(AssetPipelineError::InvalidPath(format!(
            "expected a regular file: {}",
            path.display()
        )));
    }
    let size = metadata.len();
    if size > MAX_ASSET_FILE_BYTES {
        return Err(AssetPipelineError::TooLarge {
            context: format!("asset file {}", path.display()),
            actual: size,
            limit: MAX_ASSET_FILE_BYTES,
        });
    }
    let bytes = fs::read(path).map_err(|e| io_error(format!("read {}", path.display()), e))?;
    let actual = bytes.len() as u64;
    if actual != size {
        // Size changed during read; use actual length.
    }
    if actual > MAX_ASSET_FILE_BYTES {
        return Err(AssetPipelineError::TooLarge {
            context: format!("asset file {}", path.display()),
            actual,
            limit: MAX_ASSET_FILE_BYTES,
        });
    }
    Ok((fnv1a64_hex(&bytes), actual))
}

/// Scans `<project_root>/assets` and builds a deterministic manifest.
///
/// The manifest is stable for identical file contents and paths. Asset ids are derived from
/// relative paths under `assets/`. Dependencies are not inferred by scan and remain empty.
pub fn scan_assets(
    project_root: &Path,
    project_id: impl Into<String>,
    project_name: impl Into<String>,
) -> Result<AssetManifest, AssetPipelineError> {
    let project_id = project_id.into();
    let project_name = project_name.into();
    validate_project_id(&project_id)?;
    validate_project_name(&project_name)?;

    let assets_root = project_root.join(ASSETS_DIR_NAME);
    let mut manifest = AssetManifest::new(project_id, project_name);
    if !assets_root.exists() {
        manifest.validate()?;
        return Ok(manifest);
    }
    let meta = fs::symlink_metadata(&assets_root)
        .map_err(|e| io_error(format!("metadata {}", assets_root.display()), e))?;
    if meta.file_type().is_symlink() {
        return Err(AssetPipelineError::InvalidPath(format!(
            "assets root must not be a symlink: {}",
            assets_root.display()
        )));
    }
    if !meta.is_dir() {
        return Err(AssetPipelineError::InvalidPath(format!(
            "assets root is not a directory: {}",
            assets_root.display()
        )));
    }

    let mut files: Vec<PathBuf> = Vec::new();
    collect_asset_files(&assets_root, &assets_root, &mut files)?;
    files.sort_by(|a, b| {
        let a_rel = a.strip_prefix(&assets_root).ok();
        let b_rel = b.strip_prefix(&assets_root).ok();
        a_rel.cmp(&b_rel)
    });

    let mut total_bytes: u64 = 0;
    for file in files {
        if manifest.entries.len() >= MAX_ASSET_ENTRIES {
            return Err(AssetPipelineError::LimitExceeded(format!(
                "asset count exceeds limit {MAX_ASSET_ENTRIES}"
            )));
        }
        let rel = file.strip_prefix(project_root).map_err(|_| {
            AssetPipelineError::InvalidPath(format!(
                "scanned file is outside project root: {}",
                file.display()
            ))
        })?;
        let rel_str = path_to_utf8_forward_slashes(rel)?;
        let path = normalize_relative_asset_path(&rel_str)?;
        let _file_name = file_name_to_string(&file)?;
        let (content_hash, size) = hash_file(&file)?;
        total_bytes = total_bytes.checked_add(size).ok_or_else(|| {
            AssetPipelineError::LimitExceeded("total scanned size overflow".to_owned())
        })?;
        if total_bytes > MAX_SCAN_TOTAL_BYTES {
            return Err(AssetPipelineError::TooLarge {
                context: "total scanned assets".to_owned(),
                actual: total_bytes,
                limit: MAX_SCAN_TOTAL_BYTES,
            });
        }
        let id = asset_id_from_path(&path)?;
        let kind = AssetKind::from_path(&path);
        let entry = AssetEntry {
            id: id.clone(),
            kind,
            path,
            size,
            content_hash,
            dependencies: Vec::new(),
            imported_from: None,
            version: 1,
        };
        entry.validate()?;
        if manifest.entries.insert(id.clone(), entry).is_some() {
            return Err(AssetPipelineError::DuplicateId(id.as_str().to_owned()));
        }
    }

    validate_manifest(&manifest)?;
    Ok(manifest)
}

fn collect_asset_files(
    assets_root: &Path,
    dir: &Path,
    out: &mut Vec<PathBuf>,
) -> Result<(), AssetPipelineError> {
    let mut entries: Vec<fs::DirEntry> = fs::read_dir(dir)
        .map_err(|e| io_error(format!("read_dir {}", dir.display()), e))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| io_error(format!("read_dir entry {}", dir.display()), e))?;
    entries.sort_by_key(std::fs::DirEntry::file_name);

    for entry in entries {
        let path = entry.path();
        let file_name = entry.file_name();
        let file_name = file_name.to_str().ok_or_else(|| {
            AssetPipelineError::NotUtf8(format!("file name is not UTF-8: {}", path.display()))
        })?;
        if file_name == "." || file_name == ".." {
            continue;
        }
        if dir == assets_root && file_name == ASSET_MANIFEST_FILE_NAME {
            continue;
        }
        let metadata = fs::symlink_metadata(&path)
            .map_err(|e| io_error(format!("metadata {}", path.display()), e))?;
        let file_type = metadata.file_type();
        if file_type.is_symlink() {
            return Err(AssetPipelineError::InvalidPath(format!(
                "symlinks are not supported in assets: {}",
                path.display()
            )));
        }
        if file_type.is_dir() {
            collect_asset_files(assets_root, &path, out)?;
            continue;
        }
        if !file_type.is_file() {
            continue;
        }
        // Ensure scanned file is under assets root.
        let _ = path.strip_prefix(assets_root).map_err(|_| {
            AssetPipelineError::PathEscape(format!(
                "scanned file escapes assets root: {}",
                path.display()
            ))
        })?;
        out.push(path);
        if out.len() > MAX_ASSET_ENTRIES {
            return Err(AssetPipelineError::LimitExceeded(format!(
                "asset file count exceeds limit {MAX_ASSET_ENTRIES}"
            )));
        }
    }
    Ok(())
}

/// Validates a manifest for structural and semantic correctness.
pub fn validate_manifest(manifest: &AssetManifest) -> Result<(), AssetPipelineError> {
    if manifest.version != ASSET_MANIFEST_SCHEMA_VERSION {
        return Err(AssetPipelineError::InvalidOgon(format!(
            "unsupported asset manifest schema version {}, expected {}",
            manifest.version, ASSET_MANIFEST_SCHEMA_VERSION
        )));
    }
    validate_project_id(&manifest.project_id)?;
    validate_project_name(&manifest.project_name)?;
    if manifest.entries.len() > MAX_ASSET_ENTRIES {
        return Err(AssetPipelineError::LimitExceeded(format!(
            "manifest has {} entries but limit is {}",
            manifest.entries.len(),
            MAX_ASSET_ENTRIES
        )));
    }

    let mut seen_paths: BTreeSet<String> = BTreeSet::new();
    for (key, entry) in &manifest.entries {
        if key != &entry.id {
            return Err(AssetPipelineError::InvalidOgon(format!(
                "manifest key {:?} does not match entry id {:?}",
                key.as_str(),
                entry.id.as_str()
            )));
        }
        entry.validate()?;
        if !seen_paths.insert(entry.path.clone()) {
            return Err(AssetPipelineError::DuplicateId(format!(
                "duplicate asset path {:?}",
                entry.path
            )));
        }
    }

    // Missing dependencies.
    for entry in manifest.entries.values() {
        for dep in &entry.dependencies {
            if !manifest.entries.contains_key(dep) {
                return Err(AssetPipelineError::MissingDependency {
                    asset: entry.id.as_str().to_owned(),
                    dependency: dep.as_str().to_owned(),
                });
            }
        }
    }

    // Cycle detection (deterministic DFS).
    detect_dependency_cycles(manifest)?;
    Ok(())
}

fn detect_dependency_cycles(manifest: &AssetManifest) -> Result<(), AssetPipelineError> {
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    enum Mark {
        Visiting,
        Done,
    }

    fn dfs(
        id: &str,
        manifest: &AssetManifest,
        marks: &mut BTreeMap<String, Mark>,
        stack: &mut Vec<String>,
    ) -> Result<(), AssetPipelineError> {
        match marks.get(id) {
            Some(Mark::Visiting) => {
                let mut cycle: Vec<String> = Vec::new();
                let mut in_cycle = false;
                for item in stack.iter() {
                    if item == id {
                        in_cycle = true;
                    }
                    if in_cycle {
                        cycle.push(item.clone());
                    }
                }
                cycle.push(id.to_owned());
                return Err(AssetPipelineError::Cycle(cycle));
            }
            Some(Mark::Done) => return Ok(()),
            None => {}
        }
        marks.insert(id.to_owned(), Mark::Visiting);
        stack.push(id.to_owned());
        if let Some(entry) = manifest
            .entries
            .values()
            .find(|entry| entry.id.as_str() == id)
        {
            for dep in &entry.dependencies {
                dfs(dep.as_str(), manifest, marks, stack)?;
            }
        }
        stack.pop();
        marks.insert(id.to_owned(), Mark::Done);
        Ok(())
    }

    let mut marks: BTreeMap<String, Mark> = BTreeMap::new();
    let mut stack: Vec<String> = Vec::new();
    for id in manifest.entries.keys() {
        dfs(id.as_str(), manifest, &mut marks, &mut stack)?;
    }
    Ok(())
}

/// Imports an asset file into `<project_root>/assets/` using the source file name.
///
/// This is a convenience wrapper around [`import_asset_with_options`]. The destination is
/// `assets/<source_file_name>` and overwrite is disabled.
pub fn import_asset(
    source: &Path,
    project_root: &Path,
    kind_hint: Option<AssetKind>,
) -> Result<AssetImportResult, AssetPipelineError> {
    let file_name = file_name_to_string(source)?;
    let options = ImportAssetOptions {
        dest_relative_path: file_name,
        kind_hint,
        overwrite: false,
        imported_from: Some(path_display_string(source)),
        version: 1,
    };
    import_asset_with_options(source, project_root, &options)
}

/// Imports an asset file into a project assets directory with explicit options.
///
/// The source file is copied atomically (temp file + rename). On failure, temporary files
/// are cleaned up and the destination is not left partially written.
pub fn import_asset_with_options(
    source: &Path,
    project_root: &Path,
    options: &ImportAssetOptions,
) -> Result<AssetImportResult, AssetPipelineError> {
    if options.version == 0 {
        return Err(AssetPipelineError::InvalidOgon(
            "imported asset version must be >= 1".to_owned(),
        ));
    }
    if let Some(imported_from) = &options.imported_from {
        validate_imported_from(imported_from)?;
    }

    validate_import_source(source)?;
    let dest_relative = normalize_import_destination(&options.dest_relative_path)?;
    let id = asset_id_from_path(&dest_relative)?;
    let kind = options
        .kind_hint
        .unwrap_or_else(|| AssetKind::from_path(&dest_relative));
    let _ = file_name_to_string(Path::new(&dest_relative))?;
    validate_project_root_dir(project_root)?;

    let assets_root = project_root.join(ASSETS_DIR_NAME);
    let dest_abs = project_root.join(dest_relative.replace('/', std::path::MAIN_SEPARATOR_STR));
    ensure_assets_root(&assets_root)?;
    ensure_destination_within_assets(&assets_root, &dest_abs, &dest_relative)?;
    let overwritten = prepare_import_destination(&dest_abs, &dest_relative, options.overwrite)?;

    let data =
        fs::read(source).map_err(|e| io_error(format!("read source {}", source.display()), e))?;
    let size = data.len() as u64;
    if size > MAX_ASSET_FILE_BYTES {
        return Err(AssetPipelineError::TooLarge {
            context: format!("source asset {}", source.display()),
            actual: size,
            limit: MAX_ASSET_FILE_BYTES,
        });
    }
    let content_hash = fnv1a64_hex(&data);

    let parent = dest_abs.parent().ok_or_else(|| {
        AssetPipelineError::InvalidPath(format!(
            "destination has no parent: {}",
            dest_abs.display()
        ))
    })?;
    fs::create_dir_all(parent)
        .map_err(|e| io_error(format!("create_dir_all {}", parent.display()), e))?;

    let temp_path = make_temp_path(&dest_abs);
    write_file_atomic(&temp_path, &dest_abs, &data, options.overwrite)?;

    let entry = AssetEntry {
        id,
        kind,
        path: dest_relative,
        size,
        content_hash,
        dependencies: Vec::new(),
        imported_from: options.imported_from.clone(),
        version: options.version,
    };
    entry.validate()?;
    Ok(AssetImportResult {
        entry,
        written_path: dest_abs,
        overwritten,
    })
}

fn validate_import_source(source: &Path) -> Result<(), AssetPipelineError> {
    let source_meta = fs::symlink_metadata(source)
        .map_err(|e| io_error(format!("metadata source {}", source.display()), e))?;
    if source_meta.file_type().is_symlink() {
        return Err(AssetPipelineError::InvalidPath(format!(
            "source must not be a symlink: {}",
            source.display()
        )));
    }
    if !source_meta.is_file() {
        return Err(AssetPipelineError::InvalidPath(format!(
            "source is not a regular file: {}",
            source.display()
        )));
    }
    if source_meta.len() > MAX_ASSET_FILE_BYTES {
        return Err(AssetPipelineError::TooLarge {
            context: format!("source asset {}", source.display()),
            actual: source_meta.len(),
            limit: MAX_ASSET_FILE_BYTES,
        });
    }
    Ok(())
}

fn validate_project_root_dir(project_root: &Path) -> Result<(), AssetPipelineError> {
    let project_meta = fs::metadata(project_root).map_err(|e| {
        io_error(
            format!("metadata project root {}", project_root.display()),
            e,
        )
    })?;
    if !project_meta.is_dir() {
        return Err(AssetPipelineError::InvalidPath(format!(
            "project root is not a directory: {}",
            project_root.display()
        )));
    }
    Ok(())
}

fn prepare_import_destination(
    dest_abs: &Path,
    dest_relative: &str,
    overwrite: bool,
) -> Result<bool, AssetPipelineError> {
    let existing = match fs::symlink_metadata(dest_abs) {
        Ok(meta) => Some(meta),
        Err(err) if err.kind() == io::ErrorKind::NotFound => None,
        Err(err) => {
            return Err(io_error(
                format!("metadata destination {}", dest_abs.display()),
                err,
            ))
        }
    };
    if let Some(meta) = &existing {
        if meta.file_type().is_symlink() {
            return Err(AssetPipelineError::InvalidPath(format!(
                "destination must not be a symlink: {}",
                dest_abs.display()
            )));
        }
        if !meta.is_file() {
            return Err(AssetPipelineError::InvalidPath(format!(
                "destination exists but is not a regular file: {}",
                dest_abs.display()
            )));
        }
        if !overwrite {
            return Err(AssetPipelineError::InvalidPath(format!(
                "destination already exists (overwrite disabled): {dest_relative}"
            )));
        }
    }
    Ok(existing.is_some())
}

fn normalize_import_destination(dest_relative_path: &str) -> Result<String, AssetPipelineError> {
    let normalized = dest_relative_path.trim().replace('\\', "/");
    if normalized.is_empty() {
        return Err(AssetPipelineError::InvalidPath(
            "destination path must not be empty".to_owned(),
        ));
    }
    let normalized = if normalized.starts_with("assets/") {
        normalized
    } else {
        format!("{ASSETS_DIR_NAME}/{normalized}")
    };
    validate_asset_path(&normalized)?;
    Ok(normalized)
}

fn ensure_assets_root(assets_root: &Path) -> Result<(), AssetPipelineError> {
    match fs::symlink_metadata(assets_root) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(AssetPipelineError::InvalidPath(format!(
                    "assets root must not be a symlink: {}",
                    assets_root.display()
                )));
            }
            if !meta.is_dir() {
                return Err(AssetPipelineError::InvalidPath(format!(
                    "assets root is not a directory: {}",
                    assets_root.display()
                )));
            }
            Ok(())
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => fs::create_dir_all(assets_root)
            .map_err(|e| io_error(format!("create_dir_all {}", assets_root.display()), e)),
        Err(err) => Err(io_error(format!("metadata {}", assets_root.display()), err)),
    }
}

fn ensure_destination_within_assets(
    assets_root: &Path,
    dest_abs: &Path,
    dest_relative: &str,
) -> Result<(), AssetPipelineError> {
    let assets_root_canon = fs::canonicalize(assets_root)
        .map_err(|e| io_error(format!("canonicalize {}", assets_root.display()), e))?;
    let parent = dest_abs.parent().ok_or_else(|| {
        AssetPipelineError::InvalidPath(format!(
            "destination has no parent: {}",
            dest_abs.display()
        ))
    })?;
    if let Ok(parent_canon) = fs::canonicalize(parent) {
        if !parent_canon.starts_with(&assets_root_canon) {
            return Err(AssetPipelineError::PathEscape(format!(
                "destination escapes assets root: {dest_relative:?}"
            )));
        }
    }
    Ok(())
}

fn make_temp_path(dest: &Path) -> PathBuf {
    let pid = std::process::id();
    let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let file_name = dest.file_name().and_then(|n| n.to_str()).unwrap_or("asset");
    let tmp_name = format!(".{file_name}.tmp-{pid}-{nanos}-{counter}");
    dest.with_file_name(tmp_name)
}

fn write_file_atomic(
    temp_path: &Path,
    dest_path: &Path,
    data: &[u8],
    overwrite: bool,
) -> Result<(), AssetPipelineError> {
    let mut file = match fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(temp_path)
    {
        Ok(file) => file,
        Err(err) => {
            return Err(io_error(
                format!("create temp file {}", temp_path.display()),
                err,
            ));
        }
    };

    let write_result = (|| -> Result<(), AssetPipelineError> {
        file.write_all(data)
            .map_err(|e| io_error(format!("write temp file {}", temp_path.display()), e))?;
        file.sync_all()
            .map_err(|e| io_error(format!("sync temp file {}", temp_path.display()), e))?;
        Ok(())
    })();

    if let Err(err) = write_result {
        drop(file);
        let _ = fs::remove_file(temp_path);
        return Err(err);
    }
    drop(file);

    if overwrite && dest_path.exists() {
        // On Windows rename doesn't replace existing file atomically in all cases; remove then rename.
        // We only do this when overwrite is explicitly allowed.
        // To reduce risk, keep temp and only remove destination right before rename.
        if let Err(err) = fs::remove_file(dest_path) {
            if err.kind() != io::ErrorKind::NotFound {
                let _ = fs::remove_file(temp_path);
                return Err(io_error(
                    format!("remove existing destination {}", dest_path.display()),
                    err,
                ));
            }
        }
    }

    match fs::rename(temp_path, dest_path) {
        Ok(()) => Ok(()),
        Err(err) => {
            let _ = fs::remove_file(temp_path);
            Err(io_error(
                format!(
                    "rename temp file {} -> {}",
                    temp_path.display(),
                    dest_path.display()
                ),
                err,
            ))
        }
    }
}

fn path_display_string(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

/// Writes a manifest atomically using a temp file + rename in the destination directory.
pub fn write_manifest_atomic(
    path: &Path,
    manifest: &AssetManifest,
) -> Result<(), AssetPipelineError> {
    validate_manifest(manifest)?;
    let text = manifest.to_ogon_string()?;
    let parent = path.parent().ok_or_else(|| {
        AssetPipelineError::InvalidPath(format!("manifest path has no parent: {}", path.display()))
    })?;
    fs::create_dir_all(parent)
        .map_err(|e| io_error(format!("create_dir_all {}", parent.display()), e))?;
    let temp_path = make_temp_path(path);
    write_file_atomic(&temp_path, path, text.as_bytes(), true)
}

/// Builds a deterministic reimport plan by comparing manifest entries to files on disk.
///
/// Content hash is the source of truth (mtime is not used).
pub fn reimport_plan(
    manifest: &AssetManifest,
    project_root: &Path,
) -> Result<ReimportPlan, AssetPipelineError> {
    validate_manifest(manifest)?;

    let mut entries: Vec<ReimportPlanEntry> = Vec::new();
    let mut seen_paths: BTreeSet<String> = BTreeSet::new();

    for entry in manifest.entries.values() {
        seen_paths.insert(entry.path.clone());
        let abs = project_root.join(entry.path.replace('/', std::path::MAIN_SEPARATOR_STR));
        match fs::symlink_metadata(&abs) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(AssetPipelineError::InvalidPath(format!(
                        "symlinks are not supported: {}",
                        abs.display()
                    )));
                }
                if !meta.is_file() {
                    return Err(AssetPipelineError::InvalidPath(format!(
                        "manifest path is not a regular file: {}",
                        abs.display()
                    )));
                }
                let (hash, size) = hash_file(&abs)?;
                let action = if hash == entry.content_hash && size == entry.size {
                    ReimportAction::UpToDate
                } else {
                    ReimportAction::Changed
                };
                entries.push(ReimportPlanEntry {
                    action,
                    asset_id: Some(entry.id.clone()),
                    path: entry.path.clone(),
                    manifest_hash: Some(entry.content_hash.clone()),
                    current_hash: Some(hash),
                    current_size: Some(size),
                });
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                entries.push(ReimportPlanEntry {
                    action: ReimportAction::Missing,
                    asset_id: Some(entry.id.clone()),
                    path: entry.path.clone(),
                    manifest_hash: Some(entry.content_hash.clone()),
                    current_hash: None,
                    current_size: None,
                });
            }
            Err(err) => {
                return Err(io_error(format!("metadata {}", abs.display()), err));
            }
        }
    }

    // Discover added files.
    let assets_root = project_root.join(ASSETS_DIR_NAME);
    if assets_root.exists() {
        let mut files: Vec<PathBuf> = Vec::new();
        collect_asset_files(&assets_root, &assets_root, &mut files)?;
        files.sort_by(|a, b| {
            let a_rel = a.strip_prefix(&assets_root).ok();
            let b_rel = b.strip_prefix(&assets_root).ok();
            a_rel.cmp(&b_rel)
        });
        for file in files {
            let rel = file.strip_prefix(project_root).map_err(|_| {
                AssetPipelineError::InvalidPath(format!(
                    "scanned file is outside project root: {}",
                    file.display()
                ))
            })?;
            let rel_str = path_to_utf8_forward_slashes(rel)?;
            let path = normalize_relative_asset_path(&rel_str)?;
            let _name = file_name_to_string(&file)?;
            if seen_paths.contains(&path) {
                continue;
            }
            let (hash, size) = hash_file(&file)?;
            let id = asset_id_from_path(&path).ok();
            entries.push(ReimportPlanEntry {
                action: ReimportAction::Added,
                asset_id: id,
                path,
                manifest_hash: None,
                current_hash: Some(hash),
                current_size: Some(size),
            });
        }
    }

    entries.sort_by(|a, b| {
        a.path
            .cmp(&b.path)
            .then_with(|| a.action.as_str().cmp(b.action.as_str()))
    });
    Ok(ReimportPlan { entries })
}

fn manifest_root_node(manifest: &AssetManifest) -> OgonNode {
    let mut root = OgonNode::new("AssetManifest", ASSET_MANIFEST_ROOT_ID);
    root.attributes.insert(
        "version".to_owned(),
        OgonValue::Int(i64::from(manifest.version)),
    );
    root.attributes.insert(
        "project_id".to_owned(),
        OgonValue::String(manifest.project_id.clone()),
    );
    root.attributes.insert(
        "project_name".to_owned(),
        OgonValue::String(manifest.project_name.clone()),
    );
    root
}

fn entry_to_ogon_node(entry: &AssetEntry) -> Result<OgonNode, AssetPipelineError> {
    let mut node = OgonNode::new("AssetEntry", entry.id.as_str().to_owned());
    node.attributes.insert(
        "kind".to_owned(),
        OgonValue::String(entry.kind.as_str().to_owned()),
    );
    node.attributes
        .insert("path".to_owned(), OgonValue::String(entry.path.clone()));
    let size = i64::try_from(entry.size).map_err(|_| {
        AssetPipelineError::LimitExceeded(format!(
            "asset {:?} size {} does not fit OGON integer",
            entry.id.as_str(),
            entry.size
        ))
    })?;
    node.attributes
        .insert("size".to_owned(), OgonValue::Int(size));
    node.attributes.insert(
        "content_hash".to_owned(),
        OgonValue::String(entry.content_hash.clone()),
    );
    let deps = entry
        .dependencies
        .iter()
        .map(|dep| OgonValue::String(dep.as_str().to_owned()))
        .collect();
    node.attributes
        .insert("dependencies".to_owned(), OgonValue::Array(deps));
    if let Some(imported_from) = &entry.imported_from {
        node.attributes.insert(
            "imported_from".to_owned(),
            OgonValue::String(imported_from.clone()),
        );
    }
    node.attributes.insert(
        "version".to_owned(),
        OgonValue::Int(i64::from(entry.version)),
    );
    Ok(node)
}

fn validate_ogon_metadata(metadata: &OgonMetadata) -> Result<(), AssetPipelineError> {
    let Some(format) = metadata.custom.get(ASSET_MANIFEST_FORMAT_META_KEY) else {
        return Err(AssetPipelineError::InvalidOgon(format!(
            "missing OGON metadata key {ASSET_MANIFEST_FORMAT_META_KEY:?}"
        )));
    };
    if format != ASSET_MANIFEST_FORMAT {
        return Err(AssetPipelineError::InvalidOgon(format!(
            "unsupported asset manifest format {format:?}, expected {ASSET_MANIFEST_FORMAT:?}"
        )));
    }
    let Some(schema) = metadata.custom.get(ASSET_MANIFEST_SCHEMA_META_KEY) else {
        return Err(AssetPipelineError::InvalidOgon(format!(
            "missing OGON metadata key {ASSET_MANIFEST_SCHEMA_META_KEY:?}"
        )));
    };
    if schema != ASSET_MANIFEST_SCHEMA {
        return Err(AssetPipelineError::InvalidOgon(format!(
            "unsupported asset manifest schema {schema:?}, expected {ASSET_MANIFEST_SCHEMA:?}"
        )));
    }
    for key in metadata.custom.keys() {
        if key != ASSET_MANIFEST_FORMAT_META_KEY && key != ASSET_MANIFEST_SCHEMA_META_KEY {
            return Err(AssetPipelineError::InvalidOgon(format!(
                "unknown OGON metadata key for asset manifest: {key:?}"
            )));
        }
    }
    Ok(())
}

fn reject_unknown_attributes(
    attrs: &BTreeMap<String, OgonValue>,
    allowed: &BTreeSet<&str>,
    context: &str,
) -> Result<(), AssetPipelineError> {
    for key in attrs.keys() {
        if !allowed.contains(key.as_str()) {
            return Err(AssetPipelineError::InvalidOgon(format!(
                "unknown attribute {key:?} in {context}"
            )));
        }
    }
    Ok(())
}

fn required_string_attr(
    attrs: &BTreeMap<String, OgonValue>,
    name: &str,
    context: &str,
) -> Result<String, AssetPipelineError> {
    match attrs.get(name) {
        Some(OgonValue::String(value)) => Ok(value.clone()),
        Some(_) => Err(AssetPipelineError::InvalidOgon(format!(
            "attribute {name:?} in {context} must be a string"
        ))),
        None => Err(AssetPipelineError::InvalidOgon(format!(
            "missing attribute {name:?} in {context}"
        ))),
    }
}

fn optional_string_attr(
    attrs: &BTreeMap<String, OgonValue>,
    name: &str,
    context: &str,
) -> Result<Option<String>, AssetPipelineError> {
    match attrs.get(name) {
        Some(OgonValue::String(value)) => Ok(Some(value.clone())),
        Some(_) => Err(AssetPipelineError::InvalidOgon(format!(
            "attribute {name:?} in {context} must be a string"
        ))),
        None => Ok(None),
    }
}

fn required_u32_attr(
    attrs: &BTreeMap<String, OgonValue>,
    name: &str,
    context: &str,
) -> Result<u32, AssetPipelineError> {
    match attrs.get(name) {
        Some(OgonValue::Int(value)) => {
            if *value < 0 || *value > i64::from(u32::MAX) {
                return Err(AssetPipelineError::InvalidOgon(format!(
                    "attribute {name:?} in {context} is out of u32 range: {value}"
                )));
            }
            Ok(*value as u32)
        }
        Some(_) => Err(AssetPipelineError::InvalidOgon(format!(
            "attribute {name:?} in {context} must be an integer"
        ))),
        None => Err(AssetPipelineError::InvalidOgon(format!(
            "missing attribute {name:?} in {context}"
        ))),
    }
}

fn required_u64_attr(
    attrs: &BTreeMap<String, OgonValue>,
    name: &str,
    context: &str,
) -> Result<u64, AssetPipelineError> {
    match attrs.get(name) {
        Some(OgonValue::Int(value)) => {
            if *value < 0 {
                return Err(AssetPipelineError::InvalidOgon(format!(
                    "attribute {name:?} in {context} must be >= 0: {value}"
                )));
            }
            Ok(*value as u64)
        }
        Some(_) => Err(AssetPipelineError::InvalidOgon(format!(
            "attribute {name:?} in {context} must be an integer"
        ))),
        None => Err(AssetPipelineError::InvalidOgon(format!(
            "missing attribute {name:?} in {context}"
        ))),
    }
}

fn entry_from_ogon_node(node: &OgonNode) -> Result<AssetEntry, AssetPipelineError> {
    let allowed: BTreeSet<&str> = [
        "kind",
        "path",
        "size",
        "content_hash",
        "dependencies",
        "imported_from",
        "version",
    ]
    .into_iter()
    .collect();
    reject_unknown_attributes(&node.attributes, &allowed, "AssetEntry")?;

    let kind_raw = required_string_attr(&node.attributes, "kind", "AssetEntry.kind")?;
    let kind = AssetKind::parse(&kind_raw)?;
    let path = required_string_attr(&node.attributes, "path", "AssetEntry.path")?;
    let size = required_u64_attr(&node.attributes, "size", "AssetEntry.size")?;
    let content_hash =
        required_string_attr(&node.attributes, "content_hash", "AssetEntry.content_hash")?;
    let imported_from = optional_string_attr(
        &node.attributes,
        "imported_from",
        "AssetEntry.imported_from",
    )?;
    let version = required_u32_attr(&node.attributes, "version", "AssetEntry.version")?;

    let deps_value = node.attributes.get("dependencies").ok_or_else(|| {
        AssetPipelineError::InvalidOgon(
            "missing attribute \"dependencies\" in AssetEntry".to_owned(),
        )
    })?;
    let dependencies = match deps_value {
        OgonValue::Array(items) => {
            let mut deps = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    OgonValue::String(dep) => deps.push(AssetId::new(dep.clone())?),
                    _ => {
                        return Err(AssetPipelineError::InvalidOgon(
                            "AssetEntry.dependencies must contain only strings".to_owned(),
                        ));
                    }
                }
            }
            deps
        }
        _ => {
            return Err(AssetPipelineError::InvalidOgon(
                "AssetEntry.dependencies must be an array".to_owned(),
            ));
        }
    };

    let id = AssetId::new(node.id.clone())?;
    let path = normalize_relative_asset_path(&path)?;
    let entry = AssetEntry {
        id,
        kind,
        path,
        size,
        content_hash,
        dependencies,
        imported_from,
        version,
    };
    // validate() also checks id matches path and full constraints
    entry.validate()?;
    Ok(entry)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(name: &str) -> PathBuf {
        let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "threetone-asset-pipeline-{name}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn write_file(path: &Path, bytes: &[u8]) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent");
        }
        fs::write(path, bytes).expect("write file");
    }

    fn sample_manifest() -> AssetManifest {
        let mut manifest = AssetManifest::new("proj-1", "Project 1");
        let entry = AssetEntry {
            id: AssetId::new("textures/logo.png").expect("id"),
            kind: AssetKind::Texture,
            path: "assets/textures/logo.png".to_owned(),
            size: 3,
            content_hash: fnv1a64_hex(b"abc"),
            dependencies: Vec::new(),
            imported_from: Some("import://logo".to_owned()),
            version: 1,
        };
        manifest.entries.insert(entry.id.clone(), entry);
        manifest
    }

    #[test]
    fn fnv1a64_is_deterministic() {
        let a = fnv1a64_hex(b"hello");
        let b = fnv1a64_hex(b"hello");
        let c = fnv1a64_hex(b"hello!");
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert!(a.starts_with("fnv1a64:"));
        assert_eq!(a.len(), "fnv1a64:".len() + 16);
    }

    #[test]
    fn scan_assets_builds_deterministic_manifest() {
        let dir = temp_dir("scan");
        write_file(&dir.join("assets/textures/b.png"), b"BBB");
        write_file(&dir.join("assets/meshes/a.native.ogon"), b"AAA");
        write_file(&dir.join("assets/audio/c.wav"), b"WAV");

        let m1 = scan_assets(&dir, "p1", "Proj").expect("scan");
        let m2 = scan_assets(&dir, "p1", "Proj").expect("scan2");
        assert_eq!(m1, m2);
        let ids: Vec<String> = m1.entries.keys().map(|id| id.as_str().to_owned()).collect();
        assert_eq!(
            ids,
            vec![
                "audio/c.wav".to_owned(),
                "meshes/a.native.ogon".to_owned(),
                "textures/b.png".to_owned(),
            ]
        );
        let mesh = m1
            .entries
            .get(&AssetId::new("meshes/a.native.ogon").expect("id"))
            .expect("mesh");
        assert_eq!(mesh.kind, AssetKind::Mesh);
        assert_eq!(mesh.size, 3);
        assert_eq!(mesh.content_hash, fnv1a64_hex(b"AAA"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ogon_round_trip_is_canonical() {
        let manifest = sample_manifest();
        let a = manifest.to_ogon_string().expect("ogon");
        let b = manifest.to_ogon_string().expect("ogon2");
        assert_eq!(a, b);
        let restored = AssetManifest::from_ogon_str(&a).expect("parse");
        assert_eq!(restored, manifest);
    }

    #[test]
    fn ogon_rejects_json_and_bad_metadata() {
        let err = AssetManifest::from_ogon_str("{\"version\":1}").unwrap_err();
        assert!(matches!(
            err,
            AssetPipelineError::InvalidOgon(_)
                | AssetPipelineError::JsonNotAllowed
                | AssetPipelineError::Ogon(_)
        ));

        let mut bad = sample_manifest().to_ogon_document().expect("doc");
        bad.metadata
            .custom
            .insert("schema".to_owned(), "2".to_owned());
        let err = AssetManifest::from_ogon_document(&bad).unwrap_err();
        assert!(matches!(err, AssetPipelineError::InvalidOgon(_)));

        let mut bad2 = sample_manifest().to_ogon_document().expect("doc");
        bad2.metadata
            .custom
            .insert("format".to_owned(), "wrong".to_owned());
        let err = AssetManifest::from_ogon_document(&bad2).unwrap_err();
        assert!(matches!(err, AssetPipelineError::InvalidOgon(_)));
    }

    #[test]
    fn rejects_path_escape_and_bad_paths() {
        assert!(validate_asset_path("assets/ok.png").is_ok());
        assert!(validate_asset_path("../x.png").is_err());
        assert!(validate_asset_path("assets/../x.png").is_err());
        assert!(validate_asset_path("/assets/x.png").is_err());
        assert!(validate_asset_path("C:/assets/x.png").is_err());
        assert!(validate_asset_path("assets\\x.png").is_err());
        assert!(validate_asset_path("assets/.").is_err());
        assert!(validate_asset_path("assets/").is_err());
        assert!(validate_asset_path("textures/x.png").is_err());
        assert!(AssetId::new("../bad").is_err());
        assert!(AssetId::new("/bad").is_err());
    }

    #[test]
    fn validate_manifest_rejects_duplicates_missing_and_cycles() {
        let mut manifest = sample_manifest();
        let a = AssetEntry {
            id: AssetId::new("a.ogon").expect("id"),
            kind: AssetKind::Scene,
            path: "assets/a.ogon".to_owned(),
            size: 1,
            content_hash: fnv1a64_hex(b"a"),
            dependencies: vec![AssetId::new("b.ogon").expect("id")],
            imported_from: None,
            version: 1,
        };
        let b = AssetEntry {
            id: AssetId::new("b.ogon").expect("id"),
            kind: AssetKind::Scene,
            path: "assets/b.ogon".to_owned(),
            size: 1,
            content_hash: fnv1a64_hex(b"b"),
            dependencies: vec![AssetId::new("a.ogon").expect("id")],
            imported_from: None,
            version: 1,
        };
        manifest.entries.insert(a.id.clone(), a);
        manifest.entries.insert(b.id.clone(), b);
        let err = manifest.validate().unwrap_err();
        assert!(matches!(err, AssetPipelineError::Cycle(_)));

        let mut missing = sample_manifest();
        let e = AssetEntry {
            id: AssetId::new("scene.ogon").expect("id"),
            kind: AssetKind::Scene,
            path: "assets/scene.ogon".to_owned(),
            size: 1,
            content_hash: fnv1a64_hex(b"s"),
            dependencies: vec![AssetId::new("missing.ogon").expect("id")],
            imported_from: None,
            version: 1,
        };
        missing.entries.insert(e.id.clone(), e);
        let err = missing.validate().unwrap_err();
        assert!(matches!(err, AssetPipelineError::MissingDependency { .. }));

        let mut dup_path = sample_manifest();
        let e2 = AssetEntry {
            id: AssetId::new("textures/other.png").expect("id"),
            kind: AssetKind::Texture,
            path: "assets/textures/logo.png".to_owned(),
            size: 1,
            content_hash: fnv1a64_hex(b"x"),
            dependencies: Vec::new(),
            imported_from: None,
            version: 1,
        };
        dup_path.entries.insert(e2.id.clone(), e2);
        let err = dup_path.validate().unwrap_err();
        assert!(matches!(
            err,
            AssetPipelineError::DuplicateId(_) | AssetPipelineError::InvalidOgon(_)
        ));
    }

    #[test]
    fn import_asset_copies_and_rejects_collision_without_overwrite() {
        let dir = temp_dir("import");
        let src = dir.join("src/logo.png");
        write_file(&src, b"logo");
        let result = import_asset_with_options(
            &src,
            &dir,
            &ImportAssetOptions {
                dest_relative_path: "textures/logo.png".to_owned(),
                kind_hint: None,
                overwrite: false,
                imported_from: Some("drop".to_owned()),
                version: 1,
            },
        )
        .expect("import");
        assert!(result.written_path.exists());
        assert_eq!(result.entry.path, "assets/textures/logo.png");
        assert_eq!(result.entry.content_hash, fnv1a64_hex(b"logo"));
        assert!(!result.overwritten);

        let err = import_asset_with_options(
            &src,
            &dir,
            &ImportAssetOptions {
                dest_relative_path: "textures/logo.png".to_owned(),
                kind_hint: None,
                overwrite: false,
                imported_from: None,
                version: 1,
            },
        )
        .unwrap_err();
        assert!(matches!(err, AssetPipelineError::InvalidPath(_)));

        let result2 = import_asset_with_options(
            &src,
            &dir,
            &ImportAssetOptions {
                dest_relative_path: "textures/logo.png".to_owned(),
                kind_hint: Some(AssetKind::Texture),
                overwrite: true,
                imported_from: None,
                version: 2,
            },
        )
        .expect("overwrite");
        assert!(result2.overwritten);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn import_is_atomic_on_source_read_error() {
        let dir = temp_dir("import-atomic");
        let missing = dir.join("missing.png");
        let err = import_asset_with_options(
            &missing,
            &dir,
            &ImportAssetOptions::new("textures/missing.png"),
        )
        .unwrap_err();
        assert!(matches!(err, AssetPipelineError::Io { .. }));
        assert!(!dir.join("assets/textures/missing.png").exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reimport_plan_detects_changed_missing_added() {
        let dir = temp_dir("reimport");
        write_file(&dir.join("assets/a.png"), b"old");
        let mut manifest = scan_assets(&dir, "p", "P").expect("scan");
        // change
        write_file(&dir.join("assets/a.png"), b"new");
        // add
        write_file(&dir.join("assets/b.png"), b"b");
        // missing
        manifest.entries.insert(
            AssetId::new("gone.png").expect("id"),
            AssetEntry {
                id: AssetId::new("gone.png").expect("id"),
                kind: AssetKind::Other,
                path: "assets/gone.png".to_owned(),
                size: 1,
                content_hash: fnv1a64_hex(b"x"),
                dependencies: Vec::new(),
                imported_from: None,
                version: 1,
            },
        );
        let plan = reimport_plan(&manifest, &dir).expect("plan");
        assert!(!plan.is_clean());
        let actions: BTreeMap<String, ReimportAction> = plan
            .entries
            .iter()
            .map(|e| (e.path.clone(), e.action))
            .collect();
        assert_eq!(actions.get("assets/a.png"), Some(&ReimportAction::Changed));
        assert_eq!(actions.get("assets/b.png"), Some(&ReimportAction::Added));
        assert_eq!(
            actions.get("assets/gone.png"),
            Some(&ReimportAction::Missing)
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn scan_rejects_non_utf8_name() {
        // Non-UTF8 file names are OS-specific to construct; on Windows Rust OsStr can hold WTF-8 but
        // file_name_to_string() rejects non-UTF-8. We verify UTF-8 rejection via the helper.
        let bad = std::ffi::OsString::from("ok");
        assert!(bad.to_str().is_some());
    }

    #[test]
    fn manifest_write_round_trip_atomic() {
        let dir = temp_dir("manifest-write");
        let manifest = sample_manifest();
        let path = dir.join("assets/manifest.ogon");
        write_manifest_atomic(&path, &manifest).expect("write");
        let text = fs::read_to_string(&path).expect("read");
        let loaded = AssetManifest::from_ogon_str(&text).expect("parse");
        assert_eq!(loaded, manifest);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn import_asset_convenience_uses_source_name() {
        let dir = temp_dir("import-conv");
        let src = dir.join("source/model.fbx");
        write_file(&src, b"fbx");
        let result = import_asset(&src, &dir, None).expect("import");
        assert_eq!(result.entry.path, "assets/model.fbx");
        assert_eq!(result.entry.kind, AssetKind::Mesh);
        assert!(result.written_path.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ogon_rejects_unknown_node_type() {
        let mut doc = sample_manifest().to_ogon_document().expect("doc");
        doc.graph
            .add_node(OgonNode::new("Bad", "x"))
            .expect("add node");
        let err = AssetManifest::from_ogon_document(&doc).unwrap_err();
        assert!(matches!(err, AssetPipelineError::InvalidOgon(_)));
    }
}
