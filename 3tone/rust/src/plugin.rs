use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::json::{self, JsonError, Value as JsonValue};
use crate::ogon::{
    OgonDocument, OgonError, OgonLimits, OgonMetadata, OgonNode, OgonParseOptions, OgonValue,
    OGON_VERSION,
};

/// Supported plugin manifest JSON schema version.
pub const PLUGIN_SCHEMA: u64 = 1;
/// Maximum plugin, dependency, and extension-point name length in bytes.
pub const MAX_NAME_LEN: usize = 64;
/// Maximum version string length in bytes.
pub const MAX_VERSION_LEN: usize = 32;
/// Maximum manifest description length in bytes.
pub const MAX_DESCRIPTION_LEN: usize = 256;
/// Maximum number of registered plugins.
pub const MAX_PLUGINS: usize = 128;
/// Maximum number of dependencies per manifest.
pub const MAX_DEPENDENCIES: usize = 32;
/// Maximum number of extension points per manifest or registry.
pub const MAX_EXTENSION_POINTS: usize = 32;
/// Maximum number of capabilities per manifest.
pub const MAX_CAPABILITIES: usize = 32;
/// Maximum number of handlers registered on one extension point.
pub const MAX_HANDLERS_PER_POINT: usize = 128;
/// Canonical OGON format identifier for a plugin manifest document.
pub const MANIFEST_OGON_FORMAT: &str = "3tone.plugin.manifest";
/// Canonical OGON schema identifier for a plugin manifest document.
pub const MANIFEST_OGON_SCHEMA: &str = "1";
/// Maximum accepted plugin manifest OGON source size in bytes.
pub const MAX_MANIFEST_OGON_BYTES: usize = 64 * 1024;
/// Canonical OGON node type for a serialized plugin manifest.
pub(crate) const MANIFEST_OGON_NODE_TYPE: &str = "PluginManifest";
/// Canonical OGON node id prefix for a serialized plugin manifest.
pub(crate) const MANIFEST_OGON_NODE_PREFIX: &str = "manifest:";

#[derive(Clone, Debug, Eq, PartialEq)]
/// Typed plugin manifest and registry errors.
pub enum PluginError {
    /// Plugin name is empty, too long, or invalid.
    InvalidName(String),
    /// Version string is malformed or out of range.
    InvalidVersion(String),
    /// Manifest content is invalid or inconsistent.
    InvalidManifest(String),
    /// Plugin with the same name is already registered.
    DuplicatePlugin(String),
    /// Referenced plugin is not registered.
    UnknownPlugin(String),
    /// Referenced extension point is not registered.
    UnknownExtensionPoint(String),
    /// Extension point is declared more than once.
    DuplicateExtensionPoint(String),
    /// Plugin depends on a plugin that is not registered.
    MissingDependency {
        /// Plugin declaring the dependency.
        plugin: String,
        /// Missing dependency name.
        dependency: String,
    },
    /// Dependency version does not satisfy the requirement.
    VersionMismatch {
        /// Plugin declaring the dependency.
        plugin: String,
        /// Dependency plugin name.
        dependency: String,
        /// Required dependency version.
        required: Version,
        /// Version found in the registry.
        found: Version,
    },
    /// Dependency graph contains a cycle.
    Cycle(Vec<String>),
    /// A manifest or registry limit was exceeded.
    LimitExceeded {
        /// Name of the limited resource.
        what: &'static str,
        /// Configured maximum count.
        limit: usize,
    },
    /// JSON parse or write error.
    Json(JsonError),
    /// OGON parse or write error.
    Ogon(OgonError),
    /// JSON input was supplied where strict OGON was required.
    JsonNotAllowed,
    /// OGON document structure or metadata is invalid for a plugin manifest.
    InvalidOgon(String),
}

impl fmt::Display for PluginError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidName(name) => write!(f, "invalid plugin name '{name}'"),
            Self::InvalidVersion(value) => write!(f, "invalid plugin version '{value}'"),
            Self::InvalidManifest(msg) => write!(f, "invalid plugin manifest: {msg}"),
            Self::DuplicatePlugin(name) => write!(f, "duplicate plugin '{name}'"),
            Self::UnknownPlugin(name) => write!(f, "unknown plugin '{name}'"),
            Self::UnknownExtensionPoint(name) => write!(f, "unknown extension point '{name}'"),
            Self::DuplicateExtensionPoint(name) => write!(f, "duplicate extension point '{name}'"),
            Self::MissingDependency { plugin, dependency } => {
                write!(
                    f,
                    "plugin '{plugin}' requires missing dependency '{dependency}'"
                )
            }
            Self::VersionMismatch {
                plugin,
                dependency,
                required,
                found,
            } => write!(
                f,
                "plugin '{plugin}' requires '{dependency}' {required}, found {found}"
            ),
            Self::Cycle(path) => write!(f, "plugin dependency cycle: {}", path.join(" -> ")),
            Self::LimitExceeded { what, limit } => write!(f, "{what} exceeds limit {limit}"),
            Self::Json(err) => write!(f, "plugin json error: {err}"),
            Self::Ogon(err) => write!(f, "plugin ogon error: {err}"),
            Self::JsonNotAllowed => f.write_str("plugin manifest OGON accepts OGON text, not JSON"),
            Self::InvalidOgon(msg) => write!(f, "invalid plugin OGON: {msg}"),
        }
    }
}

impl std::error::Error for PluginError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Json(err) => Some(err),
            Self::Ogon(err) => Some(err),
            _ => None,
        }
    }
}

impl From<JsonError> for PluginError {
    fn from(value: JsonError) -> Self {
        Self::Json(value)
    }
}

impl From<OgonError> for PluginError {
    fn from(value: OgonError) -> Self {
        Self::Ogon(value)
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Hash)]
/// Semantic version triple `major.minor.patch`.
pub struct Version {
    /// Major version component.
    pub major: u16,
    /// Minor version component.
    pub minor: u16,
    /// Patch version component.
    pub patch: u16,
}

impl Version {
    /// Create a version from major, minor, and patch components.
    pub const fn new(major: u16, minor: u16, patch: u16) -> Self {
        Self {
            major,
            minor,
            patch,
        }
    }

    /// Parse a strict `major.minor.patch` version string.
    pub fn parse(text: &str) -> Result<Self, PluginError> {
        if text.is_empty() || text.len() > MAX_VERSION_LEN {
            return Err(PluginError::InvalidVersion(text.to_owned()));
        }
        let mut parts = text.split('.');
        let major = parse_u16(
            parts
                .next()
                .ok_or_else(|| PluginError::InvalidVersion(text.to_owned()))?,
            text,
        )?;
        let minor = parse_u16(
            parts
                .next()
                .ok_or_else(|| PluginError::InvalidVersion(text.to_owned()))?,
            text,
        )?;
        let patch = parse_u16(
            parts
                .next()
                .ok_or_else(|| PluginError::InvalidVersion(text.to_owned()))?,
            text,
        )?;
        if parts.next().is_some() {
            return Err(PluginError::InvalidVersion(text.to_owned()));
        }
        Ok(Self {
            major,
            minor,
            patch,
        })
    }
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

fn parse_u16(part: &str, full: &str) -> Result<u16, PluginError> {
    if part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()) {
        return Err(PluginError::InvalidVersion(full.to_owned()));
    }
    if part.len() > 1 && part.starts_with('0') {
        return Err(PluginError::InvalidVersion(full.to_owned()));
    }
    let value: u32 = part
        .parse()
        .map_err(|_| PluginError::InvalidVersion(full.to_owned()))?;
    u16::try_from(value).map_err(|_| PluginError::InvalidVersion(full.to_owned()))
}

#[derive(Clone, Debug, Eq, PartialEq)]
/// Plugin dependency on a named plugin version.
pub struct Dependency {
    /// Dependency plugin name.
    pub name: String,
    /// Required dependency version.
    pub version: Version,
}

impl Dependency {
    /// Validate the dependency name and create the dependency.
    pub fn new(name: impl Into<String>, version: Version) -> Result<Self, PluginError> {
        let name = name.into();
        validate_name(&name)?;
        Ok(Self { name, version })
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
/// Validated plugin manifest.
pub struct PluginManifest {
    /// Unique plugin name.
    pub name: String,
    /// Plugin version.
    pub version: Version,
    /// Human-readable description.
    pub description: String,
    /// Sorted plugin dependencies.
    pub dependencies: Vec<Dependency>,
    /// Sorted extension point names declared by the plugin.
    pub extension_points: Vec<String>,
    /// Sorted capability names required by the plugin.
    pub capabilities: Vec<String>,
}

impl PluginManifest {
    /// Create a manifest with an empty description, dependencies, extension points, and capabilities.
    pub fn new(name: impl Into<String>, version: Version) -> Result<Self, PluginError> {
        let name = name.into();
        validate_name(&name)?;
        Ok(Self {
            name,
            version,
            description: String::new(),
            dependencies: Vec::new(),
            extension_points: Vec::new(),
            capabilities: Vec::new(),
        })
    }

    /// Set or replace the description after validating length and control characters.
    pub fn with_description(mut self, description: impl Into<String>) -> Result<Self, PluginError> {
        let description = description.into();
        if description.len() > MAX_DESCRIPTION_LEN {
            return Err(PluginError::LimitExceeded {
                what: "description",
                limit: MAX_DESCRIPTION_LEN,
            });
        }
        if description.chars().any(char::is_control) {
            return Err(PluginError::InvalidManifest(
                "description contains control characters".to_owned(),
            ));
        }
        self.description = description;
        Ok(self)
    }

    /// Add a validated dependency, keeping dependencies sorted and unique.
    pub fn add_dependency(&mut self, dependency: Dependency) -> Result<(), PluginError> {
        if self.dependencies.len() >= MAX_DEPENDENCIES {
            return Err(PluginError::LimitExceeded {
                what: "dependencies",
                limit: MAX_DEPENDENCIES,
            });
        }
        if dependency.name == self.name {
            return Err(PluginError::InvalidManifest(format!(
                "plugin '{}' cannot depend on itself",
                self.name
            )));
        }
        if self
            .dependencies
            .iter()
            .any(|dep| dep.name == dependency.name)
        {
            return Err(PluginError::InvalidManifest(format!(
                "duplicate dependency '{}'",
                dependency.name
            )));
        }
        self.dependencies.push(dependency);
        self.dependencies
            .sort_by(|a, b| a.name.cmp(&b.name).then(a.version.cmp(&b.version)));
        Ok(())
    }

    /// Add a validated unique extension point name, keeping names sorted.
    pub fn add_extension_point(&mut self, name: impl Into<String>) -> Result<(), PluginError> {
        let name = name.into();
        validate_name(&name)?;
        if self.extension_points.len() >= MAX_EXTENSION_POINTS {
            return Err(PluginError::LimitExceeded {
                what: "extension_points",
                limit: MAX_EXTENSION_POINTS,
            });
        }
        if self.extension_points.iter().any(|point| point == &name) {
            return Err(PluginError::DuplicateExtensionPoint(name));
        }
        self.extension_points.push(name);
        self.extension_points.sort();
        Ok(())
    }

    /// Add a validated unique capability name, keeping capabilities sorted.
    pub fn add_capability(&mut self, capability: impl Into<String>) -> Result<(), PluginError> {
        let capability = capability.into();
        validate_name(&capability)?;
        if self.capabilities.len() >= MAX_CAPABILITIES {
            return Err(PluginError::LimitExceeded {
                what: "capabilities",
                limit: MAX_CAPABILITIES,
            });
        }
        if self
            .capabilities
            .iter()
            .any(|existing| existing == &capability)
        {
            return Err(PluginError::InvalidManifest(format!(
                "duplicate capability '{capability}'"
            )));
        }
        self.capabilities.push(capability);
        self.capabilities.sort();
        Ok(())
    }

    /// Validate names, descriptions, dependency lists, extension points, and capabilities.
    pub fn validate(&self) -> Result<(), PluginError> {
        validate_name(&self.name)?;
        if self.description.len() > MAX_DESCRIPTION_LEN {
            return Err(PluginError::LimitExceeded {
                what: "description",
                limit: MAX_DESCRIPTION_LEN,
            });
        }
        if self.description.chars().any(char::is_control) {
            return Err(PluginError::InvalidManifest(
                "description contains control characters".to_owned(),
            ));
        }
        if self.dependencies.len() > MAX_DEPENDENCIES {
            return Err(PluginError::LimitExceeded {
                what: "dependencies",
                limit: MAX_DEPENDENCIES,
            });
        }
        let mut dep_names = BTreeSet::new();
        for dep in &self.dependencies {
            validate_name(&dep.name)?;
            if dep.name == self.name {
                return Err(PluginError::InvalidManifest(format!(
                    "plugin '{}' cannot depend on itself",
                    self.name
                )));
            }
            if !dep_names.insert(dep.name.as_str()) {
                return Err(PluginError::InvalidManifest(format!(
                    "duplicate dependency '{}'",
                    dep.name
                )));
            }
        }
        if self.extension_points.len() > MAX_EXTENSION_POINTS {
            return Err(PluginError::LimitExceeded {
                what: "extension_points",
                limit: MAX_EXTENSION_POINTS,
            });
        }
        let mut points = BTreeSet::new();
        for point in &self.extension_points {
            validate_name(point)?;
            if !points.insert(point.as_str()) {
                return Err(PluginError::DuplicateExtensionPoint(point.clone()));
            }
        }
        if self.capabilities.len() > MAX_CAPABILITIES {
            return Err(PluginError::LimitExceeded {
                what: "capabilities",
                limit: MAX_CAPABILITIES,
            });
        }
        let mut capabilities = BTreeSet::new();
        for capability in &self.capabilities {
            validate_name(capability)?;
            if !capabilities.insert(capability.as_str()) {
                return Err(PluginError::InvalidManifest(format!(
                    "duplicate capability '{capability}'"
                )));
            }
        }
        Ok(())
    }

    /// Serialize the validated manifest to a versioned JSON object.
    pub fn to_json(&self) -> Result<JsonValue, PluginError> {
        self.validate()?;
        let mut root = BTreeMap::new();
        root.insert(
            "schema".to_owned(),
            JsonValue::Number(f64::from(PLUGIN_SCHEMA as u32)),
        );
        root.insert("name".to_owned(), JsonValue::String(self.name.clone()));
        root.insert(
            "version".to_owned(),
            JsonValue::String(self.version.to_string()),
        );
        root.insert(
            "description".to_owned(),
            JsonValue::String(self.description.clone()),
        );
        let mut deps = Vec::with_capacity(self.dependencies.len());
        for dep in &self.dependencies {
            let mut obj = BTreeMap::new();
            obj.insert("name".to_owned(), JsonValue::String(dep.name.clone()));
            obj.insert(
                "version".to_owned(),
                JsonValue::String(dep.version.to_string()),
            );
            deps.push(JsonValue::Object(obj.into_iter().collect()));
        }
        root.insert("dependencies".to_owned(), JsonValue::Array(deps));
        let points = self
            .extension_points
            .iter()
            .cloned()
            .map(JsonValue::String)
            .collect();
        root.insert("extension_points".to_owned(), JsonValue::Array(points));
        let capabilities = self
            .capabilities
            .iter()
            .cloned()
            .map(JsonValue::String)
            .collect();
        root.insert("capabilities".to_owned(), JsonValue::Array(capabilities));
        Ok(JsonValue::Object(root.into_iter().collect()))
    }

    /// Serialize the validated manifest to a canonical JSON string.
    pub fn to_json_string(&self) -> Result<String, PluginError> {
        let value = self.to_json()?;
        json::to_string(&value).map_err(PluginError::from)
    }

    /// Parse and strictly validate a manifest from a JSON value.
    pub fn from_json(value: &JsonValue) -> Result<Self, PluginError> {
        let obj = value.as_object().ok_or_else(|| {
            PluginError::InvalidManifest("manifest must be JSON object".to_owned())
        })?;
        let schema = json_get(value, "schema")
            .and_then(JsonValue::as_u64)
            .ok_or_else(|| PluginError::InvalidManifest("schema must be integer".to_owned()))?;
        if schema != PLUGIN_SCHEMA {
            return Err(PluginError::InvalidManifest(format!(
                "unsupported schema {schema}"
            )));
        }
        let name = json_get(value, "name")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| PluginError::InvalidManifest("name must be string".to_owned()))?
            .to_owned();
        let version = json_get(value, "version")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| PluginError::InvalidManifest("version must be string".to_owned()))?;
        let description = json_get(value, "description")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| PluginError::InvalidManifest("description must be string".to_owned()))?
            .to_owned();
        let deps_value = json_get(value, "dependencies")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| PluginError::InvalidManifest("dependencies must be array".to_owned()))?;
        let points_value = json_get(value, "extension_points")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| {
                PluginError::InvalidManifest("extension_points must be array".to_owned())
            })?;
        let capabilities_value = match json_get(value, "capabilities") {
            Some(value) => Some(value.as_array().ok_or_else(|| {
                PluginError::InvalidManifest("capabilities must be array".to_owned())
            })?),
            None => None,
        };

        // Reject unknown keys for strictness.
        for (key, _) in obj {
            match key.as_str() {
                "schema" | "name" | "version" | "description" | "dependencies"
                | "extension_points" | "capabilities" => {}
                _ => {
                    return Err(PluginError::InvalidManifest(format!(
                        "unknown field '{key}'"
                    )))
                }
            }
        }

        let mut manifest = PluginManifest::new(name, Version::parse(version)?)?;
        manifest = manifest.with_description(description)?;
        for dependency in parse_json_dependencies(deps_value)? {
            manifest.add_dependency(dependency)?;
        }
        if points_value.len() > MAX_EXTENSION_POINTS {
            return Err(PluginError::LimitExceeded {
                what: "extension_points",
                limit: MAX_EXTENSION_POINTS,
            });
        }
        for point in points_value {
            let point = point.as_str().ok_or_else(|| {
                PluginError::InvalidManifest("extension point must be string".to_owned())
            })?;
            manifest.add_extension_point(point)?;
        }
        if let Some(capabilities_value) = capabilities_value {
            if capabilities_value.len() > MAX_CAPABILITIES {
                return Err(PluginError::LimitExceeded {
                    what: "capabilities",
                    limit: MAX_CAPABILITIES,
                });
            }
            for capability in capabilities_value {
                let capability = capability.as_str().ok_or_else(|| {
                    PluginError::InvalidManifest("capability must be string".to_owned())
                })?;
                manifest.add_capability(capability)?;
            }
        }
        manifest.validate()?;
        Ok(manifest)
    }

    /// Parse and strictly validate a manifest from JSON text.
    pub fn from_json_str(text: &str) -> Result<Self, PluginError> {
        let value = json::parse(text)?;
        Self::from_json(&value)
    }

    /// Serialize the validated manifest to a canonical schema-1 OGON document.
    ///
    /// The document uses `#!ogon version 1.0`, `#!format "3tone.plugin.manifest"`,
    /// `#!schema "1"`, and exactly one `@PluginManifest manifest:<name>` node.
    pub fn to_ogon_document(&self) -> Result<OgonDocument, PluginError> {
        let node = manifest_ogon_node(self)?;
        let mut document = OgonDocument::new();
        document.metadata = manifest_ogon_metadata();
        document.graph.add_node(node)?;
        Ok(document)
    }

    /// Serialize the validated manifest to a canonical OGON string.
    pub fn to_ogon_string(&self) -> Result<String, PluginError> {
        let document = self.to_ogon_document()?;
        let text = document.to_ogon()?;
        if text.len() > MAX_MANIFEST_OGON_BYTES {
            return Err(PluginError::LimitExceeded {
                what: "manifest_ogon_bytes",
                limit: MAX_MANIFEST_OGON_BYTES,
            });
        }
        Ok(text)
    }

    /// Parse a strict schema-1 OGON document into a manifest.
    pub fn from_ogon_document(document: &OgonDocument) -> Result<Self, PluginError> {
        validate_manifest_ogon_metadata(&document.metadata)?;
        if !document.schemas.is_empty() {
            return Err(PluginError::InvalidOgon(
                "plugin manifest OGON document must not contain schemas".to_owned(),
            ));
        }
        if !document.graph.edges.is_empty() {
            return Err(PluginError::InvalidOgon(
                "plugin manifest OGON document must not contain edges".to_owned(),
            ));
        }
        if !document.graph.data_blocks.is_empty()
            || !document.graph.tables.is_empty()
            || !document.graph.templates.is_empty()
        {
            return Err(PluginError::InvalidOgon(
                "plugin manifest OGON document must not contain data/table/template blocks"
                    .to_owned(),
            ));
        }
        if document.graph.nodes.len() != 1 {
            return Err(PluginError::InvalidOgon(format!(
                "plugin manifest OGON document must contain exactly one node, got {}",
                document.graph.nodes.len()
            )));
        }
        let node = document.graph.nodes.first().ok_or_else(|| {
            PluginError::InvalidOgon(
                "plugin manifest OGON document must contain exactly one node".to_owned(),
            )
        })?;
        manifest_from_ogon_node(node)
    }

    /// Parse a strict schema-1 OGON string into a manifest.
    ///
    /// Empty input, JSON objects/arrays, `@include`, malformed OGON, oversized
    /// input, and unknown metadata or attribute fields are rejected.
    pub fn from_ogon_str(text: &str) -> Result<Self, PluginError> {
        if text.len() > MAX_MANIFEST_OGON_BYTES {
            return Err(PluginError::LimitExceeded {
                what: "manifest_ogon_bytes",
                limit: MAX_MANIFEST_OGON_BYTES,
            });
        }
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(PluginError::InvalidOgon(
                "plugin manifest OGON is empty".to_owned(),
            ));
        }
        if trimmed.starts_with('{') || trimmed.starts_with('[') {
            return Err(PluginError::JsonNotAllowed);
        }
        let limits = OgonLimits {
            max_input_bytes: MAX_MANIFEST_OGON_BYTES,
            ..OgonLimits::default()
        };
        let options = OgonParseOptions::default().with_limits(limits);
        let document = OgonDocument::parse_with_options(text, &options)?;
        Self::from_ogon_document(&document)
    }
}

fn manifest_ogon_metadata() -> OgonMetadata {
    let mut custom = BTreeMap::new();
    custom.insert("format".to_owned(), MANIFEST_OGON_FORMAT.to_owned());
    custom.insert("schema".to_owned(), MANIFEST_OGON_SCHEMA.to_owned());
    OgonMetadata {
        version: Some(OGON_VERSION.to_owned()),
        author: None,
        description: None,
        custom,
    }
}

pub(crate) fn validate_manifest_ogon_metadata(metadata: &OgonMetadata) -> Result<(), PluginError> {
    if metadata.version.as_deref() != Some(OGON_VERSION) {
        return Err(PluginError::InvalidOgon(
            "plugin manifest OGON must declare #!ogon version 1.0".to_owned(),
        ));
    }
    if metadata.author.is_some() || metadata.description.is_some() {
        return Err(PluginError::InvalidOgon(
            "plugin manifest OGON must not contain author or description metadata".to_owned(),
        ));
    }
    if metadata.custom.len() != 2
        || metadata.custom.get("format").map(String::as_str) != Some(MANIFEST_OGON_FORMAT)
    {
        return Err(PluginError::InvalidOgon(format!(
            "plugin manifest OGON must declare format \"{MANIFEST_OGON_FORMAT}\""
        )));
    }
    if metadata.custom.get("schema").map(String::as_str) != Some(MANIFEST_OGON_SCHEMA) {
        return Err(PluginError::InvalidOgon(format!(
            "plugin manifest OGON must declare schema \"{MANIFEST_OGON_SCHEMA}\""
        )));
    }
    Ok(())
}

pub(crate) fn manifest_ogon_node(manifest: &PluginManifest) -> Result<OgonNode, PluginError> {
    manifest.validate()?;
    let id = format!("{MANIFEST_OGON_NODE_PREFIX}{}", manifest.name);
    let mut node = OgonNode::new(MANIFEST_OGON_NODE_TYPE, id);
    node.attributes
        .insert("name".to_owned(), OgonValue::String(manifest.name.clone()));
    node.attributes.insert(
        "version".to_owned(),
        OgonValue::String(manifest.version.to_string()),
    );
    node.attributes.insert(
        "description".to_owned(),
        OgonValue::String(manifest.description.clone()),
    );

    let mut dependencies = manifest.dependencies.clone();
    dependencies.sort_by(|a, b| a.name.cmp(&b.name).then(a.version.cmp(&b.version)));
    let dependency_values = dependencies
        .iter()
        .map(|dep| {
            let mut entry = BTreeMap::new();
            entry.insert("name".to_owned(), OgonValue::String(dep.name.clone()));
            entry.insert(
                "version".to_owned(),
                OgonValue::String(dep.version.to_string()),
            );
            OgonValue::Object(entry)
        })
        .collect();
    node.attributes.insert(
        "dependencies".to_owned(),
        OgonValue::Array(dependency_values),
    );

    let mut points = manifest.extension_points.clone();
    points.sort();
    node.attributes.insert(
        "extension_points".to_owned(),
        OgonValue::Array(points.into_iter().map(OgonValue::String).collect()),
    );

    let mut capabilities = manifest.capabilities.clone();
    capabilities.sort();
    node.attributes.insert(
        "capabilities".to_owned(),
        OgonValue::Array(capabilities.into_iter().map(OgonValue::String).collect()),
    );
    Ok(node)
}

pub(crate) fn manifest_from_ogon_node(node: &OgonNode) -> Result<PluginManifest, PluginError> {
    if node.type_name != MANIFEST_OGON_NODE_TYPE {
        return Err(PluginError::InvalidOgon(format!(
            "plugin manifest OGON node type must be {MANIFEST_OGON_NODE_TYPE:?}, got {:?}",
            node.type_name
        )));
    }
    if !node.tags.is_empty() {
        return Err(PluginError::InvalidOgon(
            "plugin manifest OGON node must not have tags".to_owned(),
        ));
    }
    for key in node.attributes.keys() {
        match key.as_str() {
            "name" | "version" | "description" | "dependencies" | "extension_points"
            | "capabilities" => {}
            _ => {
                return Err(PluginError::InvalidOgon(format!(
                    "unknown plugin manifest attribute '{key}'"
                )))
            }
        }
    }
    let required_attr = |key: &str| -> Result<&OgonValue, PluginError> {
        node.attributes.get(key).ok_or_else(|| {
            PluginError::InvalidOgon(format!("plugin manifest node is missing '{key}'"))
        })
    };
    let name = required_attr("name")?.as_str().ok_or_else(|| {
        PluginError::InvalidOgon("plugin manifest 'name' must be a string".to_owned())
    })?;
    let expected_id = format!("{MANIFEST_OGON_NODE_PREFIX}{name}");
    if node.id != expected_id {
        return Err(PluginError::InvalidOgon(format!(
            "plugin manifest node id must be {expected_id:?}, got {:?}",
            node.id
        )));
    }
    let version = required_attr("version")?.as_str().ok_or_else(|| {
        PluginError::InvalidOgon("plugin manifest 'version' must be a string".to_owned())
    })?;
    let description = required_attr("description")?.as_str().ok_or_else(|| {
        PluginError::InvalidOgon("plugin manifest 'description' must be a string".to_owned())
    })?;
    let mut manifest = PluginManifest::new(name, Version::parse(version)?)?;
    manifest = manifest.with_description(description)?;

    for dependency in parse_ogon_dependencies(required_attr("dependencies")?)? {
        manifest.add_dependency(dependency)?;
    }
    let points = parse_ogon_string_array(
        required_attr("extension_points")?,
        "plugin manifest 'extension_points' must be an array",
        "plugin manifest extension point must be a string",
        MAX_EXTENSION_POINTS,
        "extension_points",
    )?;
    for point in points {
        manifest.add_extension_point(point)?;
    }
    let capabilities = parse_ogon_string_array(
        required_attr("capabilities")?,
        "plugin manifest 'capabilities' must be an array",
        "plugin manifest capability must be a string",
        MAX_CAPABILITIES,
        "capabilities",
    )?;
    for capability in capabilities {
        manifest.add_capability(capability)?;
    }
    manifest.validate()?;
    Ok(manifest)
}

fn parse_ogon_string_array(
    value: &OgonValue,
    array_message: &str,
    item_message: &str,
    max: usize,
    what: &'static str,
) -> Result<Vec<String>, PluginError> {
    let items = value
        .as_array()
        .ok_or_else(|| PluginError::InvalidOgon(array_message.to_owned()))?;
    if items.len() > max {
        return Err(PluginError::LimitExceeded { what, limit: max });
    }
    let mut parsed = Vec::with_capacity(items.len());
    for item in items {
        let text = item
            .as_str()
            .ok_or_else(|| PluginError::InvalidOgon(item_message.to_owned()))?;
        parsed.push(text.to_owned());
    }
    Ok(parsed)
}

fn parse_ogon_dependencies(value: &OgonValue) -> Result<Vec<Dependency>, PluginError> {
    let dependencies = value.as_array().ok_or_else(|| {
        PluginError::InvalidOgon("plugin manifest 'dependencies' must be an array".to_owned())
    })?;
    if dependencies.len() > MAX_DEPENDENCIES {
        return Err(PluginError::LimitExceeded {
            what: "dependencies",
            limit: MAX_DEPENDENCIES,
        });
    }
    let mut parsed = Vec::with_capacity(dependencies.len());
    for dependency in dependencies {
        let object = dependency.as_object().ok_or_else(|| {
            PluginError::InvalidOgon(
                "plugin manifest dependency entry must be an object".to_owned(),
            )
        })?;
        for key in object.keys() {
            match key.as_str() {
                "name" | "version" => {}
                _ => {
                    return Err(PluginError::InvalidOgon(format!(
                        "unknown plugin dependency attribute '{key}'"
                    )))
                }
            }
        }
        let name = object
            .get("name")
            .and_then(OgonValue::as_str)
            .ok_or_else(|| {
                PluginError::InvalidOgon(
                    "plugin manifest dependency 'name' must be a string".to_owned(),
                )
            })?;
        let version = object
            .get("version")
            .and_then(OgonValue::as_str)
            .ok_or_else(|| {
                PluginError::InvalidOgon(
                    "plugin manifest dependency 'version' must be a string".to_owned(),
                )
            })?;
        parsed.push(Dependency::new(name, Version::parse(version)?)?);
    }
    Ok(parsed)
}

fn json_get<'a>(value: &'a JsonValue, key: &str) -> Option<&'a JsonValue> {
    value.get(key)
}

fn parse_json_dependencies(deps_value: &[JsonValue]) -> Result<Vec<Dependency>, PluginError> {
    if deps_value.len() > MAX_DEPENDENCIES {
        return Err(PluginError::LimitExceeded {
            what: "dependencies",
            limit: MAX_DEPENDENCIES,
        });
    }
    let mut dependencies = Vec::with_capacity(deps_value.len());
    for dep in deps_value {
        let dep_obj = dep
            .as_object()
            .ok_or_else(|| PluginError::InvalidManifest("dependency must be object".to_owned()))?;
        for (key, _) in dep_obj {
            match key.as_str() {
                "name" | "version" => {}
                _ => {
                    return Err(PluginError::InvalidManifest(format!(
                        "unknown dependency field '{key}'"
                    )))
                }
            }
        }
        let dep_name = dep.get("name").and_then(JsonValue::as_str).ok_or_else(|| {
            PluginError::InvalidManifest("dependency.name must be string".to_owned())
        })?;
        let dep_version = dep
            .get("version")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| {
                PluginError::InvalidManifest("dependency.version must be string".to_owned())
            })?;
        dependencies.push(Dependency::new(dep_name, Version::parse(dep_version)?)?);
    }
    Ok(dependencies)
}

pub(crate) fn validate_name(name: &str) -> Result<(), PluginError> {
    if name.is_empty() || name.len() > MAX_NAME_LEN {
        return Err(PluginError::InvalidName(name.to_owned()));
    }
    let bytes = name.as_bytes();
    let Some(first) = bytes.first() else {
        return Err(PluginError::InvalidName(name.to_owned()));
    };
    if !(first.is_ascii_alphabetic() || *first == b'_') {
        return Err(PluginError::InvalidName(name.to_owned()));
    }
    if !bytes
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || matches!(*b, b'_' | b'.' | b'-'))
    {
        return Err(PluginError::InvalidName(name.to_owned()));
    }
    Ok(())
}

/// Boxed extension handler invoked with JSON input and returning JSON output.
pub type ExtensionHandler = Box<dyn Fn(&JsonValue) -> Result<JsonValue, String> + Send + Sync>;

/// Registered extension point with deterministic handler list.
pub struct ExtensionPoint {
    name: String,
    handlers: Vec<(String, ExtensionHandler)>, // (plugin_name, handler)
}

impl fmt::Debug for ExtensionPoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExtensionPoint")
            .field("name", &self.name)
            .field("handlers", &self.handlers.len())
            .finish()
    }
}

#[derive(Debug)]
/// Deterministic registry of plugin manifests and extension point handlers.
pub struct PluginRegistry {
    plugins: BTreeMap<String, PluginManifest>,
    extension_points: BTreeMap<String, ExtensionPoint>,
}

impl Default for PluginRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl PluginRegistry {
    /// Create an empty plugin registry.
    pub fn new() -> Self {
        Self {
            plugins: BTreeMap::new(),
            extension_points: BTreeMap::new(),
        }
    }

    /// Register a new unique extension point name.
    pub fn register_extension_point(&mut self, name: impl Into<String>) -> Result<(), PluginError> {
        let name = name.into();
        validate_name(&name)?;
        if self.extension_points.len() >= MAX_EXTENSION_POINTS {
            return Err(PluginError::LimitExceeded {
                what: "extension_points",
                limit: MAX_EXTENSION_POINTS,
            });
        }
        if self.extension_points.contains_key(&name) {
            return Err(PluginError::DuplicateExtensionPoint(name));
        }
        self.extension_points.insert(
            name.clone(),
            ExtensionPoint {
                name,
                handlers: Vec::new(),
            },
        );
        Ok(())
    }

    /// Validate and register a unique plugin manifest, creating declared extension points.
    ///
    /// The operation is transactional: extension points and plugin map are only mutated
    /// after all validation and capacity checks succeed.
    pub fn register_plugin(&mut self, manifest: PluginManifest) -> Result<(), PluginError> {
        manifest.validate()?;
        if self.plugins.len() >= MAX_PLUGINS {
            return Err(PluginError::LimitExceeded {
                what: "plugins",
                limit: MAX_PLUGINS,
            });
        }
        if self.plugins.contains_key(&manifest.name) {
            return Err(PluginError::DuplicatePlugin(manifest.name.clone()));
        }
        // Preflight extension-point auto-creation so registration cannot partially mutate state.
        let mut missing_points: Vec<String> = Vec::new();
        for point in &manifest.extension_points {
            if self.extension_points.contains_key(point) {
                continue;
            }
            validate_name(point)?;
            if missing_points.iter().any(|existing| existing == point) {
                return Err(PluginError::DuplicateExtensionPoint(point.clone()));
            }
            missing_points.push(point.clone());
        }
        let new_total = self
            .extension_points
            .len()
            .checked_add(missing_points.len())
            .ok_or(PluginError::LimitExceeded {
                what: "extension_points",
                limit: MAX_EXTENSION_POINTS,
            })?;
        if new_total > MAX_EXTENSION_POINTS {
            return Err(PluginError::LimitExceeded {
                what: "extension_points",
                limit: MAX_EXTENSION_POINTS,
            });
        }
        for name in missing_points {
            self.extension_points.insert(
                name.clone(),
                ExtensionPoint {
                    name,
                    handlers: Vec::new(),
                },
            );
        }
        self.plugins.insert(manifest.name.clone(), manifest);
        Ok(())
    }

    /// Look up a registered manifest by plugin name.
    pub fn manifest(&self, name: &str) -> Option<&PluginManifest> {
        self.plugins.get(name)
    }

    /// Return registered plugin names in sorted order.
    pub fn plugin_names(&self) -> Vec<String> {
        self.plugins.keys().cloned().collect()
    }

    /// Return registered extension point names in sorted order.
    pub fn extension_point_names(&self) -> Vec<String> {
        self.extension_points.keys().cloned().collect()
    }

    /// Register or replace a plugin handler on an extension point.
    ///
    /// Replacing an existing handler for the same plugin does not consume handler capacity.
    pub fn register_handler(
        &mut self,
        extension_point: &str,
        plugin_name: &str,
        handler: ExtensionHandler,
    ) -> Result<(), PluginError> {
        if !self.plugins.contains_key(plugin_name) {
            return Err(PluginError::UnknownPlugin(plugin_name.to_owned()));
        }
        let point = self
            .extension_points
            .get_mut(extension_point)
            .ok_or_else(|| PluginError::UnknownExtensionPoint(extension_point.to_owned()))?;
        // Deterministic replacement by plugin name: keep one handler per plugin per point.
        if let Some(existing) = point
            .handlers
            .iter_mut()
            .find(|(name, _)| name == plugin_name)
        {
            existing.1 = handler;
            return Ok(());
        }
        if point.handlers.len() >= MAX_HANDLERS_PER_POINT {
            return Err(PluginError::LimitExceeded {
                what: "handlers_per_point",
                limit: MAX_HANDLERS_PER_POINT,
            });
        }
        point.handlers.push((plugin_name.to_owned(), handler));
        point.handlers.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(())
    }

    /// Invoke all handlers for an extension point in sorted plugin-name order.
    pub fn invoke_handlers(
        &self,
        extension_point: &str,
        input: &JsonValue,
    ) -> Result<Vec<(String, JsonValue)>, PluginError> {
        let point = self
            .extension_points
            .get(extension_point)
            .ok_or_else(|| PluginError::UnknownExtensionPoint(extension_point.to_owned()))?;
        let mut out = Vec::with_capacity(point.handlers.len());
        for (plugin_name, handler) in &point.handlers {
            let result = handler(input).map_err(|msg| {
                PluginError::InvalidManifest(format!(
                    "handler for plugin '{plugin_name}' on '{extension_point}' failed: {msg}"
                ))
            })?;
            out.push((plugin_name.clone(), result));
        }
        Ok(out)
    }

    /// Resolves plugin load order (dependencies first) in stable deterministic order.
    pub fn resolve_load_order(&self) -> Result<Vec<String>, PluginError> {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Mark {
            Temp,
            Perm,
        }

        fn visit(
            name: &str,
            plugins: &BTreeMap<String, PluginManifest>,
            marks: &mut BTreeMap<String, Mark>,
            stack: &mut Vec<String>,
            out: &mut Vec<String>,
        ) -> Result<(), PluginError> {
            match marks.get(name) {
                Some(Mark::Perm) => return Ok(()),
                Some(Mark::Temp) => {
                    let mut cycle = stack.clone();
                    cycle.push(name.to_owned());
                    if let Some(pos) = cycle.iter().position(|n| n == name) {
                        return Err(PluginError::Cycle(cycle[pos..].to_vec()));
                    }
                    return Err(PluginError::Cycle(cycle));
                }
                None => {}
            }
            marks.insert(name.to_owned(), Mark::Temp);
            stack.push(name.to_owned());
            if let Some(manifest) = plugins.get(name) {
                for dep in &manifest.dependencies {
                    visit(&dep.name, plugins, marks, stack, out)?;
                }
            }
            stack.pop();
            marks.insert(name.to_owned(), Mark::Perm);
            out.push(name.to_owned());
            Ok(())
        }

        // Validate dependency existence and version compatibility first.
        for (name, manifest) in &self.plugins {
            for dep in &manifest.dependencies {
                let Some(found) = self.plugins.get(&dep.name) else {
                    return Err(PluginError::MissingDependency {
                        plugin: name.clone(),
                        dependency: dep.name.clone(),
                    });
                };
                if found.version != dep.version {
                    return Err(PluginError::VersionMismatch {
                        plugin: name.clone(),
                        dependency: dep.name.clone(),
                        required: dep.version,
                        found: found.version,
                    });
                }
            }
        }

        let mut marks: BTreeMap<String, Mark> = BTreeMap::new();
        let mut out: Vec<String> = Vec::with_capacity(self.plugins.len());
        let mut stack: Vec<String> = Vec::new();
        for name in self.plugins.keys() {
            visit(name, &self.plugins, &mut marks, &mut stack, &mut out)?;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest(name: &str, ver: &str) -> PluginManifest {
        PluginManifest::new(
            name,
            Version::parse(ver).unwrap_or_else(|_| panic!("bad version")),
        )
        .unwrap_or_else(|_| panic!("bad manifest"))
    }

    #[test]
    fn manifest_json_round_trip_is_deterministic() {
        let mut m = manifest("core.render", "1.2.3")
            .with_description("render core")
            .unwrap_or_else(|_| panic!("desc"));
        m.add_dependency(
            Dependency::new(
                "core.math",
                Version::parse("0.1.0").unwrap_or_else(|_| panic!("v")),
            )
            .unwrap_or_else(|_| panic!("dep")),
        )
        .unwrap_or_else(|_| panic!("add dep"));
        m.add_extension_point("render.pass")
            .unwrap_or_else(|_| panic!("ep"));
        m.add_extension_point("render.debug")
            .unwrap_or_else(|_| panic!("ep"));
        let a = m.to_json_string().unwrap_or_else(|_| panic!("json"));
        let b = m.to_json_string().unwrap_or_else(|_| panic!("json"));
        assert_eq!(a, b);
        let parsed = PluginManifest::from_json_str(&a).unwrap_or_else(|_| panic!("parse"));
        assert_eq!(parsed, m);
    }

    #[test]
    fn rejects_invalid_names_versions_and_limits() {
        assert!(PluginManifest::new("", Version::new(1, 0, 0)).is_err());
        assert!(PluginManifest::new("9bad", Version::new(1, 0, 0)).is_err());
        assert!(Version::parse("1").is_err());
        assert!(Version::parse("01.2.3").is_err());
        assert!(Version::parse("1.2.3.4").is_err());

        let mut m = manifest("plugin.a", "1.0.0");
        for i in 0..MAX_DEPENDENCIES {
            let dep_name = format!("dep_{i}");
            m.add_dependency(
                Dependency::new(dep_name, Version::new(1, 0, 0)).unwrap_or_else(|_| panic!("dep")),
            )
            .unwrap_or_else(|_| panic!("add"));
        }
        let err = m.add_dependency(
            Dependency::new("dep_over", Version::new(1, 0, 0)).unwrap_or_else(|_| panic!("dep")),
        );
        assert!(matches!(
            err,
            Err(PluginError::LimitExceeded {
                what: "dependencies",
                ..
            })
        ));
    }

    #[test]
    fn registry_rejects_duplicates_missing_deps_version_mismatch_and_cycles() {
        let mut reg = PluginRegistry::new();
        reg.register_plugin(manifest("base", "1.0.0"))
            .unwrap_or_else(|_| panic!("reg"));

        let dup = manifest("base", "1.0.0");
        assert!(matches!(
            reg.register_plugin(dup),
            Err(PluginError::DuplicatePlugin(_))
        ));

        let mut needs_missing = manifest("needs", "1.0.0");
        needs_missing
            .add_dependency(
                Dependency::new("missing", Version::new(1, 0, 0)).unwrap_or_else(|_| panic!("dep")),
            )
            .unwrap_or_else(|_| panic!("add"));
        reg.register_plugin(needs_missing)
            .unwrap_or_else(|_| panic!("reg"));
        let err = reg.resolve_load_order();
        assert!(matches!(err, Err(PluginError::MissingDependency { .. })));

        let mut reg2 = PluginRegistry::new();
        reg2.register_plugin(manifest("dep", "2.0.0"))
            .unwrap_or_else(|_| panic!("reg"));
        let mut app = manifest("app", "1.0.0");
        app.add_dependency(
            Dependency::new("dep", Version::new(1, 0, 0)).unwrap_or_else(|_| panic!("dep")),
        )
        .unwrap_or_else(|_| panic!("add"));
        reg2.register_plugin(app).unwrap_or_else(|_| panic!("reg"));
        let err = reg2.resolve_load_order();
        assert!(matches!(err, Err(PluginError::VersionMismatch { .. })));

        let mut reg3 = PluginRegistry::new();
        let mut a = manifest("a", "1.0.0");
        a.add_dependency(
            Dependency::new("b", Version::new(1, 0, 0)).unwrap_or_else(|_| panic!("dep")),
        )
        .unwrap_or_else(|_| panic!("add"));
        let mut b = manifest("b", "1.0.0");
        b.add_dependency(
            Dependency::new("a", Version::new(1, 0, 0)).unwrap_or_else(|_| panic!("dep")),
        )
        .unwrap_or_else(|_| panic!("add"));
        reg3.register_plugin(a).unwrap_or_else(|_| panic!("reg"));
        reg3.register_plugin(b).unwrap_or_else(|_| panic!("reg"));
        let err = reg3.resolve_load_order();
        assert!(matches!(err, Err(PluginError::Cycle(_))));
    }

    #[test]
    fn resolves_dependencies_in_stable_deterministic_order() {
        let mut reg = PluginRegistry::new();
        reg.register_plugin(manifest("z.plugin", "1.0.0"))
            .unwrap_or_else(|_| panic!("reg"));
        let mut mid = manifest("mid", "1.0.0");
        mid.add_dependency(
            Dependency::new("base", Version::new(1, 0, 0)).unwrap_or_else(|_| panic!("dep")),
        )
        .unwrap_or_else(|_| panic!("add"));
        reg.register_plugin(mid).unwrap_or_else(|_| panic!("reg"));
        reg.register_plugin(manifest("base", "1.0.0"))
            .unwrap_or_else(|_| panic!("reg"));
        let mut app = manifest("app", "1.0.0");
        app.add_dependency(
            Dependency::new("mid", Version::new(1, 0, 0)).unwrap_or_else(|_| panic!("dep")),
        )
        .unwrap_or_else(|_| panic!("add"));
        app.add_dependency(
            Dependency::new("z.plugin", Version::new(1, 0, 0)).unwrap_or_else(|_| panic!("dep")),
        )
        .unwrap_or_else(|_| panic!("add"));
        reg.register_plugin(app).unwrap_or_else(|_| panic!("reg"));

        let order1 = reg
            .resolve_load_order()
            .unwrap_or_else(|_| panic!("resolve"));
        let order2 = reg
            .resolve_load_order()
            .unwrap_or_else(|_| panic!("resolve"));
        assert_eq!(order1, order2);
        // base before mid, mid/z before app; stable BTreeMap iteration means z.plugin is visited by name order.
        let pos = |name: &str| {
            order1
                .iter()
                .position(|n| n == name)
                .unwrap_or_else(|| panic!("missing"))
        };
        assert!(pos("base") < pos("mid"));
        assert!(pos("mid") < pos("app"));
        assert!(pos("z.plugin") < pos("app"));
    }

    #[test]
    fn extension_handlers_are_safe_and_deterministic() {
        let mut reg = PluginRegistry::new();
        reg.register_extension_point("game.tick")
            .unwrap_or_else(|_| panic!("ep"));
        let mut p1 = manifest("plugin.b", "1.0.0");
        p1.add_extension_point("game.tick")
            .unwrap_or_else(|_| panic!("ep"));
        let mut p2 = manifest("plugin.a", "1.0.0");
        p2.add_extension_point("game.tick")
            .unwrap_or_else(|_| panic!("ep"));
        reg.register_plugin(p1).unwrap_or_else(|_| panic!("reg"));
        reg.register_plugin(p2).unwrap_or_else(|_| panic!("reg"));

        reg.register_handler(
            "game.tick",
            "plugin.b",
            Box::new(|input| {
                let n = input
                    .get("n")
                    .and_then(JsonValue::as_u64)
                    .ok_or_else(|| "missing n".to_owned())?;
                let value = u32::try_from(n)
                    .ok()
                    .and_then(|v| v.checked_add(2))
                    .ok_or_else(|| "n out of range".to_owned())?;
                Ok(JsonValue::Number(f64::from(value)))
            }),
        )
        .unwrap_or_else(|_| panic!("handler"));
        reg.register_handler(
            "game.tick",
            "plugin.a",
            Box::new(|input| {
                let n = input
                    .get("n")
                    .and_then(JsonValue::as_u64)
                    .ok_or_else(|| "missing n".to_owned())?;
                let value = u32::try_from(n)
                    .ok()
                    .and_then(|v| v.checked_add(1))
                    .ok_or_else(|| "n out of range".to_owned())?;
                Ok(JsonValue::Number(f64::from(value)))
            }),
        )
        .unwrap_or_else(|_| panic!("handler"));

        let input = JsonValue::Object(vec![("n".to_owned(), JsonValue::Number(1.0))]);
        let out = reg
            .invoke_handlers("game.tick", &input)
            .unwrap_or_else(|_| panic!("invoke"));
        assert_eq!(out[0].0, "plugin.a");
        assert_eq!(out[1].0, "plugin.b");
        let a_n = out[0].1.as_u64().unwrap_or_else(|| panic!("a"));
        let b_n = out[1].1.as_u64().unwrap_or_else(|| panic!("b"));
        assert_eq!(a_n, 2);
        assert_eq!(b_n, 3);
    }

    #[test]
    fn manifest_json_rejects_unknown_fields_and_invalid_values() {
        let bad = r#"{"schema":1,"name":"p","version":"1.0.0","description":"","dependencies":[],"extension_points":[],"extra":1}"#;
        let err = PluginManifest::from_json_str(bad);
        assert!(matches!(err, Err(PluginError::InvalidManifest(_))));

        let bad_dep = r#"{"schema":1,"name":"p","version":"1.0.0","description":"","dependencies":[{"name":"d","version":"1.0.0","x":1}],"extension_points":[]}"#;
        let err = PluginManifest::from_json_str(bad_dep);
        assert!(matches!(err, Err(PluginError::InvalidManifest(_))));

        let mut m = manifest("p", "1.0.0");
        let err = m
            .add_dependency(
                Dependency::new("p", Version::new(1, 0, 0)).unwrap_or_else(|_| panic!("dep")),
            )
            .unwrap_err();
        assert!(matches!(err, PluginError::InvalidManifest(_)));

        let err = manifest("p", "1.0.0")
            .with_description("bad\u{0000}")
            .unwrap_err();
        assert!(matches!(err, PluginError::InvalidManifest(_)));
    }

    #[test]
    fn register_plugin_is_transactional_for_extension_point_limits() {
        let mut reg = PluginRegistry::new();
        for i in 0..MAX_EXTENSION_POINTS {
            let name = format!("ep_{i}");
            reg.register_extension_point(name)
                .unwrap_or_else(|_| panic!("ep"));
        }
        let mut plugin = manifest("plugin.limit", "1.0.0");
        plugin
            .add_extension_point("ep_new")
            .unwrap_or_else(|_| panic!("add ep"));
        let err = reg.register_plugin(plugin).unwrap_err();
        assert!(matches!(
            err,
            PluginError::LimitExceeded {
                what: "extension_points",
                ..
            }
        ));
        assert!(reg.manifest("plugin.limit").is_none());
        assert!(!reg.extension_point_names().iter().any(|n| n == "ep_new"));
    }

    #[test]
    fn handler_registration_validates_and_replaces_without_capacity_growth() {
        let mut reg = PluginRegistry::new();
        reg.register_extension_point("x")
            .unwrap_or_else(|_| panic!("ep"));

        let err = reg
            .register_handler("x", "missing", Box::new(|_| Ok(JsonValue::Null)))
            .unwrap_err();
        assert!(matches!(err, PluginError::UnknownPlugin(_)));

        for i in 0..MAX_HANDLERS_PER_POINT {
            let name = format!("p{i}");
            reg.register_plugin(manifest(&name, "1.0.0"))
                .unwrap_or_else(|_| panic!("reg plugin"));
            reg.register_handler("x", &name, Box::new(|_| Ok(JsonValue::Null)))
                .unwrap_or_else(|_| panic!("handler"));
        }
        // Replacement should succeed even when the handler list is full.
        reg.register_handler("x", "p0", Box::new(|_| Ok(JsonValue::Bool(true))))
            .unwrap_or_else(|_| panic!("replace"));

        let out = reg
            .invoke_handlers("x", &JsonValue::Null)
            .unwrap_or_else(|_| panic!("invoke"));
        assert_eq!(out.len(), MAX_HANDLERS_PER_POINT);
        assert_eq!(out[0].1, JsonValue::Bool(true));
    }

    #[test]
    fn resolve_load_order_rejects_unknown_extension_and_cycle_message_is_trimmed() {
        let reg = PluginRegistry::new();
        let err = reg
            .invoke_handlers("missing", &JsonValue::Null)
            .unwrap_err();
        assert!(matches!(err, PluginError::UnknownExtensionPoint(_)));

        let mut reg2 = PluginRegistry::new();
        let mut a = manifest("a", "1.0.0");
        a.add_dependency(
            Dependency::new("b", Version::new(1, 0, 0)).unwrap_or_else(|_| panic!("dep")),
        )
        .unwrap_or_else(|_| panic!("add"));
        let mut b = manifest("b", "1.0.0");
        b.add_dependency(
            Dependency::new("c", Version::new(1, 0, 0)).unwrap_or_else(|_| panic!("dep")),
        )
        .unwrap_or_else(|_| panic!("add"));
        let mut c = manifest("c", "1.0.0");
        c.add_dependency(
            Dependency::new("a", Version::new(1, 0, 0)).unwrap_or_else(|_| panic!("dep")),
        )
        .unwrap_or_else(|_| panic!("add"));
        reg2.register_plugin(a).unwrap_or_else(|_| panic!("reg"));
        reg2.register_plugin(b).unwrap_or_else(|_| panic!("reg"));
        reg2.register_plugin(c).unwrap_or_else(|_| panic!("reg"));
        let err = reg2.resolve_load_order().unwrap_err();
        match err {
            PluginError::Cycle(path) => {
                assert!(path.len() >= 2);
                assert_eq!(path.first(), path.last());
            }
            _ => panic!("expected cycle"),
        }
    }

    #[test]
    fn version_parse_boundaries_and_benchmark_smoke() {
        assert_eq!(
            Version::parse("0.0.0").unwrap_or_else(|_| panic!("v")),
            Version::new(0, 0, 0)
        );
        assert_eq!(
            Version::parse("65535.65535.65535").unwrap_or_else(|_| panic!("v")),
            Version::new(u16::MAX, u16::MAX, u16::MAX)
        );
        assert!(Version::parse("65536.0.0").is_err());
        assert!(Version::parse("1.02.3").is_err());
        assert!(Version::parse("-1.0.0").is_err());

        let mut reg = PluginRegistry::new();
        reg.register_plugin(manifest("base", "1.0.0"))
            .unwrap_or_else(|_| panic!("reg"));
        for i in 0..32 {
            let mut m = manifest(&format!("p{i:02}"), "1.0.0");
            m.add_dependency(
                Dependency::new("base", Version::new(1, 0, 0)).unwrap_or_else(|_| panic!("dep")),
            )
            .unwrap_or_else(|_| panic!("add"));
            reg.register_plugin(m).unwrap_or_else(|_| panic!("reg"));
        }
        let mut checksum: u64 = 0;
        for _ in 0..200 {
            let order = reg
                .resolve_load_order()
                .unwrap_or_else(|_| panic!("resolve"));
            checksum = checksum.wrapping_add(order.len() as u64);
            checksum = checksum.wrapping_add(order[0].len() as u64);
        }
        assert_eq!(checksum, 200 * (33 + 4));
    }

    fn full_manifest() -> PluginManifest {
        let mut manifest = manifest("core.render", "1.2.3")
            .with_description("render core")
            .unwrap_or_else(|_| panic!("desc"));
        manifest
            .add_dependency(
                Dependency::new(
                    "core.math",
                    Version::parse("0.1.0").unwrap_or_else(|_| panic!("v")),
                )
                .unwrap_or_else(|_| panic!("dep")),
            )
            .unwrap_or_else(|_| panic!("add dep"));
        manifest
            .add_extension_point("render.pass")
            .unwrap_or_else(|_| panic!("ep"));
        manifest
            .add_extension_point("render.debug")
            .unwrap_or_else(|_| panic!("ep"));
        manifest
            .add_capability("gpu.shader")
            .unwrap_or_else(|_| panic!("cap"));
        manifest
            .add_capability("fs.read")
            .unwrap_or_else(|_| panic!("cap"));
        manifest
    }

    #[test]
    fn manifest_ogon_round_trip_is_canonical_and_strict() {
        let full = full_manifest();
        let first = full.to_ogon_string().unwrap_or_else(|_| panic!("ogon"));
        let second = full.to_ogon_string().unwrap_or_else(|_| panic!("ogon"));
        assert_eq!(first, second);
        assert!(first.contains("#!ogon version 1.0\n"));
        assert!(first.contains("#!format \"3tone.plugin.manifest\"\n"));
        assert!(first.contains("#!schema \"1\"\n"));
        assert!(first.contains("@PluginManifest \"manifest:core.render\" "));
        assert!(first.contains("dependencies=[{name=\"core.math\", version=\"0.1.0\"}]"));
        assert!(first.contains("extension_points=[\"render.debug\", \"render.pass\"]"));
        assert!(first.contains("capabilities=[\"fs.read\", \"gpu.shader\"]"));

        let parsed = PluginManifest::from_ogon_str(&first).unwrap_or_else(|_| panic!("from ogon"));
        assert_eq!(parsed, full);
        assert_eq!(
            parsed.to_ogon_string().unwrap_or_else(|_| panic!("ogon")),
            first
        );

        // Manifest with empty optional collections still round-trips.
        let empty = manifest("p", "1.0.0");
        let text = empty.to_ogon_string().unwrap_or_else(|_| panic!("ogon"));
        let parsed = PluginManifest::from_ogon_str(&text).unwrap_or_else(|_| panic!("parse"));
        assert_eq!(parsed, empty);
    }

    #[test]
    fn manifest_ogon_rejects_json_and_malformed_documents() {
        let manifest = full_manifest();
        let valid = manifest.to_ogon_string().unwrap_or_else(|_| panic!("ogon"));

        for bad in [
            "{\"schema\":1}",
            "[]",
            "   ",
            "",
            "#!ogon version 1.0\n#!format \"3tone.plugin.manifest\"\n#!schema \"1\"\n@PluginManifest manifest:core.render (name=\"core.render\")\n",
            &valid.replace("3tone.plugin.manifest", "3tone.other"),
            &valid.replace("#!schema \"1\"", "#!schema \"2\""),
            &valid.replace("#!ogon version 1.0\n", ""),
            &valid.replace("manifest:core.render", "manifest:other"),
            &valid.replace("version=\"1.2.3\"", "version=\"1\""),
        ] {
            let result = PluginManifest::from_ogon_str(bad);
            assert!(result.is_err(), "bad manifest OGON must fail: {bad}");
        }
        assert!(matches!(
            PluginManifest::from_ogon_str("{\"schema\":1}"),
            Err(PluginError::JsonNotAllowed)
        ));
        let oversized = " ".repeat(MAX_MANIFEST_OGON_BYTES + 1);
        assert!(matches!(
            PluginManifest::from_ogon_str(&oversized),
            Err(PluginError::LimitExceeded {
                what: "manifest_ogon_bytes",
                ..
            })
        ));
    }

    #[test]
    fn manifest_ogon_rejects_extra_content_and_attribute_types() {
        let metadata = "#!ogon version 1.0\n#!format \"3tone.plugin.manifest\"\n#!schema \"1\"\n";
        let cases = [
            format!("{metadata}@PluginManifest \"manifest:p\" (name=\"p\", version=\"1.0.0\", description=\"\", dependencies=[], extension_points=[], capabilities=[], extra=1)\n"),
            format!("{metadata}@PluginManifest \"manifest:p\" (name=\"p\", version=\"1.0.0\", description=\"\", dependencies=[], extension_points=[])\n"),
            format!("{metadata}@PluginManifest \"manifest:p\" (name=\"p\", version=\"1.0.0\", description=\"\", dependencies=[{{}}], extension_points=[], capabilities=[])\n"),
            format!("{metadata}@PluginManifest \"manifest:p\" (name=\"p\", version=\"1.0.0\", description=\"\", dependencies=[], extension_points=[1], capabilities=[])\n"),
            format!("{metadata}@PluginManifest \"manifest:p\" (name=\"p\", version=\"1.0.0\", description=\"\", dependencies=[], extension_points=[], capabilities=[false])\n"),
            format!("{metadata}@Other manifest:p (name=\"p\", version=\"1.0.0\", description=\"\", dependencies=[], extension_points=[], capabilities=[])\n"),
            format!("{metadata}@PluginManifest \"manifest:p\" [tag] (name=\"p\", version=\"1.0.0\", description=\"\", dependencies=[], extension_points=[], capabilities=[])\n"),
            format!("{metadata}#!author \"someone\"\n@PluginManifest \"manifest:p\" (name=\"p\", version=\"1.0.0\", description=\"\", dependencies=[], extension_points=[], capabilities=[])\n"),
        ];
        for case in cases {
            assert!(
                PluginManifest::from_ogon_str(&case).is_err(),
                "case must be rejected: {case}"
            );
        }
        // Duplicate dependency/capability/extension point in arrays is rejected.
        let dup_dep = format!("{metadata}@PluginManifest \"manifest:p\" (name=\"p\", version=\"1.0.0\", description=\"\", dependencies=[{{name=\"d\", version=\"1.0.0\"}}, {{name=\"d\", version=\"1.0.0\"}}], extension_points=[], capabilities=[])\n");
        match PluginManifest::from_ogon_str(&dup_dep) {
            Err(PluginError::InvalidManifest(_)) => {}
            other => panic!("expected duplicate dependency error, got {other:?}"),
        }
        let dup_cap = format!("{metadata}@PluginManifest \"manifest:p\" (name=\"p\", version=\"1.0.0\", description=\"\", dependencies=[], extension_points=[], capabilities=[\"a\", \"a\"])\n");
        assert!(matches!(
            PluginManifest::from_ogon_str(&dup_cap),
            Err(PluginError::InvalidManifest(_))
        ));
        // Invalid dependency version and invalid capability names are typed errors.
        let bad_version = format!("{metadata}@PluginManifest \"manifest:p\" (name=\"p\", version=\"1.0.0\", description=\"\", dependencies=[{{name=\"d\", version=\"1\"}}], extension_points=[], capabilities=[])\n");
        assert!(matches!(
            PluginManifest::from_ogon_str(&bad_version),
            Err(PluginError::InvalidVersion(_))
        ));
        let bad_cap = format!("{metadata}@PluginManifest \"manifest:p\" (name=\"p\", version=\"1.0.0\", description=\"\", dependencies=[], extension_points=[], capabilities=[\"9bad\"])\n");
        assert!(matches!(
            PluginManifest::from_ogon_str(&bad_cap),
            Err(PluginError::InvalidName(_))
        ));
    }

    #[test]
    fn manifest_capabilities_validate_and_round_trip_json() {
        let full = full_manifest();
        let json = full.to_json_string().unwrap_or_else(|_| panic!("json"));
        assert!(json.contains("\"capabilities\":[\"fs.read\",\"gpu.shader\"]"));
        let parsed = PluginManifest::from_json_str(&json).unwrap_or_else(|_| panic!("parse"));
        assert_eq!(parsed, full);

        let legacy = r#"{"schema":1,"name":"p","version":"1.0.0","description":"","dependencies":[],"extension_points":[]}"#;
        let parsed = PluginManifest::from_json_str(legacy).unwrap_or_else(|_| panic!("legacy"));
        assert!(parsed.capabilities.is_empty());

        let mut limited = manifest("p", "1.0.0");
        for i in 0..MAX_CAPABILITIES {
            limited
                .add_capability(format!("cap_{i}"))
                .unwrap_or_else(|_| panic!("cap"));
        }
        assert!(matches!(
            limited.add_capability("cap_over"),
            Err(PluginError::LimitExceeded {
                what: "capabilities",
                ..
            })
        ));
        assert!(matches!(
            limited.add_capability("9bad"),
            Err(PluginError::InvalidName(_))
        ));
        let mut single = manifest("p", "1.0.0");
        single
            .add_capability("cap_0")
            .unwrap_or_else(|_| panic!("cap"));
        assert!(matches!(
            single.add_capability("cap_0"),
            Err(PluginError::InvalidManifest(_))
        ));
    }
}
