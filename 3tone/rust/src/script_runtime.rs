//! Sandboxed script/plugin runtime on top of [`crate::dsl`], [`crate::extension`]
//! and [`crate::plugin`].
//!
//! The runtime is an additive production layer (zero dependencies, safe Rust):
//!
//! * Scripts are closed DSL programs (`create`/`connect`/`set`/`run`/`output`).
//!   The DSL has no input variables and no host I/O; consequently `invoke` /
//!   `run_script` accept only `None`, `null`, or an empty JSON object as input.
//!   Any non-empty input is rejected with [`ScriptRuntimeError::UnsupportedOp`]
//!   instead of being silently ignored.
//! * A script's typed result is [`ScriptOutcome`]: the DSL `output` map
//!   (`"alias.port"` -> [`crate::Value`]) plus the number of executed DSL
//!   statements. `ScriptOutcome::to_json_value` returns a deterministic JSON
//!   object `{"plugin", "script", "steps", "outputs"}` using the canonical
//!   tagged [`crate::Value`] JSON encoding.
//! * Every execution is bounded by [`ScriptLimits`] (source size, statement
//!   steps, cooperative wall-clock checkpoints, deterministic memory estimate,
//!   output count and serialized output bytes) and by the per-entry
//!   [`ScriptEntry::max_steps`] cap. One DSL statement counts as one step.
//! * Capabilities declared by a manifest are metadata. A script may only
//!   require capabilities that its manifest declares, and the host must grant
//!   them through [`ScriptRuntime::grant_capability`] before the script runs;
//!   otherwise execution fails with [`ScriptRuntimeError::PermissionDenied`].
//! * Scripts whose [`ScriptEntry::entry_point`] is set are registered as
//!   deterministic [`PluginRegistry`] handlers. Multiple scripts of one plugin
//!   cannot target the same entry point, so registration never silently
//!   replaces a handler. Errors thrown by one handler never corrupt registry
//!   state and are isolated per plugin by [`ScriptRuntime::invoke_extension_point`].
//! * [`ScriptPlugin`] and full [`ScriptRuntime`] snapshots have strict canonical
//!   OGON codecs (`3tone.plugin.bundle` schema `"1"`). JSON input is rejected,
//!   unknown fields/nodes are rejected, and round-trips are deterministic.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::str::FromStr;
use std::sync::{Arc, RwLock};

use crate::dsl::{self, DslError, DslProgram, Statement};
use crate::execution::{ExecutionClock, SystemClock, MAX_WALL_BUDGET_NANOS};
use crate::factory::NodeFactory;
use crate::json::{self, Value as JsonValue};
use crate::ogon::{
    OgonDocument, OgonError, OgonLimits, OgonMetadata, OgonNode, OgonParseOptions, OgonValue,
    OGON_VERSION,
};
use crate::plugin::{
    manifest_from_ogon_node, manifest_ogon_node, validate_name, PluginError, PluginManifest,
    PluginRegistry, MANIFEST_OGON_NODE_TYPE,
};
use crate::Value;

/// Maximum script name length in bytes (same identifier rules as plugin names).
pub const MAX_SCRIPT_NAME_LEN: usize = 64;
/// Maximum number of scripts stored in one script plugin.
pub const MAX_SCRIPTS_PER_PLUGIN: usize = 64;
/// Maximum accepted source size of one script in bytes.
pub const MAX_SCRIPT_SOURCE_BYTES: usize = 64 * 1024;
/// Maximum total script source size of one plugin in bytes.
pub const MAX_PLUGIN_SOURCE_BYTES: usize = 512 * 1024;
/// Maximum number of capabilities declared by one script entry.
pub const MAX_SCRIPT_CAPABILITIES: usize = 32;
/// Maximum number of capabilities the host may grant at once.
pub const MAX_GRANTED_CAPABILITIES: usize = 128;
/// Maximum statement-step budget accepted by the runtime and script entries.
///
/// This matches [`dsl::MAX_DSL_STATEMENTS`], the parser's own statement limit.
pub const MAX_SCRIPT_STEPS: u64 = 16_384;
/// Default statement-step budget per execution.
pub const DEFAULT_SCRIPT_MAX_STEPS: u64 = 4_096;
/// Default deterministic memory estimate budget in bytes.
pub const DEFAULT_SCRIPT_MEMORY_BYTES: usize = 2 * 1024 * 1024;
/// Upper bound for configured memory estimate budgets.
pub const MAX_SCRIPT_MEMORY_BYTES_LIMIT: usize = 16 * 1024 * 1024;
/// Default maximum number of output values per script run.
pub const DEFAULT_SCRIPT_OUTPUT_VALUES: usize = 256;
/// Upper bound for configured output value count limits.
pub const MAX_SCRIPT_OUTPUT_VALUES_LIMIT: usize = 4_096;
/// Default maximum serialized output JSON size in bytes.
pub const DEFAULT_SCRIPT_OUTPUT_BYTES: usize = 64 * 1024;
/// Upper bound for configured output byte limits.
pub const MAX_SCRIPT_OUTPUT_BYTES_LIMIT: usize = 1024 * 1024;
/// Default cooperative wall-clock budget in nanoseconds (1 second).
pub const DEFAULT_SCRIPT_WALL_NANOS: u64 = 1_000_000_000;
/// Canonical OGON format identifier for script plugin/runtime bundles.
pub const BUNDLE_OGON_FORMAT: &str = "3tone.plugin.bundle";
/// Canonical OGON schema identifier for script plugin/runtime bundles.
pub const BUNDLE_OGON_SCHEMA: &str = "1";
/// Maximum accepted OGON bundle source size in bytes.
pub const MAX_BUNDLE_OGON_BYTES: usize = 2 * 1024 * 1024;

const SCRIPT_OGON_NODE_TYPE: &str = "ScriptEntry";
const SCRIPT_OGON_NODE_PREFIX: &str = "script:";
const SCRIPT_NODE_KEYS: [&str; 6] = [
    "name",
    "plugin",
    "source",
    "entry_point",
    "max_steps",
    "capabilities",
];

// Deterministic memory estimate model. The estimate is intentionally explicit,
// conservative, and independent of allocator behavior so the same script always
// produces the same accounting on every platform.
const STATEMENT_OVERHEAD_BYTES: usize = 160;
const GRAPH_NODE_OVERHEAD_BYTES: usize = 256;
const GRAPH_EDGE_OVERHEAD_BYTES: usize = 64;
const OUTPUT_OVERHEAD_BYTES: usize = 64;
const VALUE_INLINE_BYTES: usize = 32;

/// Qualified script identifier (`plugin` + script name).
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ScriptId {
    plugin: String,
    name: String,
}

impl ScriptId {
    /// Create a validated qualified script id.
    pub fn new(
        plugin: impl Into<String>,
        name: impl Into<String>,
    ) -> Result<Self, ScriptRuntimeError> {
        let plugin = plugin.into();
        let name = name.into();
        let label = format!("{plugin}/{name}");
        validate_identifier(&plugin, "script plugin name").map_err(|message| {
            ScriptRuntimeError::InvalidScript {
                script: label.clone(),
                message,
            }
        })?;
        validate_identifier(&name, "script name").map_err(|message| {
            ScriptRuntimeError::InvalidScript {
                script: label,
                message,
            }
        })?;
        Ok(Self { plugin, name })
    }

    /// Owning plugin name.
    pub fn plugin(&self) -> &str {
        &self.plugin
    }

    /// Script name inside the plugin.
    pub fn name(&self) -> &str {
        &self.name
    }
}

impl fmt::Display for ScriptId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.plugin, self.name)
    }
}

impl FromStr for ScriptId {
    type Err = ScriptRuntimeError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let Some((plugin, name)) = text.split_once('/') else {
            return Err(ScriptRuntimeError::InvalidScript {
                script: text.to_owned(),
                message: "qualified script id must have the form 'plugin/script'".to_owned(),
            });
        };
        Self::new(plugin, name)
    }
}

/// One validated DSL script entry.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScriptEntry {
    /// Unique script name inside the owning plugin.
    pub name: String,
    /// DSL source text.
    pub source: String,
    /// Optional extension point handled by this script.
    pub entry_point: Option<String>,
    /// Optional per-script statement-step cap (must be `1..=MAX_SCRIPT_STEPS`).
    pub max_steps: Option<u64>,
    /// Capabilities required to execute this script (sorted for new entries).
    pub capabilities: Vec<String>,
}

impl ScriptEntry {
    /// Create a validated script entry with no entry point, step cap, or capabilities.
    pub fn new(
        name: impl Into<String>,
        source: impl Into<String>,
    ) -> Result<Self, ScriptRuntimeError> {
        let entry = Self {
            name: name.into(),
            source: source.into(),
            entry_point: None,
            max_steps: None,
            capabilities: Vec::new(),
        };
        entry.validate()?;
        Ok(entry)
    }

    /// Set the extension point implemented by this script.
    pub fn with_entry_point(
        mut self,
        entry_point: impl Into<String>,
    ) -> Result<Self, ScriptRuntimeError> {
        let entry_point = entry_point.into();
        validate_identifier(&entry_point, "entry point").map_err(|message| {
            ScriptRuntimeError::InvalidScript {
                script: self.name.clone(),
                message,
            }
        })?;
        self.entry_point = Some(entry_point);
        self.validate()?;
        Ok(self)
    }

    /// Set a per-script statement-step cap.
    pub fn with_max_steps(mut self, max_steps: u64) -> Result<Self, ScriptRuntimeError> {
        if max_steps == 0 || max_steps > MAX_SCRIPT_STEPS {
            return Err(ScriptRuntimeError::InvalidScript {
                script: self.name.clone(),
                message: format!("max_steps must be in 1..={MAX_SCRIPT_STEPS}"),
            });
        }
        self.max_steps = Some(max_steps);
        self.validate()?;
        Ok(self)
    }

    /// Add a capability required by this script, keeping the list sorted.
    pub fn with_capability(
        mut self,
        capability: impl Into<String>,
    ) -> Result<Self, ScriptRuntimeError> {
        let capability = capability.into();
        validate_identifier(&capability, "capability").map_err(|message| {
            ScriptRuntimeError::InvalidScript {
                script: self.name.clone(),
                message,
            }
        })?;
        if self
            .capabilities
            .iter()
            .any(|existing| existing == &capability)
        {
            return Err(invalid_script(
                &self.name,
                format!("duplicate capability '{capability}'"),
            ));
        }
        if self.capabilities.len() >= MAX_SCRIPT_CAPABILITIES {
            return Err(ScriptRuntimeError::LimitExceeded {
                script: self.name.clone(),
                what: "script_capabilities",
                actual: usize_to_u64(self.capabilities.len().saturating_add(1)),
                limit: usize_to_u64(MAX_SCRIPT_CAPABILITIES),
            });
        }
        self.capabilities.push(capability);
        self.capabilities.sort();
        self.validate()?;
        Ok(self)
    }

    /// Validate the entry name, source size/non-emptiness, entry point, step cap, and capabilities.
    pub fn validate(&self) -> Result<(), ScriptRuntimeError> {
        validate_identifier(&self.name, "script name")
            .map_err(|message| invalid_script(&self.name, message))?;
        if self.source.trim().is_empty() {
            return Err(invalid_script(&self.name, "script source is empty"));
        }
        if self.source.len() > MAX_SCRIPT_SOURCE_BYTES {
            return Err(ScriptRuntimeError::LimitExceeded {
                script: self.name.clone(),
                what: "source_bytes",
                actual: usize_to_u64(self.source.len()),
                limit: usize_to_u64(MAX_SCRIPT_SOURCE_BYTES),
            });
        }
        if let Some(entry_point) = &self.entry_point {
            validate_identifier(entry_point, "entry point")
                .map_err(|message| invalid_script(&self.name, message))?;
        }
        if let Some(max_steps) = self.max_steps {
            if max_steps == 0 || max_steps > MAX_SCRIPT_STEPS {
                return Err(invalid_script(
                    &self.name,
                    format!("max_steps must be in 1..={MAX_SCRIPT_STEPS}"),
                ));
            }
        }
        if self.capabilities.len() > MAX_SCRIPT_CAPABILITIES {
            return Err(ScriptRuntimeError::LimitExceeded {
                script: self.name.clone(),
                what: "script_capabilities",
                actual: usize_to_u64(self.capabilities.len()),
                limit: usize_to_u64(MAX_SCRIPT_CAPABILITIES),
            });
        }
        let mut seen = BTreeSet::new();
        for capability in &self.capabilities {
            validate_identifier(capability, "capability")
                .map_err(|message| invalid_script(&self.name, message))?;
            if !seen.insert(capability.as_str()) {
                return Err(invalid_script(
                    &self.name,
                    format!("duplicate capability '{capability}'"),
                ));
            }
        }
        Ok(())
    }
}

/// Script plugin bundle: one manifest plus its deterministic script table.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScriptPlugin {
    /// Plugin manifest declaring extension points and capabilities.
    pub manifest: PluginManifest,
    /// Scripts keyed by script name in sorted deterministic order.
    pub scripts: BTreeMap<String, ScriptEntry>,
}

impl ScriptPlugin {
    /// Create an empty script plugin for a manifest.
    pub fn new(manifest: PluginManifest) -> Self {
        Self {
            manifest,
            scripts: BTreeMap::new(),
        }
    }

    /// Validate and add one script entry, keeping the table sorted by name.
    pub fn add_script(&mut self, mut entry: ScriptEntry) -> Result<(), ScriptRuntimeError> {
        entry.validate()?;
        if self.scripts.contains_key(&entry.name) {
            return Err(invalid_script(
                &entry.name,
                format!("duplicate script '{}'", entry.name),
            ));
        }
        if self.scripts.len() >= MAX_SCRIPTS_PER_PLUGIN {
            return Err(ScriptRuntimeError::LimitExceeded {
                script: entry.name.clone(),
                what: "scripts_per_plugin",
                actual: usize_to_u64(self.scripts.len().saturating_add(1)),
                limit: usize_to_u64(MAX_SCRIPTS_PER_PLUGIN),
            });
        }
        let mut total = entry.source.len();
        for existing in self.scripts.values() {
            total = total.saturating_add(existing.source.len());
        }
        if total > MAX_PLUGIN_SOURCE_BYTES {
            return Err(ScriptRuntimeError::LimitExceeded {
                script: entry.name.clone(),
                what: "plugin_source_bytes",
                actual: usize_to_u64(total),
                limit: usize_to_u64(MAX_PLUGIN_SOURCE_BYTES),
            });
        }
        entry.capabilities.sort();
        self.scripts.insert(entry.name.clone(), entry);
        Ok(())
    }

    /// Serialize to a canonical schema-1 `3tone.plugin.bundle` OGON document.
    pub fn to_ogon_document(&self) -> Result<OgonDocument, ScriptRuntimeError> {
        self.validate()?;
        let mut document = OgonDocument::new();
        document.metadata = bundle_ogon_metadata();
        let manifest_node = manifest_ogon_node(&self.manifest)
            .map_err(|error| ScriptRuntimeError::InvalidManifest(error.to_string()))?;
        document.graph.add_node(manifest_node)?;
        for entry in self.scripts.values() {
            document
                .graph
                .add_node(script_ogon_node(&self.manifest.name, entry)?)?;
        }
        Ok(document)
    }

    /// Serialize to a canonical deterministic OGON bundle string.
    pub fn to_ogon_string(&self) -> Result<String, ScriptRuntimeError> {
        let document = self.to_ogon_document()?;
        let text = document.to_ogon()?;
        if text.len() > MAX_BUNDLE_OGON_BYTES {
            return Err(ScriptRuntimeError::LimitExceeded {
                script: self.manifest.name.clone(),
                what: "bundle_ogon_bytes",
                actual: usize_to_u64(text.len()),
                limit: usize_to_u64(MAX_BUNDLE_OGON_BYTES),
            });
        }
        Ok(text)
    }

    /// Parse a strict `3tone.plugin.bundle` OGON document containing exactly one plugin.
    pub fn from_ogon_document(document: &OgonDocument) -> Result<Self, ScriptRuntimeError> {
        let plugins = plugins_from_bundle_document(document)?;
        if plugins.len() != 1 {
            return Err(ScriptRuntimeError::InvalidOgon(format!(
                "script plugin bundle must contain exactly one plugin manifest, got {}",
                plugins.len()
            )));
        }
        let mut plugins = plugins.into_values();
        plugins.next().ok_or_else(|| {
            ScriptRuntimeError::InvalidOgon(
                "script plugin bundle must contain exactly one plugin manifest".to_owned(),
            )
        })
    }

    /// Parse a strict OGON bundle string containing exactly one plugin.
    pub fn from_ogon_str(text: &str) -> Result<Self, ScriptRuntimeError> {
        let document = parse_bundle_document(text)?;
        Self::from_ogon_document(&document)
    }

    /// Validate manifest, script entries, entry-point declarations/uniqueness, and capabilities.
    pub fn validate(&self) -> Result<(), ScriptRuntimeError> {
        self.manifest.validate().map_err(|error| match error {
            PluginError::Ogon(ogon) => ScriptRuntimeError::Ogon(ogon),
            PluginError::JsonNotAllowed => ScriptRuntimeError::JsonNotAllowed,
            PluginError::InvalidOgon(message) => ScriptRuntimeError::InvalidOgon(message),
            other => ScriptRuntimeError::InvalidManifest(other.to_string()),
        })?;
        if self.scripts.len() > MAX_SCRIPTS_PER_PLUGIN {
            return Err(ScriptRuntimeError::LimitExceeded {
                script: self.manifest.name.clone(),
                what: "scripts_per_plugin",
                actual: usize_to_u64(self.scripts.len()),
                limit: usize_to_u64(MAX_SCRIPTS_PER_PLUGIN),
            });
        }
        let mut total_source = 0usize;
        let mut entry_points = BTreeSet::new();
        for (key, entry) in &self.scripts {
            if key != &entry.name {
                return Err(invalid_script(
                    key,
                    format!(
                        "script table key '{key}' does not match entry name '{}'",
                        entry.name
                    ),
                ));
            }
            entry.validate()?;
            if let Some(entry_point) = &entry.entry_point {
                if !self
                    .manifest
                    .extension_points
                    .iter()
                    .any(|point| point == entry_point)
                {
                    return Err(invalid_script(
                        &entry.name,
                        format!(
                            "entry point '{entry_point}' is not declared by plugin '{}'",
                            self.manifest.name
                        ),
                    ));
                }
                if !entry_points.insert(entry_point.as_str()) {
                    return Err(invalid_script(
                        &entry.name,
                        format!("duplicate entry point handler '{entry_point}'"),
                    ));
                }
            }
            for capability in &entry.capabilities {
                if !self
                    .manifest
                    .capabilities
                    .iter()
                    .any(|declared| declared == capability)
                {
                    return Err(invalid_script(
                        &entry.name,
                        format!(
                            "capability '{capability}' is not declared by plugin '{}'",
                            self.manifest.name
                        ),
                    ));
                }
            }
            total_source = total_source.saturating_add(entry.source.len());
        }
        if total_source > MAX_PLUGIN_SOURCE_BYTES {
            return Err(ScriptRuntimeError::LimitExceeded {
                script: self.manifest.name.clone(),
                what: "plugin_source_bytes",
                actual: usize_to_u64(total_source),
                limit: usize_to_u64(MAX_PLUGIN_SOURCE_BYTES),
            });
        }
        Ok(())
    }
}

/// Deterministic sandbox limits applied to every script execution.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScriptLimits {
    /// Maximum script source size in bytes (`1..=MAX_SCRIPT_SOURCE_BYTES`).
    pub max_source_bytes: usize,
    /// Maximum DSL statement steps (`1..=MAX_SCRIPT_STEPS`).
    pub max_steps: u64,
    /// Cooperative wall-clock budget in nanoseconds (`None` = unlimited).
    pub max_wall_nanos: Option<u64>,
    /// Deterministic memory estimate budget in bytes.
    pub max_memory_bytes: usize,
    /// Maximum number of output values per execution.
    pub max_output_values: usize,
    /// Maximum serialized output JSON size in bytes.
    pub max_output_bytes: usize,
}

impl Default for ScriptLimits {
    fn default() -> Self {
        Self {
            max_source_bytes: MAX_SCRIPT_SOURCE_BYTES,
            max_steps: DEFAULT_SCRIPT_MAX_STEPS,
            max_wall_nanos: Some(DEFAULT_SCRIPT_WALL_NANOS),
            max_memory_bytes: DEFAULT_SCRIPT_MEMORY_BYTES,
            max_output_values: DEFAULT_SCRIPT_OUTPUT_VALUES,
            max_output_bytes: DEFAULT_SCRIPT_OUTPUT_BYTES,
        }
    }
}

impl ScriptLimits {
    /// Validate all configured limits against their documented bounds.
    pub fn validate(&self) -> Result<(), ScriptRuntimeError> {
        if self.max_source_bytes == 0 || self.max_source_bytes > MAX_SCRIPT_SOURCE_BYTES {
            return Err(ScriptRuntimeError::InvalidLimits(format!(
                "max_source_bytes must be in 1..={MAX_SCRIPT_SOURCE_BYTES}"
            )));
        }
        if self.max_steps == 0 || self.max_steps > MAX_SCRIPT_STEPS {
            return Err(ScriptRuntimeError::InvalidLimits(format!(
                "max_steps must be in 1..={MAX_SCRIPT_STEPS}"
            )));
        }
        if let Some(limit) = self.max_wall_nanos {
            if limit > MAX_WALL_BUDGET_NANOS {
                return Err(ScriptRuntimeError::InvalidLimits(format!(
                    "max_wall_nanos must not exceed {MAX_WALL_BUDGET_NANOS}"
                )));
            }
        }
        if self.max_memory_bytes == 0 || self.max_memory_bytes > MAX_SCRIPT_MEMORY_BYTES_LIMIT {
            return Err(ScriptRuntimeError::InvalidLimits(format!(
                "max_memory_bytes must be in 1..={MAX_SCRIPT_MEMORY_BYTES_LIMIT}"
            )));
        }
        if self.max_output_values == 0 || self.max_output_values > MAX_SCRIPT_OUTPUT_VALUES_LIMIT {
            return Err(ScriptRuntimeError::InvalidLimits(format!(
                "max_output_values must be in 1..={MAX_SCRIPT_OUTPUT_VALUES_LIMIT}"
            )));
        }
        if self.max_output_bytes == 0 || self.max_output_bytes > MAX_SCRIPT_OUTPUT_BYTES_LIMIT {
            return Err(ScriptRuntimeError::InvalidLimits(format!(
                "max_output_bytes must be in 1..={MAX_SCRIPT_OUTPUT_BYTES_LIMIT}"
            )));
        }
        Ok(())
    }
}

/// Typed script runtime errors with `Display` and `Error` implementations.
#[derive(Clone, Debug, PartialEq)]
pub enum ScriptRuntimeError {
    /// Plugin is not registered in the runtime.
    UnknownPlugin(String),
    /// Handler or entry point is not provided by the plugin.
    UnknownHandler {
        /// Plugin name.
        plugin: String,
        /// Requested handler name.
        handler: String,
    },
    /// Script name is not present in the plugin.
    UnknownScript {
        /// Plugin name.
        plugin: String,
        /// Requested script name.
        script: String,
    },
    /// Extension point is not registered.
    UnknownExtensionPoint(String),
    /// Manifest failed validation.
    InvalidManifest(String),
    /// Script entry or script plugin content is invalid.
    InvalidScript {
        /// Script name or qualified script label.
        script: String,
        /// Human-readable reason.
        message: String,
    },
    /// Runtime limits configuration is invalid.
    InvalidLimits(String),
    /// OGON bundle document structure or metadata is invalid.
    InvalidOgon(String),
    /// Script requires a capability the host has not granted.
    PermissionDenied {
        /// Plugin name.
        plugin: String,
        /// Script name.
        script: String,
        /// Missing capability.
        capability: String,
    },
    /// DSL parse/syntax failure.
    Parse {
        /// Qualified script label.
        script: String,
        /// Underlying DSL error.
        error: DslError,
    },
    /// A configured script or DSL resource limit was exceeded.
    LimitExceeded {
        /// Qualified script label or runtime/bundle label.
        script: String,
        /// Limited resource name.
        what: &'static str,
        /// Observed value.
        actual: u64,
        /// Configured maximum value.
        limit: u64,
    },
    /// DSL graph build/execution or output encoding failed.
    Execution {
        /// Qualified script label.
        script: String,
        /// Human-readable message.
        message: String,
    },
    /// Requested operation is unsupported by the closed DSL sandbox.
    UnsupportedOp(String),
    /// OGON parse or write failure.
    Ogon(OgonError),
    /// JSON input was supplied where strict OGON was required.
    JsonNotAllowed,
    /// Underlying plugin registry/manifest error.
    Plugin(PluginError),
    /// Invalid capability name.
    InvalidCapability(String),
}

impl fmt::Display for ScriptRuntimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownPlugin(plugin) => write!(f, "unknown plugin '{plugin}'"),
            Self::UnknownHandler { plugin, handler } => {
                write!(f, "unknown handler '{handler}' for plugin '{plugin}'")
            }
            Self::UnknownScript { plugin, script } => {
                write!(f, "unknown script '{script}' for plugin '{plugin}'")
            }
            Self::UnknownExtensionPoint(point) => {
                write!(f, "unknown extension point '{point}'")
            }
            Self::InvalidManifest(message) => write!(f, "invalid plugin manifest: {message}"),
            Self::InvalidScript { script, message } => {
                write!(f, "invalid script '{script}': {message}")
            }
            Self::InvalidLimits(message) => write!(f, "invalid script limits: {message}"),
            Self::InvalidOgon(message) => write!(f, "invalid script OGON bundle: {message}"),
            Self::PermissionDenied {
                plugin,
                script,
                capability,
            } => write!(
                f,
                "script '{plugin}/{script}' requires ungranted capability '{capability}'"
            ),
            Self::Parse { script, error } => write!(f, "script '{script}' parse error: {error}"),
            Self::LimitExceeded {
                script,
                what,
                actual,
                limit,
            } => write!(
                f,
                "script '{script}' limit exceeded: {what} is {actual}, limit is {limit}"
            ),
            Self::Execution { script, message } => {
                write!(f, "script '{script}' execution failed: {message}")
            }
            Self::UnsupportedOp(message) => write!(f, "unsupported script operation: {message}"),
            Self::Ogon(error) => write!(f, "script OGON error: {error}"),
            Self::JsonNotAllowed => f.write_str("script bundle OGON accepts OGON text, not JSON"),
            Self::Plugin(error) => write!(f, "script plugin error: {error}"),
            Self::InvalidCapability(capability) => {
                write!(f, "invalid script capability '{capability}'")
            }
        }
    }
}

impl std::error::Error for ScriptRuntimeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Parse { error, .. } => Some(error),
            Self::Ogon(error) => Some(error),
            Self::Plugin(error) => Some(error),
            _ => None,
        }
    }
}

impl From<PluginError> for ScriptRuntimeError {
    fn from(error: PluginError) -> Self {
        match error {
            PluginError::Ogon(ogon) => Self::Ogon(ogon),
            PluginError::JsonNotAllowed => Self::JsonNotAllowed,
            PluginError::InvalidOgon(message) => Self::InvalidOgon(message),
            other => Self::Plugin(other),
        }
    }
}

impl From<OgonError> for ScriptRuntimeError {
    fn from(error: OgonError) -> Self {
        Self::Ogon(error)
    }
}

/// Typed result of one script execution.
#[derive(Clone, Debug, PartialEq)]
pub struct ScriptOutcome {
    /// Owning plugin name.
    pub plugin: String,
    /// Script name.
    pub script: String,
    /// Number of DSL statements executed (one statement = one step).
    pub steps: u64,
    /// DSL output values keyed by `"alias.port"` in sorted deterministic order.
    pub outputs: BTreeMap<String, Value>,
}

impl ScriptOutcome {
    /// Look up one DSL output by `"alias.port"`.
    pub fn output(&self, key: &str) -> Option<&Value> {
        self.outputs.get(key)
    }

    /// Encode the outcome as deterministic tagged JSON.
    ///
    /// Shape: `{"plugin": "...", "script": "...", "steps": N, "outputs": {...}}`,
    /// where every output value uses [`Value::to_json_value`].
    pub fn to_json_value(&self) -> Result<JsonValue, ScriptRuntimeError> {
        let label = format!("{}/{}", self.plugin, self.script);
        let mut outputs = JsonValue::object();
        for (name, value) in &self.outputs {
            let encoded = value
                .to_json_value()
                .map_err(|error| ScriptRuntimeError::Execution {
                    script: label.clone(),
                    message: format!("output '{name}' cannot be encoded as JSON: {error}"),
                })?;
            outputs.insert(name.clone(), encoded).map_err(|error| {
                ScriptRuntimeError::Execution {
                    script: label.clone(),
                    message: format!("failed to encode output '{name}': {error}"),
                }
            })?;
        }
        let mut root = JsonValue::object();
        root.insert("plugin", JsonValue::String(self.plugin.clone()))
            .map_err(|error| ScriptRuntimeError::Execution {
                script: label.clone(),
                message: format!("failed to encode outcome plugin: {error}"),
            })?;
        root.insert("script", JsonValue::String(self.script.clone()))
            .map_err(|error| ScriptRuntimeError::Execution {
                script: label.clone(),
                message: format!("failed to encode outcome script: {error}"),
            })?;
        let steps = JsonValue::number(self.steps as f64).map_err(|error| {
            ScriptRuntimeError::Execution {
                script: label.clone(),
                message: format!("failed to encode outcome steps: {error}"),
            }
        })?;
        root.insert("steps", steps)
            .map_err(|error| ScriptRuntimeError::Execution {
                script: label.clone(),
                message: format!("failed to encode outcome steps: {error}"),
            })?;
        root.insert("outputs", outputs)
            .map_err(|error| ScriptRuntimeError::Execution {
                script: label,
                message: format!("failed to encode outcome outputs: {error}"),
            })?;
        Ok(root)
    }

    /// Encode the outcome as a canonical deterministic JSON string.
    pub fn to_json_string(&self) -> Result<String, ScriptRuntimeError> {
        let value = self.to_json_value()?;
        json::to_string(&value).map_err(|error| ScriptRuntimeError::Execution {
            script: format!("{}/{}", self.plugin, self.script),
            message: format!("failed to encode outcome JSON: {error}"),
        })
    }
}

/// Sandboxed script/plugin runtime owning the manifest registry, scripts, limits, and capabilities.
pub struct ScriptRuntime {
    registry: PluginRegistry,
    plugins: BTreeMap<String, ScriptPlugin>,
    limits: ScriptLimits,
    granted_capabilities: Arc<RwLock<BTreeSet<String>>>,
    clock: Arc<RwLock<Arc<dyn ExecutionClock>>>,
}

/// Result of one handler in deterministic extension-point dispatch.
pub type ScriptHandlerResult = Result<ScriptOutcome, ScriptRuntimeError>;

impl fmt::Debug for ScriptRuntime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScriptRuntime")
            .field("registry", &self.registry)
            .field("plugins", &self.plugins)
            .field("limits", &self.limits)
            .field("granted_capabilities", &self.granted_capabilities)
            .field("clock", &self.clock)
            .finish()
    }
}

impl Default for ScriptRuntime {
    fn default() -> Self {
        Self::new()
    }
}

impl ScriptRuntime {
    /// Create an empty runtime with default limits and a monotonic system clock.
    pub fn new() -> Self {
        Self {
            registry: PluginRegistry::new(),
            plugins: BTreeMap::new(),
            limits: ScriptLimits::default(),
            granted_capabilities: Arc::new(RwLock::new(BTreeSet::new())),
            clock: Arc::new(RwLock::new(Arc::new(SystemClock::new()))),
        }
    }

    /// Create an empty runtime with validated explicit limits.
    pub fn with_limits(limits: ScriptLimits) -> Result<Self, ScriptRuntimeError> {
        limits.validate()?;
        let mut runtime = Self::new();
        runtime.limits = limits;
        Ok(runtime)
    }

    /// Apply validated sandbox limits to an existing runtime.
    pub fn with_configured_limits(
        mut self,
        limits: ScriptLimits,
    ) -> Result<Self, ScriptRuntimeError> {
        limits.validate()?;
        self.limits = limits;
        Ok(self)
    }

    /// Replace the clock used for cooperative wall-time checkpoints.
    ///
    /// The clock is shared by all direct executions and registered registry
    /// handlers, including handlers restored from an OGON bundle.
    #[must_use]
    pub fn with_clock(self, clock: Arc<dyn ExecutionClock>) -> Self {
        match self.clock.write() {
            Ok(mut guard) => *guard = clock,
            Err(poisoned) => *poisoned.into_inner() = clock,
        }
        self
    }

    /// Configured deterministic sandbox limits.
    pub fn limits(&self) -> &ScriptLimits {
        &self.limits
    }

    /// Borrow the underlying deterministic plugin registry.
    pub fn registry(&self) -> &PluginRegistry {
        &self.registry
    }

    /// Borrow a registered script plugin bundle.
    pub fn script_plugin(&self, name: &str) -> Option<&ScriptPlugin> {
        self.plugins.get(name)
    }

    /// Borrow a registered manifest.
    pub fn manifest(&self, name: &str) -> Option<&PluginManifest> {
        self.registry.manifest(name)
    }

    /// Return registered plugin names in deterministic sorted order.
    pub fn plugin_names(&self) -> Vec<String> {
        self.registry.plugin_names()
    }

    /// Return registered extension point names in deterministic sorted order.
    pub fn extension_point_names(&self) -> Vec<String> {
        self.registry.extension_point_names()
    }

    /// Return available scripts as `(plugin, script)` in deterministic sorted order.
    pub fn available_scripts(&self) -> Vec<(String, String)> {
        let mut names = Vec::new();
        for (plugin_name, plugin) in &self.plugins {
            for script_name in plugin.scripts.keys() {
                names.push((plugin_name.clone(), script_name.clone()));
            }
        }
        names
    }

    /// Grant one capability to scripts. Capabilities are validated identifiers.
    pub fn grant_capability(
        &mut self,
        capability: impl Into<String>,
    ) -> Result<(), ScriptRuntimeError> {
        let capability = capability.into();
        validate_identifier(&capability, "capability")
            .map_err(ScriptRuntimeError::InvalidCapability)?;
        let mut guard =
            self.granted_capabilities
                .write()
                .map_err(|_| ScriptRuntimeError::Execution {
                    script: "<runtime>".to_owned(),
                    message: "capability policy lock is poisoned".to_owned(),
                })?;
        if !guard.contains(&capability) && guard.len() >= MAX_GRANTED_CAPABILITIES {
            return Err(ScriptRuntimeError::LimitExceeded {
                script: "<runtime>".to_owned(),
                what: "granted_capabilities",
                actual: usize_to_u64(guard.len().saturating_add(1)),
                limit: usize_to_u64(MAX_GRANTED_CAPABILITIES),
            });
        }
        guard.insert(capability);
        Ok(())
    }

    /// Register a manifest-only plugin (no scripts/handlers).
    pub fn register_manifest(
        &mut self,
        manifest: PluginManifest,
    ) -> Result<(), ScriptRuntimeError> {
        manifest
            .validate()
            .map_err(|error| ScriptRuntimeError::InvalidManifest(error.to_string()))?;
        self.registry
            .register_plugin(manifest)
            .map_err(ScriptRuntimeError::from)?;
        Ok(())
    }

    /// Validate and register a script plugin with deterministic extension-point handlers.
    ///
    /// Registration is all-or-nothing for the script table: the manifest and all
    /// handlers are registered before the plugin becomes visible to `invoke` /
    /// `run_script`. Handler capacity is bounded by `MAX_PLUGINS` and
    /// `MAX_HANDLERS_PER_POINT`, so pre-validated registration cannot hit the
    /// per-point handler limit.
    pub fn register_script_plugin(
        &mut self,
        plugin: ScriptPlugin,
    ) -> Result<(), ScriptRuntimeError> {
        plugin.validate()?;
        if self.plugins.contains_key(&plugin.manifest.name)
            || self.registry.manifest(&plugin.manifest.name).is_some()
        {
            return Err(ScriptRuntimeError::Plugin(PluginError::DuplicatePlugin(
                plugin.manifest.name.clone(),
            )));
        }
        let manifest = plugin.manifest.clone();
        self.registry
            .register_plugin(manifest.clone())
            .map_err(ScriptRuntimeError::from)?;
        let limits = self.limits.clone();
        let granted = Arc::clone(&self.granted_capabilities);
        let clock = Arc::clone(&self.clock);
        for entry in plugin.scripts.values() {
            let Some(entry_point) = &entry.entry_point else {
                continue;
            };
            let plugin_name = manifest.name.clone();
            let entry = entry.clone();
            let limits = limits.clone();
            let granted = Arc::clone(&granted);
            let clock = Arc::clone(&clock);
            self.registry
                .register_handler(
                    entry_point,
                    &manifest.name,
                    Box::new(move |input: &JsonValue| {
                        match run_script_sandboxed(
                            &plugin_name,
                            &entry,
                            Some(input),
                            &limits,
                            &granted,
                            &clock,
                        ) {
                            Ok((_outcome, json)) => Ok(json),
                            Err(error) => Err(error.to_string()),
                        }
                    }),
                )
                .map_err(ScriptRuntimeError::from)?;
        }
        self.plugins.insert(plugin.manifest.name.clone(), plugin);
        Ok(())
    }

    /// Resolve plugin load order (dependencies first) with stable deterministic order.
    pub fn load_order(&self) -> Result<Vec<String>, ScriptRuntimeError> {
        self.registry
            .resolve_load_order()
            .map_err(ScriptRuntimeError::from)
    }

    /// Invoke a plugin handler by script name or entry-point name.
    ///
    /// Resolution order: an exact script name first, then the unique script whose
    /// `entry_point` equals `handler`. Non-empty input is rejected with
    /// [`ScriptRuntimeError::UnsupportedOp`].
    pub fn invoke(
        &self,
        plugin: &str,
        handler: &str,
        args: Option<&JsonValue>,
    ) -> Result<ScriptOutcome, ScriptRuntimeError> {
        let Some(script_plugin) = self.plugins.get(plugin) else {
            if self.registry.manifest(plugin).is_some() {
                return Err(ScriptRuntimeError::UnknownHandler {
                    plugin: plugin.to_owned(),
                    handler: handler.to_owned(),
                });
            }
            return Err(ScriptRuntimeError::UnknownPlugin(plugin.to_owned()));
        };
        let entry = if let Some(entry) = script_plugin.scripts.get(handler) {
            entry
        } else {
            let mut matches = script_plugin
                .scripts
                .values()
                .filter(|entry| entry.entry_point.as_deref() == Some(handler));
            let Some(entry) = matches.next() else {
                return Err(ScriptRuntimeError::UnknownHandler {
                    plugin: plugin.to_owned(),
                    handler: handler.to_owned(),
                });
            };
            if matches.next().is_some() {
                return Err(ScriptRuntimeError::UnknownHandler {
                    plugin: plugin.to_owned(),
                    handler: handler.to_owned(),
                });
            }
            entry
        };
        run_script_sandboxed(
            plugin,
            entry,
            args,
            &self.limits,
            &self.granted_capabilities,
            &self.clock,
        )
        .map(|(outcome, _json)| outcome)
    }

    /// Run a script addressed by a qualified [`ScriptId`].
    pub fn run_script(
        &self,
        id: &ScriptId,
        input: Option<&JsonValue>,
    ) -> Result<ScriptOutcome, ScriptRuntimeError> {
        self.run_script_named(id.plugin(), id.name(), input)
    }

    /// Run an exact script name from a plugin.
    pub fn run_script_named(
        &self,
        plugin: &str,
        script: &str,
        input: Option<&JsonValue>,
    ) -> Result<ScriptOutcome, ScriptRuntimeError> {
        let Some(script_plugin) = self.plugins.get(plugin) else {
            return Err(ScriptRuntimeError::UnknownPlugin(plugin.to_owned()));
        };
        let Some(entry) = script_plugin.scripts.get(script) else {
            return Err(ScriptRuntimeError::UnknownScript {
                plugin: plugin.to_owned(),
                script: script.to_owned(),
            });
        };
        run_script_sandboxed(
            plugin,
            entry,
            input,
            &self.limits,
            &self.granted_capabilities,
            &self.clock,
        )
        .map(|(outcome, _json)| outcome)
    }

    /// Invoke all script handlers registered on an extension point in sorted plugin order.
    ///
    /// Per-handler failures are isolated in the returned vector; the registry
    /// itself is never mutated. An unknown extension point or unsupported input
    /// fails the call as a whole.
    pub fn invoke_extension_point(
        &self,
        extension_point: &str,
        input: Option<&JsonValue>,
    ) -> Result<Vec<(String, ScriptHandlerResult)>, ScriptRuntimeError> {
        if !self
            .registry
            .extension_point_names()
            .iter()
            .any(|name| name == extension_point)
        {
            return Err(ScriptRuntimeError::UnknownExtensionPoint(
                extension_point.to_owned(),
            ));
        }
        validate_input(input)?;
        let mut results = Vec::new();
        for (plugin_name, plugin) in &self.plugins {
            for entry in plugin.scripts.values() {
                if entry.entry_point.as_deref() != Some(extension_point) {
                    continue;
                }
                let outcome = run_script_sandboxed(
                    plugin_name,
                    entry,
                    input,
                    &self.limits,
                    &self.granted_capabilities,
                    &self.clock,
                )
                .map(|(outcome, _json)| outcome);
                results.push((plugin_name.clone(), outcome));
            }
        }
        Ok(results)
    }

    /// Serialize all registered plugin manifests and scripts to a canonical OGON bundle.
    pub fn to_ogon_document(&self) -> Result<OgonDocument, ScriptRuntimeError> {
        let mut document = OgonDocument::new();
        document.metadata = bundle_ogon_metadata();
        for name in self.registry.plugin_names() {
            let manifest = self.registry.manifest(&name).ok_or_else(|| {
                ScriptRuntimeError::InvalidOgon(format!(
                    "registered plugin '{name}' is missing its manifest"
                ))
            })?;
            let manifest_node = manifest_ogon_node(manifest)
                .map_err(|error| ScriptRuntimeError::InvalidManifest(error.to_string()))?;
            document.graph.add_node(manifest_node)?;
            if let Some(plugin) = self.plugins.get(&name) {
                for entry in plugin.scripts.values() {
                    document.graph.add_node(script_ogon_node(&name, entry)?)?;
                }
            }
        }
        Ok(document)
    }

    /// Serialize the runtime registry snapshot to a canonical deterministic OGON string.
    pub fn to_ogon_string(&self) -> Result<String, ScriptRuntimeError> {
        let document = self.to_ogon_document()?;
        let text = document.to_ogon()?;
        if text.len() > MAX_BUNDLE_OGON_BYTES {
            return Err(ScriptRuntimeError::LimitExceeded {
                script: "<runtime>".to_owned(),
                what: "bundle_ogon_bytes",
                actual: usize_to_u64(text.len()),
                limit: usize_to_u64(MAX_BUNDLE_OGON_BYTES),
            });
        }
        Ok(text)
    }

    /// Restore a runtime snapshot from a strict `3tone.plugin.bundle` OGON document.
    pub fn from_ogon_document(document: &OgonDocument) -> Result<Self, ScriptRuntimeError> {
        let plugins = plugins_from_bundle_document(document)?;
        let mut runtime = Self::new();
        for plugin in plugins.into_values() {
            runtime.register_script_plugin(plugin)?;
        }
        Ok(runtime)
    }

    /// Restore a runtime snapshot from a strict OGON bundle string.
    pub fn from_ogon_str(text: &str) -> Result<Self, ScriptRuntimeError> {
        let document = parse_bundle_document(text)?;
        Self::from_ogon_document(&document)
    }
}

fn validate_identifier(value: &str, what: &str) -> Result<(), String> {
    if value.len() > MAX_SCRIPT_NAME_LEN {
        return Err(format!(
            "invalid {what} '{value}': exceeds {MAX_SCRIPT_NAME_LEN} bytes"
        ));
    }
    validate_name(value).map_err(|_| format!("invalid {what} '{value}'"))
}

fn invalid_script(script: &str, message: impl Into<String>) -> ScriptRuntimeError {
    ScriptRuntimeError::InvalidScript {
        script: script.to_owned(),
        message: message.into(),
    }
}

fn usize_to_u64(value: usize) -> u64 {
    u64::try_from(value).map_or(u64::MAX, |converted| converted)
}

fn validate_input(input: Option<&JsonValue>) -> Result<(), ScriptRuntimeError> {
    match input {
        None | Some(JsonValue::Null) => Ok(()),
        Some(JsonValue::Object(entries)) if entries.is_empty() => Ok(()),
        Some(_) => Err(ScriptRuntimeError::UnsupportedOp(
            "script input parameters are not supported by the DSL sandbox; pass null or an empty object"
                .to_owned(),
        )),
    }
}

fn limit_exceeded(
    script: &str,
    what: &'static str,
    actual: usize,
    limit: usize,
) -> ScriptRuntimeError {
    ScriptRuntimeError::LimitExceeded {
        script: script.to_owned(),
        what,
        actual: usize_to_u64(actual),
        limit: usize_to_u64(limit),
    }
}

fn check_capabilities(
    plugin: &str,
    entry: &ScriptEntry,
    granted: &Arc<RwLock<BTreeSet<String>>>,
    label: &str,
) -> Result<(), ScriptRuntimeError> {
    let policy = granted.read().map_err(|_| ScriptRuntimeError::Execution {
        script: label.to_owned(),
        message: "capability policy lock is poisoned".to_owned(),
    })?;
    for capability in &entry.capabilities {
        if !policy.contains(capability) {
            return Err(ScriptRuntimeError::PermissionDenied {
                plugin: plugin.to_owned(),
                script: entry.name.clone(),
                capability: capability.clone(),
            });
        }
    }
    Ok(())
}

fn check_program_limits(
    entry: &ScriptEntry,
    program: &DslProgram,
    limits: &ScriptLimits,
    label: &str,
) -> Result<(u64, usize), ScriptRuntimeError> {
    let steps = usize_to_u64(program.statements.len());
    let effective_step_limit = entry
        .max_steps
        .map_or(limits.max_steps, |cap| cap.min(limits.max_steps));
    if steps > effective_step_limit {
        return Err(ScriptRuntimeError::LimitExceeded {
            script: label.to_owned(),
            what: "steps",
            actual: steps,
            limit: effective_step_limit,
        });
    }
    let output_count = program
        .statements
        .iter()
        .filter(|statement| matches!(statement, Statement::Output { .. }))
        .count();
    if output_count > limits.max_output_values {
        return Err(limit_exceeded(
            label,
            "output_values",
            output_count,
            limits.max_output_values,
        ));
    }
    let estimated_program = estimate_program_bytes(&entry.source, program);
    if estimated_program > limits.max_memory_bytes {
        return Err(limit_exceeded(
            label,
            "memory_bytes",
            estimated_program,
            limits.max_memory_bytes,
        ));
    }
    Ok((steps, estimated_program))
}

fn execute_program(
    program: &DslProgram,
    label: &str,
) -> Result<crate::dsl::DslRunResult, ScriptRuntimeError> {
    let mut factory = NodeFactory::new();
    factory
        .register_core()
        .map_err(|error| ScriptRuntimeError::Execution {
            script: label.to_owned(),
            message: format!("failed to register core nodes: {error}"),
        })?;
    program
        .execute(&factory)
        .map_err(|error| map_dsl_execute_error(label.to_owned(), error))
}

fn build_outcome(
    plugin: &str,
    entry: &ScriptEntry,
    steps: u64,
    result: crate::dsl::DslRunResult,
    estimated_program: usize,
    limits: &ScriptLimits,
    label: &str,
) -> Result<(ScriptOutcome, JsonValue), ScriptRuntimeError> {
    if result.outputs.len() > limits.max_output_values {
        return Err(limit_exceeded(
            label,
            "output_values",
            result.outputs.len(),
            limits.max_output_values,
        ));
    }
    let estimated_result = estimate_result_bytes(&result.outputs, &result.graph);
    let estimated_peak = estimated_program.saturating_add(estimated_result);
    if estimated_peak > limits.max_memory_bytes {
        return Err(limit_exceeded(
            label,
            "memory_bytes",
            estimated_peak,
            limits.max_memory_bytes,
        ));
    }
    let outcome = ScriptOutcome {
        plugin: plugin.to_owned(),
        script: entry.name.clone(),
        steps,
        outputs: result.outputs,
    };
    let json_value = outcome.to_json_value()?;
    let encoded = json::to_string(&json_value).map_err(|error| ScriptRuntimeError::Execution {
        script: label.to_owned(),
        message: format!("failed to encode outcome JSON: {error}"),
    })?;
    if encoded.len() > limits.max_output_bytes {
        return Err(limit_exceeded(
            label,
            "output_bytes",
            encoded.len(),
            limits.max_output_bytes,
        ));
    }
    Ok((outcome, json_value))
}

fn run_script_sandboxed(
    plugin: &str,
    entry: &ScriptEntry,
    input: Option<&JsonValue>,
    limits: &ScriptLimits,
    granted: &Arc<RwLock<BTreeSet<String>>>,
    clock_policy: &Arc<RwLock<Arc<dyn ExecutionClock>>>,
) -> Result<(ScriptOutcome, JsonValue), ScriptRuntimeError> {
    let label = format!("{plugin}/{}", entry.name);
    entry.validate().map_err(|error| match error {
        ScriptRuntimeError::InvalidScript { message, .. } => ScriptRuntimeError::InvalidScript {
            script: label.clone(),
            message,
        },
        other => other,
    })?;
    validate_input(input)?;
    check_capabilities(plugin, entry, granted, &label)?;
    if entry.source.len() > limits.max_source_bytes {
        return Err(limit_exceeded(
            &label,
            "source_bytes",
            entry.source.len(),
            limits.max_source_bytes,
        ));
    }

    let clock = {
        let guard = clock_policy
            .read()
            .map_err(|_| ScriptRuntimeError::Execution {
                script: label.clone(),
                message: "execution clock lock is poisoned".to_owned(),
            })?;
        Arc::clone(&guard)
    };
    let start_nanos = clock.now_nanos();
    check_wall(&clock, start_nanos, limits.max_wall_nanos, &label)?;
    let program =
        dsl::parse(&entry.source).map_err(|error| map_dsl_parse_error(label.clone(), error))?;
    check_wall(&clock, start_nanos, limits.max_wall_nanos, &label)?;
    let (steps, estimated_program) = check_program_limits(entry, &program, limits, &label)?;
    check_wall(&clock, start_nanos, limits.max_wall_nanos, &label)?;
    let result = execute_program(&program, &label)?;
    check_wall(&clock, start_nanos, limits.max_wall_nanos, &label)?;
    build_outcome(
        plugin,
        entry,
        steps,
        result,
        estimated_program,
        limits,
        &label,
    )
}

fn check_wall(
    clock: &Arc<dyn ExecutionClock>,
    start_nanos: u64,
    limit_nanos: Option<u64>,
    script: &str,
) -> Result<(), ScriptRuntimeError> {
    if let Some(limit_nanos) = limit_nanos {
        let now = clock.now_nanos();
        let elapsed = now.saturating_sub(start_nanos);
        if elapsed >= limit_nanos {
            return Err(ScriptRuntimeError::LimitExceeded {
                script: script.to_owned(),
                what: "wall_nanos",
                actual: elapsed,
                limit: limit_nanos,
            });
        }
    }
    Ok(())
}

fn map_dsl_parse_error(script: String, error: DslError) -> ScriptRuntimeError {
    match error {
        DslError::SourceTooLarge { size, limit } => ScriptRuntimeError::LimitExceeded {
            script,
            what: "source_bytes",
            actual: usize_to_u64(size),
            limit: usize_to_u64(limit),
        },
        DslError::TooManyTokens { count, limit } => ScriptRuntimeError::LimitExceeded {
            script,
            what: "tokens",
            actual: usize_to_u64(count),
            limit: usize_to_u64(limit),
        },
        DslError::TooManyStatements { count, limit } => ScriptRuntimeError::LimitExceeded {
            script,
            what: "statements",
            actual: usize_to_u64(count),
            limit: usize_to_u64(limit),
        },
        DslError::StringTooLarge { size, limit, .. } => ScriptRuntimeError::LimitExceeded {
            script,
            what: "string_bytes",
            actual: usize_to_u64(size),
            limit: usize_to_u64(limit),
        },
        DslError::IdentifierTooLong { size, limit, .. } => ScriptRuntimeError::LimitExceeded {
            script,
            what: "identifier_chars",
            actual: usize_to_u64(size),
            limit: usize_to_u64(limit),
        },
        DslError::NestingTooDeep { limit, .. } => ScriptRuntimeError::LimitExceeded {
            script,
            what: "nesting_depth",
            actual: usize_to_u64(limit.saturating_add(1)),
            limit: usize_to_u64(limit),
        },
        other => ScriptRuntimeError::Parse {
            script,
            error: other,
        },
    }
}

fn map_dsl_execute_error(script: String, error: DslError) -> ScriptRuntimeError {
    match error {
        DslError::SourceTooLarge { size, limit } => ScriptRuntimeError::LimitExceeded {
            script,
            what: "source_bytes",
            actual: usize_to_u64(size),
            limit: usize_to_u64(limit),
        },
        DslError::TooManyTokens { count, limit } => ScriptRuntimeError::LimitExceeded {
            script,
            what: "tokens",
            actual: usize_to_u64(count),
            limit: usize_to_u64(limit),
        },
        DslError::TooManyStatements { count, limit } => ScriptRuntimeError::LimitExceeded {
            script,
            what: "statements",
            actual: usize_to_u64(count),
            limit: usize_to_u64(limit),
        },
        DslError::StringTooLarge { size, limit, .. } => ScriptRuntimeError::LimitExceeded {
            script,
            what: "string_bytes",
            actual: usize_to_u64(size),
            limit: usize_to_u64(limit),
        },
        DslError::IdentifierTooLong { size, limit, .. } => ScriptRuntimeError::LimitExceeded {
            script,
            what: "identifier_chars",
            actual: usize_to_u64(size),
            limit: usize_to_u64(limit),
        },
        DslError::TooManyAliases { count, limit, .. } => ScriptRuntimeError::LimitExceeded {
            script,
            what: "aliases",
            actual: usize_to_u64(count),
            limit: usize_to_u64(limit),
        },
        DslError::NestingTooDeep { limit, .. } => ScriptRuntimeError::LimitExceeded {
            script,
            what: "nesting_depth",
            actual: usize_to_u64(limit.saturating_add(1)),
            limit: usize_to_u64(limit),
        },
        other => ScriptRuntimeError::Execution {
            script,
            message: other.to_string(),
        },
    }
}

fn value_payload_bytes(value: &Value) -> usize {
    match value {
        Value::Bool(_) | Value::Integer(_) | Value::Number(_) | Value::Vector2(_) => 8,
        Value::Vector3(_) => 12,
        Value::Quaternion(_) => 16,
        Value::Matrix4(_) | Value::Pga3d(_) | Value::Motor(_) => 64,
        Value::Text(text) => text.len(),
        Value::Bytes(bytes) => bytes.len(),
        Value::Texture(_) | Value::Mesh(_) | Value::GaValue(_) | Value::GaField(_) => {
            VALUE_INLINE_BYTES
        }
    }
}

fn estimate_program_bytes(source: &str, program: &DslProgram) -> usize {
    let mut total = source.len();
    for statement in &program.statements {
        total = total.saturating_add(STATEMENT_OVERHEAD_BYTES);
        if let Statement::Set { value, .. } = statement {
            total = total.saturating_add(value_payload_bytes(value));
            if let Value::Text(text) = value {
                total = total.saturating_add(text.len());
            }
        }
    }
    total
}

fn estimate_result_bytes(outputs: &BTreeMap<String, Value>, graph: &crate::Graph) -> usize {
    let mut total = 0usize;
    for _ in graph.nodes() {
        total = total.saturating_add(GRAPH_NODE_OVERHEAD_BYTES);
    }
    for _ in graph.connections() {
        total = total.saturating_add(GRAPH_EDGE_OVERHEAD_BYTES);
    }
    for (name, value) in outputs {
        total = total
            .saturating_add(OUTPUT_OVERHEAD_BYTES)
            .saturating_add(name.len())
            .saturating_add(value_payload_bytes(value));
    }
    total
}

fn bundle_ogon_metadata() -> OgonMetadata {
    let mut custom = BTreeMap::new();
    custom.insert("format".to_owned(), BUNDLE_OGON_FORMAT.to_owned());
    custom.insert("schema".to_owned(), BUNDLE_OGON_SCHEMA.to_owned());
    OgonMetadata {
        version: Some(OGON_VERSION.to_owned()),
        author: None,
        description: None,
        custom,
    }
}

fn validate_bundle_metadata(metadata: &OgonMetadata) -> Result<(), ScriptRuntimeError> {
    if metadata.version.as_deref() != Some(OGON_VERSION) {
        return Err(ScriptRuntimeError::InvalidOgon(
            "script bundle OGON must declare #!ogon version 1.0".to_owned(),
        ));
    }
    if metadata.author.is_some() || metadata.description.is_some() {
        return Err(ScriptRuntimeError::InvalidOgon(
            "script bundle OGON must not contain author or description metadata".to_owned(),
        ));
    }
    if metadata.custom.len() != 2
        || metadata.custom.get("format").map(String::as_str) != Some(BUNDLE_OGON_FORMAT)
    {
        return Err(ScriptRuntimeError::InvalidOgon(format!(
            "script bundle OGON must declare format \"{BUNDLE_OGON_FORMAT}\""
        )));
    }
    if metadata.custom.get("schema").map(String::as_str) != Some(BUNDLE_OGON_SCHEMA) {
        return Err(ScriptRuntimeError::InvalidOgon(format!(
            "script bundle OGON must declare schema \"{BUNDLE_OGON_SCHEMA}\""
        )));
    }
    Ok(())
}

fn bundle_graph_is_empty(document: &OgonDocument) -> Result<(), ScriptRuntimeError> {
    if !document.schemas.is_empty() {
        return Err(ScriptRuntimeError::InvalidOgon(
            "script bundle OGON document must not contain schemas".to_owned(),
        ));
    }
    if !document.graph.edges.is_empty() {
        return Err(ScriptRuntimeError::InvalidOgon(
            "script bundle OGON document must not contain edges".to_owned(),
        ));
    }
    if !document.graph.data_blocks.is_empty()
        || !document.graph.tables.is_empty()
        || !document.graph.templates.is_empty()
    {
        return Err(ScriptRuntimeError::InvalidOgon(
            "script bundle OGON document must not contain data/table/template blocks".to_owned(),
        ));
    }
    Ok(())
}

fn parse_bundle_document(text: &str) -> Result<OgonDocument, ScriptRuntimeError> {
    if text.len() > MAX_BUNDLE_OGON_BYTES {
        return Err(ScriptRuntimeError::LimitExceeded {
            script: "<bundle>".to_owned(),
            what: "bundle_ogon_bytes",
            actual: usize_to_u64(text.len()),
            limit: usize_to_u64(MAX_BUNDLE_OGON_BYTES),
        });
    }
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(ScriptRuntimeError::InvalidOgon(
            "script bundle OGON is empty".to_owned(),
        ));
    }
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        return Err(ScriptRuntimeError::JsonNotAllowed);
    }
    let limits = OgonLimits {
        max_input_bytes: MAX_BUNDLE_OGON_BYTES,
        max_nodes: crate::plugin::MAX_PLUGINS
            .saturating_mul(MAX_SCRIPTS_PER_PLUGIN.saturating_add(1)),
        ..OgonLimits::default()
    };
    let options = OgonParseOptions::default().with_limits(limits);
    let document = OgonDocument::parse_with_options(text, &options)?;
    Ok(document)
}

struct ParsedScriptNode {
    plugin: String,
    entry: ScriptEntry,
}

fn script_ogon_node(
    plugin_name: &str,
    entry: &ScriptEntry,
) -> Result<OgonNode, ScriptRuntimeError> {
    entry.validate()?;
    let id = format!("{SCRIPT_OGON_NODE_PREFIX}{plugin_name}:{}", entry.name);
    let mut node = OgonNode::new(SCRIPT_OGON_NODE_TYPE, id);
    node.attributes
        .insert("name".to_owned(), OgonValue::String(entry.name.clone()));
    node.attributes.insert(
        "plugin".to_owned(),
        OgonValue::String(plugin_name.to_owned()),
    );
    node.attributes
        .insert("source".to_owned(), OgonValue::String(entry.source.clone()));
    node.attributes.insert(
        "entry_point".to_owned(),
        match &entry.entry_point {
            Some(entry_point) => OgonValue::String(entry_point.clone()),
            None => OgonValue::Null,
        },
    );
    node.attributes.insert(
        "max_steps".to_owned(),
        match entry.max_steps {
            Some(steps) => OgonValue::Int(i64::try_from(steps).map_err(|_| {
                invalid_script(&entry.name, "max_steps does not fit in an OGON integer")
            })?),
            None => OgonValue::Null,
        },
    );
    let mut capabilities = entry.capabilities.clone();
    capabilities.sort();
    node.attributes.insert(
        "capabilities".to_owned(),
        OgonValue::Array(capabilities.into_iter().map(OgonValue::String).collect()),
    );
    Ok(node)
}

fn script_from_ogon_node(node: &OgonNode) -> Result<ParsedScriptNode, ScriptRuntimeError> {
    if node.type_name != SCRIPT_OGON_NODE_TYPE {
        return Err(ScriptRuntimeError::InvalidOgon(format!(
            "script bundle node type must be {SCRIPT_OGON_NODE_TYPE:?}, got {:?}",
            node.type_name
        )));
    }
    if !node.tags.is_empty() {
        return Err(ScriptRuntimeError::InvalidOgon(
            "script bundle node must not have tags".to_owned(),
        ));
    }
    for key in node.attributes.keys() {
        if !SCRIPT_NODE_KEYS.iter().any(|allowed| allowed == key) {
            return Err(ScriptRuntimeError::InvalidOgon(format!(
                "unknown script bundle attribute '{key}'"
            )));
        }
    }
    let required_attr = |key: &str| -> Result<&OgonValue, ScriptRuntimeError> {
        node.attributes.get(key).ok_or_else(|| {
            ScriptRuntimeError::InvalidOgon(format!("script bundle node is missing '{key}'"))
        })
    };
    let name = required_attr("name")?
        .as_str()
        .ok_or_else(|| {
            ScriptRuntimeError::InvalidOgon("script bundle 'name' must be a string".to_owned())
        })?
        .to_owned();
    let plugin = required_attr("plugin")?
        .as_str()
        .ok_or_else(|| {
            ScriptRuntimeError::InvalidOgon("script bundle 'plugin' must be a string".to_owned())
        })?
        .to_owned();
    validate_identifier(&name, "script name").map_err(|message| invalid_script(&name, message))?;
    validate_identifier(&plugin, "script plugin name")
        .map_err(|message| invalid_script(&name, message))?;
    let expected_id = format!("{SCRIPT_OGON_NODE_PREFIX}{plugin}:{name}");
    if node.id != expected_id {
        return Err(ScriptRuntimeError::InvalidOgon(format!(
            "script bundle node id must be {expected_id:?}, got {:?}",
            node.id
        )));
    }
    let source = required_attr("source")?
        .as_str()
        .ok_or_else(|| {
            ScriptRuntimeError::InvalidOgon("script bundle 'source' must be a string".to_owned())
        })?
        .to_owned();
    let entry_point = parse_script_entry_point(required_attr("entry_point")?)?;
    let max_steps = parse_script_max_steps(required_attr("max_steps")?)?;
    let capabilities = parse_script_capabilities(required_attr("capabilities")?, &plugin, &name)?;
    let entry = ScriptEntry {
        name,
        source,
        entry_point,
        max_steps,
        capabilities,
    };
    entry.validate()?;
    Ok(ParsedScriptNode { plugin, entry })
}

fn parse_script_entry_point(value: &OgonValue) -> Result<Option<String>, ScriptRuntimeError> {
    match value {
        OgonValue::Null => Ok(None),
        OgonValue::String(value) => Ok(Some(value.clone())),
        other => Err(ScriptRuntimeError::InvalidOgon(format!(
            "script bundle 'entry_point' must be null or a string, got {}",
            other.type_name()
        ))),
    }
}

fn parse_script_max_steps(value: &OgonValue) -> Result<Option<u64>, ScriptRuntimeError> {
    match value {
        OgonValue::Null => Ok(None),
        OgonValue::Int(value) => {
            if *value <= 0 || *value > i64::try_from(MAX_SCRIPT_STEPS).map_or(i64::MAX, |v| v) {
                return Err(ScriptRuntimeError::InvalidOgon(format!(
                    "script bundle 'max_steps' must be in 1..={MAX_SCRIPT_STEPS}"
                )));
            }
            u64::try_from(*value).map(Some).map_err(|_| {
                ScriptRuntimeError::InvalidOgon(
                    "script bundle 'max_steps' is out of range".to_owned(),
                )
            })
        }
        other => Err(ScriptRuntimeError::InvalidOgon(format!(
            "script bundle 'max_steps' must be null or an integer, got {}",
            other.type_name()
        ))),
    }
}

fn parse_script_capabilities(
    value: &OgonValue,
    plugin: &str,
    name: &str,
) -> Result<Vec<String>, ScriptRuntimeError> {
    let capabilities_value = value.as_array().ok_or_else(|| {
        ScriptRuntimeError::InvalidOgon("script bundle 'capabilities' must be an array".to_owned())
    })?;
    if capabilities_value.len() > MAX_SCRIPT_CAPABILITIES {
        return Err(ScriptRuntimeError::LimitExceeded {
            script: format!("{plugin}/{name}"),
            what: "script_capabilities",
            actual: usize_to_u64(capabilities_value.len()),
            limit: usize_to_u64(MAX_SCRIPT_CAPABILITIES),
        });
    }
    let mut capabilities = BTreeSet::new();
    for capability in capabilities_value {
        let capability = capability.as_str().ok_or_else(|| {
            ScriptRuntimeError::InvalidOgon("script bundle capability must be a string".to_owned())
        })?;
        validate_identifier(capability, "capability")
            .map_err(|message| invalid_script(name, message))?;
        if !capabilities.insert(capability.to_owned()) {
            return Err(invalid_script(
                name,
                format!("duplicate capability '{capability}'"),
            ));
        }
    }
    Ok(capabilities.into_iter().collect())
}

fn plugins_from_bundle_document(
    document: &OgonDocument,
) -> Result<BTreeMap<String, ScriptPlugin>, ScriptRuntimeError> {
    validate_bundle_metadata(&document.metadata)?;
    bundle_graph_is_empty(document)?;
    let mut manifests: BTreeMap<String, PluginManifest> = BTreeMap::new();
    let mut scripts: Vec<ParsedScriptNode> = Vec::new();
    for node in &document.graph.nodes {
        match node.type_name.as_str() {
            MANIFEST_OGON_NODE_TYPE => {
                let manifest = manifest_from_ogon_node(node)?;
                if manifests.insert(manifest.name.clone(), manifest).is_some() {
                    return Err(ScriptRuntimeError::InvalidOgon(format!(
                        "script bundle contains duplicate plugin manifest '{:?}'",
                        node.id
                    )));
                }
            }
            SCRIPT_OGON_NODE_TYPE => scripts.push(script_from_ogon_node(node)?),
            other => {
                return Err(ScriptRuntimeError::InvalidOgon(format!(
                    "unknown script bundle node type {other:?}"
                )))
            }
        }
    }
    if manifests.len() > crate::plugin::MAX_PLUGINS {
        return Err(ScriptRuntimeError::LimitExceeded {
            script: "<bundle>".to_owned(),
            what: "plugins",
            actual: usize_to_u64(manifests.len()),
            limit: usize_to_u64(crate::plugin::MAX_PLUGINS),
        });
    }
    let mut plugins: BTreeMap<String, ScriptPlugin> = manifests
        .into_iter()
        .map(|(name, manifest)| (name, ScriptPlugin::new(manifest)))
        .collect();
    for parsed in scripts {
        let Some(plugin) = plugins.get_mut(&parsed.plugin) else {
            return Err(ScriptRuntimeError::InvalidOgon(format!(
                "script '{}/{}' references unknown plugin '{}'",
                parsed.plugin, parsed.entry.name, parsed.plugin
            )));
        };
        plugin.add_script(parsed.entry)?;
    }
    for plugin in plugins.values() {
        plugin.validate()?;
    }
    Ok(plugins)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plugin::{Dependency, Version};
    use std::sync::atomic::{AtomicU64, Ordering};

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn manifest(name: &str, version: &str) -> Result<PluginManifest, PluginError> {
        PluginManifest::new(name, Version::parse(version)?)
    }

    fn arithmetic_source() -> &'static str {
        "create a ConstantInt; create b ConstantInt; create c Add; set a.value = 2; set b.value = 3; connect a.0 -> c.0; connect b.0 -> c.1; run; output c.0;"
    }

    fn plugin_with_handler(
        name: &str,
        entry_point: &str,
        script_name: &str,
        source: &str,
    ) -> Result<ScriptPlugin, Box<dyn std::error::Error>> {
        let mut manifest = manifest(name, "1.0.0")?;
        manifest.add_extension_point(entry_point)?;
        let entry = ScriptEntry::new(script_name, source)?.with_entry_point(entry_point)?;
        let mut plugin = ScriptPlugin::new(manifest);
        plugin.add_script(entry)?;
        Ok(plugin)
    }

    #[derive(Debug)]
    struct StepClock {
        next: AtomicU64,
        step: u64,
    }

    impl ExecutionClock for StepClock {
        fn now_nanos(&self) -> u64 {
            self.next.fetch_add(self.step, Ordering::SeqCst)
        }
    }

    #[test]
    fn invokes_arithmetic_scripts_and_registered_registry_handlers() -> TestResult {
        let mut runtime = ScriptRuntime::new();
        let plugin = plugin_with_handler("calc", "math.add", "add2", arithmetic_source())?;
        runtime.register_script_plugin(plugin)?;

        let outcome = runtime.invoke("calc", "add2", None)?;
        assert_eq!(outcome.plugin, "calc");
        assert_eq!(outcome.script, "add2");
        assert_eq!(outcome.steps, 9);
        assert_eq!(outcome.output("c.0"), Some(&Value::Integer(5)));

        let by_entry_point = runtime.invoke("calc", "math.add", None)?;
        assert_eq!(by_entry_point.outputs, outcome.outputs);

        let id = ScriptId::new("calc", "add2")?;
        let by_id = runtime.run_script(&id, None)?;
        assert_eq!(by_id, outcome);
        let parsed_id: ScriptId = "calc/add2".parse()?;
        assert_eq!(parsed_id, id);
        assert_eq!(parsed_id.to_string(), "calc/add2");
        assert!("calc".parse::<ScriptId>().is_err());
        assert!("calc/other/nested".parse::<ScriptId>().is_err());

        let handlers = runtime
            .registry()
            .invoke_handlers("math.add", &JsonValue::Null)?;
        assert_eq!(handlers.len(), 1);
        assert_eq!(handlers[0].0, "calc");
        let payload = &handlers[0].1;
        assert_eq!(
            payload.get("plugin").and_then(JsonValue::as_str),
            Some("calc")
        );
        assert_eq!(payload.get("steps").and_then(JsonValue::as_u64), Some(9));
        let outputs = payload
            .get("outputs")
            .and_then(JsonValue::as_object)
            .ok_or("missing outputs object")?;
        let encoded = outputs
            .iter()
            .find(|(key, _)| key == "c.0")
            .map(|(_, value)| value)
            .ok_or("missing c.0 output")?;
        assert_eq!(
            encoded.get("type").and_then(JsonValue::as_str),
            Some("integer")
        );
        assert_eq!(encoded.get("value").and_then(JsonValue::as_u64), Some(5));
        assert_eq!(outcome.to_json_string()?, outcome.to_json_string()?);
        Ok(())
    }

    #[test]
    fn accepts_null_or_empty_object_input_and_rejects_parameters() -> TestResult {
        let mut runtime = ScriptRuntime::new();
        let plugin = plugin_with_handler("calc", "math.add", "add2", arithmetic_source())?;
        runtime.register_script_plugin(plugin)?;
        let null = runtime.invoke("calc", "add2", Some(&JsonValue::Null))?;
        let empty = runtime.invoke("calc", "add2", Some(&JsonValue::object()))?;
        assert_eq!(null.outputs, empty.outputs);
        let rejected = runtime.invoke(
            "calc",
            "add2",
            Some(&JsonValue::Object(vec![(
                "x".to_owned(),
                JsonValue::Number(1.0),
            )])),
        );
        assert!(matches!(
            rejected,
            Err(ScriptRuntimeError::UnsupportedOp(_))
        ));
        let string_input =
            runtime.run_script_named("calc", "add2", Some(&JsonValue::String("x".to_owned())));
        assert!(matches!(
            string_input,
            Err(ScriptRuntimeError::UnsupportedOp(_))
        ));
        let via_registry = runtime.registry().invoke_handlers(
            "math.add",
            &JsonValue::Object(vec![("x".to_owned(), JsonValue::Number(1.0))]),
        );
        assert!(matches!(via_registry, Err(PluginError::InvalidManifest(_))));
        Ok(())
    }

    #[test]
    fn enforces_step_and_source_limits() -> TestResult {
        let steps_limit = ScriptLimits {
            max_steps: 3,
            ..ScriptLimits::default()
        };
        let mut steps_runtime = ScriptRuntime::with_limits(steps_limit)?;
        steps_runtime.register_script_plugin(plugin_with_handler(
            "calc",
            "math.add",
            "add2",
            arithmetic_source(),
        )?)?;
        assert!(matches!(
            steps_runtime.invoke("calc", "add2", None),
            Err(ScriptRuntimeError::LimitExceeded {
                what: "steps",
                actual: 9,
                limit: 3,
                ..
            })
        ));

        // Per-entry max_steps is enforced below the runtime budget.
        let mut per_entry_manifest = manifest("calc", "1.0.0")?;
        per_entry_manifest.add_extension_point("math.add")?;
        let entry = ScriptEntry::new("capped", arithmetic_source())?
            .with_entry_point("math.add")?
            .with_max_steps(5)?;
        let mut per_entry_plugin = ScriptPlugin::new(per_entry_manifest);
        per_entry_plugin.add_script(entry)?;
        let mut per_entry_runtime = ScriptRuntime::new();
        per_entry_runtime.register_script_plugin(per_entry_plugin)?;
        assert!(matches!(
            per_entry_runtime.invoke("calc", "capped", None),
            Err(ScriptRuntimeError::LimitExceeded {
                what: "steps",
                actual: 9,
                limit: 5,
                ..
            })
        ));

        let source_limit = ScriptLimits {
            max_source_bytes: 16,
            ..ScriptLimits::default()
        };
        let mut source_runtime = ScriptRuntime::with_limits(source_limit)?;
        source_runtime.register_script_plugin(plugin_with_handler(
            "calc",
            "math.add",
            "add2",
            arithmetic_source(),
        )?)?;
        assert!(matches!(
            source_runtime.invoke("calc", "add2", None),
            Err(ScriptRuntimeError::LimitExceeded {
                what: "source_bytes",
                ..
            })
        ));
        Ok(())
    }

    #[test]
    fn enforces_memory_and_output_limits() -> TestResult {
        let memory_limit = ScriptLimits {
            max_memory_bytes: 32,
            ..ScriptLimits::default()
        };
        let mut memory_runtime = ScriptRuntime::with_limits(memory_limit)?;
        memory_runtime.register_script_plugin(plugin_with_handler(
            "calc",
            "math.add",
            "add2",
            arithmetic_source(),
        )?)?;
        assert!(matches!(
            memory_runtime.invoke("calc", "add2", None),
            Err(ScriptRuntimeError::LimitExceeded {
                what: "memory_bytes",
                ..
            })
        ));

        // Output value count limit.
        let mut output_manifest = manifest("calc", "1.0.0")?;
        output_manifest.add_extension_point("calc.out")?;
        let outputs_source = "create a ConstantInt; create b ConstantInt; set a.value = 1; set b.value = 2; run; output a.0; output b.0;";
        let output_entry = ScriptEntry::new("two", outputs_source)?.with_entry_point("calc.out")?;
        let mut output_plugin = ScriptPlugin::new(output_manifest);
        output_plugin.add_script(output_entry)?;
        let output_limit = ScriptLimits {
            max_output_values: 1,
            ..ScriptLimits::default()
        };
        let mut output_runtime = ScriptRuntime::with_limits(output_limit)?;
        output_runtime.register_script_plugin(output_plugin)?;
        assert!(matches!(
            output_runtime.invoke("calc", "two", None),
            Err(ScriptRuntimeError::LimitExceeded {
                what: "output_values",
                actual: 2,
                limit: 1,
                ..
            })
        ));

        // Output byte limit.
        let byte_limit = ScriptLimits {
            max_output_bytes: 16,
            ..ScriptLimits::default()
        };
        let mut byte_runtime = ScriptRuntime::with_limits(byte_limit)?;
        byte_runtime.register_script_plugin(plugin_with_handler(
            "calc",
            "math.add",
            "add2",
            arithmetic_source(),
        )?)?;
        assert!(matches!(
            byte_runtime.invoke("calc", "add2", None),
            Err(ScriptRuntimeError::LimitExceeded {
                what: "output_bytes",
                ..
            })
        ));
        Ok(())
    }

    #[test]
    fn enforces_wall_limit_and_rejects_invalid_limits() -> TestResult {
        // Cooperative wall-clock limit with a deterministic stepping clock.
        let clock: Arc<dyn ExecutionClock> = Arc::new(StepClock {
            next: AtomicU64::new(0),
            step: 4,
        });
        let time_limit = ScriptLimits {
            max_wall_nanos: Some(6),
            ..ScriptLimits::default()
        };
        let mut time_runtime =
            ScriptRuntime::with_limits(time_limit)?.with_clock(Arc::clone(&clock));
        time_runtime.register_script_plugin(plugin_with_handler(
            "calc",
            "math.add",
            "add2",
            arithmetic_source(),
        )?)?;
        assert!(matches!(
            time_runtime.invoke("calc", "add2", None),
            Err(ScriptRuntimeError::LimitExceeded {
                what: "wall_nanos",
                ..
            })
        ));

        // Invalid limits are rejected with a typed error.
        let invalid = ScriptLimits {
            max_steps: 0,
            ..ScriptLimits::default()
        };
        assert!(matches!(
            ScriptRuntime::with_limits(invalid),
            Err(ScriptRuntimeError::InvalidLimits(_))
        ));
        let invalid_wall = ScriptLimits {
            max_wall_nanos: Some(MAX_WALL_BUDGET_NANOS.saturating_add(1)),
            ..ScriptLimits::default()
        };
        assert!(matches!(
            invalid_wall.validate(),
            Err(ScriptRuntimeError::InvalidLimits(_))
        ));
        Ok(())
    }

    #[test]
    fn reports_unknown_targets_invalid_scripts_and_parse_errors() -> TestResult {
        let mut runtime = ScriptRuntime::new();
        assert!(matches!(
            runtime.invoke("missing", "handler", None),
            Err(ScriptRuntimeError::UnknownPlugin(_))
        ));
        assert!(matches!(
            runtime.run_script_named("missing", "script", None),
            Err(ScriptRuntimeError::UnknownPlugin(_))
        ));

        runtime.register_manifest(manifest("meta.only", "1.0.0")?)?;
        assert!(matches!(
            runtime.invoke("meta.only", "handler", None),
            Err(ScriptRuntimeError::UnknownHandler { .. })
        ));

        let good = plugin_with_handler("calc", "math.add", "add2", arithmetic_source())?;
        runtime.register_script_plugin(good)?;
        assert!(matches!(
            runtime.invoke("calc", "missing", None),
            Err(ScriptRuntimeError::UnknownHandler { .. })
        ));
        assert!(matches!(
            runtime.run_script_named("calc", "missing", None),
            Err(ScriptRuntimeError::UnknownScript { .. })
        ));
        assert!(matches!(
            runtime.invoke_extension_point("missing.ep", None),
            Err(ScriptRuntimeError::UnknownExtensionPoint(_))
        ));

        // Empty/whitespace scripts and invalid names/ranges are rejected early.
        assert!(matches!(
            ScriptEntry::new("empty", "   \n\t"),
            Err(ScriptRuntimeError::InvalidScript { .. })
        ));
        assert!(matches!(
            ScriptEntry::new("9bad", "run;"),
            Err(ScriptRuntimeError::InvalidScript { .. })
        ));
        assert!(matches!(
            ScriptEntry::new("steps", "run;").and_then(|entry| entry.with_max_steps(0)),
            Err(ScriptRuntimeError::InvalidScript { .. })
        ));
        assert!(matches!(
            ScriptEntry::new("steps", "run;")
                .and_then(|entry| entry.with_max_steps(MAX_SCRIPT_STEPS + 1)),
            Err(ScriptRuntimeError::InvalidScript { .. })
        ));
        let oversized_source = "x".repeat(MAX_SCRIPT_SOURCE_BYTES + 1);
        assert!(matches!(
            ScriptEntry::new("huge", oversized_source),
            Err(ScriptRuntimeError::LimitExceeded {
                what: "source_bytes",
                ..
            })
        ));

        // Syntax error surfaces as Parse at execution time.
        let mut parse_manifest = manifest("bad", "1.0.0")?;
        parse_manifest.add_extension_point("bad.ep")?;
        let broken = ScriptEntry::new("broken", "create ;")?.with_entry_point("bad.ep")?;
        let mut parse_plugin = ScriptPlugin::new(parse_manifest);
        parse_plugin.add_script(broken)?;
        runtime.register_script_plugin(parse_plugin)?;
        assert!(matches!(
            runtime.invoke("bad", "broken", None),
            Err(ScriptRuntimeError::Parse { .. })
        ));

        // Semantic/graph error surfaces as Execution at execution time.
        let mut exec_manifest = manifest("bad.exec", "1.0.0")?;
        exec_manifest.add_extension_point("bad.exec.ep")?;
        let unknown_node = ScriptEntry::new("missing_node", "create a MissingNode; run;")?
            .with_entry_point("bad.exec.ep")?;
        let mut exec_plugin = ScriptPlugin::new(exec_manifest);
        exec_plugin.add_script(unknown_node)?;
        runtime.register_script_plugin(exec_plugin)?;
        assert!(matches!(
            runtime.invoke("bad.exec", "missing_node", None),
            Err(ScriptRuntimeError::Execution { .. })
        ));
        Ok(())
    }

    #[test]
    fn enforces_capabilities_and_grants() -> TestResult {
        let mut base_manifest = manifest("secure", "1.0.0")?;
        base_manifest.add_extension_point("secure.ep")?;
        base_manifest.add_capability("fs.read")?;
        let entry = ScriptEntry::new("read", arithmetic_source())?
            .with_entry_point("secure.ep")?
            .with_capability("fs.read")?;
        let mut plugin = ScriptPlugin::new(base_manifest);
        plugin.add_script(entry)?;
        let mut runtime = ScriptRuntime::new();
        runtime.register_script_plugin(plugin)?;

        let denied = runtime.invoke("secure", "read", None);
        assert!(matches!(
            denied,
            Err(ScriptRuntimeError::PermissionDenied { ref capability, .. })
                if capability.as_str() == "fs.read"
        ));
        // The failed invocation did not mutate registry state.
        assert!(runtime.manifest("secure").is_some());

        runtime.grant_capability("fs.read")?;
        let allowed = runtime.invoke("secure", "read", None)?;
        assert_eq!(allowed.output("c.0"), Some(&Value::Integer(5)));

        assert!(matches!(
            runtime.grant_capability("9bad"),
            Err(ScriptRuntimeError::InvalidCapability(_))
        ));

        // A script capability not declared by the manifest is rejected at registration.
        let undeclared_manifest = manifest("undeclared", "1.0.0")?;
        let undeclared_manifest = {
            let mut value = undeclared_manifest;
            value.add_extension_point("u.ep")?;
            value
        };
        let undeclared_entry = ScriptEntry::new("s", "run;")?
            .with_entry_point("u.ep")?
            .with_capability("fs.read")?;
        let mut undeclared_plugin = ScriptPlugin::new(undeclared_manifest);
        undeclared_plugin.add_script(undeclared_entry)?;
        assert!(matches!(
            undeclared_plugin.validate(),
            Err(ScriptRuntimeError::InvalidScript { .. })
        ));

        assert!(ScriptEntry::new("s", "run;")
            .and_then(|entry| entry.with_capability("9bad"))
            .is_err());
        assert!(ScriptEntry::new("s", "run;")
            .and_then(|entry| entry.with_capability("fs.read"))
            .and_then(|entry| entry.with_capability("fs.read"))
            .is_err());
        Ok(())
    }

    #[test]
    fn isolates_handler_failures_and_keeps_registry_consistent() -> TestResult {
        let mut runtime = ScriptRuntime::new();
        let good = plugin_with_handler("aaa.good", "game.tick", "tick", arithmetic_source())?;
        let bad =
            plugin_with_handler("zzz.bad", "game.tick", "tick", "create a MissingNode; run;")?;
        runtime.register_script_plugin(good)?;
        runtime.register_script_plugin(bad)?;

        let isolated = runtime.invoke_extension_point("game.tick", None)?;
        assert_eq!(isolated.len(), 2);
        assert_eq!(isolated[0].0, "aaa.good");
        assert!(isolated[0].1.is_ok());
        assert_eq!(isolated[1].0, "zzz.bad");
        assert!(matches!(
            isolated[1].1,
            Err(ScriptRuntimeError::Execution { .. })
        ));

        // Existing PluginRegistry::invoke_handlers aborts on first failure but
        // leaves the registry intact.
        let registry_result = runtime
            .registry()
            .invoke_handlers("game.tick", &JsonValue::Null);
        match registry_result {
            Err(PluginError::InvalidManifest(message)) => {
                assert!(message.contains("zzz.bad"), "unexpected message: {message}");
            }
            other => return Err(format!("unexpected registry result: {other:?}").into()),
        }
        assert_eq!(runtime.registry().plugin_names().len(), 2);
        assert!(runtime.registry().manifest("aaa.good").is_some());
        assert!(runtime.registry().manifest("zzz.bad").is_some());
        let retry = runtime.invoke("aaa.good", "tick", None)?;
        assert_eq!(retry.output("c.0"), Some(&Value::Integer(5)));
        let still_isolated = runtime.invoke_extension_point("game.tick", None)?;
        assert!(still_isolated[0].1.is_ok());
        assert!(matches!(
            still_isolated[1].1,
            Err(ScriptRuntimeError::Execution { .. })
        ));
        Ok(())
    }

    #[test]
    fn deterministic_repeat_runs_and_dependency_load_order() -> TestResult {
        let mut runtime = ScriptRuntime::new();
        let base = plugin_with_handler("base", "base.ep", "base_script", arithmetic_source())?;
        let mut app_manifest = manifest("app", "1.0.0")?;
        app_manifest.add_dependency(Dependency::new("base", Version::new(1, 0, 0))?)?;
        app_manifest.add_extension_point("app.ep")?;
        let app_entry =
            ScriptEntry::new("app_script", arithmetic_source())?.with_entry_point("app.ep")?;
        let mut app = ScriptPlugin::new(app_manifest);
        app.add_script(app_entry)?;
        runtime.register_script_plugin(app)?;
        runtime.register_script_plugin(base)?;

        let order = runtime.load_order()?;
        assert_eq!(order, vec!["base".to_owned(), "app".to_owned()]);
        assert_eq!(runtime.load_order()?, order);

        let first = runtime.invoke("app", "app_script", None)?;
        let second = runtime.invoke("app", "app_script", None)?;
        assert_eq!(first, second);
        assert_eq!(first.to_json_string()?, second.to_json_string()?);

        let mut missing_manifest = manifest("needs.missing", "1.0.0")?;
        missing_manifest.add_dependency(Dependency::new("missing", Version::new(1, 0, 0))?)?;
        runtime.register_manifest(missing_manifest)?;
        assert!(matches!(
            runtime.load_order(),
            Err(ScriptRuntimeError::Plugin(
                PluginError::MissingDependency { .. }
            ))
        ));
        Ok(())
    }

    #[test]
    fn script_plugin_bundle_round_trip_and_validation_errors() -> TestResult {
        let mut base_manifest = manifest("bundle.plugin", "1.2.3")?;
        base_manifest = base_manifest.with_description("bundle test")?;
        base_manifest.add_dependency(Dependency::new("core.math", Version::new(0, 1, 0))?)?;
        base_manifest.add_extension_point("bundle.ep")?;
        base_manifest.add_capability("fs.read")?;
        let mut plugin = ScriptPlugin::new(base_manifest);
        plugin.add_script(
            ScriptEntry::new("handler", arithmetic_source())?
                .with_entry_point("bundle.ep")?
                .with_capability("fs.read")?
                .with_max_steps(20)?,
        )?;
        plugin.add_script(ScriptEntry::new("tool", arithmetic_source())?)?;

        let first = plugin.to_ogon_string()?;
        let second = plugin.to_ogon_string()?;
        assert_eq!(first, second);
        assert!(first.contains("#!format \"3tone.plugin.bundle\"\n"));
        assert!(first.contains("#!schema \"1\"\n"));
        assert!(first.contains("@PluginManifest \"manifest:bundle.plugin\" "));
        assert!(first.contains("@ScriptEntry \"script:bundle.plugin:handler\" "));
        assert!(first.contains("@ScriptEntry \"script:bundle.plugin:tool\" "));

        let parsed = ScriptPlugin::from_ogon_str(&first)?;
        assert_eq!(parsed, plugin);
        assert_eq!(parsed.to_ogon_string()?, first);

        assert!(matches!(
            ScriptPlugin::from_ogon_str("{\"schema\":1}"),
            Err(ScriptRuntimeError::JsonNotAllowed)
        ));
        assert!(matches!(
            ScriptPlugin::from_ogon_str("  "),
            Err(ScriptRuntimeError::InvalidOgon(_))
        ));
        assert!(
            ScriptPlugin::from_ogon_str(&first.replace("3tone.plugin.bundle", "3tone.other"))
                .is_err()
        );
        assert!(ScriptPlugin::from_ogon_str(&first.replace(
            "@ScriptEntry \"script:bundle.plugin:handler\"",
            "@ScriptEntry \"script:bundle.plugin:other\""
        ))
        .is_err());
        let oversized = " ".repeat(MAX_BUNDLE_OGON_BYTES + 1);
        assert!(matches!(
            ScriptPlugin::from_ogon_str(&oversized),
            Err(ScriptRuntimeError::LimitExceeded {
                what: "bundle_ogon_bytes",
                ..
            })
        ));

        // Structural validation: undeclared/duplicate entry points and undeclared capability.
        let mut no_ep_manifest = manifest("no.ep", "1.0.0")?;
        no_ep_manifest.add_extension_point("only.ep")?;
        let mut no_ep = ScriptPlugin::new(no_ep_manifest);
        no_ep.add_script(ScriptEntry::new("s", "run;")?.with_entry_point("unknown.ep")?)?;
        assert!(matches!(
            no_ep.validate(),
            Err(ScriptRuntimeError::InvalidScript { .. })
        ));

        let mut dup_ep_manifest = manifest("dup.ep", "1.0.0")?;
        dup_ep_manifest.add_extension_point("same.ep")?;
        let mut dup_ep = ScriptPlugin::new(dup_ep_manifest);
        dup_ep.add_script(ScriptEntry::new("a", "run;")?.with_entry_point("same.ep")?)?;
        dup_ep.add_script(ScriptEntry::new("b", "run;")?.with_entry_point("same.ep")?)?;
        assert!(matches!(
            dup_ep.validate(),
            Err(ScriptRuntimeError::InvalidScript { .. })
        ));

        let mut many = ScriptPlugin::new(manifest("many", "1.0.0")?);
        for index in 0..MAX_SCRIPTS_PER_PLUGIN {
            many.add_script(ScriptEntry::new(format!("s{index:02}"), "run;")?)?;
        }
        assert!(matches!(
            many.add_script(ScriptEntry::new("overflow", "run;")?),
            Err(ScriptRuntimeError::LimitExceeded {
                what: "scripts_per_plugin",
                ..
            })
        ));
        Ok(())
    }

    #[test]
    fn runtime_bundle_round_trip_is_deterministic_and_loadable() -> TestResult {
        let mut runtime = ScriptRuntime::new();
        let b = plugin_with_handler("zzz", "zzz.ep", "zzz_script", arithmetic_source())?;
        let a = plugin_with_handler("aaa", "aaa.ep", "aaa_script", arithmetic_source())?;
        runtime.register_script_plugin(b)?;
        runtime.register_script_plugin(a)?;
        runtime.register_manifest(manifest("meta", "0.1.0")?)?;

        let first = runtime.to_ogon_string()?;
        let second = runtime.to_ogon_string()?;
        assert_eq!(first, second);
        let restored = ScriptRuntime::from_ogon_str(&first)?;
        assert_eq!(
            restored.registry().plugin_names(),
            vec!["aaa".to_owned(), "meta".to_owned(), "zzz".to_owned()]
        );
        assert_eq!(restored.to_ogon_string()?, first);
        let outcome = restored.invoke("zzz", "zzz_script", None)?;
        assert_eq!(outcome.output("c.0"), Some(&Value::Integer(5)));
        assert!(restored.manifest("meta").is_some());

        // Registration is transactional for duplicate plugins.
        let duplicate = plugin_with_handler("aaa", "aaa.ep", "aaa_script", arithmetic_source())?;
        assert!(matches!(
            ScriptRuntime::from_ogon_str(&first)
                .and_then(|mut rt| { rt.register_script_plugin(duplicate) }),
            Err(ScriptRuntimeError::Plugin(PluginError::DuplicatePlugin(_)))
        ));
        Ok(())
    }

    #[test]
    fn runtime_exposes_names_and_configured_limits() -> TestResult {
        let mut runtime = ScriptRuntime::new();
        let plugin = plugin_with_handler("calc", "math.add", "add2", arithmetic_source())?;
        runtime.register_script_plugin(plugin)?;

        assert_eq!(runtime.plugin_names(), vec!["calc".to_owned()]);
        assert_eq!(runtime.extension_point_names(), vec!["math.add".to_owned()]);
        assert_eq!(
            runtime.available_scripts(),
            vec![("calc".to_owned(), "add2".to_owned())]
        );

        let limits = ScriptLimits {
            max_steps: 3,
            ..ScriptLimits::default()
        };
        let limited = runtime.with_configured_limits(limits)?;
        let result = limited.run_script_named("calc", "add2", None);
        assert!(matches!(
            result,
            Err(ScriptRuntimeError::LimitExceeded { what: "steps", .. })
        ));

        let invalid = ScriptLimits {
            max_steps: 0,
            ..ScriptLimits::default()
        };
        let err = ScriptRuntime::new()
            .with_configured_limits(invalid)
            .expect_err("invalid limits must fail");
        assert!(matches!(err, ScriptRuntimeError::InvalidLimits(_)));
        Ok(())
    }
}
